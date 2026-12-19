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

"""eSurge observability: Prometheus export, Eyvan tracking, and Rich console monitor."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import threading
import time
import typing as tp
import weakref

from .metrics import (
    MetricsCollector,
    MetricsSnapshot,
    collect_metrics_snapshot,
    get_metrics_collector,
    observe_new_entries,
)

try:
    from prometheus_client import REGISTRY, Counter, Gauge, Histogram, Info, start_http_server

    PROMETHEUS_AVAILABLE: bool = True
except ImportError:
    REGISTRY = Counter = Gauge = Histogram = Info = start_http_server = None
    PROMETHEUS_AVAILABLE = False

try:
    import eyvan.track as _eyvan_track

    EYVAN_TRACK_AVAILABLE: bool = True
except ImportError:
    _eyvan_track = None
    EYVAN_TRACK_AVAILABLE = False

try:
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    RICH_AVAILABLE: bool = True
except ImportError:
    Console = Layout = Live = Panel = Table = Text = None
    RICH_AVAILABLE = False

_DEFAULT_EYVAN_TAGS: tuple[str, ...] = ("easydel", "jax", "esurge", "inference")
_EYVAN_KEY_UNSAFE = re.compile(r"[^A-Za-z0-9_./-]+")
_EYVAN_PROJECT_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_EYVAN_MAX_KEY, _EYVAN_MAX_PREFIX, _EYVAN_MAX_NAME = 128, 64, 256
_EYVAN_VALID_VISIBILITIES: frozenset[str] = frozenset({"private", "shared", "team"})

_PROMETHEUS_EXTRA: dict[str, dict[str, tp.Any]] = {
    "requests_total": {"labelnames": ["status"]},
    "request_duration": {"buckets": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]},
    "time_to_first_token": {"buckets": [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]},
    "schedule_duration": {"buckets": [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]},
    "model_execution_duration": {"buckets": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]},
}
_PROMETHEUS_METRIC_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("requests_total", "counter", "requests_total", "Total number of requests"),
    ("request_duration", "histogram", "request_duration_seconds", "Request duration in seconds"),
    ("time_to_first_token", "histogram", "time_to_first_token_seconds", "Time to first token in seconds"),
    ("tokens_generated_total", "counter", "tokens_generated_total", "Total number of tokens generated"),
    ("tokens_per_second", "gauge", "tokens_per_second", "Current tokens per second throughput"),
    ("waiting_requests", "gauge", "waiting_requests", "Number of requests waiting to be scheduled"),
    ("running_requests", "gauge", "running_requests", "Number of currently running requests"),
    ("scheduled_tokens", "gauge", "scheduled_tokens", "Number of tokens scheduled in current batch"),
    ("preempted_requests_total", "counter", "preempted_requests_total", "Total number of preempted requests"),
    ("schedule_duration", "histogram", "schedule_duration_seconds", "Scheduler operation duration in seconds"),
    ("model_execution_duration", "histogram", "model_execution_duration_seconds", "Model execution duration in seconds"),
    ("batch_size", "gauge", "batch_size", "Current batch size"),
    ("cache_pages_total", "gauge", "cache_pages_total", "Total number of cache pages"),
    ("cache_pages_used", "gauge", "cache_pages_used", "Number of used cache pages"),
    ("cache_hit_rate", "gauge", "cache_hit_rate", "Cache hit rate (0-1)"),
    ("system_info", "info", "system_info", "System information"),
)


def _require_positive_finite(value: tp.Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _normalize_eyvan_visibility(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"visibility must be a string when provided, got {type(value).__name__}: {value!r}")
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    if cleaned not in _EYVAN_VALID_VISIBILITIES:
        raise ValueError(f"visibility must be one of ('private', 'shared', 'team'), got {value!r}")
    return cleaned


def _resolve_esurge_eyvan_run_name(
    *,
    explicit_name: str | None = None,
    model_name: str | None = None,
    model_type: str | None = None,
    seed: int | None = None,
) -> str:
    from easydel.trainers import eyvan_tracker as et

    return et.resolve_run_name(
        explicit_name=explicit_name, model_name=model_name or model_type, trainer_slug="esurge", seed=seed
    )


def _collect_system_info() -> dict[str, str]:
    import platform

    info: dict[str, str] = {"python_version": platform.python_version()}
    try:
        import jax

        info["jax_version"] = str(jax.__version__)
        info.update(
            jax_backend=str(jax.default_backend()),
            device_count=str(jax.device_count()),
            process_count=str(jax.process_count()),
        )
    except Exception:
        pass
    return info


_observe_new_entries = observe_new_entries


def _normalize_eyvan_prefix(prefix: str) -> str:
    raw = str(prefix).strip()
    if not raw:
        return ""
    cleaned = _EYVAN_KEY_UNSAFE.sub("_", raw).strip("/")
    if raw[-1] not in {"/", "_", "-", "."}:
        cleaned = cleaned.rstrip("_")
    cleaned = cleaned[:_EYVAN_MAX_PREFIX]
    return "" if not cleaned else (cleaned if cleaned.endswith(("/", "_", "-", ".")) else f"{cleaned}/")


def _sanitize_eyvan_key(key: str) -> str:
    cleaned = _EYVAN_KEY_UNSAFE.sub("_", str(key).strip()).strip("/")
    return cleaned[:_EYVAN_MAX_KEY] if cleaned else "metric"


def _sanitize_eyvan_text(value: str | None, *, limit: int = _EYVAN_MAX_NAME) -> str | None:
    cleaned = str(value).strip() if value is not None else ""
    return cleaned[:limit] if cleaned else None


def _sanitize_eyvan_project(project: str | None) -> str:
    raw = "esurge" if project is None else str(project).strip()
    cleaned = _EYVAN_PROJECT_UNSAFE.sub("-", raw).strip("-._")[:_EYVAN_MAX_KEY]
    return cleaned if cleaned and cleaned[0].isalnum() else "esurge"


def _resolve_eyvan_rank_and_env() -> tuple[int, dict[str, str] | None]:
    has_env = False
    for key in ("EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID"):
        if raw := (os.environ.get(key) or "").strip():
            has_env = True
            try:
                return max(0, int(raw)), None
            except ValueError:
                pass
    try:
        import jax

        proc_idx = max(0, int(jax.process_index()))
    except Exception:
        return 0, None
    return proc_idx, (None if has_env or proc_idx == 0 else {**os.environ, "JAX_PROCESS_ID": str(proc_idx)})


def _collect_finite(items: tp.Iterable[tp.Any], attr: str, *, positive: bool = False) -> list[float]:
    return [
        fv
        for item in items
        if (v := getattr(item, attr, None)) is not None and math.isfinite(fv := float(v)) and (not positive or fv > 0)
    ]


_EYVAN_SECTION_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    "scheduler": (
        ("waiting_requests", "num_waiting_requests"),
        ("running_requests", "num_running_requests"),
        ("scheduled_tokens", "num_scheduled_tokens"),
        ("batch_size", "batch_size"),
        ("schedule_time_s", "schedule_time"),
    ),
    "runner": (
        ("execution_time_s", "execution_time"),
        ("batch_size", "batch_size"),
        ("num_tokens", "num_tokens"),
        ("tokens_per_second", "tokens_per_second"),
    ),
    "cache": (("total_pages", "total_pages"), ("used_pages", "used_pages"), ("free_pages", "free_pages")),
}


def _flush_and_close_eyvan(exporter: EyvanMetricsExporter | None, *, status: str = "finished", ctx: str) -> None:
    """Perform a final collector poll and close ``exporter`` if it is still open."""
    if exporter is None or exporter.closed:
        return
    try:
        collector = get_metrics_collector()
        if collector:
            exporter.update_from_metrics_collector(collector)
    except Exception:
        logging.debug("Failed final Eyvan metrics poll on %s", ctx, exc_info=True)
    try:
        exporter.close(status=status)
    except Exception:
        logging.debug("Failed to close EyvanMetricsExporter on %s", ctx, exc_info=True)


class PrometheusMetrics:
    """Prometheus metrics exporter for eSurge."""

    def __init__(self, prefix: str = "esurge_"):
        if not PROMETHEUS_AVAILABLE:
            raise ImportError("prometheus_client not available. Install with: pip install prometheus-client")

        self.prefix = prefix
        self._collectors: list[tp.Any] = []
        factories = {"counter": Counter, "gauge": Gauge, "histogram": Histogram, "info": Info}
        try:
            for attr, kind, suffix, doc in _PROMETHEUS_METRIC_SPECS:
                collector = factories[kind](f"{prefix}{suffix}", doc, **_PROMETHEUS_EXTRA.get(attr, {}))
                self._collectors.append(collector)
                setattr(self, attr, collector)
            self.system_info.info(self._collect_system_info())
        except BaseException:
            self.close()
            raise

        self._completions_cursor: int = 0
        self._last_scheduler_entry = None
        self._last_runner_entry = None

    @staticmethod
    def _collect_system_info() -> dict[str, str]:
        return _collect_system_info()

    def close(self) -> None:
        """Unregister all collectors from the default Prometheus registry (idempotent)."""
        for collector in self._collectors:
            try:
                REGISTRY.unregister(collector)
            except KeyError:
                pass
        self._collectors = []

    @staticmethod
    def _observe_new_entries(deque, cursor, observe_fn):
        return observe_new_entries(deque, cursor, observe_fn)

    def _observe_scheduler_entry(self, entry) -> None:
        self.schedule_duration.observe(entry.schedule_time)
        if entry.num_preempted_requests > 0:
            self.preempted_requests_total.inc(entry.num_preempted_requests)

    def update_from_metrics_collector(self, collector: MetricsCollector) -> None:
        """Update Prometheus gauges, counters, and histograms from ``collector``."""
        snap = collect_metrics_snapshot(
            collector,
            completions_cursor=self._completions_cursor,
            last_scheduler_entry=self._last_scheduler_entry,
            last_runner_entry=self._last_runner_entry,
        )
        self._completions_cursor = snap.completions_cursor
        self._last_scheduler_entry = snap.last_scheduler_entry
        self._last_runner_entry = snap.last_runner_entry

        self.tokens_per_second.set(snap.live_tps)
        for req in snap.new_requests:
            self.requests_total.labels(status="failed" if req.error else "completed").inc()
            if req.total_latency:
                self.request_duration.observe(req.total_latency)
            if req.time_to_first_token:
                self.time_to_first_token.observe(req.time_to_first_token)
            self.tokens_generated_total.inc(req.generated_tokens)
        if (s := snap.latest_scheduler) is not None:
            self.waiting_requests.set(s.num_waiting_requests)
            self.running_requests.set(s.num_running_requests)
            self.scheduled_tokens.set(s.num_scheduled_tokens)
            for entry in snap.new_scheduler_entries:
                self._observe_scheduler_entry(entry)
        if (r := snap.latest_runner) is not None:
            self.batch_size.set(r.batch_size)
            for entry in snap.new_runner_entries:
                self.model_execution_duration.observe(entry.execution_time)
        if (c := snap.latest_cache) is not None:
            self.cache_pages_total.set(c.total_pages)
            self.cache_pages_used.set(c.used_pages)
            self.cache_hit_rate.set(c.cache_hit_rate)


class EyvanMetricsExporter:
    """Eyvan experiment-tracking exporter for eSurge inference metrics."""

    def __init__(
        self,
        name: str | None = None,
        project: str | None = None,
        group: str | None = None,
        tags: tp.Iterable[str] | None = None,
        uri: str | None = None,
        run_id: str | None = None,
        flush_interval_s: float = 5.0,
        prefix: str = "esurge/",
        config: tp.Mapping[str, tp.Any] | None = None,
        run: tp.Any | None = None,
        owner: str | None = None,
        visibility: str | None = None,
        experiment: str | None = None,
    ) -> None:
        self.flush_interval_s = _require_positive_finite(flush_interval_s, "flush_interval_s")
        clean_visibility = _normalize_eyvan_visibility(visibility)
        for field_name, field_val in (("owner", owner), ("experiment", experiment)):
            if field_val is not None and not isinstance(field_val, str):
                raise TypeError(
                    f"{field_name} must be a string when provided, got {type(field_val).__name__}: {field_val!r}"
                )

        self.prefix = _normalize_eyvan_prefix(prefix)
        if run is not None:
            self._run = run
            self._owns_run = False
            if config is not None and hasattr(run, "config"):
                run.config(dict(config))
        else:
            if not EYVAN_TRACK_AVAILABLE or _eyvan_track is None:
                raise ImportError("eyvan.track not available. Install eyvan to enable Eyvan metrics tracking.")
            from easydel.trainers import eyvan_tracker as et

            merged_config: dict[str, tp.Any] = {**_collect_system_info(), **(dict(config) if config is not None else {})}
            resolved_project = _sanitize_eyvan_project(project)
            m_name = merged_config.get("model_name") if isinstance(merged_config.get("model_name"), str) else None
            m_type = merged_config.get("model_type") if isinstance(merged_config.get("model_type"), str) else None
            resolved_name = et.resolve_run_name(explicit_name=name, model_name=m_name or m_type, trainer_slug="esurge")
            resolved_uri = et.resolve_default_tracking_uri(explicit_uri=uri, project=resolved_project, org="default")
            slug = et.extract_model_slug(m_type, prefer_model_type=False) or et.extract_model_slug(
                m_name, prefer_model_type=False
            )
            auto_tags = [*_DEFAULT_EYVAN_TAGS, *([slug] if slug else []), *et.detect_hardware_tags()]

            rank, env_override = _resolve_eyvan_rank_and_env()
            if rank == 0:
                from easydel.utils.eyvan_helpers import _ensure_local_eyvan_store_writable

                _ensure_local_eyvan_store_writable(resolved_uri, project=resolved_project, org="default")

            optional = {
                k: v
                for k, v in (
                    ("owner", _sanitize_eyvan_text(owner)),
                    ("visibility", clean_visibility),
                    ("experiment", _sanitize_eyvan_text(experiment)),
                    ("environment", env_override),
                )
                if v is not None
            }
            self._run = _eyvan_track.start(
                name=_sanitize_eyvan_text(resolved_name),
                project=resolved_project,
                group=_sanitize_eyvan_text(group),
                tags=et.merge_tags(auto_tags, tags),
                config=merged_config,
                run_id=run_id,
                uri=resolved_uri,
                ranks="zero",
                episode_ranks="zero",
                flush_interval_s=self.flush_interval_s,
                **optional,
            )
            self._owns_run = True

        self._lock, self._closed, self._step, self._start_monotonic = threading.Lock(), False, 0, time.monotonic()
        self._completions_cursor = self._preempted_total = 0
        self._last_scheduler_entry = self._last_runner_entry = None
        self._latest_summary: dict[str, tp.Any] = {}
        self._on_close_callbacks: list[tp.Callable[[], None]] = []

    @property
    def run(self) -> tp.Any:
        return self._run

    @property
    def run_id(self) -> str | None:
        value = getattr(self._run, "id", None)
        return str(value) if value is not None else None

    @property
    def store_root(self) -> str | None:
        value = getattr(self._run, "store_root", None)
        return str(value) if value is not None else None

    @property
    def active(self) -> bool:
        return bool(getattr(self._run, "active", True))

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def step(self) -> int:
        return self._step

    @property
    def owns_run(self) -> bool:
        return self._owns_run

    def _add_close_callback(self, callback: tp.Callable[[], None]) -> None:
        with self._lock:
            run_now = self._closed
            if not run_now:
                self._on_close_callbacks.append(callback)
        if run_now:
            with contextlib.suppress(Exception):
                callback()

    def update_from_metrics_collector(self, collector: MetricsCollector) -> dict[str, float]:
        """Read latest metrics and emit scalars + delta histograms to Eyvan."""
        with self._lock:
            if self._closed:
                return {}

            snap = collect_metrics_snapshot(
                collector,
                completions_cursor=self._completions_cursor,
                last_scheduler_entry=self._last_scheduler_entry,
                last_runner_entry=self._last_runner_entry,
            )
            self._completions_cursor, self._last_scheduler_entry, self._last_runner_entry = (
                snap.completions_cursor,
                snap.last_scheduler_entry,
                snap.last_runner_entry,
            )
            self._preempted_total += sum(
                int(e.num_preempted_requests) for e in snap.new_scheduler_entries if e.num_preempted_requests > 0
            )
            preempted_total, p, sys_m = self._preempted_total, self.prefix, snap.system
            sched, runner, cache = snap.latest_scheduler, snap.latest_runner, snap.latest_cache
            cache_hit_rate = float(cache.cache_hit_rate) if cache is not None else 0.0
            cache_util = float(cache.used_pages) / float(cache.total_pages) if cache and cache.total_pages > 0 else 0.0

            summary_core: dict[str, tp.Any] = {
                "requests_per_second": float(sys_m.requests_per_second),
                "average_latency_s": float(sys_m.average_latency),
                "average_ttft_s": float(sys_m.average_ttft),
                "average_throughput_tok_s": float(sys_m.average_throughput),
                "tokens_per_second": float(snap.live_tps),
                "total_requests_completed": snap.total_completed,
                "total_requests_failed": snap.total_failed,
                "total_tokens_generated": snap.total_tokens_generated,
                "cache_hit_rate": cache_hit_rate,
                "cache_utilization": cache_util,
            }
            raw_scalars: dict[str, float] = {
                **{f"{p}system/{k}": float(v) for k, v in summary_core.items()},
                f"{p}system/active_requests": float(snap.active_requests),
                f"{p}system/queue_size": float(sched.num_waiting_requests) if sched is not None else 0.0,
                f"{p}system/running_requests": float(sched.num_running_requests) if sched is not None else 0.0,
            }
            for section, obj in (("scheduler", sched), ("runner", runner), ("cache", cache)):
                if obj is not None:
                    raw_scalars.update(
                        {f"{p}{section}/{k}": float(getattr(obj, a)) for k, a in _EYVAN_SECTION_FIELDS[section]}
                    )
            if sched is not None:
                raw_scalars[f"{p}scheduler/preempted_requests_total"] = float(preempted_total)
            if cache is not None:
                raw_scalars[f"{p}cache/utilization"], raw_scalars[f"{p}cache/cache_hit_rate"] = (
                    cache_util,
                    cache_hit_rate,
                )

            scalars = {_sanitize_eyvan_key(k): float(v) for k, v in raw_scalars.items()}
            step, elapsed_s = self._step, max(0.0, time.monotonic() - self._start_monotonic)
            self._step += 1
            axes = {"elapsed_s": elapsed_s}
            self._latest_summary = {
                **summary_core,
                "preempted_requests_total": preempted_total,
                "polls": self._step,
                "elapsed_s": elapsed_s,
            }
            self._run.log(scalars, step=step, axes=axes)
            for suffix, items, attr, pos in (
                ("hist/request_duration_s", snap.new_requests, "total_latency", False),
                ("hist/ttft_s", snap.new_requests, "time_to_first_token", False),
                ("hist/tokens_per_second", snap.new_requests, "tokens_per_second", True),
                ("hist/schedule_duration_s", snap.new_scheduler_entries, "schedule_time", False),
                ("hist/model_execution_duration_s", snap.new_runner_entries, "execution_time", False),
            ):
                if values := _collect_finite(items, attr, positive=pos):
                    self._run.histogram(_sanitize_eyvan_key(f"{p}{suffix}"), values, step=step, axes=axes)
            return scalars

    def close(self, status: str = "finished") -> None:
        """Write final summary metrics and flush/finish the Eyvan run (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            summary_payload = {
                "total_requests_completed": 0,
                "total_requests_failed": 0,
                "total_tokens_generated": 0,
                "preempted_requests_total": self._preempted_total,
                **self._latest_summary,
                "polls": self._step,
                "elapsed_s": max(0.0, time.monotonic() - self._start_monotonic),
            }
            run, owns_run, callbacks = self._run, self._owns_run, list(self._on_close_callbacks)
            self._on_close_callbacks.clear()

        for cb in callbacks:
            with contextlib.suppress(Exception):
                cb()
        if run is None:
            return
        if hasattr(run, "summary") and not getattr(run, "finished", False):
            try:
                run.summary(**summary_payload)
            except Exception:
                logging.debug("Failed to record final Eyvan summary", exc_info=True)
        if owns_run:
            try:
                if hasattr(run, "finish"):
                    run.finish(status=status)
            finally:
                wt = getattr(run, "_thread", None)
                if isinstance(wt, threading.Thread) and wt.is_alive() and wt is not threading.current_thread():
                    wt.join(timeout=2.0)
        elif hasattr(run, "flush") and not getattr(run, "finished", False):
            try:
                run.flush()
            except Exception:
                logging.debug("Failed to flush external Eyvan run", exc_info=True)

    def __enter__(self) -> EyvanMetricsExporter:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> None:
        status = "finished" if exc_type is None else ("aborted" if issubclass(exc_type, KeyboardInterrupt) else "failed")
        self.close(status=status)


class RichConsoleMonitor:
    """Rich console-based live monitoring dashboard for eSurge."""

    def __init__(self, refresh_rate: float = 1.0):
        if not RICH_AVAILABLE:
            raise ImportError("rich not available. Install with: pip install rich")
        self.console, self.refresh_rate, self.running, self._thread, self.layout = (
            Console(),
            refresh_rate,
            False,
            None,
            Layout(),
        )
        self.layout.split_column(Layout(name="header", size=3), Layout(name="main"), Layout(name="footer", size=3))
        self.layout["main"].split_row(Layout(name="left"), Layout(name="right"))

    @staticmethod
    def _kv_table(title: str, value_style: str, rows: list[tuple[str, str]]) -> Table:  # pyright: ignore[reportInvalidTypeForm]
        table = Table(title=title, show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style=value_style)
        for label, value in rows or [("No Data", "Available")]:
            table.add_row(label, value)
        return table

    _SECTIONS: tp.ClassVar[dict[str, tuple[str, str, str, tp.Callable[[tp.Any], list[tuple[str, str]]]]]] = {
        "system": (
            "System Metrics",
            "green",
            "system",
            lambda s: [
                ("Requests/sec", f"{s.requests_per_second:.2f}"),
                ("Avg Latency", f"{s.average_latency:.3f}s"),
                ("Avg TTFT", f"{s.average_ttft:.3f}s"),
                ("Avg Throughput", f"{s.average_throughput:.1f} tok/s"),
                ("Total Completed", str(s.total_requests_completed)),
                ("Total Failed", str(s.total_requests_failed)),
                ("Total Tokens", str(s.total_tokens_generated)),
            ],
        ),
        "scheduler": (
            "Scheduler Status",
            "yellow",
            "latest_scheduler",
            lambda m: [
                ("Waiting Requests", str(m.num_waiting_requests)),
                ("Running Requests", str(m.num_running_requests)),
                ("Scheduled Tokens", str(m.num_scheduled_tokens)),
                ("Batch Size", str(m.batch_size)),
                ("Schedule Time", f"{m.schedule_time * 1000:.2f}ms"),
            ],
        ),
        "runner": (
            "Model Runner",
            "magenta",
            "latest_runner",
            lambda m: [
                ("Execution Time", f"{m.execution_time * 1000:.2f}ms"),
                ("Batch Size", str(m.batch_size)),
                ("Tokens", str(m.num_tokens)),
                ("Tokens/sec", f"{m.tokens_per_second:.1f}"),
            ],
        ),
        "cache": (
            "Cache Status",
            "blue",
            "latest_cache",
            lambda m: [
                ("Total Pages", str(m.total_pages)),
                ("Used Pages", str(m.used_pages)),
                ("Free Pages", str(m.free_pages)),
                ("Utilization", f"{(m.used_pages / m.total_pages * 100) if m.total_pages > 0 else 0:.1f}%"),
                ("Hit Rate", f"{m.cache_hit_rate:.2%}"),
            ],
        ),
    }

    def _build_section_table(self, snap: MetricsSnapshot, kind: str) -> Table:  # pyright: ignore[reportInvalidTypeForm]
        title, style, attr, fmt = self._SECTIONS[kind]
        obj = getattr(snap, attr)
        return self._kv_table(title, style, fmt(obj) if obj is not None else [])

    def _create_recent_requests_table(self, snap: MetricsSnapshot) -> Table:  # pyright: ignore[reportInvalidTypeForm]
        table = Table(title="Recent Requests", show_header=True)
        for col, style in (
            ("Request ID", "dim"),
            ("Status", "bold"),
            ("Latency", "green"),
            ("TTFT", "yellow"),
            ("Tokens", "blue"),
        ):
            table.add_column(col, style=style)
        for req in snap.recent_requests:
            table.add_row(
                req.request_id[:8] + "...",
                Text("v" if not req.error else "x", style="green" if not req.error else "red"),
                f"{req.total_latency:.3f}s" if req.total_latency else "N/A",
                f"{req.time_to_first_token:.3f}s" if req.time_to_first_token else "N/A",
                str(req.generated_tokens),
            )
        return table

    def _update_layout(self) -> None:
        collector = get_metrics_collector()
        if not collector:
            self.layout["header"].update(Panel("No metrics collector initialized", style="red"))
            return
        snap = collect_metrics_snapshot(collector, recent_limit=5)
        self.layout["header"].update(
            Panel(f"eSurge Live Monitor - {time.strftime('%Y-%m-%d %H:%M:%S')}", style="bold blue")
        )
        left, right = Layout(), Layout()
        left.split_column(
            Layout(self._build_section_table(snap, "system")), Layout(self._create_recent_requests_table(snap))
        )
        right.split_column(*(Layout(self._build_section_table(snap, k)) for k in ("scheduler", "runner", "cache")))
        self.layout["left"].update(left)
        self.layout["right"].update(right)
        self.layout["footer"].update(Panel("Press Ctrl+C to stop monitoring", style="dim"))

    def start(self, blocking: bool = False) -> None:
        """Start the live console monitor background thread."""
        if self.running:
            return
        self.running = True

        def _monitor_loop():
            with Live(self.layout, console=self.console, refresh_per_second=1 / self.refresh_rate):
                while self.running:
                    try:
                        self._update_layout()
                        time.sleep(self.refresh_rate)
                    except KeyboardInterrupt:
                        break

        self._thread = threading.Thread(target=_monitor_loop, daemon=True)
        self._thread.start()
        if blocking:
            try:
                self._thread.join()
            except KeyboardInterrupt:
                self.stop()

    def stop(self) -> None:
        """Stop the console monitor."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=1.0)


class eSurgeMonitoringServer:
    """Unified monitoring server for Prometheus HTTP export and/or Eyvan polling."""

    def __init__(
        self,
        prometheus_port: int = 8000,
        dashboard_port: int | None = None,
        metrics_prefix: str = "esurge_",
        update_interval: float = 1.0,
        enable_prometheus: bool = True,
        eyvan_exporter: EyvanMetricsExporter | None = None,
        eyvan_update_interval: float | None = None,
    ):
        self.update_interval = _require_positive_finite(update_interval, "update_interval")
        self.eyvan_update_interval = (
            _require_positive_finite(eyvan_update_interval, "eyvan_update_interval")
            if eyvan_update_interval is not None
            else self.update_interval
        )
        self.prometheus_port, self.dashboard_port, self.metrics_prefix = prometheus_port, dashboard_port, metrics_prefix
        self.enable_prometheus, self.eyvan_exporter = bool(enable_prometheus), eyvan_exporter
        self.prometheus_metrics = (
            PrometheusMetrics(metrics_prefix) if self.enable_prometheus and PROMETHEUS_AVAILABLE else None
        )
        self.running, self._update_stop_event = False, threading.Event()
        self._update_thread = self._http_server = self._http_thread = None

    def _update_metrics_loop(self, stop_event: threading.Event | None = None) -> None:
        stop_event = self._update_stop_event if stop_event is None else stop_event
        next_at = {"Prometheus": 0.0, "Eyvan": 0.0}
        while not stop_event.is_set():
            now, collector = time.monotonic(), None
            try:
                collector = get_metrics_collector()
            except Exception as e:
                logging.error(f"Error fetching metrics collector: {e}")

            targets = (
                ("Prometheus", self.prometheus_metrics if self.enable_prometheus else None, self.update_interval),
                (
                    "Eyvan",
                    self.eyvan_exporter if self.eyvan_exporter and not self.eyvan_exporter.closed else None,
                    self.eyvan_update_interval,
                ),
            )
            waits: list[float] = []
            for label, target, interval in targets:
                if target is None:
                    continue
                if now >= next_at[label]:
                    try:
                        if collector:
                            target.update_from_metrics_collector(collector)
                    except Exception as e:
                        logging.error(f"Error updating {label} metrics: {e}")
                    finally:
                        next_at[label] = time.monotonic() + interval
                waits.append(max(0.0, next_at[label] - time.monotonic()))
            stop_event.wait(min(waits) if waits else self.update_interval)

    def start_prometheus_server(self) -> None:
        """Start the Prometheus HTTP scraping server on ``prometheus_port``."""
        if not self.enable_prometheus or self._http_server is not None:
            return
        if not PROMETHEUS_AVAILABLE:
            logging.warning("Prometheus client not available, skipping Prometheus server")
            return
        self._http_server, self._http_thread = start_http_server(self.prometheus_port)
        logging.info(
            "Prometheus metrics server started on port %s (http://localhost:%s/metrics)",
            self.prometheus_port,
            self.prometheus_port,
        )

    def start(self) -> None:
        """Start Prometheus HTTP server (when enabled) and background polling thread."""
        if self.running:
            return
        if self.enable_prometheus and self.prometheus_metrics is None and PROMETHEUS_AVAILABLE:
            self.prometheus_metrics = PrometheusMetrics(self.metrics_prefix)
        self.running = True
        try:
            if self.enable_prometheus:
                self.start_prometheus_server()
            self._update_stop_event = threading.Event()
            self._update_thread = threading.Thread(
                target=self._update_metrics_loop, args=(self._update_stop_event,), daemon=True
            )
            self._update_thread.start()
        except BaseException:
            self.stop()
            raise
        logging.info("eSurge monitoring server started")

    def stop(self) -> None:
        """Stop updater thread, flush/close Eyvan, close HTTP listener, and unregister collectors."""
        self.running = False
        self._update_stop_event.set()
        if self._update_thread:
            if self._update_thread.is_alive():
                self._update_thread.join(timeout=2.0)
            self._update_thread = None
        _flush_and_close_eyvan(self.eyvan_exporter, ctx="server stop")
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except Exception:
                logging.debug("Failed to shut down Prometheus HTTP server", exc_info=True)
            self._http_server = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=1.0)
            self._http_thread = None
        if self.prometheus_metrics is not None:
            self.prometheus_metrics.close()
            self.prometheus_metrics = None
        logging.info("eSurge monitoring server stopped")


class _EyvanTrackerHandle:
    """Owner-scoped background polling loop driving an :class:`EyvanMetricsExporter`."""

    def __init__(self, exporter: EyvanMetricsExporter, update_interval: float) -> None:
        self.exporter, self.update_interval = exporter, float(update_interval)
        self._stop_event, self._thread, self._stopped, self._state_lock = (
            threading.Event(),
            None,
            False,
            threading.Lock(),
        )
        self.exporter._add_close_callback(self._stop_event.set)

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set() and not self.exporter.closed:
            try:
                if collector := get_metrics_collector():
                    self.exporter.update_from_metrics_collector(collector)
            except Exception as e:
                logging.error(f"Error updating Eyvan metrics: {e}")
            self._stop_event.wait(self.update_interval)

    def start(self) -> None:
        with self._state_lock:
            if (
                self._stopped
                or self.exporter.closed
                or not self.exporter.active
                or (self._thread and self._thread.is_alive())
            ):
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._poll_loop, name="esurge-eyvan-metrics", daemon=True)
            self._thread.start()

    def stop(self, status: str = "finished") -> None:
        with self._state_lock:
            self._stopped = True
            self._stop_event.set()
            thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        _flush_and_close_eyvan(self.exporter, status=status, ctx="tracker stop")


_monitoring_server: eSurgeMonitoringServer | None = None
_console_monitor: RichConsoleMonitor | None = None
_monitoring_lock = threading.RLock()
_monitoring_server_owners: dict[int | None, tuple[object, weakref.finalize | None] | None] = {}
_console_monitor_owners: dict[int | None, tuple[object, weakref.finalize | None] | None] = {}
_eyvan_trackers: dict[int | None, tuple[object, _EyvanTrackerHandle, weakref.finalize | None]] = {}


def _detach_finalizer(entry: tuple[tp.Any, ...] | None) -> None:
    if entry is not None and entry[-1] is not None:
        entry[-1].detach()


def _make_gc_finalizer(owner: object, owner_key: int, token: object, service: str) -> weakref.finalize | None:
    try:
        fin = weakref.finalize(owner, _release_gc_owner_lease, owner_key, token, service)
        fin.atexit = False
        return fin
    except TypeError:
        return None


def _stop_singleton_if_empty(service: str) -> None:
    global _monitoring_server, _console_monitor
    if service == "server" and not _monitoring_server_owners and _monitoring_server is not None:
        _monitoring_server.stop()
        _monitoring_server = None
    elif service == "console" and not _console_monitor_owners and _console_monitor is not None:
        _console_monitor.stop()
        _console_monitor = None


def _release_gc_owner_lease(owner_key: int, token: object, service: str) -> None:
    eyvan_handle: _EyvanTrackerHandle | None = None
    with _monitoring_lock:
        if service in ("server", "console"):
            pool = _monitoring_server_owners if service == "server" else _console_monitor_owners
            if (entry := pool.get(owner_key)) is not None and entry[0] is token:
                pool.pop(owner_key, None)
                _stop_singleton_if_empty(service)
        elif service == "eyvan":
            if (eyvan_entry := _eyvan_trackers.get(owner_key)) is not None and eyvan_entry[0] is token:
                _eyvan_trackers.pop(owner_key, None)
                eyvan_handle = eyvan_entry[1]
    if eyvan_handle is not None:
        eyvan_handle.stop()


def _acquire_owner_lease(
    owners: dict[int | None, tuple[object, weakref.finalize | None] | None],
    owner: object | None,
    service: str,
) -> None:
    if owner is None:
        owners[None] = None
        return
    owner_key = id(owner)
    existing = owners.get(owner_key)
    if existing is not None and (existing[1] is None or existing[1].alive):
        return
    token = object()
    owners[owner_key] = (token, _make_gc_finalizer(owner, owner_key, token, service))


def _start_singleton(service: str, factory: tp.Callable[[], tp.Any], owner: object | None) -> tp.Any:
    global _monitoring_server, _console_monitor
    pool = _monitoring_server_owners if service == "server" else _console_monitor_owners
    with _monitoring_lock:
        inst = _monitoring_server if service == "server" else _console_monitor
        if inst is None:
            inst = factory()
            inst.start()
            if service == "server":
                _monitoring_server = inst
            else:
                _console_monitor = inst
        else:
            inst.start()
        _acquire_owner_lease(pool, owner, service)
        return inst


def start_monitoring_server(
    prometheus_port: int = 8000,
    dashboard_port: int | None = None,
    update_interval: float = 1.0,
    *,
    enable_prometheus: bool = True,
    eyvan_exporter: EyvanMetricsExporter | None = None,
    eyvan_update_interval: float | None = None,
    owner: object | None = None,
) -> eSurgeMonitoringServer:
    """Start (or reuse) the global monitoring server and acquire an owner lease."""
    kw: dict[str, tp.Any] = {
        "prometheus_port": prometheus_port,
        "dashboard_port": dashboard_port,
        "update_interval": update_interval,
        **({"enable_prometheus": False} if not enable_prometheus else {}),
        **({"eyvan_exporter": eyvan_exporter} if eyvan_exporter is not None else {}),
        **({"eyvan_update_interval": eyvan_update_interval} if eyvan_update_interval is not None else {}),
    }
    return _start_singleton("server", lambda: eSurgeMonitoringServer(**kw), owner)


def _pop_stale_or_get_live_eyvan(
    owner_key: int | None, owner: object | None
) -> tuple[_EyvanTrackerHandle | None, _EyvanTrackerHandle | None]:
    if (existing := _eyvan_trackers.get(owner_key)) is None:
        return None, None
    _tok, handle, fin = existing
    if (owner is None or fin is None or fin.alive) and not handle.exporter.closed:
        return handle, None
    _detach_finalizer(_eyvan_trackers.pop(owner_key, None))
    return None, handle


def start_eyvan_tracking(
    name: str | None = None,
    *,
    project: str | None = None,
    group: str | None = None,
    tags: tp.Iterable[str] | None = None,
    uri: str | None = None,
    run_id: str | None = None,
    update_interval: float = 5.0,
    flush_interval_s: float = 5.0,
    prefix: str = "esurge/",
    config: tp.Mapping[str, tp.Any] | None = None,
    run: tp.Any | None = None,
    owner: object | None = None,
    run_owner: str | None = None,
    visibility: str | None = None,
    experiment: str | None = None,
) -> EyvanMetricsExporter:
    """Start an owner-scoped Eyvan metrics tracking exporter and polling loop."""
    interval, owner_key = (
        _require_positive_finite(update_interval, "update_interval"),
        (None if owner is None else id(owner)),
    )
    with _monitoring_lock:
        live, stale = _pop_stale_or_get_live_eyvan(owner_key, owner)
        if live is not None:
            live.start()
            return live.exporter
    if stale is not None:
        stale.stop()

    exporter = EyvanMetricsExporter(
        name=name,
        project=project,
        group=group,
        tags=tags,
        uri=uri,
        run_id=run_id,
        flush_interval_s=flush_interval_s,
        prefix=prefix,
        config=config,
        run=run,
        owner=run_owner,
        visibility=visibility,
        experiment=experiment,
    )
    handle = _EyvanTrackerHandle(exporter=exporter, update_interval=interval)
    try:
        handle.start()
    except BaseException:
        handle.stop()
        raise

    token = object()
    fin = _make_gc_finalizer(owner, owner_key, token, "eyvan") if owner is not None else None
    with _monitoring_lock:
        live, replaced = _pop_stale_or_get_live_eyvan(owner_key, owner)
        if live is not None:
            if fin is not None:
                fin.detach()
            existing_exporter = live.exporter
        else:
            existing_exporter, _eyvan_trackers[owner_key] = None, (token, handle, fin)
    if existing_exporter is not None:
        handle.stop()
        return existing_exporter
    if replaced is not None:
        replaced.stop()
    return exporter


def start_console_monitor(refresh_rate: float = 1.0, *, owner: object | None = None) -> RichConsoleMonitor:
    """Start (or reuse) the global Rich console monitor and acquire an owner lease."""
    return _start_singleton("console", lambda: RichConsoleMonitor(refresh_rate=refresh_rate), owner)


def stop_monitoring(*, owner: object | None = None) -> None:
    """Stop all monitoring services, or release only one owner's leases."""
    eyvan_to_stop: list[_EyvanTrackerHandle] = []
    with _monitoring_lock:
        owner_key = None if owner is None else id(owner)
        stop_flags = {
            "server": owner is None or owner_key in _monitoring_server_owners,
            "console": owner is None or owner_key in _console_monitor_owners,
        }
        for pool in (_monitoring_server_owners, _console_monitor_owners):
            for k in list(pool) if owner is None else [owner_key]:
                _detach_finalizer(pool.pop(k, None))
        for k in list(_eyvan_trackers) if owner is None else [owner_key]:
            if (entry := _eyvan_trackers.pop(k, None)) is not None:
                _detach_finalizer(entry)
                eyvan_to_stop.append(entry[1])
        for svc, should_stop in stop_flags.items():
            if should_stop:
                _stop_singleton_if_empty(svc)
    for handle in eyvan_to_stop:
        handle.stop()
