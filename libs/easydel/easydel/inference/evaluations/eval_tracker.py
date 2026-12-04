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

"""Optional live metric reporting for EasyDeL evaluations via ``eyvan.track``.

Streams real-time per-benchmark progress, intermediate completion/trial counts,
throughput, and final evaluation scores to an Eyvan tracking store (indexed live
by ``eyvan-tracker`` and ``eyvan dashboard``).

Design guarantees:
- Standard library top-level imports only (never pulls in JAX or heavy runtimes).
- Zero new ``os.environ`` knobs — every option flows through explicit arguments
  or ``EvalKwargs``.
- Monitoring never breaks an evaluation run: missing ``eyvan`` installations,
  unreachable ``eyvan_track_url`` endpoints, or read-only storage degrade
  cleanly into a silent no-op.
"""

from __future__ import annotations

import collections.abc
import json
import math
import threading
import typing as tp
import urllib.error
import urllib.request

from eformer.loggings import get_logger

logger = get_logger("EvalTracker")

_DEFAULT_EVAL_PROJECT = "easydel-eval"
_DEFAULT_EVAL_TAGS: tuple[str, ...] = ("EasyDeL", "Eval")
_HTTP_SCHEMES = ("http://", "https://")


def _is_finite_number(value: tp.Any) -> bool:
    """Return ``True`` when *value* is a finite ``int`` or ``float`` (excluding ``bool``)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, int | float) and math.isfinite(float(value))


def _resolve_store_uri_from_tracker_url(url: str, *, timeout_s: float = 2.0) -> str | None:
    """Discover the underlying tracking store URI from a live ``eyvan-tracker`` HTTP server.

    Queries ``GET <url>/api/v1/tracking/health`` and extracts the ``"store"``
    field (e.g. ``file:///...`` or ``gs://...``). Returns ``None`` if the server
    is unreachable or does not expose a non-HTTP store URI.

    Args:
        url: HTTP or HTTPS base URL of a running ``eyvan-tracker`` server.
        timeout_s: Socket timeout in seconds for the health probe.

    Returns:
        Store URI string if discovered, otherwise ``None``.
    """
    base = url.strip().rstrip("/")
    if not base:
        return None
    health_url = base if base.endswith("/api/v1/tracking/health") else f"{base}/api/v1/tracking/health"
    req = urllib.request.Request(health_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError, TypeError) as exc:
        logger.debug("Unable to reach eyvan-tracker at %s (%s); skipping remote store resolution.", health_url, exc)
        return None
    if not isinstance(payload, dict):
        return None
    store = payload.get("store")
    if isinstance(store, str) and store.strip() and not store.strip().startswith(_HTTP_SCHEMES):
        return store.strip()
    return None


def _extract_numeric_metrics(payload: tp.Mapping[str, tp.Any], *, prefix: str) -> dict[str, float]:
    """Flatten top-level numeric fields from a benchmark summary dict with a metric prefix."""
    out: dict[str, float] = {}
    for key, value in payload.items():
        if _is_finite_number(value):
            metric_key = key if key.startswith("eval/") else f"{prefix}{key}"
            out[metric_key] = float(value)
    return out


class EvalTracker:
    """Lightweight, fail-safe live metric reporter backed by :class:`eyvan.track.EyvanTracker`.

    Args:
        enabled: Activate Eyvan metric streaming when ``True``. Defaults to ``False``.
        name: Optional human-readable Eyvan run name.
        experiment: Optional Eyvan experiment name or ID to attach the run to.
        group: Optional Eyvan run group label.
        tags: Optional iterable of tags merged with ``("EasyDeL", "Eval")``.
        project: Eyvan project slug (defaults to ``"easydel-eval"``).
        url: Optional ``eyvan-tracker`` HTTP URL (``http://...``) or store URI
            (``gs://...``, ``file://...``, or local path). When an HTTP URL is
            provided, the underlying store URI is resolved from
            ``/api/v1/tracking/health``; if unreachable, tracking degrades cleanly.
        uri: Optional explicit Eyvan store URI (takes precedence over ``url``).
        owner: Optional researcher/owner attribution for the Eyvan run.
        visibility: Optional run visibility (``"private"``, ``"shared"``, or ``"team"``).
        config: Optional metadata mapping recorded on the Eyvan run config.
        flush_interval_s: Background segment flush cadence in seconds.
        tracker: Optional pre-built ``eyvan.track.EyvanTracker``-compatible object
            (primarily for dependency injection and testing).
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        name: str | None = None,
        experiment: str | None = None,
        group: str | None = None,
        tags: collections.abc.Iterable[str] | None = None,
        project: str | None = None,
        url: str | None = None,
        uri: str | None = None,
        owner: str | None = None,
        visibility: str | None = None,
        config: collections.abc.Mapping[str, tp.Any] | None = None,
        flush_interval_s: float = 2.0,
        tracker: tp.Any | None = None,
    ) -> None:
        self._requested_enabled = bool(enabled)
        self._name = name
        self._experiment = experiment
        self._group = group
        self._tags = tuple(str(t) for t in tags) if tags is not None else ()
        self._project = (project or _DEFAULT_EVAL_PROJECT).strip() or _DEFAULT_EVAL_PROJECT
        self._url = url.strip() if isinstance(url, str) and url.strip() else None
        self._uri = uri.strip() if isinstance(uri, str) and uri.strip() else None
        self._owner = owner
        self._visibility = visibility
        self._config = dict(config) if isinstance(config, collections.abc.Mapping) else {}
        self._flush_interval_s = float(flush_interval_s) if flush_interval_s > 0 else 2.0

        self._tracker: tp.Any | None = tracker
        self._owns_tracker: bool = tracker is None
        self._disabled: bool = not self._requested_enabled and tracker is None
        self._closed: bool = False
        self._step: int = 0
        self._lock = threading.Lock()
        self._benchmark_scores: dict[str, dict[str, float]] = {}

        if not self._disabled and self._tracker is None:
            self._initialize_tracker()

    @property
    def enabled(self) -> bool:
        """Return ``True`` if a live Eyvan tracker is active and open."""
        return not self._disabled and not self._closed and self._tracker is not None

    @property
    def tracker(self) -> tp.Any | None:
        """Return the underlying :class:`eyvan.track.EyvanTracker` instance, if active."""
        return self._tracker

    def _resolve_target_uri(self) -> tuple[bool, str | None]:
        """Resolve ``(ok, store_uri)`` from explicit ``uri`` or ``url`` arguments."""
        raw_target = self._uri or self._url
        if raw_target is None:
            return True, None
        if raw_target.startswith(_HTTP_SCHEMES):
            resolved = _resolve_store_uri_from_tracker_url(raw_target)
            if resolved is None:
                logger.warning(
                    "Eyvan tracker URL %s is unavailable or did not report a store URI; "
                    "continuing evaluation without live Eyvan tracking.",
                    raw_target,
                )
                return False, None
            return True, resolved
        return True, raw_target

    def _initialize_tracker(self) -> None:
        """Lazily construct an :class:`eyvan.track.EyvanTracker` without failing on missing deps."""
        ok, resolved_uri = self._resolve_target_uri()
        if not ok:
            self._disabled = True
            return

        try:
            from eyvan.track import EyvanTracker
        except ImportError:
            logger.warning("`eyvan` is not installed; continuing evaluation without Eyvan tracking.")
            self._disabled = True
            return

        try:
            from easydel.utils.eyvan_helpers import _ensure_local_eyvan_store_writable

            _ensure_local_eyvan_store_writable(resolved_uri, project=self._project, org="default")
        except Exception as exc:
            logger.warning("Eyvan tracking store is not writable (%s); disabling eval tracking.", exc)
            self._disabled = True
            return

        try:
            tracker = EyvanTracker(
                enabled=True,
                uri=resolved_uri,
                project=self._project,
                name=self._name,
                group=self._group,
                owner=self._owner,
                visibility=self._visibility,
                experiment=self._experiment,
                tags=self._tags,
                default_tags=_DEFAULT_EVAL_TAGS,
                config=self._config,
                flush_interval_s=self._flush_interval_s,
            )
            run = tracker.ensure_run()
            if run is None:
                self._disabled = True
                return
            self._tracker = tracker
        except Exception as exc:
            logger.warning("Failed to initialize Eyvan eval tracker (%s); continuing without tracking.", exc)
            self._disabled = True

    def _next_step(self, step: int | None) -> int:
        with self._lock:
            if step is not None:
                step_int = max(0, int(step))
                self._step = max(self._step, step_int)
                return step_int
            self._step += 1
            return self._step

    def log_progress(
        self,
        benchmark: str,
        *,
        completed: int,
        total: int,
        step: int | None = None,
        metrics: collections.abc.Mapping[str, tp.Any] | None = None,
    ) -> None:
        """Log intermediate completion or trial progress for a running benchmark.

        Args:
            benchmark: Canonical benchmark identifier.
            completed: Number of completed samples or trials so far.
            total: Total expected samples or trials.
            step: Optional explicit monotonic step index.
            metrics: Optional extra numeric metrics (e.g. ``agg_tok_per_s``,
                ``pass_rate``, ``trunc_pct``).
        """
        if not self.enabled:
            return
        prefix = f"eval/{benchmark}/"
        payload: dict[str, float] = {
            f"{prefix}completed": float(max(0, int(completed))),
            f"{prefix}total": float(max(0, int(total))),
            f"{prefix}progress_pct": round(100.0 * completed / total, 2) if total > 0 else 0.0,
        }
        if isinstance(metrics, collections.abc.Mapping):
            payload.update(_extract_numeric_metrics(metrics, prefix=prefix))
        step_int = self._next_step(step)
        try:
            self._tracker.log_metrics(payload, step=step_int)
        except Exception as exc:
            logger.debug("EvalTracker.log_progress failed for %s: %s", benchmark, exc)

    def log_benchmark_result(
        self,
        benchmark: str,
        summary: collections.abc.Mapping[str, tp.Any],
        *,
        step: int | None = None,
    ) -> None:
        """Log final benchmark scores to both scalar series and run summary.

        Args:
            benchmark: Canonical benchmark identifier.
            summary: Benchmark result dictionary containing numeric scores.
            step: Optional explicit monotonic step index.
        """
        if not self.enabled or not isinstance(summary, collections.abc.Mapping):
            return
        prefix = f"eval/{benchmark}/"
        scalars = _extract_numeric_metrics(summary, prefix=prefix)
        if not scalars:
            return
        self._benchmark_scores[benchmark] = dict(scalars)
        step_int = self._next_step(step)
        try:
            self._tracker.log_metrics(scalars, step=step_int)
            if hasattr(self._tracker, "log_eval_summary"):
                self._tracker.log_eval_summary(scalars)
            elif hasattr(self._tracker, "log_summary"):
                self._tracker.log_summary(scalars)
            run = getattr(self._tracker, "active_run", None)
            if run is not None and hasattr(run, "flush"):
                run.flush()
        except Exception as exc:
            logger.debug("EvalTracker.log_benchmark_result failed for %s: %s", benchmark, exc)

    def log_lm_eval_results(
        self,
        results: collections.abc.Mapping[str, tp.Any],
        *,
        step: int | None = None,
    ) -> None:
        """Log all numeric task metrics from an ``lm-evaluation-harness`` result dict.

        Args:
            results: Dictionary returned by ``lm_eval.evaluator.simple_evaluate``.
            step: Optional explicit monotonic step index.
        """
        if not self.enabled or not isinstance(results, collections.abc.Mapping):
            return
        task_results = results.get("results")
        if not isinstance(task_results, collections.abc.Mapping):
            return
        for task_name, metrics in task_results.items():
            if not isinstance(metrics, collections.abc.Mapping):
                continue
            cleaned: dict[str, float] = {}
            for metric_name, val in metrics.items():
                if _is_finite_number(val):
                    clean_metric = str(metric_name).split(",", 1)[0]
                    cleaned[clean_metric] = float(val)
            if cleaned:
                self.log_benchmark_result(str(task_name), cleaned, step=step)

    def log_final_summary(self, extra_summary: collections.abc.Mapping[str, tp.Any] | None = None) -> None:
        """Write final aggregate summary metrics before closing the tracker."""
        if not self.enabled:
            return
        merged: dict[str, tp.Any] = {"eval/num_benchmarks_logged": len(self._benchmark_scores)}
        for bench_metrics in self._benchmark_scores.values():
            merged.update(bench_metrics)
        if isinstance(extra_summary, collections.abc.Mapping):
            for key, val in extra_summary.items():
                if _is_finite_number(val) or isinstance(val, str | bool):
                    merged[str(key)] = val
        try:
            if hasattr(self._tracker, "log_summary"):
                self._tracker.log_summary(merged)
            if hasattr(self._tracker, "log_final_summary"):
                self._tracker.log_final_summary(final_step=self._step, final_eval_metrics=merged)
        except Exception as exc:
            logger.debug("EvalTracker.log_final_summary failed: %s", exc)

    def close(self, status: str = "finished") -> None:
        """Flush and close the underlying Eyvan tracking run idempotently."""
        if self._closed:
            return
        self._closed = True
        if self._tracker is None:
            return
        try:
            if self._owns_tracker and hasattr(self._tracker, "close"):
                self._tracker.close(status=status)
            else:
                run = getattr(self._tracker, "active_run", None)
                if run is not None and hasattr(run, "flush"):
                    run.flush()
        except Exception as exc:
            logger.debug("EvalTracker.close failed: %s", exc)

    def __enter__(self) -> EvalTracker:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: tp.Any,
    ) -> None:
        del exc, tb
        status = "finished" if exc_type is None else ("aborted" if issubclass(exc_type, KeyboardInterrupt) else "failed")
        self.log_final_summary()
        self.close(status=status)


def create_eval_tracker_from_config(
    eval_config: collections.abc.Mapping[str, tp.Any] | None,
    *,
    model_name: str | None = None,
    tasks: collections.abc.Sequence[tp.Any] = (),
) -> EvalTracker:
    """Build an :class:`EvalTracker` from an eLarge ``eval`` config mapping.

    Tracking is activated only when ``use_eyvan_track=True`` (or when
    ``use_eyvan_track`` is unset and an explicit ``eyvan_track_url`` or
    ``eyvan_track_uri`` is provided). Explicit ``use_eyvan_track=False`` always
    disables tracking.

    Args:
        eval_config: Merged ``EvalKwargs`` mapping.
        model_name: Optional evaluated model identifier stored in run config.
        tasks: Sequence of requested evaluation tasks stored in run config.

    Returns:
        Configured :class:`EvalTracker` instance (active or graceful no-op).
    """
    cfg = dict(eval_config or {})
    raw_enabled = cfg.get("use_eyvan_track")
    url = cfg.get("eyvan_track_url")
    uri = cfg.get("eyvan_track_uri")

    if raw_enabled is False:
        enabled = False
    elif raw_enabled is True:
        enabled = True
    else:
        enabled = bool((isinstance(url, str) and url.strip()) or (isinstance(uri, str) and uri.strip()))

    run_config: dict[str, tp.Any] = {
        "tasks": [t if isinstance(t, str) else str(t) for t in tasks],
    }
    if model_name:
        run_config["model"] = str(model_name)
    for key in ("reasoning_effort", "k", "max_tokens", "temperature", "top_p", "agent", "concurrency", "limit"):
        if cfg.get(key) is not None:
            run_config[key] = cfg[key]

    return EvalTracker(
        enabled=enabled,
        name=cfg.get("eyvan_track_name"),
        experiment=cfg.get("eyvan_track_experiment"),
        group=cfg.get("eyvan_track_group"),
        tags=cfg.get("eyvan_track_tags"),
        project=cfg.get("eyvan_track_project"),
        url=url,
        uri=uri,
        owner=cfg.get("eyvan_track_owner"),
        visibility=cfg.get("eyvan_track_visibility"),
        config=run_config,
        flush_interval_s=float(cfg.get("eyvan_track_flush_interval_s") or 2.0),
    )


__all__ = (
    "EvalTracker",
    "create_eval_tracker_from_config",
)
