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

"""Fail-safe live metric reporting for EasyDeL evaluations via ``eyvan.track``."""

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
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(float(value))


def _resolve_store_uri_from_tracker_url(url: str, *, timeout_s: float = 2.0) -> str | None:
    """Query ``<url>/api/v1/tracking/health`` and extract its non-HTTP ``store`` URI."""
    base = url.strip().rstrip("/")
    if not base:
        return None
    health_url = base if base.endswith("/api/v1/tracking/health") else f"{base}/api/v1/tracking/health"
    try:
        with urllib.request.urlopen(urllib.request.Request(health_url, method="GET"), timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError, TypeError) as exc:
        logger.debug("Unable to reach eyvan-tracker at %s (%s); skipping remote store resolution.", health_url, exc)
        return None
    store = payload.get("store") if isinstance(payload, dict) else None
    if isinstance(store, str) and store.strip() and not store.strip().startswith(_HTTP_SCHEMES):
        return store.strip()
    return None


def _extract_numeric_metrics(payload: tp.Mapping[str, tp.Any], *, prefix: str) -> dict[str, float]:
    return {
        (key if key.startswith("eval/") else f"{prefix}{key}"): float(value)
        for key, value in payload.items()
        if _is_finite_number(value)
    }


class EvalTracker:
    """Lightweight, fail-safe live metric reporter backed by :class:`eyvan.track.EyvanTracker`."""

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
        self._requested_enabled, self._name, self._experiment, self._group = bool(enabled), name, experiment, group
        self._tags = tuple(str(t) for t in tags) if tags is not None else ()
        self._project = (project or _DEFAULT_EVAL_PROJECT).strip() or _DEFAULT_EVAL_PROJECT
        self._url = url.strip() if isinstance(url, str) and url.strip() else None
        self._uri = uri.strip() if isinstance(uri, str) and uri.strip() else None
        self._owner, self._visibility = owner, visibility
        self._config = dict(config) if isinstance(config, collections.abc.Mapping) else {}
        self._flush_interval_s = float(flush_interval_s) if flush_interval_s > 0 else 2.0
        self._tracker, self._owns_tracker = tracker, tracker is None
        self._disabled, self._closed, self._step = (not self._requested_enabled and tracker is None), False, 0
        self._lock, self._benchmark_scores = threading.Lock(), {}
        if not self._disabled and self._tracker is None:
            self._initialize_tracker()

    @property
    def enabled(self) -> bool:
        return not self._disabled and not self._closed and self._tracker is not None

    @property
    def tracker(self) -> tp.Any | None:
        return self._tracker

    def _resolve_target_uri(self) -> tuple[bool, str | None]:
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
            if tracker.ensure_run() is None:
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
        """Log intermediate completion or trial progress for a running benchmark."""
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
        try:
            self._tracker.log_metrics(payload, step=self._next_step(step))
        except Exception as exc:
            logger.debug("EvalTracker.log_progress failed for %s: %s", benchmark, exc)

    def _flush_active_run(self) -> None:
        run = getattr(self._tracker, "active_run", None)
        if run is not None and hasattr(run, "flush"):
            run.flush()

    def log_benchmark_result(
        self, benchmark: str, summary: collections.abc.Mapping[str, tp.Any], *, step: int | None = None
    ) -> None:
        """Log final benchmark scores to both scalar series and run summary."""
        if not self.enabled or not isinstance(summary, collections.abc.Mapping):
            return
        if not (scalars := _extract_numeric_metrics(summary, prefix=f"eval/{benchmark}/")):
            return
        self._benchmark_scores[benchmark] = dict(scalars)
        try:
            self._tracker.log_metrics(scalars, step=self._next_step(step))
            if hasattr(self._tracker, "log_eval_summary"):
                self._tracker.log_eval_summary(scalars)
            elif hasattr(self._tracker, "log_summary"):
                self._tracker.log_summary(scalars)
            self._flush_active_run()
        except Exception as exc:
            logger.debug("EvalTracker.log_benchmark_result failed for %s: %s", benchmark, exc)

    def log_lm_eval_results(self, results: collections.abc.Mapping[str, tp.Any], *, step: int | None = None) -> None:
        """Log all numeric task metrics from an ``lm-evaluation-harness`` result dict."""
        if not self.enabled or not isinstance(results, collections.abc.Mapping):
            return
        task_results = results.get("results")
        if not isinstance(task_results, collections.abc.Mapping):
            return
        for task_name, metrics in task_results.items():
            if isinstance(metrics, collections.abc.Mapping) and (
                cleaned := {str(k).split(",", 1)[0]: float(v) for k, v in metrics.items() if _is_finite_number(v)}
            ):
                self.log_benchmark_result(str(task_name), cleaned, step=step)

    def log_final_summary(self, extra_summary: collections.abc.Mapping[str, tp.Any] | None = None) -> None:
        """Write final aggregate summary metrics before closing the tracker."""
        if not self.enabled:
            return
        merged: dict[str, tp.Any] = {"eval/num_benchmarks_logged": len(self._benchmark_scores)}
        for bench_metrics in self._benchmark_scores.values():
            merged.update(bench_metrics)
        if isinstance(extra_summary, collections.abc.Mapping):
            merged.update(
                {str(k): v for k, v in extra_summary.items() if _is_finite_number(v) or isinstance(v, str | bool)}
            )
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
                self._flush_active_run()
        except Exception as exc:
            logger.debug("EvalTracker.close failed: %s", exc)

    def __enter__(self) -> EvalTracker:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: tp.Any) -> None:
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
    """Build an :class:`EvalTracker` from an eLarge ``eval`` config mapping."""
    cfg = dict(eval_config or {})
    raw_enabled, url, uri = cfg.get("use_eyvan_track"), cfg.get("eyvan_track_url"), cfg.get("eyvan_track_uri")
    enabled = (
        bool(raw_enabled)
        if isinstance(raw_enabled, bool)
        else bool((isinstance(url, str) and url.strip()) or (isinstance(uri, str) and uri.strip()))
    )

    run_config: dict[str, tp.Any] = {"tasks": [t if isinstance(t, str) else str(t) for t in tasks]}
    if model_name:
        run_config["model"] = str(model_name)
    for key in ("reasoning_effort", "k", "max_tokens", "temperature", "top_p", "agent", "concurrency", "limit"):
        if cfg.get(key) is not None:
            run_config[key] = cfg[key]

    return EvalTracker(
        enabled=enabled,
        url=url,
        uri=uri,
        config=run_config,
        flush_interval_s=float(cfg.get("eyvan_track_flush_interval_s") or 2.0),
        **{
            k: cfg.get(f"eyvan_track_{k}")
            for k in ("name", "experiment", "group", "tags", "project", "owner", "visibility")
        },
    )


__all__ = (
    "EvalTracker",
    "create_eval_tracker_from_config",
)
