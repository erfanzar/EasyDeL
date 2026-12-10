# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Engine-agnostic HTTP/JSON & Prometheus telemetry parser for inference replicas.

Supports EasyDeL ``eSurge`` (both main-port JSON ``/metrics`` + ``/health`` and
Prometheus ``eSurgeMonitoringServer`` metrics), ``vLLM`` Prometheus ``/metrics``,
and ``SGLang`` Prometheus ``/metrics`` with zero imports from any inference
framework.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)\b"
)


@dataclass(frozen=True, slots=True)
class ReplicaTelemetrySample:
    """Normalized load, KV-cache, and latency snapshot for one inference replica."""

    running_requests: int = 0
    waiting_requests: int = 0
    kv_cache_utilization: float | None = None
    active_tokens: int = 0
    tokens_per_second: float | None = None
    engine_cache_hit_rate: float | None = None
    ttft_ms_ewma: float | None = None
    tpot_ms_ewma: float | None = None
    max_generation_slots: int | None = None
    ready: bool = True
    observed_at: datetime | None = None
    # Raw cumulative counters for delta-rate computation across consecutive scrapes.
    raw_ttft_sum_s: float | None = None
    raw_ttft_count: float | None = None
    raw_tpot_sum_s: float | None = None
    raw_tpot_count: float | None = None
    raw_prefix_hits: float | None = None
    raw_prefix_queries: float | None = None
    raw_gen_tokens: float | None = None


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _nonneg_int(value: Any, default: int = 0) -> int:
    f = _finite_float(value)
    if f is None:
        return default
    return max(0, round(f))


def _clamp_ratio(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    if value > 1.0 and value <= 100.0:
        # Some exporters report percentages 0..100 rather than 0..1.
        value = value / 100.0
    return min(1.0, max(0.0, value))


def parse_prometheus_text(text: str) -> dict[str, float]:
    """Sum numeric gauge/counter values per Prometheus metric name across label sets."""

    totals: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if match is None:
            continue
        name, _labels, raw_val = match.groups()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


def _delta_ratio(
    curr_num: float | None,
    curr_den: float | None,
    prev_num: float | None,
    prev_den: float | None,
) -> float | None:
    if curr_num is None or curr_den is None:
        return None
    if prev_num is not None and prev_den is not None:
        dn = curr_num - prev_num
        dd = curr_den - prev_den
        if dn >= 0.0 and dd > 0.0:
            return dn / dd
    if curr_den > 0.0 and curr_num >= 0.0:
        return curr_num / curr_den
    return None


_NON_READY_STATUSES = frozenset(
    {
        "starting",
        "initializing",
        "loading",
        "warming",
        "not_ready",
        "unready",
        "error",
        "failed",
        "shutting_down",
        "draining",
        "unhealthy",
    }
)


def _payload_indicates_not_ready(doc: dict[str, Any]) -> bool:
    status = str(doc.get("status") or "").strip().lower()
    if status in _NON_READY_STATUSES:
        return True
    if doc.get("ready") is False or doc.get("healthy") is False:
        return True
    return False


def _parse_esurge_json(
    payload: dict[str, Any],
    *,
    health_payload: dict[str, Any] | None = None,
    observed_at: datetime | None = None,
) -> ReplicaTelemetrySample:
    ready = not _payload_indicates_not_ready(payload)

    running = _nonneg_int(payload.get("active_requests"), 0)
    waiting = 0
    active_tokens = 0
    tps = _finite_float(payload.get("average_tokens_per_second"))
    hit_rates: list[float] = []
    ttfts_ms: list[float] = []
    kv_ratios: list[float] = []
    agg_running = 0
    agg_tps = 0.0
    has_engine_metrics = False

    engine_metrics = payload.get("engine_metrics")
    if isinstance(engine_metrics, dict):
        for entry in engine_metrics.values():
            if not isinstance(entry, dict):
                continue
            has_engine_metrics = True
            agg_running += _nonneg_int(entry.get("running_requests"), 0)
            waiting += _nonneg_int(entry.get("waiting_requests"), 0)
            phase = entry.get("phase")
            if isinstance(phase, dict):
                active_tokens += _nonneg_int(phase.get("prefill_tokens"), 0) + _nonneg_int(phase.get("decode_tokens"), 0)
            agg = entry.get("aggregate")
            if isinstance(agg, dict):
                hit = _finite_float(agg.get("token_cache_hit_rate"))
                if hit is None:
                    hit = _finite_float(agg.get("cache_hit_rate"))
                if hit is not None:
                    clamped = _clamp_ratio(hit)
                    if clamped is not None:
                        hit_rates.append(clamped)
                ttft_s = _finite_float(agg.get("ttft_p50_s"))
                if ttft_s is None:
                    ttft_s = _finite_float(agg.get("mean_ttft_s"))
                if ttft_s is not None and ttft_s >= 0.0:
                    ttfts_ms.append(ttft_s * 1000.0)
                out_tps = _finite_float(agg.get("output_tps"))
                if out_tps is None:
                    out_tps = _finite_float(agg.get("decode_tps"))
                if out_tps is not None and out_tps >= 0.0:
                    agg_tps += out_tps
            used = _finite_float(entry.get("cache_pages_used"))
            total = _finite_float(entry.get("cache_pages_total"))
            if used is not None and total is not None and total > 0.0:
                kv_ratios.append(min(1.0, max(0.0, used / total)))
            else:
                direct_kv = _finite_float(entry.get("kv_cache_utilization"))
                if direct_kv is not None:
                    clamped_kv = _clamp_ratio(direct_kv)
                    if clamped_kv is not None:
                        kv_ratios.append(clamped_kv)

    if has_engine_metrics:
        running = max(running, agg_running)
        if agg_tps > 0.0:
            tps = agg_tps

    max_slots: int | None = None
    if isinstance(health_payload, dict):
        if _payload_indicates_not_ready(health_payload):
            ready = False
        running = max(running, _nonneg_int(health_payload.get("running_requests"), 0))
        waiting = max(waiting, _nonneg_int(health_payload.get("pending_requests"), 0))
        slots_max = _nonneg_int(health_payload.get("max_generation_slots"), 0)
        if slots_max > 0:
            max_slots = slots_max

    return ReplicaTelemetrySample(
        running_requests=running,
        waiting_requests=waiting,
        kv_cache_utilization=(sum(kv_ratios) / len(kv_ratios)) if kv_ratios else None,
        active_tokens=active_tokens,
        tokens_per_second=tps,
        engine_cache_hit_rate=(sum(hit_rates) / len(hit_rates)) if hit_rates else None,
        ttft_ms_ewma=(sum(ttfts_ms) / len(ttfts_ms)) if ttfts_ms else None,
        max_generation_slots=max_slots,
        ready=ready,
        observed_at=observed_at,
    )


def _first_metric(metrics: dict[str, float], *names: str) -> float | None:
    for name in names:
        if name in metrics:
            return metrics[name]
    return None


def _parse_prometheus_metrics(
    metrics: dict[str, float],
    *,
    prev: ReplicaTelemetrySample | None = None,
    observed_at: datetime | None = None,
) -> ReplicaTelemetrySample:
    running = _nonneg_int(
        _first_metric(
            metrics,
            "esurge_running_requests",
            "vllm:num_requests_running",
            "sglang:num_running_reqs",
        ),
        0,
    )
    waiting = _nonneg_int(
        _first_metric(
            metrics,
            "esurge_waiting_requests",
            "vllm:num_requests_waiting",
            "sglang:num_queue_reqs",
        ),
        0,
    )
    active_tokens = _nonneg_int(
        _first_metric(
            metrics,
            "esurge_scheduled_tokens",
            "esurge_batch_size",
            "sglang:num_used_tokens",
        ),
        0,
    )

    kv_util: float | None = None
    pages_used = metrics.get("esurge_cache_pages_used")
    pages_total = metrics.get("esurge_cache_pages_total")
    if pages_used is not None and pages_total is not None and pages_total > 0.0:
        kv_util = min(1.0, max(0.0, pages_used / pages_total))
    else:
        kv_raw = _first_metric(
            metrics,
            "vllm:kv_cache_usage_perc",
            "vllm:gpu_cache_usage_perc",
            "sglang:token_usage",
        )
        kv_util = _clamp_ratio(kv_raw)

    raw_prefix_hits = _first_metric(metrics, "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")
    raw_prefix_queries = _first_metric(metrics, "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
    direct_hit = _first_metric(metrics, "esurge_cache_hit_rate", "sglang:cache_hit_rate")
    hit_rate = _clamp_ratio(direct_hit)
    if hit_rate is None:
        hit_rate = _clamp_ratio(
            _delta_ratio(
                raw_prefix_hits,
                raw_prefix_queries,
                None if prev is None else prev.raw_prefix_hits,
                None if prev is None else prev.raw_prefix_queries,
            )
        )

    raw_ttft_sum = _first_metric(
        metrics,
        "esurge_time_to_first_token_seconds_sum",
        "vllm:time_to_first_token_seconds_sum",
        "sglang:time_to_first_token_seconds_sum",
    )
    raw_ttft_count = _first_metric(
        metrics,
        "esurge_time_to_first_token_seconds_count",
        "vllm:time_to_first_token_seconds_count",
        "sglang:time_to_first_token_seconds_count",
    )
    ttft_s = _delta_ratio(
        raw_ttft_sum,
        raw_ttft_count,
        None if prev is None else prev.raw_ttft_sum_s,
        None if prev is None else prev.raw_ttft_count,
    )
    ttft_ms = None if ttft_s is None else ttft_s * 1000.0

    raw_tpot_sum = _first_metric(
        metrics,
        "vllm:time_per_output_token_seconds_sum",
        "sglang:inter_token_latency_seconds_sum",
    )
    raw_tpot_count = _first_metric(
        metrics,
        "vllm:time_per_output_token_seconds_count",
        "sglang:inter_token_latency_seconds_count",
    )
    tpot_s = _delta_ratio(
        raw_tpot_sum,
        raw_tpot_count,
        None if prev is None else prev.raw_tpot_sum_s,
        None if prev is None else prev.raw_tpot_count,
    )
    tpot_ms = None if tpot_s is None else tpot_s * 1000.0

    raw_gen_tokens = _first_metric(metrics, "vllm:generation_tokens_total")
    tps = _first_metric(metrics, "esurge_tokens_per_second", "sglang:gen_throughput")
    if (
        tps is None
        and raw_gen_tokens is not None
        and prev is not None
        and prev.raw_gen_tokens is not None
        and observed_at is not None
        and prev.observed_at is not None
    ):
        dt = (observed_at - prev.observed_at).total_seconds()
        if dt > 0.0 and raw_gen_tokens >= prev.raw_gen_tokens:
            tps = (raw_gen_tokens - prev.raw_gen_tokens) / dt

    return ReplicaTelemetrySample(
        running_requests=running,
        waiting_requests=waiting,
        kv_cache_utilization=kv_util,
        active_tokens=active_tokens,
        tokens_per_second=tps,
        engine_cache_hit_rate=hit_rate,
        ttft_ms_ewma=ttft_ms,
        tpot_ms_ewma=tpot_ms,
        ready=True,
        observed_at=observed_at,
        raw_ttft_sum_s=raw_ttft_sum,
        raw_ttft_count=raw_ttft_count,
        raw_tpot_sum_s=raw_tpot_sum,
        raw_tpot_count=raw_tpot_count,
        raw_prefix_hits=raw_prefix_hits,
        raw_prefix_queries=raw_prefix_queries,
        raw_gen_tokens=raw_gen_tokens,
    )


def merge_telemetry_samples(
    primary: ReplicaTelemetrySample,
    secondary: ReplicaTelemetrySample | None,
) -> ReplicaTelemetrySample:
    """Merge a primary scrape (e.g. JSON ``/metrics``) with secondary Prometheus scrape."""

    if secondary is None:
        return primary
    return ReplicaTelemetrySample(
        running_requests=max(primary.running_requests, secondary.running_requests),
        waiting_requests=max(primary.waiting_requests, secondary.waiting_requests),
        kv_cache_utilization=(
            secondary.kv_cache_utilization if primary.kv_cache_utilization is None else primary.kv_cache_utilization
        ),
        active_tokens=max(primary.active_tokens, secondary.active_tokens),
        tokens_per_second=(
            secondary.tokens_per_second if primary.tokens_per_second is None else primary.tokens_per_second
        ),
        engine_cache_hit_rate=(
            secondary.engine_cache_hit_rate if primary.engine_cache_hit_rate is None else primary.engine_cache_hit_rate
        ),
        ttft_ms_ewma=secondary.ttft_ms_ewma if primary.ttft_ms_ewma is None else primary.ttft_ms_ewma,
        tpot_ms_ewma=secondary.tpot_ms_ewma if primary.tpot_ms_ewma is None else primary.tpot_ms_ewma,
        max_generation_slots=primary.max_generation_slots or secondary.max_generation_slots,
        ready=primary.ready and secondary.ready,
        observed_at=primary.observed_at or secondary.observed_at,
        raw_ttft_sum_s=secondary.raw_ttft_sum_s if primary.raw_ttft_sum_s is None else primary.raw_ttft_sum_s,
        raw_ttft_count=secondary.raw_ttft_count if primary.raw_ttft_count is None else primary.raw_ttft_count,
        raw_tpot_sum_s=secondary.raw_tpot_sum_s if primary.raw_tpot_sum_s is None else primary.raw_tpot_sum_s,
        raw_tpot_count=secondary.raw_tpot_count if primary.raw_tpot_count is None else primary.raw_tpot_count,
        raw_prefix_hits=secondary.raw_prefix_hits if primary.raw_prefix_hits is None else primary.raw_prefix_hits,
        raw_prefix_queries=(
            secondary.raw_prefix_queries if primary.raw_prefix_queries is None else primary.raw_prefix_queries
        ),
        raw_gen_tokens=secondary.raw_gen_tokens if primary.raw_gen_tokens is None else primary.raw_gen_tokens,
    )


def parse_replica_telemetry(
    *,
    content_type: str,
    body: str,
    health_body: str | None = None,
    prev_sample: ReplicaTelemetrySample | None = None,
    observed_at: datetime | None = None,
) -> ReplicaTelemetrySample:
    """Auto-detect JSON (eSurge) vs Prometheus text and parse normalized telemetry."""

    health_json: dict[str, Any] | None = None
    if health_body:
        try:
            decoded_health = json.loads(health_body)
            if isinstance(decoded_health, dict):
                health_json = decoded_health
        except json.JSONDecodeError:
            health_json = None

    trimmed = body.lstrip()
    is_json = "application/json" in content_type.lower() or trimmed.startswith("{")
    if is_json and trimmed:
        try:
            decoded = json.loads(trimmed)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            return _parse_esurge_json(decoded, health_payload=health_json, observed_at=observed_at)

    prom = parse_prometheus_text(body)
    sample = _parse_prometheus_metrics(prom, prev=prev_sample, observed_at=observed_at)
    if health_json is not None:
        health_sample = _parse_esurge_json({}, health_payload=health_json, observed_at=observed_at)
        return merge_telemetry_samples(sample, health_sample)
    return sample


__all__ = (
    "ReplicaTelemetrySample",
    "merge_telemetry_samples",
    "parse_prometheus_text",
    "parse_replica_telemetry",
)
