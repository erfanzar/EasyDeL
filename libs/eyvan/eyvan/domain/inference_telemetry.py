# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Engine-agnostic HTTP/JSON & Prometheus telemetry parser for inference replicas."""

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
    raw_ttft_sum_s: float | None = None
    raw_ttft_count: float | None = None
    raw_tpot_sum_s: float | None = None
    raw_tpot_count: float | None = None
    raw_prefix_hits: float | None = None
    raw_prefix_queries: float | None = None
    raw_gen_tokens: float | None = None
    # Separate evidence from numeric defaults consumed by the live controller.
    observed_metrics: frozenset[str] = frozenset()


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _first_finite(doc: dict[str, Any], *keys: str) -> float | None:
    return next((val for k in keys if (val := _finite_float(doc.get(k))) is not None), None)


def _nonneg_int(value: Any, default: int = 0) -> int:
    return default if (f := _finite_float(value)) is None else max(0, round(f))


def _observed(value: object) -> bool:
    return (f := _finite_float(value)) is not None and f >= 0


def _clamp_ratio(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    if 1.0 < value <= 100.0:
        value /= 100.0
    return min(1.0, max(0.0, value))


def parse_prometheus_text(text: str) -> dict[str, float]:
    """Sum numeric gauge/counter values per Prometheus metric name across label sets."""
    totals: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or (match := _PROM_LINE_RE.match(line)) is None:
            continue
        name, _, raw_val = match.groups()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            totals[name] = totals.get(name, 0.0) + val
    return totals


def _delta_ratio(
    curr_num: float | None, curr_den: float | None, prev_num: float | None, prev_den: float | None
) -> float | None:
    if curr_num is None or curr_den is None:
        return None
    if prev_num is not None and prev_den is not None:
        dn = curr_num - prev_num
        dd = curr_den - prev_den
        if dn >= 0.0 and dd > 0.0:
            return dn / dd
    return curr_num / curr_den if curr_den > 0.0 and curr_num >= 0.0 else None


def _not_ready(doc: dict[str, Any]) -> bool:
    return (
        str(doc.get("status") or "").strip().lower() in _NON_READY_STATUSES
        or doc.get("ready") is False
        or doc.get("healthy") is False
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _parse_esurge_json(
    payload: dict[str, Any], *, health_payload: dict[str, Any] | None = None, observed_at: datetime | None = None
) -> ReplicaTelemetrySample:
    ready = not _not_ready(payload)
    running = _nonneg_int(payload.get("active_requests"), 0)
    waiting = active_tokens = agg_running = 0
    tps = _finite_float(payload.get("average_tokens_per_second"))
    hit_rates = []
    ttfts_ms = []
    kv_ratios = []
    agg_tps = 0.0
    has_engine_metrics = False
    observed: set[str] = set()
    complete = {"running_requests", "waiting_requests", "active_tokens"}
    engine_count = tps_count = 0

    if isinstance(engine_metrics := payload.get("engine_metrics"), dict):
        engine_count = len(engine_metrics)
        for entry in engine_metrics.values():
            if not isinstance(entry, dict):
                complete.clear()
                continue
            has_engine_metrics = True
            for name in ("running_requests", "waiting_requests"):
                if not _observed(entry.get(name)):
                    complete.discard(name)
            agg_running += _nonneg_int(entry.get("running_requests"), 0)
            waiting += _nonneg_int(entry.get("waiting_requests"), 0)
            if isinstance(phase := entry.get("phase"), dict):
                active_tokens += _nonneg_int(phase.get("prefill_tokens"), 0) + _nonneg_int(phase.get("decode_tokens"), 0)
            if not isinstance(phase, dict) or not all(
                _observed(phase.get(k)) for k in ("prefill_tokens", "decode_tokens")
            ):
                complete.discard("active_tokens")
            if isinstance(agg := entry.get("aggregate"), dict):
                if (hit := _clamp_ratio(_first_finite(agg, "token_cache_hit_rate", "cache_hit_rate"))) is not None:
                    hit_rates.append(hit)
                if (ttft_s := _first_finite(agg, "ttft_p50_s", "mean_ttft_s")) is not None and ttft_s >= 0.0:
                    ttfts_ms.append(ttft_s * 1000.0)
                if (out_tps := _first_finite(agg, "output_tps", "decode_tps")) is not None and out_tps >= 0.0:
                    agg_tps += out_tps
                    tps_count += 1
            used = _finite_float(entry.get("cache_pages_used"))
            total = _finite_float(entry.get("cache_pages_total"))
            if used is not None and total is not None and total > 0.0:
                kv_ratios.append(min(1.0, max(0.0, used / total)))
            elif (clamped_kv := _clamp_ratio(_finite_float(entry.get("kv_cache_utilization")))) is not None:
                kv_ratios.append(clamped_kv)

    if has_engine_metrics:
        observed.update(complete)
        if len(kv_ratios) == engine_count:
            observed.add("kv_cache_utilization")
        if len(ttfts_ms) == engine_count:
            observed.add("ttft_ms_ewma")
        if len(hit_rates) == engine_count:
            observed.add("engine_cache_hit_rate")
        running = max(running, agg_running)
        if agg_tps > 0.0:
            tps = agg_tps

    if _observed(tps) and (agg_tps == 0 or tps_count == engine_count):
        observed.add("tokens_per_second")
    if _observed(payload.get("active_requests")) and running == _nonneg_int(payload.get("active_requests")):
        observed.add("running_requests")

    max_slots: int | None = None
    if isinstance(health_payload, dict):
        if _not_ready(health_payload):
            ready = False
        running = max(running, _nonneg_int(health_payload.get("running_requests"), 0))
        waiting = max(waiting, _nonneg_int(health_payload.get("pending_requests"), 0))
        if (slots_max := _nonneg_int(health_payload.get("max_generation_slots"), 0)) > 0:
            max_slots = slots_max
            observed.add("max_generation_slots")
        for field, key, value in (
            ("running_requests", "running_requests", running),
            ("waiting_requests", "pending_requests", waiting),
        ):
            if _observed(health_payload.get(key)) and value == _nonneg_int(health_payload.get(key)):
                observed.add(field)

    return ReplicaTelemetrySample(
        observed_metrics=frozenset(observed),
        running_requests=running,
        waiting_requests=waiting,
        kv_cache_utilization=_mean(kv_ratios),
        active_tokens=active_tokens,
        tokens_per_second=tps,
        engine_cache_hit_rate=_mean(hit_rates),
        ttft_ms_ewma=_mean(ttfts_ms),
        max_generation_slots=max_slots,
        ready=ready,
        observed_at=observed_at,
    )


def _first_metric(metrics: dict[str, float], *names: str) -> float | None:
    return next((metrics[n] for n in names if n in metrics), None)


def _parse_prometheus_metrics(
    metrics: dict[str, float], *, prev: ReplicaTelemetrySample | None = None, observed_at: datetime | None = None
) -> ReplicaTelemetrySample:
    running = _first_metric(metrics, "esurge_running_requests", "vllm:num_requests_running", "sglang:num_running_reqs")
    waiting = _first_metric(metrics, "esurge_waiting_requests", "vllm:num_requests_waiting", "sglang:num_queue_reqs")
    active_tokens = _first_metric(metrics, "esurge_scheduled_tokens", "esurge_batch_size", "sglang:num_used_tokens")
    pages_used = metrics.get("esurge_cache_pages_used")
    pages_total = metrics.get("esurge_cache_pages_total")
    kv_util = (
        min(1.0, max(0.0, pages_used / pages_total))
        if pages_used is not None and pages_total is not None and pages_total > 0.0
        else _clamp_ratio(
            _first_metric(metrics, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage")
        )
    )

    def _delta(cn: float | None, cd: float | None, na: str, da: str) -> float | None:
        return _delta_ratio(
            cn, cd, None if prev is None else getattr(prev, na), None if prev is None else getattr(prev, da)
        )

    raw_hits = _first_metric(metrics, "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")
    raw_queries = _first_metric(metrics, "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
    direct_hit = _clamp_ratio(_first_metric(metrics, "esurge_cache_hit_rate", "sglang:cache_hit_rate"))
    hit_rate = (
        direct_hit
        if direct_hit is not None
        else _clamp_ratio(_delta(raw_hits, raw_queries, "raw_prefix_hits", "raw_prefix_queries"))
    )

    raw_ttft_sum = _first_metric(
        metrics,
        "esurge_time_to_first_token_seconds_sum",
        "vllm:time_to_first_token_seconds_sum",
        "sglang:time_to_first_token_seconds_sum",
    )
    raw_ttft_cnt = _first_metric(
        metrics,
        "esurge_time_to_first_token_seconds_count",
        "vllm:time_to_first_token_seconds_count",
        "sglang:time_to_first_token_seconds_count",
    )
    ttft_s = _delta(raw_ttft_sum, raw_ttft_cnt, "raw_ttft_sum_s", "raw_ttft_count")

    raw_tpot_sum = _first_metric(
        metrics, "vllm:time_per_output_token_seconds_sum", "sglang:inter_token_latency_seconds_sum"
    )
    raw_tpot_cnt = _first_metric(
        metrics, "vllm:time_per_output_token_seconds_count", "sglang:inter_token_latency_seconds_count"
    )
    tpot_s = _delta(raw_tpot_sum, raw_tpot_cnt, "raw_tpot_sum_s", "raw_tpot_count")

    raw_gen = metrics.get("vllm:generation_tokens_total")
    tps = _first_metric(metrics, "esurge_tokens_per_second", "sglang:gen_throughput")
    if (
        tps is None
        and raw_gen is not None
        and prev is not None
        and prev.raw_gen_tokens is not None
        and observed_at is not None
        and prev.observed_at is not None
        and (dt := (observed_at - prev.observed_at).total_seconds()) > 0.0
        and raw_gen >= prev.raw_gen_tokens
    ):
        tps = (raw_gen - prev.raw_gen_tokens) / dt

    readings = {
        "running_requests": running,
        "waiting_requests": waiting,
        "active_tokens": active_tokens,
        "kv_cache_utilization": kv_util,
        "tokens_per_second": tps,
        "engine_cache_hit_rate": hit_rate,
        "ttft_ms_ewma": ttft_s,
        "tpot_ms_ewma": tpot_s,
    }
    return ReplicaTelemetrySample(
        observed_metrics=frozenset(k for k, v in readings.items() if _observed(v)),
        running_requests=_nonneg_int(running),
        waiting_requests=_nonneg_int(waiting),
        kv_cache_utilization=kv_util,
        active_tokens=_nonneg_int(active_tokens),
        tokens_per_second=tps,
        engine_cache_hit_rate=hit_rate,
        ttft_ms_ewma=None if ttft_s is None else ttft_s * 1000.0,
        tpot_ms_ewma=None if tpot_s is None else tpot_s * 1000.0,
        ready=True,
        observed_at=observed_at,
        raw_ttft_sum_s=raw_ttft_sum,
        raw_ttft_count=raw_ttft_cnt,
        raw_tpot_sum_s=raw_tpot_sum,
        raw_tpot_count=raw_tpot_cnt,
        raw_prefix_hits=raw_hits,
        raw_prefix_queries=raw_queries,
        raw_gen_tokens=raw_gen,
    )


def merge_telemetry_samples(
    primary: ReplicaTelemetrySample, secondary: ReplicaTelemetrySample | None
) -> ReplicaTelemetrySample:
    """Merge a primary scrape with a secondary Prometheus scrape."""
    if secondary is None:
        return primary

    def pick(a: float | None, b: float | None) -> float | None:
        return b if a is None else a

    # Follow the same source selection as the values, including ties at zero.
    observed = set()
    for key in primary.observed_metrics | secondary.observed_metrics:
        a, b = getattr(primary, key), getattr(secondary, key)
        if key in {"running_requests", "waiting_requests", "active_tokens"}:
            if (a >= b and key in primary.observed_metrics) or (b >= a and key in secondary.observed_metrics):
                observed.add(key)
        elif key in (secondary.observed_metrics if a is None else primary.observed_metrics):
            observed.add(key)

    return ReplicaTelemetrySample(
        observed_metrics=frozenset(observed),
        running_requests=max(primary.running_requests, secondary.running_requests),
        waiting_requests=max(primary.waiting_requests, secondary.waiting_requests),
        kv_cache_utilization=pick(primary.kv_cache_utilization, secondary.kv_cache_utilization),
        active_tokens=max(primary.active_tokens, secondary.active_tokens),
        tokens_per_second=pick(primary.tokens_per_second, secondary.tokens_per_second),
        engine_cache_hit_rate=pick(primary.engine_cache_hit_rate, secondary.engine_cache_hit_rate),
        ttft_ms_ewma=pick(primary.ttft_ms_ewma, secondary.ttft_ms_ewma),
        tpot_ms_ewma=pick(primary.tpot_ms_ewma, secondary.tpot_ms_ewma),
        max_generation_slots=primary.max_generation_slots or secondary.max_generation_slots,
        ready=primary.ready and secondary.ready,
        observed_at=primary.observed_at or secondary.observed_at,
        raw_ttft_sum_s=pick(primary.raw_ttft_sum_s, secondary.raw_ttft_sum_s),
        raw_ttft_count=pick(primary.raw_ttft_count, secondary.raw_ttft_count),
        raw_tpot_sum_s=pick(primary.raw_tpot_sum_s, secondary.raw_tpot_sum_s),
        raw_tpot_count=pick(primary.raw_tpot_count, secondary.raw_tpot_count),
        raw_prefix_hits=pick(primary.raw_prefix_hits, secondary.raw_prefix_hits),
        raw_prefix_queries=pick(primary.raw_prefix_queries, secondary.raw_prefix_queries),
        raw_gen_tokens=pick(primary.raw_gen_tokens, secondary.raw_gen_tokens),
    )


def _decode_json_dict(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) else None


def parse_replica_telemetry(
    *,
    content_type: str,
    body: str,
    health_body: str | None = None,
    prev_sample: ReplicaTelemetrySample | None = None,
    observed_at: datetime | None = None,
) -> ReplicaTelemetrySample:
    """Auto-detect JSON (eSurge) vs Prometheus text and parse normalized telemetry."""
    health_json = _decode_json_dict(health_body)
    trimmed = body.lstrip()
    if trimmed and ("application/json" in content_type.lower() or trimmed.startswith("{")):
        if (decoded := _decode_json_dict(trimmed)) is not None:
            return _parse_esurge_json(decoded, health_payload=health_json, observed_at=observed_at)
    sample = _parse_prometheus_metrics(parse_prometheus_text(body), prev=prev_sample, observed_at=observed_at)
    if health_json is not None:
        return merge_telemetry_samples(
            sample, _parse_esurge_json({}, health_payload=health_json, observed_at=observed_at)
        )
    return sample


__all__ = ("ReplicaTelemetrySample", "merge_telemetry_samples", "parse_prometheus_text", "parse_replica_telemetry")
