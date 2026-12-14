# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only Cloud Monitoring allocation usage for Cloud TPU quota metrics."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import quote

import httpx

from eyvan._internal.compat import UTC
from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan.capacity.providers._common import gcloud_failed_detail, run_gcloud_subprocess

_MONITORING_TIME_SERIES_URL = "https://monitoring.googleapis.com/v3/projects/{project}/timeSeries"
_QUOTA_USAGE_METRIC = "serviceruntime.googleapis.com/quota/allocation/usage"
_CONSUMER_QUOTA_RESOURCE = "consumer_quota"
_TPU_QUOTA_SERVICE = "tpu.googleapis.com"
_DEFAULT_LOOKBACK = timedelta(days=90)
_DEFAULT_CONCURRENCY = 16


class GcpQuotaUsageError(RuntimeError):
    """Raised when Eyvan cannot read Cloud Monitoring quota usage safely."""


TokenRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]
Clock = Callable[[], datetime]


def _token_runner(args: Sequence[str], *, account: str | None = None) -> subprocess.CompletedProcess[str]:
    return run_gcloud_subprocess(args, timeout_env="EYVAN_GCLOUD_QUOTA_TIMEOUT_S", account=account)


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class TpuQuotaUsage:
    metric: str
    location: str
    used_quota_units: int
    observed_at: datetime

    def __post_init__(self) -> None:
        if not self.metric or self.metric != self.metric.strip():
            raise ValueError("metric must be a non-empty trimmed string")
        if not self.location or self.location != self.location.strip():
            raise ValueError("location must be a non-empty trimmed string")
        if (
            isinstance(self.used_quota_units, bool)
            or not isinstance(self.used_quota_units, int)
            or self.used_quota_units < 0
        ):
            raise ValueError("used_quota_units must be a non-negative integer")
        if not isinstance(self.observed_at, datetime) or self.observed_at.tzinfo is None:
            raise ValueError("observed_at must be timezone-aware")
        if self.observed_at.tzinfo is not UTC:
            object.__setattr__(self, "observed_at", self.observed_at.astimezone(UTC))


class GcpTpuQuotaUsageDiscovery:
    def __init__(
        self,
        *,
        token_runner: TokenRunner | None = None,
        client: httpx.Client | None = None,
        clock: Clock = _utc_now,
        lookback: timedelta = _DEFAULT_LOOKBACK,
        concurrency: int = _DEFAULT_CONCURRENCY,
        account: str | None = None,
    ) -> None:
        if lookback <= timedelta(0):
            raise ValueError("lookback must be positive")
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        self._token_runner: TokenRunner = (
            token_runner
            if token_runner is not None
            else ((lambda a: _token_runner(a, account=account)) if account else _token_runner)
        )
        self._client = client
        self._clock = clock
        self._lookback = lookback
        self._concurrency = concurrency

    def discover(self, *, project: str, metrics: Iterable[str]) -> tuple[TpuQuotaUsage, ...]:
        norm_proj = project.strip()
        if not norm_proj:
            raise ValueError("project must be a non-empty trimmed string")
        req_metrics = tuple(sorted({m.strip() for m in metrics if m.strip()}))
        if not req_metrics:
            return ()
        now = self._clock()
        if not isinstance(now, datetime) or now.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        now = now.astimezone(UTC)
        token = self._access_token()
        client = self._client or httpx.Client(timeout=30.0)
        owns = self._client is None
        try:
            records: dict[tuple[str, str], TpuQuotaUsage] = {}
            start = now - self._lookback
            with ThreadPoolExecutor(max_workers=min(self._concurrency, len(req_metrics))) as pool:
                for batch in pool.map(
                    lambda m: self._metric_usage(client, norm_proj, m, token, start, now), req_metrics
                ):
                    for u in batch:
                        if (prev := records.get((u.metric, u.location))) is None or u.observed_at > prev.observed_at:
                            records[(u.metric, u.location)] = u
            return tuple(sorted(records.values(), key=lambda u: (u.metric, u.location)))
        finally:
            if owns:
                client.close()

    def _access_token(self) -> str:
        try:
            res = self._token_runner(("auth", "print-access-token"))
        except (OSError, subprocess.SubprocessError) as exc:
            raise GcpQuotaUsageError(f"gcloud auth token lookup failed: {exc}") from exc
        if res.returncode != 0:
            raise GcpQuotaUsageError(
                f"gcloud auth token lookup failed: {gcloud_failed_detail(res, str(res.returncode))}"
            )
        if not (token := res.stdout.strip()):
            raise GcpQuotaUsageError("gcloud auth token lookup returned no access token")
        return token

    def _metric_usage(
        self, client: httpx.Client, project: str, metric: str, token: str, start: datetime, end: datetime
    ) -> tuple[TpuQuotaUsage, ...]:
        endpoint = _MONITORING_TIME_SERIES_URL.format(project=quote(project, safe=""))
        filt = (
            f'metric.type="{_QUOTA_USAGE_METRIC}" AND resource.type="{_CONSUMER_QUOTA_RESOURCE}" '
            f'AND resource.labels.service="{_TPU_QUOTA_SERVICE}" AND metric.labels.quota_metric="{metric}"'
        )
        start_s = start.astimezone(UTC).isoformat().replace("+00:00", "Z")
        end_s = end.astimezone(UTC).isoformat().replace("+00:00", "Z")
        page_token: str | None = None
        records: list[TpuQuotaUsage] = []
        while True:
            params = {
                "filter": filt,
                "interval.startTime": start_s,
                "interval.endTime": end_s,
                "pageSize": "1000",
                "view": "FULL",
                **({"pageToken": page_token} if page_token is not None else {}),
            }
            try:
                resp = client.get(endpoint, params=params, headers={"Authorization": f"Bearer {token}"})
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise GcpQuotaUsageError(f"Cloud Monitoring quota usage request failed: {exc}") from exc
            try:
                doc = json.loads(resp.content)
            except json.JSONDecodeError as exc:
                raise GcpQuotaUsageError("Cloud Monitoring quota usage request returned invalid JSON") from exc
            if not is_json_object(doc):
                raise GcpQuotaUsageError("Cloud Monitoring quota usage request returned an invalid JSON document")
            records.extend(_parse_usage_page(doc, project=project, metric=metric))
            next_tok = doc.get("nextPageToken")
            if not isinstance(next_tok, str) or not next_tok:
                return tuple(records)
            page_token = next_tok


def _parse_usage_page(document: JsonObject, *, project: str, metric: str) -> tuple[TpuQuotaUsage, ...]:
    raw_series = document.get("timeSeries")
    if not isinstance(raw_series, list):
        return ()
    fromiso = datetime.fromisoformat
    records: list[TpuQuotaUsage] = []
    for s in raw_series:
        if not isinstance(s, dict):
            continue
        rm = s.get("metric")
        rr = s.get("resource")
        if (
            not isinstance(rm, dict)
            or not isinstance(rr, dict)
            or rm.get("type") != _QUOTA_USAGE_METRIC
            or rr.get("type") != _CONSUMER_QUOTA_RESOURCE
        ):
            continue
        ml = rm.get("labels")
        rl = rr.get("labels")
        if (
            not isinstance(ml, dict)
            or ml.get("quota_metric") != metric
            or not isinstance(rl, dict)
            or rl.get("service") != _TPU_QUOTA_SERVICE
            or rl.get("project_id") != project
            or not isinstance(loc := rl.get("location"), str)
            or not loc
            or loc.strip() != loc
            or not isinstance(pts := s.get("points"), list)
        ):
            continue
        best_val: int | None = None
        best_ts: datetime | None = None
        for pt in pts:
            if (
                not isinstance(pt, dict)
                or not isinstance(iv := pt.get("interval"), dict)
                or not isinstance(vo := pt.get("value"), dict)
            ):
                continue
            rts = iv.get("endTime")
            rint = vo.get("int64Value")
            if not isinstance(rts, str) or not rts or not isinstance(rint, str) or not rint:
                continue
            try:
                val = int(rint)
                ts = fromiso(rts)
            except ValueError:
                continue
            if val < 0 or ts.tzinfo is None:
                continue
            ts = ts if ts.tzinfo is UTC else ts.astimezone(UTC)
            if best_ts is None or ts > best_ts:
                best_val = val
                best_ts = ts
        if best_val is not None and best_ts is not None:
            records.append(TpuQuotaUsage(metric, loc, best_val, best_ts))
    return tuple(records)


__all__ = ("GcpQuotaUsageError", "GcpTpuQuotaUsageDiscovery", "TpuQuotaUsage")
