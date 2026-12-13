# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only cloud host interruption and maintenance metadata watcher."""

from __future__ import annotations

import json
import logging
import threading
import typing as tp
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime

from eyvan._internal.plane_tls import control_plane_urlopen_options
from eyvan.worker.runtime.http_retry import urlopen_retry

logger = logging.getLogger(__name__)
GCP_METADATA_BASE = "http://metadata.google.internal/computeMetadata/v1"
AWS_METADATA_BASE = "http://169.254.169.254/latest"
AZURE_METADATA_URL = "http://169.254.169.254/metadata/scheduledevents?api-version=2020-07-01"
_DEFAULT_POLL_INTERVAL_S, _DEFAULT_METADATA_TIMEOUT_S, _DEFAULT_POST_TIMEOUT_S = 2.0, 2.0, 10.0


@dataclass(frozen=True, slots=True)
class DetectedInterruption:
    """Provider-neutral host interruption event detected by the metadata watcher."""

    kind: str
    source: str
    detected_at: str
    deadline_at: str | None = None
    notice_window_s: int | None = None
    detail: str = ""

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "source": self.source,
            "detected_at": self.detected_at,
            "detail": self.detail,
            **({"deadline_at": self.deadline_at} if self.deadline_at is not None else {}),
            **({"notice_window_s": self.notice_window_s} if self.notice_window_s is not None else {}),
        }


HttpFetchFn = tp.Callable[[str, dict[str, str], float, str], tuple[int, str]]


def _default_http_fetch(url: str, headers: dict[str, str], timeout_s: float, method: str = "GET") -> tuple[int, str]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers, method=method), timeout=timeout_s) as r:
            return int(getattr(r, "status", 200)), r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, ""


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str) or not (s := raw.strip()):
        return None
    try:
        parsed = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
    except ValueError:
        return None
    return (parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed).astimezone(UTC)


def _notice(
    kind: str, *, now: datetime, detail: str, deadline: datetime | None = None, notice_window_s: int | None = None
) -> DetectedInterruption:
    window = max(0, round((deadline - now).total_seconds())) if deadline is not None else notice_window_s
    return DetectedInterruption(
        kind, "worker_metadata", now.isoformat(), None if deadline is None else deadline.isoformat(), window, detail
    )


def _parse_gcp_upcoming_maintenance(body: str, *, now: datetime) -> DetectedInterruption | None:
    if not (stripped := body.strip()) or stripped.upper() == "NONE":
        return None
    fields = {
        p[0].strip().lower(): p[1].strip()
        for line in stripped.splitlines()
        if len(p := line.strip().split(None, 1)) == 2
    }
    status = fields.get("maintenance-status", "").upper()
    window_start = fields.get("window-start-time") or fields.get("latest-window-start-time")
    if status not in {"PENDING", "ONGOING"} and not window_start:
        return None
    mtype = fields.get("type", "").upper() or "UNKNOWN"
    return _notice(
        "scheduled_maintenance",
        now=now,
        deadline=_parse_iso_utc(window_start),
        detail=f"gcp upcoming-maintenance status={status or 'UNKNOWN'} type={mtype}",
    )


def probe_gcp_interruption(
    *,
    fetch: HttpFetchFn = _default_http_fetch,
    base_url: str = GCP_METADATA_BASE,
    timeout_s: float = _DEFAULT_METADATA_TIMEOUT_S,
    now: datetime | None = None,
) -> DetectedInterruption | None:
    """Probe GCP metadata endpoints for preemption or host maintenance."""
    current, headers = now or datetime.now(UTC), {"Metadata-Flavor": "Google"}
    status, body = fetch(f"{base_url}/instance/preempted", headers, timeout_s, "GET")
    if status == 200 and body.strip().upper() == "TRUE":
        return _notice("spot_preemption", now=current, notice_window_s=30, detail="gcp metadata instance/preempted=TRUE")
    status, body = fetch(f"{base_url}/instance/maintenance-event", headers, timeout_s, "GET")
    if status == 200 and (event := body.strip().upper()) and event != "NONE":
        return _notice(
            "scheduled_maintenance",
            now=current,
            notice_window_s=60 if "TERMINATE" in event else 300,
            detail=f"gcp metadata instance/maintenance-event={event}",
        )
    status, body = fetch(f"{base_url}/instance/upcoming-maintenance", headers, timeout_s, "GET")
    return _parse_gcp_upcoming_maintenance(body, now=current) if status == 200 else None


def probe_aws_interruption(
    *,
    fetch: HttpFetchFn = _default_http_fetch,
    base_url: str = AWS_METADATA_BASE,
    timeout_s: float = _DEFAULT_METADATA_TIMEOUT_S,
    now: datetime | None = None,
) -> DetectedInterruption | None:
    """Probe AWS EC2 IMDSv2 Spot instance-action and rebalance recommendation endpoints."""
    current = now or datetime.now(UTC)
    tok_status, tok = fetch(f"{base_url}/api/token", {"X-aws-ec2-metadata-token-ttl-seconds": "60"}, timeout_s, "PUT")
    headers = {"X-aws-ec2-metadata-token": tok.strip()} if tok_status == 200 and tok.strip() else {}
    status, body = fetch(f"{base_url}/meta-data/spot/instance-action", headers, timeout_s, "GET")
    if status == 200 and body.strip():
        try:
            doc = json.loads(body)
        except json.JSONDecodeError:
            doc = {}
        action = doc.get("action", "terminate") if isinstance(doc, dict) else "terminate"
        return _notice(
            "spot_preemption",
            now=current,
            deadline=_parse_iso_utc(doc.get("time") if isinstance(doc, dict) else None),
            notice_window_s=120,
            detail=f"aws ec2 spot instance-action={action}",
        )
    status, body = fetch(f"{base_url}/meta-data/events/recommendations/rebalance", headers, timeout_s, "GET")
    return (
        _notice(
            "scheduled_maintenance", now=current, notice_window_s=300, detail="aws ec2 spot rebalance recommendation"
        )
        if status == 200 and body.strip()
        else None
    )


def probe_azure_interruption(
    *,
    fetch: HttpFetchFn = _default_http_fetch,
    url: str = AZURE_METADATA_URL,
    timeout_s: float = _DEFAULT_METADATA_TIMEOUT_S,
    now: datetime | None = None,
) -> DetectedInterruption | None:
    """Probe Azure Instance Metadata Scheduled Events for preemption or maintenance."""
    current = now or datetime.now(UTC)
    status, body = fetch(url, {"Metadata": "true"}, timeout_s, "GET")
    if status != 200 or not body.strip():
        return None
    try:
        doc = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(events := (doc.get("Events") if isinstance(doc, dict) else None), list):
        return None
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("EventType") or "").strip()
        if ev_type not in {"Preempt", "Freeze", "Reboot", "Redeploy", "Terminate"}:
            continue
        return _notice(
            "spot_preemption" if ev_type in {"Preempt", "Terminate"} else "scheduled_maintenance",
            now=current,
            deadline=_parse_iso_utc(ev.get("NotBefore") if isinstance(ev.get("NotBefore"), str) else None),
            notice_window_s=30,
            detail=f"azure scheduled-event={ev_type}",
        )
    return None


_PROBES: dict[str, tp.Callable[..., DetectedInterruption | None]] = {
    "gcp": probe_gcp_interruption,
    "aws": probe_aws_interruption,
    "azure": probe_azure_interruption,
}


def probe_cloud_interruption(
    *,
    fetch: HttpFetchFn = _default_http_fetch,
    timeout_s: float = _DEFAULT_METADATA_TIMEOUT_S,
    now: datetime | None = None,
    providers: tuple[str, ...] = ("gcp", "aws", "azure"),
) -> DetectedInterruption | None:
    """Probe configured cloud metadata endpoints and return the first active notice."""
    current = now or datetime.now(UTC)
    for provider in providers:
        if (probe := _PROBES.get(provider)) is not None and (
            notice := probe(fetch=fetch, timeout_s=timeout_s, now=current)
        ) is not None:
            return notice
    return None


def post_interruption_notice(
    *,
    control_plane_url: str,
    workload_id: str,
    workload_token: str,
    notice: DetectedInterruption,
    timeout_s: float = _DEFAULT_POST_TIMEOUT_S,
) -> bool:
    """Deliver a detected interruption notice to Eyvan's control plane."""
    endpoint = f"{control_plane_url.rstrip('/')}/api/v1/inference/replicas/{workload_id}/interruption"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(notice.to_payload()).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Eyvan-Workload-Token": workload_token},
        method="POST",
    )
    try:
        status, _ = urlopen_retry(req, timeout=timeout_s, urlopen_options=control_plane_urlopen_options())
        return 200 <= status < 300
    except urllib.error.HTTPError as exc:
        logger.warning("control plane rejected interruption notice with HTTP %s", exc.code)
        exc.close()
        return False
    except Exception as exc:
        logger.debug("interruption notice delivery failed: %s", exc)
        return False


class CloudInterruptionWatcher:
    """Background daemon thread polling cloud metadata for Spot/maintenance notices."""

    def __init__(
        self,
        *,
        control_plane_url: str,
        workload_id: str,
        workload_token: str,
        poll_interval_s: float = _DEFAULT_POLL_INTERVAL_S,
        providers: tuple[str, ...] = ("gcp", "aws", "azure"),
        fetch: HttpFetchFn = _default_http_fetch,
        on_notice: tp.Callable[[DetectedInterruption], None] | None = None,
    ) -> None:
        self._control_plane_url, self._workload_id, self._workload_token = control_plane_url, workload_id, workload_token
        self._poll_interval_s, self._providers, self._fetch, self._on_notice = (
            max(0.25, poll_interval_s),
            providers,
            fetch,
            on_notice,
        )
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sent_key: tuple[str, int | None] | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"eyvan-interruption-watcher-{self._workload_id}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def poll_once(self) -> DetectedInterruption | None:
        if (notice := probe_cloud_interruption(fetch=self._fetch, providers=self._providers)) is None:
            return None
        key, prev = (notice.kind, notice.notice_window_s), self._last_sent_key
        if prev is None or key[0] != prev[0] or (key[1] is not None and (prev[1] is None or key[1] < prev[1] - 30)):
            if post_interruption_notice(
                control_plane_url=self._control_plane_url,
                workload_id=self._workload_id,
                workload_token=self._workload_token,
                notice=notice,
            ):
                self._last_sent_key = key
            if self._on_notice is not None:
                try:
                    self._on_notice(notice)
                except Exception:
                    logger.debug("interruption callback failed", exc_info=True)
        return notice

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception:
                logger.debug("interruption metadata poll error", exc_info=True)
            self._stop_event.wait(self._poll_interval_s)
