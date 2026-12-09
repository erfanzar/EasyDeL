# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only cloud host interruption and maintenance metadata watcher.

Runs inside inference replica worker processes on every rank of a slice so that
the instant any host receives a Spot reclamation or scheduled-maintenance notice
from its cloud metadata server, Eyvan's control plane is notified immediately to
spawn a replacement and start the adaptive drain window.

Supported cloud metadata surfaces:
- GCP Compute / Cloud TPU VM: ``instance/preempted``, ``instance/maintenance-event``,
  and ``instance/upcoming-maintenance`` (with ``Metadata-Flavor: Google``).
- AWS EC2: IMDSv2 ``spot/instance-action`` and ``events/recommendations/rebalance``.
- Azure VM: Scheduled Events ``metadata/scheduledevents?api-version=2020-07-01``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import typing as tp
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime

from eyvan._internal.plane_tls import control_plane_urlopen_options
from eyvan.worker.runtime.http_retry import HTTP_ATTEMPTS, RETRYABLE_HTTP_STATUS, retry_delay

logger = logging.getLogger(__name__)

GCP_METADATA_BASE = "http://metadata.google.internal/computeMetadata/v1"
AWS_METADATA_BASE = "http://169.254.169.254/latest"
AZURE_METADATA_URL = "http://169.254.169.254/metadata/scheduledevents?api-version=2020-07-01"

_DEFAULT_POLL_INTERVAL_S = 2.0
_DEFAULT_METADATA_TIMEOUT_S = 2.0
_DEFAULT_POST_TIMEOUT_S = 10.0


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
        payload: dict[str, object] = {
            "kind": self.kind,
            "source": self.source,
            "detected_at": self.detected_at,
            "detail": self.detail,
        }
        if self.deadline_at is not None:
            payload["deadline_at"] = self.deadline_at
        if self.notice_window_s is not None:
            payload["notice_window_s"] = self.notice_window_s
        return payload


HttpFetchFn = tp.Callable[[str, dict[str, str], float, str], tuple[int, str]]


def _default_http_fetch(url: str, headers: dict[str, str], timeout_s: float, method: str = "GET") -> tuple[int, str]:
    request = urllib.request.Request(url, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = getattr(response, "status", 200)
            body = response.read().decode("utf-8", errors="replace")
            return int(status), body
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, ""


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    normalized = raw.strip()
    if not normalized:
        return None
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _parse_gcp_upcoming_maintenance(body: str, *, now: datetime) -> DetectedInterruption | None:
    """Parse GCP ``instance/upcoming-maintenance`` key-value text."""

    stripped = body.strip()
    if not stripped or stripped.upper() == "NONE":
        return None
    fields: dict[str, str] = {}
    for line in stripped.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            fields[parts[0].strip().lower()] = parts[1].strip()
    status = fields.get("maintenance-status", "").upper()
    window_start = fields.get("window-start-time") or fields.get("latest-window-start-time")
    maint_type = fields.get("type", "").upper()
    if status not in {"PENDING", "ONGOING"} and not window_start:
        return None
    deadline = _parse_iso_utc(window_start)
    notice_window_s: int | None = None
    if deadline is not None:
        notice_window_s = max(0, round((deadline - now).total_seconds()))
    return DetectedInterruption(
        kind="scheduled_maintenance",
        source="worker_metadata",
        detected_at=now.isoformat(),
        deadline_at=None if deadline is None else deadline.isoformat(),
        notice_window_s=notice_window_s,
        detail=f"gcp upcoming-maintenance status={status or 'UNKNOWN'} type={maint_type or 'UNKNOWN'}",
    )


def probe_gcp_interruption(
    *,
    fetch: HttpFetchFn = _default_http_fetch,
    base_url: str = GCP_METADATA_BASE,
    timeout_s: float = _DEFAULT_METADATA_TIMEOUT_S,
    now: datetime | None = None,
) -> DetectedInterruption | None:
    """Probe GCP metadata endpoints for preemption or host maintenance."""

    current = now or datetime.now(UTC)
    headers = {"Metadata-Flavor": "Google"}

    status, body = fetch(f"{base_url}/instance/preempted", headers, timeout_s, "GET")
    if status == 200 and body.strip().upper() == "TRUE":
        return DetectedInterruption(
            kind="spot_preemption",
            source="worker_metadata",
            detected_at=current.isoformat(),
            notice_window_s=30,
            detail="gcp metadata instance/preempted=TRUE",
        )

    status, body = fetch(f"{base_url}/instance/maintenance-event", headers, timeout_s, "GET")
    if status == 200:
        event = body.strip().upper()
        if event and event != "NONE":
            if "TERMINATE" in event:
                return DetectedInterruption(
                    kind="scheduled_maintenance",
                    source="worker_metadata",
                    detected_at=current.isoformat(),
                    notice_window_s=60,
                    detail=f"gcp metadata instance/maintenance-event={event}",
                )
            return DetectedInterruption(
                kind="scheduled_maintenance",
                source="worker_metadata",
                detected_at=current.isoformat(),
                notice_window_s=300,
                detail=f"gcp metadata instance/maintenance-event={event}",
            )

    status, body = fetch(f"{base_url}/instance/upcoming-maintenance", headers, timeout_s, "GET")
    if status == 200:
        return _parse_gcp_upcoming_maintenance(body, now=current)
    return None


def probe_aws_interruption(
    *,
    fetch: HttpFetchFn = _default_http_fetch,
    base_url: str = AWS_METADATA_BASE,
    timeout_s: float = _DEFAULT_METADATA_TIMEOUT_S,
    now: datetime | None = None,
) -> DetectedInterruption | None:
    """Probe AWS EC2 IMDSv2 Spot instance-action and rebalance recommendation endpoints."""

    current = now or datetime.now(UTC)
    token_status, token = fetch(
        f"{base_url}/api/token",
        {"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        timeout_s,
        "PUT",
    )
    headers = {"X-aws-ec2-metadata-token": token.strip()} if token_status == 200 and token.strip() else {}

    status, body = fetch(f"{base_url}/meta-data/spot/instance-action", headers, timeout_s, "GET")
    if status == 200 and body.strip():
        try:
            doc = json.loads(body)
        except json.JSONDecodeError:
            doc = {}
        deadline = _parse_iso_utc(doc.get("time") if isinstance(doc, dict) else None)
        notice_window_s = max(0, round((deadline - current).total_seconds())) if deadline else 120
        action = doc.get("action", "terminate") if isinstance(doc, dict) else "terminate"
        return DetectedInterruption(
            kind="spot_preemption",
            source="worker_metadata",
            detected_at=current.isoformat(),
            deadline_at=None if deadline is None else deadline.isoformat(),
            notice_window_s=notice_window_s,
            detail=f"aws ec2 spot instance-action={action}",
        )

    status, body = fetch(f"{base_url}/meta-data/events/recommendations/rebalance", headers, timeout_s, "GET")
    if status == 200 and body.strip():
        return DetectedInterruption(
            kind="scheduled_maintenance",
            source="worker_metadata",
            detected_at=current.isoformat(),
            notice_window_s=300,
            detail="aws ec2 spot rebalance recommendation",
        )
    return None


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
    events = doc.get("Events") if isinstance(doc, dict) else None
    if not isinstance(events, list):
        return None
    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("EventType") or "").strip()
        if event_type not in {"Preempt", "Freeze", "Reboot", "Redeploy", "Terminate"}:
            continue
        kind = "spot_preemption" if event_type in {"Preempt", "Terminate"} else "scheduled_maintenance"
        deadline = _parse_iso_utc(event.get("NotBefore") if isinstance(event.get("NotBefore"), str) else None)
        notice_window_s = max(0, round((deadline - current).total_seconds())) if deadline else 30
        return DetectedInterruption(
            kind=kind,
            source="worker_metadata",
            detected_at=current.isoformat(),
            deadline_at=None if deadline is None else deadline.isoformat(),
            notice_window_s=notice_window_s,
            detail=f"azure scheduled-event={event_type}",
        )
    return None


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
        if provider == "gcp":
            notice = probe_gcp_interruption(fetch=fetch, timeout_s=timeout_s, now=current)
        elif provider == "aws":
            notice = probe_aws_interruption(fetch=fetch, timeout_s=timeout_s, now=current)
        elif provider == "azure":
            notice = probe_azure_interruption(fetch=fetch, timeout_s=timeout_s, now=current)
        else:
            notice = None
        if notice is not None:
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
    data = json.dumps(notice.to_payload()).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-Eyvan-Workload-Token": workload_token,
    }
    urlopen_options = control_plane_urlopen_options(endpoint)
    for attempt in range(HTTP_ATTEMPTS):
        request = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s, **urlopen_options) as response:
                status = getattr(response, "status", 200)
                if 200 <= int(status) < 300:
                    return True
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP_STATUS:
                logger.warning("control plane rejected interruption notice with HTTP %s", exc.code)
                return False
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.debug("interruption notice delivery failed (attempt %d): %s", attempt + 1, exc)
        if attempt + 1 < HTTP_ATTEMPTS:
            time.sleep(retry_delay(attempt))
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
        self._control_plane_url = control_plane_url
        self._workload_id = workload_id
        self._workload_token = workload_token
        self._poll_interval_s = max(0.25, poll_interval_s)
        self._providers = providers
        self._fetch = fetch
        self._on_notice = on_notice
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sent_key: tuple[str, int | None] | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"eyvan-interruption-watcher-{self._workload_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def poll_once(self) -> DetectedInterruption | None:
        notice = probe_cloud_interruption(fetch=self._fetch, providers=self._providers)
        if notice is None:
            return None
        key = (notice.kind, notice.notice_window_s)
        should_send = self._last_sent_key is None or (
            key[0] != self._last_sent_key[0]
            or (key[1] is not None and (self._last_sent_key[1] is None or key[1] < self._last_sent_key[1] - 30))
        )
        if should_send:
            delivered = post_interruption_notice(
                control_plane_url=self._control_plane_url,
                workload_id=self._workload_id,
                workload_token=self._workload_token,
                notice=notice,
            )
            if delivered:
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
