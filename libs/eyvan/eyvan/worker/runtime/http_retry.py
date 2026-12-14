# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The one stdlib-only retry policy every in-job HTTP call to the control plane uses."""

from __future__ import annotations

import http.client
import math
import time
import typing as tp
import urllib.error
import urllib.request

HTTP_ATTEMPTS = 3
RETRYABLE_HTTP_STATUS = frozenset((408, 425, 429, 500, 502, 503, 504))
_TRANSPORT_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError)


def retry_delay(error: urllib.error.HTTPError | None, attempt: int) -> float:
    """Return a bounded retry delay, honoring a valid ``Retry-After`` header."""
    if error is not None and error.headers is not None and (retry_after := error.headers.get("Retry-After")) is not None:
        try:
            delay = float(retry_after)
            if math.isfinite(delay):
                return min(max(delay, 0.0), 30.0)
        except ValueError:
            pass
    return min(0.25 * (2**attempt), 2.0)


def env_rank(environment: tp.Mapping[str, str]) -> int:
    """Return this process's non-negative distributed rank from standard env vars, or ``0``."""
    for name in ("EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID"):
        if (raw := environment.get(name)) is not None:
            try:
                if (rank := int(raw)) >= 0:
                    return rank
            except ValueError:
                continue
    return 0


def urlopen_retry(
    request: str | urllib.request.Request,
    *,
    timeout: float,
    urlopen_options: tp.Mapping[str, tp.Any] | None = None,
    max_bytes: int | None = None,
) -> tuple[int, bytes]:
    """Open ``request`` with bounded retries, returning ``(status, body)``."""
    opts = urlopen_options or {}
    for attempt in range(HTTP_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=timeout, **opts) as response:
                body = response.read(max_bytes + 1) if max_bytes is not None else response.read()
                return int(getattr(response, "status", 200)), body
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP_STATUS or attempt == HTTP_ATTEMPTS - 1:
                raise
            delay = retry_delay(exc, attempt)
            exc.close()
        except _TRANSPORT_ERRORS:
            if attempt == HTTP_ATTEMPTS - 1:
                raise
            delay = retry_delay(None, attempt)
        time.sleep(delay)
    raise AssertionError("unreachable")


__all__ = ("HTTP_ATTEMPTS", "RETRYABLE_HTTP_STATUS", "env_rank", "retry_delay", "urlopen_retry")
