# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only in-job progress reporting channel."""

from __future__ import annotations

import json
import math
import os
import time
import typing as tp
import urllib.error
import urllib.request

from eyvan._internal.plane_tls import control_plane_urlopen_options
from eyvan.worker.runtime.http_retry import env_rank, urlopen_retry

PROGRESS_URL_ENV = "EYVAN_PROGRESS_URL"
PROGRESS_TOKEN_ENV = "EYVAN_MANAGED_RESULT_TOKEN"
_TIMEOUT_S = 10.0


def _attempt(environ: tp.Mapping[str, str]) -> int:
    try:
        return max(int(environ.get("EYVAN_ATTEMPT", "1")), 1)
    except ValueError:
        return 1


def report_progress(
    *,
    step: int | None = None,
    total: int | None = None,
    message: str = "",
    metrics: tp.Mapping[str, float] | None = None,
    environment: tp.Mapping[str, str] | None = None,
) -> bool:
    """Best-effort report of rank progress to Eyvan without aborting the job on transport errors."""
    if step is not None and step < 0:
        raise ValueError("progress step must not be negative")
    if total is not None and total < 0:
        raise ValueError("progress total must not be negative")
    if step is not None and total is not None and step > total:
        raise ValueError("progress step must not exceed total")
    values = {str(k): float(v) for k, v in (metrics or {}).items()}
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"progress metric {name!r} must be a finite number")
    environ = os.environ if environment is None else environment
    url = environ.get(PROGRESS_URL_ENV, "")
    token = environ.get(PROGRESS_TOKEN_ENV, "")
    if not url or not token:
        return False
    payload = json.dumps(
        {
            "rank": env_rank(environ),
            "attempt": _attempt(environ),
            "step": step,
            "total": total,
            "message": message[:512],
            "metrics": values,
        }
    ).encode()
    req = urllib.request.Request(
        url, data=payload, method="POST", headers={"Content-Type": "application/json", "X-Eyvan-Artifact-Token": token}
    )
    try:
        urlopen_retry(req, timeout=_TIMEOUT_S, urlopen_options=control_plane_urlopen_options())
        return True
    except urllib.error.HTTPError as exc:
        exc.close()
        return False
    except Exception:
        return False


_ = time  # preserve seam for tests patching progress.time.sleep
__all__ = ("PROGRESS_TOKEN_ENV", "PROGRESS_URL_ENV", "report_progress")
