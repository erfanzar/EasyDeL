# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only in-job progress reporting channel."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import typing as tp
import urllib.error
import urllib.request

from eyvan._internal.plane_tls import control_plane_urlopen_options
from eyvan.worker.runtime.http_retry import env_rank, urlopen_retry
from eyvan.worker.runtime.preemption import RESUME_CHECKPOINT_URI_ENV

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
    return _post(
        environ,
        {
            "rank": env_rank(environ),
            "attempt": _attempt(environ),
            "step": step,
            "total": total,
            "message": message[:512],
            "metrics": values,
        },
    )


def _restore_rank(environ: tp.Mapping[str, str]) -> int | None:
    """Never turn malformed distributed metadata into a rank-zero acknowledgement."""
    raw = environ.get("EYVAN_DISTRIBUTED_PROCESS_ID", environ.get("JAX_PROCESS_ID"))
    count = environ.get("EYVAN_DISTRIBUTED_PROCESS_COUNT", environ.get("JAX_PROCESS_COUNT"))
    try:
        if raw is None:
            if environ.get("EYVAN_JAX_MULTIHOST") == "1" or int(environ.get("EYVAN_REPLICA_COUNT", "1")) != 1:
                return None
            return 0 if count is None or int(count) == 1 else None
        rank = int(raw)
        return rank if rank >= 0 and (count is None or rank < int(count)) else None
    except ValueError:
        return None


def report_checkpoint_restore(
    uri: str,
    *,
    step: int,
    input_state_restored: bool | None = None,
    cache_restored: bool | None = None,
    environment: tp.Mapping[str, str] | None = None,
) -> bool:
    """Call only after the application has restored this rank's explicitly requested checkpoint.

    Only the URI digest is reported. Return False for missing or mismatched
    attempt context or failed delivery. Unspecified restore flags remain unknown.
    """
    if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < 2**63:
        raise ValueError("restore step must be an integer between 0 and 2**63 - 1")
    for flag in (input_state_restored, cache_restored):
        if flag is not None and not isinstance(flag, bool):
            raise ValueError("input_state_restored and cache_restored must be booleans or None")
    environ = os.environ if environment is None else environment
    checkpoint = uri.strip()
    if not checkpoint or checkpoint != environ.get(RESUME_CHECKPOINT_URI_ENV, "").strip():
        return False
    try:
        attempt = int(environ.get("EYVAN_ATTEMPT", ""))
    except ValueError:
        return False
    rank = _restore_rank(environ)
    if attempt <= 0 or rank is None:
        return False
    return _post(
        environ,
        {
            "rank": rank,
            "attempt": attempt,
            "restore": {
                "checkpoint_uri_sha256": hashlib.sha256(checkpoint.encode("utf-8")).hexdigest(),
                "step": step,
                "input_state_restored": input_state_restored,
                "cache_restored": cache_restored,
            },
        },
    )


def _post(environ: tp.Mapping[str, str], body: dict[str, object]) -> bool:
    url = environ.get(PROGRESS_URL_ENV, "")
    token = environ.get(PROGRESS_TOKEN_ENV, "")
    if not url.strip() or not token.strip():
        return False
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "X-Eyvan-Artifact-Token": token},
        )
        urlopen_retry(req, timeout=_TIMEOUT_S, urlopen_options=control_plane_urlopen_options())
        return True
    except urllib.error.HTTPError as exc:
        exc.close()
        return False
    except Exception:
        return False


_ = time  # preserve seam for tests patching progress.time.sleep
__all__ = ("PROGRESS_TOKEN_ENV", "PROGRESS_URL_ENV", "report_checkpoint_restore", "report_progress")
