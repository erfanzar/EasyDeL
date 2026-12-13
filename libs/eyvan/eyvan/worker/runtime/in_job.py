# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only child workload submission from inside a running Eyvan job."""

from __future__ import annotations

import json
import os
import typing as tp
import urllib.error
import urllib.request
from dataclasses import dataclass

from eyvan._internal.plane_tls import control_plane_urlopen_options
from eyvan.worker.runtime.http_retry import env_rank, urlopen_retry

CHILDREN_URL_ENV = "EYVAN_CHILDREN_URL"
WORKLOAD_TOKEN_ENV = "EYVAN_WORKLOAD_TOKEN"
_TIMEOUT_S = 30.0


class NotRunningUnderEyvan(RuntimeError):
    """Raised when in-job submission is attempted outside a capable job."""


class ChildSubmissionError(RuntimeError):
    """Raised when the control plane refused or could not accept a child."""


@dataclass(frozen=True, slots=True)
class InJobContext:
    workload_id: str
    attempt: int
    rank: int
    children_url: str
    token: str

    @property
    def is_coordinator(self) -> bool:
        return self.rank == 0


def in_job_context(environment: tp.Mapping[str, str] | None = None) -> InJobContext | None:
    """Return this process's Eyvan context, or ``None`` outside a capable job."""
    env = os.environ if environment is None else environment
    url = env.get(CHILDREN_URL_ENV, "")
    token = env.get(WORKLOAD_TOKEN_ENV, "")
    wid = env.get("EYVAN_WORKLOAD_ID", "")
    if not url or not token or not wid:
        return None
    try:
        attempt = max(int(env.get("EYVAN_ATTEMPT") or "1"), 1)
    except ValueError:
        attempt = 1
    return InJobContext(wid, attempt, env_rank(env), url, token)


def submit_child(
    spec: tp.Mapping[str, object],
    *,
    idempotency_key: str,
    all_ranks: bool = False,
    environment: tp.Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Submit one child workload and return the created record."""
    if (ctx := in_job_context(environment)) is None:
        raise NotRunningUnderEyvan(
            "this process holds no Eyvan workload capability; submit with can_submit_children=True"
        )
    if not ctx.is_coordinator and not all_ranks:
        raise NotRunningUnderEyvan(
            f"rank {ctx.rank} may not submit children; pass all_ranks=True to submit from every rank"
        )
    req = urllib.request.Request(
        ctx.children_url,
        data=json.dumps({"spec": dict(spec)}).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Eyvan-Workload-Token": ctx.token,
            "Idempotency-Key": idempotency_key,
        },
    )
    try:
        _, raw = urlopen_retry(req, timeout=_TIMEOUT_S, urlopen_options=control_plane_urlopen_options())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")[:512]
        exc.close()
        raise ChildSubmissionError(f"child submission refused with HTTP {exc.code}: {body}") from exc
    except Exception as exc:
        raise ChildSubmissionError(f"child submission could not reach the control plane: {exc}") from exc
    if not isinstance(doc := json.loads(raw), dict):
        raise ChildSubmissionError("control plane returned an unexpected child record")
    return doc


__all__ = (
    "CHILDREN_URL_ENV",
    "WORKLOAD_TOKEN_ENV",
    "ChildSubmissionError",
    "InJobContext",
    "NotRunningUnderEyvan",
    "in_job_context",
    "submit_child",
)
