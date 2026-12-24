# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read producer-reported aggregates, never profiler endpoints, files or traces.

Use run.summary(**{f"profile_v1_{attempt}": record}) once per window. Summary
keys are last-write-wins across retries, so each attempt gets its own key.
The record contains run_id, attempt, inclusive first_step and last_step, and
nonempty total_ms (category -> measured milliseconds over that window; memory
means time, not bytes). Categories may overlap. For comparison include lowercase
SHA-256 hex fingerprints of canonical model, topology and effective configuration
in model_sha256, topology_sha256 and config_sha256. These are producer assertions,
not independent measurements. No summary value is a trusted artifact reference.
"""

from __future__ import annotations

import json
import typing as tp

from eyvan.records import Principal
from eyvan.server.api._http import finite_number
from eyvan.server.api.mcp_routes import _RUN_ID, McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.api.mcp_tracking import _SHA256, _count, _mapping, _run_detail, _safe
from eyvan.server.api.tracking_proxy import require_project_member
from eyvan.track._format import MAX_ATTEMPT

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_CATEGORIES = ("compute", "communication", "input", "compilation", "memory", "idle")
_FINGERPRINTS = ("model_sha256", "topology_sha256", "config_sha256")
_FIELDS = {"run_id", "attempt", "first_step", "last_step", "total_ms", *_FINGERPRINTS}


def _selection(args: _Obj, prefix: str = "") -> tuple[str, int]:
    rid = _safe(_opt_str(args, prefix + "run_id", 128, req=True), _RUN_ID)
    if rid is None:
        raise McpToolError(f"invalid {prefix}run_id", status=400)
    attempt = _integer(args, prefix + "attempt", default=-1, low=0, high=MAX_ATTEMPT)
    if attempt < 0:
        raise McpToolError(f"{prefix}attempt is required", status=400)
    return rid, attempt


def _times(raw: object) -> dict[str, float] | None:
    if not isinstance(raw, dict) or not 1 <= len(raw) <= len(_CATEGORIES):
        return None
    times = {}
    for key, value in raw.items():
        ms = finite_number(value)
        if key not in _CATEGORIES or ms is None or not 0 <= ms <= 2**53 - 1:
            return None
        times[key] = ms
    return times


def _project(run: _Obj, attempt: int) -> tuple[_Obj, dict[str, str]]:
    rid = run["run_id"]
    identity = {"run_id": rid, "attempt": attempt}

    def unavailable(reason: str) -> tuple[_Obj, dict[str, str]]:
        return {**identity, "available": False, "reason": reason, "missing_categories": list(_CATEGORIES)}, {}

    rows = run.get("attempt_list")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ATTEMPT + 1:
        return unavailable("missing_or_invalid_attempt_list")
    seen = set()
    selected = None
    for row in rows:
        number = _count(_mapping(row).get("attempt"))
        if number is None or number > MAX_ATTEMPT or number in seen:
            return unavailable("invalid_attempt_list")
        seen.add(number)
        if number == attempt:
            selected = row
    if selected is None:
        return unavailable("attempt_not_found")
    profile = _mapping(run.get("summary")).get(f"profile_v1_{attempt}")
    if profile is None:
        return unavailable("missing_profile")
    if not isinstance(profile, dict) or len(profile) > len(_FIELDS) or not profile.keys() <= _FIELDS:
        return unavailable("invalid_profile")
    if profile.get("run_id") != rid or _count(profile.get("attempt")) != attempt:
        return unavailable("profile_identity_mismatch")
    first, last = _count(profile.get("first_step")), _count(profile.get("last_step"))
    lower, upper = _count(selected.get("first_step")), _count(selected.get("last_step"))
    if lower is None or upper is None:
        return unavailable("missing_attempt_step_bounds")
    if first is None or last is None or not lower <= first <= last <= upper:
        return unavailable("invalid_step_window")
    times = _times(profile.get("total_ms"))
    if times is None:
        return unavailable("missing_or_invalid_times")
    fingerprints = {}
    for key in _FINGERPRINTS:
        if key in profile:
            value = profile[key]
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                return unavailable("invalid_fingerprint")
            fingerprints[key] = value
    return {
        **identity,
        "available": True,
        "first_step": first,
        "last_step": last,
        "total_ms": times,
        "missing_categories": [k for k in _CATEGORIES if k not in times],
        "missing_fingerprints": [k for k in _FINGERPRINTS if k not in fingerprints],
    }, fingerprints


async def profile_summary(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Compare only matching windows and measured categories, current minus baseline."""
    org, project = sc.require()
    require_project_member(svc, p, org_id=org, project_id=project)
    rid, attempt = _selection(args)
    baseline = _selection(args, "baseline_") if {"baseline_run_id", "baseline_attempt"} & args.keys() else None
    run = await _run_detail(svc, p, sc, rid)
    current, ids = _project(run, attempt)
    result = {"schema_version": 1, "source": "producer_summary", **current, "baseline": None, "comparison": None}
    if baseline is None:
        return result
    # Each detail GET independently enforces tracker visibility, including for a private baseline.
    other_run = await _run_detail(svc, p, sc, baseline[0])
    other, other_ids = _project(other_run, baseline[1])
    result["baseline"] = other
    if not current["available"] or not other["available"]:
        result["comparison"] = {"status": "unavailable", "reason": "missing_profile_evidence"}
    elif current["missing_fingerprints"] or other["missing_fingerprints"]:
        result["comparison"] = {"status": "unavailable", "reason": "missing_fingerprints"}
    else:
        mismatches = [k for k in _FINGERPRINTS if ids[k] != other_ids[k]]
        mismatches.extend(k for k in ("first_step", "last_step") if current[k] != other[k])
        # A conflicting run-level manifest can veto, but never replace, attempt evidence.
        # Compare the original JSON internally: a public/redacted digest can collapse
        # distinct mesh layouts. Never include these strings or their digests in results.
        configs = [json.dumps(r.get("config"), sort_keys=True, allow_nan=False) for r in (run, other_run)]
        if configs[0] != configs[1]:
            mismatches.append("tracker_config")
        if mismatches:
            result["comparison"] = {"status": "incompatible", "mismatches": mismatches}
        else:
            a, b = current["total_ms"], other["total_ms"]
            deltas = {k: a[k] - b[k] for k in _CATEGORIES if k in a and k in b}
            result["comparison"] = (
                {"status": "compared", "delta_ms": deltas}
                if deltas
                else {"status": "unavailable", "reason": "no_common_categories"}
            )
    return result
