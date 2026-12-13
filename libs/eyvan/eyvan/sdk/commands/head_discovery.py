# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only discovery of Eyvan-managed control-plane heads in a GCP project."""

from __future__ import annotations

import json
from dataclasses import dataclass

from eyvan.sdk.commands import head as _h

DISCOVERY_TIMEOUT_S = 90.0


@dataclass(frozen=True, slots=True)
class DiscoveredHead:
    """One Eyvan-managed control-plane head discovered in a GCP project."""

    fleet: str
    instance: str
    zone: str
    status: str
    address: str | None = None
    machine_type: str | None = None

    @property
    def url(self) -> str | None:
        return None if self.address is None else f"http://{self.address}:8080"


def discovery_action(project: str) -> _h.HeadAction:
    """Build the server-side filtered gcloud listing for Eyvan-managed heads in ``project``."""
    filt = f"labels.{_h.HEAD_MANAGED_LABEL_KEY}={_h.HEAD_MANAGED_LABEL_VALUE}"
    args = ("compute", "instances", "list", "--project", project, "--filter", filt, "--format", "json")
    msg = f"list instances in {project} carrying Eyvan's control-plane-head label"
    return _h.HeadAction(_h.HeadStep.INSTANCE_LOOKUP, msg, args)


def parse_heads(document: str) -> list[DiscoveredHead]:
    """Parse discovered heads from gcloud JSON output, skipping entries missing the fleet label."""
    from eyvan._internal.json_types import is_json_object

    step = _h.HeadStep.INSTANCE_LOOKUP
    try:
        payload = json.loads(document or "[]")
    except json.JSONDecodeError as exc:
        raise _h.HeadCommandError(step, f"gcloud returned unreadable JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise _h.HeadCommandError(step, "gcloud returned a non-list instance document")
    heads: list[DiscoveredHead] = []
    for item in payload:
        if not is_json_object(item) or not is_json_object(lb := item.get("labels")):
            continue
        if isinstance(fleet := lb.get(_h.HEAD_FLEET_LABEL_KEY), str) and fleet:
            z = item.get("zone")
            mt = item.get("machineType")
            zone = z.rsplit("/", 1)[-1] if isinstance(z, str) and z else ""
            mtype = (mt.rsplit("/", 1)[-1] or None) if isinstance(mt, str) and mt else None
            name = str(item.get("name") or "")
            st = str(item.get("status") or "UNKNOWN")
            heads.append(DiscoveredHead(fleet, name, zone, st, _h._internal_address(item), mtype))
    return sorted(heads, key=lambda h: (h.fleet, h.instance))


def discover_heads(
    project: str, *, runner: _h.HeadCommandRunner | None = None, timeout_s: float = DISCOVERY_TIMEOUT_S
) -> list[DiscoveredHead]:
    """Return every Eyvan-managed control-plane head in ``project``."""
    act = discovery_action(project)
    tm = f"gcloud instance listing timed out after {timeout_s:g} seconds"
    res = _h._invoke_gcloud(runner or _h._run_gcloud, act.step, act.args, timeout=timeout_s, msg=tm)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()[:400]
        raise _h.HeadCommandError(act.step, f"could not list instances in {project}: {detail}")
    return parse_heads(res.stdout)


def configured_project(runner: _h.HeadCommandRunner | None = None, *, timeout_s: float = 20.0) -> str | None:
    """Return gcloud's active configured project, or ``None`` if unavailable or unset."""
    import subprocess

    try:
        res = (runner or _h._run_gcloud)(("config", "get-value", "project"), stdin_text=None, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired):
        return None
    val = (res.stdout or "").strip()
    return None if res.returncode != 0 or not val or val in {"(unset)", "None"} else val


__all__ = (
    "DISCOVERY_TIMEOUT_S",
    "DiscoveredHead",
    "configured_project",
    "discover_heads",
    "discovery_action",
    "parse_heads",
)
