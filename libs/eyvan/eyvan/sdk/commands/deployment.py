# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Detect locally deployed Eyvan components older than the source tree."""

from __future__ import annotations

import json
import typing as tp
from contextlib import suppress
from pathlib import Path

WORKER_WHEEL_COMPONENT = "staged worker wheel"


def newest_source_mtime() -> float | None:
    """Return the newest Eyvan source mtime, or ``None`` outside a checkout."""
    import eyvan

    root = Path(eyvan.__file__).resolve().parent
    if not (root.parent / "pyproject.toml").is_file():
        return None
    return max((p.stat().st_mtime for p in root.rglob("*.py") if "__pycache__" not in p.parts), default=None)


def process_started_at(pid: int) -> float | None:
    """Return when a PID started, or ``None`` when that cannot be read."""
    import subprocess
    from datetime import datetime

    res = subprocess.run(("ps", "-o", "lstart=", "-p", str(pid)), capture_output=True, text=True, check=False)
    if res.returncode == 0 and (stamp := res.stdout.strip()):
        with suppress(ValueError):
            return datetime.strptime(stamp, "%a %b %d %H:%M:%S %Y").timestamp()
    return None


def running_component_pids() -> dict[str, int]:
    """Return each locally supervised component's recorded PID."""
    from eyvan.server.local.daemon import LocalDaemonPaths, LocalDaemonRecord

    directory = LocalDaemonPaths().resolved_directory
    pids = {}
    for label, pattern in (("control plane", "control-plane-*.pid"), ("cell agent", "cell-agent-*.pid")):
        for path in sorted(directory.glob(pattern)):
            with suppress(OSError, ValueError):
                if (rec := LocalDaemonRecord.from_json(json.loads(path.read_text("utf-8")))) is not None:
                    pids[f"{label} ({rec.endpoint.url})"] = rec.pid
    return pids


def stale_components(
    *,
    runtime_profile_path: str | Path | None,
    newest_source: float | None = None,
    component_pids: tp.Mapping[str, int] | None = None,
) -> tuple[str, ...]:
    """Return every local component running code older than the source tree."""
    if (newest := newest_source_mtime() if newest_source is None else newest_source) is None:
        return ()
    stale: list[str] = []
    if runtime_profile_path is not None:
        with suppress(OSError):
            if (p := Path(runtime_profile_path).expanduser()).is_file() and p.stat().st_mtime < newest:
                stale.append(WORKER_WHEEL_COMPONENT)
    for name, pid in (running_component_pids() if component_pids is None else component_pids).items():
        if (started := process_started_at(pid)) is not None and started < newest:
            stale.append(name)
    return tuple(sorted(stale))


__all__ = (
    "WORKER_WHEEL_COMPONENT",
    "newest_source_mtime",
    "process_started_at",
    "running_component_pids",
    "stale_components",
)
