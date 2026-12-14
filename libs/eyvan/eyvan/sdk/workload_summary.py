# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Human-readable rendering of one durable workload record."""

from __future__ import annotations

import typing as tp

from eyvan._internal.json_types import JsonObject, is_json_object

_HASH_PREFIX = 12


def _text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _resources(gang: object) -> str | None:
    if not is_json_object(gang) or not is_json_object(per_replica := gang.get("per_replica")):
        return None
    parts: list[str] = []
    for key, label in (("tpu", "TPU"), ("gpu", "GPU")):
        if isinstance(count := per_replica.get(key), (int, float)) and count > 0:
            parts.append(f"{int(count)} {label}")
    for key, label in (("cpu", "CPU"), ("memory_gib", "GiB")):
        if isinstance(val := per_replica.get(key), (int, float)) and val > 0:
            parts.append(f"{val:g} {label}")
    shape = ", ".join(parts) or None
    replicas = gang.get("replicas")
    return f"{replicas} x ({shape})" if shape and isinstance(replicas, int) and replicas > 1 else shape


def _runs(execution: object) -> tuple[str, str] | None:
    if not is_json_object(execution):
        return None
    kind = execution.get("kind")
    if kind == "command":
        return ("command", cmd) if (cmd := _text(execution.get("command"))) else None
    if kind == "callable":
        digest = _text(execution.get("sha256"))
        python = _text(execution.get("python"))
        if digest is None:
            return ("callable", f"python {python}") if python else None
        return ("callable", f"sha256:{digest[:_HASH_PREFIX]}" + (f" · python {python}" if python else ""))
    return None


def _blocked(record: JsonObject) -> str | None:
    for field in ("failure_reason", "autoscale_block_reason", "scheduling_reason"):
        if reason := _text(record.get(field)):
            return reason
    if is_json_object(denial := record.get("queue_admission_denial")):
        shape = _text(denial.get("accelerator_type"))
        zone = _text(denial.get("zone"))
        located = " ".join(part for part in (shape, f"in {zone}" if zone else "") if part)
        return f"the provider refused a queued request for {located}" if located else "the provider refused the request"
    if record.get("schedulable") is False:
        return "not schedulable; no enabled pool matches this request"
    return None


def format_user_progress(reports: object) -> tuple[str, ...]:
    """Render self-reported ``UserProgressReport`` entries as compact human lines."""

    if not isinstance(reports, list):
        return ()
    valid = [entry for entry in reports if is_json_object(entry)]
    if not valid:
        return ()
    multi_rank = len(valid) > 1
    lines: list[str] = []
    for entry in valid:
        parts: list[str] = []
        step = entry.get("step")
        total = entry.get("total")
        if isinstance(step, int) and not isinstance(step, bool):
            if isinstance(total, int) and not isinstance(total, bool) and total > 0:
                parts.append(f"step {step}/{total} ({min(100, round(step / total * 100))}%)")
            else:
                parts.append(f"step {step}")
        if is_json_object(metrics := entry.get("metrics")) and metrics:
            parts.append(
                ", ".join(
                    f"{k}={v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k}={v}"
                    for k, v in sorted(metrics.items())
                )
            )
        if message := _text(entry.get("message")):
            parts.append(message)
        if parts:
            rank = entry.get("rank")
            prefix = f"rank {rank}: " if multi_rank and isinstance(rank, int) and not isinstance(rank, bool) else ""
            lines.append(f"{prefix}{' · '.join(parts)}")
    return tuple(lines)


def summarize(record: JsonObject) -> tuple[str, ...]:
    """Render one workload record as aligned lines."""

    spec = record.get("spec") if is_json_object(record.get("spec")) else {}
    lines: list[str] = []

    def row(label: str, value: str | None) -> None:
        if value:
            lines.append(f"  {label:<11} {value}")

    name = _text(spec.get("name"))
    row("workload", (_text(record.get("id")) or "unknown") + (f" ({name})" if name else ""))
    attempt = record.get("attempt")
    attempt_note = f" · attempt {attempt}" if isinstance(attempt, int) and attempt > 1 else ""
    row("state", f"{_text(record.get('state')) or 'unknown'}{attempt_note}")
    row("blocked by", _blocked(record))

    execution = spec.get("execution")
    if runs := _runs(execution):
        row(*runs)
    workspace = _text(spec.get("workspace")) or (
        _text(execution.get("workspace_uri")) if is_json_object(execution) else None
    )
    row("workspace", workspace)

    if shape := _text(spec.get("accelerator_type")):
        cap = _text(spec.get("capacity_class"))
        row("shape", shape + (f" · {cap}" if cap else ""))
    row("resources", _resources(spec.get("gang")))
    if isinstance(pods := spec.get("cell_group_count"), int) and pods > 1:
        row("slices", f"{pods}, allocated together")

    metadata = spec.get("metadata") if is_json_object(spec.get("metadata")) else {}
    pool = _text(metadata.get("eyvan_pool"))
    alternates = [item for item in (_text(metadata.get("eyvan_pool_alternates")) or "").split(",") if item.strip()]
    zones = spec.get("allowed_zones")
    where = ", ".join(v for v in zones if isinstance(v, str)) if isinstance(zones, list) else ""
    if alternates:
        row("requested", f"{pool or 'unknown'} or {len(alternates)} alternate pool(s)")
        row("region", where or None)
    else:
        row("placed on", pool)
        row("region", where or _text(spec.get("region")))

    row("lease", _text(record.get("lease_id")))
    counts = [
        f"{n} {label}(s)"
        for key, label in (("failure_count", "failure"), ("preemption_count", "preemption"))
        if isinstance(n := record.get(key), int) and n
    ]
    row("retries", ", ".join(counts))
    for line in format_user_progress(record.get("user_progress")):
        row("progress", line)
    row("submitted", _text(record.get("created_by")))
    row("at", _text(record.get("created_at")))
    return tuple(lines)


def render(record: object) -> tuple[str, ...]:
    return summarize(record) if is_json_object(record) else ()


__all__ = ("format_user_progress", "render", "summarize")

if tp.TYPE_CHECKING:  # pragma: no cover
    _: tp.Callable[[JsonObject], tuple[str, ...]] = summarize
