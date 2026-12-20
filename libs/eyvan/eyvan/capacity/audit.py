# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Transition-only structured logging for capacity lifecycle changes."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from eyvan._internal.compat import StrEnum
from eyvan.capacity import DEFINITIVE_CAPACITY_LOSS_STATUSES, READY_CAPACITY_STATUSES, CapacityStatus
from eyvan.records import CellRecord, CellState
from eyvan.secrets import redact_secret_material


class CapacityLifecycleEvent(StrEnum):
    """Operator-visible events in one physical capacity lifecycle."""

    PLANNED = "planned"
    REQUESTING = "requesting"
    PROVISIONING = "provisioning"
    PROVIDER_TRANSITION = "provider_transition"
    READY = "ready"
    PREEMPTED = "preempted"
    UNHEALTHY = "unhealthy"
    LOST = "lost"
    RETRY = "retry"
    REPLACEMENT = "replacement"
    REMOVED = "removed"


class CapacityReplacementReason(StrEnum):
    """Closed planner reasons for retiring capacity before replacement."""

    PROVIDER_LOST = "provider_lost"
    TEMPLATE_CHANGED = "template_changed"
    PROVISIONING_TIMEOUT = "provisioning_timeout"
    UNHEALTHY = "unhealthy"
    SHARED_QUOTA_REBALANCE = "shared_quota_rebalance"


_WARNING_EVENTS = frozenset(
    {
        CapacityLifecycleEvent.PREEMPTED,
        CapacityLifecycleEvent.UNHEALTHY,
        CapacityLifecycleEvent.LOST,
        CapacityLifecycleEvent.REPLACEMENT,
    }
)
_QUOTED_FIELDS = frozenset({"fleet", "pool", "cell", "provider", "project", "location", "resource", "reason"})
# Leave the closing quote of a gcloud JSON message intact for later extraction.
_BEARER = re.compile(r'\bbearer\s+\S[^\s"]*', re.IGNORECASE)


def redact_provider_diagnostic(raw: str) -> str:
    """Strip capabilities and echoed HTTP bearer credentials before logging or storage."""
    return _BEARER.sub("Bearer <redacted>", redact_secret_material(raw))


def _encoded(value: str) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _resource_context(cell: CellRecord) -> tuple[str, str]:
    if cell.capacity.tpu:
        return "tpu", cell.accelerator_type or f"{cell.capacity.tpu}-tpu"
    if cell.capacity.gpu:
        return "gpu", cell.accelerator_type or f"{cell.capacity.gpu}-gpu"
    cpu = cell.capacity.cpu
    return "cpu", f"{int(cpu) if float(cpu).is_integer() else f'{cpu:g}'}-cpu"


@dataclass
class CapacityLifecycleLogger:
    """Classify and emit durable capacity transitions without poll noise."""

    logger: logging.Logger
    sink_path: str | None = None

    def __post_init__(self) -> None:
        self._sink_handle = open(self.sink_path, "a", encoding="utf-8") if self.sink_path else None

    def close(self) -> None:
        if self._sink_handle is not None:
            self._sink_handle.close()
            self._sink_handle = None

    @staticmethod
    def classify(previous: CellRecord, current: CellRecord) -> CapacityLifecycleEvent | None:
        if previous.state is current.state and previous.provider_phase is current.provider_phase:
            return None
        if current.state is CellState.DELETED:
            return CapacityLifecycleEvent.REMOVED
        if current.state is CellState.READY:
            return CapacityLifecycleEvent.READY
        if previous.state is CellState.READY and current.state is CellState.REGISTERING:
            return (
                CapacityLifecycleEvent.UNHEALTHY
                if current.provider_phase in READY_CAPACITY_STATUSES
                else CapacityLifecycleEvent.PREEMPTED
            )
        if current.state is CellState.UNAVAILABLE:
            return (
                CapacityLifecycleEvent.LOST
                if current.provider_phase in DEFINITIVE_CAPACITY_LOSS_STATUSES
                else CapacityLifecycleEvent.UNHEALTHY
            )
        if previous.state is CellState.UNAVAILABLE and current.state is CellState.REGISTERING:
            return CapacityLifecycleEvent.RETRY
        if current.provider_phase is CapacityStatus.REQUESTING:
            return CapacityLifecycleEvent.REQUESTING
        if (
            current.provider_phase is CapacityStatus.PROVISIONING
            and previous.provider_phase is not CapacityStatus.PROVISIONING
        ):
            return CapacityLifecycleEvent.PROVISIONING
        return (
            CapacityLifecycleEvent.PROVIDER_TRANSITION if previous.provider_phase is not current.provider_phase else None
        )

    def transition(self, previous: CellRecord, current: CellRecord, *, reason: str | None = None) -> bool:
        if (event := self.classify(previous, current)) is None:
            return False
        self.event(event, current, previous=previous, reason=reason)
        return True

    def event(
        self,
        event: CapacityLifecycleEvent,
        current: CellRecord,
        *,
        previous: CellRecord | None = None,
        reason: str | None = None,
    ) -> None:
        kind, shape = _resource_context(current)
        record: dict[str, object] = {
            "event": event.value,
            "fleet": current.labels.get("eyvan_fleet", "-"),
            "pool": current.pool_id,
            "cell": current.id,
            "provider": current.provider,
            "project": current.provider_project,
            "location": current.zone or current.region,
            "resource_kind": kind,
            "resource": shape,
            "workers": current.worker_count,
            "capacity_class": current.capacity_class.value,
            "cell_state": current.state.value,
            "provider_state": "none" if current.provider_phase is None else current.provider_phase.value,
            "previous_cell_state": "absent" if previous is None else previous.state.value,
            "previous_provider_state": "none"
            if previous is None or previous.provider_phase is None
            else previous.provider_phase.value,
        }
        if reason is not None:
            record["reason"] = redact_provider_diagnostic(reason)[:500]
        parts = [
            f"{k}={_encoded(str(v if v is not None else '-')) if k in _QUOTED_FIELDS else v}" for k, v in record.items()
        ]
        message = "capacity lifecycle " + " ".join(parts)
        self.logger.log(logging.WARNING if event in _WARNING_EVENTS else logging.INFO, "%s", message)
        if self._sink_handle is not None:
            try:
                self._sink_handle.write(json.dumps({**record, "message": message}, sort_keys=True) + "\n")
                self._sink_handle.flush()
            except OSError as error:
                self.logger.warning("capacity lifecycle sink write failed: %s", error)


__all__ = (
    "CapacityLifecycleEvent",
    "CapacityLifecycleLogger",
    "CapacityReplacementReason",
    "redact_provider_diagnostic",
)
