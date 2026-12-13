# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Releasing bounded fan-out waves and placing heterogeneous groups atomically."""

from __future__ import annotations

from eyvan.records import (
    CoordinationKind,
    ExpansionAdmissionRecord,
    ExpansionAdmissionState,
    WorkloadRecord,
    WorkloadState,
    utcnow,
)
from eyvan.server.controller._support import logger, new_audit_event
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.batch import task_index
from eyvan.server.service.errors import ConflictError, InputError
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES


class _ControllerExpansion:
    """Bounded fan-out wave admission and atomic group placement."""

    async def release_expansion_waves_once(self) -> int:
        """Release the next wave of children for every active expansion admission."""

        ledgers = await self._cached_expansion_admissions()
        if not ledgers:
            return 0
        released = 0
        for ledger in ledgers:
            released += await self._release_one_expansion_wave(ledger)
        return released

    async def _release_one_expansion_wave(self, ledger: ExpansionAdmissionRecord) -> int:
        async with self.repository.transaction() as tx:
            current = await tx.get_expansion_admission(ledger.workload_id)
            if current is None or current.state is not ExpansionAdmissionState.ADMITTING:
                return 0
            coordinator = await tx.get_workload(current.workload_id)
            if coordinator is None or coordinator.state in TERMINAL_WORKLOAD_STATES:
                await self._close_expansion_ledger(tx, current, reason="coordinator is no longer running")
                return 0
            children = await tx.list_child_workloads(current.workload_id)
            candidates = self._wave_release_candidates(children)
            waiting = [child for child in candidates if not child.schedulable and child.state is WorkloadState.PENDING]
            if not waiting and not any(
                not child.schedulable and child.state is WorkloadState.PENDING for child in children
            ):
                await self._close_expansion_ledger(tx, current, reason="every child has been released")
                return 0
            occupying = sum(1 for child in children if child.schedulable and child.state not in TERMINAL_WORKLOAD_STATES)
            openings = current.wave_size - occupying
            releasing = waiting[:openings] if openings >= 1 else []
            if not releasing:
                return 0
            now = utcnow()
            for child in releasing:
                await tx.put_workload(
                    child.model_copy(
                        update={
                            "schedulable": True,
                            "scheduling_reason": "expansion wave admitted; waiting for scheduling",
                            "updated_at": now,
                        }
                    )
                )
                await tx.append_event(
                    new_audit_event(
                        actor=self._principal.subject,
                        org_id=child.org_id,
                        project_id=child.project_id,
                        entity_type="workload",
                        entity_id=child.id,
                        action="workload.wave_admitted",
                        payload={
                            "expansion_id": current.id,
                            "coordinator": current.workload_id,
                            "wave_size": current.wave_size,
                        },
                    )
                )
            released_total = min(current.released_children + len(releasing), current.total_children)
            await tx.put_expansion_admission(
                current.model_copy(update={"released_children": released_total, "updated_at": now})
            )
            return len(releasing)

    @staticmethod
    def _wave_release_candidates(children: list[WorkloadRecord]) -> list[WorkloadRecord]:
        candidates = [child for child in children if not child.depends_on]
        return sorted(candidates, key=lambda child: (task_index(child.spec.environment), child.spec.name, child.id))

    async def _close_expansion_ledger(
        self, tx: RepositorySession, ledger: ExpansionAdmissionRecord, *, reason: str
    ) -> None:
        logger.debug("closing expansion admission %s: %s", ledger.id, reason)
        await tx.put_expansion_admission(
            ledger.model_copy(update={"state": ExpansionAdmissionState.COMPLETE, "updated_at": utcnow()})
        )

    async def place_admitted_groups_once(self) -> int:
        if not self.settings.atomic_group_placement or self.service.scheduler is None:
            return 0
        coordinators = [
            workload
            for workload in await self._cached_pending_workloads()
            if workload.coordination_kind is CoordinationKind.GROUP
        ]
        if not coordinators:
            return 0
        placed = 0
        for coordinator in coordinators:
            try:
                members = await self.service.place_group_atomically(
                    self._principal, coordinator_id=coordinator.id, lease_ttl_s=self.settings.lease_ttl_s
                )
            except (ConflictError, InputError) as exc:
                logger.warning("could not place group %s atomically: %s", coordinator.id, exc)
                continue
            placed += len(members)
        return placed


__all__ = ("_ControllerExpansion",)
