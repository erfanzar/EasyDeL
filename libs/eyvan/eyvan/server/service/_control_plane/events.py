# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s


class EventsMixin:
    """Transactional events and budget-list operations."""

    async def list_budgets(self, principal: s.Principal, *, org_id: str) -> list[s.rec.BudgetRecord]:
        return await self._list_readable(principal, org_id, lambda tx: tx.list_budgets(org_id=org_id))

    async def list_events(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        after_sequence: int = 0,
        entity_type: str | None = None,
        entity_id: str | None = None,
        newest_first: bool = False,
        limit: int = 100,
    ) -> list[s.AuditEvent]:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        async with self._read_session() as tx:
            return await tx.list_events(
                after_sequence=after_sequence,
                org_id=org_id,
                project_id=project_id,
                entity_type=entity_type,
                entity_id=entity_id,
                newest_first=newest_first,
                limit=limit,
            )

    async def list_fleet_events(
        self,
        principal: s.Principal,
        *,
        after_sequence: int = 0,
        entity_type: str | None = None,
        entity_id: str | None = None,
        newest_first: bool = False,
        limit: int = 100,
    ) -> list[s.AuditEvent]:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self._read_session() as tx:
            return await tx.list_events(
                after_sequence=after_sequence,
                entity_type=entity_type,
                entity_id=entity_id,
                newest_first=newest_first,
                limit=limit,
            )

    async def wait_for_events(
        self, principal: s.Principal, *, org_id: str, project_id: str, after_sequence: int, timeout: float | None = None
    ) -> list[s.AuditEvent]:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        return await self.repository.wait_for_events(
            after_sequence=after_sequence, org_id=org_id, project_id=project_id, timeout=timeout
        )
