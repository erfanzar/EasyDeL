# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from contextlib import asynccontextmanager

from eyvan.server.service._control_plane import shared as s


class TransactionsMixin:
    """Transactional helper operations shared across control-plane subsystems."""

    def _read_session(self):
        return s.read_view(self.repository)  # type: ignore[attr-defined]

    def _auth(
        self, principal: s.Principal, perm: s.Permission, org_id: str | None = None, project_id: str | None = None
    ) -> None:
        self.authorizer.require(principal, perm, org_id=org_id, project_id=project_id)

    def _allows(
        self, principal: s.Principal, perm: s.Permission, org_id: str | None = None, project_id: str | None = None
    ) -> bool:
        return self.authorizer.allows(principal, perm, org_id=org_id, project_id=project_id)

    @staticmethod
    def _idemp_key_fp(idempotency_key: str, data: s.tp.Any) -> tuple[str, str]:
        return s._validate_idempotency_key(idempotency_key), s._fingerprint(data)

    @asynccontextmanager
    async def _tx_scope(self, tx: s.RepositorySession | None, *, readonly: bool = False):
        if tx is not None:
            yield tx
            return
        async with self._read_session() if readonly else self.repository.transaction() as sess:
            yield sess

    @staticmethod
    def _require_autoscale_request_ownership(cell: s.CellRecord, workload_id: str) -> None:
        if cell.autoscale_request_workload_id not in {None, workload_id}:
            raise s.ConflictError("cell is reserved for a different autoscale workload")

    @classmethod
    async def _clear_autoscale_request_ownership(cls, tx, cell: s.CellRecord, workload_id: str, now: s.datetime) -> None:
        cls._require_autoscale_request_ownership(cell, workload_id)
        if cell.autoscale_request_workload_id is not None:
            await tx.put_cell(cell.model_copy(update={"autoscale_request_workload_id": None, "updated_at": now}))

    async def _require_workload(self, tx, workload_id: str) -> s.WorkloadRecord:
        return s.require_record(await tx.get_workload(workload_id), "workload", workload_id)

    async def _require_readable_workload(self, tx, principal: s.Principal, workload_id: str) -> s.WorkloadRecord:
        wl = await self._require_workload(tx, workload_id)
        self._auth(principal, s.Permission.READ, wl.org_id, wl.project_id)
        return wl

    @staticmethod
    def _validate_expected_workload(wl, expected_gen, expected_lease_id, expected_state=None) -> None:
        if expected_gen is not None and wl.generation != expected_gen:
            raise s.ConflictError(
                f"workload generation {wl.generation} does not match observed generation {expected_gen}"
            )
        if expected_lease_id is not None and wl.lease_id != expected_lease_id:
            raise s.ConflictError(f"workload lease {wl.lease_id!r} does not match observed lease {expected_lease_id!r}")
        if expected_state is not None and wl.state is not expected_state:
            raise s.ConflictError(
                f"workload state {wl.state.value} does not match observed state {expected_state.value}"
            )

    @staticmethod
    async def _lock_settlement(tx, workload_id: str) -> None:
        await tx.get_idempotency("fleet", "workload.settle", workload_id)

    @staticmethod
    async def _lock_admission_scope(tx, org_id: str, project_id: str | None) -> None:
        await tx.get_idempotency("fleet", "admission.org", s._scope(org_id, ""))
        if project_id is not None:
            await tx.get_idempotency("fleet", "admission.project", s._scope(org_id, project_id))

    @staticmethod
    def _workload_lease_ids(wl: s.WorkloadRecord) -> tuple[str, ...]:
        return wl.lease_ids or (() if wl.lease_id is None else (wl.lease_id,))

    @classmethod
    async def _current_leases(cls, tx, wl: s.WorkloadRecord) -> tuple[s.LeaseRecord, ...]:
        lease_ids = cls._workload_lease_ids(wl)
        if not lease_ids:
            return ()
        if wl.lease_id != lease_ids[0]:
            raise s.ConflictError("workload leader lease does not match its lease group")
        leases = tuple([await tx.get_lease(lid) for lid in lease_ids])
        if any(ls is None for ls in leases):
            missing = lease_ids[next(i for i, x in enumerate(leases) if x is None)]
            raise s.ConflictError(f"workload references missing lease {missing!r}")
        concrete = tuple(ls for ls in leases if ls is not None)
        for idx, ls in enumerate(concrete):
            if (ls.workload_id, ls.org_id, ls.project_id) != (wl.id, wl.org_id, wl.project_id):
                raise s.ConflictError("workload current lease has inconsistent ownership")
            if len(concrete) > 1 and ls.group_index != idx:
                raise s.ConflictError("workload lease group has an inconsistent member order")
        if len(concrete) > 1 and (
            len({ls.group_id for ls in concrete}) != 1 or any(ls.group_id is None for ls in concrete)
        ):
            raise s.ConflictError("workload lease group has inconsistent membership")
        return concrete

    @classmethod
    async def _validate_expected_cell_snapshot(
        cls, tx, wl, expected_gen, expected_state, expected_reason, expected_cell_id=None
    ) -> None:
        if expected_state is None:
            return
        if not (leases := await cls._current_leases(tx, wl)):
            raise s.ConflictError("workload no longer owns the observed cell lease")
        lease = (
            next((c for c in leases if c.cell_id == expected_cell_id), None)
            if expected_cell_id is not None
            else leases[0]
        )
        if lease is None:
            raise s.ConflictError("observed cell is not a member of the workload lease group")
        if (cell := await tx.get_cell(lease.cell_id)) is None:
            return
        if expected_gen is not None and cell.generation != expected_gen:
            raise s.ConflictError("execution cell generation changed after the loss observation")
        if cell.state is not expected_state or cell.unavailable_reason != expected_reason:
            raise s.ConflictError("execution cell recovered or changed after the loss observation")
