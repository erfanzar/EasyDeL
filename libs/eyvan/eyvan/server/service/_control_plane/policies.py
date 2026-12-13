# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from uuid import uuid4

from eyvan.server.service._control_plane import shared as s

_META_RESET = {"revision": 0, "updated_by": "", "updated_at": s.datetime.min}
_BUDGET_FP_RESET = {
    "spent": 0,
    "settlement_period_id": None,
    "period_opening_spent": None,
    "accelerator_hours_spent": {},
}
_BUDGET_CARRY = {"spent", "settlement_period_id", "period_opening_spent", "accelerator_hours_spent", "period_started_at"}


def _config_audit_payload(kind: str, r) -> s.JsonObject:
    if kind == "budget":
        return {
            "revision": r.revision,
            "limit": r.limit,
            "spent": r.spent,
            "accelerator_hour_limits": r.accelerator_hour_limits,
            "accelerator_hours_spent": r.accelerator_hours_spent,
        }
    if kind == "quota":
        return {"revision": r.revision, "weight": r.weight, "limits": r.limits.model_dump()}
    return {"revision": r.revision}


async def _upsert_config(service, principal, kind: str, scope: str, record, idempotency_key: str):
    org_id = record.org_id
    project_id = record.project_id
    fp_reset = {**_META_RESET, **(_BUDGET_FP_RESET if kind == "budget" else {})}
    key, fp = service._idemp_key_fp(idempotency_key, record.model_copy(update=fp_reset))
    op = f"{kind}.put"
    async with service.repository.transaction() as tx:
        await service._lock_admission_scope(tx, org_id, project_id)
        await service._require_registered_scope(tx, org_id, project_id)
        get_rec = (
            (lambda: tx.get_quota(org_id, project_id, record.principal_id))
            if kind == "quota"
            else (lambda: getattr(tx, f"get_{kind}")(org_id, project_id))
        )
        if (existing := await service._replay_or_none(tx, scope, op, key, fp, lambda _rid: get_rec(), kind)) is not None:
            return existing, True
        extra: dict[str, s.tp.Any] = {}
        if kind == "budget":
            await tx.get_idempotency(scope, "budget.settle", scope)
        prev = await get_rec()
        if kind == "budget":
            if (
                prev is not None
                and (prev.spent or prev.accelerator_hours_spent)
                and (record.currency != prev.currency or record.period != prev.period)
            ):
                raise s.ConflictError("budget currency and period cannot change after usage has been settled")
            extra = (
                {"settlement_period_id": uuid4().hex, "period_opening_spent": record.spent}
                if prev is None
                else {
                    **prev.model_dump(include=_BUDGET_CARRY),
                    "alerted_thresholds": tuple(t for t in prev.alerted_thresholds if t in record.alert_thresholds),
                }
            )
        upd = {
            **extra,
            "revision": 1 if prev is None else prev.revision + 1,
            "updated_by": principal.subject,
            "updated_at": s.utcnow(),
        }
        stored = record.model_copy(update=upd)
        await getattr(tx, f"put_{kind}")(stored)
        await service._bind_idempotency(tx, scope, op, key, fp, stored)
        ev = _config_audit_payload(kind, stored)
        await service._audit_scoped(tx, principal, kind, scope, f"{kind}.updated", ev, scope=(org_id, project_id))
        return stored, False


class PoliciesMixin:
    """Transactional policies, budgets, quotas, and readonly-query operations."""

    async def _list_readable(self, principal: s.Principal, org_id: str, loader, *, project_id: str | None = None):
        self._auth(principal, s.Permission.READ, org_id, project_id)
        async with self._read_session() as tx:
            return [r for r in await loader(tx) if self._allows(principal, s.Permission.READ, r.org_id, r.project_id)]

    async def _get_scoped_config(self, principal: s.Principal, kind: str, org_id: str, project_id: str):
        self._auth(principal, s.Permission.READ, org_id, project_id)
        async with self._read_session() as tx:
            if (record := await getattr(tx, f"get_{kind}")(org_id, project_id)) is None:
                raise s.NotFoundError(f"{kind} for {org_id}/{project_id} was not found")
            return record

    async def put_policy(
        self, principal: s.Principal, policy: s.PolicyRecord, *, idempotency_key: str
    ) -> tuple[s.PolicyRecord, bool]:
        self._auth(principal, s.Permission.MANAGE_PROJECT, policy.org_id, policy.project_id)
        return await _upsert_config(
            self, principal, "policy", s._scope(policy.org_id, policy.project_id), policy, idempotency_key
        )

    async def get_policy(self, principal: s.Principal, *, org_id: str, project_id: str) -> s.PolicyRecord:
        return await self._get_scoped_config(principal, "policy", org_id, project_id)

    async def list_policies(self, principal: s.Principal, *, org_id: str) -> list[s.PolicyRecord]:
        return await self._list_readable(principal, org_id, lambda tx: tx.list_policies(org_id=org_id))

    async def put_budget(
        self, principal: s.Principal, budget: s.rec.BudgetRecord, *, idempotency_key: str
    ) -> tuple[s.rec.BudgetRecord, bool]:
        self._auth(principal, s.Permission.MANAGE_PROJECT, budget.org_id, budget.project_id)
        return await _upsert_config(
            self, principal, "budget", s._scope(budget.org_id, budget.project_id), budget, idempotency_key
        )

    async def put_quota(
        self, principal: s.Principal, quota: s.rec.QuotaRecord, *, idempotency_key: str
    ) -> tuple[s.rec.QuotaRecord, bool]:
        self._require_quota_admin(principal, quota.org_id, quota.project_id)
        scope = self._quota_id(quota.org_id, quota.project_id, quota.principal_id)
        return await _upsert_config(self, principal, "quota", scope, quota, idempotency_key)

    async def get_quota(
        self, principal: s.Principal, *, org_id: str, project_id: str | None, principal_id: str | None
    ) -> s.rec.EffectiveQuota:
        """Return every quota across org/project/principal scopes."""
        self._auth(principal, s.Permission.READ, org_id, project_id)
        levels: list[tuple[str, str | None, str | None]] = [("org", None, None)]
        if project_id is not None:
            levels.append(("project", project_id, None))
            if principal_id is not None:
                levels.append(("principal", project_id, principal_id))
        async with self._read_session() as tx:
            scopes = tuple(
                [
                    s.rec.ScopeQuota(
                        scope=name,
                        org_id=org_id,
                        project_id=proj,
                        principal_id=prin,
                        quota=await tx.get_quota(org_id, proj, prin),
                    )
                    for name, proj, prin in levels
                ]
            )
        return s.rec.EffectiveQuota(org_id=org_id, project_id=project_id, principal_id=principal_id, scopes=scopes)

    async def run_readonly_query(
        self, principal: s.Principal, statement: str, *, limit: int, timeout_ms: int
    ) -> s.ReadOnlyQueryResult:
        """Run one fleet-admin read-only SQL statement, audited before execution."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            ev = {"statement": statement[: s._QUERY_AUDIT_STATEMENT_LIMIT], "limit": limit}
            await self._audit_scoped(tx, principal, "control-plane", "readonly-query", "query.executed", ev)
        return await self.repository.readonly_query(statement, limit=limit, timeout_ms=timeout_ms)

    async def list_quotas(
        self, principal: s.Principal, *, org_id: str, project_id: str | None = None, principal_id: str | None = None
    ) -> list[s.rec.QuotaRecord]:
        return await self._list_readable(
            principal,
            org_id,
            lambda tx: tx.list_quotas(org_id=org_id, project_id=project_id, principal_id=principal_id),
            project_id=project_id,
        )

    async def delete_quota(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str | None,
        principal_id: str | None,
        idempotency_key: str,
    ) -> bool:
        self._require_quota_admin(principal, org_id, project_id)
        scope = self._quota_id(org_id, project_id, principal_id)
        key, fp = self._idemp_key_fp(
            idempotency_key, {"org_id": org_id, "project_id": project_id, "principal_id": principal_id}
        )
        async with self.repository.transaction() as tx:
            await self._lock_admission_scope(tx, org_id, project_id)
            if await self._idempotent_resource(tx, scope, "quota.delete", key, fp) is not None:
                return True
            if not await tx.delete_quota(org_id, project_id, principal_id):
                raise s.NotFoundError("quota was not found")
            await self._record_idempotency(tx, scope, "quota.delete", key, fp, "quota", scope)
            await self._audit_scoped(tx, principal, "quota", scope, "quota.deleted", scope=(org_id, project_id))
            return False

    async def get_budget(self, principal: s.Principal, *, org_id: str, project_id: str) -> s.rec.BudgetRecord:
        return await self._get_scoped_config(principal, "budget", org_id, project_id)
