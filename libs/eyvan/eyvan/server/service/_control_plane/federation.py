# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import math
from decimal import Decimal, localcontext

from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.federation import _QUOTA_PRECISION, _issuable_amount_exact, _quota_headroom_exact, _sum_money
from eyvan.server.service.scheduling import to_core_lease


class FederationMixin:
    """Transactional federation operations."""

    async def _list_federated_grants(self, principal, kind: str, org_id, project_id, include_inactive: bool, now):
        moment = now or s.utcnow()
        async with self.repository.transaction() as tx:
            grants = await getattr(tx, f"list_{kind}_grants")(org_id=org_id, project_id=project_id)
        visible = list(grants) if include_inactive else [g for g in grants if g.active_at(moment)]
        if self._allows(principal, s.Permission.MANAGE_FLEET):
            return visible
        return [g for g in visible if self._allows(principal, s.Permission.MANAGE_PROJECT, g.org_id, g.project_id)]

    def _require_grant_issuer(self, principal: s.Principal, grantee_plane_id: str, kind: str) -> None:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        if not self.plane_id:
            raise s.InputError(f"this control plane has no plane_id, so it cannot issue {kind} grants")
        if grantee_plane_id == self.plane_id:
            raise s.InputError(f"a plane does not grant {kind} to itself; it holds the limit directly")

    async def _prepare_grant_tx(
        self, tx, kind: str, org_id: str, project_id: str, grantee: str, key: str, fp: str, moment, expires_at
    ):
        await self._lock_admission_scope(tx, org_id, project_id)
        scope = s._scope(org_id, project_id)
        if (existing_key := await self._idempotent_resource(tx, scope, f"{kind}.grant", key, fp)) is not None:
            if (stored := await getattr(tx, f"get_{kind}_grant")(existing_key.resource_id)) is not None:
                return stored, None, None, None, None
        parent = await (
            tx.get_budget(org_id, project_id) if kind == "budget" else tx.get_quota(org_id, project_id, None)
        )
        if parent is None:
            raise s.NotFoundError(f"{kind} for {org_id}/{project_id} was not found")
        if (peer := await tx.get_plane_peer(grantee)) is None or not peer.enabled:
            raise s.NotFoundError(f"plane peer {grantee!r} is not registered or is disabled")
        all_grants = await getattr(tx, f"list_{kind}_grants")(org_id=org_id, project_id=project_id)
        if any(g.grantee_plane_id == self.plane_id for g in all_grants):
            raise s.InputError(f"an inbound {kind} scope cannot issue independent home authority")
        grants = [g for g in all_grants if g.home_plane_id == self.plane_id]
        replacing = next((g for g in grants if g.grantee_plane_id == grantee and g.active_at(moment)), None)
        base = {
            "org_id": org_id,
            "project_id": project_id,
            "home_plane_id": self.plane_id,
            "grantee_plane_id": grantee,
            "issued_at": moment,
            "expires_at": expires_at,
        }
        return None, parent, grants, replacing, base

    async def _commit_grant_tx(self, tx, principal, kind: str, key: str, fp: str, grant, replacing, ev_extra):
        put_grant = getattr(tx, f"put_{kind}_grant")
        if replacing is not None:
            await put_grant(replacing.model_copy(update={"state": s.fed.GrantState.REVOKED}))
        await put_grant(grant)
        sc = (grant.org_id, grant.project_id)
        ev = {
            "grantee_plane_id": grant.grantee_plane_id,
            "replaced": None if replacing is None else replacing.id,
            **ev_extra,
        }
        await self._bind_idempotency(tx, s._scope(*sc), f"{kind}.grant", key, fp, grant)
        await self._audit_scoped(tx, principal, f"{kind}_grant", grant.id, f"{kind}.granted", ev, scope=sc)
        return grant

    async def _revoke_federated_grant(self, principal, kind: str, grant_id: str, audit_payload):
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            grant = s.require_record(await getattr(tx, f"get_{kind}_grant")(grant_id), f"{kind} grant", grant_id)
            if grant.state is not s.fed.GrantState.ACTIVE:
                return grant
            revoked = grant.model_copy(update={"state": s.fed.GrantState.REVOKED})
            await getattr(tx, f"put_{kind}_grant")(revoked)
            sc = (grant.org_id, grant.project_id)
            await self._audit_scoped(
                tx, principal, f"{kind}_grant", grant.id, f"{kind}.grant_revoked", audit_payload(grant), scope=sc
            )
            return revoked

    async def put_plane_peer(
        self, principal: s.Principal, *, plane_id: str, endpoint: str, description: str = "", enabled: bool = True
    ) -> s.fed.PlanePeerRecord:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        if plane_id == self.plane_id:
            raise s.InputError("a plane does not register itself as its own peer")
        async with self.repository.transaction() as tx:
            existing = await tx.get_plane_peer(plane_id)
            peer = s.fed.PlanePeerRecord(
                plane_id=plane_id,
                endpoint=endpoint,
                description=description,
                enabled=enabled,
                created_at=existing.created_at if existing is not None else s.utcnow(),
            )
            await tx.put_plane_peer(peer)
            ev = {"endpoint": endpoint, "enabled": enabled}
            await self._audit_scoped(tx, principal, "plane_peer", plane_id, "plane.peer_registered", ev)
            return peer

    async def list_plane_peers(self, principal: s.Principal) -> list[s.fed.PlanePeerRecord]:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self.repository.transaction() as tx:
            return await tx.list_plane_peers()

    async def record_grant_spend(
        self, *, grant_id: str, reported_spend: float, now: s.datetime | None = None
    ) -> s.fed.BudgetGrantRecord:
        if not math.isfinite(reported_spend):
            raise s.InputError("reported grant spend must be finite")
        moment = now or s.utcnow()
        async with self.repository.transaction() as tx:
            grant = s.require_record(await tx.get_budget_grant(grant_id), "budget grant", grant_id)
            if reported_spend <= grant.reported_spend:
                return grant
            updated = grant.model_copy(update={"reported_spend": reported_spend, "reported_at": moment})
            await tx.put_budget_grant(updated)
            return updated

    async def issue_budget_grant(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        grantee_plane_id: str,
        amount: float,
        expires_at: s.datetime,
        idempotency_key: str,
        now: s.datetime | None = None,
    ) -> s.fed.BudgetGrantRecord:
        """Grant a peer plane a bounded slice of this tenant's current-period budget."""
        self._require_grant_issuer(principal, grantee_plane_id, "budget")
        if not math.isfinite(amount):
            raise s.InputError("budget grant amount must be finite")
        moment = now or s.utcnow()
        key, fp = self._idemp_key_fp(
            idempotency_key, {"grantee": grantee_plane_id, "amount": amount, "expires_at": expires_at.isoformat()}
        )
        async with self.repository.transaction() as tx:
            replayed, budget, grants, replacing, base = await self._prepare_grant_tx(
                tx, "budget", org_id, project_id, grantee_plane_id, key, fp, moment, expires_at
            )
            if replayed is not None:
                return replayed
            if (rolled := self._rolled_budget(budget, moment)) != budget:
                await tx.put_budget(rolled)
                budget = rolled
            local_reserved = _sum_money(
                ls.reserved_cost
                for ls in await tx.list_leases()
                if ls.org_id == org_id and ls.project_id == project_id and ls.state in s.ACTIVE_LEASE_STATES
            )
            headroom = _issuable_amount_exact(
                budget.limit, grants, now=moment, local_spent=budget.spent, local_reserved=local_reserved
            )
            if Decimal(str(amount)) > headroom:
                raise s.InputError(
                    f"grant of {amount} exceeds the {headroom} remaining on {org_id}/{project_id}; "
                    f"the limit is {budget.limit}, {budget.spent} is spent here and the rest is granted away"
                )
            grant = s.fed.BudgetGrantRecord(id=s._new_id("bgr"), amount=amount, currency=budget.currency, **base)
            ev = {"amount": amount, "remaining_headroom": float(headroom - Decimal(str(amount)))}
            return await self._commit_grant_tx(tx, principal, "budget", key, fp, grant, replacing, ev)

    async def list_budget_grants(
        self,
        principal: s.Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        include_inactive: bool = False,
        now: s.datetime | None = None,
    ) -> list[s.fed.BudgetGrantRecord]:
        return await self._list_federated_grants(principal, "budget", org_id, project_id, include_inactive, now)

    async def revoke_budget_grant(self, principal: s.Principal, *, grant_id: str) -> s.fed.BudgetGrantRecord:
        return await self._revoke_federated_grant(
            principal, "budget", grant_id, lambda g: {"grantee_plane_id": g.grantee_plane_id, "amount": g.amount}
        )

    async def federated_budget_status(
        self, principal: s.Principal, *, org_id: str, project_id: str, now: s.datetime | None = None
    ) -> s.rec.FederatedBudgetStatus:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        moment = now or s.utcnow()
        async with self.repository.transaction() as tx:
            if (budget := await tx.get_budget(org_id, project_id)) is None:
                raise s.NotFoundError(f"budget for {org_id}/{project_id} was not found")
            grants = await tx.list_budget_grants(org_id=org_id, project_id=project_id)
        budget = self._rolled_budget(budget, moment)
        grants = [g for g in grants if not self.plane_id or g.home_plane_id == self.plane_id]
        active = [g for g in grants if g.active_at(moment)]
        return s.rec.FederatedBudgetStatus(
            org_id=org_id,
            project_id=project_id,
            home_plane_id=self.plane_id or None,
            limit=budget.limit,
            local_spent=budget.spent,
            granted_away=s.fed.outstanding_total(grants, now=moment),
            reported_peer_spend=s.fed.federated_spend(0.0, grants),
            total_spent=s.fed.federated_spend(budget.spent, grants),
            active_grants=len(active),
            stale_reports=sum(1 for g in active if g.reported_at is None),
        )

    async def issue_quota_grant(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        grantee_plane_id: str,
        limits: s.rec.ResourceLimits,
        expires_at: s.datetime,
        idempotency_key: str,
        now: s.datetime | None = None,
    ) -> s.fed.QuotaGrantRecord:
        """Grant a peer plane a bounded slice of this tenant's concurrent quota."""
        self._require_grant_issuer(principal, grantee_plane_id, "quota")
        moment = now or s.utcnow()
        dumped = s._dump_limits(limits)
        key, fp = self._idemp_key_fp(
            idempotency_key, {"grantee": grantee_plane_id, "limits": dumped, "expires_at": expires_at.isoformat()}
        )
        async with self.repository.transaction() as tx:
            replayed, quota, grants, replacing, base = await self._prepare_grant_tx(
                tx, "quota", org_id, project_id, grantee_plane_id, key, fp, moment, expires_at
            )
            if replayed is not None:
                return replayed
            local_usage: dict[str, Decimal] = {}
            with localcontext(prec=_QUOTA_PRECISION):
                for ls in await tx.list_leases():
                    if ls.org_id != org_id or ls.project_id != project_id or ls.state not in s.ACTIVE_LEASE_STATES:
                        continue
                    wl = await tx.get_workload(ls.workload_id)
                    cell = await tx.get_cell(ls.cell_id)
                    if wl is None or cell is None:
                        raise s.InputError("active quota reservation lacks its workload or cell accounting")
                    for name, qty in to_core_lease(ls, wl, landed_worker_count=cell.worker_count).resources.items():
                        local_usage[name] = local_usage.get(name, Decimal(0)) + qty
            headroom = _quota_headroom_exact(quota.limits, grants, now=moment, local_usage=local_usage)
            requested = s.resource_quantities(limits)
            if overrun := tuple(
                sorted(k for k, q in requested.items() if Decimal(str(q)) > headroom.get(k, Decimal(0)))
            ):
                detail = ", ".join(f"{k} {requested[k]} > {headroom.get(k, 0.0)}" for k in overrun)
                raise s.InputError(f"quota grant exceeds the headroom on {org_id}/{project_id}: {detail}")
            grant = s.fed.QuotaGrantRecord(id=s._new_id("qgr"), limits=limits, **base)
            return await self._commit_grant_tx(tx, principal, "quota", key, fp, grant, replacing, {"limits": dumped})

    async def list_quota_grants(
        self,
        principal: s.Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        include_inactive: bool = False,
        now: s.datetime | None = None,
    ) -> list[s.fed.QuotaGrantRecord]:
        return await self._list_federated_grants(principal, "quota", org_id, project_id, include_inactive, now)

    async def revoke_quota_grant(self, principal: s.Principal, *, grant_id: str) -> s.fed.QuotaGrantRecord:
        return await self._revoke_federated_grant(
            principal, "quota", grant_id, lambda g: {"grantee_plane_id": g.grantee_plane_id}
        )

    async def expire_budget_grants_once(self, *, now: s.datetime | None = None) -> int:
        moment = now or s.utcnow()
        expired = 0
        async with self.repository.transaction() as tx:
            for list_fn, put_fn in (
                (tx.list_budget_grants, tx.put_budget_grant),
                (tx.list_quota_grants, tx.put_quota_grant),
            ):
                for grant in await list_fn():
                    if grant.state is s.fed.GrantState.ACTIVE and moment >= grant.expires_at:
                        await put_fn(grant.model_copy(update={"state": s.fed.GrantState.EXPIRED}))
                        expired += 1
        return expired

    async def roll_budget_period(
        self, principal: s.Principal, *, org_id: str, project_id: str, now: s.datetime | None = None
    ) -> s.rec.BudgetRecord:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        moment = now or s.utcnow()
        async with self.repository.transaction() as tx:
            await self._lock_admission_scope(tx, org_id, project_id)
            if (budget := await tx.get_budget(org_id, project_id)) is None:
                raise s.NotFoundError(f"budget for {org_id}/{project_id} was not found")
            rolled = self._rolled_budget(budget, moment)
            if rolled.period_started_at == budget.period_started_at:
                return budget
            upd = {"revision": budget.revision + 1, "updated_by": principal.subject, "updated_at": moment}
            rolled = rolled.model_copy(update=upd)
            await tx.put_budget(rolled)
            ev = {
                "period": rolled.period,
                "closed_spend": budget.spent,
                "period_started_at": rolled.period_started_at.isoformat() if rolled.period_started_at else None,
            }
            sc = (org_id, project_id)
            await self._audit_scoped(tx, principal, "budget", s._scope(*sc), "budget.period_rolled", ev, scope=sc)
            return rolled
