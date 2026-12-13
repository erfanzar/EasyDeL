# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Team governance: per-user fleet rules, approval holds and borrow/reclaim."""

from __future__ import annotations

import secrets
import typing as tp
import weakref

from eyvan.domain import governance as _dg
from eyvan.domain.governance import (
    HELD_WORKLOAD_KEY,
    RULE_UNCHANGED,
    AdmissionVerdict,
    QuotaUnits,
    ReclaimPlan,
    RuleUnchanged,
    UserRules,
)
from eyvan.records import TeamRequestRecord, TeamTier, UserRecord
from eyvan.server.service._control_plane import shared as _sh

HOLD_APPROVED = "approved"
_WS = _sh.WorkloadState
_UNFINISHED_STATES = frozenset(_WS) - _sh.TERMINAL_WORKLOAD_STATES
_USAGE_IN_TX: weakref.WeakKeyDictionary[tp.Any, dict[str, QuotaUnits]] = weakref.WeakKeyDictionary()
_ACTIVE_STATES = frozenset({_WS.LEASED, _WS.DISPATCHING, _WS.RUNNING, _WS.CHECKPOINTING})
_SCALAR_RULE_FIELDS = (
    "approval_tpu_threshold guaranteed_tpu_units max_tpu_units max_cpu_units max_gpu_units can_borrow".split()
)
_OPTIONAL_AUDIT_RULES = ("max_cpu_units", "max_gpu_units", "can_borrow")


def user_rules(user: UserRecord) -> UserRules:
    return UserRules(allowed_fleets=user.allowed_fleets, **{k: getattr(user, k) for k in _SCALAR_RULE_FIELDS})


class GovernanceMixin:
    """Transactional governance operations."""

    governance_enabled: bool

    @staticmethod
    async def _team_tier_in(tx: _sh.RepositorySession, user: UserRecord) -> TeamTier:
        return _dg.team_tier(user.trusted, await tx.list_role_grants(subject=user.subject), _sh.utcnow())

    @staticmethod
    async def _lock_resource_caps(tx: _sh.RepositorySession, subject: str) -> None:
        await tx.get_idempotency("fleet", "governance.tpu_cap", subject)

    @staticmethod
    async def _units_in_use(tx: _sh.RepositorySession, subject: str, *, exclude_id: str | None = None) -> QuotaUnits:
        return _dg.units_in_use(
            await tx.list_workloads_created_by(subject, states=_UNFINISHED_STATES), subject, exclude_id=exclude_id
        )

    async def _require_caps(
        self,
        tx: _sh.RepositorySession,
        user: UserRecord,
        requested: QuotaUnits,
        *,
        exclude_id: str | None = None,
        prefix: str = "",
    ) -> None:
        rules = user_rules(user)
        has_dim_cap = any(cap is not None and getattr(requested, name) > 0 for name, cap in rules.caps.items())
        needs_borrow = requested.tpu > 0 and (
            rules.can_borrow is not None or (rules.guaranteed_tpu_units is not None and rules.guaranteed_tpu_units > 0)
        )
        if not has_dim_cap and not needs_borrow:
            return
        running = _USAGE_IN_TX.setdefault(tx, {}) if exclude_id is None else None
        in_use = running.get(user.subject) if running is not None else None
        if in_use is None:
            await self._lock_resource_caps(tx, user.subject)
            in_use = await self._units_in_use(tx, user.subject, exclude_id=exclude_id)
        if (refusal := rules.cap_refusal(in_use, requested)) is not None:
            raise _sh.ConflictError(prefix + refusal)
        if (
            needs_borrow
            and (borrow_refusal := _dg.borrow_cap_refusal(rules, await self._team_tier_in(tx, user), in_use, requested))
            is not None
        ):
            raise _sh.ConflictError(prefix + borrow_refusal)
        if running is not None:
            running[user.subject] = in_use + requested

    @staticmethod
    async def _restricted_target_fleets(
        tx: _sh.RepositorySession, rules: UserRules, spec: _sh.WorkloadDefinition
    ) -> list[str]:
        fleets: list[str] = []
        if rules.allowed_fleets is not None:
            for pool_id in _dg.targeted_pool_ids(spec):
                if (pool := await tx.get_capacity_pool(pool_id)) is None:
                    raise _sh.AuthorizationError(f"cannot verify the fleet of unresolved pool {pool_id!r}")
                fleets.append(pool.fleet_name)
        return fleets

    async def _governance_readmission(
        self, tx: _sh.RepositorySession, wl: _sh.WorkloadRecord, prefix: str, *, approving: bool = False
    ) -> None:
        if not self.governance_enabled:
            return
        if (owner := await tx.get_user(wl.created_by)) is not None:
            if owner.disabled:
                raise _sh.AuthorizationError(f"{prefix}owner {owner.subject!r} is disabled")
            rules = user_rules(owner)
            fleets = await self._restricted_target_fleets(tx, rules, wl.spec)
            if (refusal := rules.fleet_refusal(fleets, pinned=bool(fleets))) is not None:
                raise _sh.AuthorizationError(prefix + refusal)
            if not approving and wl.parent_workload_id is None and wl.coordination_kind is None:
                reason = rules.approval_reason(_dg.requested_tpu_units(wl.spec))
                if reason is not None and await self._team_tier_in(tx, owner) is TeamTier.USER:
                    raise _sh.ConflictError(f"{prefix}new attempt {reason}; resubmit for fresh approval")
        if wl.coordination_kind is not None:
            return
        if isinstance(wl.spec.execution, _sh.rec.CallableExecution):
            await self._require_team_callable(
                tx, subject=wl.created_by, org_id=wl.org_id, project_id=wl.project_id, spec=wl.spec
            )
        if owner is not None:
            await self._require_caps(tx, owner, _dg.requested_units(wl.spec), exclude_id=wl.id, prefix=prefix)

    async def _require_team_callable(
        self,
        tx: _sh.RepositorySession,
        *,
        subject: str,
        org_id: str,
        project_id: str,
        spec: _sh.WorkloadDefinition | None,
    ) -> None:
        if not self.governance_enabled:
            return
        if (user := await tx.get_user(subject)) is None:
            if not self.callable_trust.allows(org_id, project_id):
                proj = await tx.get_project(org_id, project_id)
                if proj is None or not proj.enabled or not proj.trusted_for_callables:
                    self.callable_trust.require(org_id, project_id)
            return
        if user.disabled:
            raise _sh.AuthorizationError(f"{subject!r} is disabled and may not run callable workloads")
        if await self._team_tier_in(tx, user) is TeamTier.USER:
            if (refusal := user_rules(user).callable_refusal(_dg.requested_units(spec) if spec else None)) is not None:
                raise _sh.AuthorizationError(f"{subject!r} may not run callable workloads: {refusal}")
            if spec is not None:
                for pool_id in _dg.targeted_pool_ids(spec):
                    if await tx.get_capacity_pool(pool_id) is None:
                        raise _sh.AuthorizationError(f"unresolved callable pool {pool_id!r}")

    async def team_tpu_cap(self, principal: _sh.Principal) -> dict[str, tp.Any] | None:
        if not getattr(self, "governance_enabled", False):
            return None
        async with self._read_session() as tx:
            if (user := await tx.get_user(principal.subject)) is None:
                return None
            tier = await self._team_tier_in(tx, user)
            in_use = await self._units_in_use(tx, user.subject)
        return {
            "tier": tier.value,
            "max_tpu_units": user.max_tpu_units,
            "tpu_units_in_use_or_queued": in_use.tpu,
            **(
                {"max_cpu_units": user.max_cpu_units, "cpu_units_in_use_or_queued": float(in_use.cpu)}
                if user.max_cpu_units is not None
                else {}
            ),
            **(
                {"max_gpu_units": user.max_gpu_units, "gpu_units_in_use_or_queued": in_use.gpu}
                if user.max_gpu_units is not None
                else {}
            ),
        }

    async def set_user_rules(
        self,
        principal: _sh.Principal,
        subject: str,
        *,
        allowed_fleets: tp.Sequence[str] | None | RuleUnchanged = RULE_UNCHANGED,
        approval_tpu_threshold: int | None | RuleUnchanged = RULE_UNCHANGED,
        guaranteed_tpu_units: int | None | RuleUnchanged = RULE_UNCHANGED,
        max_tpu_units: int | None | RuleUnchanged = RULE_UNCHANGED,
        max_gpu_units: int | None | RuleUnchanged = RULE_UNCHANGED,
        max_cpu_units: float | None | RuleUnchanged = RULE_UNCHANGED,
        can_borrow: bool | None | RuleUnchanged = RULE_UNCHANGED,
    ) -> UserRecord:
        if not self._allows(principal, _sh.Permission.MANAGE_FLEET):
            raise _sh.AuthorizationError(f"{principal.subject!r} may not set governance rules")
        raw_scalars = locals()
        async with self.repository.transaction() as tx:
            user = _sh.require_record(await tx.get_user(subject), "user", subject)
            fleets = (
                user.allowed_fleets
                if isinstance(allowed_fleets, RuleUnchanged)
                else (None if allowed_fleets is None else tuple(sorted({name.strip() for name in allowed_fleets})))
            )
            rules: dict[str, tp.Any] = {
                "allowed_fleets": fleets,
                **{
                    k: getattr(user, k) if isinstance(raw_scalars[k], RuleUnchanged) else raw_scalars[k]
                    for k in _SCALAR_RULE_FIELDS
                },
            }
            try:
                updated = UserRecord.model_validate(
                    {
                        **user.model_dump(mode="json"),
                        "password_hash": user.password_hash,
                        **rules,
                        "updated_at": _sh.utcnow(),
                    }
                )
            except ValueError as exc:
                raise _sh.InputError(str(exc)) from exc
            await tx.put_user(updated)
            payload: dict[str, tp.Any] = {
                "allowed_fleets": list(fleets) if fleets is not None else None,
                "approval_tpu_threshold": updated.approval_tpu_threshold,
                "guaranteed_tpu_units": updated.guaranteed_tpu_units,
                "max_tpu_units": updated.max_tpu_units,
                **{
                    k: getattr(updated, k)
                    for k in _OPTIONAL_AUDIT_RULES
                    if getattr(updated, k) is not None or not isinstance(raw_scalars[k], RuleUnchanged)
                },
            }
            await self._audit_scoped(tx, principal, "user", subject, "user.rules_updated", payload)
            return updated

    async def _governance_admission(
        self,
        tx: _sh.RepositorySession,
        *,
        spec: _sh.WorkloadDefinition,
        subject: str,
        operation: str,
        top_level: bool,
        holds_capacity: bool = True,
    ) -> AdmissionVerdict | None:
        if not getattr(self, "governance_enabled", False):
            return None
        if (user := await tx.get_user(subject)) is None or (rules := user_rules(user)).empty:
            return None
        fleets = await self._restricted_target_fleets(tx, rules, spec)
        res = _dg.requested_units(spec)
        exempt = rules.approval_tpu_threshold is not None and await self._team_tier_in(tx, user) is not TeamTier.USER
        verdict = _dg.admission_verdict(
            rules,
            tpu_units=res.tpu,
            fleets=fleets,
            pinned=bool(fleets),
            operation=operation,
            top_level=top_level,
            exempt_from_approval=exempt,
        )
        if verdict.action == _dg.REFUSE:
            raise (_sh.AuthorizationError if verdict.refusal == "fleet" else _sh.ConflictError)(verdict.reason)
        if holds_capacity:
            await self._require_caps(tx, user, res)
        return verdict

    async def _hold_for_approval(
        self, tx: _sh.RepositorySession, principal: _sh.Principal, wl: _sh.WorkloadRecord, verdict: AdmissionVerdict
    ) -> TeamRequestRecord:
        req = TeamRequestRecord(
            id=f"req_{secrets.token_hex(8)}",
            kind="approval",
            subject=wl.created_by,
            org_id=wl.org_id,
            project_id=wl.project_id,
            summary=f"Run {wl.spec.name} ({verdict.tpu_units} TPU units)"[:2000],
            details={HELD_WORKLOAD_KEY: wl.id, "tpu_units": verdict.tpu_units, "reason": verdict.reason},
        )
        await tx.put_team_request(req)
        await self._audit_scoped(
            tx,
            principal,
            "team_request",
            req.id,
            "team_request.filed",
            {"kind": req.kind, HELD_WORKLOAD_KEY: wl.id},
            scope=(req.org_id, req.project_id),
        )
        await self._audit(
            tx,
            principal,
            wl,
            "workload.approval_held",
            new_state=wl.state.value,
            payload={"request_id": req.id, "tpu_units": verdict.tpu_units},
        )
        return req

    async def _apply_approval_resolution(
        self, tx: _sh.RepositorySession, principal: _sh.Principal, request: TeamRequestRecord, resolution: str
    ) -> None:
        wid = request.details.get(HELD_WORKLOAD_KEY)
        if request.kind != "approval" or not isinstance(wid, str):
            return
        wl = await tx.get_workload(wid)
        if wl is None or wl.state is not _WS.PENDING or not _dg.has_approval_gate(wl):
            return
        if resolution == HOLD_APPROVED:
            await self._governance_readmission(tx, wl, f"cannot release {wl.id} for {wl.created_by}: ", approving=True)
            released = wl.model_copy(
                update={
                    "schedulable": True,
                    "scheduling_reason": f"approved by {principal.subject}; waiting for scheduling",
                    "updated_at": _sh.utcnow(),
                }
            )
            await tx.put_workload(released)
            await self._audit(tx, principal, released, "workload.approved", payload={"request_id": request.id})
            return
        await self._cancel_one(
            tx,
            principal,
            wl,
            "workload.approval_withdrawn" if resolution == "withdrawn" else "workload.approval_declined",
        )

    async def _reclaim_inputs(
        self, tx: _sh.RepositorySession
    ) -> tuple[list[_dg.RunningJob], dict[str, int], dict[str, _sh.WorkloadRecord]]:
        active = [w for w in await tx.list_workloads() if w.state in _ACTIVE_STATES and w.coordination_kind is None]
        leases_by_id = {ls.id: ls for ls in await tx.list_leases()}
        cells_by_id = {c.id: c for c in await tx.list_cells()}
        jobs: list[_dg.RunningJob] = []
        for idx, wl in enumerate(sorted(active, key=lambda w: (w.created_at, w.id))):
            lids = self._workload_lease_ids(wl)
            cells = [
                cells_by_id[ls.cell_id] for lid in lids if (ls := leases_by_id.get(lid)) and ls.cell_id in cells_by_id
            ]
            pools = [c.pool_id for c in cells if c.pool_id] or list(_dg.targeted_pool_ids(wl.spec))
            accel = next((c.accelerator_type for c in cells if c.accelerator_type), wl.spec.accelerator_type)
            jobs.append(
                _dg.RunningJob(
                    workload_id=wl.id,
                    subject=wl.created_by,
                    tpu_units=_dg.requested_tpu_units(wl.spec),
                    priority_band=wl.spec.priority_band.value,
                    started_order=idx,
                    reclaimable=wl.state is _WS.RUNNING,
                    pool_ids=tuple(dict.fromkeys(pools)),
                    accelerator_type=accel,
                )
            )
        guarantees = {
            u.subject: u.guaranteed_tpu_units for u in await tx.list_users() if u.guaranteed_tpu_units is not None
        }
        return jobs, guarantees, {w.id: w for w in active}

    async def plan_reclaim_for(
        self,
        principal: _sh.Principal,
        *,
        tpu_units: int,
        compatible_pool_ids: tp.Iterable[str] | None = None,
        required_accelerator_type: str | None = None,
    ) -> ReclaimPlan:
        if not getattr(self, "governance_enabled", False):
            raise _sh.NotFoundError("governance is not enabled on this plane")
        async with self._read_session() as tx:
            jobs, guarantees, _ = await self._reclaim_inputs(tx)
        return _dg.plan_reclaim(
            principal.subject,
            tpu_units,
            jobs,
            guarantees,
            compatible_pool_ids=compatible_pool_ids,
            required_accelerator_type=required_accelerator_type,
        )

    async def reclaim_borrowed(
        self,
        principal: _sh.Principal,
        *,
        tpu_units: int,
        reason: str,
        idempotency_key: str,
        compatible_pool_ids: tp.Iterable[str] | None = None,
        required_accelerator_type: str | None = None,
    ) -> tuple[ReclaimPlan, list[str]]:
        plan = await self.plan_reclaim_for(
            principal,
            tpu_units=tpu_units,
            compatible_pool_ids=compatible_pool_ids,
            required_accelerator_type=required_accelerator_type,
        )
        if not plan.allowed:
            raise _sh.ConflictError(plan.reason)
        clean_reason = reason.strip() or "borrowed capacity reclaimed"
        actor = _sh.Principal(
            subject=f"reclaim:{principal.subject}", grants=(_sh.rec.RoleGrant(role=_sh.rec.Role.FLEET_ADMIN),)
        )
        issued: list[str] = []
        for wid in plan.victims:
            try:
                await self.reclaim_workload(
                    actor,
                    wid,
                    idempotency_key=f"{idempotency_key}:{wid}",
                    reason=f"{clean_reason} (for {principal.subject})"[:500],
                    requested_by=principal.subject,
                )
            except _sh.ConflictError:
                continue
            issued.append(wid)
        return plan, issued

    async def governance_summary(self, principal: _sh.Principal) -> dict[str, tp.Any]:
        if not self._allows(principal, _sh.Permission.MANAGE_FLEET):
            raise _sh.AuthorizationError(f"{principal.subject!r} may not read governance summary")
        if not getattr(self, "governance_enabled", False):
            return dict(
                enabled=False,
                total_guaranteed_tpu_units=0,
                total_in_use_tpu_units=0,
                total_borrowed_tpu_units=0,
                users=[],
                active_reclaims=[],
            )
        async with self._read_session() as tx:
            users = await tx.list_users()
            workloads = await tx.list_workloads()
            leases = await tx.list_leases()
            active_tpu: dict[str, int] = {}
            for w in workloads:
                if (
                    w.state in _ACTIVE_STATES
                    and w.coordination_kind is None
                    and (tpu := _dg.requested_tpu_units(w.spec)) > 0
                ):
                    active_tpu[w.created_by] = active_tpu.get(w.created_by, 0) + tpu
            leases_by_wl: dict[str, list[tp.Any]] = {}
            for ls in leases:
                leases_by_wl.setdefault(ls.workload_id, []).append(ls)
            guarantees: dict[str, int] = {}
            user_rows: list[dict[str, tp.Any]] = []
            for user in sorted(users, key=lambda u: u.subject):
                tier = await self._team_tier_in(tx, user)
                if user.guaranteed_tpu_units is not None:
                    guarantees[user.subject] = user.guaranteed_tpu_units
                in_use = active_tpu.get(user.subject, 0)
                user_rows.append(
                    {
                        "subject": user.subject,
                        "tier": tier.value,
                        "guaranteed_tpu_units": user.guaranteed_tpu_units,
                        "max_tpu_units": user.max_tpu_units,
                        "can_borrow": _dg.effective_can_borrow(user_rules(user), tier),
                        "in_use_tpu_units": in_use,
                        "borrowed_tpu_units": max(0, in_use - (user.guaranteed_tpu_units or 0)),
                    }
                )
            active_reclaims = [
                {
                    "workload_id": w.id,
                    "owner": w.created_by,
                    "requested_by": w.reclaim_requested_by,
                    "deadline_at": w.reclaim_deadline_at.isoformat() if w.reclaim_deadline_at is not None else None,
                    "policy": w.spec.reclaim_policy,
                    "state": w.state.value,
                }
                for w in sorted(workloads, key=lambda item: (item.created_at, item.id))
                if w.state in {_WS.CHECKPOINTING, _WS.CANCELLING}
                and (
                    w.reclaim_deadline_at is not None
                    or w.reclaim_requested_by is not None
                    or (
                        w.preemption_id is None
                        and any(ls.revocation_reason == "preemption" for ls in leases_by_wl.get(w.id, ()))
                    )
                )
            ]
            return {
                "enabled": True,
                "total_guaranteed_tpu_units": sum(u.guaranteed_tpu_units or 0 for u in users),
                "total_in_use_tpu_units": sum(active_tpu.values()),
                "total_borrowed_tpu_units": sum(max(0, u - guarantees.get(s, 0)) for s, u in active_tpu.items()),
                "users": user_rows,
                "active_reclaims": active_reclaims,
            }


__all__ = ("HELD_WORKLOAD_KEY", "GovernanceMixin", "user_rules")
