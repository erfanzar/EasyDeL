# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Team governance: per-user fleet rules, approval holds and borrow/reclaim."""

from __future__ import annotations

import secrets
import typing as tp
import weakref
from dataclasses import replace

from eyvan.domain import governance as _dg
from eyvan.domain.governance import (
    HELD_WORKLOAD_KEY,
    RULE_UNCHANGED,
    AdmissionVerdict,
    QuotaUnits,
    ReclaimPlan,
    RuleUnchanged,
    UserRules,
    user_rules,
)
from eyvan.records import TeamRequestRecord, TeamTier, UserRecord
from eyvan.server.service._control_plane import shared as _sh
from eyvan.server.service.local_limits import BASELINE, LocalAllowance, LocalLimits

HOLD_APPROVED = "approved"
_WS = _sh.WorkloadState
_UNFINISHED_STATES = frozenset(_WS) - _sh.TERMINAL_WORKLOAD_STATES
_USAGE_IN_TX: weakref.WeakKeyDictionary[tp.Any, dict[str, QuotaUnits]] = weakref.WeakKeyDictionary()
_ACTIVE_STATES = frozenset({_WS.LEASED, _WS.DISPATCHING, _WS.RUNNING, _WS.CHECKPOINTING})
_SCALAR_RULE_FIELDS = (
    "approval_tpu_threshold guaranteed_tpu_units max_tpu_units max_cpu_units max_gpu_units can_borrow".split()
)
_OPTIONAL_AUDIT_RULES = ("max_cpu_units", "max_gpu_units", "can_borrow")


class GovernanceMixin:
    """Transactional governance operations."""

    governance_enabled: bool
    authorizer: _sh.Authorizer

    async def _local_allowance(
        self,
        tx: _sh.RepositorySession,
        subject: str,
        org_id: str,
        project_id: str,
        spec: _sh.WorkloadDefinition,
        *,
        lock: bool = True,
    ) -> LocalAllowance:
        if not self.governance_enabled:
            return BASELINE
        # Match placement's policy -> cap -> user order even for unpinned work.
        # It cannot use an exception but still consumes the same account quota.
        if lock:
            await self._lock_resource_caps(tx, subject)
        if not spec.required_labels.get(_sh.rec.POOL_LABEL):
            return BASELINE
        # A concurrent account change can block this read past the expiry boundary.
        user = await tx.get_user(subject)
        view = await LocalLimits.load(tx, self.authorizer, now=_sh.utcnow(), subject=subject)
        return view.resolve(user, org_id, project_id, spec)

    async def _require_current_placement(
        self,
        tx: _sh.RepositorySession,
        wl: _sh.WorkloadRecord,
        cells: _sh.tp.Sequence[_sh.CellRecord] = (),
    ) -> bool:
        """Recheck the landed shape under lock and report whether lease charges need validation."""
        if self.governance_enabled:
            await self._require_registered_scope(tx, wl.org_id, wl.project_id)
        policy = await tx.get_policy(wl.org_id, wl.project_id)
        if self.governance_enabled:
            await self._lock_resource_caps(tx, wl.created_by)
            user = await tx.get_user(wl.created_by)
            view = await LocalLimits.load(tx, self.authorizer, now=_sh.utcnow(), subject=wl.created_by)
            if view.subjects:
                jobs = await tx.list_workloads_created_by(wl.created_by, states=_UNFINISHED_STATES)
                blocked = view.refusals(
                    jobs, [user] if user else [], await tx.list_policies(), target=wl.id, cells=cells
                )
                if wl.id in blocked:
                    raise _sh.ConflictError(blocked[wl.id].message)
                if policy:
                    policy = view.resolve(user, wl.org_id, wl.project_id, wl.spec, cells=cells).policy(policy)
        if policy is not None:
            self._validate_workload_policy(wl.spec, policy)
        # A queued acquisition and a lease both commit spend. Template pins
        # alone do not cover changes to the price of the actual cells.
        if cells and wl.state is _WS.PENDING:
            serving = await self._require_reviewed_serving_placement(tx, wl, cells)
            research = await self._require_research_placement(tx, wl, cells)
            return serving or research
        return False

    @staticmethod
    async def _team_tier_in(tx: _sh.RepositorySession, user: UserRecord) -> TeamTier:
        return _dg.team_tier(user.trusted, await tx.list_role_grants(subject=user.subject), _sh.utcnow())

    @staticmethod
    async def _lock_resource_caps(tx: _sh.RepositorySession, subject: str) -> None:
        await tx.get_idempotency("fleet", "governance.tpu_cap", subject)

    async def _account_usage(
        self,
        tx: _sh.RepositorySession,
        user: UserRecord,
        jobs: list[_sh.WorkloadRecord],
        *,
        exclude_id: str | None = None,
    ) -> QuotaUnits:
        # A retry relinquishes its old reservation before we consider older queued work.
        if exclude_id is not None:
            jobs = [job for job in jobs if job.id != exclude_id]
        if any(job.state is _WS.PENDING for job in jobs):
            view = await LocalLimits.load(tx, self.authorizer, now=_sh.utcnow(), subject=user.subject)
            if view.subjects:
                blocked = view.refusals(jobs, [user], await tx.list_policies())
                jobs = [job for job in jobs if job.id not in blocked]
        return _dg.units_in_use(jobs, user.subject)

    async def _require_caps(
        self,
        tx: _sh.RepositorySession,
        user: UserRecord,
        requested: QuotaUnits,
        *,
        allowance: LocalAllowance = BASELINE,
        exclude_id: str | None = None,
        prefix: str = "",
    ) -> None:
        rules = user_rules(user)
        has_dim_cap = any(cap is not None and getattr(requested, name) > 0 for name, cap in rules.caps.items())
        needs_borrow = requested.tpu > 0 and (rules.can_borrow is not None or rules.guaranteed_tpu_units is not None)
        if not has_dim_cap and not needs_borrow:
            return
        running = _USAGE_IN_TX.setdefault(tx, {}) if exclude_id is None else None
        in_use = running.get(user.subject) if running is not None else None
        if in_use is None:
            jobs = await tx.list_workloads_created_by(user.subject, states=_UNFINISHED_STATES)
            in_use = await self._account_usage(tx, user, jobs, exclude_id=exclude_id)
        # A temporary quota cannot turn on implicit borrowing or change another resource cap.
        caps = replace(rules, max_tpu_units=allowance.tpu_cap(rules.max_tpu_units))
        if (refusal := caps.cap_refusal(in_use, requested)) is not None:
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
        await self._require_registered_scope(tx, wl.org_id, wl.project_id)
        policy = await tx.get_policy(wl.org_id, wl.project_id)
        allowance = await self._local_allowance(tx, wl.created_by, wl.org_id, wl.project_id, wl.spec)
        if policy is not None:
            self._validate_workload_policy(wl.spec, allowance.policy(policy))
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
            await self._require_caps(
                tx, owner, _dg.requested_units(wl.spec), allowance=allowance, exclude_id=wl.id, prefix=prefix
            )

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

    async def team_tpu_cap(self, principal: _sh.Principal, *, include_share: bool = False) -> dict[str, tp.Any] | None:
        if not getattr(self, "governance_enabled", False):
            return None
        async with self._read_session() as tx:
            if (user := await tx.get_user(principal.subject)) is None:
                return None
            tier = await self._team_tier_in(tx, user)
            jobs = await tx.list_workloads_created_by(user.subject, states=_UNFINISHED_STATES)
            in_use = await self._account_usage(tx, user, jobs)
        share: dict[str, object] = {}
        if include_share:
            # Admission counts queued work. Reclaim protects only active allocations.
            bands: dict[str, int] = {}
            for job in jobs:
                if job.state in _ACTIVE_STATES and job.coordination_kind is None:
                    if units := _dg.requested_tpu_units(job.spec):
                        band = job.spec.priority_band.value
                        bands[band] = bands.get(band, 0) + units
            active = sum(bands.values())
            guarantee = user.guaranteed_tpu_units or 0
            cap = user.max_tpu_units
            share = {
                "scope": "account",
                "guaranteed_tpu_units": user.guaranteed_tpu_units,
                "active_tpu_units": active,
                "active_tpu_by_priority": bands,
                "borrowed_tpu_units": max(0, active - guarantee),
                "remaining_guarantee_tpu_units": max(0, guarantee - active),
                "cap_headroom_tpu_units": None if cap is None else max(0, cap - in_use.tpu),
                "can_borrow": _dg.effective_can_borrow(user_rules(user), tier),
                "approval_tpu_threshold": user.approval_tpu_threshold,
                "approval_exempt": tier is not TeamTier.USER,
                "note": "Across projects. Caps include queued work. Unused guarantee does not mean hardware is idle.",
            }
        return {
            **share,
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
            await tx.get_idempotency("fleet", "governance.reclaim", "guarantees")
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
        allowance: LocalAllowance = BASELINE,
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
            await self._require_caps(tx, user, res, allowance=allowance)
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
        self, tx: _sh.RepositorySession, requester: str
    ) -> tuple[list[_dg.RunningJob], dict[str, int], dict[str, _sh.WorkloadRecord]]:
        active = []
        for w in await tx.list_workloads():
            if w.coordination_kind is not None:
                continue
            if w.state in {_WS.CHECKPOINTING, _WS.CANCELLING} and w.reclaim_requested_by:
                # Already promised units cannot protect another job at the borrower or be claimed a second time.
                if w.reclaim_requested_by == requester:
                    active.append(w)
            elif w.state in _ACTIVE_STATES:
                active.append(w)
        leases_by_id = {ls.id: ls for ls in await tx.list_leases()}
        cells_by_id = {c.id: c for c in await tx.list_cells()}
        calendar = await self._reservation_calendar(tx)
        jobs: list[_dg.RunningJob] = []
        for idx, wl in enumerate(sorted(active, key=lambda w: (w.created_at, w.id))):
            cell_ids = [leases_by_id[lid].cell_id for lid in self._workload_lease_ids(wl) if lid in leases_by_id]
            cells = [cells_by_id[cid] for cid in cell_ids if cid in cells_by_id]
            pools = [c.pool_id for c in cells if c.pool_id] or list(_dg.targeted_pool_ids(wl.spec))
            accel = next((c.accelerator_type for c in cells if c.accelerator_type), wl.spec.accelerator_type)
            jobs.append(
                _dg.RunningJob(
                    workload_id=wl.id,
                    subject=wl.reclaim_requested_by or wl.created_by,
                    tpu_units=_dg.requested_tpu_units(wl.spec),
                    priority_band=wl.spec.priority_band.value,
                    started_order=idx,
                    reclaimable=wl.state is _WS.RUNNING
                    and wl.preemption_id is None
                    and (calendar is None or calendar.held.keys().isdisjoint(cell_ids)),
                    pool_ids=tuple(dict.fromkeys(pools)),
                    accelerator_type=accel,
                )
            )
        guarantees = {
            u.subject: u.guaranteed_tpu_units
            for u in await tx.list_users()
            if u.guaranteed_tpu_units is not None and not (u.disabled and u.subject == requester)
        }
        return jobs, guarantees, {w.id: w for w in active}

    async def plan_reclaim_for(
        self,
        principal: _sh.Principal,
        *,
        tpu_units: int,
        compatible_pool_ids: tp.Iterable[str] | None = None,
        required_accelerator_type: str | None = None,
        tx: _sh.RepositorySession | None = None,
    ) -> ReclaimPlan:
        if not getattr(self, "governance_enabled", False):
            raise _sh.NotFoundError("governance is not enabled on this plane")
        pools = None if compatible_pool_ids is None else sorted(set(compatible_pool_ids))
        async with self._tx_scope(tx, readonly=True) as session:
            jobs, guarantees, workloads = await self._reclaim_inputs(session, principal.subject)
        plan = _dg.plan_reclaim(
            principal.subject,
            tpu_units,
            jobs,
            guarantees,
            compatible_pool_ids=pools,
            required_accelerator_type=required_accelerator_type,
        )
        if not plan.allowed:
            return plan
        victims = [workloads[wid] for wid in plan.victims]
        grace = tuple(_dg.reclaim_grace(w.spec, self.default_reclaim_grace_s) for w in victims)
        # A change in execution, selected borrower, entitlement or checkpoint contract invalidates review.
        preview_id = _sh._fingerprint(
            {
                "owner": principal.subject,
                "units": tpu_units,
                "pools": pools,
                "accelerator": required_accelerator_type,
                "usage": plan.requester_usage,
                "guarantee": plan.requester_guarantee,
                "victims": [
                    {
                        "id": w.id,
                        "subject": w.created_by,
                        "generation": w.generation,
                        "attempt": w.attempt,
                        "leases": list(self._workload_lease_ids(w)),
                        "remote_id": w.remote_id,
                        "spec": _sh._fingerprint(w.spec),
                        "guarantee": guarantees.get(w.created_by),
                        "grace": duration,
                    }
                    for w, duration in zip(victims, grace, strict=True)
                ],
            }
        )
        return replace(
            plan,
            preview_id=preview_id,
            grace_seconds=grace,
            checkpoint_ready=all(_dg.reclaim_checkpoint_ready(w.spec) for w in victims),
            can_requeue=all(w.spec.reclaim_policy == "requeue" for w in victims),
        )

    async def _reclaim_operation_target(
        self, tx: _sh.RepositorySession, principal: _sh.Principal, key: str
    ) -> dict[str, object] | None:
        """Read an actor's issuance proof; the caller checks team mode and refreshes grants first."""
        scope = _sh.storage_scope("team.reclaim", principal.subject)
        receipt = await tx.get_idempotency(scope, "team.reclaim", key)
        if (
            receipt is None
            or receipt.resource_type != "team_reclaim"
            or not receipt.resource_id
            or receipt.team_reclaim is None
        ):
            return None
        # Borrowers and their workloads remain private, even for fleet-admin callers.
        return {"receipt_id": receipt.resource_id}

    async def reclaim_borrowed(
        self,
        principal: _sh.Principal,
        *,
        tpu_units: int,
        reason: str,
        idempotency_key: str,
        compatible_pool_ids: tp.Iterable[str] | None = None,
        required_accelerator_type: str | None = None,
        preview_id: str | None = None,
    ) -> tuple[ReclaimPlan, list[str]]:
        if not self.governance_enabled:
            raise _sh.NotFoundError("governance is not enabled on this plane")
        pools = None if compatible_pool_ids is None else sorted(set(compatible_pool_ids))
        scope = _sh.storage_scope("team.reclaim", principal.subject)
        clean_reason = reason.strip() or "borrowed capacity reclaimed"
        key, fp = self._idemp_key_fp(
            idempotency_key,
            {
                "units": tpu_units,
                "reason": clean_reason,
                "pools": pools,
                "accelerator": required_accelerator_type,
                "preview_id": preview_id,
            },
        )
        async with self.repository.transaction() as tx:
            # Serialize team decisions with rule changes. Individual settlement locks fence cancellation and retries.
            await tx.get_idempotency("fleet", "governance.reclaim", "guarantees")
            existing = await self._idempotent_resource(tx, scope, "team.reclaim", key, fp)
            if existing is not None:
                if (saved := existing.team_reclaim) is None:
                    raise _sh.ConflictError("missing team reclaim receipt; inspect current capacity")
                replay = ReclaimPlan(
                    True,
                    "",
                    saved.victims,
                    saved.freed_tpu_units,
                    saved.requester_usage,
                    saved.requester_guarantee,
                    preview_id=saved.preview_id,
                    checkpoint_ready=True,
                    can_requeue=True,
                    grace_seconds=saved.grace_seconds,
                    receipt_id=existing.resource_id,
                    deadline_at=saved.deadline_at.isoformat(),
                    replayed=True,
                )
                return replay, list(replay.victims)

            async def current_plan() -> ReclaimPlan:
                return await self.plan_reclaim_for(
                    principal,
                    tpu_units=tpu_units,
                    compatible_pool_ids=pools,
                    required_accelerator_type=required_accelerator_type,
                    tx=tx,
                )

            plan = await current_plan()
            if preview_id is not None and preview_id != plan.preview_id:
                raise _sh.ConflictError("Reclaim preview changed; preview again before confirming")
            if not plan.allowed or plan.preview_id is None or plan.requester_guarantee is None:
                raise _sh.ConflictError(plan.reason)
            if not plan.checkpoint_ready or not plan.can_requeue:
                raise _sh.ConflictError("Graceful checkpoint and requeue unavailable; wait or contact a fleet admin")
            for wid in sorted(plan.victims):
                await self._lock_settlement(tx, wid)
            # Serialize the final calendar read with booking, including every
            # gang sibling. Never expose a borrower's cell or workload in errors.
            cell_ids: set[str] = set()
            try:
                for wid in sorted(plan.victims):
                    victim = await self._require_workload(tx, wid)
                    cell_ids.update(ls.cell_id for ls in await self._current_leases(tx, victim))
            except (_sh.NotFoundError, _sh.ConflictError):
                raise _sh.ConflictError("Reclaim target unavailable; preview again") from None
            for cid in sorted(cell_ids):
                if await tx.get_cell(cid) is None:
                    raise _sh.ConflictError("Reclaim target unavailable; preview again")
            if (await current_plan()).preview_id != plan.preview_id:
                raise _sh.ConflictError("Reclaim preview changed; preview again before confirming")
            receipt_id = _sh._new_id("reclaim")
            actor = _sh.Principal(
                subject=f"reclaim:{principal.subject}", grants=(_sh.rec.RoleGrant(role=_sh.rec.Role.FLEET_ADMIN),)
            )
            deadlines = []
            for wid in plan.victims:
                try:
                    updated, _ = await self.reclaim_workload(
                        actor,
                        wid,
                        idempotency_key=f"{receipt_id}:{wid}",
                        reason=f"{clean_reason} (for {principal.subject})"[:500],
                        requested_by=principal.subject,
                        tx=tx,
                    )
                except (_sh.NotFoundError, _sh.ConflictError):
                    raise _sh.ConflictError("Reclaim target unavailable; preview again") from None
                if updated.reclaim_deadline_at is None:
                    raise _sh.ConflictError("Reclaim target unavailable; preview again")
                deadlines.append(updated.reclaim_deadline_at)
            receipt = _sh.rec.TeamReclaimReceipt(
                preview_id=plan.preview_id,
                victims=plan.victims,
                freed_tpu_units=plan.freed_tpu_units,
                requester_usage=plan.requester_usage,
                requester_guarantee=plan.requester_guarantee,
                grace_seconds=plan.grace_seconds,
                deadline_at=max(deadlines),
            )
            await tx.put_idempotency(
                _sh.IdempotencyRecord(
                    scope=scope,
                    operation="team.reclaim",
                    key=key,
                    fingerprint=fp,
                    resource_type="team_reclaim",
                    resource_id=receipt_id,
                    team_reclaim=receipt,
                )
            )
            await self._audit_scoped(
                tx,
                principal,
                "team_reclaim",
                receipt_id,
                "team.reclaim_issued",
                {"tpu_units": tpu_units, "count": len(plan.victims), "preview_id": plan.preview_id},
            )
            return replace(plan, receipt_id=receipt_id, deadline_at=receipt.deadline_at.isoformat()), list(plan.victims)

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
