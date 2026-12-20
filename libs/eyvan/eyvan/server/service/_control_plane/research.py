# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Budgeted research plans: approve jobs plus a budget once; the plane runs and iterates them as that user."""

from __future__ import annotations

import asyncio
import logging
import typing as tp
from dataclasses import dataclass
from datetime import datetime, timedelta

from eyvan import records as rec
from eyvan.server.service import _research_helpers as _rh
from eyvan.server.service._control_plane import shared as _sh
from eyvan.server.service._research_helpers import lease_chip_hours, research_job
from eyvan.server.service._workflow_helpers import is_eval_workload, visible_workflow_lookup
from eyvan.server.service.deployment_review import live_principal
from eyvan.server.service.errors import EyvanServiceError
from eyvan.server.service.pricing_resolver import has_capacity_price
from eyvan.server.service.research_budget import AdmissionDeferred, ResearchAccounting, quoted_cost
from eyvan.server.service.research_losses import ResearchLogReader, read_research_losses, without_stale_evidence
from eyvan.server.service.research_results import objective_stop, round_scores, waiting_for_scores

logger = logging.getLogger(__name__)

MAX_OPEN_RESEARCH_PLANS_PER_SUBJECT = 20
MAX_RESEARCH_ITERATION_ERRORS = 3
_OPEN_STATES = frozenset({"proposed", *rec.RESEARCH_PLAN_ACTIVE_STATES})

ResearchIterator: tp.TypeAlias = tp.Callable[
    [rec.ResearchPlanRecord, rec.Principal, list[dict[str, tp.Any]]], tp.Awaitable[dict[str, tp.Any] | None]
]


class _WallLimitReached(Exception):
    """Abort any uncommitted admission before driving the normal stop path."""


class _AdmissionStopped(Exception):
    """Roll back staged workload writes before stopping the plan."""

    def __init__(self, stop: tuple[str, str]) -> None:
        super().__init__(stop[1])
        self.stop = stop


@dataclass(frozen=True, slots=True)
class _ResearchWindow:
    started_at: datetime
    seconds: int
    clock: tp.Callable[[], datetime]

    def remaining(self) -> float:
        left = (self.started_at + timedelta(seconds=self.seconds) - _rh.aware_utc(self.clock())).total_seconds()
        if left <= 0:
            raise _WallLimitReached
        return left

    @property
    def stop(self) -> tuple[str, str]:
        return "over_budget", f"wall-clock budget of {self.seconds}s reached"


async def _save_plan_event(
    tx: _sh.RepositorySession,
    actor: str,
    plan: rec.ResearchPlanRecord,
    action: str,
    payload: dict[str, tp.Any] | None = None,
    *,
    previous: str | None = None,
) -> None:
    await tx.put_research_plan(plan)
    await tx.append_event(_rh.research_plan_event(actor, plan, action, payload, previous=previous))


class ResearchPlansMixin:
    """Owner-scoped research plans and the deterministic step the runner drives."""

    def _research_admin(self, principal: rec.Principal) -> bool:
        return bool(self.authorizer.allows(principal, rec.Permission.MANAGE_FLEET))

    def _owned_research_plan(
        self, principal: rec.Principal, plan: rec.ResearchPlanRecord | None, plan_id: str
    ) -> rec.ResearchPlanRecord:
        if plan is None or (plan.subject != principal.subject and not self._research_admin(principal)):
            raise _sh.NotFoundError(f"research plan {plan_id!r} not found")
        return without_stale_evidence(plan)

    def _visible_research_plan(
        self, principal: rec.Principal, plan: rec.ResearchPlanRecord | None, plan_id: str
    ) -> rec.ResearchPlanRecord:
        plan = self._owned_research_plan(principal, plan, plan_id)
        if not self.authorizer.allows(principal, rec.Permission.READ, org_id=plan.org_id, project_id=plan.project_id):
            raise _sh.NotFoundError(f"research plan {plan_id!r} not found")
        return plan

    def _project_authority(self, principal: rec.Principal, org_id: str, project_id: str) -> tuple[rec.RoleGrant, ...]:
        allows = self.authorizer.allows
        if not allows(principal, rec.Permission.SUBMIT, org_id=org_id, project_id=project_id):
            return ()
        role = (
            rec.Role.PROJECT_OPERATOR
            if allows(principal, rec.Permission.OPERATE, org_id=org_id, project_id=project_id)
            else rec.Role.PROJECT_SUBMITTER
        )
        return (rec.RoleGrant(role=role, org_id=org_id, project_id=project_id),)

    async def _research_principal(
        self,
        plan: rec.ResearchPlanRecord,
        now: datetime | tp.Callable[[], datetime],
        *,
        tx: _sh.RepositorySession | None = None,
    ) -> rec.Principal:
        async with self._tx_scope(tx, readonly=True) as tx:
            user = await tx.get_user(plan.subject)
            grants = await tx.list_role_grants(subject=plan.subject)
        if user is not None and user.disabled:
            return rec.Principal(subject=plan.subject)
        checked_at = _rh.aware_utc(now() if callable(now) else now)
        durable = tuple(record.grant for record in grants if record.active_at(checked_at))
        whole = rec.Principal(subject=plan.subject, grants=tuple(dict.fromkeys((*plan.approval_grants, *durable))))
        return rec.Principal(subject=plan.subject, grants=self._project_authority(whole, plan.org_id, plan.project_id))

    async def _require_research_operator(
        self, tx: _sh.RepositorySession, plan: rec.ResearchPlanRecord, clock: tp.Callable[[], datetime]
    ) -> rec.Principal:
        principal = await self._research_principal(plan, clock, tx=tx)
        for perm in (rec.Permission.SUBMIT, rec.Permission.OPERATE):
            self._auth(principal, perm, plan.org_id, plan.project_id)
        return principal

    async def list_research_plans(
        self,
        principal: rec.Principal,
        *,
        state: str | None = None,
        credential_grants: tp.Sequence[rec.RoleGrant] | None = None,
    ) -> list[rec.ResearchPlanRecord]:
        async with _sh.read_view(self.repository) as tx:
            if credential_grants is not None:
                principal = await live_principal(tx, principal, credential_grants)
            subject = None if self._research_admin(principal) else principal.subject
            plans = await tx.list_research_plans(subject=subject, states=None if state is None else frozenset({state}))
            return [
                without_stale_evidence(plan)
                for plan in plans
                if self.authorizer.allows(principal, rec.Permission.READ, org_id=plan.org_id, project_id=plan.project_id)
            ]

    async def get_research_plan(
        self, principal: rec.Principal, plan_id: str, *, credential_grants: tp.Sequence[rec.RoleGrant] | None = None
    ) -> rec.ResearchPlanRecord:
        async with _sh.read_view(self.repository) as tx:
            if credential_grants is not None:
                principal = await live_principal(tx, principal, credential_grants)
            return self._visible_research_plan(principal, await tx.get_research_plan(plan_id), plan_id)

    async def describe_research_plan(
        self, principal: rec.Principal, plan_id: str, *, credential_grants: tp.Sequence[rec.RoleGrant] | None = None
    ) -> tuple[rec.ResearchPlanRecord, dict[str, rec.WorkloadRecord]]:
        plan, workloads, _ = await self.research_plan_evidence(principal, plan_id, credential_grants=credential_grants)
        return plan, workloads

    async def research_plan_evidence(
        self, principal: rec.Principal, plan_id: str, *, credential_grants: tp.Sequence[rec.RoleGrant] | None = None
    ) -> tuple[rec.ResearchPlanRecord, dict[str, rec.WorkloadRecord], set[str]]:
        """Resolve plan workloads and evaluation IDs under the same live grants and snapshot."""
        async with _sh.read_view(self.repository) as tx:
            if credential_grants is not None:
                principal = await live_principal(tx, principal, credential_grants)
            plan = self._visible_research_plan(principal, await tx.get_research_plan(plan_id), plan_id)
            workloads = {
                item.workload_id: wl
                for item in plan.submitted
                if item.workload_id is not None
                and (wl := await tx.get_workload(item.workload_id)) is not None
                and (wl.org_id, wl.project_id) == (plan.org_id, plan.project_id)
            }
            visible_workflow = visible_workflow_lookup(tx, self.authorizer, principal, plan.org_id, plan.project_id)
            evaluation_ids = {
                wid
                for wid, wl in workloads.items()
                if is_eval_workload(wl, await visible_workflow(wl.spec.metadata.get("eyvan.workflow_id")))
            }
        if plan.state in rec.RESEARCH_PLAN_ACTIVE_STATES:
            plan = without_stale_evidence(plan, workloads)
        return plan, workloads, evaluation_ids

    async def _check_research_provider(self, tx: _sh.RepositorySession, plan: rec.ResearchPlanRecord) -> None:
        if not plan.iterate:
            return
        if not self.research_controller_enabled:
            raise _sh.UnavailableError("research iteration needs an enabled controller")
        provider = await tx.get_assistant_provider(plan.provider_id) if plan.provider_id else None
        if not provider or not provider.enabled or plan.model not in provider.models:
            raise _sh.UnavailableError("research provider or model unavailable; propose a new plan")
        if plan.provider_updated_at != provider.updated_at:
            raise _sh.ConflictError("research provider changed; review a new plan")
        self._ap_open_key(provider)

    async def propose_research_plan(
        self,
        principal: rec.Principal,
        *,
        title: str,
        org_id: str,
        project_id: str,
        jobs: tp.Sequence[object],
        budget: rec.ResearchBudget | tp.Mapping[str, tp.Any],
        objective: rec.ResearchObjective | tp.Mapping[str, object] | None = None,
        goal: str = "",
        iterate: bool = False,
        provider_id: str | None = None,
        model: str | None = None,
    ) -> rec.ResearchPlanRecord:
        raw = dict(locals())
        self.authorizer.require(principal, rec.Permission.SUBMIT, org_id=org_id, project_id=project_id)
        if iterate:
            if not self.research_controller_enabled:
                raise _sh.UnavailableError("research iteration needs an enabled controller")
            try:
                provider, selected, _ = await self.resolve_assistant_provider(
                    principal, provider_id=provider_id, model=model
                )
            except _sh.NotFoundError:
                raise _sh.UnavailableError("research iteration needs an available provider") from None
            raw.update(provider_id=provider.id, model=selected, provider_updated_at=provider.updated_at)
        plan = _rh.build_proposed_research_plan(raw, principal.subject, _sh.utcnow())
        async with self.repository.transaction() as tx:
            open_plans = await tx.list_research_plans(subject=principal.subject, states=_OPEN_STATES)
            if len(open_plans) >= MAX_OPEN_RESEARCH_PLANS_PER_SUBJECT:
                raise _sh.ConflictError(
                    f"{principal.subject} already has {len(open_plans)} open research plans; stop or finish some first"
                )
            await _save_plan_event(tx, principal.subject, plan, "research_plan.proposed", {"jobs": len(plan.jobs)})
        return plan

    async def approve_research_plan(
        self,
        principal: rec.Principal,
        plan_id: str,
        *,
        credential_grants: tp.Sequence[rec.RoleGrant] | None = None,
    ) -> rec.ResearchPlanRecord:
        durable = None if credential_grants is not None else await self.active_grants_for(principal.subject)
        async with self.repository.transaction() as tx:
            plan = self._owned_research_plan(principal, await tx.get_research_plan(plan_id), plan_id)
            if plan.subject != principal.subject:
                raise _sh.AuthorizationError("only the person who proposed a research plan may approve it")
            if plan.state != "proposed":
                raise _sh.ConflictError(f"research plan {plan_id} is already {plan.state}")
            cred_grants = (
                tuple(credential_grants)
                if credential_grants is not None
                else tuple(g for g in principal.grants if g not in (durable or ()))
            )
            actor = await live_principal(tx, principal, cred_grants)
            for perm in (rec.Permission.SUBMIT, rec.Permission.OPERATE):
                self.authorizer.require(actor, perm, org_id=plan.org_id, project_id=plan.project_id)
            await self._check_research_provider(tx, plan)
            now = _sh.utcnow()
            approved = plan.model_copy(
                update={
                    "state": "approved",
                    "approved_at": now,
                    "approved_by": principal.subject,
                    "approval_grants": self._project_authority(
                        rec.Principal(subject=actor.subject, grants=tuple(g for g in actor.grants if g in cred_grants)),
                        plan.org_id,
                        plan.project_id,
                    ),
                    "notes": (*plan.notes, _rh.research_note(now, "approved", f"approved by {principal.subject}"))[
                        -rec.MAX_RESEARCH_NOTES :
                    ],
                    "updated_at": now,
                }
            )
            await _save_plan_event(tx, principal.subject, approved, "research_plan.approved", previous=plan.state)
        return approved

    async def stop_research_plan(
        self,
        principal: rec.Principal,
        plan_id: str,
        *,
        reason: str = "",
        expected_scope: tuple[str, str] | None = None,
        credential_grants: tp.Sequence[rec.RoleGrant] | None = None,
    ) -> rec.ResearchPlanRecord:
        cleaned = " ".join(reason.split())[:2000]
        async with self.repository.transaction() as tx:
            # Losing READ must not prevent an owner from stopping further work.
            if credential_grants is not None:
                principal = await live_principal(tx, principal, credential_grants)
            plan = self._owned_research_plan(principal, await tx.get_research_plan(plan_id), plan_id)
            if expected_scope is not None and expected_scope != (plan.org_id, plan.project_id):
                raise _sh.NotFoundError(f"research plan {plan_id!r} not found")
            if plan.state in rec.RESEARCH_PLAN_TERMINAL_STATES:
                raise _sh.ConflictError(f"research plan {plan_id} is already {plan.state}")
            updated = plan
            if plan.state != "stopping":
                now = _sh.utcnow()
                text = f"stop requested by {principal.subject}" + (f": {cleaned}" if cleaned else "")
                state_fields = (
                    {"state": "stopped", "finished_at": now}
                    if plan.state == "proposed"
                    else {"state": "stopping", "stop_target": "stopped"}
                )
                updated = plan.model_copy(
                    update={
                        "stop_reason": cleaned or f"stopped by {principal.subject}",
                        "stop_requested_by": principal.subject,
                        "notes": (*plan.notes, _rh.research_note(now, "stop", text))[-rec.MAX_RESEARCH_NOTES :],
                        "updated_at": now,
                        **state_fields,
                    }
                )
                await _save_plan_event(
                    tx,
                    principal.subject,
                    updated,
                    "research_plan.stop_requested",
                    {"reason": updated.stop_reason},
                    previous=plan.state,
                )
        if updated.state == "stopping":
            return await self._drive_research_stop(plan_id, _sh.utcnow(), actor=principal) or updated
        return updated

    async def step_research_plans(
        self,
        now: datetime | None = None,
        *,
        iterate: ResearchIterator | None = None,
        still_leading: tp.Callable[[], tp.Awaitable[bool]] | None = None,
        read_logs: ResearchLogReader | None = None,
        clock: tp.Callable[[], datetime] | None = None,
    ) -> int:
        # An explicit tick time is a deterministic snapshot; live ticks re-read
        # their clock after slow external calls and inside the admission transaction.
        clock = (lambda: now) if now is not None else (clock or _sh.utcnow)
        async with _sh.read_view(self.repository) as tx:
            plans = await tx.list_research_plans(states=rec.RESEARCH_PLAN_ACTIVE_STATES)
        for plan in plans:
            if still_leading is not None and not await still_leading():
                break
            moment = _rh.aware_utc(clock())
            try:
                if plan.state == "stopping":
                    await self._drive_research_stop(plan.id, moment)
                else:
                    await self._advance_research_plan(plan, moment, iterate, read_logs, clock=clock)
            except Exception:
                logger.exception("research plan %s step failed; it is retried on the next step", plan.id)
        return len(plans)

    async def _advance_research_plan(
        self,
        plan: rec.ResearchPlanRecord,
        now: datetime,
        iterate: ResearchIterator | None,
        read_logs: ResearchLogReader | None = None,
        *,
        clock: tp.Callable[[], datetime] | None = None,
    ) -> None:
        async with self.repository.transaction() as tx:
            current = await tx.get_research_plan(plan.id)
            if current is None or current.state not in {"approved", "running"}:
                return
            plan, stop = await self._recover_research_bindings(tx, current, now)
        principal = await self._research_principal(plan, now)
        started_at = plan.started_at or now
        window = _ResearchWindow(_rh.aware_utc(started_at), plan.budget.max_wall_seconds, clock or (lambda: now))
        notes = [_rh.research_note(now, "started", f"running as {plan.subject}")] if plan.state == "approved" else []
        submissions: list[rec.ResearchSubmission] = []
        async with _sh.read_view(self.repository) as tx:
            accounting = await ResearchAccounting.observe(tx, plan, window.clock)
        stored = plan
        plan = without_stale_evidence(plan, {wid: seen.workload for wid, seen in accounting.observed.items()})
        invalidated = plan is not stored
        stop = stop or accounting.breach(plan, _rh.aware_utc(window.clock()), started_at)
        waiting_losses: set[int] = set()
        losses: dict[int, rec.ResearchLoss] = {}
        if stop is None and read_logs is not None:
            try:
                await read_research_losses(
                    plan,
                    accounting.observed,
                    read_logs,
                    now,
                    notes,
                    waiting_losses,
                    remaining=window.remaining,
                    found=losses,
                )
                window.remaining()
            except (_WallLimitReached, TimeoutError):
                stop = window.stop
        if losses:
            plan = plan.model_copy(
                update={
                    "submitted": tuple(
                        item.model_copy(update={"loss": losses[item.job_index]}) if item.job_index in losses else item
                        for item in plan.submitted
                    )
                }
            )
        if stop is None and not all(
            self.authorizer.allows(principal, perm, org_id=plan.org_id, project_id=plan.project_id)
            for perm in (rec.Permission.SUBMIT, rec.Permission.OPERATE)
        ):
            stop = (
                "failed",
                f"{plan.subject} is no longer allowed to submit and operate in {plan.org_id}/{plan.project_id}",
            )
        if stop is None and plan.iterate:
            try:
                async with _sh.read_view(self.repository) as tx:
                    await self._check_research_provider(tx, plan)
            except (_sh.ConflictError, _sh.UnavailableError):
                stop = ("failed", "research provider or controller unavailable or changed")
        if stop is None:
            plan, stop = await self._submit_research_jobs(plan, principal, now, submissions, notes, accounting, window)
        update: dict[str, tp.Any] = {"started_at": started_at, "state": "running"}
        if stop is None and not waiting_losses and not accounting.unsettled:
            snapshot = plan.model_copy(update={"spent": accounting.spent})
            try:
                async with asyncio.timeout(window.remaining()):
                    outcome = await self._research_round_outcome(
                        snapshot, now, submissions, accounting.observed, notes, iterate, window
                    )
                    window.remaining()
                update.update(outcome)
            except (_WallLimitReached, TimeoutError):
                stop = window.stop
            except _sh.AuthorizationError:
                stop = ("failed", "research owner may no longer submit and operate")
        now = _rh.aware_utc(window.clock())
        if stop is not None:
            target, why = stop
            update.update(state="stopping", stop_target=target, stop_reason=why)
            notes.append(_rh.research_note(now, target, why))
        notes = _rh.fresh_research_notes(plan.notes, notes)
        spent = accounting.spent
        if (
            not invalidated
            and spent == plan.spent
            and _rh.should_skip_research_commit(plan, update, submissions, notes, losses, spent.chip_hours)
        ):
            return
        committed = await self._commit_research_step(plan, now, update, submissions, notes, spent, losses)
        if committed is not None and committed.state == "stopping":
            await self._drive_research_stop(plan.id, now)

    async def _recover_research_bindings(
        self, tx: _sh.RepositorySession, plan: rec.ResearchPlanRecord, now: datetime
    ) -> tuple[rec.ResearchPlanRecord, tuple[str, str] | None]:
        """Recover pre-atomic admissions even after stop, grant loss or provider removal."""
        scope = _sh.storage_scope(plan.org_id, plan.project_id)
        done = {item.job_index for item in plan.submitted}
        recovered: list[rec.ResearchSubmission] = []
        failure = None
        for index, job in enumerate(plan.jobs):
            if index in done or job.round > plan.current_round:
                continue
            key = f"research:{plan.id}:{index}"
            if not await tx.get_idempotency(scope, "workload.submit", key):
                continue
            try:
                spec = rec.WorkloadDefinition.model_validate(job.spec)
                _, fp = self._workload_submission_key(plan.org_id, plan.project_id, spec, key)
                workload = await self._replayed_workload(tx, scope, "workload.submit", key, fp)
                if (
                    workload is None
                    or workload.created_by != plan.subject
                    or (workload.org_id, workload.project_id) != (plan.org_id, plan.project_id)
                ):
                    raise _sh.ConflictError("foreign research submission")
            except (_sh.ConflictError, _sh.NotFoundError, ValueError):
                # Still recover all other bindings so a conflicting key cannot hide running jobs.
                failure = ("failed", f"could not verify research job {index} against its approval")
                continue
            # Old receipts have no admission price. Never invent one from today's rates.
            recovered.append(
                rec.ResearchSubmission(
                    job_index=index, round=job.round, workload_id=workload.id, submitted_at=workload.created_at
                )
            )
        if recovered:
            started = min(item.submitted_at for item in recovered)
            plan = plan.model_copy(
                update={
                    "submitted": (*plan.submitted, *recovered),
                    "started_at": plan.started_at or started,
                    "updated_at": now,
                }
            )
            accounting = await ResearchAccounting.observe(tx, plan, now)
            plan = plan.model_copy(update={"spent": accounting.spent})
            await _save_plan_event(
                tx,
                plan.subject,
                plan,
                "research_plan.submitted",
                {"workload_ids": [item.workload_id for item in recovered], "recovered": True},
            )
        return plan, failure

    @staticmethod
    async def _require_research_placement(
        tx: _sh.RepositorySession, wl: rec.WorkloadRecord, cells: tp.Sequence[rec.CellRecord]
    ) -> bool:
        """Reprice locked cells including prior attempts; return true for cost-capped jobs."""
        if not cells:
            return False
        # A non-locking, owner-bounded read also covers pre-upgrade submissions.
        # Do not lock the plan after its workload: admission locks them in the reverse order.
        plans = await tx.list_research_plans(subject=wl.created_by, states=rec.RESEARCH_PLAN_ACTIVE_STATES)
        capped = False
        for plan in plans:
            if plan.budget.max_cost_usd is None or (plan.org_id, plan.project_id) != (wl.org_id, wl.project_id):
                continue
            item = next((s for s in plan.submitted if s.workload_id == wl.id), None)
            if item is None:
                continue
            capped = True
            quote = item.estimated_cost_usd
            if (
                plan.state == "stopping"
                or quote is None
                or any(not has_capacity_price(c) or c.hourly_cost() <= 0 for c in cells)
            ):
                raise _sh.ConflictError("research placement requires an active reservation and priced capacity")
            hourly = _sh.costing.total(*(c.hourly_cost() for c in cells))
            estimate = _sh.costing.cost_for_hours(hourly, wl.spec.estimated_duration_seconds / 3600)
            prior = await tx.list_leases(workload_id=wl.id)
            if _sh.costing.total(estimate, *(lease.settled_cost for lease in prior)) > quote:
                raise _sh.ConflictError("research placement exceeds the approved cost reservation")
        return capped

    async def _research_retry_plan_id(self, principal: rec.Principal, workload_id: str) -> str | None:
        # Submissions are immutable. Discover the binding without taking a workload
        # lock so retry can follow the same plan -> workload order as admission.
        async with _sh.read_view(self.repository) as tx:
            wl = await self._require_workload(tx, workload_id)
            self._auth(principal, rec.Permission.OPERATE, wl.org_id, wl.project_id)
            for plan in await tx.list_research_plans(subject=wl.created_by):
                if (plan.org_id, plan.project_id) == (wl.org_id, wl.project_id) and any(
                    item.workload_id == wl.id for item in plan.submitted
                ):
                    return plan.id
        return None

    @staticmethod
    async def _reserve_research_retry(
        tx: _sh.RepositorySession, plan: rec.ResearchPlanRecord, workload: rec.WorkloadRecord
    ) -> None:
        """Reinstate the commitment atomically with the retry, before any other admission."""
        if plan.state != "running" or not any(
            item.workload_id == workload.id and item.round == plan.current_round for item in plan.submitted
        ):
            raise _sh.ConflictError("cannot retry a job outside its active research round")
        accounting = await ResearchAccounting.observe(tx, plan, rec.utcnow)
        now = rec.utcnow()
        spent = accounting.spent
        if accounting.breach(plan, now, plan.started_at or now) or (
            spent.chip_hours + spent.reserved_chip_hours > plan.budget.max_chip_hours
        ):
            raise _sh.ConflictError("retry exceeds the research budget")
        updated = without_stale_evidence(plan, {wid: seen.workload for wid, seen in accounting.observed.items()})
        await tx.put_research_plan(updated.model_copy(update={"spent": spent, "updated_at": now}))

    async def _admit_research_job(
        self,
        plan: rec.ResearchPlanRecord,
        principal: rec.Principal,
        index: int,
        spec: rec.WorkloadDefinition,
        quote: float | None,
        accounting: ResearchAccounting,
        window: _ResearchWindow,
    ) -> rec.ResearchPlanRecord:
        """Commit the workload, immutable quote, plan reservation and audit together or not at all."""
        resolved, key, fingerprint = await self._prepare_workload_submission(
            principal, plan.org_id, plan.project_id, spec, f"research:{plan.id}:{index}"
        )
        async with self.repository.transaction() as tx:
            current = await tx.get_research_plan(plan.id)
            if (
                current is None
                or current.state not in {"approved", "running"}
                or current.state != plan.state
                or current.updated_at != plan.updated_at
                or current.current_round != plan.current_round
                or len(current.submitted) != len(plan.submitted)
            ):
                raise _sh.UnavailableError("research plan changed during admission")
            await self._check_research_provider(tx, current)

            async def recheck_admission(*, acquire_locks: bool) -> tuple[rec.Principal, datetime]:
                window.remaining()
                await accounting.refresh(tx, current, window.clock)
                if acquire_locks:
                    # Existing workload rows (ledger above) precede placement locks.
                    # Match _store_workload's receipt -> scope -> policy -> cap -> user.
                    scope = _sh.storage_scope(current.org_id, current.project_id)
                    await tx.get_idempotency(scope, "workload.submit", key)
                    await self._require_registered_scope(tx, current.org_id, current.project_id)
                    await tx.get_policy(current.org_id, current.project_id)
                    if self.governance_enabled:
                        await self._lock_resource_caps(tx, current.subject)
                owner = await self._require_research_operator(tx, current, window.clock)
                checked_at = _rh.aware_utc(window.clock())
                if stop := accounting.breach(current, checked_at, window.started_at):
                    raise _AdmissionStopped(stop)
                if acquire_locks:
                    estimate = await self._estimate_in_transaction(
                        tx, owner, current.org_id, current.project_id, resolved, lock_pricing=True
                    )
                    if quoted_cost(estimate) != quote:
                        raise _sh.UnavailableError("research pricing changed during admission; retry with a fresh quote")
                accounting.check_admission(current.budget, spec, quote)
                return owner, checked_at

            # Leases can outgrow their reservations and grants can expire during
            # preparation or storage. Roll back the workload, receipt and audit together.
            principal, _ = await recheck_admission(acquire_locks=True)
            workload, replayed = await self._store_workload(
                tx,
                principal,
                org_id=plan.org_id,
                project_id=plan.project_id,
                spec=resolved,
                operation="workload.submit",
                key=key,
                fingerprint=fingerprint,
            )
            if replayed:
                # A binding appeared since the snapshot. Only the recovery path may adopt it.
                raise _sh.UnavailableError("research job requires reconciliation")
            _, now = await recheck_admission(acquire_locks=False)
            item = rec.ResearchSubmission(
                job_index=index,
                round=plan.jobs[index].round,
                workload_id=workload.id,
                submitted_at=now,
                estimated_cost_usd=quote,
            )
            accounting.record(workload.id, workload, spec, quote, (), now)
            accounting.spent = accounting.spent.model_copy(update={"rounds": plan.current_round + 1})
            note = _rh.research_note(now, "submitted", f"job {index} {plan.jobs[index].name!r} -> {workload.id}")
            updated = plan.model_copy(
                update={
                    "submitted": (*plan.submitted, item),
                    "spent": accounting.spent,
                    "notes": (*plan.notes, note)[-rec.MAX_RESEARCH_NOTES :],
                    "state": "running",
                    "started_at": window.started_at,
                    "updated_at": now,
                }
            )
            await tx.put_research_plan(updated)
            for event in _rh.build_research_step_events(current, updated, [workload.id], 0, False):
                await tx.append_event(event)
        return updated

    async def _submit_research_jobs(
        self,
        plan: rec.ResearchPlanRecord,
        principal: rec.Principal,
        now: datetime,
        submissions: list[rec.ResearchSubmission],
        notes: list[rec.ResearchNote],
        accounting: ResearchAccounting,
        window: _ResearchWindow,
    ) -> tuple[rec.ResearchPlanRecord, tuple[str, str] | None]:
        done = {item.job_index for item in plan.submitted}
        pending = [i for i, job in enumerate(plan.jobs) if i not in done and job.round <= plan.current_round]
        for index in pending:
            job = plan.jobs[index]
            if accounting.spent.jobs_submitted >= plan.budget.max_jobs:
                notes.append(
                    _rh.research_note(now, "budget", f"job {index} not submitted: max_jobs={plan.budget.max_jobs}")
                )
                break
            try:
                window.remaining()
                spec = rec.WorkloadDefinition.model_validate(job.spec)
                quote = quoted_cost(
                    await self.estimate_workload(principal, org_id=plan.org_id, project_id=plan.project_id, spec=spec)
                )
                accounting.check_admission(plan.budget, spec, quote)
                plan = await self._admit_research_job(plan, principal, index, spec, quote, accounting, window)
            except _AdmissionStopped as exc:
                return plan, exc.stop
            except AdmissionDeferred as exc:
                notes.append(_rh.research_note(now, "budget", f"job {index} deferred: {exc}"))
            except _WallLimitReached:
                return plan, window.stop
            except _sh.AuthorizationError as exc:
                return plan, ("failed", f"{plan.subject} may no longer submit this plan's jobs: {_rh.brief_error(exc)}")
            except _sh.UnavailableError as exc:
                notes.append(_rh.research_note(now, "retry", f"job {index} not submitted yet: {_rh.brief_error(exc)}"))
                break
            except (EyvanServiceError, ValueError) as exc:
                err = _rh.brief_error(exc)
                submissions.append(rec.ResearchSubmission(job_index=index, round=job.round, error=err, submitted_at=now))
                notes.append(_rh.research_note(now, "refused", f"job {index} {job.name!r} was refused: {err}"))
        return plan, None

    async def _research_round_outcome(
        self,
        plan: rec.ResearchPlanRecord,
        now: datetime,
        submissions: list[rec.ResearchSubmission],
        observed: dict[str, _rh.ObservedResearchWorkload],
        notes: list[rec.ResearchNote],
        iterate: ResearchIterator | None,
        window: _ResearchWindow,
    ) -> dict[str, tp.Any]:
        by_index = {item.job_index: item for item in (*plan.submitted, *submissions)}
        if not _rh.current_round_complete(plan, by_index, observed):
            return {}
        async with _sh.read_view(self.repository) as tx:
            reports = {
                wid: [r for r in await tx.list_progress_reports(wid) if r.attempt == seen.workload.attempt]
                for wid, seen in observed.items()
                if seen.workload is not None
            }
        scores = round_scores(plan, by_index, observed, reports)
        if waiting_for_scores(plan, by_index, observed, scores, now):
            return {}
        finish: dict[str, tp.Any] = {"state": "finished", "finished_at": now, "scores": scores}
        if reason := objective_stop(plan, scores):
            notes.append(_rh.research_note(now, "finished", reason))
            return {**finish, "stop_reason": reason}
        round_num = plan.current_round + 1
        limit = plan.budget.max_rounds or rec.MAX_RESEARCH_ROUNDS
        room = min(plan.budget.max_jobs, rec.MAX_RESEARCH_JOBS) - len(plan.jobs)
        done_msg = (
            f"all {len(plan.jobs)} job(s) reached a final state"
            if not plan.iterate
            else (
                f"round {round_num} done; the budget leaves no room for another"
                if round_num >= limit or room <= 0
                else (
                    f"no iteration model runs on this plane; finished after round {round_num}"
                    if iterate is None
                    else None
                )
            )
        )
        if done_msg is not None:
            notes.append(_rh.research_note(now, "finished", done_msg))
            return finish
        summary = []
        for idx, job in enumerate(plan.jobs):
            item = by_index.get(idx)
            wid = (item.workload_id if item else None) or ""
            summary.append(_rh.build_research_summary_row(idx, job, item, observed.get(wid), reports.get(wid, ())))
        plan = plan.model_copy(update={"scores": scores})
        async with _sh.read_view(self.repository) as tx:
            current = await tx.get_research_plan(plan.id)
            if current is None or current.state != plan.state or current.updated_at != plan.updated_at:
                return {}
            await self._check_research_provider(tx, current)
            principal = await self._require_research_operator(tx, current, window.clock)
        window.remaining()
        try:
            outcome = await iterate(plan, principal, summary)
        except _sh.AuthorizationError:
            # The owner lost permission during a provider turn, not a transient model failure.
            raise
        except Exception as exc:
            errors = plan.iteration_errors + 1
            text = f"the iteration model failed ({type(exc).__name__}: {str(exc)[:300]})"
            if errors >= MAX_RESEARCH_ITERATION_ERRORS:
                notes.append(_rh.research_note(now, "finished", f"{text}; giving up after {errors} attempts"))
                return {**finish, "iteration_errors": errors}
            notes.append(_rh.research_note(now, "iteration_error", f"{text}; retrying on the next step"))
            return {"iteration_errors": errors, "scores": scores}
        return {"scores": scores, **_rh.evaluate_iteration_outcome(plan, outcome, now, round_num, room, notes)}

    async def _commit_research_step(
        self,
        seen: rec.ResearchPlanRecord,
        now: datetime,
        update: dict[str, tp.Any],
        submissions: list[rec.ResearchSubmission],
        notes: list[rec.ResearchNote],
        spent: rec.ResearchSpend,
        losses: tp.Mapping[int, rec.ResearchLoss] | None = None,
    ) -> rec.ResearchPlanRecord | None:
        planned = update.pop("_round_planned", 0)
        async with self.repository.transaction() as tx:
            if (current := await tx.get_research_plan(seen.id)) is None:
                return None
            # The log reader runs outside the transaction and follows the latest
            # attempt. Never publish a decision if a retry raced its snapshot.
            workloads = None
            if losses or current.scores or "scores" in update or any(item.loss for item in current.submitted):
                workloads = {
                    item.workload_id: await tx.get_workload(item.workload_id)
                    for item in current.submitted
                    if item.workload_id is not None
                }
                current = without_stale_evidence(current, workloads)
            updated, raced, new_ids = _rh.merge_research_step(
                current, seen, now, update, submissions, notes, spent.chip_hours, losses
            )
            if workloads is not None:
                checked = without_stale_evidence(updated, workloads)
                if checked is not updated and not raced and updated.state != "stopping":
                    return None
                updated = checked
            if raced:
                # The merge can include submissions this tick never saw (or discard duplicate
                # indices). Reconcile that exact set rather than adding or overwriting totals.
                known = {item.workload_id for item in current.submitted}
                new_ids = [wid for wid in new_ids if wid not in known]
                merged = updated.model_copy(update={"spent": current.spent})
                spent = (await ResearchAccounting.observe(tx, merged, now)).spent
            spent = spent.model_copy(
                update={"rounds": updated.spent.rounds, "jobs_submitted": updated.spent.jobs_submitted}
            )
            updated = updated.model_copy(update={"spent": spent})
            await tx.put_research_plan(updated)
            for event in _rh.build_research_step_events(current, updated, new_ids, planned, raced):
                await tx.append_event(event)
        return updated

    async def _cancel_research_workloads(
        self,
        plan: rec.ResearchPlanRecord,
        principal: rec.Principal,
        workloads: dict[str, rec.WorkloadRecord | None],
        now: datetime,
        *,
        fallback: rec.Principal | None = None,
    ) -> tuple[list[rec.ResearchNote], bool, bool]:
        notes: list[rec.ResearchNote] = []
        retry = stuck = False
        actors = [principal, *([fallback] if fallback is not None and fallback != principal else [])]
        for wid, wl in workloads.items():
            if wl is None or wl.state in _sh.TERMINAL_WORKLOAD_STATES:
                continue
            if wl.state is rec.WorkloadState.CANCELLING:
                retry = True
                continue
            for pos, actor in enumerate(actors):
                try:
                    result, _ = await self.cancel_workload(
                        actor,
                        wid,
                        idempotency_key=f"research-stop:{plan.id}:{wid}",
                        expected_scope=(plan.org_id, plan.project_id),
                    )
                except (_sh.ConflictError, _sh.UnavailableError) as exc:
                    retry = True
                    notes.append(_rh.research_note(now, "retry", f"cancel of {wid} deferred: {_rh.brief_error(exc)}"))
                    break
                except EyvanServiceError as exc:
                    if pos + 1 < len(actors):
                        continue
                    stuck = True
                    notes.append(
                        _rh.research_note(
                            now,
                            "cancel_failed",
                            f"could not cancel {wid} as {actor.subject}: {_rh.brief_error(exc)}; "
                            "it is still running -- a project operator or fleet admin must stop it",
                        )
                    )
                    break
                else:
                    by = "" if actor is principal else f" as {actor.subject}"
                    if result.state in _sh.TERMINAL_WORKLOAD_STATES:
                        notes.append(_rh.research_note(now, "cancelled", f"cancelled {wid}{by}"))
                    else:
                        retry = True
                        notes.append(_rh.research_note(now, "cancel_requested", f"requested cancellation of {wid}{by}"))
                    break
        return notes, retry, stuck

    async def _drive_research_stop(
        self, plan_id: str, now: datetime, *, actor: rec.Principal | None = None
    ) -> rec.ResearchPlanRecord | None:
        async with self.repository.transaction() as tx:
            plan = await tx.get_research_plan(plan_id)
            if plan is None or plan.state != "stopping":
                return plan
            plan, _ = await self._recover_research_bindings(tx, plan, now)
            workloads = {
                item.workload_id: await tx.get_workload(item.workload_id)
                for item in plan.submitted
                if item.workload_id is not None
            }
        notes, retry, stuck = await self._cancel_research_workloads(
            plan, await self._research_principal(plan, now), workloads, now, fallback=actor
        )
        async with self.repository.transaction() as tx:
            current = await tx.get_research_plan(plan_id)
            if current is None or current.state != "stopping":
                return current
            if any(item.workload_id is not None and item.workload_id not in workloads for item in current.submitted):
                retry = True
            fresh = _rh.fresh_research_notes(current.notes, notes)
            accounting = await ResearchAccounting.observe(tx, current, now)
            retry = retry or accounting.unsettled
            spent = accounting.spent
            if not fresh and (retry or stuck) and spent == current.spent:
                return current
            fields: dict[str, tp.Any] = {
                "spent": spent,
                "notes": (*current.notes, *fresh)[-rec.MAX_RESEARCH_NOTES :],
                "updated_at": now,
                **({} if (retry or stuck) else {"state": current.stop_target or "stopped", "finished_at": now}),
            }
            updated = current.model_copy(update=fields)
            if updated.state != current.state:
                await _save_plan_event(
                    tx,
                    current.stop_requested_by or current.subject,
                    updated,
                    f"research_plan.{updated.state}",
                    {"reason": updated.stop_reason},
                    previous=current.state,
                )
            else:
                await tx.put_research_plan(updated)
        return updated


__all__ = (
    "MAX_OPEN_RESEARCH_PLANS_PER_SUBJECT",
    "MAX_RESEARCH_ITERATION_ERRORS",
    "ResearchIterator",
    "ResearchPlansMixin",
    "lease_chip_hours",
    "research_job",
)
