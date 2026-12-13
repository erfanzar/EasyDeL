# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Budgeted research plans: approve jobs plus a budget once; the plane runs and iterates them as that user."""

from __future__ import annotations

import logging
import typing as tp
from datetime import datetime

from eyvan import records as rec
from eyvan.server.service import _research_helpers as _rh
from eyvan.server.service._control_plane import shared as _sh
from eyvan.server.service._research_helpers import lease_chip_hours, research_job
from eyvan.server.service.errors import EyvanServiceError
from eyvan.server.service.research_losses import ResearchLogReader, read_research_losses

logger = logging.getLogger(__name__)

MAX_OPEN_RESEARCH_PLANS_PER_SUBJECT = 20
MAX_RESEARCH_ITERATION_ERRORS = 3
_OPEN_STATES = frozenset({"proposed", *rec.RESEARCH_PLAN_ACTIVE_STATES})

ResearchIterator: tp.TypeAlias = tp.Callable[
    [rec.ResearchPlanRecord, rec.Principal, list[dict[str, tp.Any]]], tp.Awaitable[dict[str, tp.Any] | None]
]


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

    def _visible_research_plan(
        self, principal: rec.Principal, plan: rec.ResearchPlanRecord | None, plan_id: str
    ) -> rec.ResearchPlanRecord:
        if plan is None or (plan.subject != principal.subject and not self._research_admin(principal)):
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

    async def _research_principal(self, plan: rec.ResearchPlanRecord, now: datetime) -> rec.Principal:
        async with _sh.read_view(self.repository) as tx:
            user = await tx.get_user(plan.subject)
        if user is not None and user.disabled:
            return rec.Principal(subject=plan.subject)
        durable = await self.active_grants_for(plan.subject, now=now)
        whole = rec.Principal(subject=plan.subject, grants=tuple(dict.fromkeys((*plan.approval_grants, *durable))))
        return rec.Principal(subject=plan.subject, grants=self._project_authority(whole, plan.org_id, plan.project_id))

    async def list_research_plans(
        self, principal: rec.Principal, *, state: str | None = None
    ) -> list[rec.ResearchPlanRecord]:
        subject = None if self._research_admin(principal) else principal.subject
        async with _sh.read_view(self.repository) as tx:
            return list(
                await tx.list_research_plans(subject=subject, states=None if state is None else frozenset({state}))
            )

    async def get_research_plan(self, principal: rec.Principal, plan_id: str) -> rec.ResearchPlanRecord:
        async with _sh.read_view(self.repository) as tx:
            return self._visible_research_plan(principal, await tx.get_research_plan(plan_id), plan_id)

    async def describe_research_plan(
        self, principal: rec.Principal, plan_id: str
    ) -> tuple[rec.ResearchPlanRecord, dict[str, rec.WorkloadRecord]]:
        async with _sh.read_view(self.repository) as tx:
            plan = self._visible_research_plan(principal, await tx.get_research_plan(plan_id), plan_id)
            workloads = {
                item.workload_id: wl
                for item in plan.submitted
                if item.workload_id is not None and (wl := await tx.get_workload(item.workload_id)) is not None
            }
        return plan, workloads

    async def propose_research_plan(
        self,
        principal: rec.Principal,
        *,
        title: str,
        org_id: str,
        project_id: str,
        jobs: tp.Sequence[object],
        budget: rec.ResearchBudget | tp.Mapping[str, tp.Any],
        goal: str = "",
        iterate: bool = False,
        provider_id: str | None = None,
        model: str | None = None,
    ) -> rec.ResearchPlanRecord:
        raw = locals()
        self.authorizer.require(principal, rec.Permission.SUBMIT, org_id=org_id, project_id=project_id)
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
            plan = self._visible_research_plan(principal, await tx.get_research_plan(plan_id), plan_id)
            if plan.subject != principal.subject:
                raise _sh.AuthorizationError("only the person who proposed a research plan may approve it")
            if plan.state != "proposed":
                raise _sh.ConflictError(f"research plan {plan_id} is already {plan.state}")
            for perm in (rec.Permission.SUBMIT, rec.Permission.OPERATE):
                self.authorizer.require(principal, perm, org_id=plan.org_id, project_id=plan.project_id)
            cred_grants = (
                tuple(credential_grants)
                if credential_grants is not None
                else tuple(g for g in principal.grants if g not in (durable or ()))
            )
            now = _sh.utcnow()
            approved = plan.model_copy(
                update={
                    "state": "approved",
                    "approved_at": now,
                    "approved_by": principal.subject,
                    "approval_grants": self._project_authority(
                        rec.Principal(subject=principal.subject, grants=cred_grants), plan.org_id, plan.project_id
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
        self, principal: rec.Principal, plan_id: str, *, reason: str = ""
    ) -> rec.ResearchPlanRecord:
        cleaned = " ".join(reason.split())[:2000]
        async with self.repository.transaction() as tx:
            plan = self._visible_research_plan(principal, await tx.get_research_plan(plan_id), plan_id)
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
    ) -> int:
        async with _sh.read_view(self.repository) as tx:
            plans = await tx.list_research_plans(states=rec.RESEARCH_PLAN_ACTIVE_STATES)
        for plan in plans:
            if still_leading is not None and not await still_leading():
                break
            moment = _rh.aware_utc(now or _sh.utcnow())
            try:
                if plan.state == "stopping":
                    await self._drive_research_stop(plan.id, moment)
                else:
                    await self._advance_research_plan(plan, moment, iterate, read_logs)
            except Exception:
                logger.exception("research plan %s step failed; it is retried on the next step", plan.id)
        return len(plans)

    async def _observe_research(
        self, plan: rec.ResearchPlanRecord, now: datetime
    ) -> dict[str, _rh.ObservedResearchWorkload]:
        async with _sh.read_view(self.repository) as tx:
            return {
                item.workload_id: _rh.ObservedResearchWorkload(
                    await tx.get_workload(item.workload_id),
                    sum(lease_chip_hours(lease, now) for lease in await tx.list_leases(workload_id=item.workload_id)),
                )
                for item in plan.submitted
                if item.workload_id is not None
            }

    async def _advance_research_plan(
        self,
        plan: rec.ResearchPlanRecord,
        now: datetime,
        iterate: ResearchIterator | None,
        read_logs: ResearchLogReader | None = None,
    ) -> None:
        principal = await self._research_principal(plan, now)
        started_at = plan.started_at or now
        notes = [_rh.research_note(now, "started", f"running as {plan.subject}")] if plan.state == "approved" else []
        submissions: list[rec.ResearchSubmission] = []
        observed = await self._observe_research(plan, now)
        waiting_losses: set[int] = set()
        if losses := await read_research_losses(plan, observed, read_logs, now, notes, waiting_losses):
            plan = plan.model_copy(
                update={
                    "submitted": tuple(
                        item.model_copy(update={"loss": losses[item.job_index]}) if item.job_index in losses else item
                        for item in plan.submitted
                    )
                }
            )
        chip_hours = max(plan.spent.chip_hours, sum(item.chip_hours for item in observed.values()))
        stop = _rh.research_budget_breach(plan, chip_hours, now, started_at)
        if stop is None and not all(
            self.authorizer.allows(principal, perm, org_id=plan.org_id, project_id=plan.project_id)
            for perm in (rec.Permission.SUBMIT, rec.Permission.OPERATE)
        ):
            stop = (
                "failed",
                f"{plan.subject} is no longer allowed to submit and operate in {plan.org_id}/{plan.project_id}",
            )
        if stop is None:
            stop = await self._submit_research_jobs(plan, principal, now, submissions, notes, observed)
        update: dict[str, tp.Any] = {"started_at": started_at, "state": "running"}
        if stop is not None:
            target, why = stop
            update.update(state="stopping", stop_target=target, stop_reason=why)
            notes.append(_rh.research_note(now, target, why))
        elif not waiting_losses:
            update.update(
                await self._research_round_outcome(plan, principal, now, submissions, observed, notes, iterate)
            )
        notes = _rh.fresh_research_notes(plan.notes, notes)
        if _rh.should_skip_research_commit(plan, update, submissions, notes, losses, chip_hours):
            return
        committed = await self._commit_research_step(plan, now, update, submissions, notes, chip_hours, losses)
        if committed is not None and committed.state == "stopping":
            await self._drive_research_stop(plan.id, now)

    async def _submit_research_jobs(
        self,
        plan: rec.ResearchPlanRecord,
        principal: rec.Principal,
        now: datetime,
        submissions: list[rec.ResearchSubmission],
        notes: list[rec.ResearchNote],
        observed: dict[str, _rh.ObservedResearchWorkload],
    ) -> tuple[str, str] | None:
        done = {item.job_index for item in plan.submitted}
        submitted = sum(1 for item in plan.submitted if item.workload_id is not None)
        for index, job in enumerate(plan.jobs):
            if index in done or job.round > plan.current_round:
                continue
            if submitted >= plan.budget.max_jobs:
                notes.append(
                    _rh.research_note(now, "budget", f"job {index} not submitted: max_jobs={plan.budget.max_jobs}")
                )
                break
            try:
                workload, replayed = await self.submit_workload(
                    principal,
                    org_id=plan.org_id,
                    project_id=plan.project_id,
                    spec=rec.WorkloadDefinition.model_validate(job.spec),
                    idempotency_key=f"research:{plan.id}:{index}",
                )
            except _sh.AuthorizationError as exc:
                return "failed", f"{plan.subject} may no longer submit this plan's jobs: {_rh.brief_error(exc)}"
            except _sh.UnavailableError as exc:
                notes.append(_rh.research_note(now, "retry", f"job {index} not submitted yet: {_rh.brief_error(exc)}"))
                break
            except (EyvanServiceError, ValueError) as exc:
                err = _rh.brief_error(exc)
                submissions.append(rec.ResearchSubmission(job_index=index, round=job.round, error=err, submitted_at=now))
                notes.append(_rh.research_note(now, "refused", f"job {index} {job.name!r} was refused: {err}"))
                continue
            submissions.append(
                rec.ResearchSubmission(job_index=index, round=job.round, workload_id=workload.id, submitted_at=now)
            )
            prior = observed.get(workload.id)
            observed[workload.id] = _rh.ObservedResearchWorkload(workload, prior.chip_hours if prior else 0.0)
            submitted += 1
            suffix = " (replayed)" if replayed else ""
            notes.append(_rh.research_note(now, "submitted", f"job {index} {job.name!r} -> {workload.id}{suffix}"))
        return None

    async def _research_round_outcome(
        self,
        plan: rec.ResearchPlanRecord,
        principal: rec.Principal,
        now: datetime,
        submissions: list[rec.ResearchSubmission],
        observed: dict[str, _rh.ObservedResearchWorkload],
        notes: list[rec.ResearchNote],
        iterate: ResearchIterator | None,
    ) -> dict[str, tp.Any]:
        by_index = {item.job_index: item for item in (*plan.submitted, *submissions)}
        if not _rh.current_round_complete(plan, by_index, observed):
            return {}
        finish: dict[str, tp.Any] = {"state": "finished", "finished_at": now}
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
        async with _sh.read_view(self.repository) as tx:
            summary = [
                _rh.build_research_summary_row(
                    idx,
                    job,
                    item := by_index.get(idx),
                    observed.get(wid) if (wid := item.workload_id if item else None) else None,
                    await tx.list_progress_reports(wid) if wid else (),
                )
                for idx, job in enumerate(plan.jobs)
            ]
        try:
            outcome = await iterate(plan, principal, summary)
        except Exception as exc:
            errors = plan.iteration_errors + 1
            text = f"the iteration model failed ({type(exc).__name__}: {str(exc)[:300]})"
            if errors >= MAX_RESEARCH_ITERATION_ERRORS:
                notes.append(_rh.research_note(now, "finished", f"{text}; giving up after {errors} attempts"))
                return {**finish, "iteration_errors": errors}
            notes.append(_rh.research_note(now, "iteration_error", f"{text}; retrying on the next step"))
            return {"iteration_errors": errors}
        return _rh.evaluate_iteration_outcome(plan, outcome, now, round_num, room, notes)

    async def _commit_research_step(
        self,
        seen: rec.ResearchPlanRecord,
        now: datetime,
        update: dict[str, tp.Any],
        submissions: list[rec.ResearchSubmission],
        notes: list[rec.ResearchNote],
        chip_hours: float,
        losses: tp.Mapping[int, rec.ResearchLoss] | None = None,
    ) -> rec.ResearchPlanRecord | None:
        planned = update.pop("_round_planned", 0)
        async with self.repository.transaction() as tx:
            if (current := await tx.get_research_plan(seen.id)) is None:
                return None
            updated, raced, new_ids = _rh.merge_research_step(
                current, seen, now, update, submissions, notes, chip_hours, losses
            )
            await tx.put_research_plan(updated)
            for event in _rh.build_research_step_events(current, updated, new_ids, planned, raced):
                await tx.append_event(event)
        if raced and updated.state in rec.RESEARCH_PLAN_TERMINAL_STATES and new_ids:
            async with _sh.read_view(self.repository) as tx:
                late = {wid: await tx.get_workload(wid) for wid in new_ids}
            late_notes, retry, stuck = await self._cancel_research_workloads(
                updated, await self._research_principal(updated, now), late, now
            )
            for note in late_notes:
                logger.warning("research plan %s: %s", updated.id, note.text)
            if retry or stuck:
                async with self.repository.transaction() as tx:
                    current = await tx.get_research_plan(updated.id)
                    if current is not None and current.state in rec.RESEARCH_PLAN_TERMINAL_STATES:
                        reopened = current.model_copy(
                            update={
                                "state": "stopping",
                                "stop_target": current.state,
                                "finished_at": None,
                                "notes": (*current.notes, *_rh.fresh_research_notes(current.notes, late_notes))[
                                    -rec.MAX_RESEARCH_NOTES :
                                ],
                                "updated_at": now,
                            }
                        )
                        await _save_plan_event(
                            tx, updated.subject, reopened, "research_plan.stopping", previous=current.state
                        )
                        updated = reopened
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
            if wl is None or wl.state in _sh.TERMINAL_WORKLOAD_STATES or wl.state is rec.WorkloadState.CANCELLING:
                continue
            for pos, actor in enumerate(actors):
                try:
                    await self.cancel_workload(actor, wid, idempotency_key=f"research-stop:{plan.id}:{wid}")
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
                    notes.append(_rh.research_note(now, "cancelled", f"cancelled {wid}{by}"))
                    break
        return notes, retry, stuck

    async def _drive_research_stop(
        self, plan_id: str, now: datetime, *, actor: rec.Principal | None = None
    ) -> rec.ResearchPlanRecord | None:
        async with _sh.read_view(self.repository) as tx:
            plan = await tx.get_research_plan(plan_id)
            if plan is None or plan.state != "stopping":
                return plan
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
            if not fresh and (retry or stuck):
                return current
            fields: dict[str, tp.Any] = {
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
