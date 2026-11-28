# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure, non-transactional helpers for budgeted research plans.

Kept beside :mod:`eyvan.server.service._control_plane.research` so the
transactional mixin stays bounded and reviewable without introducing cross-mixin
dependencies. Every function here is transport-free and performs no repository
mutations.
"""

from __future__ import annotations

import secrets
import typing as tp
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from pydantic import ValidationError

from eyvan.records import (
    MAX_RESEARCH_NOTE_CHARS,
    MAX_RESEARCH_NOTES,
    AuditEvent,
    LeaseRecord,
    ResearchBudget,
    ResearchJob,
    ResearchLoss,
    ResearchNote,
    ResearchPlanRecord,
    ResearchSpend,
    ResearchSubmission,
    UserProgressReport,
    WorkloadDefinition,
    WorkloadRecord,
)
from eyvan.server.service.errors import InputError
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES

#: How far back a repeated note is recognised and not written again.
_NOTE_DEDUPE_WINDOW = 20


@dataclass(frozen=True)
class ObservedResearchWorkload:
    """Latest observed state and conservative chip-hour spend of one submitted workload."""

    workload: WorkloadRecord | None
    chip_hours: float


def aware_utc(moment: datetime) -> datetime:
    """Attach UTC when a datetime is naive; return aware datetimes unchanged."""

    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def read_view(repository: tp.Any) -> tp.AsyncContextManager[tp.Any]:
    """A read that never queues behind a commit: the committed snapshot where the store offers one."""

    snapshot = getattr(repository, "snapshot", None)
    return tp.cast(tp.AsyncContextManager[tp.Any], snapshot() if snapshot is not None else repository.transaction())


def research_note(now: datetime, kind: str, text: str) -> ResearchNote:
    """Create one bounded research-plan audit note."""

    return ResearchNote(t=now, kind=kind, text=text[:MAX_RESEARCH_NOTE_CHARS])


def fresh_research_notes(existing: tp.Sequence[ResearchNote], notes: tp.Sequence[ResearchNote]) -> list[ResearchNote]:
    """Drop notes that repeat a recent one (same kind and text).

    A step that keeps retrying (a deferred cancel, an unavailable store) would
    otherwise add the same line every tick, rewrite the whole local document
    each time and push the plan's real history out of its bounded note window.
    """

    recent = {(item.kind, item.text) for item in existing[-_NOTE_DEDUPE_WINDOW:]}
    fresh: list[ResearchNote] = []
    for item in notes:
        if (item.kind, item.text) not in recent:
            recent.add((item.kind, item.text))
            fresh.append(item)
    return fresh


def brief_error(exc: BaseException) -> str:
    """A short, input-free description of a validation or service error."""

    if isinstance(exc, ValidationError):
        parts = [
            f"{'.'.join(str(part) for part in error['loc']) or 'value'}: {error['msg']}"
            for error in exc.errors(include_input=False, include_url=False)[:3]
        ]
        return "; ".join(parts)[:500]
    return str(exc)[:500]


def research_plan_event(
    actor: str,
    plan: ResearchPlanRecord,
    action: str,
    payload: dict[str, tp.Any] | None = None,
    *,
    previous: str | None,
) -> AuditEvent:
    """Construct one audit event for a research plan state or lifecycle change."""

    return AuditEvent(
        id=f"evt_{uuid.uuid4().hex}",
        actor=actor,
        entity_type="research_plan",
        entity_id=plan.id,
        action=action,
        org_id=plan.org_id,
        project_id=plan.project_id,
        previous_state=previous,
        new_state=plan.state,
        payload=payload or {},
    )


def research_job(
    raw: object,
    *,
    round_index: int,
    allowed_secret_mounts: tp.Mapping[str, str] | None = None,
) -> ResearchJob:
    """Validate one ``{name, spec}`` whose spec is a workload the submit route accepts.

    A research job may not submit children: their leases would sit outside the
    plan's chip-hour accounting, so the budget could never stop them. When
    ``allowed_secret_mounts`` is given (a later, model-planned round), the job
    may only mount secrets the human-approved round already mounted.
    """

    if not isinstance(raw, dict):
        raise InputError("each research job must be an object with a name and a spec")
    spec = raw.get("spec")
    if not isinstance(spec, dict):
        raise InputError("each research job needs a spec object")
    label = raw.get("name") or spec.get("name")
    try:
        definition = WorkloadDefinition.model_validate(spec)
    except ValueError as exc:
        raise InputError(f"research job {label!r} has an invalid workload spec: {brief_error(exc)}") from None
    if definition.can_submit_children:
        raise InputError(
            f"research job {label!r} may not submit child workloads: their usage would escape the plan's budget"
        )
    if allowed_secret_mounts is not None:
        extra = {
            name: reference
            for name, reference in definition.secret_mounts.items()
            if allowed_secret_mounts.get(name) != reference
        }
        if extra:
            raise InputError(
                f"research job {label!r} mounts secrets the approved plan did not ({', '.join(sorted(extra))}); "
                "a later round may only reuse the approved round's secret mounts"
            )
    try:
        return ResearchJob(name=str(raw.get("name") or definition.name).strip()[:200], spec=spec, round=round_index)
    except ValueError as exc:
        raise InputError(f"invalid research job {label!r}: {brief_error(exc)}") from None


def lease_chip_hours(lease: LeaseRecord, now: datetime) -> float:
    """Chip-hours one lease used, never less than any figure the plane recorded for it.

    Chips are the gang's GPUs plus TPUs. A settled lease counts the larger of
    its settled accelerator hours and its whole held time (queue included)
    times its chips. An open lease counts everything from creation to ``now``:
    reserved capacity is spent capacity, and an estimate that waits for
    settlement would let a running plan overshoot its budget.
    """

    gang = lease.resources
    chips = float((gang.per_replica.tpu + gang.per_replica.gpu) * gang.replicas)
    start = aware_utc(lease.created_at)
    if lease.settled_at is not None:
        held = max((aware_utc(lease.settled_at) - start).total_seconds(), 0.0) / 3_600
        return max(float(sum(lease.accelerator_hours_settled.values())), held * chips)
    end = now if lease.state in ACTIVE_LEASE_STATES else aware_utc(lease.updated_at)
    return max((end - start).total_seconds(), 0.0) / 3_600 * chips


def research_budget_breach(
    plan: ResearchPlanRecord, chip_hours: float, now: datetime, started_at: datetime
) -> tuple[str, str] | None:
    """Return ``(stop_target, reason)`` if the plan has reached its chip-hour or wall-clock budget."""

    if chip_hours >= plan.budget.max_chip_hours:
        return (
            "over_budget",
            f"chip-hour budget reached: {chip_hours:.3f} of {plan.budget.max_chip_hours:g} chip-hours",
        )
    if now >= aware_utc(started_at) + timedelta(seconds=plan.budget.max_wall_seconds):
        return "over_budget", f"wall-clock budget of {plan.budget.max_wall_seconds}s reached"
    return None


def build_proposed_research_plan(
    *,
    subject: str,
    org_id: str,
    project_id: str,
    title: str,
    goal: str,
    jobs: tp.Sequence[object],
    budget: ResearchBudget | tp.Mapping[str, tp.Any],
    iterate: bool,
    provider_id: str | None,
    model: str | None,
    now: datetime,
) -> ResearchPlanRecord:
    """Validate budget and round-0 job specs and construct a new proposed plan record."""

    try:
        limits = budget if isinstance(budget, ResearchBudget) else ResearchBudget.model_validate(dict(budget))
    except ValueError as exc:
        raise InputError(f"invalid research budget: {brief_error(exc)}") from None
    if not jobs:
        raise InputError("a research plan needs at least one job")
    if len(jobs) > limits.max_jobs:
        raise InputError(f"the plan lists {len(jobs)} jobs but its budget allows max_jobs={limits.max_jobs}")
    planned = tuple(research_job(item, round_index=0) for item in jobs)
    try:
        return ResearchPlanRecord(
            id=f"rp_{secrets.token_hex(8)}",
            subject=subject,
            org_id=org_id,
            project_id=project_id,
            title=" ".join(title.split())[:200],
            goal=goal.strip(),
            jobs=planned,
            budget=limits,
            iterate=iterate,
            provider_id=provider_id,
            model=model,
            notes=(research_note(now, "proposed", f"{subject} proposed {len(planned)} job(s)"),),
            created_at=now,
            updated_at=now,
        )
    except ValueError as exc:
        raise InputError(f"invalid research plan: {brief_error(exc)}") from None


def build_research_summary_row(
    index: int,
    job: ResearchJob,
    item: ResearchSubmission | None,
    seen: ObservedResearchWorkload | None,
    reports: tp.Sequence[UserProgressReport],
) -> dict[str, tp.Any]:
    """Shape one compact per-job summary row for the iteration model."""

    row: dict[str, tp.Any] = {"index": index, "name": job.name, "round": job.round, "spec": job.spec}
    if item is None:
        row["state"] = "not_submitted"
        return row
    if item.workload_id is None:
        row.update(state="refused", error=item.error)
        return row
    workload = seen.workload if seen is not None else None
    row.update(
        workload_id=item.workload_id,
        state=workload.state.value if workload is not None else "unknown",
        failure_reason=workload.failure_reason if workload is not None else None,
        attempts=workload.attempt if workload is not None else None,
        chip_hours=round(seen.chip_hours, 4) if seen is not None else None,
    )
    if item.loss is not None:
        row["loss"] = {
            "final": item.loss.final,
            "last_step": item.loss.last_step,
            "total_steps": item.loss.total_steps,
        }
    if reports:
        latest = max(reports, key=lambda report: (report.reported_at, -report.rank))
        row["progress"] = {
            "step": latest.step,
            "total": latest.total,
            "message": latest.message,
            "metrics": dict(list(latest.metrics.items())[:32]),
        }
    return row


def current_round_complete(
    plan: ResearchPlanRecord,
    by_index: tp.Mapping[int, ResearchSubmission],
    observed: tp.Mapping[str, ObservedResearchWorkload],
) -> bool:
    """Return whether every job in ``plan.current_round`` has been submitted and reached a final state."""

    for index, job in enumerate(plan.jobs):
        if job.round != plan.current_round:
            continue
        item = by_index.get(index)
        if item is None:
            return False
        if item.workload_id is not None:
            seen = observed.get(item.workload_id)
            if seen is None or seen.workload is None or seen.workload.state not in TERMINAL_WORKLOAD_STATES:
                return False
    return True


def approved_round_secret_mounts(plan: ResearchPlanRecord) -> dict[str, str]:
    """Collect the secret mounts approved by the human in round 0."""

    approved_mounts: dict[str, str] = {}
    for job in plan.jobs:
        if job.round == 0:
            try:
                approved_mounts.update(WorkloadDefinition.model_validate(job.spec).secret_mounts)
            except ValueError:
                continue  # a stored spec that no longer validates approves nothing
    return approved_mounts


def evaluate_iteration_outcome(
    plan: ResearchPlanRecord,
    outcome: dict[str, tp.Any] | None,
    *,
    now: datetime,
    round_number: int,
    room: int,
    approved_mounts: tp.Mapping[str, str],
    notes: list[ResearchNote],
) -> dict[str, tp.Any]:
    """Validate an iteration callback outcome and return the resulting plan field updates."""

    finish: dict[str, tp.Any] = {"state": "finished", "finished_at": now}
    if outcome is None or "unavailable" in outcome:
        why = (outcome or {}).get("unavailable") or "no assistant provider is available"
        notes.append(research_note(now, "finished", f"cannot iterate ({why}); finished after round {round_number}"))
        return finish
    if "finish" in outcome:
        notes.append(research_note(now, "finished", f"the iteration model finished: {str(outcome['finish'])[:1500]}"))
        return finish
    proposed = outcome.get("jobs")
    accepted: list[ResearchJob] = []
    dropped = 0
    for raw in proposed if isinstance(proposed, list) else []:
        if len(accepted) >= room:
            dropped += 1
            continue
        try:
            accepted.append(research_job(raw, round_index=round_number, allowed_secret_mounts=approved_mounts))
        except InputError as exc:
            notes.append(research_note(now, "rejected", f"proposed job rejected: {exc}"))
    if dropped:
        notes.append(
            research_note(now, "budget", f"dropped {dropped} proposed job(s) beyond max_jobs={plan.budget.max_jobs}")
        )
    if not accepted:
        notes.append(research_note(now, "finished", "the iteration model proposed no valid jobs; finished"))
        return finish
    rationale = str(outcome.get("rationale") or "").strip()
    names = ", ".join(job.name for job in accepted)
    notes.append(
        research_note(now, "round", f"round {round_number + 1} planned ({len(accepted)} job(s): {names}). {rationale}")
    )
    return {
        "jobs": (*plan.jobs, *accepted),
        "current_round": round_number,
        "iteration_errors": 0,
        "_round_planned": len(accepted),
    }


def should_skip_research_commit(
    plan: ResearchPlanRecord,
    update: tp.Mapping[str, tp.Any],
    submissions: tp.Sequence[ResearchSubmission],
    notes: tp.Sequence[ResearchNote],
    losses: tp.Mapping[int, ResearchLoss],
    chip_hours: float,
) -> bool:
    """Return whether a step produced no reader-visible change worth rewriting the document for."""

    return (
        not submissions
        and not notes
        and not losses
        and set(update) == {"started_at", "state"}
        and update["state"] == plan.state
        and chip_hours - plan.spent.chip_hours < plan.budget.max_chip_hours * 0.01
    )


def merge_research_step(
    current: ResearchPlanRecord,
    seen: ResearchPlanRecord,
    *,
    now: datetime,
    update: tp.Mapping[str, tp.Any],
    submissions: tp.Sequence[ResearchSubmission],
    notes: tp.Sequence[ResearchNote],
    chip_hours: float,
    losses: tp.Mapping[int, ResearchLoss] | None = None,
) -> tuple[ResearchPlanRecord, bool, list[str]]:
    """Compare-and-set merge one step's changes onto ``current`` without losing submissions or concurrent stops."""

    # Compare-and-set on the last write, not only the state: a second replica
    # (or a stop) that wrote meanwhile wins the lifecycle fields, so two steps
    # can never both plan a round over each other.
    raced = current.state != seen.state or current.updated_at != seen.updated_at
    known = {item.job_index for item in current.submitted}
    stored = tuple(
        item.model_copy(update={"loss": losses[item.job_index]})
        if losses and item.loss is None and item.workload_id is not None and item.job_index in losses
        else item
        for item in current.submitted
    )
    submitted = (*stored, *(item for item in submissions if item.job_index not in known))
    fields: dict[str, tp.Any] = {
        "submitted": submitted,
        "notes": (*current.notes, *fresh_research_notes(current.notes, notes))[-MAX_RESEARCH_NOTES:],
        "updated_at": now,
    }
    if not raced:
        fields.update(update)
    fields["spent"] = ResearchSpend(
        chip_hours=max(current.spent.chip_hours, chip_hours),
        jobs_submitted=sum(1 for item in submitted if item.workload_id is not None),
        rounds=fields.get("current_round", current.current_round) + 1,
    )
    updated = ResearchPlanRecord.model_validate(current.model_copy(update=fields).model_dump())
    new_ids = [item.workload_id for item in submissions if item.workload_id is not None]
    return updated, raced, new_ids


def build_research_step_events(
    current: ResearchPlanRecord,
    updated: ResearchPlanRecord,
    *,
    new_ids: tp.Sequence[str],
    planned: int,
    raced: bool,
) -> list[AuditEvent]:
    """Build the audit events emitted when one research step commits."""

    events: list[AuditEvent] = []
    if new_ids:
        events.append(
            research_plan_event(
                updated.subject,
                updated,
                "research_plan.submitted",
                {"workload_ids": list(new_ids)},
                previous=current.state,
            )
        )
    if planned and not raced:
        events.append(
            research_plan_event(
                updated.subject,
                updated,
                "research_plan.round_planned",
                {"round": updated.current_round, "jobs": planned},
                previous=current.state,
            )
        )
    if updated.state != current.state:
        action = {"running": "started"}.get(updated.state, updated.state)
        events.append(
            research_plan_event(
                updated.subject,
                updated,
                f"research_plan.{action}",
                {"reason": updated.stop_reason} if updated.stop_reason else {},
                previous=current.state,
            )
        )
    return events


__all__ = (
    "ObservedResearchWorkload",
    "approved_round_secret_mounts",
    "aware_utc",
    "brief_error",
    "build_proposed_research_plan",
    "build_research_step_events",
    "build_research_summary_row",
    "current_round_complete",
    "evaluate_iteration_outcome",
    "fresh_research_notes",
    "lease_chip_hours",
    "merge_research_step",
    "read_view",
    "research_budget_breach",
    "research_job",
    "research_note",
    "research_plan_event",
    "should_skip_research_commit",
)
