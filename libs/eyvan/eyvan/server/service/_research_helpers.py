# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure, non-transactional helpers for budgeted research plans."""

from __future__ import annotations

import json
import secrets
import typing as tp
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from pydantic import ValidationError

from eyvan import records as rec
from eyvan.server.service._control_plane.shared import build_audit_event
from eyvan.server.service.errors import InputError
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES

_NOTE_DEDUPE_WINDOW = 20


@dataclass(frozen=True, slots=True)
class ObservedResearchWorkload:
    workload: rec.WorkloadRecord | None
    chip_hours: float


def aware_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def research_note(now: datetime, kind: str, text: str) -> rec.ResearchNote:
    return rec.ResearchNote(t=now, kind=kind, text=text[: rec.MAX_RESEARCH_NOTE_CHARS])


def fresh_research_notes(
    existing: tp.Sequence[rec.ResearchNote], notes: tp.Sequence[rec.ResearchNote]
) -> list[rec.ResearchNote]:
    recent = {(item.kind, item.text) for item in existing[-_NOTE_DEDUPE_WINDOW:]}
    fresh: list[rec.ResearchNote] = []
    for item in notes:
        if (key := (item.kind, item.text)) not in recent:
            recent.add(key)
            fresh.append(item)
    return fresh


def brief_error(exc: BaseException) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'value'}: {err['msg']}"
            for err in exc.errors(include_input=False, include_url=False)[:3]
        )[:500]
    return str(exc)[:500]


def research_plan_event(
    actor: str,
    plan: rec.ResearchPlanRecord,
    action: str,
    payload: dict[str, tp.Any] | None = None,
    *,
    previous: str | None,
) -> rec.AuditEvent:
    return build_audit_event(
        actor=actor,
        org_id=plan.org_id,
        project_id=plan.project_id,
        entity_type="research_plan",
        entity_id=plan.id,
        action=action,
        previous_state=previous,
        new_state=plan.state,
        payload=payload or {},
    )


def research_job(raw: object, *, round_index: int) -> rec.ResearchJob:
    if not isinstance(raw, dict):
        raise InputError("each research job must be an object with a name and a spec")
    if not isinstance(spec := raw.get("spec"), dict):
        raise InputError("each research job needs a spec object")
    label = raw.get("name") or spec.get("name")
    try:
        defn = rec.WorkloadDefinition.model_validate(spec)
    except ValueError as exc:
        raise InputError(f"research job {label!r} has an invalid workload spec: {brief_error(exc)}") from None
    if defn.can_submit_children:
        raise InputError(
            f"research job {label!r} may not submit child workloads: their usage would escape the plan's budget"
        )
    if "research_dataset" in defn.backend_options:
        try:
            rec.ResearchDataset.model_validate(defn.backend_options["research_dataset"])
        except ValidationError:
            raise InputError("research dataset needs a variant, a pinned revision and an optional split") from None
    try:
        return rec.ResearchJob(name=str(raw.get("name") or defn.name).strip()[:200], spec=spec, round=round_index)
    except ValueError as exc:
        raise InputError(f"invalid research job {label!r}: {brief_error(exc)}") from None


def lease_chip_hours(lease: rec.LeaseRecord, now: datetime) -> float:
    gang = lease.resources
    chips = float((gang.per_replica.tpu + gang.per_replica.gpu) * gang.replicas)
    start = aware_utc(lease.created_at)
    if lease.settled_at is not None:
        held = max((aware_utc(lease.settled_at) - start).total_seconds(), 0.0) / 3_600
        return max(float(sum(lease.accelerator_hours_settled.values())), held * chips)
    end = now if lease.state in ACTIVE_LEASE_STATES else aware_utc(lease.updated_at)
    return max((end - start).total_seconds(), 0.0) / 3_600 * chips


def research_budget_breach(
    plan: rec.ResearchPlanRecord, chip_hours: float, now: datetime, started_at: datetime
) -> tuple[str, str] | None:
    if chip_hours >= plan.budget.max_chip_hours:
        return (
            "over_budget",
            f"chip-hour budget reached: {chip_hours:.3f} of {plan.budget.max_chip_hours:g} chip-hours",
        )
    if now >= aware_utc(started_at) + timedelta(seconds=plan.budget.max_wall_seconds):
        return "over_budget", f"wall-clock budget of {plan.budget.max_wall_seconds}s reached"
    return None


def build_proposed_research_plan(raw: tp.Mapping[str, tp.Any], subject: str, now: datetime) -> rec.ResearchPlanRecord:
    budget = raw["budget"]
    jobs = raw["jobs"]
    try:
        limits = budget if isinstance(budget, rec.ResearchBudget) else rec.ResearchBudget.model_validate(dict(budget))
    except ValueError as exc:
        raise InputError(f"invalid research budget: {brief_error(exc)}") from None
    if not jobs:
        raise InputError("a research plan needs at least one job")
    if len(jobs) > limits.max_jobs:
        raise InputError(f"the plan lists {len(jobs)} jobs but its budget allows max_jobs={limits.max_jobs}")
    planned = tuple(research_job(item, round_index=0) for item in jobs)
    try:
        return rec.ResearchPlanRecord(
            id=f"rp_{secrets.token_hex(8)}",
            subject=subject,
            org_id=raw["org_id"],
            project_id=raw["project_id"],
            title=" ".join(raw["title"].split())[:200],
            goal=raw["goal"].strip(),
            jobs=planned,
            budget=limits,
            objective=raw.get("objective"),
            iterate=raw["iterate"],
            provider_id=raw["provider_id"],
            provider_updated_at=raw.get("provider_updated_at"),
            model=raw["model"],
            notes=(research_note(now, "proposed", f"{subject} proposed {len(planned)} job(s)"),),
            created_at=now,
            updated_at=now,
        )
    except ValueError as exc:
        raise InputError(f"invalid research plan: {brief_error(exc)}") from None


def build_research_summary_row(
    index: int,
    job: rec.ResearchJob,
    item: rec.ResearchSubmission | None,
    seen: ObservedResearchWorkload | None,
    reports: tp.Sequence[rec.UserProgressReport],
) -> dict[str, tp.Any]:
    row: dict[str, tp.Any] = {"index": index, "name": job.name, "round": job.round, "spec": job.spec}
    if item is None:
        return {**row, "state": "not_submitted"}
    if item.workload_id is None:
        return {**row, "state": "refused", "error": item.error}
    wl = seen.workload if seen is not None else None
    row.update(
        workload_id=item.workload_id,
        state=wl.state.value if wl is not None else "unknown",
        failure_reason=wl.failure_reason if wl is not None else None,
        attempts=wl.attempt if wl is not None else None,
        chip_hours=round(seen.chip_hours, 4) if seen is not None else None,
    )
    if item.loss is not None:
        row["loss"] = {"final": item.loss.final, "last_step": item.loss.last_step, "total_steps": item.loss.total_steps}
    if reports:
        latest = max(reports, key=lambda r: (r.reported_at, -r.rank))
        row["progress"] = {
            "step": latest.step,
            "total": latest.total,
            "message": latest.message,
            "metrics": dict(list(latest.metrics.items())[:32]),
        }
    return row


def current_round_complete(
    plan: rec.ResearchPlanRecord,
    by_index: tp.Mapping[int, rec.ResearchSubmission],
    observed: tp.Mapping[str, ObservedResearchWorkload],
) -> bool:
    for idx, job in enumerate(plan.jobs):
        if job.round != plan.current_round:
            continue
        if (item := by_index.get(idx)) is None:
            return False
        if item.workload_id is not None:
            seen = observed.get(item.workload_id)
            if seen is None or seen.workload is None or seen.workload.state not in TERMINAL_WORKLOAD_STATES:
                return False
    return True


def _hyperparameters(spec: rec.JsonDocument) -> rec.JsonDocument:
    options = spec.get("backend_options")
    params = options.get("hyperparameters") if isinstance(options, dict) else None
    return params if isinstance(params, dict) else {}


def iteration_parameters(spec: rec.JsonDocument) -> dict[str, int | float]:
    """Only existing numeric fields at backend_options.hyperparameters are tunable."""
    result: dict[str, int | float] = {}
    for key, value in _hyperparameters(spec).items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if (
            (key == "learning_rate" and 0 < value <= 1)
            or (key == "weight_decay" and 0 <= value <= 1)
            or (key == "dropout" and 0 <= value < 1)
            or (key == "seed" and isinstance(value, int) and 0 <= value < 2**32)
        ):
            result[key] = value
    return result


def iteration_variant(plan: rec.ResearchPlanRecord, item: rec.JsonDocument) -> rec.JsonDocument:
    """Resolve a provider's opaque candidate index locally. Never interpolate into strings."""
    index, name, changes = item.get("base_index"), item.get("name"), item.get("hyperparameters", {})
    if (
        item.keys() - {"base_index", "name", "hyperparameters"}
        or type(index) is not int
        or not 0 <= index < len(plan.jobs)
        or plan.jobs[index].round != 0
        or not isinstance(name, str)
        or not name.strip()
        or not isinstance(changes, dict)
    ):
        raise InputError("expected a round-zero base_index, name and optional numeric hyperparameters")
    spec = deepcopy(plan.jobs[index].spec)
    if not changes.keys() <= iteration_parameters(spec).keys():
        raise InputError("only listed hyperparameters may change")
    spec["name"] = name
    _hyperparameters(spec).update(changes)
    if not changes.keys() <= iteration_parameters(spec).keys():
        raise InputError("invalid hyperparameter value")
    return {"name": name, "spec": spec}


def iteration_scope(spec: rec.JsonDocument) -> str:
    """Local-only comparison key: bind every other field to the *same* original job.

    Compare raw JSON types (True is not 1), including every nested backend option.
    Retain the tunable key set so fields cannot be added, removed or retyped.
    """
    fixed = deepcopy(spec)
    fixed.pop("name", None)
    keys = sorted(iteration_parameters(spec))
    params = _hyperparameters(fixed)
    for key in keys:
        del params[key]
    return json.dumps([keys, fixed], sort_keys=True, separators=(",", ":"), allow_nan=False)


def evaluate_iteration_outcome(
    plan: rec.ResearchPlanRecord,
    outcome: dict[str, tp.Any] | None,
    now: datetime,
    round_number: int,
    room: int,
    notes: list[rec.ResearchNote],
) -> dict[str, tp.Any]:
    finish: dict[str, tp.Any] = {"state": "finished", "finished_at": now}
    if outcome is None or "unavailable" in outcome:
        why = (outcome or {}).get("unavailable") or "no assistant provider is available"
        notes.append(research_note(now, "finished", f"cannot iterate ({why}); finished after round {round_number}"))
        return finish
    if "finish" in outcome:
        notes.append(research_note(now, "finished", f"the iteration model finished: {str(outcome['finish'])[:1500]}"))
        return finish
    approved = {iteration_scope(job.spec) for job in plan.jobs if job.round == 0}
    proposed = outcome.get("jobs")
    accepted: list[rec.ResearchJob] = []
    dropped = 0
    for raw in proposed if isinstance(proposed, list) else []:
        if len(accepted) >= room:
            dropped += 1
            continue
        try:
            if not isinstance(raw, dict) or raw.keys() - {"name", "spec"}:
                raise InputError("a proposed job may contain only a name and a workload spec")
            job = research_job(raw, round_index=round_number)
            if iteration_scope(job.spec) not in approved:
                raise InputError(
                    "job changes the approved workload or mounts secrets outside that candidate; "
                    "only names and approved numeric hyperparameters may change"
                )
            accepted.append(job)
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
    plan: rec.ResearchPlanRecord,
    update: tp.Mapping[str, tp.Any],
    submissions: tp.Sequence[rec.ResearchSubmission],
    notes: tp.Sequence[rec.ResearchNote],
    losses: tp.Mapping[int, rec.ResearchLoss],
    chip_hours: float,
) -> bool:
    return (
        not submissions
        and not notes
        and not losses
        and set(update) == {"started_at", "state"}
        and update["state"] == plan.state
        and chip_hours - plan.spent.chip_hours < plan.budget.max_chip_hours * 0.01
    )


def merge_research_step(
    current: rec.ResearchPlanRecord,
    seen: rec.ResearchPlanRecord,
    now: datetime,
    update: tp.Mapping[str, tp.Any],
    submissions: tp.Sequence[rec.ResearchSubmission],
    notes: tp.Sequence[rec.ResearchNote],
    chip_hours: float,
    losses: tp.Mapping[int, rec.ResearchLoss] | None = None,
) -> tuple[rec.ResearchPlanRecord, bool, list[str]]:
    raced = current.state != seen.state or current.updated_at != seen.updated_at
    known = {item.job_index for item in current.submitted}
    stored = tuple(
        item.model_copy(update={"loss": losses[item.job_index]})
        if losses
        and item.workload_id is not None
        and item.job_index in losses
        and (item.loss is None or (item.loss.final is None and losses[item.job_index].final is not None))
        else item
        for item in current.submitted
    )
    submitted = (*stored, *(item for item in submissions if item.job_index not in known))
    fields: dict[str, tp.Any] = {
        "submitted": submitted,
        "notes": (*current.notes, *fresh_research_notes(current.notes, notes))[-rec.MAX_RESEARCH_NOTES :],
        "updated_at": now,
        **(dict(update) if not raced else {}),
    }
    fields["spent"] = rec.ResearchSpend(
        chip_hours=max(current.spent.chip_hours, chip_hours),
        jobs_submitted=sum(1 for item in submitted if item.workload_id is not None),
        rounds=fields.get("current_round", current.current_round) + 1,
    )
    updated = rec.ResearchPlanRecord.model_validate(current.model_copy(update=fields).model_dump())
    return updated, raced, [item.workload_id for item in submissions if item.workload_id is not None]


def build_research_step_events(
    current: rec.ResearchPlanRecord,
    updated: rec.ResearchPlanRecord,
    new_ids: tp.Sequence[str],
    planned: int,
    raced: bool,
) -> list[rec.AuditEvent]:
    specs: list[tuple[str, dict[str, tp.Any]]] = []
    if new_ids:
        specs.append(("research_plan.submitted", {"workload_ids": list(new_ids)}))
    if planned and not raced:
        specs.append(("research_plan.round_planned", {"round": updated.current_round, "jobs": planned}))
    if updated.state != current.state:
        action = "started" if updated.state == "running" else updated.state
        specs.append((f"research_plan.{action}", {"reason": updated.stop_reason} if updated.stop_reason else {}))
    return [research_plan_event(updated.subject, updated, act, pay, previous=current.state) for act, pay in specs]
