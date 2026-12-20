# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Deterministic research decisions over the existing workload and plan records."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime

from eyvan import records as rec
from eyvan.domain import costing
from eyvan.server.service._research_helpers import ObservedResearchWorkload
from eyvan.server.service.research_losses import incomplete_objective_loss, within_loss_grace, without_stale_evidence


def _successful_trials(
    plan: rec.ResearchPlanRecord,
    submissions: Mapping[int, rec.ResearchSubmission],
    observed: Mapping[str, ObservedResearchWorkload],
) -> Iterator[tuple[int, rec.ResearchSubmission, rec.WorkloadRecord]]:
    for index, item in submissions.items():
        if item.round != plan.current_round or not item.workload_id:
            continue
        seen = observed.get(item.workload_id)
        workload = seen.workload if seen else None
        if workload is not None and workload.state is rec.WorkloadState.SUCCEEDED:
            yield index, item, workload


def round_scores(
    plan: rec.ResearchPlanRecord,
    submissions: Mapping[int, rec.ResearchSubmission],
    observed: Mapping[str, ObservedResearchWorkload],
    reports: Mapping[str, Sequence[rec.UserProgressReport]],
) -> tuple[rec.ResearchScore, ...]:
    """Freeze a successful trial once; never promote an older attempt or a failed run."""
    plan = without_stale_evidence(plan, {wid: seen.workload for wid, seen in observed.items()})
    scores = {score.job_index: score for score in plan.scores if math.isfinite(score.value)}
    metric = plan.objective.metric if plan.objective else "loss"
    for index, item, workload in _successful_trials(plan, submissions, observed):
        if index in scores:
            continue
        if (
            metric == "loss"
            and item.loss is not None
            and item.loss.attempt == workload.attempt
            and not incomplete_objective_loss(plan, item.loss)
            and item.loss.final is not None
            and math.isfinite(item.loss.final)
        ):
            scores[index] = rec.ResearchScore(
                job_index=index,
                value=item.loss.final,
                attempt=workload.attempt,
                step=item.loss.last_step,
                source="training_log",
            )
            continue
        current = (
            r
            for r in reports.get(workload.id, ())
            if r.attempt == workload.attempt and metric in r.metrics and math.isfinite(r.metrics[metric])
        )
        report = max(current, key=lambda r: (r.reported_at, -r.rank), default=None)
        if report is not None:
            scores[index] = rec.ResearchScore(
                job_index=index,
                value=report.metrics[metric],
                attempt=report.attempt,
                rank=report.rank,
                step=report.step,
                source="progress_report",
            )
    return tuple(scores.values())


def waiting_for_scores(
    plan: rec.ResearchPlanRecord,
    submissions: Mapping[int, rec.ResearchSubmission],
    observed: Mapping[str, ObservedResearchWorkload],
    scores: tuple[rec.ResearchScore, ...],
    now: datetime,
) -> bool:
    """Give each successful trial its own bounded window for a missing explicit objective."""
    if plan.objective is None:
        return False
    scored = {(score.job_index, score.attempt) for score in scores if math.isfinite(score.value)}
    return any(
        (index, workload.attempt) not in scored and within_loss_grace(workload, now)
        for index, _, workload in _successful_trials(plan, submissions, observed)
    )


def objective_stop(plan: rec.ResearchPlanRecord, scores: Sequence[rec.ResearchScore]) -> str | None:
    """Only explicit objectives gate expansion. Compare round bests in the requested direction."""
    objective = plan.objective
    if objective is None:
        return None
    sign = 1 if objective.direction == "max" else -1
    best: dict[int, float] = {}
    for score in scores:
        number = plan.jobs[score.job_index].round
        value = sign * score.value
        best[number] = max(best.get(number, value), value)
    if plan.current_round not in best:
        return "no_score"
    if objective.target is not None and max(best.values()) >= sign * objective.target:
        return "target_reached"
    if objective.plateau_rounds:
        reference, improved_at = None, 0
        for number, value in sorted(best.items()):
            if reference is None or value > reference + objective.min_delta:
                reference, improved_at = value, number
        if plan.current_round - improved_at >= objective.plateau_rounds:
            return "plateau"
    return None


def commitments(plan: rec.ResearchPlanRecord) -> dict[str, dict[str, float | None]]:
    """Measured chip-hours include live leases; USD reservations already include active charges."""
    budget, spent = plan.budget, plan.spent
    chips = spent.chip_hours + spent.reserved_chip_hours
    price = costing.total(spent.settled_cost_usd, spent.reserved_cost_usd) if spent.price_coverage_complete else None
    remaining: dict[str, float | None] = {
        "jobs": max(0, budget.max_jobs - spent.jobs_submitted),
        "chip_hours": max(0.0, budget.max_chip_hours - chips),
    }
    overshoot: dict[str, float | None] = {"chip_hours": max(0.0, spent.chip_hours - budget.max_chip_hours)}
    if budget.max_cost_usd is not None:
        remaining["cost_usd"] = max(0, costing.total(budget.max_cost_usd, -price)) if price is not None else None
        overshoot["settled_cost_usd"] = (
            max(0, costing.total(spent.settled_cost_usd, -budget.max_cost_usd)) if price is not None else None
        )
    return {
        "committed": {"chip_hours": chips, "cost_usd": price},
        "remaining": remaining,
        "measured_overshoot": overshoot,
    }
