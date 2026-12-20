# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read the training loss each finished research job printed."""

from __future__ import annotations

import asyncio
import logging
import typing as tp
from datetime import datetime

from eyvan._internal.training_metrics import extract_loss
from eyvan.records import ResearchLoss, ResearchNote, ResearchPlanRecord, WorkloadRecord, WorkloadState
from eyvan.server.service._research_helpers import aware_utc, research_note
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES

logger = logging.getLogger(__name__)

LOSS_READ_GRACE_S = 600.0
# The runner visits plans sequentially. A slow log backend gets one shared
# slice per plan per tick, independent of the approved training duration.
LOSS_COLLECTION_SLICE_S = 0.5
ResearchLogReader: tp.TypeAlias = tp.Callable[[str], tp.Awaitable[str]]


class _Seen(tp.Protocol):
    @property
    def workload(self) -> WorkloadRecord | None: ...


def within_loss_grace(workload: WorkloadRecord, now: datetime) -> bool:
    return (aware_utc(now) - aware_utc(workload.updated_at)).total_seconds() < LOSS_READ_GRACE_S


def incomplete_objective_loss(plan: ResearchPlanRecord, loss: ResearchLoss) -> bool:
    """Only a known unfinished step count disqualifies an otherwise readable loss."""
    return (
        plan.objective is not None
        and plan.objective.metric == "loss"
        and loss.last_step is not None
        and loss.total_steps is not None
        and loss.last_step < loss.total_steps
    )


def without_stale_evidence(
    plan: ResearchPlanRecord, workloads: tp.Mapping[str, WorkloadRecord | None] | None = None
) -> ResearchPlanRecord:
    """Discard partial finals and evidence not attributable to the observed attempt."""
    stale = set()
    successful = {}
    finals = {}
    for item in plan.submitted:
        workload = workloads.get(item.workload_id or "") if workloads is not None else None
        if workload is not None and workload.state is WorkloadState.SUCCEEDED:
            successful[item.job_index] = workload.attempt
        loss = item.loss
        if loss is None:
            continue
        if incomplete_objective_loss(plan, loss) or (
            workloads is not None and (workload is None or loss.attempt != workload.attempt)
        ):
            stale.add(item.job_index)
        else:
            finals[item.job_index] = loss.final
    scores = tuple(
        s
        for s in plan.scores
        if (workloads is None or successful.get(s.job_index) == s.attempt)
        and (s.source != "training_log" or finals.get(s.job_index) == s.value)
    )
    if not stale and scores == plan.scores:
        return plan
    submitted = tuple(
        item.model_copy(update={"loss": None}) if item.job_index in stale else item for item in plan.submitted
    )
    return plan.model_copy(update={"submitted": submitted, "scores": scores})


async def read_research_losses(
    plan: ResearchPlanRecord,
    observed: tp.Mapping[str, _Seen],
    read_logs: ResearchLogReader | None,
    now: datetime,
    notes: list[ResearchNote],
    waiting: set[int] | None = None,
    *,
    remaining: tp.Callable[[], float] | None = None,
    found: dict[int, ResearchLoss] | None = None,
) -> dict[int, ResearchLoss]:
    """Freeze a loss once, allowing time for a successful trial's output to arrive."""
    if found is None:
        found = {}
    if read_logs is None:
        return found
    pending = []
    for item in plan.submitted:
        seen = observed.get(item.workload_id or "")
        workload = seen.workload if seen is not None else None
        if workload is None or workload.state not in TERMINAL_WORKLOAD_STATES:
            continue
        awaiting_final = (
            plan.objective is not None
            and plan.objective.metric == "loss"
            and workload.state is WorkloadState.SUCCEEDED
            and within_loss_grace(workload, now)
        )
        if (
            item.loss is not None
            and item.loss.attempt == workload.attempt
            and not incomplete_objective_loss(plan, item.loss)
            and not (awaiting_final and item.loss.final is None)
        ):
            continue
        pending.append((item, workload, awaiting_final))

    loop = asyncio.get_running_loop()
    collection_end = loop.time() + LOSS_COLLECTION_SLICE_S
    wall_end = float("inf")
    for index, (item, workload, awaiting_final) in enumerate(pending):
        label = f"job {item.job_index} {plan.jobs[item.job_index].name!r}"
        # Share the remaining slice so a blocked first reader cannot starve the
        # other trials. Only a wall timeout is a reason to cancel the plan.
        start = loop.time()
        read_end = start + (collection_end - start) / (len(pending) - index)
        if remaining is not None:
            wall_end = min(wall_end, start + remaining())
        timeout = asyncio.timeout_at(min(wall_end, read_end))
        try:
            async with timeout:
                curve = extract_loss(await read_logs(workload.id))
        except Exception as exc:
            if timeout.expired() and wall_end <= read_end:
                raise TimeoutError from exc
            logger.warning("research plan %s: output of %s unreadable: %s", plan.id, workload.id, exc)
            if within_loss_grace(workload, now):
                # Explicit objectives wait on scores instead: progress can suffice without logs.
                if plan.objective is None and waiting is not None:
                    waiting.add(item.job_index)
            else:
                notes.append(
                    research_note(
                        now,
                        "loss",
                        f"{label}: output still unreadable {LOSS_READ_GRACE_S:g}s after it ended; no loss recorded",
                    )
                )
            continue
        if curve is None:
            if awaiting_final:
                continue
            found[item.job_index] = ResearchLoss(attempt=workload.attempt)
            notes.append(research_note(now, "loss", f"{label} printed no training loss"))
            continue
        loss = ResearchLoss(
            attempt=workload.attempt,
            final=curve["final"],
            last_step=curve["last_step"],
            total_steps=curve["total_steps"],
            points=tuple(curve["points"]),
        )
        if incomplete_objective_loss(plan, loss):
            if awaiting_final:
                continue
            found[item.job_index] = ResearchLoss(attempt=workload.attempt)
            detail = f"incomplete training loss at step {loss.last_step}/{loss.total_steps}; no final loss recorded"
            notes.append(research_note(now, "loss", f"{label}: {detail}"))
            continue
        found[item.job_index] = loss
        where = "" if curve["last_step"] is None else f" at step {curve['last_step']}"
        where += f"/{curve['total_steps']}" if where and curve["total_steps"] else ""
        notes.append(research_note(now, "loss", f"{label} final loss {curve['final']:g}{where}"))
    return found


__all__ = (
    "LOSS_READ_GRACE_S",
    "ResearchLogReader",
    "incomplete_objective_loss",
    "read_research_losses",
    "within_loss_grace",
    "without_stale_evidence",
)
