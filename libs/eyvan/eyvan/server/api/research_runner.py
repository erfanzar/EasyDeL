# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Leader-only runner that steps approved research plans and requests next-round proposals."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import typing as tp
from datetime import datetime
from functools import partial
from types import SimpleNamespace

from fastapi import FastAPI, Request

from eyvan.records import MAX_RESEARCH_JOBS, Principal, ResearchPlanRecord, WorkloadState, utcnow
from eyvan.server.service._research_helpers import (
    aware_utc,
    iteration_parameters,
    iteration_scope,
    iteration_variant,
    research_job,
)
from eyvan.server.service.errors import ConflictError, InputError, NotFoundError, UnavailableError
from eyvan.server.service.research_budget import ResearchAccounting

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

logger = logging.getLogger(__name__)

DEFAULT_RESEARCH_INTERVAL_S = 15.0
DEFAULT_ITERATION_TIMEOUT_S = 180.0
MAX_ITERATION_STEPS = 4
MAX_ITERATION_PROMPT_CHARS = 24_000

ITERATION_SYSTEM_PROMPT = (
    "Use the trial states, losses and metrics to propose a small next round within the remaining budget. "
    "Call propose_jobs with a rationale and jobs containing a new name, a round-zero base_index and numeric "
    "overrides for hyperparameters listed on that base only. The plane copies all other settings from the base. "
    "Do not repeat failed trials. Call finish with a brief summary if no useful experiment remains."
)


def _tool_spec(name: str, desc: str, props: dict[str, tp.Any], req: list[str]) -> dict[str, tp.Any]:
    return {
        "name": name,
        "description": desc,
        "parameters": {"type": "object", "properties": props, "required": req, "additionalProperties": False},
    }


_JOB_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 200},
        "base_index": {"type": "integer", "minimum": 0},
        "hyperparameters": {
            "type": "object",
            "properties": {
                "learning_rate": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                "weight_decay": {"type": "number", "minimum": 0, "maximum": 1},
                "dropout": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
                "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
            },
            "additionalProperties": False,
        },
    },
    "additionalProperties": False,
    "required": ["name", "base_index"],
}
ITERATION_TOOL_SPECS: tuple[dict[str, tp.Any], ...] = (
    _tool_spec(
        "propose_jobs",
        "Plan numeric variants of approved trials within the remaining budget.",
        {"jobs": {"type": "array", "items": _JOB_SCHEMA, "minItems": 1}, "rationale": {"type": "string"}},
        ["jobs", "rationale"],
    ),
    _tool_spec(
        "finish",
        "End the research plan with a short summary of what was learned.",
        {"summary": {"type": "string"}},
        ["summary"],
    ),
)


class _Leader(tp.Protocol):
    async def acquire(self) -> bool: ...


class _IterationTools:
    """Two-tool dispatch for one iteration turn; records the first valid decision."""

    def __init__(self, plan: ResearchPlanRecord) -> None:
        self.drafts: list[dict[str, tp.Any]] = []
        self.requests: list[tp.Any] = []
        self.outcome: dict[str, tp.Any] | None = None
        self._plan = plan

    async def call(self, name: str, arguments: dict[str, tp.Any]) -> tuple[str, bool, tp.Any]:
        if self.outcome is not None:
            return name, False, {"error": "a decision was already recorded; reply with a one-line summary"}
        if name == "finish":
            self.outcome = {"finish": str(arguments.get("summary") or "")[:1500]}
            return name, True, {"finished": True}
        if name != "propose_jobs":
            return name, False, {"error": f"unknown tool {name!r}; use propose_jobs or finish"}
        raw = arguments.get("jobs")
        if not isinstance(raw, list) or not raw:
            return name, False, {"error": "jobs must be a non-empty list of trial variants"}
        valid: list[dict[str, tp.Any]] = []
        errors: list[str] = []
        for index, item in enumerate(raw[:MAX_RESEARCH_JOBS]):
            try:
                if isinstance(item, dict) and "base_index" in item:
                    item = iteration_variant(self._plan, item)
                research_job(item, round_index=self._plan.current_round + 1)
            except InputError:
                # Never echo validation details about the private, locally resolved spec.
                errors.append(f"invalid trial at index {index}; use a listed base and valid numeric overrides")
            else:
                valid.append(item)
        if not valid:
            return name, False, {"error": "no proposed job had a valid workload spec", "details": errors[:5]}
        self.outcome = {"jobs": valid, "rationale": str(arguments.get("rationale") or "")[:1000]}
        return name, True, {"accepted_for_review": len(valid), "rejected": errors[:5]}


def _numbers(source: object, *fields: str) -> dict[str, int | float]:
    if not isinstance(source, dict):
        return {}
    result: dict[str, int | float] = {}
    for key in fields:
        value = source.get(key)
        if (type(value) is int and value.bit_length() <= 64) or (type(value) is float and math.isfinite(value)):
            result[key] = value
    return result


def iteration_prompt(plan: ResearchPlanRecord, summary: list[dict[str, tp.Any]]) -> str:
    """Project only typed trial data. Even plan titles, goals and metric names can contain credentials."""

    bases = {iteration_scope(job.spec): i for i, job in enumerate(plan.jobs) if job.round == 0}
    states = {state.value for state in WorkloadState} | {"not_submitted", "refused", "unknown"}
    jobs = []
    for index, (job, row) in enumerate(zip(plan.jobs, summary, strict=False)):
        state = row.get("state")
        trial = {
            "index": index,
            "round": job.round,
            "base_index": index if not job.round else bases.get(iteration_scope(job.spec)),
            "state": state if isinstance(state, str) and state in states else "unknown",
            "hyperparameters": iteration_parameters(job.spec),
            **_numbers(row, "attempts", "chip_hours"),
        }
        if loss := _numbers(row.get("loss"), "final", "last_step", "total_steps"):
            trial["loss"] = loss
        if isinstance(progress := row.get("progress"), dict):
            trial["progress"] = {
                **_numbers(progress, "step", "total"),
                "metrics": _numbers(progress.get("metrics"), "loss", "accuracy", "eval_loss", "eval_accuracy"),
            }
        jobs.append(trial)
    document = {
        "round_finished": plan.current_round + 1,
        "objective": plan.objective.model_dump(mode="json") if plan.objective else None,
        "budget": plan.budget.model_dump(mode="json"),
        "spent": plan.spent.model_dump(mode="json"),
        "jobs_you_may_still_add": max(plan.budget.max_jobs - len(plan.jobs), 0),
        "jobs": jobs,
    }
    while len(text := json.dumps(document, separators=(",", ":"), allow_nan=False)) > MAX_ITERATION_PROMPT_CHARS:
        jobs.pop()
    return text


class ResearchRunner:
    """Steps active research plans on an interval while this replica leads."""

    def __init__(
        self,
        service: ControlPlaneService,
        *,
        app: FastAPI | None = None,
        leader: _Leader | None = None,
        interval_s: float = DEFAULT_RESEARCH_INTERVAL_S,
        clock: tp.Callable[[], datetime] = utcnow,
        iteration_timeout_s: float = DEFAULT_ITERATION_TIMEOUT_S,
        read_logs: tp.Callable[[str], tp.Awaitable[str]] | None = None,
    ) -> None:
        if interval_s <= 0:
            raise ValueError("the research runner interval must be positive")
        if iteration_timeout_s <= 0:
            raise ValueError("the iteration timeout must be positive")
        self.service, self.app, self.leader, self.clock, self.read_logs = service, app, leader, clock, read_logs
        self.interval_s, self.iteration_timeout_s = interval_s, iteration_timeout_s

    async def tick(self, now: datetime | None = None) -> int:
        """Step every active plan once and return the number inspected."""
        return await self.service.step_research_plans(
            now,
            clock=self.clock,
            iterate=self.iterate if now is None else partial(self.iterate, clock=lambda: now),
            still_leading=self.leader.acquire if self.leader else None,
            read_logs=self.read_logs,
        )

    async def run(self, stop: asyncio.Event) -> None:
        """Tick until ``stop`` is set, logging and continuing on transient failures."""

        while not stop.is_set():
            try:
                if self.leader is None or await self.leader.acquire():
                    await self.tick()
            except Exception:
                logger.exception("research runner tick failed; retrying on the next interval")
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_s)
            except TimeoutError:
                pass

    async def _authorize_request(self, plan: ResearchPlanRecord, clock: tp.Callable[[], datetime]) -> None:
        """Recheck the live plan and owner, releasing the read view before provider I/O."""
        async with self.service._read_session() as tx:
            current = await tx.get_research_plan(plan.id)
            if current is None or current.state not in {"approved", "running"} or not current.iterate:
                raise ConflictError("research plan is no longer active")
            # The tick can include uncommitted scores, losses and ledger totals.
            # Everything else must still match the approved plan used for the prompt.
            transient = {"scores": True, "spent": True, "submitted": {"__all__": {"loss"}}}
            if current.model_dump(exclude=transient) != plan.model_dump(exclude=transient):
                raise ConflictError("research plan changed during iteration")
            accounting = await ResearchAccounting.observe(tx, current, clock)
            await self.service._check_research_provider(tx, current)
            await self.service._require_research_operator(tx, current, clock)
            now = aware_utc(clock())
            if (
                accounting.unsettled
                or accounting.spent != plan.spent
                or accounting.breach(current, now, current.started_at or now)
            ):
                raise ConflictError("research budget no longer permits iteration")

    async def iterate(
        self,
        plan: ResearchPlanRecord,
        principal: Principal,
        summary: list[dict[str, tp.Any]],
        *,
        clock: tp.Callable[[], datetime] | None = None,
    ) -> dict[str, tp.Any] | None:
        """Ask the plan's configured provider for the next round or a finish summary."""

        from eyvan.server.api.assistant import chat_model_for
        from eyvan.server.api.assistant_stream import collect_turn, run_turn_stream

        try:
            record, model, key = await self.service.resolve_assistant_provider(
                principal, provider_id=plan.provider_id, model=plan.model
            )
        except (NotFoundError, InputError, UnavailableError) as exc:
            return {"unavailable": str(exc)[:300]}
        if record.updated_at != plan.provider_updated_at:
            return {"unavailable": "research provider changed after approval"}
        shim = tp.cast(Request, SimpleNamespace(app=self.app or SimpleNamespace(state=SimpleNamespace())))
        tools = _IterationTools(plan)
        events = run_turn_stream(
            chat_model_for(record, model, key, shim),
            tools,
            [{"role": "user", "content": iteration_prompt(plan, summary)}],
            system=ITERATION_SYSTEM_PROMPT,
            tool_specs=list(ITERATION_TOOL_SPECS),
            max_steps=min(record.max_steps, MAX_ITERATION_STEPS),
            before_request=partial(self._authorize_request, plan, clock or self.clock),
        )
        try:
            turn = await asyncio.wait_for(collect_turn(events), timeout=self.iteration_timeout_s)
        except TimeoutError:
            raise TimeoutError(f"the iteration model did not answer within {self.iteration_timeout_s:g}s") from None
        if tools.outcome is None:
            reply = str(turn.get("reply") or "").strip()[:500]
            return {"finish": f"the model made no decision ({reply or 'no answer'})"}
        return tools.outcome


__all__ = (
    "DEFAULT_ITERATION_TIMEOUT_S",
    "DEFAULT_RESEARCH_INTERVAL_S",
    "ITERATION_SYSTEM_PROMPT",
    "ITERATION_TOOL_SPECS",
    "ResearchRunner",
    "iteration_prompt",
)
