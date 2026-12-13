# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Leader-only runner that steps approved research plans and requests next-round proposals."""

from __future__ import annotations

import asyncio
import json
import logging
import typing as tp
from datetime import datetime
from types import SimpleNamespace

from fastapi import FastAPI, Request

from eyvan.records import MAX_RESEARCH_JOBS, Principal, ResearchPlanRecord, utcnow
from eyvan.server.service._control_plane.research import research_job
from eyvan.server.service.errors import InputError, NotFoundError, UnavailableError

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

logger = logging.getLogger(__name__)

DEFAULT_RESEARCH_INTERVAL_S = 15.0
DEFAULT_ITERATION_TIMEOUT_S = 180.0
MAX_ITERATION_STEPS = 4
MAX_ITERATION_PROMPT_CHARS = 24_000

ITERATION_SYSTEM_PROMPT = (
    "You run an approved research plan on Eyvan for its owner. The plane has run the jobs below; read their "
    "states, failure reasons and progress metrics, then decide the next step. Call propose_jobs with a small "
    "next round of jobs (each {name, spec} where spec is an Eyvan workload spec like the ones shown) and a "
    "short rationale, or call finish with a short summary when the goal is met or nothing useful remains. "
    "Stay inside the remaining budget; the plane drops anything beyond it. Never repeat a job that already "
    "failed for the same reason."
)


def _tool_spec(name: str, desc: str, props: dict[str, tp.Any], req: list[str]) -> dict[str, tp.Any]:
    return {
        "name": name,
        "description": desc,
        "parameters": {"type": "object", "properties": props, "required": req, "additionalProperties": False},
    }


_JOB_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "spec": {"type": "object"}},
    "required": ["name", "spec"],
}
ITERATION_TOOL_SPECS: tuple[dict[str, tp.Any], ...] = (
    _tool_spec(
        "propose_jobs",
        "Plan the next round: workload specs to run, within the remaining budget.",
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

    def __init__(self, round_index: int) -> None:
        self.drafts: list[dict[str, tp.Any]] = []
        self.requests: list[tp.Any] = []
        self.outcome: dict[str, tp.Any] | None = None
        self._round = round_index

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
            return name, False, {"error": "jobs must be a non-empty list of {name, spec}"}
        valid: list[dict[str, tp.Any]] = []
        errors: list[str] = []
        for item in raw[:MAX_RESEARCH_JOBS]:
            try:
                research_job(item, round_index=self._round)
            except InputError as exc:
                errors.append(str(exc)[:300])
            else:
                valid.append(item)
        if not valid:
            return name, False, {"error": "no proposed job had a valid workload spec", "details": errors[:5]}
        self.outcome = {"jobs": valid, "rationale": str(arguments.get("rationale") or "")[:1000]}
        return name, True, {"accepted_for_review": len(valid), "rejected": errors[:5]}


def iteration_prompt(plan: ResearchPlanRecord, summary: list[dict[str, tp.Any]]) -> str:
    """Build the bounded user prompt summarizing a plan and its job outcomes."""

    document = {
        "title": plan.title,
        "goal": plan.goal,
        "round_finished": plan.current_round + 1,
        "budget": plan.budget.model_dump(mode="json"),
        "spent": plan.spent.model_dump(mode="json"),
        "jobs_you_may_still_add": max(plan.budget.max_jobs - len(plan.jobs), 0),
        "jobs": summary,
    }
    text = json.dumps(document, default=str, separators=(",", ":"))
    return text[:MAX_ITERATION_PROMPT_CHARS] + "...(truncated)" if len(text) > MAX_ITERATION_PROMPT_CHARS else text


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
        if now is None and self.clock is not utcnow:
            now = self.clock()
        return await self.service.step_research_plans(
            now,
            iterate=self.iterate,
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

    async def iterate(
        self, plan: ResearchPlanRecord, principal: Principal, summary: list[dict[str, tp.Any]]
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
        shim = tp.cast(Request, SimpleNamespace(app=self.app or SimpleNamespace(state=SimpleNamespace())))
        tools = _IterationTools(plan.current_round + 1)
        events = run_turn_stream(
            chat_model_for(record, model, key, shim),
            tools,
            [{"role": "user", "content": iteration_prompt(plan, summary)}],
            system=ITERATION_SYSTEM_PROMPT,
            tool_specs=list(ITERATION_TOOL_SPECS),
            max_steps=min(record.max_steps, MAX_ITERATION_STEPS),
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
