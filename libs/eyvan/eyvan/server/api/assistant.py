# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The fleet assistant: a bounded tool-calling loop the plane runs for one user."""

from __future__ import annotations

import asyncio
import json
import logging
import typing as tp

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eyvan import records as rec
from eyvan.capacity.hardware_catalog import shape_for
from eyvan.capacity.intent import CapacityIntent
from eyvan.records import Principal
from eyvan.server.api import assistant_stream as st
from eyvan.server.service.errors import EyvanServiceError

if tp.TYPE_CHECKING:
    from eyvan.config import EyvanSettings
    from eyvan.server.api.mcp_routes import McpScope
    from eyvan.server.service import ControlPlaneService

logger = logging.getLogger(__name__)
_Obj: tp.TypeAlias = dict[str, tp.Any]
AssistantProviderError, AssistantProvider = st.AssistantProviderError, st.OpenAICompatibleChat
MAX_CLIENT_MESSAGES, MAX_MESSAGE_CHARS, MAX_LISTED_WORKLOADS = 40, 8000, 25

SYSTEM_PROMPT = """You are the Eyvan fleet assistant for one signed-in user of an Eyvan control plane.
Eyvan schedules jobs (mostly EasyDeL/JAX training on TPUs) onto fleets of capacity pools.
Use the tools to answer from real data; never invent fleets, quotas or numbers. Tools run with this user's own \
permissions; if a tool returns an error, say what is not allowed. To size a job, call size_job (prefer HuggingFace \
config fields, else parameter count), then compare with list_capacity.
EasyDeL training: use list_easydel_trainers and describe_easydel_trainer instead of memory. When asked to train \
(e.g. "DPO an 8B model"), describe that trainer first, then ASK the user for each missing essential argument (for \
DPO: beta, loss_type, reference model or reference_free, max_length, max_prompt_length; plus model, dataset, \
learning_rate, total_batch_size, training length, save_directory/save_steps and sharding), stating each default. \
Do not draft until they have answered. Then validate_easydel_arguments, fix flagged issues, and draft_workload with \
easydel_trainer, trainer_arguments and easydel_launch; size_job and list_capacity choose tpu_chips/accelerator.
Research mode: for multi-run exploration, agree the jobs and ASK for a budget (max jobs, chip-hours, wall-clock \
time, rounds), then call propose_research_plan. State nothing runs until approved; get_research_plan reports progress. \
You cannot submit workloads or file team requests. Draft requests as text for the user to review and send. \
Be brief and concrete."""


def _pick(obj: tp.Any, names: str) -> _Obj:
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k in names.split() for v in (getattr(obj, k),)}


def _schema(spec: str = "", *, extra: _Obj | None = None, strict: bool = True) -> _Obj:
    """Compile compact field spec ``[*]name:type|enum`` into a JSON Schema object."""

    tm = {"s": "string", "i": "integer", "n": "number", "b": "boolean", "o": "object"}
    props: _Obj = {}
    req: list[str] = []

    def _val(k: str) -> _Obj:
        if "|" in k:
            return {"type": "string", "enum": k.split("|")}
        if k.startswith("["):
            return {"type": "array", "items": {"type": tm[k[1:-1]]}}
        return {} if k == "a" else {"type": tm[k]}

    items: list[tuple[str, tp.Any]] = [((p := tok.partition(":"))[0], _val(p[2])) for tok in spec.split()]
    for raw, val in (*items, *((extra or {}).items())):
        name = raw.lstrip("*")
        if raw.startswith("*"):
            req.append(name)
        props[name] = {"type": "string", "enum": list(val)} if isinstance(val, tuple) else val
    out: _Obj = {"type": "object", "properties": props, **({"required": req} if req or strict else {})}
    return out | {"additionalProperties": False} if strict else out


_LSPEC = (
    "*model:s *dataset:s dataset_split:s dataset_type:huggingface|json|parquet|csv|tsv|arrow|text dataset_subset:s "
    "content_field:s tokenizer:s reference_model:s reward_model:s teacher_model:s target_model:s num_devices:i dtype:s"
)
_LAUNCH_SCH = _schema(_LSPEC, extra={"sharding": _schema("axis_dims:[i] axis_names:[s]", strict=False)}, strict=False)
_BUDGET = _schema("*max_jobs:i *max_chip_hours:n *max_wall_seconds:i max_rounds:i max_cost_usd:n")
_EXACT_FIELDS = frozenset({"zone", "pods", "estimated_duration_seconds", "fleet_name"})
_CAPACITY_PROPERTIES = CapacityIntent.model_json_schema()["properties"]
# Only command inputs, with an inline enum so nested tool schemas need no root $defs.
COMMAND_CAPACITY_SCHEMA = _schema(
    extra={
        "*accelerator_type": _CAPACITY_PROPERTIES["accelerator_type"],
        "*zone": _CAPACITY_PROPERTIES["zone"],
        "*capacity_class": tuple(i.value for i in rec.CapacityClass),
        "pods": _CAPACITY_PROPERTIES["pods"],
        "estimated_duration_seconds": {**_CAPACITY_PROPERTIES["estimated_duration_seconds"], "minimum": 1},
        "fleet_name": _CAPACITY_PROPERTIES["fleet_name"],
    }
)
_TOOL_EXTRAS: dict[str, _Obj] = {
    "draft_workload": {
        "easydel_launch": _LAUNCH_SCH,
        **COMMAND_CAPACITY_SCHEMA["properties"],
        "priority_band": tuple(i.value for i in rec.PriorityBand),
    },
    "propose_research_plan": {"*budget": _BUDGET, "objective": rec.ResearchObjective.model_json_schema()},
}
_TOOL_TABLE = """
list_fleets;;;;Fleets this user may submit to in the current org/project.
list_capacity;;accelerator_type:s capacity_class:s;;Enabled capacity pools this user can submit to.
list_capacity_pools;;fleet_name:s;;Every capacity pool in detail (fleet admins only).
get_quota;;;;Quotas that apply to this user in the current org/project, and whether any binds.
list_workloads;;state:s;;This project's most recent workloads, optionally filtered by state.
supervisory_proposal;;*workload_id:s run_id:s attempt:i;;Recommend a human review only. Optional run_id and attempt \
are independent profile evidence. Never grants approval, changes resources, or executes a proposal.
explain_workload;;*workload_id:s;;Why one workload is or is not placeable right now.
size_job;;model_config:o parameters:n dtype:bfloat16|float16|float32 optimizer:adamw|adafactor|lion|sgd|none \
trainer:pretrain|sft|dpo|orpo|grpo|inference sequence_length:i global_batch_size:i gradient_checkpointing:b \
lora_rank:i generation_tokens:i num_generations:i accelerator_types:[s];;Estimate TPU memory and smallest fitting slice.
list_easydel_trainers;;;;Every EasyDeL trainer with summary and arguments to confirm.
describe_easydel_trainer;;*trainer:s query:s include_inherited:b;;Args of one EasyDeL trainer config (query filters).
validate_easydel_arguments;;*trainer:s *arguments:o;;Check trainer args: unknown names, choices, types, missing.
draft_workload;;*name:s command:s easydel_trainer:s trainer_arguments:o tpu_chips:i \
replicas:i checkpointable:b max_preemption_retries:i dependencies:[s];;Prepare (NOT submit) a workload for review. \
For exact capacity pass accelerator_type, zone and capacity_class together; pods are workers, not replicas.
list_my_requests;;state:open|approved|declined|withdrawn;;Capacity/approval requests (yours; admins see all).
propose_research_plan;;*title:s goal:s *jobs:[o] iterate:b;;Propose (NOT start) a budgeted multi-job research plan.
list_research_plans;;state:proposed|approved|running|stopping|finished|stopped|failed|over_budget;;\
Research plans with state, budget and spend.
get_research_plan;;*plan_id:s;;One research plan: trial states, workload IDs and spend against budget.
"""
_ROWS = (line.split(";;") for line in _TOOL_TABLE.strip().splitlines())
TOOL_SPECS: tuple[_Obj, ...] = tuple(
    {"name": n, "description": d, "parameters": _schema(f, extra=_TOOL_EXTRAS.get(n))} for n, f, d in _ROWS
)
TOOL_NAMES = frozenset(spec["name"] for spec in TOOL_SPECS)
_DK = "command accelerator_type capacity_class tpu_chips replicas priority_band checkpointable max_preemption_retries "
_DRAFT_KEYS = frozenset((_DK + "easydel_trainer trainer_arguments easydel_launch dependencies").split())


def command_capacity_fields(capacity: CapacityIntent) -> _Obj:
    """One whole TPU slice per worker, all in a single atomic cell."""
    fields: _Obj = {
        "accelerator_type": capacity.accelerator_type,
        "capacity_class": capacity.capacity_class,
        "allowed_zones": (capacity.zone,),
        "estimated_duration_seconds": capacity.estimated_duration_seconds,
        "worker_count": capacity.pods,
        "cell_group_count": 1,
    }
    if capacity.pods > 1:
        shape = shape_for(capacity.accelerator_type)
        if shape is None or shape.kind != "tpu":
            raise ValueError("multi-worker commands require a catalogued TPU shape")
        # Do not impose host CPU/memory constraints before the pool is known.
        fields.update(
            provider="gcp",
            required_executor="eyvan-native",
            worker_resource_scope=rec.WorkerResourceScope.PER_WORKER,
            gang=rec.ResourceGang(per_replica=rec.ResourceVector(tpu=shape.chips, cpu=0, memory_gib=0)),
        )
    return fields


class ToolOutcome(tp.NamedTuple):
    name: str
    ok: bool
    result: tp.Any


class AssistantTools:
    """Typed reads and drafts executed as one principal in one org/project scope."""

    def __init__(self, service: ControlPlaneService, principal: rec.Principal, *, org_id: str, project_id: str) -> None:
        self.service, self.principal, self.org_id, self.project_id = service, principal, org_id, project_id
        self.drafts: list[_Obj] = []
        self.requests: list[rec.TeamRequestRecord] = []
        self.plans: list[_Obj] = []
        self.evidence_scope: McpScope | None = None
        self.team_mode, self.provider_id, self.model = False, tp.cast(str | None, None), tp.cast(str | None, None)

    @classmethod
    def _jsonable(cls, v: tp.Any) -> tp.Any:
        if isinstance(v, BaseModel):
            return v.model_dump(mode="json")
        return [cls._jsonable(i) for i in v] if isinstance(v, list | tuple) else v

    async def call(self, name: str, arguments: _Obj) -> ToolOutcome:
        if name not in TOOL_NAMES:
            return ToolOutcome(name, False, {"error": f"unknown tool {name!r}"})
        try:
            return ToolOutcome(name, True, self._jsonable(await self._dispatch(name, arguments)))
        except EyvanServiceError as exc:
            return ToolOutcome(name, False, {"error": f"{type(exc).__name__}: {exc}"})
        except (TypeError, ValueError, ValidationError) as exc:
            return ToolOutcome(name, False, {"error": f"invalid arguments: {str(exc)[:500]}"})

    async def _dispatch(self, name: str, args: _Obj) -> tp.Any:
        svc, p, org, proj = self.service, self.principal, self.org_id, self.project_id
        if name == "supervisory_proposal":
            from eyvan.server.api.mcp_supervision import supervisory_proposal
            from eyvan.server.service.errors import AuthorizationError

            if self.evidence_scope is None or self.evidence_scope.require() != (org, proj):
                raise AuthorizationError("An authenticated project scope is required")
            return await supervisory_proposal(svc, p, self.evidence_scope, args)
        if name == "list_fleets":
            return await svc.list_submit_fleets(p, org_id=org, project_id=proj, **args)
        if name == "list_capacity":
            cc = rec.CapacityClass(c) if (c := args.get("capacity_class")) else None
            pools = await svc.list_capacity(p, org_id=org, project_id=proj, **{**args, "capacity_class": cc})
            k = "accelerator_type capacity_class region zone min_cells max_cells"
            return [{"fleet": x.fleet_name, "pool": x.node_type, **_pick(x, k)} for x in pools]
        if name in {"list_capacity_pools", "explain_workload"}:
            return await getattr(svc, name)(p, **args)
        if name == "get_quota":
            q = await svc.get_quota(p, org_id=org, project_id=proj, principal_id=p.subject, **args)
            doc: _Obj = {**q.model_dump(mode="json"), "unlimited": q.unlimited}
            if (caps := await svc.team_tpu_cap(p)) is not None:
                tcap = {k: caps[k] for k in ("tier", "max_tpu_units", "tpu_units_in_use_or_queued")}
                doc |= {"team_resource_caps": caps, "team_tpu_cap": tcap}
            return doc
        if name == "list_workloads":
            st_v = rec.WorkloadState(s) if (s := args.get("state")) else None
            wls = await svc.list_workloads(p, org_id=org, project_id=proj, **{**args, "state": st_v})
            recent = sorted(wls, key=lambda w: w.created_at, reverse=True)[:MAX_LISTED_WORKLOADS]
            wk = "id state created_by created_at"
            rows = [{"name": w.spec.name, "accelerator_type": w.spec.accelerator_type, **_pick(w, wk)} for w in recent]
            return {"total": len(wls), "workloads": rows}
        if name == "size_job":
            return size_request(**args)
        if "easydel" in name:
            from eyvan import assistant_knowledge as ed

            if name == "list_easydel_trainers":
                return {"catalog": ed.catalog_info(), "trainers": ed.list_trainers()}
            if name == "validate_easydel_arguments":
                return ed.validate_trainer_arguments(args["trainer"], args["arguments"])
            inc = args.get("include_inherited", True)
            return ed.describe_trainer(args["trainer"], query=args.get("query"), include_inherited=inc)
        if name == "draft_workload":
            capacity = None
            if _EXACT_FIELDS.intersection(args):
                if "tpu_chips" in args or "replicas" in args:
                    raise ValueError("exact capacity uses whole workers; omit tpu_chips and replicas")
                try:
                    capacity = CapacityIntent.model_validate(
                        {k: v for k, v in args.items() if k in COMMAND_CAPACITY_SCHEMA["properties"]}
                    )
                except ValidationError:
                    raise ValueError("invalid capacity; provide accelerator_type, zone and capacity_class") from None
                if not capacity.estimated_duration_seconds:
                    raise ValueError("estimated_duration_seconds must be positive")
                args = {k: v for k, v in args.items() if k not in _EXACT_FIELDS}
            outcome, draft = self._render_draft(**args)
            if draft is not None:
                if capacity is not None:
                    draft["capacity"] = capacity.model_dump(mode="json", exclude_none=True)
                    spec = rec.WorkloadDefinition.model_validate(draft["spec"] | command_capacity_fields(capacity))
                    draft["spec"] = spec.model_dump(mode="json", exclude_unset=True)
                self.drafts.append(draft)
            return outcome
        if "research_plan" in name:
            if name == "propose_research_plan":
                return await self._propose_research_plan(**args)
            from eyvan.server.api.research_routes import plan_progress

            grants = self.evidence_scope.credential_grants if self.evidence_scope else None
            if name == "list_research_plans":
                return [
                    plan_progress(pl)
                    for pl in await svc.list_research_plans(p, credential_grants=grants, **args)
                    if (pl.org_id, pl.project_id) == (org, proj)
                ]
            plan, plan_wls = await svc.describe_research_plan(p, credential_grants=grants, **args)
            if (plan.org_id, plan.project_id) != (org, proj):
                return {"error": "research plan not found"}
            return plan_progress(plan, plan_wls)
        if not self.team_mode:
            return {"error": "requests need team mode on this plane"}
        if name == "list_my_requests":
            return await svc.list_team_requests(p, **args)
        raise ValueError(f"unsupported assistant tool {name!r}")

    def _render_draft(self, name: str, **kw: tp.Any) -> tuple[_Obj, _Obj | None]:
        if unknown := set(kw) - _DRAFT_KEYS:
            raise TypeError(f"unexpected argument(s): {', '.join(sorted(unknown))}")
        deps = kw.get("dependencies")
        if deps is not None and (not isinstance(deps, list) or not all(isinstance(i, str) for i in deps)):
            raise ValueError("dependencies must be a list of requirement strings")
        declared = [i.strip() for i in deps or () if i.strip()]
        command, trainer, launch = kw.get("command"), kw.get("easydel_trainer"), None
        if trainer is not None:
            if command:
                raise ValueError("pass either command or easydel_trainer, not both")
            opts = dict(kw.get("easydel_launch") or {})
            if not opts.get("model") or not opts.get("dataset"):
                raise ValueError("easydel_launch needs model and dataset")
            from eyvan import assistant_knowledge as ed

            launch = ed.render_launch(trainer, kw.get("trainer_arguments") or {}, **opts)
            if not launch["runnable"]:
                v = launch["validation"]
                res = {"drafted": False, "blocking": launch["blocking"], "missing_essential": v["missing_essential"]}
                return res | {"suggestions": v["suggestions"]}, None
            command = launch["script"].strip()
            pinned = {ed.requirement_name(i) for i in declared}
            declared.extend(i for i in launch.get("dependencies", ()) if ed.requirement_name(i) not in pinned)
        if not command:
            raise ValueError("pass command, or easydel_trainer with easydel_launch")
        fields: _Obj = {"name": name, "execution": rec.CommandExecution(command=command)}
        fields |= {"accelerator_type": kw.get("accelerator_type"), "checkpointable": bool(kw.get("checkpointable"))}
        for k, cls in (("capacity_class", rec.CapacityClass), ("priority_band", rec.PriorityBand)):
            if v := kw.get(k):
                fields[k] = cls(v)
        if (mpr := kw.get("max_preemption_retries")) is not None:
            fields["max_preemption_retries"] = mpr
        if chips := kw.get("tpu_chips"):
            fields["gang"] = rec.ResourceGang(
                replicas=int(kw.get("replicas", 1)), per_replica=rec.ResourceVector(tpu=chips)
            )
        if declared:
            fields["dependencies"] = tuple(dict.fromkeys(declared))
        spec = rec.WorkloadDefinition(**fields)
        doc = spec.model_dump(mode="json", exclude_defaults=True) | {"execution": spec.execution.model_dump(mode="json")}
        draft: _Obj = {"org_id": self.org_id, "project_id": self.project_id, "spec": doc}
        outcome: _Obj = {"drafted": True, "submitted": False, "note": "the user must confirm this draft to submit it"}
        if launch is not None:
            draft["easydel"] = {k: launch[k] for k in ("trainer", "config_yaml", "command", "assumptions")}
            miss, cfg = launch["validation"]["missing_essential"], launch["config_yaml"]
            outcome["easydel"] = {"assumptions": launch["assumptions"], "missing_essential": miss, "config_yaml": cfg}
        return outcome, draft

    async def _propose_research_plan(
        self,
        title: str,
        jobs: list[tp.Any],
        budget: _Obj,
        goal: str = "",
        iterate: bool = False,
        objective: _Obj | None = None,
    ) -> tp.Any:
        from eyvan.server.api.research_routes import plan_payers, plan_summary

        if not isinstance(jobs, list) or not jobs:
            raise ValueError("jobs must be a non-empty list")
        planned: list[_Obj] = []
        for idx, job in enumerate(jobs):
            if not isinstance(job, dict):
                raise ValueError(f"job {idx} must be an object")
            if "spec" in job:
                spec = job["spec"]
                jname = job.get("name") or (spec.get("name") if isinstance(spec, dict) else None)
                if set(job) - {"name", "spec"} or not jname:
                    raise ValueError(f"job {idx}: pass {{name, spec}} or the draft_workload fields, not both")
                planned.append({"name": str(jname), "spec": spec})
                continue
            outcome, draft = self._render_draft(**job)
            if draft is None:
                return {"proposed": False, "job": idx, **outcome}
            planned.append({"name": str(job["name"]), "spec": draft["spec"]})
        meta: _Obj = {"title": title, "goal": goal, "org_id": self.org_id, "project_id": self.project_id}
        meta |= {"jobs": planned, "budget": budget, "iterate": iterate, "objective": objective}
        if iterate:
            meta |= {"provider_id": self.provider_id, "model": self.model}
        plan = await self.service.propose_research_plan(self.principal, **meta)
        self.plans.append(plan_summary(plan))
        note = "nothing runs until the owner reviews and approves this plan outside the agent in the dashboard"
        res = {"proposed": True, "approved": False, "plan_id": plan.id, "jobs": len(plan.jobs)}
        return res | {
            "budget": plan.budget.model_dump(mode="json"),
            "note": note,
            "objective": plan.objective.model_dump(mode="json") if plan.objective else None,
            "provider_id": plan.provider_id,
            "model": plan.model,
            **plan_payers(plan),
        }


def size_request(**options: tp.Any) -> _Obj:
    from eyvan.domain import sizing as sz

    mc, params = options.pop("model_config", None), options.pop("parameters", None)
    acc = options.pop("accelerator_types", None)
    if mc:
        shape = sz.model_shape_from_config(mc)
    elif params:
        shape = sz.shape_from_parameter_count(int(params))
    else:
        raise ValueError("pass model_config (HuggingFace config fields) or parameters")
    req = sz.SizingRequest(shape=shape, **{k: v for k, v in options.items() if v is not None})
    return sz.size_job(req, tuple(acc) if acc else sz.DEFAULT_CANDIDATE_TYPES)


def system_prompt(tools: AssistantTools) -> str:
    return f"{SYSTEM_PROMPT}\nUser: {tools.principal.subject}. Scope: {tools.org_id}/{tools.project_id}."


async def run_chat(
    provider: st.ChatModel, tools: AssistantTools, history: list[dict[str, str]], *, max_steps: int
) -> _Obj:
    ev = st.run_turn_stream(
        provider, tools, list(history), system=system_prompt(tools), tool_specs=list(TOOL_SPECS), max_steps=max_steps
    )
    return await st.collect_turn(ev)


def chat_model_for(record: rec.AssistantProviderRecord, model: str, key: str | None, request: Request) -> st.ChatModel:
    if record.preset == "claude-code":
        from eyvan.server.api.assistant_claude_code import claude_code_chat

        return tp.cast(st.ChatModel, claude_code_chat(model, request))
    tr = getattr(request.app.state, "assistant_transport", None)
    return st.OpenAICompatibleChat(base_url=record.base_url, model=model, api_key=key, transport=tr)


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatMessage(_Body):
    role: tp.Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class _ScopedChatBody(_Body):
    org_id: str = Field("default", min_length=1, max_length=128)
    project_id: str = Field("default", min_length=1, max_length=128)
    provider_id: str | None = Field(None, max_length=32)
    model: str | None = Field(None, max_length=128)


class ChatBody(_ScopedChatBody):
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_CLIENT_MESSAGES)


class StreamChatBody(_ScopedChatBody):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    conversation_id: str | None = Field(None, max_length=32)


class RenameConversationBody(_Body):
    title: str = Field(min_length=1, max_length=200)


class _ProviderFields(_Body):
    name: str | None = Field(None, min_length=1, max_length=64)
    base_url: str | None = Field(None, min_length=1, max_length=512)
    api_key: str | None = Field(None, max_length=4096)
    models: list[str] | None = Field(None, min_length=1, max_length=32)
    default_model: str | None = Field(None, max_length=128)


class ProviderCreateBody(_ProviderFields):
    preset: str | None = Field(None, max_length=64)
    max_steps: int = Field(6, ge=1, le=20)
    enabled: bool = True


class ProviderUpdateBody(_ProviderFields):
    clear_api_key: bool = False
    max_steps: int | None = Field(None, ge=1, le=20)
    enabled: bool | None = None


class SizeBody(_Body):
    model_config_fields: _Obj | None = Field(None, alias="model_config")
    parameters: float | None = Field(None, gt=0)
    dtype: str | None = None
    optimizer: str | None = None
    trainer: str | None = None
    sequence_length: int | None = Field(None, ge=1)
    global_batch_size: int | None = Field(None, ge=1)
    gradient_checkpointing: bool | None = None
    lora_rank: int | None = Field(None, ge=1)
    generation_tokens: int | None = Field(None, ge=0)
    num_generations: int | None = Field(None, ge=1)
    accelerator_types: list[str] | None = None


class RequestBody(_Body):
    kind: tp.Literal["capacity", "approval"]
    summary: str = Field(min_length=1, max_length=2000)
    details: _Obj = Field(default_factory=dict)
    org_id: str | None = Field(None, max_length=128)
    project_id: str | None = Field(None, max_length=128)


class ResolveBody(_Body):
    resolution: tp.Literal["approved", "declined", "withdrawn"]
    note: str = Field("", max_length=2000)


def register_assistant_routes(app: FastAPI, *, settings: EyvanSettings, service: ControlPlaneService) -> None:
    """Register assistant, provider, sizing and team-request routes."""

    from eyvan.server.api.assistant_presets import provider_creation_fields, register_assistant_preset_routes
    from eyvan.server.api.auth import authenticated_principal as auth_p
    from eyvan.server.api.auth import interactive_principal
    from eyvan.server.api.team_routes import require_team_mode

    register_assistant_preset_routes(app, settings=settings, service=service)
    auth, team_dep = Depends(auth_p), [Depends(require_team_mode)]

    def _track_save(conv_id: str, coro: tp.Awaitable[tp.Any]) -> asyncio.Future[tp.Any]:
        task: asyncio.Future[tp.Any] = asyncio.ensure_future(coro)
        pending: set[asyncio.Future[tp.Any]] = app.state.__dict__.setdefault("assistant_pending_saves", set())
        raw_s = app.state.__dict__.setdefault("assistant_conversation_saves", {})
        saves = tp.cast(dict[str, asyncio.Future[tp.Any]], raw_s)
        pending.add(task)
        saves[conv_id] = task

        def _done(done: asyncio.Future[tp.Any]) -> None:
            pending.discard(done)
            if saves.get(conv_id) is done:
                del saves[conv_id]

        task.add_done_callback(_done)
        return task

    def _a(m: str, path: str, **kw: tp.Any) -> tp.Any:
        return app.api_route(f"/api/v1/assistant{path}", methods=[m], tags=["assistant"], **kw)

    def _t(m: str, path: str, **kw: tp.Any) -> tp.Any:
        return app.api_route(f"/api/v1/team/requests{path}", methods=[m], tags=["team"], dependencies=team_dep, **kw)

    def _conv_doc(r: rec.AssistantConversationRecord) -> _Obj:
        ck = "id title provider_id model org_id project_id created_at updated_at"
        return {**_pick(r, ck), "message_count": len(r.messages)}

    def _prov_doc(p: rec.AssistantProviderRecord, *, admin: bool) -> _Obj:
        doc = {**_pick(p, "id name preset default_model"), "models": list(p.models)}
        if admin:
            pk = "base_url max_steps enabled created_by created_at updated_at"
            doc |= {**_pick(p, pk), "has_api_key": p.api_key_ciphertext is not None}
        return doc

    async def _prepare(
        body: _ScopedChatBody, req: Request, p: Principal
    ) -> tuple[rec.AssistantProviderRecord, str, st.ChatModel, AssistantTools]:
        from eyvan.server.api.mcp_routes import McpScope

        record, model, key = await service.resolve_assistant_provider(p, provider_id=body.provider_id, model=body.model)
        tools = AssistantTools(service, p, org_id=body.org_id, project_id=body.project_id)
        tools.team_mode, tools.provider_id, tools.model = settings.team_mode, record.id, model
        tools.evidence_scope = McpScope(
            body.org_id,
            body.project_id,
            settings.team_mode,
            settings=settings,
            request=req,
            credential_grants=getattr(req.state, "credential_grants", None),
        )
        return record, model, chat_model_for(record, model, key, req), tools

    @_a("GET", "/status")
    async def assistant_status(p: Principal = auth) -> _Obj:
        provs = [i for i in await service.list_assistant_providers(p) if i.enabled]
        return {"enabled": bool(provs), "model": provs[0].default_model if provs else None, "providers": len(provs)}

    @_a("GET", "/providers")
    async def list_assistant_providers(p: Principal = auth) -> _Obj:
        admin = service.can_manage_assistant_providers(p)
        rows = [_prov_doc(i, admin=admin) for i in await service.list_assistant_providers(p)]
        return {"providers": rows, "can_manage": admin}

    @_a("POST", "/providers", status_code=201)
    async def create_assistant_provider(body: ProviderCreateBody, req: Request, p: Principal = auth) -> _Obj:
        if not service.can_manage_assistant_providers(p):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "only fleet admins configure assistant providers")
        tr_http = getattr(req.app.state, "assistant_transport", None)
        cc_exe = getattr(req.app.state, "claude_code_executable", None)
        base = body.model_dump(include={"name", "base_url", "models", "api_key"})
        kw = dict(preset_id=body.preset, transport=tr_http, claude_code_executable=cc_exe, **base)
        fields = await provider_creation_fields(service, p, **kw)
        extra = body.model_dump(include={"api_key", "default_model", "max_steps", "enabled"})
        return _prov_doc(await service.create_assistant_provider(p, **fields, **extra), admin=True)

    @_a("PUT", "/providers/{provider_id}")
    async def update_assistant_provider(provider_id: str, body: ProviderUpdateBody, p: Principal = auth) -> _Obj:
        return _prov_doc(await service.update_assistant_provider(p, provider_id, **body.model_dump()), admin=True)

    @_a("DELETE", "/providers/{provider_id}")
    async def delete_assistant_provider(provider_id: str, p: Principal = auth) -> _Obj:
        await service.delete_assistant_provider(p, provider_id)
        return {"deleted": provider_id}

    @_a("POST", "/chat")
    async def assistant_chat(body: ChatBody, req: Request, p: Principal = auth) -> _Obj:
        record, model, chosen, tools = await _prepare(body, req, p)
        try:
            turn = await run_chat(chosen, tools, [m.model_dump() for m in body.messages], max_steps=record.max_steps)
        except AssistantProviderError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from None
        return {**turn, "provider_id": record.id, "model": model}

    @_a("POST", "/chat/stream")
    async def assistant_chat_stream(body: StreamChatBody, req: Request, p: Principal = auth) -> StreamingResponse:
        from eyvan.server.service._control_plane import assistant_conversations as ac

        record, model, chosen, tools = await _prepare(body, req, p)
        user_msg = rec.AssistantMessageRecord(id=ac.new_message_id(), role="user", content=ac.clip_message(body.message))
        prior: tp.Sequence[rec.AssistantMessageRecord]
        if body.conversation_id is not None:
            saves = req.app.state.__dict__.get("assistant_conversation_saves", {})
            if (pending := saves.get(body.conversation_id)) is not None:
                await asyncio.wait({pending})
            existing = await service.get_assistant_conversation(p, body.conversation_id)
            conv_id, title, prior = existing.id, existing.title, existing.messages
            save_user: tp.Awaitable[tp.Any] = service.append_assistant_messages(p, conv_id, [user_msg])
        else:
            conv_id, title, prior = ac.new_conversation_id(), ac.conversation_title(body.message), ()
            kw: _Obj = dict(first_message=body.message, org_id=body.org_id, project_id=body.project_id)
            kw |= dict(provider_id=record.id, model=model, messages=[user_msg], conversation_id=conv_id)
            save_user = service.start_assistant_conversation(p, **kw)
        user_saved = _track_save(conv_id, save_user)
        past = [{"role": i.role, "content": i.content} for i in prior if i.content.strip() and i.error is None]
        history = [*past[-(MAX_CLIENT_MESSAGES - 1) :], {"role": "user", "content": body.message}]

        def _line(ev: _Obj) -> bytes:
            return (json.dumps(ev, default=str) + "\n").encode("utf-8")

        async def events() -> tp.AsyncIterator[bytes]:
            start = dict(type="start", conversation_id=conv_id, provider_id=record.id, model=model, title=title)
            yield _line(start | {"user_message_id": user_msg.id})
            trace, by_id, msg_id = tp.cast(list[_Obj], []), tp.cast(dict[str, _Obj], {}), ac.new_message_id()

            async def _write(**fields: tp.Any) -> None:
                try:
                    await user_saved
                except Exception:
                    logger.warning("assistant user turn was not saved", exc_info=True)
                    return
                ans_kw: _Obj = dict(id=msg_id, role="assistant", provider_id=record.id, model=model, **fields)
                ans = rec.AssistantMessageRecord(trace=ac.clip_trace(trace), **ans_kw)
                await service.append_assistant_messages(p, conv_id, [ans], provider_id=record.id, model=model)

            try:
                sys_p, specs, ms = system_prompt(tools), list(TOOL_SPECS), record.max_steps
                async for ev in st.run_turn_stream(chosen, tools, history, system=sys_p, tool_specs=specs, max_steps=ms):
                    kind = ev.get("type")
                    if kind == "tool_call":
                        item = {"type": "tool", "name": ev["name"], "arguments": ev.get("arguments"), "ok": None}
                        by_id[str(ev.get("id"))] = item
                        trace.append(item)
                    elif kind == "tool_result":
                        (by_id.get(str(ev.get("id"))) or {}).update(ok=ev.get("ok"), summary=ev.get("summary"))
                    elif kind == "done":
                        yield _line({**ev, "message_id": msg_id})
                        d, rq = tuple(ev.get("drafts") or ())[:32], tuple(ev.get("requests") or ())[:32]
                        pl, txt = tuple(ev.get("plans") or ())[:8], ac.clip_message(str(ev.get("reply") or ""))
                        await asyncio.shield(_track_save(conv_id, _write(content=txt, drafts=d, requests=rq, plans=pl)))
                        continue
                    yield _line(ev)
            except AssistantProviderError as exc:
                yield _line({"type": "error", "detail": str(exc), "message_id": msg_id})
                await asyncio.shield(_track_save(conv_id, _write(content="", error=str(exc)[:2000])))

        hdrs = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        return StreamingResponse(events(), media_type="application/x-ndjson", headers=hdrs)

    @_a("GET", "/conversations")
    async def list_assistant_conversations(p: Principal = auth) -> _Obj:
        return {"conversations": [_conv_doc(r) for r in await service.list_assistant_conversations(p)]}

    @_a("GET", "/conversations/{conversation_id}")
    async def get_assistant_conversation(conversation_id: str, p: Principal = auth) -> _Obj:
        r = await service.get_assistant_conversation(p, conversation_id)
        return {**_conv_doc(r), "messages": [i.model_dump(mode="json", exclude_none=True) for i in r.messages]}

    @_a("PUT", "/conversations/{conversation_id}")
    async def rename_assistant_conversation(
        conversation_id: str, body: RenameConversationBody, p: Principal = auth
    ) -> _Obj:
        return _conv_doc(await service.rename_assistant_conversation(p, conversation_id, title=body.title))

    @_a("DELETE", "/conversations/{conversation_id}")
    async def delete_assistant_conversation(conversation_id: str, p: Principal = auth) -> _Obj:
        await service.delete_assistant_conversation(p, conversation_id)
        return {"deleted": conversation_id}

    @_a("POST", "/size")
    async def assistant_size(body: SizeBody, _p: Principal = auth) -> _Obj:
        try:
            rest = body.model_dump(exclude={"model_config_fields"})
            return size_request(model_config=body.model_config_fields, **rest)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None

    @_t("POST", "", status_code=201)
    async def file_team_request(body: RequestBody, p: Principal = auth) -> _Obj:
        return (await service.file_team_request(p, **body.model_dump())).model_dump(mode="json")

    @_t("GET", "")
    async def list_team_requests(p: Principal = auth, state: str | None = None) -> _Obj:
        return {"requests": [r.model_dump(mode="json") for r in await service.list_team_requests(p, state=state)]}

    @_t("POST", "/{request_id}/resolve")
    async def resolve_team_request(request_id: str, body: ResolveBody, req: Request) -> _Obj:
        # A decision can release or cancel a held workload. Personal tokens
        # may withdraw the filer's own request, never act as its reviewer.
        p = await auth_p(req) if body.resolution == "withdrawn" else await interactive_principal(req)
        resolved = await service.resolve_team_request(
            p, request_id, credential_grants=req.state.credential_grants, **body.model_dump()
        )
        return resolved.model_dump(mode="json")


__all__ = (
    "SYSTEM_PROMPT",
    "TOOL_SPECS",
    "AssistantProvider",
    "AssistantProviderError",
    "AssistantTools",
    "chat_model_for",
    "register_assistant_routes",
    "run_chat",
    "size_request",
    "system_prompt",
)
