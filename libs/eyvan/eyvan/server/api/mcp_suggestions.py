# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only alternative screening: combine reviewed evidence with real pinned preflight."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from eyvan import records as rec
from eyvan.domain.configuration_search import ConfigurationSearch
from eyvan.domain.configuration_sizing import assess_memory
from eyvan.domain.precision import PrecisionTarget, RuntimeProfile
from eyvan.server.api.mcp_routes import McpScope, _Obj
from eyvan.server.api.mcp_workloads import preflight_workload
from eyvan.server.service._control_plane.shared import _flex_start_refusal
from eyvan.server.service.errors import AuthorizationError, ConflictError, InputError

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


async def precision_capabilities(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    svc.authorizer.require(p, rec.Permission.READ, org_id=org, project_id=project)
    return svc.precision_matrix.lookup(org, project, PrecisionTarget.model_validate(args))


@dataclass(frozen=True, slots=True)
class _Placement:
    rejected: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    estimated_cost: float | None = None
    price_source: str | None = None
    placeable_now: bool | None = None


async def _placement(
    svc: ControlPlaneService,
    p: rec.Principal,
    sc: McpScope,
    search: ConfigurationSearch,
    pools: list[rec.CapacityPoolRecord],
) -> _Placement:
    if not pools:
        return _Placement(unknown=("no_enabled_pool",))
    if len(pools) > 1:
        return _Placement(unknown=("ambiguous_pool",))
    pool = pools[0]
    if (
        not pool.allocatable.tpu
        or pool.allocatable.tpu != pool.capacity.tpu
        or (pool.max_replica_resources and pool.max_replica_resources != pool.allocatable)
    ):
        return _Placement(rejected=("requires_whole_tpu_slice",))
    if _flex_start_refusal(pool, estimated_duration_seconds=search.duration_seconds, checkpointable=False):
        return _Placement(rejected=("pool_hold_too_short",))
    # The placeholder exists only to validate resources with the ordinary submission schema.
    # Never construct a user command, run a benchmark or expose this spec as a launchable draft.
    spec = svc._pinned_pool_workload_spec(
        pool=pool,
        name="configuration-preview",
        execution=rec.CommandExecution(command="false"),
        environment={},
        secret_mounts={},
        metadata={},
        max_retries=0,
        max_failure_retries=0,
        cell_group_count=1,
        estimated_duration_seconds=search.duration_seconds,
    )
    try:
        preview = await preflight_workload(svc, p, sc, {"spec": spec}, operation="workload.submit_pool")
    except (ConflictError, InputError, AuthorizationError):
        # Scope grants were checked before discovery. Do not copy private fleet refusal details.
        return _Placement(rejected=("admission_refused",))
    verdict = preview["eligibility"]
    rejected, unknown = [], []
    if verdict["approval_required"]:
        unknown.append("approval_required")
    elif verdict["reason"] in {"quota_exceeded", "budget_exceeded", "runtime_unsupported", "replica_too_large"}:
        rejected.append(verdict["reason"])
    elif not verdict["placeable_now"]:
        unknown.append("placement_unconfirmed")
    elif verdict.get("requires_preemption"):
        unknown.append("preemption_required")
    quote = next((row for row in preview["estimate"]["candidates"] if row["pool_id"] == pool.id), None)
    cost = quote["estimated_cost"] if quote else None
    if cost is None:
        unknown.append("unknown_price")
    elif cost > search.max_cost:
        rejected.append("cost_limit_exceeded")
    if quote and quote["budget_blocked"] and "budget_exceeded" not in rejected:
        rejected.append("budget_exceeded")
    return _Placement(
        tuple(rejected), tuple(unknown), cost, quote["price_source"] if quote else None, verdict["placeable_now"]
    )


def _screen(
    search: ConfigurationSearch, target: PrecisionTarget, region: str, placement: _Placement, evidence: dict[str, object]
) -> _Obj:
    memory = assess_memory(
        accelerator_type=target.accelerator_type,
        parameters=target.parameters,
        hidden_size=target.hidden_size,
        num_layers=target.num_layers,
        trainer=target.trainer,
        sequence_length=target.sequence_length,
        global_batch_size=target.global_batch_size,
        dtype=target.weight_dtype,
        memory_kind=search.memory_kind,
        memory_bytes=search.memory_bytes,
    )
    rejected = [*placement.rejected, *memory.rejected]
    unknown = [*placement.unknown, *memory.unknown]
    if evidence["status"] == "unsupported":
        rejected.append("precision_unsupported")
    elif evidence["status"] != "native_verified":
        unknown.append(f"precision_{evidence['status']}")
    hours = None if memory.chips is None else memory.chips * search.duration_seconds / 3600
    if hours is not None and hours > search.max_chip_hours:
        rejected.append("chip_limit_exceeded")
    status = "rejected" if rejected else "unknown" if unknown else "feasible"
    score = None
    if status == "feasible":
        if search.objective == "max_headroom":
            score = memory.headroom_bytes
        else:
            value = placement.estimated_cost if search.objective == "min_cost" else hours
            if value is not None:
                score = -value
    return {
        "accelerator_type": target.accelerator_type,
        "region": region,
        "global_batch_size": target.global_batch_size,
        "sequence_length": target.sequence_length,
        "dtype": target.weight_dtype,
        "status": status,
        "reasons": rejected + unknown,
        "score": score,
        "precision_status": evidence["status"],
        "evidence_sha256": evidence.get("evidence_sha256"),
        "estimated_bytes": memory.estimated_bytes,
        "headroom_bytes": memory.headroom_bytes,
        "chip_hours": hours,
        "estimated_cost": placement.estimated_cost,
        "price_source": placement.price_source,
        "placeable_now": placement.placeable_now,
    }


async def suggest_configurations(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    for permission in (rec.Permission.SUBMIT, rec.Permission.READ):
        svc.authorizer.require(p, permission, org_id=org, project_id=project)
    search = ConfigurationSearch.model_validate(args)
    grid = list(search.candidates())  # enforce the combinatorial limit before reading any fleet data
    pools = await svc.list_capacity(
        p, org_id=org, project_id=project, capacity_class=rec.CapacityClass(search.capacity_class)
    )
    # All dtype/batch/length variants for a given slice have the same resource request.
    placements: dict[tuple[str, str], _Placement] = {}
    rows = []
    for region, target in grid:
        key = (region, target.accelerator_type)
        if key not in placements:
            matches = [
                pool for pool in pools if pool.fleet_name == search.fleet and (pool.region, pool.accelerator_type) == key
            ]
            placements[key] = await _placement(svc, p, sc, search, matches)
        evidence = svc.precision_matrix.lookup(org, project, target)
        rows.append(_screen(search, target, region, placements[key], evidence))
    order = {"feasible": 0, "unknown": 1, "rejected": 2}
    rows.sort(key=lambda row: (order[row["status"]], -(row["score"] or 0)))
    return {
        "submitted": False,
        **search.model_dump(
            include=set(RuntimeProfile.model_fields)
            | {
                "dataset",
                "data_revision",
                "fleet",
                "capacity_class",
                "objective",
                "duration_seconds",
                "memory_kind",
                "max_chip_hours",
                "max_cost",
            }
        ),
        "memory_bytes": search.memory_bytes,
        "requested": search.count,
        "evaluated": len(rows),
        "feasible_count": sum(row["status"] == "feasible" for row in rows),
        "omitted_count": max(0, len(rows) - search.count),
        "candidates": rows[: search.count],
        "assumptions": [
            "One whole TPU slice, even sharding, 85% physical HBM; Eyvan sizing heuristic, not a compilation.",
            "Uniform dtype; checkpointed AdamW for training, one generation with zero extra tokens for KV sizing.",
            "One attempt per alternative at pool rates; no retries, reservation or throughput guarantee.",
            "Higher score wins: negative cost, negative chip-hours or remaining bytes. Only feasible rows are scored.",
        ],
        "evaluation_plan": [
            "Verify model, data and runtime revisions and access. Review the launch spec with preflight_workload.",
            "After separate approval, compare peak memory, throughput and quality against the same held-out baseline.",
        ],
    }
