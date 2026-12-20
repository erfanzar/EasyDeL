# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only project policy counterfactuals, not an admission or edit token."""

from __future__ import annotations

import re
import typing as tp
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal

from pydantic import ValidationError

from eyvan import domain as dom
from eyvan import records as rec
from eyvan.domain import governance as gov
from eyvan.domain.scheduler import _LeaseAccounting
from eyvan.server.api.mcp_results import fits_result
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _Obj
from eyvan.server.service import scheduling
from eyvan.server.service._control_plane.local_grants import LocalGrantSpec
from eyvan.server.service.errors import InputError, NotFoundError
from eyvan.server.service.local_limits import BASELINE, LocalAllowance, LocalLimits
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES

if tp.TYPE_CHECKING:
    from eyvan.server.persistence.base import RepositorySession
    from eyvan.server.service import ControlPlaneService

_FIELDS = {
    "changes": {
        "allowed_providers",
        "allowed_regions",
        "allowed_capacity_classes",
        "denied_accelerator_types",
        "max_priority",
        "preemption_enabled",
        "cross_region_transfer_policy",
        "cross_region_allow_multiregion",
    },
    "quota": {"limits", "weight"},
    "budget": {"limit", "hard_limit", "accelerator_hour_limits"},
    "team": {
        "subject",
        "tier",
        "allowed_fleets",
        "approval_tpu_threshold",
        "guaranteed_tpu_units",
        "max_cpu_units",
        "max_gpu_units",
        "max_tpu_units",
        "can_borrow",
    },
}
_UNFINISHED = frozenset(rec.WorkloadState) - TERMINAL_WORKLOAD_STATES


def _validate(args: _Obj) -> None:
    if not args.keys() & _FIELDS.keys() or args.keys() - {*_FIELDS, "expected_revision"}:
        raise McpToolError("Specify changes, quota, budget or team, or preview local_grant alone.", status=400)
    for key, fields in _FIELDS.items():
        if key in args and (not isinstance(args[key], dict) or not args[key] or args[key].keys() - fields):
            raise McpToolError(f"Specify {key} fields from: " + ", ".join(sorted(fields)), status=400)
    if "expected_revision" in args:
        revision = args["expected_revision"]
        if type(revision) is not int or revision < 0 or not args.keys() & {"changes", "quota", "budget"}:
            raise McpToolError("expected_revision requires a revisioned patch and a nonnegative integer", status=400)
    changes = args.get("changes", {})
    if type(changes.get("max_priority", 0)) is not int:
        raise McpToolError("max_priority must be an integer", status=400)
    for key in ("preemption_enabled", "cross_region_allow_multiregion"):
        if key in changes and not isinstance(changes[key], bool):
            raise McpToolError(f"{key} must be a boolean", status=400)
    if team := args.get("team"):
        subject = team.get("subject")
        if not isinstance(subject, str) or not re.fullmatch(rec.TEAM_SUBJECT_PATTERN, subject) or len(team) == 1:
            raise McpToolError("Specify team.subject and one or more rules", status=400)
        if team.get("tier", "user") not in ("user", "trusted"):
            raise McpToolError("Only user or trusted tiers can be simulated; grants are immutable", status=400)


def _diff(before: _Obj, after: _Obj) -> _Obj:
    return {k: {"before": before.get(k), "after": v} for k, v in after.items() if before.get(k) != v}


def _limits(quota: rec.QuotaRecord | None) -> _Obj:
    if quota is None:
        return {}
    quantities = rec.resource_quantities(quota.limits)
    return {k: quantities[k] for k in quota.constrained_resources}


def _quota_patch(old: rec.QuotaRecord | None, patch: _Obj, metadata: _Obj) -> rec.QuotaRecord:
    # Never turn the zero defaults for omitted dimensions into constraints.
    raw = patch.get("limits", {})
    limits = rec.ResourceLimits.model_validate(raw, strict=True)
    names = (limits.model_fields_set - {"custom"}) | limits.custom.keys()
    if "limits" in patch and not names:
        raise McpToolError("Specify at least one quota resource", status=400)
    base = old.limits if old else rec.ResourceLimits()
    return rec.QuotaRecord.model_validate(
        {
            **(old.model_dump() if old else metadata),
            **patch,
            "limits": {**base.model_dump(), **raw, "custom": {**base.custom, **limits.custom}},
            "constrained_resources": tuple(sorted(_limits(old).keys() | names)),
        },
        strict=True,
    )


@dataclass(frozen=True)
class _Team:
    user: rec.UserRecord
    tier: rec.TeamTier
    rules: gov.UserRules
    usage: gov.QuotaUnits
    refused: set[str]
    checks_pending: bool

    def summary(self, keys: set[str]) -> _Obj:
        return {
            **self.user.model_dump(mode="json", include=keys),
            "tier": self.tier.value,
            "effective_can_borrow": gov.effective_can_borrow(self.rules, self.tier),
        }

    def blocks(
        self, job: rec.WorkloadRecord, fleets: dict[str, str], exceptions: set[str], allowance: LocalAllowance
    ) -> list[str]:
        if job.created_by != self.user.subject:
            return []
        rules, tier = self.rules, self.tier
        requested = gov.requested_units(job.spec)
        other = (
            self.usage
            if job.id in self.refused
            else gov.QuotaUnits(
                self.usage.cpu - requested.cpu, self.usage.gpu - requested.gpu, self.usage.tpu - requested.tpu
            )
        )
        blocks = []
        if self.user.disabled:
            blocks.append("disabled")
        pools = gov.targeted_pool_ids(job.spec)
        if rules.allowed_fleets is not None and (
            not all(k in fleets for k in pools) or rules.fleet_refusal((fleets[k] for k in pools), pinned=bool(pools))
        ):
            blocks.append("fleet")
        if rules.approval_reason(requested.tpu) and job.parent_workload_id is None:
            if tier is rec.TeamTier.USER:
                blocks.append("approval")
            else:
                exceptions.add("Trusted and admin tiers bypass the approval threshold.")
        if isinstance(job.spec.execution, rec.CallableExecution) and tier is rec.TeamTier.USER:
            if rules.callable_refusal(requested) or not all(k in fleets for k in pools):
                blocks.append("callable")
        cap = allowance.tpu_cap(rules.max_tpu_units)
        # A later request with a larger allowance must not disqualify an earlier accepted job.
        if self.checks_pending and job.state is rec.WorkloadState.PENDING and job.id not in self.refused:
            cap = None
        if replace(rules, max_tpu_units=cap).cap_refusal(other, requested):
            blocks.append("team_cap")
        if gov.borrow_cap_refusal(rules, tier, other, requested):
            blocks.append("borrowing")
        return blocks


async def _team_pair(
    tx: RepositorySession,
    patch: _Obj,
    now: datetime,
    limits: LocalLimits,
    policy: rec.PolicyRecord,
    new_policy: rec.PolicyRecord,
) -> tuple[_Team, _Team]:
    subject = patch["subject"]
    user = await tx.get_user(subject)
    if user is None:
        raise NotFoundError("Team member was not found")
    grants = await tx.list_role_grants(subject=subject)
    updates = {k: v for k, v in patch.items() if k not in {"tier", "subject"}}
    if "tier" in patch:
        updates["trusted"] = patch["tier"] == "trusted"
    if isinstance(updates.get("allowed_fleets"), list):
        updates["allowed_fleets"] = tuple(updates["allowed_fleets"])
    proposed = rec.UserRecord.model_validate({**user.model_dump(), **updates}, strict=True)
    jobs = await tx.list_workloads_created_by(subject, states=_UNFINISHED)
    checks_pending = subject in limits.subjects
    policies = await tx.list_policies() if checks_pending else []

    def account(member: rec.UserRecord, baseline: rec.PolicyRecord) -> _Team:
        refused = set(limits.refusals(jobs, [member], [*policies, baseline]))
        usage = gov.units_in_use((w for w in jobs if w.id not in refused), subject)
        return _Team(
            member, gov.team_tier(member.trusted, grants, now), gov.user_rules(member), usage, refused, checks_pending
        )

    return account(user, policy), account(proposed, new_policy)


@dataclass(frozen=True)
class _Scenario:
    policy: rec.PolicyRecord
    quotas: dict[dom.IdentityScope, dom.Quota]
    budgets: dict[dom.IdentityScope, dom.Budget]
    team: _Team | None
    limits: LocalLimits | None
    owners: dict[str, rec.UserRecord | None]

    def evaluate(
        self,
        svc: ControlPlaneService,
        job: rec.WorkloadRecord,
        accounting: _LeaseAccounting,
        cells: list[dom.CapacityCell],
        fleets: dict[str, str],
        exceptions: set[str],
        unknowns: set[str],
    ) -> _Obj:
        spec = job.spec
        owner = (
            self.team.user if self.team and self.team.user.subject == job.created_by else self.owners.get(job.created_by)
        )
        allowance = self.limits.resolve(owner, job.org_id, job.project_id, spec) if self.limits else BASELINE
        policy = allowance.policy(self.policy)
        core = scheduling.to_core_workload(job, policy)
        blocks = []
        try:
            svc._validate_workload_policy(spec, policy)
        except InputError:
            blocks.append("priority" if spec.intra_band_priority > policy.max_priority else "policy")
        # A pinned region and an alternatives list are mutually exclusive. None is unrestricted; [] is empty.
        regions = {spec.region} if spec.region else set(spec.allowed_regions)
        allowed = set(self.policy.allowed_regions)
        eligible = regions & allowed if regions and allowed else regions or allowed
        if regions and allowed and not eligible:
            blocks.append("region")
        if spec.allowed_accelerator_types and set(spec.allowed_accelerator_types).issubset(
            self.policy.denied_accelerator_types
        ):
            blocks.append("accelerator_type")
        if self.team:
            blocks.extend(self.team.blocks(job, fleets, exceptions, allowance))
        leased = bool(accounting.leases_for_workload(job.id))
        request = core.allocation_resources.scale(core.cell_group_count) if not leased else dom.ResourceVector()
        if dom.Scheduler._quota_infeasibility(core, request, accounting, self.quotas):
            blocks.append("quota")
        if self.budgets:
            if not any(b.hard_limit for b in self.budgets.values()):
                exceptions.add("Soft budgets do not block placement.")
            else:
                hours = request.scale(Decimal(core.estimated_duration_seconds) / 3600)
                cost = Decimal(0)
                if not leased:
                    candidates = [
                        c
                        for c in cells
                        if dom.Scheduler._static_cell_failure(core, core.allocation_resources, c) is None
                    ]
                    prices = [dom.Scheduler._cost(core, request, c)[1] for c in candidates if c.declares_prices]
                    if prices:
                        cost = min(prices)
                    elif candidates:
                        blocks.append("unpriced")
                        unknowns.add("Matching templates are unpriced; a hard budget excludes unpriced cells.")
                    else:
                        unknowns.add("Missing pool prices; only committed USD and resource hours checked.")
                if not dom.Scheduler._budget_allows(core.identity, cost, hours, accounting, self.budgets):
                    blocks.append("budget")
        return {
            "blocks": blocks,
            "eligible_regions": sorted(eligible) if regions or allowed else None,
            "revocable": core.revocable,
        }


def _templates(pools: list[rec.CapacityPoolRecord], workers: int) -> list[dom.CapacityCell]:
    cells = []
    for pool in pools:
        if pool.enabled and pool.max_cells:
            try:
                template = pool.make_cell("preview", worker_count=workers)
            except ValueError:
                continue  # Pool cannot create a cell of this width.
            cells.append(scheduling.to_core_cell(template.model_copy(update={"state": rec.CellState.READY})))
    return cells


async def preview_policy_change(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    scope = {"org_id": org, "project_id": project}
    svc.authorizer.require(p, rec.Permission.MANAGE_PROJECT, **scope)
    if "local_grant" in args:
        local = args["local_grant"]
        if len(args) != 1 or not isinstance(local, dict):
            raise McpToolError("Specify local_grant as an object without other patches or revisions", status=400)
        if local.keys() & scope.keys():
            raise McpToolError("Pass org_id and project_id outside local_grant", status=400)
        try:
            spec = LocalGrantSpec.model_validate({**local, **scope})
        except ValidationError as exc:
            raise McpToolError("Invalid local_grant: " + exc.errors()[0]["msg"], status=400) from None
        preview = await svc.preview_local_grant(p, spec)
        return {**preview, "applied": False}
    if "team" in args:
        svc.authorizer.require(p, rec.Permission.MANAGE_FLEET)
        if not svc.governance_enabled:
            raise McpToolError("Team governance is disabled", status=400)
    _validate(args)
    now = rec.utcnow()
    metadata = {**scope, "updated_by": p.subject}
    changes = args.get("changes", {})
    exceptions: set[str] = set()
    unknowns: set[str] = set()
    async with svc._read_session() as tx:
        policy = await tx.get_policy(org, project)
        quota = await tx.get_quota(org, project, None)
        budget = await tx.get_budget(org, project)
        records = {"changes": policy, "quota": quota, "budget": budget}
        revisions = {k: v.revision if v else None for k, v in records.items()}
        target = next((k for k in records if k in args), None)
        revision = revisions.get(target) if target else None
        if args.get("expected_revision", revision or 0) != (revision or 0):
            raise McpToolError(f"Stale {target} revision; refresh and preview again", status=409)
        policy = policy or rec.PolicyRecord(**metadata)
        try:
            proposed = rec.PolicyRecord.model_validate({**policy.model_dump(), **changes})
            new_quota = _quota_patch(quota, args["quota"], metadata) if "quota" in args else quota
            new_budget = budget
            if "budget" in args:
                patch = {**(budget.model_dump() if budget else metadata), **args["budget"]}
                if "accelerator_hour_limits" in args["budget"]:
                    hours = patch["accelerator_hour_limits"]
                    if not isinstance(hours, dict) or not hours:
                        raise McpToolError("Specify at least one accelerator-hour limit", status=400)
                    if budget:
                        patch["accelerator_hour_limits"] = {**budget.accelerator_hour_limits, **hours}
                new_budget = rec.BudgetRecord.model_validate(patch, strict=True)
            limits = await LocalLimits.load(tx, svc.authorizer, now=now) if svc.governance_enabled else None
            teams = (
                await _team_pair(tx, args["team"], now, limits, policy, proposed)
                if "team" in args and limits
                else (None, None)
            )
        except ValidationError as exc:
            raise McpToolError("Invalid patch: " + str(exc.errors()[0]["msg"]), status=400) from None
        jobs = await tx.list_workloads(**scope, states=_UNFINISHED)
        owners = {}
        if limits and limits.allowances:
            subjects = {w.created_by for w in jobs} & limits.subjects
            if teams[0]:
                subjects.discard(teams[0].user.subject)
            owners = {subject: await tx.get_user(subject) for subject in subjects}
        leases = await tx.list_leases(**scope, states=ACTIVE_LEASE_STATES)
        by_id = {w.id: w for w in jobs}
        if any(ls.workload_id not in by_id for ls in leases):
            raise McpToolError("Cannot account for active reservations; refresh the project snapshot", status=409)
        elastic_cells = {
            (ls.cell_id, ls.cell_generation)
            for ls in leases
            if by_id[ls.workload_id].spec.placement is dom.PlacementMode.ELASTIC
        }
        widths: dict[str, int] = {}
        if elastic_cells:
            widths = {c.id: c.worker_count for c in await tx.list_cells() if (c.id, c.generation) in elastic_cells}
            if len(widths) != len(elastic_cells):
                raise McpToolError("Incomplete elastic lease accounting; refresh the project snapshot", status=409)
        pools = await tx.list_capacity_pools() if new_budget or teams[0] else []
        q_grants = await tx.list_quota_grants(**scope) if svc.plane_id else []
        b_grants = await tx.list_budget_grants(**scope) if svc.plane_id else []
    diff = _diff(
        policy.model_dump(mode="json", include=set(changes)), proposed.model_dump(mode="json", include=set(changes))
    )
    result: _Obj = {
        **scope,
        "applied": False,
        "current_revision": revision,
        "revision_target": target,
        "revisions": revisions,
        "changes": diff,
    }
    conflicts: Counter[str] = Counter()
    if "quota" in args and new_quota:
        result["quota"] = _diff(
            {"limits": _limits(quota), "weight": quota.weight if quota else 1},
            {"limits": _limits(new_quota), "weight": new_quota.weight},
        )
        if "weight" in args["quota"]:
            unknowns.add("Quota weight affects queue ordering; no queue replay.")
    if "budget" in args and new_budget:
        keys = set(args["budget"])
        result["budget"] = _diff(budget.model_dump(include=keys) if budget else {}, new_budget.model_dump(include=keys))
    if teams[0] and teams[1]:
        keys = set(args["team"]) - {"subject"}
        result["team"] = _diff(teams[0].summary(keys), teams[1].summary(keys))
        if teams[0].tier is rec.TeamTier.ADMIN:
            exceptions.add("Active fleet-admin grant overrides the trusted flag.")
        if teams[1].rules.can_borrow is not None:
            exceptions.add("Explicit can_borrow overrides the tier default, never a hard cap.")
        if teams[1].rules.guaranteed_tpu_units and teams[1].rules.max_tpu_units is not None:
            if teams[1].rules.guaranteed_tpu_units > teams[1].rules.max_tpu_units:
                conflicts["guarantee_above_cap"] = 1
                exceptions.add("Guaranteed units exceed the hard cap; the hard cap still applies.")
    if changes.keys() & {"cross_region_transfer_policy", "cross_region_allow_multiregion"}:
        unknowns.add("Transfer checks require artifact locations and are not simulated.")
    accounting = _LeaseAccounting(
        (
            scheduling.to_core_lease(ls, by_id[ls.workload_id], landed_worker_count=widths.get(ls.cell_id))
            for ls in leases
        ),
        track_budgets=True,
    )
    fleets = {pool.id: pool.fleet_name for pool in pools}
    templates: dict[int, list[dom.CapacityCell]] = {}
    scenarios = []
    for pol, q, b, team in ((policy, quota, budget, teams[0]), (proposed, new_quota, new_budget, teams[1])):
        quotas = scheduling.federated_quotas(
            [q] if q else [],
            q_grants,
            plane_id=svc.plane_id,
            now=now,
            resource_names=(k for w in jobs for k in w.spec.gang.per_replica.custom),
        )
        budgets = scheduling.federated_budgets([b] if b else [], b_grants, plane_id=svc.plane_id, now=now)
        scenarios.append(
            _Scenario(pol, {q.scope: q for q in quotas}, {b.scope: b for b in budgets}, team, limits, owners)
        )
    project_scope = dom.IdentityScope(org, project)
    if effective := scenarios[1].budgets.get(project_scope):
        reserved = accounting.reserved_cost(project_scope)
        result["budget_status"] = {
            "spent_usd": str(effective.spent),
            "reserved_usd": str(reserved),
            "effective_limit_usd": str(effective.limit),
            "hard_limit": effective.hard_limit,
        }
        if not dom.Scheduler._budget_allows(
            dom.WorkloadIdentity(org, project, p.subject),
            Decimal(0),
            dom.ResourceVector(),
            accounting,
            scenarios[1].budgets,
        ):
            conflicts["budget_commitments"] = 1
    newly_blocked = []
    affected: Counter[str] = Counter()
    effects = []
    pending = 0
    for job in sorted(jobs, key=lambda w: w.id):
        if job.coordination_kind is not None:
            exceptions.add("Coordination records do not reserve resources and were skipped.")
            continue
        if job.spec.placement is dom.PlacementMode.ELASTIC and not accounting.leases_for_workload(job.id):
            unknowns.add("Elastic placement uses requested workers; actual split and landed lease widths may vary.")
        if not job.schedulable:
            exceptions.add("Gated workloads are rechecked hypothetically; approvals and dependencies are unchanged.")
        is_pending = job.state is rec.WorkloadState.PENDING
        pending += is_pending
        width = job.spec.worker_count
        if width not in templates:
            templates[width] = _templates(pools, width)
        before, after = (
            s.evaluate(svc, job, accounting, templates[width], fleets, exceptions, unknowns) for s in scenarios
        )
        if after["blocks"]:
            conflicts.update(after["blocks"])
            if is_pending and not before["blocks"]:
                newly_blocked.append(job.id)
            if not is_pending:
                exceptions.add("Existing active work is not evicted. Conflicts describe re-admission or reservations.")
        if before != after:
            affected[job.state.value] += 1
            if len(effects) < 50:
                effects.append({"workload_id": job.id, "state": job.state.value, "before": before, "after": after})
    result.update(
        pending_checked=pending,
        affected_workload_count=affected.total(),
        affected_by_state=dict(affected),
        newly_blocked=newly_blocked[:50],
        newly_blocked_count=len(newly_blocked),
        unresolved_conflicts=dict(conflicts),
        exceptions=sorted(exceptions),
        unknowns=sorted(unknowns),
        effects=effects,
        effects_truncated=len(effects) < affected.total(),
        basis="Independent project rechecks against active reservations and cheapest matching pool templates. "
        "No queue replay, eviction, org/principal quota, live placement or transfer check. "
        "Team rules only for the requested subject, using fleet-wide usage.",
    )
    while effects and not fits_result(result):
        del effects[len(effects) // 2 :]
        result["effects_truncated"] = True
    if not fits_result(result):
        raise McpToolError("Policy diff too large; preview fewer fields", status=400)
    return result
