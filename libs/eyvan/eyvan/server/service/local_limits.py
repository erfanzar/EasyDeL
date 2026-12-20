# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Resolve temporary account exceptions without modifying the persisted job or the scheduler."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from eyvan import records as rec
from eyvan.domain.governance import QuotaUnits, borrow_cap_refusal, requested_units, targeted_pool_ids, user_rules
from eyvan.domain.models import Infeasibility, InfeasibilityCode
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service.authz import Authorizer
from eyvan.server.service.state import TERMINAL_WORKLOAD_STATES


@dataclass(frozen=True, slots=True)
class LocalAllowance:
    delta: int = 0
    priority: int = 0

    def tpu_cap(self, cap: int | None) -> int | None:
        return None if cap is None else min(1_000_000, cap + self.delta)

    def priority_cap(self, priority: int) -> int:
        return max(priority, self.priority)

    def policy(self, policy: rec.PolicyRecord) -> rec.PolicyRecord:
        if self.priority <= policy.max_priority:
            return policy
        return policy.model_copy(update={"max_priority": self.priority})


BASELINE = LocalAllowance()
_Scope = tuple[str, str, str, str, str]


@dataclass(frozen=True, slots=True)
class LocalLimits:
    """One observation of grants, roles and pool ownership. Never cache across passes."""

    allowances: Mapping[_Scope, LocalAllowance]
    pools: Mapping[str, rec.CapacityPoolRecord]
    subjects: frozenset[str]
    admins: frozenset[str] = frozenset()
    disabled_scopes: frozenset[tuple[str, str]] = frozenset()

    @classmethod
    async def load(
        cls,
        tx: RepositorySession,
        authorizer: Authorizer,
        *,
        now: datetime,
        subject: str | None = None,
    ) -> LocalLimits:
        grants = await tx.list_local_grants(subject=subject)
        active = [g for g in grants if g.active_at(now)]
        subjects = frozenset(g.subject for g in grants)
        if not grants:
            return cls({}, {}, subjects)
        orgs = {org.id: org.enabled for org in await tx.list_organizations()}
        projects = {p.key: p.enabled for p in await tx.list_projects()}
        scopes = {(g.org_id, g.project_id) for g in grants}
        disabled = frozenset(
            key for key in scopes if not orgs.get(key[0], True) or not projects.get(key, key[0] not in orgs)
        )
        roles: dict[str, list[rec.RoleGrant]] = defaultdict(list)
        admins = set()
        for role in await tx.list_role_grants(subject=subject):
            if role.subject in subjects and role.active_at(now):
                roles[role.subject].append(role.grant)
                if role.grant.role is rec.Role.FLEET_ADMIN:
                    admins.add(role.subject)
        allowances: dict[_Scope, LocalAllowance] = {}
        for grant in active:
            if (grant.org_id, grant.project_id) in disabled:
                continue
            principal = rec.Principal(subject=grant.subject, grants=tuple(roles[grant.subject]))
            if not authorizer.allows(principal, rec.Permission.SUBMIT, org_id=grant.org_id, project_id=grant.project_id):
                continue
            key = (grant.subject, grant.org_id, grant.project_id, grant.fleet, grant.shape)
            prior = allowances.get(key, BASELINE)
            allowances[key] = LocalAllowance(
                max(prior.delta, grant.tpu_quota_delta), max(prior.priority, grant.priority_ceiling or 0)
            )
        pools = {p.id: p for p in await tx.list_capacity_pools()} if allowances else {}
        return cls(allowances, pools, subjects, frozenset(admins), disabled)

    def resolve(
        self,
        user: rec.UserRecord | None,
        org: str,
        project: str,
        spec: rec.WorkloadDefinition,
        *,
        cells: Iterable[rec.CellRecord] = (),
    ) -> LocalAllowance:
        # A generic selector, unverified alternative or mixed target cannot borrow even if
        # the primary pool happens to match. Never trust a client-supplied fleet label.
        if not self.allowances or user is None or user.disabled or not spec.required_labels.get(rec.POOL_LABEL):
            return BASELINE
        labels = spec.required_labels
        ids = targeted_pool_ids(spec)
        templates = rec.candidate_pool_templates(labels)
        if rec.POOL_ALTERNATES_LABEL in labels or rec.POOL_ALTERNATE_TEMPLATES_LABEL in labels:
            # The core scheduler relaxes combinations when lengths differ. Never let a
            # malformed or duplicate alternate turn a scoped exception into a wildcard.
            count = len(ids) - 1
            if not labels.get(rec.POOL_TEMPLATE_LABEL) or len(templates) != len(ids):
                return BASELINE
            for key in (rec.POOL_ALTERNATES_LABEL, rec.POOL_ALTERNATE_TEMPLATES_LABEL):
                entries = labels.get(key, "").split(",")
                if len(entries) != count or not all(v.strip() for v in entries):
                    return BASELINE
        elif rec.POOL_TEMPLATE_LABEL in labels and not labels[rec.POOL_TEMPLATE_LABEL]:
            return BASELINE
        scope = None
        for pid in ids:
            pool = self.pools.get(pid)
            if (
                pool is None
                or not pool.enabled
                or not pool.max_cells
                or pool.owner_org_id not in (None, org)
                or not pool.accelerator_type
                or (spec.accelerator_type and spec.accelerator_type != pool.accelerator_type)
                or (user.allowed_fleets is not None and pool.fleet_name not in user.allowed_fleets)
                or (templates.get(pid) and templates[pid] != pool.template_fingerprint)
            ):
                return BASELINE
            target = (user.subject, org, project, pool.fleet_name, pool.accelerator_type)
            if scope is not None and target != scope:
                return BASELINE
            scope = target
        for cell in cells:
            if (
                not cell.pool_id
                or cell.pool_id not in ids
                or cell.accelerator_type != self.pools[cell.pool_id].accelerator_type
                or cell.labels.get(rec.POOL_TEMPLATE_LABEL) != self.pools[cell.pool_id].template_fingerprint
            ):
                return BASELINE
        return self.allowances.get(scope, BASELINE) if scope else BASELINE

    def planning_record(self, job: rec.WorkloadRecord, owner: rec.UserRecord | None) -> rec.WorkloadRecord:
        """Constrain unversioned, single-pool requests to the same template checked at commit."""
        labels = job.spec.required_labels
        if (
            job.state is not rec.WorkloadState.PENDING
            or rec.POOL_TEMPLATE_LABEL in labels
            or self.resolve(owner, job.org_id, job.project_id, job.spec) == BASELINE
        ):
            return job
        pool = self.pools[labels[rec.POOL_LABEL]]
        pinned = {**labels, rec.POOL_TEMPLATE_LABEL: pool.template_fingerprint}
        return job.model_copy(update={"spec": job.spec.model_copy(update={"required_labels": pinned})})

    def refusals(
        self,
        workloads: Iterable[rec.WorkloadRecord],
        users: Sequence[rec.UserRecord],
        policies: Sequence[rec.PolicyRecord],
        *,
        target: str | None = None,
        cells: Sequence[rec.CellRecord] = (),
    ) -> dict[str, Infeasibility]:
        """Debit live jobs first, then older eligible requests. Never persist a hold on expiry.

        Checking *every* pending job against the sum of *all* pending jobs would make
        a queue above its restored baseline deadlock. A rejected job claims no units.
        """
        if not self.subjects:
            return {}
        owners = {u.subject: u for u in users}
        rules = {u.subject: user_rules(u) for u in users if u.subject in self.subjects}
        ceilings = {(p.org_id, p.project_id): p.max_priority for p in policies}
        used: dict[str, QuotaUnits] = defaultdict(QuotaUnits)
        pending = []
        for job in workloads:
            if (
                job.created_by not in self.subjects
                or job.coordination_kind is not None
                or job.state in TERMINAL_WORKLOAD_STATES
            ):
                continue
            if job.state is rec.WorkloadState.PENDING:
                pending.append(job)
            else:
                used[job.created_by] += requested_units(job.spec)
        blocked = {}
        for job in sorted(pending, key=lambda w: (w.created_at, w.id)):
            owner = owners.get(job.created_by)
            allowance = self.resolve(
                owner, job.org_id, job.project_id, job.spec, cells=cells if target == job.id else ()
            )
            priority = allowance.priority_cap(ceilings.get((job.org_id, job.project_id), 1000))
            if owner is None or owner.disabled:
                blocked[job.id] = Infeasibility(job.id, InfeasibilityCode.HARD_CONSTRAINT, "Team account unavailable")
            elif (job.org_id, job.project_id) in self.disabled_scopes:
                blocked[job.id] = Infeasibility(job.id, InfeasibilityCode.HARD_CONSTRAINT, "Project unavailable")
            elif job.spec.intra_band_priority > priority:
                blocked[job.id] = Infeasibility(
                    job.id,
                    InfeasibilityCode.HARD_CONSTRAINT,
                    f"Current priority ceiling is {priority}; check temporary grants",
                )
            else:
                units = requested_units(job.spec)
                base = rules[owner.subject]
                caps = replace(base, max_tpu_units=allowance.tpu_cap(base.max_tpu_units))
                tier = rec.TeamTier.TRUSTED if owner.trusted else rec.TeamTier.USER
                if owner.subject in self.admins:
                    tier = rec.TeamTier.ADMIN
                prior = used[owner.subject]
                refusal = caps.cap_refusal(prior, units) or borrow_cap_refusal(base, tier, prior, units)
                if refusal:
                    blocked[job.id] = Infeasibility(job.id, InfeasibilityCode.QUOTA_EXCEEDED, refusal)
                else:
                    used[owner.subject] += units
        return blocked
