# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One read-only decision procedure for preview, discovery and locked admission."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal

from eyvan import records as rec
from eyvan.capacity.automatic import overlaps_automatic_quota
from eyvan.capacity.hardware_catalog import shape_for
from eyvan.capacity.intent import CapacityDecision, CapacityIntent
from eyvan.server.service import scheduling
from eyvan.server.service._control_plane import shared as s

_RESERVED = frozenset(
    {
        rec.POOL_LABEL,
        rec.POOL_TEMPLATE_LABEL,
        rec.WORKER_COUNT_LABEL,
        s.cap_plan.POOL_ALTERNATES_LABEL,
        s.cap_plan.POOL_ALTERNATE_TEMPLATES_LABEL,
        "eyvan_fleet",
    }
)


async def legacy_pools(tx: s.RepositorySession, *, fleet_name: str | None = None) -> list[rec.CapacityPoolRecord]:
    """Unreviewed submissions must neither target nor advertise automatic capacity."""
    pools = await tx.list_capacity_pools(fleet_name=fleet_name)
    return [p for p in pools if p.enabled and not scheduling.automatic(p)]


def require_review(capacity: CapacityIntent | None, fingerprint: str | None) -> None:
    if capacity is None:
        if fingerprint is not None:
            raise s.InputError("capacity_fingerprint requires a capacity intent")
    elif not fingerprint:
        raise s.InputError("Review capacity first and supply its capacity_fingerprint")


def check_overrides(metadata: s.tp.Mapping[str, str]) -> None:
    if _RESERVED.intersection(metadata):
        raise s.InputError("Capacity placement labels are server-owned")


def pin_command(
    spec: rec.WorkloadDefinition, pool: rec.CapacityPoolRecord, intent: CapacityIntent
) -> rec.WorkloadDefinition:
    """Narrow compatible constraints without reconstructing the caller's execution or policy."""
    check_overrides(spec.metadata)
    check_overrides(spec.required_labels)
    check_overrides(spec.preferred_labels)
    # ResourceGang's schema default reserves one CPU and GiB. It is not a
    # user constraint on TPU-only declarations with no host dimensions.
    amounts = {} if spec.gang == rec.ResourceGang() else rec.resource_quantities(spec.gang.per_replica)
    available = rec.resource_quantities(pool.allocatable)
    if (
        not isinstance(spec.execution, rec.CommandExecution)
        or spec.backend_options
        or spec.tpu_chips
        or spec.additional_capacity_classes
        or spec.cell_group_count != 1
        or spec.gang.replicas != 1
        or spec.placement != s.PlacementMode.ATOMIC
        or spec.required_executor not in (None, pool.executor)
        or spec.provider not in (None, pool.provider)
        or spec.region not in (None, pool.region)
        or spec.accelerator_type not in (None, pool.accelerator_type)
        or (spec.allowed_regions and pool.region not in spec.allowed_regions)
        or (spec.allowed_accelerator_types and pool.accelerator_type not in spec.allowed_accelerator_types)
        or (spec.allowed_zones and intent.zone not in spec.allowed_zones)
        or ("capacity_class" in spec.model_fields_set and spec.capacity_class != intent.capacity_class)
        or ("worker_count" in spec.model_fields_set and spec.worker_count != intent.pods)
        or (
            "estimated_duration_seconds" in spec.model_fields_set
            and spec.estimated_duration_seconds != intent.estimated_duration_seconds
        )
        or spec.gang.per_replica.tpu not in (0, pool.allocatable.tpu)
        or any(amount > available.get(key, 0) for key, amount in amounts.items())
        or any(pool.topology.get(k) != v for k, v in spec.gang.required_topology.items())
        or any(pool.labels.get(k) != v for k, v in spec.required_labels.items())
    ):
        raise s.InputError("Workload constraints conflict with reviewed whole-TPU placement")
    labels = {rec.POOL_LABEL: pool.id, rec.POOL_TEMPLATE_LABEL: pool.template_fingerprint}
    return rec.WorkloadDefinition.model_validate(
        {
            **spec.model_dump(),
            "gang": rec.ResourceGang(per_replica=pool.allocatable, required_topology=pool.topology),
            "metadata": {**spec.metadata, **labels},
            "required_labels": {**spec.required_labels, **labels, rec.WORKER_COUNT_LABEL: str(intent.pods)},
            "required_executor": pool.executor,
            "provider": pool.provider,
            "region": pool.region,
            "accelerator_type": pool.accelerator_type,
            "capacity_class": intent.capacity_class,
            "allowed_regions": (),
            "allowed_accelerator_types": (),
            "allowed_zones": (intent.zone,),
            "estimated_duration_seconds": intent.estimated_duration_seconds,
            "worker_count": intent.pods,
            "worker_resource_scope": rec.WorkerResourceScope.PER_WORKER,
        }
    )


@dataclass(frozen=True)
class Resolution:
    decision: CapacityDecision
    pool: rec.CapacityPoolRecord | None = None
    # An equivalent concurrent first insert turns would_create into reuse, never the reverse.
    creation_fingerprint: str | None = None
    quota_expires_at: datetime | None = None

    def require_fresh_quota(self) -> None:
        if self.quota_expires_at is None or s.utcnow() > self.quota_expires_at:
            raise s.ConflictError("Quota evidence expired during admission; review capacity again")

    def reviewed_pool(self, fingerprint: str | None) -> rec.CapacityPoolRecord:
        if (
            self.pool is None
            or not fingerprint
            or fingerprint not in (self.decision.fingerprint, self.creation_fingerprint)
        ):
            raise s.ConflictError("Capacity review is stale or blocked; review again before submitting")
        return self.pool


@dataclass(frozen=True)
class CapacityView:
    org_id: str
    project_id: str
    subject: str
    intent: CapacityIntent
    policy: rec.PolicyRecord | None
    allowed_fleets: tuple[str, ...] | None
    pools: list[rec.CapacityPoolRecord]
    budget: rec.BudgetRecord | None
    reservations: list[rec.LeaseRecord]
    automatic_submit: bool

    def blocked(self, reason: str, candidates: tuple[str, ...] = ()) -> Resolution:
        return Resolution(
            CapacityDecision(
                **self.intent.model_dump(), decision="blocked", blocking_reasons=(reason,), candidates=candidates
            )
        )

    def _visible(self, pool: rec.CapacityPoolRecord) -> bool:
        return (
            pool.owner_org_id in (None, self.org_id)
            and pool.automatic_project_id in (None, self.project_id)
            and (self.automatic_submit or not scheduling.automatic(pool))
            and (self.allowed_fleets is None or pool.fleet_name in self.allowed_fleets)
        )

    def _matches(self, pool: rec.CapacityPoolRecord) -> bool:
        intent = self.intent
        return (
            self._visible(pool)
            and intent.fleet_name in (None, pool.fleet_name)
            and pool.accelerator_type == intent.accelerator_type
            and pool.zone == intent.zone
            and pool.capacity_class == intent.capacity_class
        )

    def _over_budget(self, cell: rec.CellRecord, hours: Decimal, cost: float) -> bool:
        budget = self.budget
        if budget is None or not budget.hard_limit:
            return False
        if s.costing.total(budget.spent, cost, *(r.reserved_cost for r in self.reservations)) > budget.limit:
            return True
        quantities = rec.resource_quantities(cell.allocatable)
        held = [rec.resource_quantities(r.resource_hours_reserved) for r in self.reservations]
        return any(
            s.costing.total(
                budget.accelerator_hours_spent.get(k, 0),
                s.costing.cost_for_hours(quantities.get(k, 0), hours),
                *(r.get(k, 0) for r in held),
            )
            > limit
            for k, limit in budget.accelerator_hour_limits.items()
        )

    def overlaps(self, target: rec.CapacityPoolRecord) -> dict[str, str]:
        """Fence the declarations checked by the provider while fetching its live balance."""
        return {
            p.id: s._fingerprint({**s._pool_declaration(p), "demand_below_supply_since": None})
            for p in self.pools
            if overlaps_automatic_quota(target, p)
        }

    def _approved_member(self, pool: rec.CapacityPoolRecord, automatic) -> bool:
        return (
            automatic is not None
            and pool.owner_org_id == self.org_id
            and pool.automatic_project_id == self.project_id
            and bool(pool.automatic_policy_id)
            and automatic.allows(pool, self.org_id, self.project_id)
        )

    def _quote(self, pool: rec.CapacityPoolRecord, automatic) -> tuple[float, float] | str:
        intent = self.intent
        if not pool.enabled or not pool.max_cells:
            return "pool_disabled"
        if scheduling.automatic(pool) and not self._approved_member(pool, automatic):
            return "automatic_capacity_disabled"
        shape = shape_for(intent.accelerator_type)
        if (
            pool.provider != "gcp"
            or pool.capacity_backend not in {"gcp-tpu", "gcp-attach"}
            or pool.region != intent.zone.rpartition("-")[0]
            or pool.labels.get("eyvan_resource_kind", "tpu") != "tpu"
            or pool.capacity.gpu
            or pool.allocatable.gpu
            or not pool.capacity.tpu
            or pool.capacity.tpu != pool.allocatable.tpu
            or (
                shape is not None
                and (shape.chips != pool.capacity.tpu or (intent.pods > 1 and not shape.multislice_capable))
            )
            or (intent.pods > 1 and not pool.hosts_multi_worker_cells)
            or (pool.max_replica_resources is not None and pool.max_replica_resources != pool.allocatable)
            or intent.pods > pool.max_cells
            or (pool.quota_limit is not None and intent.pods * (pool.quota_units_per_cell or 0) > pool.quota_limit)
            or (pool.max_hold_s is not None and intent.estimated_duration_seconds > pool.max_hold_s)
        ):
            return "incompatible_pool"
        if intent.python and intent.python != pool.runtime.python:
            return "python_mismatch"
        price = s.accelerator_unit_price(pool.unit_prices, capacity=pool.capacity)
        if not price or price[1] <= 0:
            return "unknown_price"
        try:
            cell = pool.make_cell("capacity-review", worker_count=intent.pods)
            hourly = cell.hourly_cost()
            hours = Decimal(intent.estimated_duration_seconds) / 3600
            cost = s.costing.cost_for_hours(hourly, hours)
            if self._over_budget(cell, hours, cost):
                return "budget_exceeded"
        except ValueError:
            return "incompatible_pool"
        return hourly, cost

    def _selected(self, pool: rec.CapacityPoolRecord, quote: tuple[float, float], *, create: bool) -> Resolution:
        binding = {
            "actor": self.subject,
            "org_id": self.org_id,
            "project_id": self.project_id,
            "intent": self.intent.model_dump(mode="json"),
            "policy": s._fingerprint(self.policy) if self.policy else None,
            "pool": pool.model_dump(
                mode="json", exclude={"created_at", "updated_at", "initialized_at", "demand_below_supply_since"}
            ),
        }
        fingerprint = s._fingerprint({**binding, "create": create})
        equivalent = (
            s._fingerprint({**binding, "create": True}) if pool.automatic_policy_id and pool.generation == 1 else None
        )
        decision = CapacityDecision(
            **{**self.intent.model_dump(), "fleet_name": pool.fleet_name},
            decision="would_create" if create else "reuse",
            pool_id=pool.id,
            fingerprint=fingerprint,
            hourly_cost_usd=quote[0],
            estimated_cost_usd=quote[1],
        )
        return Resolution(decision, pool, equivalent)

    def select(self, automatic, proposal: rec.CapacityPoolRecord | None = None) -> Resolution | None:
        """None means discovery is permitted and necessary. All other outcomes are final."""
        intent = self.intent
        if not intent.estimated_duration_seconds or not s.parse_tpu_accelerator_type(intent.accelerator_type):
            return self.blocked("invalid_capacity")
        policy = self.policy
        if policy and (
            (policy.allowed_providers and "gcp" not in policy.allowed_providers)
            or (policy.allowed_regions and intent.zone.rpartition("-")[0] not in policy.allowed_regions)
            or (policy.allowed_capacity_classes and intent.capacity_class not in policy.allowed_capacity_classes)
            or intent.accelerator_type in policy.denied_accelerator_types
        ):
            return self.blocked("project_policy")
        matches = [p for p in self.pools if self._matches(p)]
        if matches:
            eligible = []
            refusals = set()
            for pool in matches:
                quote = self._quote(pool, automatic)
                if isinstance(quote, str):
                    refusals.add(quote)
                else:
                    eligible.append((pool, quote))
            if not eligible:
                return self.blocked(min(refusals))
            if len(eligible) > 1:
                return self.blocked("ambiguous_capacity", tuple(sorted(p.id for p, _ in eligible)))
            return self._selected(*eligible[0], create=False)
        if intent.fleet_name:
            return self.blocked("no_matching_pool")
        if not self.automatic_submit:
            return self.blocked("automatic_capacity_disabled")
        fleet = automatic.fleet_name(self.org_id, self.project_id, intent) if automatic else None
        if not fleet or (self.allowed_fleets is not None and fleet not in self.allowed_fleets):
            return self.blocked("automatic_capacity_disabled")
        # A generated fleet may not absorb operator declarations, even disabled
        # ones. Check the namespace both before discovery and under its lock.
        if any(p.fleet_name == fleet and not self._approved_member(p, automatic) for p in self.pools):
            return self.blocked("automatic_capacity_disabled")
        if proposal is None:
            return None
        if (
            not self._matches(proposal)
            or proposal.fleet_name != fleet
            or not proposal.automatic_policy_id
            or proposal.initial_target
            or proposal.warm_windows
            or proposal.generation != 1
            or any(p.id == proposal.id for p in self.pools)
        ):
            return self.blocked("invalid_proposal")
        quote = self._quote(proposal, automatic)
        if isinstance(quote, str):
            return self.blocked(quote)
        peers = [p for p in self.pools if proposal.quota_group and p.quota_group == proposal.quota_group]
        try:
            rec.validate_capacity_pool_quota_groups([*peers, proposal])
        except ValueError:
            return self.blocked("quota_group_conflict")
        return self._selected(proposal, quote, create=True)

    async def resolve(self, automatic) -> Resolution:
        if result := self.select(automatic):
            return result
        try:
            proposal, expires_at = await automatic.propose(self.org_id, self.project_id, self.intent, self.pools)
        except ValueError as exc:
            reason = str(exc)
            return self.blocked(reason if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,79}", reason) else "discovery_failed")
        selected = self.select(automatic, proposal) or self.blocked("invalid_proposal")
        return replace(selected, quota_expires_at=expires_at)
