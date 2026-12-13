# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Federation records and exact budget/quota grant headroom arithmetic."""

from __future__ import annotations

import math
import typing as tp
from datetime import datetime
from decimal import Decimal, localcontext

from pydantic import Field, model_validator

from eyvan._internal.compat import StrEnum
from eyvan.records import CanonicalResourceLimits, EyvanModel, ResourceLimits, resource_quantities, utcnow

_QUOTA_PRECISION = 2048
_MONEY_PRECISION = 2048


class GrantState(StrEnum):
    """Lifecycle of one budget or quota grant."""

    ACTIVE = "active"
    REVOKED = "revoked"
    EXPIRED = "expired"


class PlanePeerRecord(EyvanModel):
    """Explicitly registered peer control plane."""

    plane_id: str = Field(min_length=1, max_length=128)
    endpoint: str = Field(min_length=1, max_length=512)
    description: str = Field(default="", max_length=512)
    enabled: bool = True
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def validate_peer(self) -> PlanePeerRecord:
        if not self.plane_id.strip():
            raise ValueError("plane id must not be blank")
        if not self.endpoint.startswith(("http://", "https://")):
            raise ValueError("plane endpoint must be an http(s) URL")
        return self


class BudgetGrantRecord(EyvanModel):
    """Time-bounded budget slice issued by a home plane to a peer."""

    id: str = Field(min_length=1, max_length=96)
    org_id: str = Field(min_length=1, max_length=128)
    project_id: str = Field(min_length=1, max_length=128)
    home_plane_id: str = Field(min_length=1, max_length=128)
    grantee_plane_id: str = Field(min_length=1, max_length=128)
    amount: float = Field(ge=0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    state: GrantState = GrantState.ACTIVE
    issued_at: datetime = Field(default_factory=utcnow)
    expires_at: datetime
    reported_spend: float = Field(default=0.0, ge=0)
    reported_at: datetime | None = None

    @model_validator(mode="after")
    def validate_grant(self) -> BudgetGrantRecord:
        if self.currency != "USD":
            raise ValueError("Eyvan v0 budgets support only USD")
        if self.home_plane_id == self.grantee_plane_id:
            raise ValueError("a plane does not grant budget to itself; it holds the limit directly")
        if self.expires_at <= self.issued_at:
            raise ValueError("a budget grant must expire after it is issued")
        return self

    def active_at(self, moment: datetime) -> bool:
        return self.state is GrantState.ACTIVE and moment < self.expires_at


class QuotaGrantRecord(EyvanModel):
    """Time-bounded capacity quota slice issued by a home plane to a peer."""

    id: str = Field(min_length=1, max_length=96)
    org_id: str = Field(min_length=1, max_length=128)
    project_id: str = Field(min_length=1, max_length=128)
    home_plane_id: str = Field(min_length=1, max_length=128)
    grantee_plane_id: str = Field(min_length=1, max_length=128)
    limits: CanonicalResourceLimits
    state: GrantState = GrantState.ACTIVE
    issued_at: datetime = Field(default_factory=utcnow)
    expires_at: datetime

    @model_validator(mode="after")
    def validate_grant(self) -> QuotaGrantRecord:
        if self.home_plane_id == self.grantee_plane_id:
            raise ValueError("a plane does not grant quota to itself; it holds the limit directly")
        if self.expires_at <= self.issued_at:
            raise ValueError("a quota grant must expire after it is issued")
        if not any(qty > 0 for qty in resource_quantities(self.limits).values()):
            raise ValueError("a quota grant must carry a positive quantity in at least one dimension")
        return self

    def active_at(self, moment: datetime) -> bool:
        return self.state is GrantState.ACTIVE and moment < self.expires_at


def _project_float(exact: Decimal, *, round_up: bool) -> float:
    projected = float(exact)
    if round_up and Decimal(str(projected)) < exact:
        return math.nextafter(projected, math.inf)
    if not round_up and Decimal(str(projected)) > exact:
        return math.nextafter(projected, 0.0)
    return projected


def _outstanding_quota_exact(grants: tp.Sequence[QuotaGrantRecord], *, now: datetime) -> dict[str, Decimal]:
    totals: dict[str, Decimal] = {}
    with localcontext(prec=_QUOTA_PRECISION):
        for grant in grants:
            for name, qty in resource_quantities(grant.limits).items():
                totals[name] = totals.get(name, Decimal(0)) + Decimal(str(qty))
    return totals


def outstanding_quota(grants: tp.Sequence[QuotaGrantRecord], *, now: datetime) -> dict[str, float]:
    """Return conservative upward-projected retained peer quota rights."""

    return {k: _project_float(v, round_up=True) for k, v in _outstanding_quota_exact(grants, now=now).items()}


def _quota_headroom_exact(
    limits: ResourceLimits,
    grants: tp.Sequence[QuotaGrantRecord],
    *,
    now: datetime,
    local_usage: tp.Mapping[str, Decimal] | None = None,
    replacing: str | None = None,
) -> dict[str, Decimal]:
    committed = _outstanding_quota_exact(grants, now=now)
    usage = local_usage or {}
    with localcontext(prec=_QUOTA_PRECISION):
        return {
            name: max(Decimal(0), Decimal(str(qty)) - committed.get(name, Decimal(0)) - usage.get(name, Decimal(0)))
            for name, qty in resource_quantities(limits).items()
        }


def quota_headroom(
    limits: ResourceLimits,
    grants: tp.Sequence[QuotaGrantRecord],
    *,
    now: datetime,
    replacing: str | None = None,
) -> dict[str, float]:
    """Return conservative downward-projected grantable quota headroom."""

    return {
        k: _project_float(v, round_up=False)
        for k, v in _quota_headroom_exact(limits, grants, now=now, replacing=replacing).items()
    }


def exceeds_quota_headroom(requested: ResourceLimits, headroom: tp.Mapping[str, float]) -> tuple[str, ...]:
    """Return sorted dimensions where ``requested`` exceeds ``headroom``."""

    return tuple(sorted(name for name, qty in resource_quantities(requested).items() if qty > headroom.get(name, 0.0)))


def _sum_money(values: tp.Iterable[float | Decimal]) -> Decimal:
    with localcontext(prec=_MONEY_PRECISION):
        return sum((Decimal(str(v)) for v in values), Decimal(0))


def _retained_budget_authority(grants: tp.Sequence[BudgetGrantRecord]) -> Decimal:
    return _sum_money(max(Decimal(str(g.amount)), Decimal(str(g.reported_spend))) for g in grants)


def outstanding_total(grants: tp.Sequence[BudgetGrantRecord], *, now: datetime) -> float:
    """Return full retained monetary authority across all grants."""

    return float(_retained_budget_authority(grants))


def _issuable_amount_exact(
    limit: float,
    grants: tp.Sequence[BudgetGrantRecord],
    *,
    now: datetime,
    local_spent: float = 0.0,
    local_reserved: Decimal = Decimal(0),
    replacing: str | None = None,
) -> Decimal:
    with localcontext(prec=_MONEY_PRECISION):
        return max(
            Decimal(0),
            Decimal(str(limit)) - _retained_budget_authority(grants) - Decimal(str(local_spent)) - local_reserved,
        )


def issuable_amount(
    limit: float,
    grants: tp.Sequence[BudgetGrantRecord],
    *,
    now: datetime,
    local_spent: float = 0.0,
    local_reserved: Decimal = Decimal(0),
    replacing: str | None = None,
) -> float:
    """Return conservative downward-projected issuable budget headroom."""

    return _project_float(
        _issuable_amount_exact(
            limit, grants, now=now, local_spent=local_spent, local_reserved=local_reserved, replacing=replacing
        ),
        round_up=False,
    )


def federated_spend(local_spent: float, grants: tp.Sequence[BudgetGrantRecord]) -> float:
    """Return total reported spend across local and peer planes."""

    return float(local_spent + sum(g.reported_spend for g in grants))


__all__ = (
    "BudgetGrantRecord",
    "GrantState",
    "PlanePeerRecord",
    "QuotaGrantRecord",
    "exceeds_quota_headroom",
    "federated_spend",
    "issuable_amount",
    "outstanding_quota",
    "outstanding_total",
    "quota_headroom",
)
