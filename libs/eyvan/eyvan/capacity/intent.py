# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Public hardware intent and the non-secret result of one placement preview."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from eyvan import records as rec

_Component = Annotated[str, Field(pattern=r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")]


class CapacityIntent(rec.EyvanModel):
    """An exact request, never a provider configuration or permission to manage a fleet."""

    accelerator_type: _Component
    zone: _Component
    capacity_class: rec.CapacityClass
    pods: int = Field(default=1, ge=1, le=rec.MAX_GCP_TPU_MULTISLICE_WORKERS, strict=True)
    fleet_name: _Component | None = None
    python: str | None = Field(default=None, pattern=r"^[0-9]{1,2}\.[0-9]{1,2}$")
    estimated_duration_seconds: int = Field(default=3600, ge=0, le=2**63 - 1, strict=True)


class CapacityDecision(CapacityIntent):
    """Snapshot of a target and its estimated rate. It does not reserve anything."""

    decision: Literal["reuse", "would_create", "blocked"]
    pool_id: str | None = None
    fingerprint: str | None = None
    blocking_reasons: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    hourly_cost_usd: float | None = Field(default=None, ge=0)
    supply_guaranteed: Literal[False] = False
