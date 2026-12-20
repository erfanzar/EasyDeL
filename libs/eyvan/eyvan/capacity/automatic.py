# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compile a single operator-authorized Spot TPU pool. Never apply or provision it."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from eyvan import records as rec
from eyvan.capacity.autoscale import (
    DEFAULT_AUTOSCALE_CACHE_ROOT,
    AutoscaleZoneRequest,
    QueueAdmissionDenialCache,
    QueueAdmissionDenialKey,
    QuotaSnapshot,
    TpuProfile,
    TpuQuotaDiscovery,
    generate_zone_autoscale_config,
    resolve_queued_tpu_profile,
    validate_gcp_project_id,
)
from eyvan.capacity.fleet_config import MAX_POOL_WORKERS, validate_fleet_name
from eyvan.capacity.intent import CapacityIntent
from eyvan.capacity.providers.gcp.quota_discovery import TpuQuotaAvailability
from eyvan.capacity.providers.gcp.tpu_zone_policy import documented_tpu_zone_exclusion
from eyvan.domain.accelerators import accelerator_generation

_DISCOVERY_TIMEOUT_S = 25.0
_MAX_QUOTA_AGE_S = 300
_Scope = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^\S+$")]
_Zone = Annotated[str, Field(max_length=63, pattern=r"^[a-z][a-z0-9-]*[0-9]-[a-z]$")]
_Shape = Annotated[str, Field(max_length=63, pattern=r"^(v|tpu)[0-9][a-z0-9]*-[1-9][0-9]*$")]


class _UnitPrices(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True, hide_input_in_errors=True)

    tpu: float = Field(gt=0)
    cpu: float | None = Field(default=None, ge=0)
    memory_gib: float | None = Field(default=None, ge=0)


class AutomaticCapacityProfile(BaseModel):
    """One trusted tenant and GCP identity, with a ceiling per zone/generation quota group."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, hide_input_in_errors=True)

    org_id: _Scope
    project_id: _Scope
    provider_project: str
    provider_account: str = Field(max_length=320, pattern=r"^[a-zA-Z0-9._+%-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
    fleet_prefix: str = Field(max_length=63)
    zones: tuple[_Zone, ...] = Field(min_length=1)
    accelerator_types: tuple[_Shape, ...] = Field(min_length=1)
    runtime_python: str = Field(pattern=r"^3\.(11|12|13)$")
    agent_endpoint: str = Field(pattern=r"^https?://[^\s\\?#@]+$")
    max_workers: int = Field(strict=True, gt=0, le=MAX_POOL_WORKERS)
    quota_limit: int = Field(strict=True, gt=0, le=2**63 - 1)
    unit_prices: _UnitPrices
    idle_timeout_s: float = Field(strict=True, ge=0)

    @field_validator("provider_project")
    @classmethod
    def _project(cls, value: str) -> str:
        return validate_gcp_project_id(value)

    @field_validator("fleet_prefix")
    @classmethod
    def _prefix(cls, value: str) -> str:
        return validate_fleet_name(value)

    @field_validator("agent_endpoint")
    @classmethod
    def _endpoint(cls, value: str) -> str:
        route = HttpUrl(value)
        if route.scheme != "https" and route.host not in {"localhost", "127.0.0.1", "[::1]"}:
            raise ValueError("agent_https_required")
        return value

    @field_validator("zones", "accelerator_types")
    @classmethod
    def _canonical(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(set(values)))

    @property
    def policy_id(self) -> str:
        document = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(document.encode()).hexdigest()

    def _request(self, zone: str, accelerator_type: str, pods: int) -> AutoscaleZoneRequest:
        if zone not in self.zones or accelerator_type not in self.accelerator_types:
            raise ValueError("target_not_allowed")
        shape = resolve_queued_tpu_profile(accelerator_type).profile
        if shape is None or documented_tpu_zone_exclusion(zone=zone, accelerator_type=accelerator_type):
            raise ValueError("unsupported_shape")
        if not 1 <= pods <= self.max_workers or pods * shape.quota_tpus_per_worker > self.quota_limit:
            raise ValueError("quota_insufficient")
        return AutoscaleZoneRequest(
            project=self.provider_project,
            zone=zone,
            profiles=(shape,),
            fleet_prefix=self.fleet_prefix,
            runtime_python=self.runtime_python,
            min_workers=0,
            max_workers=self.max_workers,
        )

    def _compile(self, request: AutoscaleZoneRequest) -> rec.CapacityPoolRecord:
        # The planner subtracts live workers from this group budget. A transient free balance
        # here would double-charge them and change the persisted template on every reading.
        shape = request.profiles[0]
        budget = QuotaSnapshot(
            zone=request.zone,
            generation=shape.generation,
            accelerator_type=shape.accelerator_type,
            quota_tpus=self.quota_limit,
            available_tpus=self.quota_limit,
        )
        try:
            generated = generate_zone_autoscale_config(request, quotas=(budget,))
            (payload,) = generated.config.pool_payloads()
            return rec.CapacityPoolRecord.model_validate(
                {
                    **payload,
                    "agent_endpoint": self.agent_endpoint,
                    "provider_account": self.provider_account,
                    "owner_org_id": self.org_id,
                    "automatic_project_id": self.project_id,
                    "automatic_policy_id": self.policy_id,
                    "unit_prices": self.unit_prices.model_dump(exclude_none=True),
                    "idle_timeout_s": self.idle_timeout_s,
                }
            )
        except ValueError:
            raise ValueError("template_invalid") from None


def overlaps_automatic_quota(candidate: rec.CapacityPoolRecord, pool: rec.CapacityPoolRecord) -> bool:
    """Whether another declaration touches this automatic Spot TPU pool's budget."""
    if candidate.quota_group is not None and pool.quota_group == candidate.quota_group:
        return True
    # GCP balances can include a regional limit; different accounts do not isolate it.
    return (
        pool.provider == "gcp"
        and pool.provider_project == candidate.provider_project
        and pool.capacity_class is rec.CapacityClass.SPOT
        and (pool.zone == candidate.zone or pool.region == candidate.region)
        and (generation := accelerator_generation(candidate.accelerator_type or "")) is not None
        and accelerator_generation(pool.accelerator_type or "") == generation
    )


class AutomaticCapacity:
    """Pure identity/template checks plus an explicitly asynchronous, read-only proposal gate."""

    def __init__(self, profile: AutomaticCapacityProfile | None, discovery: TpuQuotaDiscovery):
        self.profile = profile
        self._discovery = discovery

    def _scope(self, org_id: str, project_id: str) -> AutomaticCapacityProfile:
        if self.profile is None:
            raise ValueError("profile_missing")
        if (org_id, project_id) != (self.profile.org_id, self.profile.project_id):
            raise ValueError("scope_not_allowed")
        return self.profile

    def _target(
        self, org_id: str, project_id: str, capacity: CapacityIntent
    ) -> tuple[AutomaticCapacityProfile, AutoscaleZoneRequest]:
        profile = self._scope(org_id, project_id)
        if capacity.fleet_name is not None:
            raise ValueError("explicit_fleet")
        if capacity.capacity_class is not rec.CapacityClass.SPOT:
            raise ValueError("spot_required")
        if capacity.python is not None and capacity.python != profile.runtime_python:
            raise ValueError("runtime_mismatch")
        return profile, profile._request(capacity.zone, capacity.accelerator_type, capacity.pods)

    def fleet_name(self, org_id: str, project_id: str, capacity: CapacityIntent) -> str | None:
        try:
            return self._target(org_id, project_id, capacity)[1].fleet_name
        except ValueError:
            return None

    def allows(self, pool: rec.CapacityPoolRecord, org_id: str, project_id: str) -> bool:
        if not pool.zone or not pool.accelerator_type or not pool.automatic_policy_id:
            return False
        try:
            profile = self._scope(org_id, project_id)
            expected = profile._compile(profile._request(pool.zone, pool.accelerator_type, 1))
        except ValueError:
            return False
        # Only controller bookkeeping may evolve independently of the approved policy.
        return pool == expected.model_copy(
            update={
                "created_at": pool.created_at,
                "updated_at": pool.updated_at,
                "generation": pool.generation,
                "initialized_at": pool.initialized_at,
                "demand_below_supply_since": pool.demand_below_supply_since,
            }
        )

    def _check_overlaps(self, candidate: rec.CapacityPoolRecord, pools: Iterable[rec.CapacityPoolRecord]) -> None:
        members = [candidate]
        for pool in pools:
            if pool.id != candidate.id and not overlaps_automatic_quota(candidate, pool):
                continue
            if pool.quota_group != candidate.quota_group or not self.allows(
                pool, candidate.owner_org_id or "", candidate.automatic_project_id or ""
            ):
                raise ValueError("quota_overlap")
            members.append(pool)
        try:
            rec.validate_capacity_pool_quota_groups(members)
        except ValueError:
            raise ValueError("quota_overlap") from None

    def _read_quota(
        self, profile: AutomaticCapacityProfile, request: AutoscaleZoneRequest
    ) -> tuple[TpuQuotaAvailability, ...] | None:
        shape = request.profiles[0]
        key = QueueAdmissionDenialKey(request.project, request.zone, shape.accelerator_type, rec.CapacityClass.SPOT)
        # Writers atomically replace the complete JSON file. Read just that snapshot: even
        # list() creates a lock file, and blocks() can also rewrite expired entries.
        cache = QueueAdmissionDenialCache(DEFAULT_AUTOSCALE_CACHE_ROOT)
        denial = cache._load_locked().get(key)
        if denial is not None and (datetime.now(UTC) - denial.observed_at).total_seconds() < cache.ttl_s:
            return None
        discover: Callable[..., tuple[TpuQuotaAvailability, ...]] = self._discovery.discover
        params = inspect.signature(discover).parameters
        # Older discovery implementations are account-bound at injection time.
        if "account" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            discover = partial(discover, account=profile.provider_account)
        return discover(
            project=request.project,
            zones=(request.zone,),
            generations=(shape.generation,),
            accelerator_types=(shape.accelerator_type,),
            preemptible=True,
        )

    async def propose(
        self, org_id: str, project_id: str, capacity: CapacityIntent, pools: Iterable[rec.CapacityPoolRecord]
    ) -> tuple[rec.CapacityPoolRecord, datetime]:
        """Return a declaration and the expiry of its quota evidence, never persisted together."""
        profile, request = self._target(org_id, project_id, capacity)
        candidate = profile._compile(request)
        shape = request.profiles[0]
        self._check_overlaps(candidate, pools)
        try:
            async with asyncio.timeout(_DISCOVERY_TIMEOUT_S):
                rows = await asyncio.to_thread(self._read_quota, profile, request)
        except Exception:
            # Provider errors can include credentials, CLI arguments and account metadata.
            raise ValueError("quota_unavailable") from None
        if rows is None:
            raise ValueError("queue_admission_denied")
        if not rows:
            raise ValueError("quota_unavailable")
        if len(rows) != 1:
            raise ValueError("quota_ambiguous")
        return candidate, _check_balance(rows[0], shape, capacity, profile.quota_limit)


def _check_balance(row: TpuQuotaAvailability, shape: TpuProfile, capacity: CapacityIntent, limit: int) -> datetime:
    if (
        row.preemptible is not True
        or row.zone != capacity.zone
        or row.accelerator_type != shape.accelerator_type
        or row.generation != shape.generation
        or row.quota_tpus is None
        or row.available_tpus is None
        or row.usage_observed_at is None
    ):
        raise ValueError("quota_unavailable")
    if not 0 <= (datetime.now(UTC) - row.usage_observed_at).total_seconds() <= _MAX_QUOTA_AGE_S:
        raise ValueError("quota_stale")
    if row.quota_tpus < limit or row.available_tpus < capacity.pods * shape.quota_tpus_per_worker:
        raise ValueError("quota_insufficient")
    return row.usage_observed_at + timedelta(seconds=_MAX_QUOTA_AGE_S)


__all__ = ("AutomaticCapacity", "AutomaticCapacityProfile", "overlaps_automatic_quota")
