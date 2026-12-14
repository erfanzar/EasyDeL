# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Discovery-backed autoscale generation without CLI or terminal dependencies."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from eyvan._internal.json_types import JsonObject
from eyvan.capacity.autoscale.cache import AutoscaleConfigCache
from eyvan.capacity.autoscale.compiler import generate_zone_autoscale_config
from eyvan.capacity.autoscale.models import (
    AutoscaleDefaults,
    AutoscaleGenerationRequest,
    AutoscaleSkipReason,
    AutoscaleZoneRequest,
    CachedAutoscaleConfig,
    QueueAdmissionDenialKey,
    QuotaSnapshot,
    SkippedAutoscaleCandidate,
    TpuProfile,
)
from eyvan.capacity.autoscale.profiles import resolve_queued_tpu_profile
from eyvan.capacity.providers.gcp.quota_discovery import GcpTpuQuotaDiscovery, TpuQuotaAvailability
from eyvan.capacity.providers.gcp.tpu_zone_policy import documented_tpu_zone_exclusion
from eyvan.records import CapacityClass

_SKIP_ORDER = {reason: index for index, reason in enumerate(AutoscaleSkipReason)}


class TpuQuotaDiscovery(Protocol):
    """Read-only source of GCP TPU quota-backed accelerator candidates."""

    def discover(
        self,
        *,
        project: str,
        zones: Iterable[str] = (),
        generations: Iterable[str] = (),
        accelerator_types: Iterable[str] = (),
        preemptible: bool = True,
    ) -> tuple[TpuQuotaAvailability, ...]: ...


@dataclass(frozen=True, slots=True)
class AutoscaleGenerationResult:
    """Typed output from one discovery-backed autoscale generation pass."""

    entries: tuple[CachedAutoscaleConfig, ...]
    quotas: tuple[TpuQuotaAvailability, ...]
    skipped: tuple[SkippedAutoscaleCandidate, ...]
    cached: bool

    @property
    def has_entries(self) -> bool:
        """Return whether this successful discovery pass produced usable fleets."""
        return bool(self.entries)

    def as_dict(self) -> JsonObject:
        """Return the stable machine-readable payload used by CLI integration."""
        return {
            "cached": self.cached,
            "generated": [e.as_dict() for e in self.entries],
            "quota": [q.as_dict() for q in self.quotas],
            "skipped": [c.as_dict() for c in self.skipped],
        }


class AutoscaleGenerationService:
    """Compile valid zone fleets from quota discovery and a local cache target."""

    def __init__(self, discovery: TpuQuotaDiscovery | None = None):
        self._discovery: TpuQuotaDiscovery = discovery if discovery is not None else GcpTpuQuotaDiscovery()

    def generate(
        self,
        *,
        cache: AutoscaleConfigCache,
        defaults: AutoscaleDefaults,
        zones: tuple[str, ...] = (),
        generations: tuple[str, ...] = (),
        persist: bool = True,
    ) -> AutoscaleGenerationResult:
        """Discover, compile, and optionally persist one fleet per eligible zone."""
        return self.generate_request(
            cache=cache,
            request=AutoscaleGenerationRequest(defaults=defaults, zones=zones, generations=generations, persist=persist),
        )

    def generate_request(
        self, *, cache: AutoscaleConfigCache, request: AutoscaleGenerationRequest
    ) -> AutoscaleGenerationResult:
        """Generate from an already-typed request for programmatic callers."""
        defaults = request.defaults
        defaults.validate_for_generation()
        assert defaults.project is not None
        project = defaults.project
        quota_rows = self._discovery.discover(
            project=project, zones=request.zones, generations=request.generations, accelerator_types=(), preemptible=True
        )
        denial_fn = getattr(cache, "_active_denial_keys", None)
        blocked_keys: frozenset[QueueAdmissionDenialKey] | None = denial_fn() if callable(denial_fn) else None

        skip_counts: dict[tuple[str, str, AutoscaleSkipReason], int] = {}
        by_zone: dict[str, list[tuple[TpuQuotaAvailability, TpuProfile, QuotaSnapshot]]] = {}
        denied_by_zone: dict[str, list[str]] = {}
        for row in quota_rows:
            reason: AutoscaleSkipReason | None = None
            profile: TpuProfile | None = None
            if _is_denied(cache, blocked_keys, project, row.zone, row.accelerator_type):
                reason = AutoscaleSkipReason.CACHED_QUEUE_ADMISSION_DENIAL
                denied_by_zone.setdefault(row.zone, []).append(row.accelerator_type)
            elif documented_tpu_zone_exclusion(zone=row.zone, accelerator_type=row.accelerator_type) is not None:
                reason = AutoscaleSkipReason.DOCUMENTED_UNSUPPORTED_TPU_ZONE
            else:
                res = resolve_queued_tpu_profile(row.accelerator_type)
                if res.profile is None:
                    assert res.skip_reason is not None
                    reason = res.skip_reason
                elif row.quota_tpus is not None and row.available_tpus is None:
                    reason = AutoscaleSkipReason.LIVE_SPOT_QUOTA_USAGE_UNAVAILABLE
                elif row.available_tpus is not None and row.available_tpus < res.profile.quota_tpus_per_worker:
                    reason = AutoscaleSkipReason.SHARED_SPOT_QUOTA_TOO_SMALL
                else:
                    profile = res.profile
            if reason is not None or profile is None:
                assert reason is not None
                key = (row.zone, row.generation, reason)
                skip_counts[key] = skip_counts.get(key, 0) + 1
                continue
            by_zone.setdefault(row.zone, []).append(
                (
                    row,
                    profile,
                    QuotaSnapshot(
                        zone=row.zone,
                        accelerator_type=row.accelerator_type,
                        generation=row.generation,
                        quota_tpus=row.quota_tpus,
                        available_tpus=row.available_tpus,
                        preemptible=row.preemptible,
                        source_metric=row.metric,
                        usage_observed_at=row.usage_observed_at,
                    ),
                )
            )

        entries: list[CachedAutoscaleConfig] = []
        eligible_quotas: list[TpuQuotaAvailability] = []
        skipped: list[SkippedAutoscaleCandidate] = [
            SkippedAutoscaleCandidate(reason=r, scope="generation", zone=z, generation=g, type_count=c)
            for (z, g, r), c in sorted(skip_counts.items(), key=lambda i: (i[0][0], i[0][1], _SKIP_ORDER[i[0][2]]))
        ]
        for zone, candidates in sorted(by_zone.items()):
            ordered = sorted(candidates, key=lambda item: item[1].accelerator_type)
            profiles = tuple(item[1] for item in ordered)
            try:
                generated = generate_zone_autoscale_config(
                    AutoscaleZoneRequest(
                        project=project,
                        zone=zone,
                        profiles=profiles,
                        fleet_prefix=defaults.fleet_prefix,
                        min_workers=defaults.min_workers,
                        max_workers=defaults.max_workers,
                        bootstrap_egress=defaults.bootstrap_egress,
                        runtime_python=defaults.runtime_python,
                        runtime_init_commands=defaults.runtime_init_commands,
                        runtime_container_image=defaults.runtime_container_image,
                    ),
                    quotas=tuple(item[2] for item in ordered),
                )
            except ValueError as exc:
                skipped.append(
                    SkippedAutoscaleCandidate(
                        reason=AutoscaleSkipReason.ZONE_CONFIGURATION_INVALID,
                        generations=tuple(sorted({p.generation for p in profiles})),
                        scope="zone",
                        detail=str(exc),
                        type_count=len(profiles),
                        zone=zone,
                    )
                )
                continue
            entries.append(
                cache.store(
                    generated,
                    refresh_generations=request.generations,
                    preserve_types=tuple(denied_by_zone.get(zone, ())),
                )
                if request.persist
                else cache.preview(generated)
            )
            eligible_quotas.extend(item[0] for item in candidates)

        emitted_zones = {e.config.provider.zone for e in entries if e.config.provider.zone is not None} | set(
            denied_by_zone
        )
        if request.persist and not request.generations:
            refreshed = {z.strip() for z in request.zones if z.strip()} | {row.zone for row in quota_rows}
            for zone in sorted(refreshed - emitted_zones):
                cache.invalidate_zone(project=project, zone=zone)
        skipped.sort(key=lambda c: (c.zone, c.scope, c.generation or ",".join(c.generations), _SKIP_ORDER[c.reason]))
        return AutoscaleGenerationResult(
            entries=tuple(entries),
            quotas=tuple(eligible_quotas),
            skipped=tuple(skipped),
            cached=request.persist and bool(entries),
        )


def _is_denied(
    cache: AutoscaleConfigCache,
    blocked_keys: frozenset[QueueAdmissionDenialKey] | None,
    project: str,
    zone: str,
    accelerator_type: str,
) -> bool:
    if blocked_keys is None:
        return cache.blocks_queue_admission_denial(
            project=project, zone=zone, accelerator_type=accelerator_type, capacity_class=CapacityClass.SPOT
        )
    if not blocked_keys:
        return False
    try:
        return QueueAdmissionDenialKey(project, zone, accelerator_type, CapacityClass.SPOT) in blocked_keys
    except ValueError:
        return False


__all__ = ("AutoscaleGenerationResult", "AutoscaleGenerationService", "TpuQuotaDiscovery")
