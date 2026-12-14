# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""GCP TPU worker-profile policy used by Eyvan autoscale generation."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from functools import lru_cache

from eyvan.capacity.autoscale.models import AutoscaleSkipReason, TpuProfile
from eyvan.capacity.hardware_catalog import hardware_catalog, shape_for
from eyvan.capacity.providers.gcp.tpu_types import parse_tpu_accelerator_type

_NATIVE_TPU_GENERATIONS = frozenset({"v4", "v5e", "v5litepod", "v5p", "v6e", "tpu7x"})
_TPU_QUOTA_UNITS_PER_RESOURCE = {"v4": 2, "v5p": 2}
# v5p-8 compiles as an integrated Compute Engine TPU VM, not a queued-resource worker.
_DYNAMIC_QUEUED_ACCELERATOR_EXCLUSIONS = frozenset({"v5p-8"})
_DEFAULT_SHAPE_FOR = shape_for


@dataclass(frozen=True, slots=True)
class TpuProfileResolution:
    """The canonical queued-resource policy decision for one GCP type."""

    profile: TpuProfile | None
    skip_reason: AutoscaleSkipReason | None

    def __post_init__(self) -> None:
        if (self.profile is None) == (self.skip_reason is None):
            raise ValueError("a TPU profile resolution requires exactly one outcome")


def _resolve_uncached(normalized: str) -> TpuProfileResolution:
    if normalized in _DYNAMIC_QUEUED_ACCELERATOR_EXCLUSIONS:
        return TpuProfileResolution(None, AutoscaleSkipReason.COMPUTE_BACKED_TPU_VM)
    parsed = parse_tpu_accelerator_type(normalized)
    if parsed is None or parsed.generation not in _NATIVE_TPU_GENERATIONS:
        return TpuProfileResolution(None, AutoscaleSkipReason.UNSUPPORTED_ACCELERATOR_TYPE)
    divisor = _TPU_QUOTA_UNITS_PER_RESOURCE.get(parsed.generation, 1)
    if parsed.size % divisor or parsed.size // divisor <= 0:
        return TpuProfileResolution(None, AutoscaleSkipReason.UNSUPPORTED_ACCELERATOR_TYPE)
    shape = shape_for(normalized)
    if shape is None or shape.kind != "tpu":
        return TpuProfileResolution(None, AutoscaleSkipReason.UNSUPPORTED_ACCELERATOR_TYPE)
    return TpuProfileResolution(
        TpuProfile(normalized, cpu=shape.host_cpu, memory_gib=shape.host_memory_gib, tpu=shape.schedulable_tpu), None
    )


@lru_cache(maxsize=256)
def _resolve_cached(normalized: str) -> TpuProfileResolution:
    return _resolve_uncached(normalized)


class QueuedTpuProfileCatalog:
    """Derive Eyvan worker profiles from GCP's live accelerator catalog."""

    def resolve(self, accelerator_type: str) -> TpuProfileResolution:
        """Classify one discovered GCP accelerator type for queued-resource use."""
        if not isinstance(accelerator_type, str):
            return TpuProfileResolution(None, AutoscaleSkipReason.UNSUPPORTED_ACCELERATOR_TYPE)
        normalized = accelerator_type.strip().lower()
        return _resolve_cached(normalized) if shape_for is _DEFAULT_SHAPE_FOR else _resolve_uncached(normalized)


QUEUED_TPU_PROFILE_CATALOG = QueuedTpuProfileCatalog()


def tpu_profile_from_accelerator_type(accelerator_type: str) -> TpuProfile | None:
    """Build Eyvan's typed resource vector for one discovered TPU slice type."""
    return QUEUED_TPU_PROFILE_CATALOG.resolve(accelerator_type).profile


def resolve_queued_tpu_profile(accelerator_type: str) -> TpuProfileResolution:
    """Return the typed policy decision for one discovered accelerator type."""
    return QUEUED_TPU_PROFILE_CATALOG.resolve(accelerator_type)


DEFAULT_TPU_PROFILES: tuple[TpuProfile, ...] = tuple(
    TpuProfile(s.accelerator_type, cpu=s.host_cpu, memory_gib=s.host_memory_gib, tpu=s.schedulable_tpu)
    for s in hardware_catalog().shapes
    if s.kind == "tpu" and s.accelerator_type not in _DYNAMIC_QUEUED_ACCELERATOR_EXCLUSIONS
)


def select_profiles(
    *,
    generations: tp.Iterable[str] = (),
    accelerator_types: tp.Iterable[str] = (),
    profiles: tp.Iterable[TpuProfile] = DEFAULT_TPU_PROFILES,
) -> tuple[TpuProfile, ...]:
    """Select catalog profiles by generation and/or exact accelerator type."""
    req_gens = {v.strip().lower() for v in generations if v.strip()}
    req_types = {v.strip().lower() for v in accelerator_types if v.strip()}
    selected = tuple(
        p
        for p in profiles
        if (not req_gens or p.generation in req_gens) and (not req_types or p.accelerator_type in req_types)
    )
    if not selected:
        selector = ", ".join(sorted({*req_gens, *req_types})) or "the default catalog"
        raise ValueError(f"no Eyvan TPU profiles match {selector}")
    return selected


def unsupported_profile_reason(accelerator_type: str) -> str:
    """Return the stable user-facing explanation for an excluded catalog type."""
    resolution = resolve_queued_tpu_profile(accelerator_type)
    if resolution.skip_reason is None:
        raise ValueError(f"queued-resource worker profile exists for {accelerator_type!r}")
    return resolution.skip_reason.value


__all__ = (
    "DEFAULT_TPU_PROFILES",
    "QUEUED_TPU_PROFILE_CATALOG",
    "QueuedTpuProfileCatalog",
    "TpuProfile",
    "TpuProfileResolution",
    "resolve_queued_tpu_profile",
    "select_profiles",
    "tpu_profile_from_accelerator_type",
    "unsupported_profile_reason",
)
