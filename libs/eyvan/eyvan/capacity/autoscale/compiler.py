# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure compilation of Spot TPU autoscale inputs into public fleet YAML."""

from __future__ import annotations

from collections.abc import Iterable

import yaml

from eyvan._internal.json_types import JsonObject
from eyvan.capacity.autoscale.models import (
    AutoscaleRequest,
    AutoscaleZoneRequest,
    GeneratedAutoscaleConfig,
    GeneratedZoneAutoscaleConfig,
    GenerationQuotaSnapshot,
    QuotaSnapshot,
    TpuProfile,
)
from eyvan.capacity.fleet_config import validate_generated_fleet

_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def _profile_max_workers(zone: str, profile: TpuProfile, max_workers: int, quota: QuotaSnapshot | None) -> int:
    if quota is None or quota.quota_tpus is None:
        return max_workers
    if quota.available_tpus is None:
        raise ValueError(f"{zone}/{profile.accelerator_type} has no live quota balance; regenerate autoscale config")
    quota_workers = quota.available_tpus // profile.quota_tpus_per_worker
    if quota_workers <= 0:
        raise ValueError(f"{zone}/{profile.accelerator_type} has no quota for one complete worker allocation")
    return quota_workers if max_workers == 0 else min(max_workers, quota_workers)


def _fleet_document(
    *,
    name: str,
    project: str,
    zone: str,
    pools: JsonObject,
    runtime_python: str | None = None,
    runtime_init_commands: tuple[str, ...] = (),
    runtime_container_image: str | None = None,
) -> JsonObject:
    """Return the common public fleet envelope shared by profile and zone forms."""
    document: JsonObject = {
        "version": 1,
        "name": name,
        "provider": {"type": "gcp", "project": project, "region": zone.rsplit("-", 1)[0], "zone": zone},
        "executor": "eyvan-native",
        "pools": pools,
    }
    runtime: JsonObject = {}
    if runtime_python is not None:
        runtime["python"] = runtime_python
    if runtime_init_commands:
        runtime["init_commands"] = list(runtime_init_commands)
    if runtime_container_image is not None:
        runtime["container"] = {
            "image": runtime_container_image,
            "pull_policy": "if-not-present",
            "working_dir": "/var/lib/eyvan/workload",
            "privileged": True,
        }
    if runtime:
        document["runtime"] = runtime
    return document


def _fleet_for_request(request: AutoscaleRequest | AutoscaleZoneRequest, pools: JsonObject) -> JsonObject:
    return _fleet_document(
        name=request.fleet_name,
        project=request.project,
        zone=request.zone,
        pools=pools,
        runtime_python=request.runtime_python,
        runtime_init_commands=request.runtime_init_commands,
        runtime_container_image=request.runtime_container_image,
    )


def _pool_document(
    *,
    zone: str,
    profile: TpuProfile,
    min_workers: int,
    max_workers: int,
    bootstrap_egress: str,
    quota: QuotaSnapshot | None,
) -> JsonObject:
    if quota is not None:
        if not quota.preemptible:
            raise ValueError("autoscale generation accepts only preemptible TPU quota snapshots")
        if quota.zone != zone or quota.accelerator_type != profile.accelerator_type:
            raise ValueError("quota snapshot does not match the requested zone and accelerator type")
    resolved_max = _profile_max_workers(zone, profile, max_workers, quota)
    if min_workers > resolved_max and resolved_max != 0:
        raise ValueError("min_workers exceeds the quota-constrained max_workers")
    return {
        "label": profile.accelerator_type,
        "capacity_class": "spot",
        "max_workers": resolved_max,
        "min_workers": min_workers,
        "resources": {"CPU": profile.cpu, "memory_gib": profile.memory_gib, "TPU": profile.tpu},
        "provider_options": {"bootstrap_egress": bootstrap_egress},
    }


def generate_autoscale_config(
    request: AutoscaleRequest, *, quota: QuotaSnapshot | None = None
) -> GeneratedAutoscaleConfig:
    """Build one valid Spot-only public Eyvan fleet document."""
    pool = _pool_document(
        zone=request.zone,
        profile=request.profile,
        min_workers=request.min_workers,
        max_workers=request.max_workers,
        bootstrap_egress=request.bootstrap_egress,
        quota=quota,
    )
    document = _fleet_for_request(request, {request.profile.accelerator_type: pool})
    return GeneratedAutoscaleConfig(
        config=validate_generated_fleet(document), document=document, profile=request.profile, quota=quota
    )


def _generation_quota(
    zone: str, generation: str, profiles: tuple[TpuProfile, ...], quotas: dict[str, QuotaSnapshot]
) -> GenerationQuotaSnapshot | None:
    matching = [quotas[p.accelerator_type] for p in profiles if p.accelerator_type in quotas]
    if not matching:
        return None
    for q in matching:
        if not q.preemptible:
            raise ValueError("autoscale generation accepts only preemptible TPU quota snapshots")
        if q.zone != zone or q.generation != generation:
            raise ValueError("quota snapshot does not match the requested zone and generation")
    facts = {(q.quota_tpus, q.available_tpus, q.source_metric, q.usage_observed_at) for q in matching}
    if len(facts) != 1:
        raise ValueError(f"quota snapshots disagree for {zone}/{generation}")
    quota_tpus, available_tpus, source_metric, usage_observed_at = next(iter(facts))
    return GenerationQuotaSnapshot(
        zone=zone,
        generation=generation,
        quota_tpus=quota_tpus,
        available_tpus=available_tpus,
        preemptible=True,
        source_metric=source_metric,
        usage_observed_at=usage_observed_at,
        shared=len(profiles) > 1,
    )


def generate_zone_autoscale_config(
    request: AutoscaleZoneRequest, *, quotas: Iterable[QuotaSnapshot] = ()
) -> GeneratedZoneAutoscaleConfig:
    """Build one Spot fleet for a zone from every selected TPU worker type."""
    selected_types = {p.accelerator_type for p in request.profiles}
    quota_by_type: dict[str, QuotaSnapshot] = {}
    for quota in quotas:
        if quota.accelerator_type in quota_by_type:
            raise ValueError(f"duplicate quota snapshot for {quota.accelerator_type!r}")
        if quota.accelerator_type not in selected_types:
            raise ValueError(f"quota snapshot type {quota.accelerator_type!r} is not selected for the zone fleet")
        quota_by_type[quota.accelerator_type] = quota

    profiles_by_gen: dict[str, list[TpuProfile]] = {}
    for profile in request.profiles:
        profiles_by_gen.setdefault(profile.generation, []).append(profile)

    pools: JsonObject = {}
    generation_quotas: list[GenerationQuotaSnapshot] = []
    for generation, gen_list in sorted(profiles_by_gen.items()):
        selected_profiles = tuple(gen_list)
        gen_quota = _generation_quota(request.zone, generation, selected_profiles, quota_by_type)
        if gen_quota is not None:
            generation_quotas.append(gen_quota)
            if gen_quota.quota_tpus is not None:
                if gen_quota.available_tpus is None:
                    raise ValueError(f"{request.zone}/{generation} has no live Spot quota balance")
                required_floor = sum(p.quota_tpus_per_worker * request.min_workers for p in selected_profiles)
                if required_floor > gen_quota.available_tpus:
                    raise ValueError(
                        f"{request.zone}/{generation} min_workers needs {required_floor} TPU quota units, "
                        f"but only {gen_quota.available_tpus} live Spot quota units are available"
                    )
        singleton = len(selected_profiles) == 1
        shared_group = f"gcp-tpu-spot:{request.project}:{request.zone}:{generation}"
        for profile in selected_profiles:
            pool = _pool_document(
                zone=request.zone,
                profile=profile,
                min_workers=request.min_workers,
                max_workers=request.max_workers,
                bootstrap_egress=request.bootstrap_egress,
                quota=quota_by_type.get(profile.accelerator_type) if singleton else None,
            )
            if gen_quota is not None and gen_quota.available_tpus is not None:
                pool.update(
                    {
                        "quota_group": shared_group,
                        "quota_limit": gen_quota.available_tpus,
                        "quota_units_per_cell": profile.quota_tpus_per_worker,
                    }
                )
            pools[profile.accelerator_type] = pool

    document = _fleet_for_request(request, pools)
    return GeneratedZoneAutoscaleConfig(
        config=validate_generated_fleet(document),
        document=document,
        profiles=request.profiles,
        generation_quotas=tuple(generation_quotas),
    )


def render_autoscale_yaml(value: GeneratedAutoscaleConfig | GeneratedZoneAutoscaleConfig) -> str:
    """Render a public config document without internal ``*_cells`` names."""
    return yaml.dump(value.document, Dumper=_YAML_DUMPER, sort_keys=False)


__all__ = ("generate_autoscale_config", "generate_zone_autoscale_config", "render_autoscale_yaml")
