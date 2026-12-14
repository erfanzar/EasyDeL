# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only Cloud TPU quota discovery used by Eyvan autoscale generation."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Protocol

from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_value
from eyvan.capacity.providers._common import run_cli_json, run_gcloud_subprocess, validate_quota_bounds
from eyvan.capacity.providers.gcp.accelerator_catalog import (
    AcceleratorCatalogError,
    ApiAcceleratorCatalog,
    gcloud_access_token,
)
from eyvan.capacity.providers.gcp.quota_catalog import ApiQuotaCatalog, QuotaCatalogError
from eyvan.capacity.providers.gcp.quota_usage import GcpQuotaUsageError, GcpTpuQuotaUsageDiscovery, TpuQuotaUsage
from eyvan.capacity.providers.gcp.tpu_types import accelerator_generation

_TPU_QUOTA_SERVICE = "tpu.googleapis.com"
_QUOTA_PREFIX = f"{_TPU_QUOTA_SERVICE}/tpu-"
_QUOTA_RESPONSE_TTL_S = 120.0
_GENERATION_ALIASES = {"v4s-pod": "v4", "v5s-litepod": "v5litepod"}


class GcloudQuotaError(RuntimeError):
    """Raised when a read-only GCP quota or accelerator lookup fails."""


Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


class TpuQuotaUsageDiscovery(Protocol):
    def discover(self, *, project: str, metrics: Iterable[str]) -> tuple[TpuQuotaUsage, ...]: ...


def _runner(args: Sequence[str], *, account: str | None = None) -> subprocess.CompletedProcess[str]:
    return run_gcloud_subprocess(args, timeout_env="EYVAN_GCLOUD_QUOTA_TIMEOUT_S", account=account)


@dataclass(frozen=True, slots=True)
class TpuQuotaAvailability:
    zone: str
    accelerator_type: str
    generation: str
    quota_tpus: int | None
    preemptible: bool
    metric: str
    available_tpus: int | None = None
    usage_observed_at: datetime | None = None

    def __post_init__(self) -> None:
        validate_quota_bounds(self.quota_tpus, self.available_tpus, self.usage_observed_at)

    def as_dict(self) -> JsonObject:
        doc: JsonObject = {
            "accelerator_type": self.accelerator_type,
            "generation": self.generation,
            "metric": self.metric,
            "preemptible": self.preemptible,
            "available_tpus": self.available_tpus,
            "quota_tpus": self.quota_tpus,
            "zone": self.zone,
        }
        if self.usage_observed_at is not None:
            doc["usage_observed_at"] = self.usage_observed_at.isoformat()
        return doc


class QuotaScope(StrEnum):
    REGION = "region"
    ZONE = "zone"


@dataclass(frozen=True, slots=True)
class _QuotaLimit:
    generation: str
    metric: str
    quota_id: str
    scope: QuotaScope
    location: str
    quota_tpus: int | None


@dataclass(frozen=True, slots=True)
class _QuotaBalance:
    quota_tpus: int | None
    available_tpus: int | None
    usage_observed_at: datetime | None


class _QuotaValueState(Enum):
    MISSING = "missing"


def _generation_from_metric(metric: str) -> tuple[str, bool] | None:
    if not metric.startswith(_QUOTA_PREFIX):
        return None
    suffix = metric.removeprefix(_QUOTA_PREFIX)
    preemptible = suffix.endswith("-preemptible")
    gen = suffix.removesuffix("-preemptible") if preemptible else suffix
    if gen.endswith(("-reserved", "-serving")) or "-serving-" in gen:
        return None
    return _GENERATION_ALIASES.get(gen, gen), preemptible


def _quota_value(info: JsonObject) -> int | None | _QuotaValueState:
    details = info.get("details")
    raw = details.get("value") if isinstance(details, dict) else None
    if raw is None or raw == "" or isinstance(raw, bool):
        return _QuotaValueState.MISSING
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str):
        try:
            val = int(raw)
        except ValueError:
            return _QuotaValueState.MISSING
    else:
        return _QuotaValueState.MISSING
    return None if val == -1 else max(val, 0)


def _quota_scope(entry: JsonObject, info: JsonObject) -> QuotaScope | None:
    dims = entry.get("dimensions")
    if isinstance(dims, list) and len(dims) == 1 and dims[0] in ("region", "zone"):
        return QuotaScope(dims[0])
    dim_vals = info.get("dimensions")
    if isinstance(dim_vals, dict):
        for sc in (QuotaScope.REGION, QuotaScope.ZONE):
            if isinstance(dim_vals.get(sc.value), str):
                return sc
    return None


def _quota_locations(info: JsonObject, scope: QuotaScope) -> tuple[str, ...]:
    dims = info.get("dimensions")
    if isinstance(dims, dict) and isinstance(val := dims.get(scope.value), str) and val:
        return (val,)
    locs = info.get("applicableLocations")
    return tuple(loc for loc in locs if isinstance(loc, str) and loc) if isinstance(locs, list) else ()


def _quota_balance(
    zone_lim: _QuotaLimit,
    region_lim: _QuotaLimit | None,
    usage_map: dict[tuple[str, str], TpuQuotaUsage],
) -> _QuotaBalance:
    limits = [zone_lim, *([region_lim] if region_lim is not None and region_lim.metric == zone_lim.metric else [])]
    finite = [lim for lim in limits if lim.quota_tpus is not None]
    if not finite:
        return _QuotaBalance(None, None, None)
    min_lim = min(lim.quota_tpus for lim in finite if lim.quota_tpus is not None)
    avail = []
    obs = []
    for lim in finite:
        if (usage := usage_map.get((lim.metric, lim.location))) is None:
            return _QuotaBalance(min_lim, None, None)
        assert lim.quota_tpus is not None
        avail.append(max(lim.quota_tpus - usage.used_quota_units, 0))
        obs.append(usage.observed_at)
    return _QuotaBalance(min_lim, min(avail), min(obs))


class GcpTpuQuotaDiscovery:
    """Discover zone/type TPU quota limits and live usable balances."""

    def __init__(
        self,
        *,
        runner: Runner | None = None,
        lookup_concurrency: int = 8,
        usage_discovery: TpuQuotaUsageDiscovery | None = None,
        catalog: ApiAcceleratorCatalog | None = None,
        quota_catalog: ApiQuotaCatalog | None = None,
        quota_response_ttl_s: float = _QUOTA_RESPONSE_TTL_S,
        account: str | None = None,
    ):
        if isinstance(lookup_concurrency, bool) or not isinstance(lookup_concurrency, int) or lookup_concurrency < 1:
            raise ValueError("lookup_concurrency must be a positive integer")
        if (
            isinstance(quota_response_ttl_s, bool)
            or not isinstance(quota_response_ttl_s, (int, float))
            or quota_response_ttl_s < 0
        ):
            raise ValueError("quota_response_ttl_s must be a non-negative number")
        norm_acct = account.strip() if isinstance(account, str) and account.strip() else None
        self.account = norm_acct
        self._account_discoveries: dict[str, GcpTpuQuotaDiscovery] = {}
        self._runner: Runner = (
            runner if runner is not None else ((lambda a: _runner(a, account=norm_acct)) if norm_acct else _runner)
        )
        self.lookup_concurrency = lookup_concurrency
        tok = (lambda: gcloud_access_token(account=norm_acct)) if norm_acct else gcloud_access_token
        self._catalog = ApiAcceleratorCatalog(token_source=tok) if catalog is None else catalog
        self._quota_catalog = (
            ApiQuotaCatalog(_TPU_QUOTA_SERVICE, token_source=tok) if quota_catalog is None else quota_catalog
        )
        self._quota_response_cache: dict[str, tuple[float, JsonValue]] = {}
        self._quota_response_ttl_s = float(quota_response_ttl_s)
        self._usage_discovery: TpuQuotaUsageDiscovery = (
            usage_discovery if usage_discovery is not None else GcpTpuQuotaUsageDiscovery(account=norm_acct)
        )

    def discover(
        self,
        *,
        project: str,
        zones: Iterable[str] = (),
        generations: Iterable[str] = (),
        accelerator_types: Iterable[str] = (),
        preemptible: bool = True,
        account: str | None = None,
    ) -> tuple[TpuQuotaAvailability, ...]:
        req_acct = account.strip() if isinstance(account, str) and account.strip() else None
        if req_acct is not None and req_acct != self.account:
            if len(self._account_discoveries) >= 32 and req_acct not in self._account_discoveries:
                self._account_discoveries.pop(next(iter(self._account_discoveries)), None)
            child = self._account_discoveries.setdefault(
                req_acct,
                GcpTpuQuotaDiscovery(
                    lookup_concurrency=self.lookup_concurrency,
                    quota_response_ttl_s=self._quota_response_ttl_s,
                    account=req_acct,
                ),
            )
            return child.discover(
                project=project,
                zones=zones,
                generations=generations,
                accelerator_types=accelerator_types,
                preemptible=preemptible,
            )
        norm_proj = project.strip()
        if not norm_proj:
            raise ValueError("project must be a non-empty trimmed string")
        w_zones = {z.strip() for z in zones if z.strip()}
        w_gens = {g.strip().lower() for g in generations if g.strip()}
        w_types = {t.strip().lower() for t in accelerator_types if t.strip()}
        regions_map, zones_map = self._quota_limits(norm_proj, preemptible=preemptible)
        relevant = {
            (z, g): lim
            for (z, g), lim in zones_map.items()
            if (not w_zones or z in w_zones) and (not w_gens or g in w_gens)
        }
        zones_to_lookup = tuple(sorted({z for z, _ in relevant}))
        if not zones_to_lookup:
            return ()
        metrics = tuple(sorted({lim.metric for lim in relevant.values() if lim.quota_tpus is not None}))
        try:
            usage_rows = self._usage_discovery.discover(project=norm_proj, metrics=metrics)
        except GcpQuotaUsageError as exc:
            raise GcloudQuotaError(
                "could not read current Cloud Monitoring TPU quota usage; "
                f"Eyvan refuses to treat a quota limit as free capacity. {exc}"
            ) from exc
        usage_map = {(u.metric, u.location): u for u in usage_rows}
        accel_lists = self._accelerators_for_zones(norm_proj, zones_to_lookup)
        balances: dict[tuple[str, str], _QuotaBalance] = {}
        results: list[TpuQuotaAvailability] = []
        for zone in zones_to_lookup:
            region, sep, suffix = zone.rpartition("-")
            if not sep or not region or not suffix:
                raise ValueError(f"Cloud Quotas returned an invalid zone {zone!r}")
            for accel in accel_lists.get(zone, ()):
                gen = accelerator_generation(accel)
                if gen is None or (w_gens and gen not in w_gens) or (w_types and accel not in w_types):
                    continue
                if (zlim := relevant.get((zone, gen))) is None:
                    continue
                bal = balances.get((zone, gen))
                if bal is None:
                    bal = balances[(zone, gen)] = _quota_balance(zlim, regions_map.get((region, gen)), usage_map)
                results.append(
                    TpuQuotaAvailability(
                        zone,
                        accel,
                        gen,
                        bal.quota_tpus,
                        preemptible,
                        zlim.metric,
                        bal.available_tpus,
                        bal.usage_observed_at,
                    )
                )
        return tuple(sorted(results, key=lambda item: (item.zone, item.accelerator_type)))

    def _quota_limits(
        self, project: str, *, preemptible: bool
    ) -> tuple[dict[tuple[str, str], _QuotaLimit], dict[tuple[str, str], _QuotaLimit]]:
        cached = self._quota_response_cache.get(project)
        raw = cached[1] if cached is not None and time.monotonic() - cached[0] < self._quota_response_ttl_s else None
        if raw is None:
            if self._quota_catalog is not None:
                try:
                    entries = self._quota_catalog.limits(project)
                    if is_json_value(entries):
                        raw = entries
                except QuotaCatalogError:
                    pass
            if raw is None:
                raw = self._run_json(
                    (
                        "beta",
                        "quotas",
                        "info",
                        "list",
                        f"--service={_TPU_QUOTA_SERVICE}",
                        f"--project={project}",
                        "--format=json",
                        "--quiet",
                    )
                )
            if len(self._quota_response_cache) >= 128 and project not in self._quota_response_cache:
                self._quota_response_cache.pop(next(iter(self._quota_response_cache)), None)
            self._quota_response_cache[project] = (time.monotonic(), raw)
        if not isinstance(raw, list):
            raise GcloudQuotaError("gcloud quota response was not a list")
        regions: dict[tuple[str, str], _QuotaLimit] = {}
        zones: dict[tuple[str, str], _QuotaLimit] = {}
        for entry in raw:
            if not isinstance(entry, dict) or not isinstance(metric := entry.get("metric"), str):
                continue
            parsed = _generation_from_metric(metric)
            if parsed is None or parsed[1] != preemptible or not isinstance(infos := entry.get("dimensionsInfos"), list):
                continue
            gen = parsed[0]
            qid = entry["quotaId"] if isinstance(entry.get("quotaId"), str) and entry.get("quotaId") else metric
            for info in infos:
                if not isinstance(info, dict) or (lim := _quota_value(info)) is _QuotaValueState.MISSING:
                    continue
                if (scope := _quota_scope(entry, info)) is None:
                    continue
                target = regions if scope is QuotaScope.REGION else zones
                for loc in _quota_locations(info, scope):
                    cand = _QuotaLimit(gen, metric, qid, scope, loc, lim)
                    prev = target.get((loc, gen))
                    if (
                        prev is None
                        or prev.quota_tpus is None
                        or (cand.quota_tpus is not None and cand.quota_tpus < prev.quota_tpus)
                    ):
                        target[(loc, gen)] = cand
        return regions, zones

    def _accelerators_for_zones(self, project: str, zones: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        if self._catalog:
            try:
                return self._catalog.types_for_zones(project, zones)
            except AcceleratorCatalogError:
                pass

        def lookup(zone: str) -> tuple[str, tuple[str, ...] | None, GcloudQuotaError | None]:
            try:
                raw = self._run_json(
                    (
                        "compute",
                        "tpus",
                        "accelerator-types",
                        "list",
                        f"--project={project}",
                        f"--zone={zone}",
                        "--format=json",
                        "--quiet",
                    )
                )
                if not isinstance(raw, list):
                    raise GcloudQuotaError(f"accelerator-type response for {zone!r} was not a list")
                types = tuple(
                    sorted(
                        {
                            i["type"].lower()
                            for i in raw
                            if isinstance(i, dict) and isinstance(i.get("type"), str) and i.get("type")
                        }
                    )
                )
                return zone, types, None
            except GcloudQuotaError as exc:
                return zone, None, exc

        results: dict[str, tuple[str, ...]] = {}
        failures: list[tuple[str, GcloudQuotaError]] = []
        with ThreadPoolExecutor(max_workers=min(self.lookup_concurrency, len(zones))) as executor:
            for zone, types, err in executor.map(lookup, zones):
                if err is not None:
                    failures.append((zone, err))
                else:
                    assert types is not None
                    results[zone] = types
        if not results:
            details = "; ".join(f"{z}: {e}" for z, e in failures)
            raise GcloudQuotaError(
                "could not list Cloud TPU accelerator types in any quota-matching zone; "
                f"check that the active gcloud account can access the project and requested zones. Failures: {details}"
            )
        return results

    def _run_json(self, command: Sequence[str]) -> JsonValue:
        return run_cli_json(self._runner, command, error_cls=GcloudQuotaError)


__all__ = ("GcloudQuotaError", "GcpTpuQuotaDiscovery", "QuotaScope", "TpuQuotaAvailability", "TpuQuotaUsageDiscovery")
