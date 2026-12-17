# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One cluster reading per Kubernetes pool, taken before anything launches."""

from __future__ import annotations

import logging
import os
import typing as tp
from dataclasses import dataclass, replace
from datetime import datetime

from eyvan._internal.compat import UTC
from eyvan.capacity.autoscale.cluster_capacity import (
    DEFAULT_MAX_OBSERVATION_AGE_S,
    ClusterCapacityAdvice,
    ClusterCapacityPolicy,
    advise_launch,
)
from eyvan.capacity.providers.kubernetes.api import KubernetesApi, local_queue_cluster_queue
from eyvan.capacity.providers.kubernetes.kueue import (
    ClusterCapacityReading,
    ClusterCapacityState,
    ClusterQueueCapacity,
    FlavorHeadroom,
    capacity_fit,
    observe_cluster_capacity,
    parse_quantity,
)
from eyvan.records import CapacityPoolRecord

logger = logging.getLogger(__name__)

CLUSTER_CAPACITY_PLANNING_ENV = "EYVAN_CLUSTER_CAPACITY_PLANNING"
CLUSTER_CAPACITY_MAX_AGE_ENV = "EYVAN_CLUSTER_CAPACITY_MAX_AGE_S"
KUBERNETES_NAMESPACE_ENV = "EYVAN_KUBERNETES_NAMESPACE"
DEFAULT_NAMESPACE = "eyvan"
KUBERNETES_BACKENDS = frozenset({"kubernetes", "k8s"})
_TRUE = frozenset({"1", "true", "yes", "on"})


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


@dataclass(frozen=True, slots=True)
class PoolCapacityTarget:
    """What one Kubernetes pool needs read before it launches."""

    pool_id: str
    namespace: str
    local_queue: str
    request: tuple[tuple[str, float], ...]
    flavor: str = ""

    def cell_request(self, worker_count: int) -> dict[str, float]:
        """Return one whole cell's request: per-pod amounts times its pods."""
        pods = max(int(worker_count), 1)
        return {resource: amount * pods for resource, amount in self.request}


def kubernetes_capacity_target(
    pool: CapacityPoolRecord, *, default_namespace: str = DEFAULT_NAMESPACE
) -> PoolCapacityTarget | None:
    """Return what to read for one pool, or ``None`` when there is nothing to read."""
    if (pool.capacity_backend or pool.provider or "").strip().lower() not in KUBERNETES_BACKENDS:
        return None
    options = pool.provider_options if isinstance(pool.provider_options, dict) else {}
    local_queue = _text(options.get("queue_name"))
    declared = options.get("resources")
    if not local_queue or not isinstance(declared, dict) or not declared:
        return None
    request: list[tuple[str, float]] = []
    for resource, raw in sorted(declared.items()):
        if (amount := parse_quantity(raw)) is None:
            return None
        if amount > 0:
            request.append((str(resource), amount))
    if not request:
        return None
    return PoolCapacityTarget(
        pool_id=pool.id,
        namespace=_text(options.get("namespace")) or default_namespace,
        local_queue=local_queue,
        request=tuple(request),
        flavor=_text(options.get("resource_flavor")),
    )


def cluster_capacity_policy_from_env(environ: tp.Mapping[str, str] | None = None) -> ClusterCapacityPolicy:
    """Return the operator's cluster-capacity policy, defaulting to disabled."""
    source = os.environ if environ is None else environ
    enabled = source.get(CLUSTER_CAPACITY_PLANNING_ENV, "").strip().lower() in _TRUE
    raw = source.get(CLUSTER_CAPACITY_MAX_AGE_ENV, "").strip()
    try:
        return ClusterCapacityPolicy(
            enabled=enabled, max_observation_age_s=float(raw) if raw else DEFAULT_MAX_OBSERVATION_AGE_S
        )
    except ValueError:
        logger.warning(
            "%s=%r is not a usable age; using %ss", CLUSTER_CAPACITY_MAX_AGE_ENV, raw, DEFAULT_MAX_OBSERVATION_AGE_S
        )
        return ClusterCapacityPolicy(enabled=enabled, max_observation_age_s=DEFAULT_MAX_OBSERVATION_AGE_S)


class ClusterCapacityPass:
    """Read every Kubernetes pool's cluster once, then advise its launches."""

    def __init__(
        self,
        *,
        policy: ClusterCapacityPolicy | None = None,
        api_factory: tp.Callable[[], KubernetesApi | None] | None = None,
        default_namespace: str = DEFAULT_NAMESPACE,
    ):
        self.policy = policy or ClusterCapacityPolicy()
        self._api_factory = api_factory or KubernetesApi
        self.default_namespace = default_namespace

    @classmethod
    def from_env(cls, environ: tp.Mapping[str, str] | None = None) -> ClusterCapacityPass:
        """Build the pass an operator configured, which by default does nothing."""
        source = os.environ if environ is None else environ
        return cls(
            policy=cluster_capacity_policy_from_env(source),
            default_namespace=source.get(KUBERNETES_NAMESPACE_ENV, "").strip() or DEFAULT_NAMESPACE,
        )

    @property
    def enabled(self) -> bool:
        """Return whether an observed cluster may reduce a launch count."""
        return self.policy.enabled

    def advise_launches(
        self, planned: tp.Sequence[tuple[CapacityPoolRecord, tp.Sequence[int]]], *, now: datetime | None = None
    ) -> dict[str, ClusterCapacityAdvice]:
        """Return one advice per pool that plans a launch, reading each cluster once."""
        if not self.enabled:
            return {}
        targets = [
            (tuple(counts), target)
            for pool, counts in planned
            if counts
            and (target := kubernetes_capacity_target(pool, default_namespace=self.default_namespace)) is not None
        ]
        if not targets:
            return {}
        moment = now or datetime.now(UTC)
        readings = self.read([t for _, t in targets], now=moment)
        reserved: dict[str, dict[tuple[str, str], float]] = {}
        advice: dict[str, ClusterCapacityAdvice] = {}
        for counts, target in sorted(targets, key=lambda item: item[1].pool_id):
            reading = readings.get(target.pool_id)
            balance = reserved.setdefault(reading.queue.cluster_queue, {}) if reading is not None else None
            if reading is not None and balance:
                reading = replace(
                    reading,
                    queue=replace(
                        reading.queue,
                        headroom=tuple(
                            replace(e, reserved=e.reserved + balance.get((e.flavor, e.resource), 0.0))
                            for e in reading.queue.headroom
                        ),
                    ),
                )
            result = self.advise(target, counts, reading, now=moment)
            advice[target.pool_id] = result
            if result.applied and result.allowed_cells and reading is not None and balance is not None:
                _reserve_launches(
                    reading.queue, target.cell_request(counts[0]), target.flavor, result.allowed_cells, balance
                )
        return advice

    def read(
        self, targets: tp.Sequence[PoolCapacityTarget], *, now: datetime | None = None
    ) -> dict[str, ClusterCapacityReading | None]:
        """Read each target's cluster once, sharing a queue two pools point at."""
        api = self._api()
        cluster_queues: dict[tuple[str, str], str | None] = {}
        by_cluster_queue: dict[tuple[str, str], ClusterCapacityReading | None] = {}
        return {t.pool_id: self._read(api, t, cluster_queues, by_cluster_queue, now=now) for t in targets}

    def advise(
        self,
        target: PoolCapacityTarget,
        worker_counts: tp.Sequence[int],
        reading: ClusterCapacityReading | None,
        *,
        now: datetime | None = None,
    ) -> ClusterCapacityAdvice:
        """Return how many of one pool's planned cells the cluster is proven to admit."""
        requested = len(worker_counts)
        shapes = set(worker_counts)
        if len(shapes) > 1:
            return ClusterCapacityAdvice(
                requested_cells=requested,
                allowed_cells=requested,
                state=ClusterCapacityState.UNKNOWN,
                applied=False,
                reason="this pass plans cells of more than one shape, which a single fit cannot bound",
            )
        return advise_launch(requested, reading, target.cell_request(next(iter(shapes), 1)), policy=self.policy, now=now)

    def _api(self) -> KubernetesApi | None:
        try:
            return self._api_factory()
        except Exception:
            logger.debug("no Kubernetes API access for the cluster capacity pass", exc_info=True)
            return None

    def _read(
        self,
        api: KubernetesApi | None,
        target: PoolCapacityTarget,
        cluster_queues: dict[tuple[str, str], str | None],
        by_cluster_queue: dict[tuple[str, str], ClusterCapacityReading | None],
        *,
        now: datetime | None = None,
    ) -> ClusterCapacityReading | None:
        if api is None:
            return None
        key = (target.namespace, target.local_queue)
        try:
            if key not in cluster_queues:
                cluster_queues[key] = local_queue_cluster_queue(api.observe_local_queue(*key))
            if not (cluster_queue := cluster_queues[key]):
                return None
            rkey = (cluster_queue, target.flavor)
            if rkey not in by_cluster_queue:
                by_cluster_queue[rkey] = observe_cluster_capacity(api, cluster_queue, flavor=target.flavor, now=now)
            return by_cluster_queue[rkey]
        except Exception:
            logger.debug("cluster capacity could not be read for pool %s", target.pool_id, exc_info=True)
            return None


def _reserve_launches(
    queue: ClusterQueueCapacity,
    request: tp.Mapping[str, float],
    flavor: str,
    cells: int,
    reserved: dict[tuple[str, str], float],
) -> None:
    by_group: dict[str, list[FlavorHeadroom]] = {}
    for entry in queue.headroom:
        by_group.setdefault(entry.group, []).append(entry)
    for group in sorted(by_group):
        entries = tuple(by_group[group])
        group_resources = {e.resource for e in entries}
        wanted = {res: amt for res, amt in request.items() if res in group_resources}
        if not wanted:
            continue
        flavors = sorted({e.flavor for e in entries})
        candidates = [flavor] if flavor and flavor in flavors else flavors
        group_queue = replace(queue, headroom=entries)
        best = -1
        selected = ""
        for candidate in candidates:
            fit = capacity_fit(group_queue, wanted, flavor=candidate)
            if fit.admits is not None and fit.admits > best:
                best = fit.admits
                selected = candidate
        for resource, amount in wanted.items():
            reserved[(selected, resource)] = reserved.get((selected, resource), 0.0) + amount * cells


__all__ = (
    "CLUSTER_CAPACITY_MAX_AGE_ENV",
    "CLUSTER_CAPACITY_PLANNING_ENV",
    "DEFAULT_NAMESPACE",
    "KUBERNETES_BACKENDS",
    "KUBERNETES_NAMESPACE_ENV",
    "ClusterCapacityPass",
    "PoolCapacityTarget",
    "cluster_capacity_policy_from_env",
    "kubernetes_capacity_target",
)
