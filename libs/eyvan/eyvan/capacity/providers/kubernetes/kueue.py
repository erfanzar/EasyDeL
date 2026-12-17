# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Kueue coexistence safety checks and observed cluster free-capacity reading."""

from __future__ import annotations

import functools
import math
import re
import typing as tp
from dataclasses import dataclass, field
from datetime import datetime

from eyvan._internal.compat import UTC, StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan.capacity import CapacityStatus
from eyvan.capacity.providers.kubernetes.api import ApiObservation, JobStatus, KubernetesApi, capacity_state
from eyvan.capacity.providers.kubernetes.workers import CELL_LABEL

SAFE_PREEMPTION = frozenset({"Never", ""})
_QUANTITY_SUFFIXES: dict[str, float] = {
    "": 1.0,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
    "P": 1e15,
    "E": 1e18,
    "Ki": 2.0**10,
    "Mi": 2.0**20,
    "Gi": 2.0**30,
    "Ti": 2.0**40,
    "Pi": 2.0**50,
    "Ei": 2.0**60,
}
_QUANTITY = re.compile(r"^(?P<number>[+-]?(?:\d+(?:\.\d*)?|\.\d+))(?P<suffix>[a-zA-Z]*)$")
_MAX_EXPLAINED_RESOURCES = 4


@dataclass(frozen=True, slots=True)
class KueueFinding:
    cluster_queue: str
    problem: str
    remedy: str


def inspect_cluster_queue(payload: JsonObject | None, name: str) -> tuple[KueueFinding, ...]:
    if payload is None:
        return (
            KueueFinding(
                name,
                "the ClusterQueue does not exist",
                f"create ClusterQueue {name!r}, or remove queue_name from the pool's provider_options",
            ),
        )
    spec = payload.get("spec") if is_json_object(payload.get("spec")) else {}
    preemption = spec.get("preemption") if is_json_object(spec.get("preemption")) else {}
    return tuple(
        KueueFinding(name, f"preemption.{key} is {val!r}", remedy)
        for key, remedy in (
            ("withinClusterQueue", "set it to 'Never'; Kueue eviction destroys pods with no checkpoint hook"),
            ("reclaimWithinCohort", "set it to 'Never'; another cohort's queue must not reclaim Eyvan's capacity"),
        )
        if (val := str(preemption.get(key, ""))) not in SAFE_PREEMPTION
    )


def foreign_workloads(workloads: tp.Sequence[JsonObject]) -> tuple[str, ...]:
    foreign: list[str] = []
    for w in workloads:
        if not is_json_object(w):
            continue
        meta = w.get("metadata") if is_json_object(w.get("metadata")) else {}
        labels = meta.get("labels") if is_json_object(meta.get("labels")) else {}
        if not labels.get(CELL_LABEL):
            foreign.append(str(meta.get("name", "<unnamed>")))
    return tuple(sorted(foreign))


class ClusterCapacityState(StrEnum):
    OBSERVED = "observed"
    UNKNOWN = "unknown"


@functools.lru_cache(maxsize=512)
def _parse_quantity_str(text: str) -> float | None:
    s = text.strip()
    if not s:
        return None
    if (m := _QUANTITY.match(s)) is not None and (mult := _QUANTITY_SUFFIXES.get(m.group("suffix"))) is not None:
        n = float(m.group("number")) * mult
        return n if math.isfinite(n) and n >= 0 else None
    try:
        n = float(s)
    except ValueError:
        return None
    return n if math.isfinite(n) and n >= 0 else None


def parse_quantity(value: JsonValue) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        n = float(value)
        return n if math.isfinite(n) and n >= 0 else None
    return _parse_quantity_str(value) if isinstance(value, str) else None


@dataclass(frozen=True, slots=True)
class FlavorHeadroom:
    flavor: str
    resource: str
    nominal_quota: float
    reserved: float
    exact: bool
    group: int = 0

    @property
    def free(self) -> float:
        return max(self.nominal_quota - self.reserved, 0.0)


@dataclass(frozen=True, slots=True)
class NodeAllocatable:
    state: ClusterCapacityState
    reason: str = ""
    allocatable: dict[str, float] = field(default_factory=dict)
    node_count: int = 0
    complete: bool = True


@dataclass(frozen=True, slots=True)
class ClusterQueueCapacity:
    cluster_queue: str
    state: ClusterCapacityState
    reason: str = ""
    headroom: tuple[FlavorHeadroom, ...] = ()
    cohort: str = ""
    pending_workloads: int = 0
    admitted_workloads: int = 0
    active: bool | None = None

    def free(self, resource: str, *, flavor: str = "") -> tuple[float, bool] | None:
        if self.state is not ClusterCapacityState.OBSERVED:
            return None
        matching = [e for e in self.headroom if e.resource == resource and (not flavor or e.flavor == flavor)]
        return (max(e.free for e in matching), all(e.exact for e in matching)) if matching else None


def _unknown_queue(name: str, reason: str) -> ClusterQueueCapacity:
    return ClusterQueueCapacity(cluster_queue=name, state=ClusterCapacityState.UNKNOWN, reason=reason)


def _json_objects(value: JsonValue) -> tuple[JsonObject, ...]:
    return tuple(i for i in value if is_json_object(i)) if isinstance(value, list) else ()


def _non_negative_int(value: JsonValue) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _condition_bool(conditions: JsonValue, cond_type: str) -> bool | None:
    for c in _json_objects(conditions):
        if str(c.get("type", "")) == cond_type:
            v = str(c.get("status", ""))
            return True if v == "True" else (False if v == "False" else None)
    return None


def _flavor_resource_totals(value: JsonValue) -> dict[tuple[str, str], float] | None:
    if not isinstance(value, list):
        return None
    totals: dict[tuple[str, str], float] = {}
    for flavor in _json_objects(value):
        if not (fname := str(flavor.get("name", "") or "")):
            return None
        for res in _json_objects(flavor.get("resources")):
            rname = str(res.get("name", "") or "")
            amt = parse_quantity(res.get("total"))
            if not rname or amt is None:
                return None
            totals[(fname, rname)] = amt
    return totals


def read_cluster_queue_capacity(observation: ApiObservation, name: str) -> ClusterQueueCapacity:
    if observation.unreadable:
        return _unknown_queue(name, f"the ClusterQueue could not be read: {observation.reason}")
    if (payload := observation.payload) is None:
        return _unknown_queue(name, "the ClusterQueue does not exist")
    spec = payload.get("spec") if is_json_object(payload.get("spec")) else {}
    status = payload.get("status") if is_json_object(payload.get("status")) else {}
    if (reservation := _flavor_resource_totals(status.get("flavorsReservation"))) is None:
        return _unknown_queue(name, "the ClusterQueue reports no flavorsReservation yet")
    cohort = str(spec.get("cohort", "") or "")
    headroom: list[FlavorHeadroom] = []
    for idx, group in enumerate(_json_objects(spec.get("resourceGroups"))):
        for flavor in _json_objects(group.get("flavors")):
            if not (fname := str(flavor.get("name", "") or "")):
                continue
            for res in _json_objects(flavor.get("resources")):
                rname = str(res.get("name", "") or "")
                nom = parse_quantity(res.get("nominalQuota"))
                if not rname or nom is None or (reserved := reservation.get((fname, rname))) is None:
                    continue
                borrowing = parse_quantity(res.get("borrowingLimit"))
                headroom.append(FlavorHeadroom(fname, rname, nom, reserved, not cohort or borrowing == 0.0, idx))
    if not headroom:
        return _unknown_queue(name, "the ClusterQueue declares no readable resource quota")
    return ClusterQueueCapacity(
        cluster_queue=name,
        state=ClusterCapacityState.OBSERVED,
        headroom=tuple(headroom),
        cohort=cohort,
        pending_workloads=_non_negative_int(status.get("pendingWorkloads")),
        admitted_workloads=_non_negative_int(status.get("admittedWorkloads")),
        active=_condition_bool(status.get("conditions"), "Active"),
    )


def resource_flavor_node_labels(observation: ApiObservation) -> dict[str, str] | None:
    if (
        observation.unreadable
        or observation.payload is None
        or not is_json_object(spec := observation.payload.get("spec"))
    ):
        return None
    if (labels := spec.get("nodeLabels")) is None:
        return {}
    return {k: str(v) for k, v in labels.items() if isinstance(v, str)} if is_json_object(labels) else None


def node_label_selector(labels: tp.Mapping[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(labels.items()))


def read_node_allocatable(observation: ApiObservation) -> NodeAllocatable:
    if observation.unreadable:
        return NodeAllocatable(ClusterCapacityState.UNKNOWN, f"nodes could not be read: {observation.reason}")
    if (payload := observation.payload) is None:
        return NodeAllocatable(ClusterCapacityState.UNKNOWN, "node list was absent")
    if not isinstance(items := payload.get("items"), list):
        return NodeAllocatable(ClusterCapacityState.UNKNOWN, "node list payload had no items list")
    meta = payload.get("metadata") if is_json_object(payload.get("metadata")) else {}
    complete = not bool(meta.get("continue"))
    totals = {}
    counted = 0
    for item in items:
        if not is_json_object(item):
            complete = False
            continue
        spec = item.get("spec") if is_json_object(item.get("spec")) else {}
        status = item.get("status") if is_json_object(item.get("status")) else {}
        ready = False if spec.get("unschedulable") is True else _condition_bool(status.get("conditions"), "Ready")
        if ready is None:
            complete = False
            continue
        if not ready:
            continue
        alloc = status.get("allocatable")
        if not is_json_object(alloc):
            complete = False
            continue
        parsed: dict[str, float] = {}
        ok = True
        for res, raw in alloc.items():
            if (amt := parse_quantity(raw)) is None:
                ok = False
                break
            parsed[res] = amt
        if not ok:
            complete = False
            continue
        counted += 1
        for res, amt in parsed.items():
            totals[res] = totals.get(res, 0.0) + amt
    return NodeAllocatable(ClusterCapacityState.OBSERVED, allocatable=totals, node_count=counted, complete=complete)


@dataclass(frozen=True, slots=True)
class ClusterCapacityReading:
    queue: ClusterQueueCapacity
    observed_at: datetime
    nodes: NodeAllocatable = field(default_factory=lambda: NodeAllocatable(state=ClusterCapacityState.UNKNOWN))
    flavor: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.observed_at, datetime) or self.observed_at.tzinfo is None:
            raise ValueError("observed_at must be a timezone-aware datetime")
        object.__setattr__(self, "observed_at", self.observed_at.astimezone(UTC))

    @property
    def state(self) -> ClusterCapacityState:
        return self.queue.state


def observe_cluster_capacity(
    api: KubernetesApi, cluster_queue: str, *, flavor: str = "", now: datetime | None = None
) -> ClusterCapacityReading:
    queue = read_cluster_queue_capacity(api.observe_cluster_queue(cluster_queue), cluster_queue)
    nodes = NodeAllocatable(ClusterCapacityState.UNKNOWN, "no ResourceFlavor was named")
    if flavor:
        labels = resource_flavor_node_labels(api.observe_resource_flavor(flavor))
        nodes = (
            NodeAllocatable(ClusterCapacityState.UNKNOWN, f"ResourceFlavor {flavor!r} could not be read")
            if labels is None
            else read_node_allocatable(api.observe_nodes(label_selector=node_label_selector(labels)))
        )
    return ClusterCapacityReading(queue=queue, nodes=nodes, flavor=flavor, observed_at=now or datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class CapacityFit:
    state: ClusterCapacityState
    admits: int | None = None
    exact: bool = False
    limiting_resource: str = ""
    reason: str = ""

    @property
    def blocked(self) -> bool:
        return self.state is ClusterCapacityState.OBSERVED and self.admits == 0 and self.exact


def capacity_fit(
    capacity: ClusterQueueCapacity, request: tp.Mapping[str, JsonValue], *, flavor: str = ""
) -> CapacityFit:
    if capacity.state is not ClusterCapacityState.OBSERVED:
        return CapacityFit(ClusterCapacityState.UNKNOWN, reason=capacity.reason)
    wanted: dict[str, float] = {}
    for res, raw in request.items():
        if (amt := parse_quantity(raw)) is None:
            return CapacityFit(ClusterCapacityState.UNKNOWN, reason=f"requested quantity for {res!r} is unreadable")
        if amt > 0:
            wanted[res] = amt
    if not wanted:
        return CapacityFit(ClusterCapacityState.UNKNOWN, reason="the request names no positive resource")
    groups: dict[int, set[str]] = {}
    flavors_by_group: dict[int, set[str]] = {}
    idx: dict[tuple[int, str, str], FlavorHeadroom] = {}
    for e in capacity.headroom:
        flavors_by_group.setdefault(e.group, set()).add(e.flavor)
        if e.resource in wanted:
            groups.setdefault(e.group, set()).add(e.resource)
            idx.setdefault((e.group, e.flavor, e.resource), e)
    if missing := sorted(set(wanted) - {r for rs in groups.values() for r in rs}):
        return CapacityFit(ClusterCapacityState.UNKNOWN, reason=f"the ClusterQueue declares no quota for {missing[0]!r}")
    admits = None
    limiting = ""
    exact = True
    for group, resources in sorted(groups.items()):
        sres = sorted(resources)
        cands = [flavor] if flavor and flavor in flavors_by_group[group] else sorted(flavors_by_group[group])
        best = -1
        best_res = ""
        fitting = 0
        for cand in cands:
            cnt = None
            cres = ""
            cexact = True
            for res in sres:
                if (e := idx.get((group, cand, res))) is None:
                    cnt = None
                    break
                cexact = cexact and e.exact
                fits = math.floor(e.free / wanted[res] + 1e-9)
                if cnt is None or fits < cnt:
                    cnt = fits
                    cres = res
            if cnt is None:
                continue
            exact = exact and cexact
            if cnt > 0:
                fitting += 1
            if cnt > best:
                best = cnt
                best_res = cres
        exact = exact and fitting <= 1
        if best < 0:
            return CapacityFit(
                ClusterCapacityState.UNKNOWN,
                reason=f"no ResourceFlavor covers every requested resource in group {group}",
            )
        if admits is None or best < admits:
            admits = best
            limiting = best_res
    if admits is None:
        return CapacityFit(ClusterCapacityState.UNKNOWN, reason="the request names no positive resource")
    return CapacityFit(ClusterCapacityState.OBSERVED, admits=admits, exact=exact, limiting_resource=limiting)


@dataclass(frozen=True, slots=True)
class ClusterCapacityExplanation:
    state: ClusterCapacityState
    blocked: bool
    summary: str
    remedy: str = ""
    fit: CapacityFit = field(default_factory=lambda: CapacityFit(state=ClusterCapacityState.UNKNOWN))

    @property
    def detail(self) -> str:
        return f"{self.summary}; {self.remedy}" if self.remedy else self.summary


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def explain_cluster_capacity(
    reading: ClusterCapacityReading, request: tp.Mapping[str, JsonValue]
) -> ClusterCapacityExplanation:
    queue = reading.queue
    fit = capacity_fit(queue, request, flavor=reading.flavor)
    if fit.state is not ClusterCapacityState.OBSERVED:
        return ClusterCapacityExplanation(
            ClusterCapacityState.UNKNOWN,
            False,
            f"cluster free capacity for ClusterQueue {queue.cluster_queue!r} is unknown: "
            f"{fit.reason or queue.reason or 'nothing was established'}",
            "grant the Eyvan ServiceAccount 'get' on clusterqueues, resourceflavors and nodes, "
            "or leave cluster capacity out of planning; it is not being used as one",
            fit,
        )
    parts = [
        f"{r} free {_fmt(avail[0])}{'' if avail[1] else ' or more'}"
        for r in sorted(request)[:_MAX_EXPLAINED_RESOURCES]
        if (avail := queue.free(r, flavor=reading.flavor)) is not None
    ]
    queued = f", {queue.pending_workloads} workload(s) already pending" if queue.pending_workloads else ""
    verdict = (
        "admits no further cell of this shape"
        if fit.blocked
        else f"admits {fit.admits}{'' if fit.exact else ' or more'} cell(s) of this shape"
    )
    quota_text = "; ".join(parts) if parts else "no matching resource quota"
    summary = f"ClusterQueue {queue.cluster_queue!r} {verdict}: {quota_text}{queued}"
    if fit.blocked:
        res = fit.limiting_resource or "the requested resource"
        rems = [f"raise nominalQuota for {res} on ClusterQueue {queue.cluster_queue!r}", f"add nodes backing {res}"]
        if queue.admitted_workloads:
            rems.append(f"or wait for {queue.admitted_workloads} admitted workload(s) to finish")
        if queue.active is False:
            rems.append("and note Kueue reports this ClusterQueue as not Active")
        remedy = ", ".join(rems) + "."
    else:
        remedy = ""
        nodes = reading.nodes
        if nodes.state is ClusterCapacityState.OBSERVED and nodes.complete and fit.limiting_resource:
            res = fit.limiting_resource
            quota = sum(
                e.nominal_quota
                for e in queue.headroom
                if e.resource == res and (not reading.flavor or e.flavor == reading.flavor)
            )
            alloc = nodes.allocatable.get(res, 0.0)
            if quota > alloc:
                remedy = (
                    f"note ClusterQueue nominalQuota for {res} is {_fmt(quota)} but the "
                    f"{nodes.node_count} node(s) backing ResourceFlavor {reading.flavor!r} allocate only "
                    f"{_fmt(alloc)}; the quota is not fully backed by hardware."
                )
    return ClusterCapacityExplanation(ClusterCapacityState.OBSERVED, fit.blocked, summary, remedy, fit)


def cell_capacity_state(
    status: JobStatus, explanation: ClusterCapacityExplanation | None = None
) -> tuple[CapacityStatus, str]:
    state, detail = capacity_state(status)
    if (
        explanation is not None
        and state is CapacityStatus.WAITING
        and explanation.state is ClusterCapacityState.OBSERVED
        and explanation.blocked
    ):
        return state, f"{detail}; {explanation.detail}"
    return state, detail


__all__ = (
    "SAFE_PREEMPTION",
    "CapacityFit",
    "ClusterCapacityExplanation",
    "ClusterCapacityReading",
    "ClusterCapacityState",
    "ClusterQueueCapacity",
    "FlavorHeadroom",
    "KueueFinding",
    "NodeAllocatable",
    "capacity_fit",
    "cell_capacity_state",
    "explain_cluster_capacity",
    "foreign_workloads",
    "inspect_cluster_queue",
    "node_label_selector",
    "observe_cluster_capacity",
    "parse_quantity",
    "read_cluster_queue_capacity",
    "read_node_allocatable",
    "resource_flavor_node_labels",
)
