# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Optional PyO3 ``eyvancore`` accelerator adapter for :class:`eyvan.domain.scheduler.Scheduler`.

When the optional ``eyvancore`` native extension is installed, :class:`FastScheduler`
dispatches scheduling snapshots once per pass across FFI with the GIL released and
reconstructs exact Eyvan domain result objects. When ``eyvancore`` is absent (or a
caller uses a non-default Decimal rounding mode), it falls back transparently to the
pure-Python reference :class:`~eyvan.domain.scheduler.Scheduler`.
"""

from __future__ import annotations

import importlib
import typing as tp
from decimal import ROUND_HALF_EVEN, Decimal, getcontext

from .models import (
    Budget,
    CapacityCell,
    CapacityLease,
    CellInfeasibility,
    CheckpointMode,
    CheckpointPolicy,
    Infeasibility,
    InfeasibilityCode,
    PlacementDecision,
    PlacementScore,
    PreemptionActionKind,
    PreemptionPlan,
    PreemptionVictim,
    PriorityBand,
    Quota,
    ResourceVector,
    SchedulingResult,
    WorkloadIdentity,
    WorkloadSpec,
)
from .scheduler import Scheduler

_RawResources: tp.TypeAlias = list[tuple[str, str]]
_RawCheckpointPolicy: tp.TypeAlias = tuple[str, int, int | None, bool]
_RawLease: tp.TypeAlias = tuple[
    str,
    str,
    int,
    tuple[str, str, str],
    str,
    _RawResources,
    int,
    str,
    str,
    _RawResources,
    _RawCheckpointPolicy,
    bool,
    int,
    tuple[int, ...],
]
_RawScore: tp.TypeAlias = tuple[int, int, int, int, int, bool, str, str, str]
_RawPlacement: tp.TypeAlias = tuple[str, _RawLease, _RawScore, list[_RawLease]]
_RawVictim: tp.TypeAlias = tuple[str, str, str, int]
_RawPreemption: tp.TypeAlias = tuple[str, str, list[_RawVictim], _RawLease, _RawScore]
_RawCellInfeasibility: tp.TypeAlias = tuple[str, str, str]
_RawInfeasibility: tp.TypeAlias = tuple[str, str, str, list[_RawCellInfeasibility]]
_RawScheduleResult: tp.TypeAlias = tuple[
    list[_RawPlacement],
    list[_RawPreemption],
    list[_RawInfeasibility],
    list[str],
]


class _EyvanCoreModule(tp.Protocol):
    __version__: str

    def schedule_snapshot(
        self,
        currency: str,
        workloads: tp.Iterable[WorkloadSpec],
        cells: tp.Iterable[CapacityCell],
        leases: tp.Iterable[CapacityLease] = (),
        quotas: tp.Iterable[Quota] = (),
        budgets: tp.Iterable[Budget] = (),
        prec: int = 28,
    ) -> _RawScheduleResult: ...


def _load_native() -> _EyvanCoreModule | None:
    """Import ``eyvancore`` if installed, returning ``None`` when unavailable."""

    try:
        module = importlib.import_module("eyvancore")
    except ImportError:
        return None
    if not hasattr(module, "schedule_snapshot"):
        return None
    return tp.cast(_EyvanCoreModule, module)


def is_eyvancore_available() -> bool:
    """Return whether the optional native ``eyvancore`` extension is importable."""

    return _load_native() is not None


def eyvancore_version() -> str | None:
    """Return the loaded ``eyvancore`` version string, or ``None`` if unavailable."""

    module = _load_native()
    if module is None:
        return None
    return str(getattr(module, "__version__", ""))


def _materialize_resources(pairs: _RawResources) -> ResourceVector:
    if not pairs:
        return ResourceVector()
    return ResourceVector((name, Decimal(value)) for name, value in pairs)


def _materialize_lease(raw: _RawLease) -> CapacityLease:
    (
        lease_id,
        workload_id,
        attempt,
        (tenant_id, project_id, principal_id),
        cell_id,
        resources,
        priority,
        hourly_cost,
        reserved_cost,
        resource_hours,
        (cp_mode, cp_grace, cp_interval, cp_forced),
        revocable,
        fencing_epoch,
        tpu_chips,
    ) = raw
    return CapacityLease(
        lease_id=lease_id,
        workload_id=workload_id,
        attempt=attempt,
        identity=WorkloadIdentity(tenant_id, project_id, principal_id),
        cell_id=cell_id,
        resources=_materialize_resources(resources),
        priority=PriorityBand(priority),
        hourly_cost=Decimal(hourly_cost),
        reserved_cost=Decimal(reserved_cost),
        resource_hours_reserved=_materialize_resources(resource_hours),
        checkpoint_policy=CheckpointPolicy(
            mode=CheckpointMode(cp_mode),
            grace_period_seconds=cp_grace,
            checkpoint_interval_seconds=cp_interval,
            allow_forced_termination=cp_forced,
        ),
        revocable=revocable,
        fencing_epoch=fencing_epoch,
        tpu_chips=tpu_chips,
    )


def _materialize_score(raw: _RawScore) -> PlacementScore:
    (
        preferred_cell_rank,
        preferred_label_misses,
        route_priority,
        capacity_class_rank,
        startup_latency_seconds,
        cost_unknown,
        estimated_cost,
        fractional_waste,
        cell_id,
    ) = raw
    return PlacementScore(
        preferred_cell_rank=preferred_cell_rank,
        preferred_label_misses=preferred_label_misses,
        route_priority=route_priority,
        capacity_class_rank=capacity_class_rank,
        startup_latency_seconds=startup_latency_seconds,
        cost_unknown=cost_unknown,
        estimated_cost=Decimal(estimated_cost),
        fractional_waste=Decimal(fractional_waste),
        cell_id=cell_id,
    )


def _materialize_result(raw: _RawScheduleResult) -> SchedulingResult:
    raw_placements, raw_preemptions, raw_infeasibilities, considered_order = raw
    placements = tuple(
        PlacementDecision(
            workload_id=workload_id,
            lease=_materialize_lease(lease),
            score=_materialize_score(score),
            member_leases=tuple(_materialize_lease(member) for member in members),
        )
        for workload_id, lease, score, members in raw_placements
    )
    preemptions = tuple(
        PreemptionPlan(
            workload_id=workload_id,
            cell_id=cell_id,
            victims=tuple(
                PreemptionVictim(
                    lease_id=v_lease_id,
                    workload_id=v_workload_id,
                    action=PreemptionActionKind(v_action),
                    grace_period_seconds=v_grace,
                )
                for v_lease_id, v_workload_id, v_action, v_grace in victims
            ),
            replacement_lease=_materialize_lease(replacement),
            score=_materialize_score(score),
        )
        for workload_id, cell_id, victims, replacement, score in raw_preemptions
    )
    infeasibilities = tuple(
        Infeasibility(
            workload_id=workload_id,
            code=InfeasibilityCode(code),
            message=message,
            cells=tuple(
                CellInfeasibility(
                    cell_id=c_id,
                    code=InfeasibilityCode(c_code),
                    message=c_msg,
                )
                for c_id, c_code, c_msg in cells
            ),
        )
        for workload_id, code, message, cells in raw_infeasibilities
    )
    return SchedulingResult(
        placements=placements,
        preemptions=preemptions,
        infeasibilities=infeasibilities,
        considered_order=tuple(considered_order),
    )


class FastScheduler(Scheduler):
    """Drop-in :class:`Scheduler` subclass backed by ``eyvancore`` when installed.

    Args:
        currency: Currency represented by cell unit prices.
        use_native: Backend selection policy:
            - ``None`` (default): automatically use ``eyvancore`` when importable,
              otherwise fall back to pure-Python :class:`Scheduler`.
            - ``True``: require ``eyvancore`` (raises :class:`RuntimeError` if absent).
            - ``False``: force pure-Python :class:`Scheduler`.
    """

    def __init__(self, *, currency: str = "USD", use_native: bool | None = None) -> None:
        super().__init__(currency=currency)
        if use_native is False:
            self._native: _EyvanCoreModule | None = None
        else:
            native = _load_native()
            if use_native is True and native is None:
                raise RuntimeError(
                    "eyvancore native scheduler extension is requested (use_native=True) but not installed"
                )
            self._native = native

    @property
    def using_native(self) -> bool:
        """Return whether this scheduler instance dispatches to ``eyvancore``."""

        return self._native is not None

    @property
    def backend(self) -> tp.Literal["eyvancore", "python"]:
        """Return the active scheduling backend name."""

        return "eyvancore" if self._native is not None else "python"

    def schedule(
        self,
        workloads: tp.Iterable[WorkloadSpec],
        cells: tp.Iterable[CapacityCell],
        *,
        leases: tp.Iterable[CapacityLease] = (),
        quotas: tp.Iterable[Quota] = (),
        budgets: tp.Iterable[Budget] = (),
    ) -> SchedulingResult:
        if self._native is None:
            return super().schedule(
                workloads,
                cells,
                leases=leases,
                quotas=quotas,
                budgets=budgets,
            )
        context = getcontext()
        if context.rounding != ROUND_HALF_EVEN:
            return super().schedule(
                workloads,
                cells,
                leases=leases,
                quotas=quotas,
                budgets=budgets,
            )
        raw = self._native.schedule_snapshot(
            self._currency,
            workloads,
            cells,
            leases,
            quotas,
            budgets,
            context.prec,
        )
        return _materialize_result(raw)


__all__ = ("FastScheduler", "eyvancore_version", "is_eyvancore_available")
