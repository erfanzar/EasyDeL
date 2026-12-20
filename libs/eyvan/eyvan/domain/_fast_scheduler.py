# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Optional PyO3 ``eyvancore`` accelerator adapter for :class:`eyvan.domain.scheduler.Scheduler`."""

from __future__ import annotations

import importlib
import typing as tp
import warnings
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

_RawRes: tp.TypeAlias = list[tuple[str, str]]
_RawCP: tp.TypeAlias = tuple[str, int, int | None, bool]
_RawLease: tp.TypeAlias = tuple[
    str, str, int, tuple[str, str, str], str, _RawRes, int, str, str, _RawRes, _RawCP, bool, int, tuple[int, ...]
]
_RawScore: tp.TypeAlias = tuple[int, int, int, int, int, bool, str, str, str]
_RawPlacement: tp.TypeAlias = tuple[str, _RawLease, _RawScore, list[_RawLease]]
_RawVictim: tp.TypeAlias = tuple[str, str, str, int]
_RawPreemption: tp.TypeAlias = tuple[str, str, list[_RawVictim], _RawLease, _RawScore]
_RawInfeas: tp.TypeAlias = tuple[str, str, str, list[tuple[str, str, str]]]
_RawResult: tp.TypeAlias = tuple[list[_RawPlacement], list[_RawPreemption], list[_RawInfeas], list[str]]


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
    ) -> _RawResult: ...


def _load_native() -> _EyvanCoreModule | None:
    try:
        module = importlib.import_module("eyvancore")
    except ImportError:
        return None
    if not hasattr(module, "schedule_snapshot"):
        return None
    if getattr(module, "SUPPORTS_MAY_PREEMPT", False) is not True:
        warnings.warn(
            "Ignoring outdated eyvancore: rebuild it with per-workload preemption permissions",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return tp.cast(_EyvanCoreModule, module)


def is_eyvancore_available() -> bool:
    """Return whether a compatible native ``eyvancore`` extension is importable."""
    return _load_native() is not None


def eyvancore_version() -> str | None:
    """Return the loaded ``eyvancore`` version string, or ``None`` if unavailable."""
    module = _load_native()
    return None if module is None else str(getattr(module, "__version__", ""))


def _res(pairs: _RawRes) -> ResourceVector:
    return ResourceVector((name, Decimal(val)) for name, val in pairs) if pairs else ResourceVector()


def _lease(raw: _RawLease) -> CapacityLease:
    lid, wid, att, ident, cid, res, prio, hourly, reserved, hours, cp, rev, epoch, chips = raw
    return CapacityLease(
        lid,
        wid,
        att,
        WorkloadIdentity(*ident),
        cid,
        _res(res),
        PriorityBand(prio),
        Decimal(hourly),
        Decimal(reserved),
        _res(hours),
        CheckpointPolicy(CheckpointMode(cp[0]), cp[1], cp[2], cp[3]),
        rev,
        epoch,
        chips,
    )


def _score(raw: _RawScore) -> PlacementScore:
    return PlacementScore(raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], Decimal(raw[6]), Decimal(raw[7]), raw[8])


def _materialize_result(raw: _RawResult) -> SchedulingResult:
    raw_p, raw_pre, raw_inf, order = raw
    return SchedulingResult(
        tuple(
            PlacementDecision(wid, _lease(ls), _score(sc), tuple(_lease(m) for m in mem)) for wid, ls, sc, mem in raw_p
        ),
        tuple(
            PreemptionPlan(
                wid,
                cid,
                tuple(PreemptionVictim(lid, vwid, PreemptionActionKind(a), g) for lid, vwid, a, g in victims),
                _lease(repl),
                _score(sc),
            )
            for wid, cid, victims, repl, sc in raw_pre
        ),
        tuple(
            Infeasibility(
                wid,
                InfeasibilityCode(code),
                msg,
                tuple(CellInfeasibility(cid, InfeasibilityCode(cc), cm) for cid, cc, cm in cs),
            )
            for wid, code, msg, cs in raw_inf
        ),
        tuple(order),
    )


class FastScheduler(Scheduler):
    """Drop-in :class:`Scheduler` subclass backed by ``eyvancore`` when installed."""

    def __init__(self, *, currency: str = "USD", use_native: bool | None = None) -> None:
        super().__init__(currency=currency)
        if use_native is False:
            self._native: _EyvanCoreModule | None = None
        else:
            native = _load_native()
            if use_native is True and native is None:
                raise RuntimeError(
                    "eyvancore native scheduler extension is requested (use_native=True) but missing or incompatible"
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
        ctx = getcontext()
        if self._native is None or ctx.rounding != ROUND_HALF_EVEN:
            return super().schedule(workloads, cells, leases=leases, quotas=quotas, budgets=budgets)
        return _materialize_result(
            self._native.schedule_snapshot(self._currency, workloads, cells, leases, quotas, budgets, ctx.prec)
        )


__all__ = ("FastScheduler", "eyvancore_version", "is_eyvancore_available")
