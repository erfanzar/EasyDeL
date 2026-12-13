# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exact Decimal money and resource-hour arithmetic."""

from __future__ import annotations

import math
import typing as tp
from decimal import Decimal, Overflow, localcontext

_QUANTUM = Decimal("0.0000000001")


def money(value: float | int | str | Decimal) -> Decimal:
    """Return ``value`` as an exact Decimal via ``str`` for finite floats."""

    amount = value if isinstance(value, Decimal) else Decimal(str(value))
    if not amount.is_finite():
        raise ValueError(f"money must be finite, got {value!r}")
    return amount


def total(*values: float | int | str | Decimal) -> float:
    """Sum money exactly, returning a JSON-representable float."""

    try:
        with localcontext():
            amount = sum((money(value) for value in values), Decimal(0))
    except Overflow as exc:
        raise ValueError("money result must be a finite float") from exc
    return _to_float(amount)


def cost_for_hours(hourly_cost: float | int | str | Decimal, hours: float | int | str | Decimal) -> float:
    """Return the cost of holding capacity priced at ``hourly_cost`` for ``hours``."""

    try:
        with localcontext():
            amount = money(hourly_cost) * money(hours)
    except Overflow as exc:
        raise ValueError("money result must be a finite float") from exc
    return _to_float(amount)


def scale(values: tp.Mapping[str, float], factor: float | int | str | Decimal) -> dict[str, float]:
    """Scale a resource-hour vector, dropping entries that scale to nothing."""

    multiplier = money(factor)
    return {name: q for name, qty in values.items() if (q := cost_for_hours(qty, multiplier))}


def _to_float(value: Decimal) -> float:
    if not value.is_finite() or not math.isfinite(float(value)):
        raise ValueError("money result must be a finite float")
    with localcontext() as context:
        context.prec = max(context.prec, (value.adjusted() if value else 0) + 12)
        rounded = value.quantize(_QUANTUM)
    result = float(rounded)
    if not math.isfinite(result):
        raise ValueError("money result must be a finite float")
    return result


__all__ = ("cost_for_hours", "money", "scale", "total")
