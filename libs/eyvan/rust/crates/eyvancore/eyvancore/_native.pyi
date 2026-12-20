# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import typing as tp

__version__: str
SUPPORTS_MAY_PREEMPT: bool

def allowed_chip_counts(chips_per_host: int) -> tuple[int, ...]: ...
def chip_request_error(
    count: int,
    indexes: tp.Sequence[int] | None,
    total_chips: int,
    chips_per_host: int,
) -> str | None: ...
def pick_chips(
    free: tp.Iterable[int],
    count: int,
    indexes: tp.Sequence[int] | None,
    total_chips: int,
    chips_per_host: int,
) -> tuple[int, ...] | None: ...
def schedule_snapshot(
    currency: str,
    workloads: tp.Iterable[tp.Any],
    cells: tp.Iterable[tp.Any],
    leases: tp.Iterable[tp.Any] = (),
    quotas: tp.Iterable[tp.Any] = (),
    budgets: tp.Iterable[tp.Any] = (),
    prec: int = 28,
) -> tuple[list[tp.Any], list[tp.Any], list[tp.Any], list[str]]: ...
