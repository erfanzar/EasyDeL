# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Asset-locality preference index combining managed stages, agent reports, and lease history."""

from __future__ import annotations

import typing as tp
from collections import defaultdict
from datetime import datetime, timedelta

from eyvan.records import CellRecord, CellStageRecord, LeaseRecord, WorkloadRecord
from eyvan.server.service.stage import confirmed_stage_index

DEFAULT_LOCALITY_TTL_S = 6 * 3_600
MAX_PREFERRED_CELLS = 8


def _prepend_unique(index: dict[str, list[str]], asset: str, cell_ids: tp.Sequence[str]) -> None:
    seen = set(cell_ids)
    index[asset] = [*cell_ids, *(cid for cid in index.get(asset, ()) if cid not in seen)]


def build_index(
    workloads: tp.Sequence[WorkloadRecord],
    leases: tp.Sequence[LeaseRecord],
    *,
    now: datetime,
    ttl_s: float = DEFAULT_LOCALITY_TTL_S,
    cells: tp.Sequence[CellRecord] = (),
    stages: tp.Sequence[CellStageRecord] = (),
) -> dict[str, tuple[str, ...]]:
    """Map each named asset to ranked cells: confirmed stages > agent reports > recent leases."""

    cutoff = now - timedelta(seconds=ttl_s)
    assets_by_workload = {w.id: w.spec.named_assets for w in workloads if w.spec.named_assets}
    seen: dict[tuple[str, str], datetime] = {}
    for lease in leases:
        assets = assets_by_workload.get(lease.workload_id)
        if not assets:
            continue
        stamp = lease.updated_at or lease.created_at
        if stamp < cutoff:
            continue
        for asset in assets:
            key = (asset, lease.cell_id)
            if key not in seen or seen[key] < stamp:
                seen[key] = stamp

    ranked: defaultdict[str, list[tuple[datetime, str]]] = defaultdict(list)
    for (asset, cell_id), stamp in seen.items():
        ranked[asset].append((stamp, cell_id))
    index: dict[str, list[str]] = {
        asset: [cid for _, cid in sorted(entries, reverse=True)] for asset, entries in ranked.items()
    }

    reported: defaultdict[str, list[str]] = defaultdict(list)
    for cell in sorted(cells, key=lambda c: c.id):
        for asset in cell.materialized_assets:
            reported[asset].append(cell.id)
    for asset, cell_ids in reported.items():
        _prepend_unique(index, asset, cell_ids)
    for asset, cell_ids in confirmed_stage_index(stages, cells).items():
        _prepend_unique(index, asset, cell_ids)
    return {asset: tuple(entries) for asset, entries in index.items()}


def preferred_cells_for(
    assets: tp.Sequence[str],
    index: tp.Mapping[str, tp.Sequence[str]],
    *,
    limit: int = MAX_PREFERRED_CELLS,
) -> tuple[str, ...]:
    """Rank cells by asset hit count, best signal rank, and cell ID."""

    if not assets:
        return ()
    hits: defaultdict[str, int] = defaultdict(int)
    best_rank: dict[str, int] = {}
    for asset in assets:
        for rank, cell_id in enumerate(index.get(asset, ())):
            hits[cell_id] += 1
            best_rank[cell_id] = min(best_rank.get(cell_id, rank), rank)
    return tuple(sorted(hits, key=lambda cid: (-hits[cid], best_rank[cid], cid))[:limit])


__all__ = (
    "DEFAULT_LOCALITY_TTL_S",
    "MAX_PREFERRED_CELLS",
    "build_index",
    "preferred_cells_for",
)
