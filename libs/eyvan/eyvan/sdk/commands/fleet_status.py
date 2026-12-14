# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Human-oriented rendering for fleet status."""

from __future__ import annotations

import importlib
import typing as tp
from dataclasses import dataclass, field
from datetime import UTC, datetime

import click

if tp.TYPE_CHECKING:
    from collections.abc import Mapping

    from rich.console import Console
    from rich.table import Table

    from eyvan import records as _rec
    from eyvan.server.api.schemas import FleetStatusResponse

_ATTENTION_CELL_LIMIT = 12
_STATE_STYLES = {
    "ready": "green",
    "unavailable": "bold red",
    "registering": "yellow",
    "draining": "yellow",
    "deleting": "yellow",
}
_COL_MODES: dict[str, tuple[str, tp.Any]] = {
    "fold": ("overflow", "fold"),
    "nowrap": ("no_wrap", True),
    "right": ("justify", "right"),
}
_KV_COLS = (("Field", "bold cyan", "13"), ("Value", "white", "fold"))
_POOL_COLS = tuple(
    c.split("|")
    for c in "Type|bold white|nowrap;Resources / worker||fold;Autoscale||nowrap;Workers||nowrap;State||nowrap".split(";")
)
_ATT_COLS = tuple(
    c.split("|") for c in "Cell|white|fold;Pool||nowrap;Workers||right;State||nowrap;Reason||fold".split(";")
)


def _imp(mod: str, *names: str) -> tp.Any:
    loaded = importlib.import_module(mod)
    return getattr(loaded, names[0]) if len(names) == 1 else tuple(getattr(loaded, n) for n in names)


def is_interactive_output() -> bool:
    """Return whether stdout is a physical terminal suitable for human output."""

    return bool(_imp("eyvan.sdk.terminal", "stream_is_terminal")(click.get_text_stream("stdout")))


def fleet_status_console(*, force_terminal: bool | None = None, environment: Mapping[str, str] | None = None) -> Console:
    """Create a Rich console bound to Click's stdout stream."""

    term = _imp("eyvan.sdk.terminal", "terminal_console")
    return term(click.get_text_stream("stdout"), force_terminal=force_terminal, environment=environment)


def _capacity_class(value: str) -> str:
    return "Spot / preemptible" if value == "spot" else value.replace("_", " ").title()


def _qty(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _pool_sort_key(pool: _rec.CapacityPoolRecord) -> tuple[str, int, str]:
    family, sep, size = pool.node_type.rpartition("-")
    return (family, int(size), pool.node_type) if sep and size.isdigit() else (pool.node_type, -1, pool.node_type)


def _pool_stats(cells: tuple[_rec.CellRecord, ...], target: int) -> tuple[int, int, str, str]:
    counts: dict[str, int] = {}
    for c in cells:
        counts[c.state.value] = counts.get(c.state.value, 0) + c.worker_count
    ready = counts.get("ready", 0)
    active = sum(w for st, w in counts.items() if st != "deleted")
    for ok, st, style in (
        (counts.get("unavailable"), "degraded", "bold red"),
        (counts.get("draining") or counts.get("deleting"), "draining", "yellow"),
        (counts.get("registering"), "scaling", "yellow"),
        (active < target, "under-provisioned", "yellow"),
        (ready, "ready", "green"),
    ):
        if ok:
            return ready, active, st, style
    return ready, active, "idle", "dim"


def _rich_table(
    cols: tp.Sequence[tp.Sequence[str]],
    *,
    title: str | None = None,
    style: str = "",
    box_name: str | None = "SIMPLE_HEAD",
    header: bool = True,
    expand: bool = True,
    min_widths: bool = False,
) -> Table:
    """Build a Rich table from compact ``(header, style, mode)`` tuples."""

    box_val = getattr(_imp("rich", "box"), box_name) if box_name else None
    tbl = _imp("rich.table", "Table")(
        title=title, show_header=header, box=box_val, header_style=style, pad_edge=False, expand=expand
    )
    for name, cstyle, mode in cols:
        kw: dict[str, tp.Any] = {"style": cstyle} if cstyle else {}
        if mode in _COL_MODES:
            kw[_COL_MODES[mode][0]] = _COL_MODES[mode][1]
        elif mode.isdigit():
            kw["min_width" if min_widths else "width"] = int(mode)
        tbl.add_column(name, **kw)
    return tbl


@dataclass(frozen=True, slots=True)
class FleetStatusView:
    """Typed, presentation-ready aggregate of one fleet response."""

    status: FleetStatusResponse
    cells_by_pool: dict[str, tuple[_rec.CellRecord, ...]]
    now: datetime = field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def build(cls, status: FleetStatusResponse) -> FleetStatusView:
        indexed: dict[str, list[_rec.CellRecord]] = {p.id: [] for p in status.pools}
        for c in status.cells:
            if c.pool_id in indexed:
                indexed[c.pool_id].append(c)
        return cls(status=status, cells_by_pool={k: tuple(sorted(v, key=lambda c: c.id)) for k, v in indexed.items()})

    def pool_cells(self, pool: _rec.CapacityPoolRecord) -> tuple[_rec.CellRecord, ...]:
        return self.cells_by_pool[pool.id]

    def pool_target(self, pool: _rec.CapacityPoolRecord) -> int:
        if not pool.enabled:
            return 0
        return pool.initial_target if pool.initialized_at is None else pool.warm_floor(self.now)

    @property
    def active_cells(self) -> tuple[_rec.CellRecord, ...]:
        return tuple(c for c in self.status.cells if c.state.value != "deleted")

    @property
    def attention_cells(self) -> tuple[_rec.CellRecord, ...]:
        return tuple(c for c in self.active_cells if c.state.value != "ready")

    @property
    def fleet_state(self) -> tuple[str, str]:
        active = self.active_cells
        if any(c.state.value == "unavailable" for c in active):
            return "degraded", "bold red"
        if any(_pool_stats(self.pool_cells(p), self.pool_target(p))[1] < self.pool_target(p) for p in self.status.pools):
            return "under-provisioned", "yellow"
        if any(c.state.value in {"registering", "draining", "deleting"} for c in active):
            return "changing", "yellow"
        return ("ready", "green") if active else ("idle", "dim")

    @property
    def shared_quota_labels(self) -> tuple[str, ...]:
        grouped: dict[str, list[_rec.CapacityPoolRecord]] = {}
        for p in self.status.pools:
            if p.quota_group is not None:
                grouped.setdefault(p.quota_group, []).append(p)
        items: list[tuple[str, str, str]] = []
        for pools in grouped.values():
            if (limit := pools[0].quota_limit) is None:
                continue
            used = sum(
                c.worker_count * p.quota_units_per_cell
                for p in pools
                if p.quota_units_per_cell is not None
                for c in self.pool_cells(p)
                if c.state.value != "deleted"
            )
            gen = ", ".join(sorted({p.accelerator_type.partition("-")[0] for p in pools if p.accelerator_type})) or "TPU"
            loc = ", ".join(sorted({p.zone or p.region for p in pools}))
            items.append(
                (loc, gen, f"{gen} | {_capacity_class(pools[0].capacity_class.value)} | {loc}: {used} / {limit} TPU")
            )
        return tuple(label for _, _, label in sorted(items))


@dataclass(frozen=True, slots=True)
class FleetStatusRenderer:
    """Render a compact fleet summary without exposing platform internals."""

    console: Console

    def emit(self, status: FleetStatusResponse) -> None:
        """Write one human-oriented fleet status report."""

        panel_cls = _imp("rich.panel", "Panel")
        text_cls = _imp("rich.text", "Text")
        print_block = _imp("eyvan.sdk.terminal", "print_block")

        def add(tbl: Table, *cells: str | tuple[str, str]) -> None:
            tbl.add_row(*(text_cls(*c) if isinstance(c, tuple) else text_cls(c) for c in cells))

        view = FleetStatusView.build(status)
        pools = view.status.pools
        active = view.active_cells
        ready_w = sum(c.worker_count for c in active if c.state.value == "ready")
        summary = _rich_table(_KV_COLS, box_name=None, header=False)
        for label, val in (
            ("Fleet", view.status.name),
            ("Location", ", ".join(sorted({p.zone or p.region for p in pools})) or "-"),
            ("Capacity", ", ".join(sorted({_capacity_class(p.capacity_class.value) for p in pools})) or "-"),
            ("Pools", f"{sum(p.enabled for p in pools)} enabled / {len(pools)} total"),
            ("Workers", f"{ready_w} ready / {sum(c.worker_count for c in active)} active"),
            ("State", view.fleet_state),
        ):
            summary.add_row(label, text_cls(*val) if isinstance(val, tuple) else text_cls(val))
        print_block(self.console, panel_cls(summary, title="[bold cyan]Eyvan fleet[/]", border_style="cyan"))

        p_tbl = _rich_table(_POOL_COLS, title="[bold cyan]Worker pools[/]", style="bold cyan")
        for pool in sorted(pools, key=_pool_sort_key):
            target = view.pool_target(pool)
            ready, act, st, st_style = _pool_stats(view.pool_cells(pool), target)
            if not pool.enabled:
                st = "disabled"
                st_style = "dim"
            cap = pool.capacity
            base = ((cap.tpu, "TPU"), (cap.gpu, "GPU"), (cap.cpu, "CPU"), (cap.memory_gib, "GiB"))
            res = [f"{_qty(v)} {lbl}" for v, lbl in base if v]
            res.extend(f"{_qty(v)} {k}" for k, v in sorted(cap.custom.items()) if v)
            workers = f"{ready} ready / {act} active{f' / {target} target' if act < target else ''}"
            add(
                p_tbl,
                pool.node_type,
                ", ".join(res) or "-",
                f"{pool.min_cells} .. {pool.max_cells}",
                workers,
                (st, st_style),
            )
        print_block(self.console, p_tbl)

        if quotas := view.shared_quota_labels:
            q_tbl = _rich_table(_KV_COLS, box_name=None, header=False)
            for idx, label in enumerate(quotas):
                q_tbl.add_row("Shared quota" if idx == 0 else "", text_cls(label))
            print_block(self.console, q_tbl)

        if not (attention := view.attention_cells):
            return
        pool_types = {p.id: p.node_type for p in pools}
        a_tbl = _rich_table(_ATT_COLS, title="[bold yellow]Cells needing attention[/]", style="bold yellow")
        for cell in attention[:_ATTENTION_CELL_LIMIT]:
            reason = cell.unavailable_reason or "-"
            if detail := cell.unavailable_detail:
                reason = f"{reason}: {detail[:157] + '...' if len(detail) > 160 else detail}"
            ptype = pool_types.get(cell.pool_id, "-") if cell.pool_id is not None else "-"
            add(
                a_tbl,
                cell.id,
                ptype,
                str(cell.worker_count),
                (cell.state.value, _STATE_STYLES.get(cell.state.value, "dim")),
                reason,
            )
        print_block(self.console, a_tbl)
        if (rem := len(attention) - _ATTENTION_CELL_LIMIT) > 0:
            self.console.print(
                text_cls(f"{rem} more cells omitted; rerun with --json for the full record.", style="dim")
            )


__all__ = ("FleetStatusRenderer", "FleetStatusView", "fleet_status_console", "is_interactive_output")
