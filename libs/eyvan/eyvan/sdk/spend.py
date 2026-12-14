# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Render run cost and on-demand comparison."""

from __future__ import annotations

from eyvan.domain.spend import RunSpend, spend_of


def render(
    workload_id: str,
    state: str,
    spend: RunSpend,
    *,
    shape: str | None,
    capacity_class: str | None,
    on_demand_hourly: float | None,
    on_demand_source: str,
) -> tuple[str, ...]:
    lines = [f"  workload    {workload_id} ({state})"]
    if shape:
        lines.append(f"  capacity    {shape}" + (f", {capacity_class}" if capacity_class else ""))
    if not spend.leases:
        return (*lines, "  used        nothing; this workload never held a lease")

    if spend.dimension:
        lines.append(f"  used        {spend.hours:.1f} {spend.dimension.upper()}-hours across {spend.leases} lease(s)")
    elif spend.accelerator_hours:
        measured = ", ".join(f"{v:.1f} {k.upper()}-hours" for k, v in sorted(spend.accelerator_hours.items()))
        lines.append(f"  used        {measured} across {spend.leases} lease(s)")
    else:
        lines.append(f"  used        {spend.leases} lease(s); no accelerator hours were settled")

    if spend.priced:
        lines.append(f"  cost        ${spend.settled:.2f}")
    else:
        lines.append("  cost        unknown; no pool this run used declares a unit price")
    if spend.reserved:
        lines.append(f"  reserved    ${spend.reserved:.2f} still held by unsettled leases")

    if on_demand_hourly is None:
        return (*lines, f"  on demand   unknown; {on_demand_source}")
    alternative = on_demand_hourly * spend.hours
    lines.append(f"  on demand   ${alternative:.2f} ({on_demand_source})")
    if spend.priced:
        saved = alternative - spend.settled
        share = f" ({saved / alternative:.0%} less)" if alternative > 0 else ""
        lines.append(f"  saved       ${saved:.2f}{share}")
    return tuple(lines)


__all__ = ("RunSpend", "render", "spend_of")
