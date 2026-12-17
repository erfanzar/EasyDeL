# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure host-local TPU chip-sharing allocation rules."""

from __future__ import annotations

import typing as tp

RING_PAIRS_4: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (1, 2), (0, 3))


def allowed_chip_counts(chips_per_host: int) -> tuple[int, ...]:
    """Return the chip counts one allocation on a host of ``chips_per_host`` may have."""

    if chips_per_host == 4:
        return (1, 2, 4)
    return (1,) if chips_per_host >= 1 else ()


def _blocks(count: int, chips_per_host: int) -> tuple[tuple[int, ...], ...]:
    if count == 1:
        return tuple((chip,) for chip in range(chips_per_host))
    if count == chips_per_host and count in allowed_chip_counts(chips_per_host):
        return (tuple(range(chips_per_host)),)
    if count == 2 and chips_per_host == 4:
        return RING_PAIRS_4
    return ()


def chip_request_error(
    count: int,
    indexes: tp.Sequence[int] | None,
    *,
    total_chips: int,
    chips_per_host: int,
) -> str | None:
    """Return why a chip request cannot be satisfied on this slice shape, or ``None``."""

    if chips_per_host < 1 or total_chips < chips_per_host or total_chips % chips_per_host:
        return f"the slice shape ({total_chips} chips, {chips_per_host} per host) is not divisible into hosts"
    allowed = allowed_chip_counts(chips_per_host)
    if count not in allowed:
        return f"chips must be one of {', '.join(map(str, allowed))} on a host with {chips_per_host} chips"
    if indexes is None:
        return None
    if len(indexes) != count:
        return "chips must equal the number of chips_indexes"
    out_of_range = [index for index in indexes if index >= total_chips]
    if out_of_range:
        return f"chip index {out_of_range[0]} is outside this slice's chips 0..{total_chips - 1}"
    hosts = {index // chips_per_host for index in indexes}
    if len(hosts) != 1:
        return "chips_indexes must all be on one host (host = index // chips_per_host)"
    host = hosts.pop()
    local = tuple(sorted(index - host * chips_per_host for index in indexes))
    if local not in _blocks(count, chips_per_host):
        pairs = ", ".join(f"{{{a},{b}}}" for a, b in RING_PAIRS_4)
        return (
            f"chips {sorted(indexes)} are not neighbours on their host; a pair must be one of {pairs} "
            "(host-local), because libtpu refuses diagonal pairs"
        )
    return None


def pick_chips(
    free: tp.AbstractSet[int],
    count: int,
    indexes: tp.Sequence[int] | None,
    *,
    total_chips: int,
    chips_per_host: int,
) -> tuple[int, ...] | None:
    """Return the chips to grant, or ``None`` when the request must wait."""

    if chip_request_error(count, indexes, total_chips=total_chips, chips_per_host=chips_per_host) is not None:
        return None
    if indexes is not None:
        wanted = tuple(sorted(indexes))
        return wanted if all(index in free for index in wanted) else None
    blocks = _blocks(count, chips_per_host)
    for host in range(total_chips // chips_per_host):
        base = host * chips_per_host
        for block in blocks:
            chips = tuple(base + chip for chip in block)
            if all(chip in free for chip in chips):
                return chips
    return None


def host_local_chips(chips: tp.Sequence[int], chips_per_host: int) -> tuple[int, tuple[int, ...]]:
    """Return ``(host_index, local_chip_indexes)`` for chips that sit on one host."""

    hosts = {chip // chips_per_host for chip in chips}
    if len(hosts) != 1:
        raise ValueError("a chip allocation must sit on exactly one host")
    host = hosts.pop()
    return host, tuple(sorted(chip - host * chips_per_host for chip in chips))


__all__ = ("RING_PAIRS_4", "allowed_chip_counts", "chip_request_error", "host_local_chips", "pick_chips")
