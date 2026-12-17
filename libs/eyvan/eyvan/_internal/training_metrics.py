# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Extract a bounded training-loss curve from job stdout/stderr text."""

from __future__ import annotations

import math
import re
import typing as tp

MAX_LOSS_POINTS = 50
MAX_SCANNED_CHARS = 4 * 1024 * 1024

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LOSS = re.compile(r"""(?<![\w/.])["']?loss["']?\s*[:=]\s*(""" + _NUMBER + r")(?![\w.])")
_TQDM_STEP = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")
_STEP = re.compile(r"""(?<![\w/.])["']?(?:global_)?step["']?\s*[:=]\s*(\d+)(?![\w.])""")


class LossCurve(tp.TypedDict):
    final: float
    last_step: int | None
    total_steps: int | None
    count: int
    points: list[tuple[int | None, float]]


def _thin(points: list[tuple[int | None, float]], limit: int) -> list[tuple[int | None, float]]:
    if len(points) <= limit:
        return points
    return list(dict.fromkeys(points[round(i * (len(points) - 1) / (limit - 1))] for i in range(limit)))


def extract_loss(text: str) -> LossCurve | None:
    """Return the bounded loss curve printed in ``text``, or ``None`` if absent."""

    if len(text) > MAX_SCANNED_CHARS:
        text = text[-MAX_SCANNED_CHARS:]
    by_step: dict[int, float] = {}
    unstepped: list[float] = []
    total: int | None = None
    count = 0
    for line in text.replace("\r", "\n").split("\n"):
        if "loss" not in line or (found := _LOSS.search(line)) is None:
            continue
        value = float(found.group(1))
        if not math.isfinite(value):
            continue
        count += 1
        if (tqdm := _TQDM_STEP.search(line)) is not None:
            step: int | None = int(tqdm.group(1))
            total = int(tqdm.group(2))
        elif (explicit := _STEP.search(line)) is not None:
            step = int(explicit.group(1))
        else:
            step = None
        if step is None:
            unstepped.append(value)
        else:
            by_step[step] = value
    if not count:
        return None
    points: list[tuple[int | None, float]] = [(s, by_step[s]) for s in sorted(by_step)]
    points.extend((None, v) for v in unstepped)
    if by_step:
        last_step: int | None = max(by_step)
        final = by_step[last_step] if not unstepped else unstepped[-1]
    else:
        last_step = None
        final = unstepped[-1]
    return LossCurve(
        final=final, last_step=last_step, total_steps=total, count=count, points=_thin(points, MAX_LOSS_POINTS)
    )


__all__ = ("MAX_LOSS_POINTS", "LossCurve", "extract_loss")
