# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Aligned plain-text tables and mutation summaries for CLI output."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from eyvan._internal.json_types import JsonObject, is_json_object

ABSENT = "-"
MAX_WIDTH = 44
_IDENTIFYING = ("id", "name", "state", "status", "org_id", "project_id", "fleet", "role", "scope", "amount")


@dataclass(frozen=True, slots=True)
class Column:
    """One plain-text table column definition."""

    heading: str
    read: tp.Callable[[JsonObject], object]
    align: str = "<"


def cell(value: object) -> str:
    """Render one value, truncating long entries cleanly."""

    if value is None or value == "":
        return ABSENT
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        text = f"{value:.2f}"
    elif isinstance(value, (list, tuple)):
        text = ", ".join(str(item) for item in value) or ABSENT
    elif is_json_object(value):
        text = ", ".join(f"{k}={v}" for k, v in value.items()) or ABSENT
    else:
        text = str(value)
    return text if len(text) <= MAX_WIDTH else text[: MAX_WIDTH - 1] + "…"


def render(records: tp.Sequence[object], columns: tp.Sequence[Column], *, empty: str) -> tuple[str, ...]:
    """Render records as aligned plain-text columns, or ``empty`` when none exist."""

    rows = [record for record in records if is_json_object(record)]
    if not rows:
        return (empty,)
    table = [[cell(col.read(row)) for col in columns] for row in rows]
    headings = [col.heading.upper() for col in columns]
    widths = [max(len(headings[i]), *(len(row[i]) for row in table)) for i in range(len(columns))]
    lines = ["  ".join(headings[i].ljust(widths[i]) for i in range(len(columns))).rstrip()]
    for row in table:
        cells = [
            row[i].rjust(widths[i]) if columns[i].align == ">" else row[i].ljust(widths[i]) for i in range(len(columns))
        ]
        lines.append("  ".join(cells).rstrip())
    return tuple(lines)


def field(*path: str) -> tp.Callable[[JsonObject], object]:
    """Return a reader for a nested dict key path."""

    def read(record: JsonObject) -> object:
        value: object = record
        for key in path:
            if not is_json_object(value):
                return None
            value = value.get(key)
        return value

    return read


def describe(headline: str, record: object, *, fields: tp.Sequence[str] | None = None) -> tuple[str, ...]:
    """Render a mutation headline followed by identifying scalar fields."""

    lines = [headline]
    if not is_json_object(record):
        return tuple(lines)
    keys = tuple(fields) if fields is not None else tuple(k for k in _IDENTIFYING if k in record)
    width = max((len(k) for k in keys), default=0)
    for key in keys:
        value = record.get(key)
        if value is None or value == "" or isinstance(value, (dict, list, tuple)):
            continue
        lines.append(f"  {key.replace('_', ' '):<{width}}  {cell(value)}")
    return tuple(lines)


__all__ = ("ABSENT", "MAX_WIDTH", "Column", "cell", "describe", "field", "render")
