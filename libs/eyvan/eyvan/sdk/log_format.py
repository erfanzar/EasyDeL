# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Normalize streamed worker log lines so carriage-return progress bars render cleanly."""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Non-SGR CSI escape sequences (cursor movement, line erase, cursor visibility)
#: plus OSC control strings. SGR styling (``...m``) is intentionally preserved.
_CURSOR_CONTROL_RE = re.compile(
    r"\x1b\[[0-9;?]*[A-Za-ln-z]"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
)

#: All ANSI CSI/OSC escapes, used only when scanning plain text structure.
_ALL_ANSI_RE = re.compile(
    r"\x1b\[[0-9;?]*[A-Za-z]"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
)

#: Start of each labeled tqdm frame when ``\r`` overwrites were stripped before display.
_TQDM_LABELED_FRAME_RE = re.compile(r"[A-Za-z0-9_./()-][A-Za-z0-9_./() -]{0,48}:\s*\d{1,3}%\|")

#: Start of each unlabeled tqdm frame (``  0%|...| 0/10 [..]100%|...|``).
_TQDM_UNLABELED_FRAME_RE = re.compile(r"(?:^|(?<=\]))\s*\d{1,3}%\|")

#: Single folded tqdm-style progress bar line.
_TQDM_SINGLE_RE = re.compile(r"^\s*(?:([^|:\n]{1,64}?):\s*)?(\d{1,3})%\|([^|\n]*)\|\s*(.*)$")


@dataclass(frozen=True, slots=True)
class TqdmProgress:
    """Structured label and percentage extracted from a folded tqdm line."""

    label: str
    percent: int


def strip_cursor_controls(text: str) -> str:
    """Strip non-SGR cursor/erase escape codes while keeping ANSI colors."""

    if "\x1b" not in text:
        return text
    return _CURSOR_CONTROL_RE.sub("", text)


def _strip_all_ansi(text: str) -> str:
    if "\x1b" not in text:
        return text
    return _ALL_ANSI_RE.sub("", text)


def fold_log_line(raw: str) -> str:
    """Fold carriage-return overwrites and concatenated tqdm frames into one clean line.

    journald splits captured stdout/stderr entries on ``\\n`` rather than ``\\r``,
    so a tqdm bar arrives as a single record carrying dozens of ``\\r``-separated
    redraws. Rich's ``Text`` strips bare ``\\r`` bytes instead of rewinding to
    column 0, which otherwise glues every intermediate tick into one wrapped wall
    of text. Folding ``\\r`` to the last non-empty frame (and collapsing any
    pre-stripped concatenated tqdm frames) mirrors terminal overwrite semantics
    and keeps SGR colors and ordinary line indentation intact.
    """

    current = strip_cursor_controls(raw.rstrip("\n"))

    # 1. Apply terminal carriage-return overwrites (`frame1\rframe2\rframe3` -> `frame3`).
    if "\r" in current:
        parts = current.split("\r")
        last_non_empty: str | None = None
        for part in parts:
            if _strip_all_ansi(part).strip():
                last_non_empty = part
        current = "" if last_non_empty is None else last_non_empty

    # 2. Fold concatenated tqdm frames if `\r` was stripped before reaching the SDK.
    if "%|" in current:
        plain = _strip_all_ansi(current)
        matches = list(_TQDM_LABELED_FRAME_RE.finditer(plain))
        if len(matches) < 2:
            matches = list(_TQDM_UNLABELED_FRAME_RE.finditer(plain))
        if len(matches) >= 2:
            last_start = matches[-1].start()
            source = plain if "\x1b" in current else current
            current = source[last_start:].lstrip()

    return current


def parse_tqdm_progress(line: str) -> TqdmProgress | None:
    """Return ``TqdmProgress`` when ``line`` is a single tqdm progress bar, else ``None``."""

    if "%|" not in line:
        return None
    match = _TQDM_SINGLE_RE.match(_strip_all_ansi(line))
    if match is None:
        return None
    label = (match.group(1) or "").strip()
    percent = max(0, min(100, int(match.group(2))))
    return TqdmProgress(label=label, percent=percent)


__all__ = (
    "TqdmProgress",
    "fold_log_line",
    "parse_tqdm_progress",
    "strip_cursor_controls",
)
