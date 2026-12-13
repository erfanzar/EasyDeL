# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fold noisy per-job setup output behind a live spinner while preserving failure logs."""

from __future__ import annotations

import typing as tp
from collections import deque
from dataclasses import dataclass, field

from eyvan.records import WorkloadSetup

SETUP_STARTED_PREFIX = "eyvan: setup step started ("
SETUP_COMPLETE_PREFIX = "eyvan: setup step complete ("
SETUP_FAILED_PREFIX = "eyvan: the setup step exited with status "
SETUP_LEGACY_STARTED_PREFIX = "eyvan: running setup step ("
EASYDEL_SETUP_PREFIX = "easydel setup:"
EASYDEL_SETUP_DONE = "easydel setup: done"
DEFAULT_SETUP_SUMMARY = "setting up environment"
EASYDEL_SETUP_SUMMARY = "setting up EasyDeL"
_MAX_BUFFERED_LINES = 80

Provenance = tuple[int | None, str | None]
SetupLine = tuple[int, str, Provenance]


def is_easydel_setup(setup: WorkloadSetup | None) -> bool:
    return bool(
        setup is not None
        and setup.script is not None
        and EASYDEL_SETUP_PREFIX in setup.script
        and EASYDEL_SETUP_DONE in setup.script
    )


@dataclass(slots=True)
class SetupStreamTracker:
    """Track per-rank setup boundaries, buffering installer lines and flushing on failure."""

    max_buffered_lines: int = _MAX_BUFFERED_LINES
    _easydel_hint: bool = False
    _summary: str = DEFAULT_SETUP_SUMMARY
    _active_ranks: dict[int, str] = field(default_factory=dict)
    _pending_legacy: dict[int, tuple[str, Provenance]] = field(default_factory=dict)
    _buffers: dict[int, deque[SetupLine]] = field(default_factory=dict)
    _dropped_by_rank: dict[int, int] = field(default_factory=dict)
    _failed: bool = False

    def configure_from_setup(self, setup: WorkloadSetup | None) -> None:
        if is_easydel_setup(setup):
            self._easydel_hint = True
            self._summary = EASYDEL_SETUP_SUMMARY

    def reset(self) -> None:
        self._active_ranks.clear()
        self._pending_legacy.clear()
        self._buffers.clear()
        self._dropped_by_rank.clear()
        self._failed = False
        self._summary = EASYDEL_SETUP_SUMMARY if self._easydel_hint else DEFAULT_SETUP_SUMMARY

    @property
    def in_setup(self) -> bool:
        return bool(self._active_ranks) and not self._failed

    @property
    def summary(self) -> str:
        return self._summary

    @property
    def failed(self) -> bool:
        return self._failed

    def _remember(self, rank: int, line: str, provenance: Provenance) -> None:
        buf = self._buffers.get(rank)
        if buf is None:
            buf = self._buffers[rank] = deque(maxlen=max(1, self.max_buffered_lines))
        if len(buf) == buf.maxlen:
            self._dropped_by_rank[rank] = self._dropped_by_rank.get(rank, 0) + 1
        buf.append((rank, line, provenance))

    def _clear_rank_buffer(self, rank: int) -> None:
        self._buffers.pop(rank, None)
        self._dropped_by_rank.pop(rank, None)

    @staticmethod
    def _omission_note(dropped: int, workload_id: str | None) -> str | None:
        if dropped <= 0:
            return None
        suffix = f"; run 'eyvan workload logs {workload_id}' for full output" if workload_id else ""
        return f"setup failed ({dropped} earlier setup {'line' if dropped == 1 else 'lines'} omitted{suffix})"

    def _drain_rank_buffer(self, rank: int, workload_id: str | None) -> tuple[list[SetupLine], str | None]:
        buf = self._buffers.pop(rank, None)
        return (list(buf) if buf is not None else []), self._omission_note(
            self._dropped_by_rank.pop(rank, 0), workload_id
        )

    def _drain_all_buffers(self, workload_id: str | None) -> tuple[list[SetupLine], str | None]:
        lines = [item for rank in sorted(self._buffers) for item in self._buffers[rank]]
        dropped = sum(self._dropped_by_rank.values())
        self._buffers.clear()
        self._dropped_by_rank.clear()
        return lines, self._omission_note(dropped, workload_id)

    def process(
        self, rank: int, line: str, provenance: Provenance, *, workload_id: str | None = None
    ) -> tuple[list[SetupLine], str | None]:
        stripped = line.strip()
        if rank in self._pending_legacy:
            pending_line, pending_prov = self._pending_legacy.pop(rank)
            if stripped.startswith(EASYDEL_SETUP_PREFIX):
                self._summary = EASYDEL_SETUP_SUMMARY
                if stripped != EASYDEL_SETUP_DONE:
                    self._remember(rank, pending_line, pending_prov)
                    self._remember(rank, line, provenance)
                    self._active_ranks[rank] = "easydel"
                return [], None
            if stripped.startswith(SETUP_COMPLETE_PREFIX):
                return [], None
            if stripped.startswith(SETUP_FAILED_PREFIX):
                self._failed = True
            return [(rank, pending_line, pending_prov), (rank, line, provenance)], None

        if (mode := self._active_ranks.get(rank)) is not None:
            if stripped.startswith(EASYDEL_SETUP_PREFIX):
                self._summary = EASYDEL_SETUP_SUMMARY
            if stripped.startswith(SETUP_FAILED_PREFIX):
                self._active_ranks.pop(rank, None)
                self._failed = True
                flushed, note = self._drain_rank_buffer(rank, workload_id)
                flushed.append((rank, line, provenance))
                return flushed, note
            if stripped.startswith(SETUP_COMPLETE_PREFIX) or (mode == "easydel" and stripped == EASYDEL_SETUP_DONE):
                self._active_ranks.pop(rank, None)
                self._clear_rank_buffer(rank)
                return [], None
            self._remember(rank, line, provenance)
            return [], None

        if stripped.startswith(SETUP_STARTED_PREFIX):
            self._active_ranks[rank] = "framed"
            self._remember(rank, line, provenance)
            return [], None
        if stripped.startswith(SETUP_LEGACY_STARTED_PREFIX):
            if self._easydel_hint:
                self._active_ranks[rank] = "easydel"
                self._summary = EASYDEL_SETUP_SUMMARY
                self._remember(rank, line, provenance)
            else:
                self._pending_legacy[rank] = (line, provenance)
            return [], None
        if stripped.startswith(SETUP_COMPLETE_PREFIX):
            return [], None
        return [(rank, line, provenance)], None

    def flush_on_failure(self, workload_id: str | None = None) -> tuple[list[SetupLine], str | None]:
        if not self._active_ranks and not self._buffers:
            return [], None
        self._active_ranks.clear()
        self._failed = True
        return self._drain_all_buffers(workload_id)

    def flush_pending(self) -> list[SetupLine]:
        if not self._pending_legacy:
            return []
        lines = [(rank, line, prov) for rank, (line, prov) in sorted(self._pending_legacy.items())]
        self._pending_legacy.clear()
        return lines

    def finish_drain(
        self,
        workload_id: str,
        *,
        failed: bool,
        emit_lines: tp.Callable[[list[SetupLine]], None],
        emit_note: tp.Callable[[str], None],
    ) -> None:
        if pending := self.flush_pending():
            emit_lines(pending)
        if failed:
            flushed, omission_note = self.flush_on_failure(workload_id)
            if omission_note is not None:
                emit_note(omission_note)
            if flushed:
                emit_lines(flushed)


__all__ = (
    "DEFAULT_SETUP_SUMMARY",
    "EASYDEL_SETUP_DONE",
    "EASYDEL_SETUP_PREFIX",
    "EASYDEL_SETUP_SUMMARY",
    "SETUP_COMPLETE_PREFIX",
    "SETUP_FAILED_PREFIX",
    "SETUP_LEGACY_STARTED_PREFIX",
    "SETUP_STARTED_PREFIX",
    "SetupLine",
    "SetupStreamTracker",
    "is_easydel_setup",
)
