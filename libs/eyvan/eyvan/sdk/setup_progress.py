# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fold noisy per-job setup output behind a live spinner while preserving failure logs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from eyvan.records import WorkloadSetup

#: Framed setup step boundary markers emitted by ``eyvan.worker.runtime.dependency_entry``.
SETUP_STARTED_PREFIX = "eyvan: setup step started ("
SETUP_COMPLETE_PREFIX = "eyvan: setup step complete ("
SETUP_FAILED_PREFIX = "eyvan: the setup step exited with status "

#: Legacy start marker emitted by existing workers before explicit completion markers existed.
SETUP_LEGACY_STARTED_PREFIX = "eyvan: running setup step ("

#: Built-in EasyDeL setup output markers (emitted by ``easydel_setup.sh``).
EASYDEL_SETUP_PREFIX = "easydel setup:"
EASYDEL_SETUP_DONE = "easydel setup: done"

DEFAULT_SETUP_SUMMARY = "setting up environment"
EASYDEL_SETUP_SUMMARY = "setting up EasyDeL"

#: Tail lines retained in memory so a failing setup step always prints its error in full context.
_MAX_BUFFERED_LINES = 80

Provenance = tuple[int | None, str | None]
SetupLine = tuple[int, str, Provenance]


def is_easydel_setup(setup: WorkloadSetup | None) -> bool:
    """Return whether ``setup`` is the bundled EasyDeL environment setup script."""

    if setup is None or setup.script is None:
        return False
    return EASYDEL_SETUP_PREFIX in setup.script and EASYDEL_SETUP_DONE in setup.script


@dataclass(slots=True)
class SetupStreamTracker:
    """Track per-rank setup boundaries so live waiters show a spinner instead of installer chatter.

    Full setup logs remain intact in journald and ``eyvan workload logs <id>``.
    While any rank is inside a framed setup step (or a legacy EasyDeL setup step
    whose completion marker is guaranteed), installer lines are buffered in a
    bounded tail instead of streamed to the terminal. If setup fails or the job
    terminates in failure mid-setup, the buffered tail is flushed immediately so
    errors are never hidden.
    """

    max_buffered_lines: int = _MAX_BUFFERED_LINES
    _easydel_hint: bool = False
    _summary: str = DEFAULT_SETUP_SUMMARY
    _active_ranks: dict[int, str] = field(default_factory=dict)
    _pending_legacy: dict[int, tuple[str, Provenance]] = field(default_factory=dict)
    _buffers: dict[int, deque[SetupLine]] = field(default_factory=dict)
    _dropped_by_rank: dict[int, int] = field(default_factory=dict)
    _failed: bool = False

    def configure_from_setup(self, setup: WorkloadSetup | None) -> None:
        """Seed EasyDeL detection from the workload definition before log lines arrive."""

        if is_easydel_setup(setup):
            self._easydel_hint = True
            self._summary = EASYDEL_SETUP_SUMMARY

    def reset(self) -> None:
        """Reset per-attempt state after a preemption retry starts a new attempt."""

        self._active_ranks.clear()
        self._pending_legacy.clear()
        self._buffers.clear()
        self._dropped_by_rank.clear()
        self._failed = False
        self._summary = EASYDEL_SETUP_SUMMARY if self._easydel_hint else DEFAULT_SETUP_SUMMARY

    @property
    def in_setup(self) -> bool:
        """Return whether any rank is currently running a tracked setup step without a failure."""

        return bool(self._active_ranks) and not self._failed

    @property
    def summary(self) -> str:
        """Return the concise spinner summary for the active setup step."""

        return self._summary

    @property
    def failed(self) -> bool:
        """Return whether a setup failure was observed on this attempt."""

        return self._failed

    def _remember(self, rank: int, line: str, provenance: Provenance) -> None:
        buf = self._buffers.get(rank)
        if buf is None:
            buf = deque(maxlen=max(1, self.max_buffered_lines))
            self._buffers[rank] = buf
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
        unit = "line" if dropped == 1 else "lines"
        return f"setup failed ({dropped} earlier setup {unit} omitted{suffix})"

    def _drain_rank_buffer(self, rank: int, workload_id: str | None) -> tuple[list[SetupLine], str | None]:
        buf = self._buffers.pop(rank, None)
        dropped = self._dropped_by_rank.pop(rank, 0)
        lines = list(buf) if buf is not None else []
        return lines, self._omission_note(dropped, workload_id)

    def _drain_all_buffers(self, workload_id: str | None) -> tuple[list[SetupLine], str | None]:
        lines: list[SetupLine] = []
        for rank in sorted(self._buffers):
            lines.extend(self._buffers[rank])
        dropped = sum(self._dropped_by_rank.values())
        self._buffers.clear()
        self._dropped_by_rank.clear()
        return lines, self._omission_note(dropped, workload_id)

    def process(
        self,
        rank: int,
        line: str,
        provenance: Provenance,
        *,
        workload_id: str | None = None,
    ) -> tuple[list[SetupLine], str | None]:
        """Classify one streamed log line and return any lines that should print now."""

        stripped = line.strip()

        if rank in self._pending_legacy:
            pending_line, pending_provenance = self._pending_legacy.pop(rank)
            if stripped.startswith(EASYDEL_SETUP_PREFIX):
                self._summary = EASYDEL_SETUP_SUMMARY
                if stripped != EASYDEL_SETUP_DONE:
                    self._remember(rank, pending_line, pending_provenance)
                    self._remember(rank, line, provenance)
                    self._active_ranks[rank] = "easydel"
                return [], None
            if stripped.startswith(SETUP_COMPLETE_PREFIX):
                return [], None
            if stripped.startswith(SETUP_FAILED_PREFIX):
                self._failed = True
                return [(rank, pending_line, pending_provenance), (rank, line, provenance)], None
            # Old worker running a non-EasyDeL script without a completion marker:
            # pass through rather than risking swallowing user output.
            return [(rank, pending_line, pending_provenance), (rank, line, provenance)], None

        mode = self._active_ranks.get(rank)
        if mode is not None:
            if stripped.startswith(EASYDEL_SETUP_PREFIX):
                self._summary = EASYDEL_SETUP_SUMMARY
            if stripped.startswith(SETUP_FAILED_PREFIX):
                self._active_ranks.pop(rank, None)
                self._failed = True
                flushed, note = self._drain_rank_buffer(rank, workload_id)
                flushed.append((rank, line, provenance))
                return flushed, note
            if stripped.startswith(SETUP_COMPLETE_PREFIX):
                self._active_ranks.pop(rank, None)
                self._clear_rank_buffer(rank)
                return [], None
            if mode == "easydel" and stripped == EASYDEL_SETUP_DONE:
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
        """Flush buffered setup output when a workload fails while setup is still active."""

        if not self._active_ranks and not self._buffers:
            return [], None
        self._active_ranks.clear()
        self._failed = True
        return self._drain_all_buffers(workload_id)

    def flush_pending(self) -> list[SetupLine]:
        """Release any held legacy start markers when a stream reaches EOF without a follow-up line."""

        if not self._pending_legacy:
            return []
        lines = [(rank, line, provenance) for rank, (line, provenance) in sorted(self._pending_legacy.items())]
        self._pending_legacy.clear()
        return lines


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
