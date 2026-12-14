# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Terminal presentation for durable Eyvan workload submissions and lifecycle updates."""

from __future__ import annotations

import sys
import typing as tp
from collections.abc import Mapping
from dataclasses import dataclass

from rich.live import Live
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from eyvan._internal.compat import StrEnum
from eyvan.sdk.terminal import print_block, terminal_console

_WAITING_STATES = frozenset(
    {"requesting", "queued", "provisioning", "allocated", "connecting", "ready", "dispatching", "setting_up"}
)


class JobLifecycleState(StrEnum):
    """User-facing lifecycle categories for one durable workload."""

    REQUESTING = "requesting"
    QUEUED = "queued"
    PROVISIONING = "provisioning"
    ALLOCATED = "allocated"
    CONNECTING = "connecting"
    READY = "ready"
    DISPATCHING = "dispatching"
    SETTING_UP = "setting_up"
    RUNNING = "running"
    CHECKPOINTING = "checkpointing"
    CANCELLING = "cancelling"
    PREEMPTED = "preempted"
    BLOCKED = "blocked"
    FAILED = "failed"
    SUCCEEDED = "succeeded"
    CANCELLED = "cancelled"


_STATE_STYLES: dict[JobLifecycleState, str] = {
    **dict.fromkeys(
        (
            JobLifecycleState.REQUESTING,
            JobLifecycleState.ALLOCATED,
            JobLifecycleState.CONNECTING,
            JobLifecycleState.READY,
            JobLifecycleState.DISPATCHING,
            JobLifecycleState.SETTING_UP,
        ),
        "bold cyan",
    ),
    **dict.fromkeys(
        (
            JobLifecycleState.QUEUED,
            JobLifecycleState.PROVISIONING,
            JobLifecycleState.CHECKPOINTING,
            JobLifecycleState.CANCELLING,
            JobLifecycleState.PREEMPTED,
            JobLifecycleState.CANCELLED,
        ),
        "bold yellow",
    ),
    **dict.fromkeys((JobLifecycleState.RUNNING, JobLifecycleState.SUCCEEDED), "bold green"),
    **dict.fromkeys((JobLifecycleState.BLOCKED, JobLifecycleState.FAILED), "bold red"),
}


def _state_label(state: JobLifecycleState) -> str:
    return state.value.replace("_", " ").upper()


@dataclass(frozen=True, slots=True)
class JobSubmissionReceipt:
    """Durable job identity and copy-pasteable controls shown after submission."""

    workload_id: str
    fleet: str | None = None
    resource_shape: str | None = None
    atomic: bool = False

    @property
    def plain_lines(self) -> tuple[str, ...]:
        destination = f" to fleet {self.fleet}" if self.fleet else ""
        return (
            f"Eyvan: job {self.workload_id} submitted{destination}.",
            *((f"  request  {self.resource_shape}",) if self.resource_shape else ()),
            "  allocation  atomic" if self.atomic else "  allocation  elastic",
            "  this job keeps running if this client exits.",
            f"  status  eyvan workload status {self.workload_id}",
            f"  logs    eyvan workload logs {self.workload_id}",
            f"  cancel  eyvan workload cancel {self.workload_id}",
        )


@dataclass(frozen=True, slots=True)
class JobLifecycleUpdate:
    """One deduplicated state transition rendered while a caller waits for a job."""

    state: JobLifecycleState
    scope: str | None
    summary: str | None = None
    diagnostic: str | None = None

    @property
    def detail_lines(self) -> tuple[str, ...]:
        return tuple(f"  {text}" for text in (self.summary, self.diagnostic) if text)

    @property
    def plain_lines(self) -> tuple[str, ...]:
        headline = f"Eyvan: {_state_label(self.state).lower()}"
        return (f"{headline} | {self.scope}" if self.scope else headline, *self.detail_lines)


def _kv_panel(title: str, border_style: str, rows: tp.Sequence[tuple[str, Text]]) -> Panel:
    table = Table.grid(padding=(0, 1))
    table.add_column(style="dim", no_wrap=True)
    table.add_column()
    for key, value in rows:
        table.add_row(key, value)
    return Panel(table, title=title, title_align="left", border_style=border_style, padding=(0, 1), expand=False)


class JobTerminalOutput:
    """Render compact Rich job output on a terminal and plain text when redirected."""

    def __init__(
        self,
        *,
        writer: tp.Callable[[str], None] | None = None,
        stream: tp.TextIO | None = None,
        force_terminal: bool | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        if writer is not None and stream is not None:
            raise ValueError("JobTerminalOutput accepts writer or stream, not both")
        self._writer = writer
        self._live: Live | None = None
        self._live_line: Text | None = None
        self._live_progress_key: str | None = None
        self._console = (
            None
            if writer is not None
            else terminal_console(
                sys.stderr if stream is None else stream, force_terminal=force_terminal, environment=environment
            )
        )

    def _plain_or_console(self, lines: tuple[str, ...], *, settle_first: bool = False) -> tp.Any:
        if self._writer is not None:
            for line in lines:
                self._writer(line)
            return None
        console = self._console
        assert console is not None
        if settle_first:
            self.settle()
        if not console.is_terminal:
            for line in lines:
                console.print(line)
            return None
        return console

    def submission(self, receipt: JobSubmissionReceipt) -> None:
        if (console := self._plain_or_console(receipt.plain_lines)) is None:
            return
        rows = [
            ("State", Text("Submitted", style="bold green")),
            ("Job", Text(receipt.workload_id, style="bold cyan")),
            *(("Fleet", Text(receipt.fleet, style="bold white")) for _ in (0,) if receipt.fleet),
            *(("Request", Text(receipt.resource_shape, style="bold white")) for _ in (0,) if receipt.resource_shape),
            (
                "Allocation",
                Text("atomic" if receipt.atomic else "elastic (packed, one world per cell)", style="bold white"),
            ),
            ("", Text("")),
            ("Check", Text(f"eyvan workload status {receipt.workload_id}", style="cyan")),
            ("Logs", Text(f"eyvan workload logs {receipt.workload_id}", style="cyan")),
            ("Cancel", Text(f"eyvan workload cancel {receipt.workload_id}", style="cyan")),
        ]
        print_block(console, _kv_panel("[bold cyan]Eyvan job submitted[/]", "cyan", rows))

    def _render_waiting(self, update: JobLifecycleUpdate) -> None:
        assert self._console is not None
        if self._live_progress_key is not None:
            self.settle()
        line = Text.assemble(
            (_state_label(update.state), _STATE_STYLES[update.state]),
            ("  ", ""),
            (update.scope or "", "dim"),
            *(("  ", ""), (update.summary, "white")) if update.summary else (),
        )
        self._live_line = line
        spinner = Spinner("dots", text=line, style="cyan")
        if self._live is None:
            self._live = Live(spinner, console=self._console, refresh_per_second=8, transient=False)
            self._live.start()
        else:
            self._live.update(spinner)

    def settle(self, *, completed: bool = False) -> None:
        live, self._live = self._live, None
        line, self._live_line = self._live_line, None
        progress_key, self._live_progress_key = self._live_progress_key, None
        if live is not None:
            if progress_key is None and line is not None:
                live.update(Text.assemble(("✓ ", "bold green") if completed else ("• ", "dim cyan"), line), refresh=True)
            live.stop()

    def _print_update_details(self, console: tp.Any, update: JobLifecycleUpdate) -> None:
        if update.summary:
            console.print(Text(f"  {update.summary}", style="white"))
        if update.diagnostic:
            style = "bold red" if update.state in {JobLifecycleState.BLOCKED, JobLifecycleState.FAILED} else "yellow"
            console.print(Text(f"  {update.diagnostic}", style=style))

    def lifecycle(self, update: JobLifecycleUpdate) -> None:
        if (console := self._plain_or_console(update.plain_lines)) is None:
            return
        if str(update.state) in _WAITING_STATES:
            return self._render_waiting(update)
        self.settle(completed=update.state in {JobLifecycleState.RUNNING, JobLifecycleState.SUCCEEDED})
        console.print(
            Text.assemble(
                ("Eyvan", "bold cyan"),
                ("  ", ""),
                (_state_label(update.state), _STATE_STYLES[update.state]),
                *(("  ", ""), (update.scope, "dim")) if update.scope else (),
            )
        )
        self._print_update_details(console, update)

    def lifecycle_detail(self, update: JobLifecycleUpdate) -> None:
        if not update.detail_lines or (console := self._plain_or_console(update.detail_lines)) is None:
            return
        if str(update.state) in _WAITING_STATES:
            return self._render_waiting(update)
        self.settle()
        self._print_update_details(console, update)

    def note(self, message: str) -> None:
        if (console := self._plain_or_console((f"Eyvan: {message}",), settle_first=True)) is None:
            return
        console.print(Text.assemble(("Eyvan", "bold cyan"), ("  ", ""), (message, "yellow")))

    def output_line(self, text: str | Text, *, progress_key: str | None = None, progress_complete: bool = False) -> None:
        plain = text if isinstance(text, str) else text.plain
        if (console := self._plain_or_console((plain,), settle_first=False)) is None:
            if self._writer is None:
                self.settle()
            return
        renderable = text if isinstance(text, Text) else Text(text)
        if progress_key is not None:
            if self._live is not None and self._live_progress_key == progress_key:
                self._live.update(renderable, refresh=True)
                if progress_complete:
                    self.settle()
                return
            self.settle()
            if progress_complete:
                console.print(renderable)
                return
            self._live_progress_key = progress_key
            self._live = Live(renderable, console=console, refresh_per_second=8, transient=False)
            self._live.start()
            return
        self.settle()
        console.print(renderable)

    def detached(self, workload_id: str) -> None:
        lines = (
            f"Eyvan: detached from {workload_id}. The job is still running.",
            f"  reattach  eyvan workload logs {workload_id} --follow",
            f"  cancel    eyvan workload cancel {workload_id}",
        )
        if (console := self._plain_or_console(lines, settle_first=True)) is None:
            return
        rows = (
            ("Job", Text(workload_id, style="bold cyan")),
            ("State", Text("still running", style="bold green")),
            ("Reattach", Text(f"eyvan workload logs {workload_id} --follow", style="cyan")),
            ("Cancel", Text(f"eyvan workload cancel {workload_id}", style="cyan")),
        )
        print_block(console, _kv_panel("[bold yellow]Detached[/]", "yellow", rows))


__all__ = ("JobLifecycleState", "JobLifecycleUpdate", "JobSubmissionReceipt", "JobTerminalOutput")
