# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Deterministic terminal detection and Rich console construction for the Eyvan SDK."""

from __future__ import annotations

import os
import sys
import typing as tp
from collections.abc import Mapping
from dataclasses import dataclass

if tp.TYPE_CHECKING:
    from rich.console import Console


def stream_is_terminal(stream: tp.TextIO) -> bool:
    """Return the stream's physical TTY state without consulting color variables."""

    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except (OSError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class TerminalRendering:
    """Resolved layout and ANSI-color capabilities for one output stream."""

    is_terminal: bool
    color_enabled: bool

    @classmethod
    def resolve(
        cls,
        stream: tp.TextIO,
        *,
        force_terminal: bool | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> TerminalRendering:
        env = os.environ if environment is None else environment
        no_color = env.get("NO_COLOR", "") != ""
        force_color = env.get("FORCE_COLOR", "") != ""
        if force_terminal is not None:
            is_terminal = force_terminal
        elif force_color and not no_color:
            is_terminal = True
        else:
            is_terminal = stream_is_terminal(stream)
        return cls(is_terminal=is_terminal, color_enabled=is_terminal and not no_color)


def cyan(text: str, *, stream: tp.TextIO | None = None) -> str:
    """Wrap ``text`` in ANSI cyan when the stream renders color."""

    resolved = TerminalRendering.resolve(sys.stdout if stream is None else stream)
    return f"\033[36m{text}\033[0m" if resolved.color_enabled else text


def print_block(console: Console, renderable: object) -> None:
    """Print a table or panel with soft wrapping disabled so borders stay intact."""

    console.print(renderable, soft_wrap=False)


def terminal_console(
    stream: tp.TextIO,
    *,
    force_terminal: bool | None = None,
    environment: Mapping[str, str] | None = None,
) -> Console:
    """Create an Eyvan Rich console with resolved rendering semantics."""

    from rich.console import Console

    resolved_env = dict(os.environ if environment is None else environment)
    rendering = TerminalRendering.resolve(stream, force_terminal=force_terminal, environment=resolved_env)
    return Console(
        file=stream,
        highlight=False,
        soft_wrap=True,
        force_terminal=rendering.is_terminal,
        color_system="auto" if rendering.color_enabled else None,
        no_color=not rendering.color_enabled,
        _environ=resolved_env,
    )


__all__ = ("TerminalRendering", "print_block", "stream_is_terminal", "terminal_console")
