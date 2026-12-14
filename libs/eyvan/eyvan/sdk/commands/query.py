# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only database query and control-plane process introspection commands."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

MAX_QUERY_ROWS = 10_000


@dataclass(frozen=True, slots=True)
class QueryCommandService:
    """Typed application service used by the query Click callback."""

    session: CliSession
    renderer: common.JsonRenderer = field(default_factory=common.JsonRenderer)

    def run(self, statement: str, *, limit: int) -> None:
        """Emit the server's answer unchanged, truncation flag included."""

        self.renderer.emit(
            self.session.client.request("POST", "/api/v1/query", json={"statement": statement, "limit": limit})
        )


@click.group("process")
def process() -> None:
    """Ask the control-plane process what it is doing right now."""


def read(path: str, name: str, help_text: str) -> None:
    common.add_get_command(process, name, path, help_text=help_text)


read("/api/v1/process/stacks", "stacks", "Dump every live thread's stack in the control plane.")
read("/api/v1/process/allocations", "allocations", "Report largest tracked allocations (see already_tracing).")


@click.command("query")
@click.argument("statement")
@click.option("--limit", type=click.IntRange(1, MAX_QUERY_ROWS), default=200, show_default=True, help="Row limit.")
@click.pass_obj
def query(session: CliSession, statement: str, limit: int) -> None:
    """Run one read-only STATEMENT against the control plane's database."""
    QueryCommandService(session).run(statement, limit=limit)


def register_query_commands(group: click.Group) -> None:
    """Attach the read-only console and process introspection to the CLI root."""
    common.register_all(group, query, process)


__all__ = ("MAX_QUERY_ROWS", "QueryCommandService", "process", "query", "register_query_commands")
