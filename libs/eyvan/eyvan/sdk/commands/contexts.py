# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Persistent context commands for the Eyvan CLI."""

from __future__ import annotations

import typing as tp

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession


def _emit_context(session: CliSession, ctx: tp.Any, *, as_json: bool) -> None:
    active = session.context_config.active_context
    if as_json:
        return common.emit_json({"active_context": active, **ctx.model_dump(mode="json", exclude_none=True)})
    rows = [("submits as", f"{ctx.org_id}/{ctx.project_id}"), ("fleet", ctx.fleet), ("plane", ctx.base_url)]
    rows.append(("autoscale cache", ctx.autoscale_cache_dir))
    common.emit_lines([f"Context {active or '(unnamed)'}", *(f"  {k:<16} {v}" for k, v in rows if v)])


@click.command("use")
@click.argument("fleet")
@common.scope_options()
@common.json_option()
@click.pass_obj
def use_context(session: CliSession, fleet: str, org_id: str | None, project_id: str | None, as_json: bool) -> None:
    """Save FLEET and its account scope as the active context."""
    try:
        ctx = session.select_context(fleet, org_id=org_id, project_id=project_id)
    except ValueError as exc:
        raise click.ClickException(f"cannot save Eyvan context: {exc}") from exc
    _emit_context(session, ctx, as_json=as_json)


@click.command("context")
@common.json_option()
@click.pass_obj
def show_context(session: CliSession, as_json: bool) -> None:
    """Show the active persistent context."""
    if (active := session.active_context) is None:
        raise click.ClickException("no active context; run `eyvan use FLEET --org ORG --project PROJECT`")
    _emit_context(session, active, as_json=as_json)


def register_context_commands(group: click.Group) -> None:
    """Attach context commands to the root command group."""
    common.register_all(group, use_context, show_context)


__all__ = ("register_context_commands", "show_context", "use_context")
