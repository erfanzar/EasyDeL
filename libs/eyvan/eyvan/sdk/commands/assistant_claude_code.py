# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan assistant claude-code``: the plane host's Claude Code sign-in (fleet admins)."""

from __future__ import annotations

import typing as tp

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

_YN: tp.Final[dict[object, str]] = {True: "yes", False: "no"}
_R1 = (("installed:", "installed"), ("version:", "version"), ("signed in:", "logged_in"))
_R2 = (("auth method:", "auth_method"), ("plan:", "subscription_type"), ("note:", "detail"))
claude_code_group = click.Group("claude-code", help="The plane host's Claude Code CLI.")


def _add(method: str, path: str, name: str, help_text: str) -> None:
    @claude_code_group.command(name, help=help_text)
    @common.json_option()
    @click.pass_obj
    def _cmd(session: CliSession, as_json: bool) -> None:
        p = session.client.request(method, path)
        if not isinstance(p, dict):
            raise click.ClickException("the plane returned an unexpected answer")
        if as_json:
            return common.emit_json(p)
        if name == "status":
            lines = []
            for lbl, k in (*_R1, *_R2):
                is_bool = k in ("installed", "logged_in")
                if is_bool or p.get(k):
                    lines.append(f"{lbl:<14}{_YN.get(p.get(k), 'unknown') if is_bool else p.get(k)}")
            return common.emit_lines(lines)
        lines = ["Claude Code sign-in started on the plane host; finish it in the browser there."]
        if p.get("url"):
            lines.append(f"sign-in link: {p['url']}")
        common.emit_lines([*lines, "Check progress with `eyvan assistant claude-code status`."])


_add("GET", "/api/v1/assistant/claude-code/status", "status", "Whether Claude Code is installed on the plane host.")
_add("POST", "/api/v1/assistant/claude-code/login", "login", "Start `claude auth login` on the plane host.")
__all__ = ("claude_code_group",)
