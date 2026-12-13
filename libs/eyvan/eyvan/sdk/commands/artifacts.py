# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Managed-artifact lifecycle commands for the Eyvan CLI."""

from __future__ import annotations

import typing as tp

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession


@click.group("artifacts")
def artifacts() -> None:
    """Inspect and hold managed artifacts."""


def _add(method: str, path: str, name: str, help_text: str, *opts: tp.Any, flags: str = "") -> None:
    def cb(sess: CliSession, **kw: tp.Any) -> None:
        req: dict[str, tp.Any] = {}
        if "i" in flags:
            req["headers"] = common.optional_idempotency_headers(kw.pop("idempotency_key", None))
        if "apply" in kw:
            kw["dry_run"] = not kw.pop("apply")
        req["json" if "j" in flags else "params"] = common.scoped_params(sess, **kw)
        common.emit_json(sess.client.request(method, path, **req))

    fn: tp.Any = common.idempotency_option()(click.pass_obj(cb)) if "i" in flags else click.pass_obj(cb)
    for opt in reversed(opts):
        fn = opt(fn)
    artifacts.command(name, help=help_text)(common.scope_options()(fn))


_opt = click.option
_URI = _opt("--uri", required=True)
_REASON = _opt("--reason", required=True, help="Why this artifact must survive.")
_KIND = _opt("--kind", help="Restrict to one artifact kind (callables, workspaces, results, logs).")
_COLLECT = (
    _opt("--apply/--dry-run", "apply", default=False, show_default="dry-run"),
    _opt("--grace-period-s", type=float, default=None),
    _opt("--limit", type=int, default=500),
)

_add("GET", "/api/v1/artifacts", "list", "List the managed artifacts this project owns.", _KIND)
_add("GET", "/api/v1/artifacts/usage", "usage", "Report stored bytes against this project's artifact quota.")
_add("GET", "/api/v1/artifacts/collectable", "collectable", "List artifacts the collector would remove.")
_add("GET", "/api/v1/artifacts/references", "references", "List workloads referencing one artifact.", _URI)
_add("POST", "/api/v1/artifacts/collect", "collect", "Run bounded artifact collection (dry-run default).", *_COLLECT)
_add("POST", "/api/v1/artifacts/holds", "hold", "Stop collector from removing an artifact.", _URI, _REASON, flags="ji")
_add("DELETE", "/api/v1/artifacts/holds", "release-hold", "Release a legal hold.", _URI, flags="i")


@artifacts.command("inventory")
@common.scope_options()
@_opt("--cursor", help="Resume after the canonical managed URI returned as next_cursor.")
@_opt("--limit", type=click.IntRange(1, 1000), default=100, show_default=True)
@_opt("--reindex-missing", is_flag=True, help="Add metadata only for physical-only objects; never delete.")
@_opt("--acknowledge-scope", help="Required with --reindex-missing; repeat the exact ORG/PROJECT being changed.")
@click.pass_obj
def inventory(session: CliSession, cursor: str | None, limit: int, **opts: tp.Any) -> None:
    """Compare physical objects with the scoped index, dry-run by default."""
    ack = opts["acknowledge_scope"]
    scope = session.workload_scope(org_id=opts["org_id"], project_id=opts["project_id"])
    org_id = scope.org_id
    project_id = scope.project_id
    if not opts["reindex_missing"]:
        if ack is not None:
            raise click.UsageError("--acknowledge-scope is accepted only with --reindex-missing")
        params = common.compact_params(org_id=org_id, project_id=project_id, limit=limit, cursor=cursor)
        return common.emit_json(session.client.request("GET", "/api/v1/artifacts/inventory", params=params))
    scope_label = f"{org_id}/{project_id}"
    if ack != scope_label:
        raise click.UsageError(
            f"--reindex-missing requires --acknowledge-scope {scope_label!r}; run the dry-run inventory first"
        )
    body = {"org_id": org_id, "project_id": project_id, "cursor": cursor, "limit": limit, "acknowledge_scope": ack}
    common.emit_json(session.client.request("POST", "/api/v1/artifacts/inventory/reindex", json=body))


def register_artifact_commands(main: click.Group) -> None:
    """Attach the artifact command group to the CLI root."""
    main.add_command(artifacts)


__all__ = ("artifacts", "register_artifact_commands")
