# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Cell, lease, event, and preemption commands for the Eyvan CLI."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.client.idempotency import IdempotencyKeyFactory
    from eyvan.sdk.commands.state import CliSession
    from eyvan.sdk.tables import Column


def _default_keys() -> IdempotencyKeyFactory:
    from eyvan.sdk.client.idempotency import IdempotencyKeyFactory

    return IdempotencyKeyFactory(prefix="cli")


@dataclass(frozen=True, slots=True)
class OperationsCommandService:
    """Typed application service for control-plane operations."""

    session: CliSession
    renderer: common.JsonRenderer = field(default_factory=common.JsonRenderer)
    keys: IdempotencyKeyFactory = field(default_factory=_default_keys)

    def read(self, path: str, *, params: dict[str, str | int] | None = None) -> None:
        self.renderer.emit(self.session.client.request("GET", path, params=params))

    def mutate(
        self, method: str, path: str, *, operation: str, idempotency_key: str | None, request: tp.Any | None = None
    ) -> None:
        from eyvan._internal.json_types import model_json

        body = None if request is None else model_json(request)
        hdrs = {"Idempotency-Key": self.keys.create(operation, idempotency_key)}
        self.renderer.emit(self.session.client.request(method, path, json=body, headers=hdrs))


def _cell_columns() -> tuple[Column, ...]:
    from eyvan.sdk.tables import Column
    from eyvan.sdk.tables import field as at

    cols = (("id", "id"), ("state", "state"), ("backend", "capacity_backend"), ("zone", "zone"), ("pool", "pool_id"))
    return tuple(Column(h, at(k)) for h, k in cols)


def __getattr__(name: str) -> tp.Any:
    if name == "CELL_COLUMNS":
        globals()[name] = _cell_columns()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@click.command("cells")
@common.json_option("Emit the durable records instead of a table.")
@click.option("--all", "include_all", is_flag=True, help="Include historical deleted cells in table output.")
@click.pass_obj
def list_cells(session: CliSession, as_json: bool, include_all: bool) -> None:
    """List the machines this fleet currently holds."""
    p = session.client.request("GET", "/api/v1/cells")
    if as_json or not isinstance(p, list):
        return common.emit_json(p)
    live = [c for c in p if not (isinstance(c, dict) and str(c.get("state", "")).lower() == "deleted")]
    hint = "This fleet holds no active cells (pass --all to include deleted history)."
    empty = hint if (not include_all and p) else "This fleet holds no cells."
    common.emit_table(p if include_all else live, _cell_columns(), as_json=False, empty=empty)


def _mut(method: str, tmpl: str, name: str, arg: str, help_text: str, op: str = "", mode: str = "") -> click.Command:
    op_key = op or name

    def _cb(session: CliSession, idempotency_key: str | None, **kw: tp.Any) -> None:
        path = tmpl.format(id=kw[arg])
        force = bool(kw.get("force"))
        req = None
        if (reason := kw.get("reason")) is not None:
            from eyvan.server.api.schemas import PreemptionForceFinalizeRequest

            req = PreemptionForceFinalizeRequest(reason=reason)
        full = f"{path}?force=true" if force else path
        key = f"force-{op_key}" if force else op_key
        svc = OperationsCommandService(session)
        svc.mutate(method, full, operation=key, idempotency_key=idempotency_key, request=req)

    fn: tp.Any = common.idempotency_option()(click.pass_obj(_cb))
    if mode == "force":
        fn = click.option("--force", is_flag=True, help="Delete immediately without waiting for agent ack.")(fn)
    elif mode == "reason":
        fn = click.option("--reason", required=True)(fn)
    return click.command(name, help=help_text)(click.argument(arg)(fn))


_PRE = "/api/v1/preemptions/{id}/force-finalize"
_WKL = "/api/v1/workloads/{id}/force-finalize"
drain_cell = _mut(
    "POST",
    "/api/v1/cells/{id}/drain",
    "cell-drain",
    "cell_id",
    "Drain a cell without terminating its running workloads.",
    "drain",
)
delete_cell = _mut(
    "DELETE",
    "/api/v1/cells/{id}",
    "cell-delete",
    "cell_id",
    "Release a drained cell after all leases have ended.",
    "delete",
    "force",
)
force_finalize_preemption = _mut(
    "POST",
    _PRE,
    "preemption-force-finalize",
    "command_id",
    "Attest stopped victims are terminal and retry plan settlement.",
    "force-finalize",
    "reason",
)
force_finalize_workload = _mut(
    "POST",
    _WKL,
    "workload-force-finalize",
    "workload_id",
    "Settle a workload whose stop the worker will never confirm.",
    "",
    "reason",
)


@click.command("leases")
@common.scope_options(required=True)
@click.pass_obj
def list_leases(session: CliSession, org_id: str, project_id: str) -> None:
    """List capacity leases for a project."""
    q = {"org_id": org_id, "project_id": project_id}
    common.emit_json(session.client.request("GET", "/api/v1/leases", params=q))


@click.command("events")
@common.scope_options(required=True)
@click.option("--after", type=int, default=0, show_default=True)
@click.option("--follow", "-f", is_flag=True, help="Stream new events until interrupted.")
@click.pass_obj
def list_events(session: CliSession, org_id: str, project_id: str, after: int, follow: bool) -> None:
    """List ordered audit events for a project."""
    q: dict[str, str | int] = {"org_id": org_id, "project_id": project_id, "after_sequence": after}
    if not follow:
        return common.emit_json(session.client.request("GET", "/api/v1/events", params=q))
    hdrs = {"Accept": "text/event-stream"}
    try:
        for line in session.client.stream_lines("GET", "/api/v1/events/stream", params=q, headers=hdrs):
            if line.startswith("data:"):
                click.echo(line[5:].strip())
    except KeyboardInterrupt:  # pragma: no cover - interactive exit
        pass


def register_operation_commands(group: click.Group) -> None:
    """Attach operational commands to the root command group."""
    common.register_all(group, list_cells, drain_cell, delete_cell, list_leases, list_events)
    common.register_all(group, force_finalize_preemption, force_finalize_workload)


__all__ = ("OperationsCommandService", "register_operation_commands")
