# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generic read surface: ``eyvan list`` and ``eyvan get``."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession


@dataclass(frozen=True, slots=True)
class Resource:
    """One kind of record and the routes that read it."""

    name: str
    list_path: str
    get_path: str | None
    scoped: bool
    summary: str
    filters: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    org_scoped: bool = False


_ROWS = (
    ("workloads", "gp", "jobs, in every lifecycle state", "state", "jobs job"),
    ("cells", "g", "machines the fleet currently holds", "", "nodes node"),
    ("pools:capacity-pools", "g", "declared capacity a fleet may draw on", "fleet_name", "capacity-pools capacity-pool"),
    ("leases", "gp", "fenced claims on a cell, held by one workload", "workload_id", ""),
    ("events", "p", "the audit record, newest last", "entity_type entity_id after_sequence limit", "audit"),
    ("fleets", "gp", "fleets this scope may submit to", "", ""),
    ("quotas", "o", "declared limits per scope", "project_id principal_id", ""),
    ("budgets", "o", "declared spend ceilings per scope", "", ""),
)
_COLUMN_SPECS = {
    "workloads": "id,name:spec.name,state,shape:spec.accelerator_type,class:spec.capacity_class,submitted by:created_by",
    "cells": "id,state,backend:capacity_backend,zone,pool:pool_id",
    "pools": "id,fleet:fleet_name,shape:accelerator_type,class:capacity_class,zone,max>:max_cells,enabled",
    "leases": "id,workload:workload_id,cell:cell_id,state,cost>:settled_cost",
    "events": "sequence>:sequence,action,actor,target:entity_id,at:recorded_at",
    "fleets": "name",
}


def _to_resource(spec: str, fl: str, summary: str, flts: str, extra: str) -> Resource:
    name, _, slug = spec.partition(":")
    p = f"/api/v1/{slug or name}"
    gp = f"{p}/{{id}}" if "g" in fl else None
    return Resource(name, p, gp, "p" in fl, summary, tuple(flts.split()), (name[:-1], *extra.split()), "o" in fl)


RESOURCES: tuple[Resource, ...] = tuple(_to_resource(*row) for row in _ROWS)
_BY_NAME = {spelling: res for res in RESOURCES for spelling in (res.name, *res.aliases)}


def resolve(kind: str) -> Resource:
    """Return the resource ``kind`` names, or refuse with the vocabulary."""
    if (res := _BY_NAME.get(kind.strip().lower())) is not None:
        return res
    raise click.UsageError(f"unknown resource {kind!r}; Eyvan reads: {', '.join(r.name for r in RESOURCES)}")


def _params(s: CliSession, r: Resource, org: str | None, proj: str | None, flts: tuple[str, ...] = ()) -> dict[str, str]:
    params = common.scoped_params(s, org_id=org, project_id=proj) if r.scoped else {}
    if r.org_scoped:
        params["org_id"] = s.workload_scope(org_id=org).org_id
        if proj is not None and "project_id" in r.filters:
            params["project_id"] = proj
    for raw in flts:
        k, sep, v = (part.strip() for part in raw.partition("="))
        if not sep or not k or not v:
            raise click.UsageError("--filter values must use KEY=VALUE")
        if k not in r.filters:
            raise click.UsageError(f"{r.name} accepts no filter {k!r}; it accepts: {', '.join(r.filters) or 'none'}")
        params[k] = v
    return params


@click.command("list")
@click.argument("kind", required=False)
@common.scope_options()
@click.option("--filter", "filters", multiple=True, metavar="KEY=VALUE", help="Narrow the listing by resource filter.")
@common.json_option("Emit the durable records instead of a table.")
@click.pass_obj
def list_resource(session: CliSession, kind: str | None, **opts: tp.Any) -> None:
    """List every record of KIND, or print the vocabulary when KIND is omitted."""
    if kind is None:
        return common.emit_lines(f"{r.name:<12}{r.summary}" for r in RESOURCES)
    res = resolve(kind)
    filters = opts["filters"]
    params = _params(session, res, opts["org_id"], opts["project_id"], filters)
    payload = session.client.request("GET", res.list_path, params=params)
    if opts["as_json"] or (spec := _COLUMN_SPECS.get(res.name)) is None or not isinstance(payload, list):
        return common.emit_json(payload)
    from eyvan.sdk import tables

    cols = [
        tables.Column(h := lbl.rstrip(">"), tables.field(*(p or h).split(".")), align=">" if lbl.endswith(">") else "<")
        for lbl, _, p in (e.partition(":") for e in spec.split(","))
    ]
    rows = [{"name": x} if isinstance(x, str) else x for x in payload] if res.name == "fleets" else payload
    common.emit_table(rows, cols, as_json=False, empty=f"No {res.name} match." if filters else f"No {res.name}.")


@click.command("get")
@click.argument("kind")
@click.argument("resource_id")
@common.scope_options()
@click.pass_obj
def get_resource(session: CliSession, kind: str, resource_id: str, org_id: str | None, project_id: str | None) -> None:
    """Get the one record of KIND named RESOURCE_ID."""
    res = resolve(kind)
    if res.get_path is None:
        raise click.UsageError(f"{res.name} are not addressed one at a time; use 'eyvan list {res.name}' with a filter")
    params = _params(session, res, org_id, project_id)
    common.emit_json(session.client.request("GET", res.get_path.format(id=resource_id), params=params))


def register_resource_commands(group: click.Group) -> None:
    """Attach the generic read surface to the root command group."""
    common.register_all(group, list_resource, get_resource)


__all__ = ("RESOURCES", "Resource", "get_resource", "list_resource", "register_resource_commands", "resolve")
