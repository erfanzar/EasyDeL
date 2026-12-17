# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Peer planes, budget grants, and quota grants for the Eyvan CLI."""

from __future__ import annotations

import typing as tp
from datetime import UTC, datetime

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

_DATES = click.DateTime(formats=("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"))
_QUOTA_OPTS = (("--tpu", "TPU."), ("--gpu", "GPU."), ("--memory-gib", "GiB."), ("--cpu", "CPU."))
_opt = click.option
federation = click.Group("federation", help="Administer peer control planes and the budget slices issued to them.")
peer = click.Group("peer", help="Register the control planes this one may grant budget to.")
grant = click.Group("grant", help="Issue, list and revoke slices of a tenant's budget.")
quota_grant = click.Group("quota-grant", help="Issue, list and revoke slices of a tenant's quota.")
common.register_all(federation, peer, grant, quota_grant)


@peer.command("list")
@click.pass_obj
def list_peers(session: CliSession) -> None:
    """List known peer control planes."""
    common.emit_json(session.client.request("GET", "/api/v1/federation/peers"))


@peer.command("add")
@click.argument("plane_id")
@_opt("--endpoint", required=True)
@_opt("--description", default="")
@_opt("--disabled", is_flag=True)
@common.json_option()
@click.pass_obj
def add_peer(session: CliSession, plane_id: str, **opts: tp.Any) -> None:
    """Register PLANE_ID as a peer, or update the registration."""
    from eyvan._internal.json_types import model_json
    from eyvan.server.api.schemas import PlanePeerPutRequest

    as_json = bool(opts.pop("as_json"))
    req = common.validated_model(PlanePeerPutRequest, enabled=not opts.pop("disabled"), **opts)
    resp = session.client.request("PUT", f"/api/v1/federation/peers/{plane_id}", json=model_json(req))
    common.emit_result(common.JSON_RENDERER, resp, f"Registered peer plane {plane_id}", as_json=as_json)


def _grant_cmd(method: str, path: str, grp: click.Group, kind: str, extra: tuple[tuple[str, str], ...] = ()) -> None:
    if method == "GET":

        @grp.command("list", help=f"List {kind} slices.")
        @common.scope_options()
        @_opt("--include-inactive", is_flag=True)
        @click.pass_obj
        def _list(session: CliSession, org_id: str | None, project_id: str | None, include_inactive: bool) -> None:
            inc = "true" if include_inactive else None
            q = common.compact_params(org_id=org_id, project_id=project_id, include_inactive=inc)
            common.emit_json(session.client.request(method, path, params=q))
    elif method == "DELETE":

        @grp.command("revoke", help="Withdraw GRANT_ID.")
        @click.argument("grant_id")
        @common.json_option()
        @click.pass_obj
        def _revoke(session: CliSession, grant_id: str, as_json: bool) -> None:
            resp = session.client.request(method, path.format(grant_id=grant_id))
            common.emit_result(common.JSON_RENDERER, resp, f"Revoked {kind} grant {grant_id}", as_json=as_json)
    else:

        def _issue(session: CliSession, expires_at: datetime, **opts: tp.Any) -> None:
            from eyvan._internal.json_types import model_json
            from eyvan.records import ResourceLimits
            from eyvan.server.api.schemas import BudgetGrantIssueRequest, QuotaGrantIssueRequest

            sc = session.workload_scope(org_id=opts.pop("org_id"), project_id=opts.pop("project_id"))
            as_json = bool(opts.pop("as_json"))
            idem = opts.pop("idempotency_key")
            exp = expires_at.replace(tzinfo=UTC) if expires_at.tzinfo is None else expires_at
            opts.update(org_id=sc.org_id, project_id=sc.project_id, expires_at=exp)
            if kind == "budget":
                req: tp.Any = common.validated_model(BudgetGrantIssueRequest, **opts)
            else:
                lims = common.validated_model(
                    ResourceLimits, **{k: opts.pop(k) for k in ("cpu", "memory_gib", "gpu", "tpu")}
                )
                req = common.validated_model(QuotaGrantIssueRequest, limits=lims, **opts)
            hdrs = common.idempotency_headers(f"{kind}.grant", idem)
            resp = session.client.request(method, path, json=model_json(req), headers=hdrs)
            common.emit_result(common.JSON_RENDERER, resp, f"Issued a {kind} grant", as_json=as_json)

        fn: tp.Any = common.idempotency_option()(common.json_option()(click.pass_obj(_issue)))
        fn = _opt("--expires-at", type=_DATES, required=True)(fn)
        for flag, h in extra:
            amt = flag == "--amount"
            fn = _opt(flag, type=float, required=amt, default=None if amt else 0.0, help=h)(fn)
        fn = click.argument("grantee_plane_id")(common.scope_options()(fn))
        grp.command("issue", help=f"Grant GRANTEE_PLANE_ID a slice of one tenant's {kind}.")(fn)


_grant_cmd("GET", "/api/v1/federation/budget-grants", grant, "budget")
_grant_cmd("POST", "/api/v1/federation/budget-grants", grant, "budget", (("--amount", "Spend limit."),))
_grant_cmd("DELETE", "/api/v1/federation/budget-grants/{grant_id}", grant, "budget")
_grant_cmd("GET", "/api/v1/federation/quota-grants", quota_grant, "quota")
_grant_cmd("POST", "/api/v1/federation/quota-grants", quota_grant, "quota", _QUOTA_OPTS)
_grant_cmd("DELETE", "/api/v1/federation/quota-grants/{grant_id}", quota_grant, "quota")


def register_federation_commands(main: click.Group) -> None:
    """Attach the federation command group to the CLI root."""
    main.add_command(federation)


__all__ = ("federation", "register_federation_commands")
