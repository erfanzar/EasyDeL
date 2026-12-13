# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Organization, project, and durable role-grant commands for the Eyvan CLI."""

from __future__ import annotations

import typing as tp
from datetime import UTC, datetime

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

_ROLES = click.Choice(
    ("fleet_admin", "org_admin", "project_admin", "project_operator", "project_submitter", "project_viewer")
)
_DATES = click.DateTime(formats=("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"))
_opt = click.option
org = click.Group("org", help="Register and inspect organizations.")
project = click.Group("project", help="Register and inspect projects inside an organization.")
grant = click.Group("grant", help="Issue and revoke durable role grants.")


def _get(method: str, path: str, grp: click.Group, name: str, help_text: str, **kw: tp.Any) -> None:
    common.add_get_command(grp, name, path, help_text=help_text, **kw)


def _create(method: str, tmpl: str, grp: click.Group, arg: str, kind: str) -> click.Command:
    scoped = "{oid}" in tmpl

    def _cmd(session: CliSession, **opts: tp.Any) -> None:
        from eyvan._internal.json_types import model_json
        from eyvan.server.api.schemas import OrganizationRegisterRequest, ProjectRegisterRequest

        target = opts.pop(arg)
        as_json = bool(opts.pop("as_json"))
        idem = opts.pop("idempotency_key")
        opts["labels"] = common.parse_key_values(opts.pop("labels"))
        opts["enabled"] = not opts.pop("disabled")
        oid = session.workload_scope(org_id=opts.pop("org_id")).org_id if scoped else ""
        cls: type[tp.Any] = ProjectRegisterRequest if scoped else OrganizationRegisterRequest
        body = model_json(common.validated_model(cls, **opts))
        hdrs = common.idempotency_headers(f"{kind}.register", idem)
        resp = session.client.request(method, tmpl.format(oid=oid, target=target), json=body, headers=hdrs)
        head = f"Registered {kind} {oid + '/' if scoped else ''}{target}"
        common.emit_result(common.JSON_RENDERER, resp, head, as_json=as_json)

    fn: tp.Any = common.idempotency_option()(common.json_option()(click.pass_obj(_cmd)))
    fn = _opt("--label", "labels", multiple=True, metavar="KEY=VALUE")(_opt("--disabled", is_flag=True)(fn))
    fn = _opt("--owner", required=True)(_opt("--display-name", default="")(fn))
    if scoped:
        fn = _opt("--trust-callables/--no-trust-callables", "trusted_for_callables", default=None)(fn)
        fn = common.scope_options(project=False)(fn)
    article = "an" if kind[0].lower() in "aeiou" else "a"
    return grp.command("create", help=f"Register or update {article} {kind}.")(click.argument(arg)(fn))


_get("GET", "/api/v1/organizations", org, "list", "List visible organizations.")
_get("GET", "/api/v1/organizations/{org_id}", org, "get", "Show one org.", arg_name="org_id")
_get("GET", "/api/v1/organizations/{org_id}/projects", project, "list", "List projects.", org_only=True)
create_organization = _create("PUT", "/api/v1/organizations/{target}", org, "org_id", "organization")
create_project = _create("PUT", "/api/v1/organizations/{oid}/projects/{target}", project, "project_id", "project")


@grant.command("list")
@_opt("--subject")
@common.scope_options(project=False)
@click.pass_obj
def list_grants(session: CliSession, subject: str | None, org_id: str | None) -> None:
    """List durable grants this identity is entitled to see."""
    q = common.compact_params(subject=subject, org_id=org_id)
    common.emit_json(session.client.request("GET", "/api/v1/grants", params=q))


@grant.command("add")
@click.argument("subject")
@_opt("--role", required=True, type=_ROLES)
@common.scope_options()
@_opt("--expires-at", type=_DATES)
@_opt("--reason", default="")
@common.idempotency_option()
@common.json_option()
@click.pass_obj
def add_grant(session: CliSession, subject: str, role: str, **opts: tp.Any) -> None:
    """Grant SUBJECT a role, effective on their next request."""
    from eyvan._internal.json_types import model_json
    from eyvan.records import Role, RoleGrant
    from eyvan.server.api.schemas import RoleGrantIssueRequest

    oid = opts["org_id"]
    pid = opts["project_id"]
    exp = tp.cast(datetime | None, opts["expires_at"])
    g = common.validated_model(RoleGrant, role=Role(role), org_id=oid, project_id=pid)
    exp_utc = None if exp is None else exp.replace(tzinfo=UTC)
    rsn = opts["reason"]
    req = common.validated_model(RoleGrantIssueRequest, subject=subject, grant=g, expires_at=exp_utc, reason=rsn)
    hdrs = common.idempotency_headers("grant.issue", opts["idempotency_key"])
    resp = session.client.request("POST", "/api/v1/grants", json=model_json(req), headers=hdrs)
    scope = "/".join(p for p in (oid, pid) if p) or "every tenant"
    head = f"Granted {subject} the {role} role on {scope}"
    common.emit_result(common.JSON_RENDERER, resp, head, as_json=opts["as_json"])


@grant.command("revoke")
@click.argument("subject")
@_opt("--role", required=True, type=_ROLES)
@_opt("--org", "org_id", default="")
@_opt("--project", "project_id", default="")
@click.pass_obj
def revoke_grant(session: CliSession, subject: str, role: str, org_id: str, project_id: str) -> None:
    """Withdraw a grant from SUBJECT, effective on their next request."""
    q = {"subject": subject, "role": role, "org_id": org_id, "project_id": project_id}
    session.client.request("DELETE", "/api/v1/grants", params=q)
    click.echo(f"revoked {role} from {subject}")


def register_tenancy_commands(main: click.Group) -> None:
    """Attach the tenancy command groups to the CLI root."""
    common.register_all(main, org, project, grant)


__all__ = ("grant", "org", "project", "register_tenancy_commands")
