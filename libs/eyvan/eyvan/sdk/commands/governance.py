# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Quota, budget, policy, and webhook commands for the Eyvan CLI."""

from __future__ import annotations

import sys
import typing as tp

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

_CAP = click.Choice(("reserved", "on_demand", "spot", "flex_start"))
_XFER = click.Choice(("allow", "warn", "ban"))
_TTY_ATTR = "stream_is_terminal"
_opt = click.option
_renderer = common.JSON_RENDERER
quota = click.Group("quota", help="Read and set hierarchical resource quotas.")
budget = click.Group("budget", help="Read and set monetary admission budgets.")
policy = click.Group("policy", help="Read and set project scheduling policy.")
webhook = click.Group("webhook", help="Push this project's lifecycle events instead of polling.")


def __getattr__(name: str) -> tp.Any:
    if name == _TTY_ATTR:
        from eyvan.sdk.terminal import stream_is_terminal as value

        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _put(session: CliSession, path: str, cls: type[tp.Any], op: str, key: str | None, **fields: tp.Any) -> None:
    from eyvan._internal.json_types import model_json

    body = model_json(common.validated_model(cls, **fields), exclude_unset=True)
    _renderer.emit(session.client.request("PUT", path, json=body, headers=common.idempotency_headers(op, key)))


def _put_opts(fn: tp.Any) -> tp.Any:
    return common.scope_options()(common.idempotency_option()(click.pass_obj(fn)))


def _announce_quota_scope(org_id: str, project_id: str | None, principal_id: str | None) -> None:
    if not getattr(sys.modules[__name__], _TTY_ATTR)(sys.stderr):
        return
    if principal_id is not None:
        where = f"principal {principal_id} in {org_id}/{project_id}"
    elif project_id is not None:
        where = f"project {org_id}/{project_id}"
    else:
        where = f"the whole {org_id} organization; pass --project to narrow it"
    click.echo(f"Eyvan: setting the quota for {where}.", file=sys.stderr)


def _emit_effective_quota(payload: tp.Any) -> None:
    if not getattr(sys.modules[__name__], _TTY_ATTR)(sys.stderr) or not isinstance(payload, dict):
        return
    from pydantic import ValidationError

    from eyvan.records import EffectiveQuota

    try:
        eff = EffectiveQuota.model_validate(payload)
    except ValidationError:
        return
    if eff.unlimited:
        who = eff.project_id or eff.org_id
        return click.echo(f"Eyvan: no quota is set for {who}; nothing here limits what it may run.", file=sys.stderr)
    lines = ["Eyvan: every scope below applies; the tightest one binds first."]
    for e in eff.scopes:
        if e.quota is None:
            lines.append(f"  {e.scope:<10} no limit declared")
        else:
            vals = {**e.quota.limits.model_dump(exclude={"custom"}), **e.quota.limits.custom}
            raw = ", ".join(f"{k}={v:g}" for k, v in sorted(vals.items()) if v)
            lines.append(f"  {e.scope:<10} {raw or 'zero on every resource'}")
    click.echo("\n".join(lines), file=sys.stderr)


def _get(method: str, tmpl: str, grp: click.Group, name: str, help_text: str, mode: str = "scoped") -> None:
    @grp.command(name, help=help_text)
    @common.scope_options(project=mode != "org")
    @click.pass_obj
    def _cmd(session: CliSession, org_id: str | None, project_id: str | None = None) -> None:
        sc = session.workload_scope(org_id=org_id, **({} if mode == "org" else {"project_id": project_id}))
        pid = project_id if mode == "raw" else (None if mode == "org" else sc.project_id)
        q = common.compact_params(org_id=sc.org_id, project_id=pid)
        path, params = (tmpl.format(**q), None) if "{org_id}" in tmpl else (tmpl, q)
        p = session.client.request(method, path, params=params)
        if grp is quota and name == "get":
            _emit_effective_quota(p)
        common.emit_json(p)


_get("GET", "/api/v1/quotas", quota, "list", "List quota records in a scope.", "raw")
_get("GET", "/api/v1/quotas/current", quota, "get", "Show effective quota.")
_get("GET", "/api/v1/budgets", budget, "list", "List budgets.", "org")
_get("GET", "/api/v1/budgets/{org_id}/{project_id}", budget, "get", "Show one budget record.")
_get("GET", "/api/v1/budgets/{org_id}/{project_id}/status", budget, "status", "Show budget period and forecast.")
_get("GET", "/api/v1/policies", policy, "list", "List policies.", "org")
_get("GET", "/api/v1/policies/{org_id}/{project_id}", policy, "get", "Show one project policy.")
_get("GET", "/api/v1/webhooks", webhook, "list", "List this project's subscriptions.")


@quota.command("set")
@_opt("--principal", "principal_id")
@_opt("--cpu", type=float)
@_opt("--memory-gib", type=float)
@_opt("--gpu", type=int)
@_opt("--tpu", type=int)
@_opt("--artifact-bytes", "artifact_bytes_limit", type=int)
@_opt("--weight", type=float, default=1.0, show_default=True)
@_put_opts
def set_quota(session: CliSession, **opts: tp.Any) -> None:
    """Set the quota for one scope; only named dimensions become constraints."""
    from eyvan.records import ResourceLimits
    from eyvan.server.api.schemas import QuotaPutRequest

    oid = opts.pop("org_id")
    pid = opts.pop("project_id")
    prin = opts.pop("principal_id")
    sc = session.workload_scope(org_id=oid, project_id=pid)
    idem = opts.pop("idempotency_key")
    _announce_quota_scope(sc.org_id, pid, prin)
    lims = ResourceLimits(**common.compact_params(**{k: opts.pop(k) for k in ("cpu", "memory_gib", "gpu", "tpu")}))
    opts.update(org_id=sc.org_id, project_id=pid, principal_id=prin, limits=lims)
    _put(session, "/api/v1/quotas", QuotaPutRequest, "quota", idem, **opts)


@quota.command("delete")
@common.scope_options()
@_opt("--principal", "principal_id")
@click.pass_obj
def delete_quota(session: CliSession, org_id: str | None, project_id: str | None, principal_id: str | None) -> None:
    """Remove a quota record, restoring the next-broadest scope."""
    sc = session.workload_scope(org_id=org_id, project_id=project_id)
    q = common.compact_params(org_id=sc.org_id, project_id=project_id, principal_id=principal_id)
    session.client.request("DELETE", "/api/v1/quotas", params=q)
    click.echo("deleted")


@budget.command("roll")
@common.scope_options()
@common.json_option()
@click.pass_obj
def roll_budget(session: CliSession, org_id: str | None, project_id: str | None, as_json: bool) -> None:
    """Close an elapsed budget period without waiting for the next settlement."""
    sc = session.workload_scope(org_id=org_id, project_id=project_id)
    resp = session.client.request("POST", f"/api/v1/budgets/{sc.org_id}/{sc.project_id}/roll")
    common.emit_result(_renderer, resp, f"Rolled the budget period for {sc.org_id}/{sc.project_id}", as_json=as_json)


@budget.command("set")
@_opt("--limit", type=float, required=True)
@_opt("--period", default="monthly", show_default=True)
@_opt("--alert-at", "alert_thresholds", multiple=True, type=float)
@_opt("--soft", is_flag=True)
@_put_opts
def set_budget(session: CliSession, org_id: str | None, project_id: str | None, **opts: tp.Any) -> None:
    """Set a project's budget."""
    from eyvan.server.api.schemas import BudgetPutRequest

    sc = session.workload_scope(org_id=org_id, project_id=project_id)
    idem = opts.pop("idempotency_key")
    opts["alert_thresholds"] = tuple(sorted(set(opts["alert_thresholds"])))
    opts["hard_limit"] = not opts.pop("soft")
    _put(session, f"/api/v1/budgets/{sc.org_id}/{sc.project_id}", BudgetPutRequest, "budget", idem, **opts)


@policy.command("set")
@_opt("--allow-provider", "allowed_providers", multiple=True)
@_opt("--allow-region", "allowed_regions", multiple=True)
@_opt("--allow-capacity-class", "allowed_capacity_classes", multiple=True, type=_CAP)
@_opt("--deny-accelerator-type", "denied_accelerator_types", multiple=True)
@_opt("--allow-secret-reference", "allowed_secret_references", multiple=True, help="Empty allows NOTHING.")
@_opt("--max-priority", type=int, default=1000, show_default=True)
@_opt("--no-preemption", is_flag=True)
@_opt("--cross-region-transfer", type=_XFER, default=None)
@_opt("--ban-cross-region-transfer", is_flag=True, default=False)
@_opt("--allow-cross-region-bucket", "cross_region_allowed_buckets", multiple=True, metavar="BUCKET")
@_opt("--strict-same-region", is_flag=True, default=False)
@_put_opts
def set_policy(session: CliSession, org_id: str | None, project_id: str | None, **opts: tp.Any) -> None:
    """Set a project's scheduling policy."""
    from eyvan.records import CrossRegionTransferPolicy as Xfer
    from eyvan.server.api.schemas import PolicyPutRequest

    transfer = opts.pop("cross_region_transfer")
    ban = opts.pop("ban_cross_region_transfer")
    if ban and transfer is not None and transfer != Xfer.BAN.value:
        raise click.UsageError(f"--ban-cross-region-transfer conflicts with --cross-region-transfer {transfer}")
    sc = session.workload_scope(org_id=org_id, project_id=project_id)
    idem = opts.pop("idempotency_key")
    opts["preemption_enabled"] = not opts.pop("no_preemption")
    opts["cross_region_allow_multiregion"] = not opts.pop("strict_same_region")
    opts["cross_region_transfer_policy"] = Xfer.BAN if ban else Xfer(transfer or "allow")
    _put(session, f"/api/v1/policies/{sc.org_id}/{sc.project_id}", PolicyPutRequest, "policy", idem, **opts)


@click.command("system-reconcile")
@click.pass_obj
def system_reconcile(session: CliSession) -> None:
    """Run one scheduling reconcile pass on the leader."""
    common.emit_json(session.client.request("POST", "/api/v1/system/reconcile"))


@webhook.command("add")
@click.argument("url")
@_opt("--secret", required=True)
@_opt("--entity-type", "entity_types", multiple=True)
@_opt("--action", "actions", multiple=True)
@common.scope_options()
@click.pass_obj
def add_webhook(session: CliSession, url: str, secret: str, **opts: tp.Any) -> None:
    """Subscribe URL to this project's events."""
    body = common.scoped_params(session, org_id=opts["org_id"], project_id=opts["project_id"], url=url, secret=secret)
    body.update(entity_types=list(opts["entity_types"]), actions=list(opts["actions"]))
    common.emit_json(session.client.request("POST", "/api/v1/webhooks", json=body))


@webhook.command("remove")
@click.argument("webhook_id")
@click.pass_obj
def remove_webhook(session: CliSession, webhook_id: str) -> None:
    """Stop delivering to one subscription and forget it."""
    common.emit_json(session.client.request("DELETE", f"/api/v1/webhooks/{webhook_id}"))


@webhook.command("test")
@click.argument("webhook_id")
@click.pass_obj
def test_webhook(session: CliSession, webhook_id: str) -> None:
    """Send one signed test event to a subscription and report the outcome."""
    common.emit_json(session.client.request("POST", f"/api/v1/webhooks/{webhook_id}/test"))


def register_governance_commands(main: click.Group) -> None:
    """Attach the governance command groups to the CLI root."""
    common.register_all(main, quota, budget, policy, webhook, system_reconcile)


__all__ = ("budget", "policy", "quota", "register_governance_commands", "system_reconcile", "webhook")
