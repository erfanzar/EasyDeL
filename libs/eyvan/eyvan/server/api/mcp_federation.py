# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only project federation evidence; no remote probes or authority changes."""

from __future__ import annotations

import typing as tp
from datetime import datetime
from decimal import Decimal, localcontext

from eyvan import records as rec
from eyvan.records import Permission, Principal
from eyvan.server.api.mcp_results import fits_result, page_cursor, resume_position
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.service import federation as fed
from eyvan.server.service.errors import NotFoundError
from eyvan.server.service.scheduling import federated_budgets, federated_quotas, to_core_lease
from eyvan.server.service.state import ACTIVE_LEASE_STATES

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


def _elapsed(start: datetime | None, end: datetime) -> float | None:
    return (end - start).total_seconds() if start is not None and start <= end else None


def _grant_entry(
    grant: fed.BudgetGrantRecord | fed.QuotaGrantRecord,
    plane_id: str,
    enabled: dict[str, bool],
    reports: dict[str, datetime],
    now: datetime,
) -> _Obj:
    direction, peer_id = "unrelated", None
    if grant.home_plane_id == plane_id:
        direction, peer_id = "outbound", grant.grantee_plane_id
    elif grant.grantee_plane_id == plane_id:
        direction, peer_id = "inbound", grant.home_plane_id
    evidence = reports.get(peer_id) if peer_id else None
    active = grant.active_at(now)
    row = grant.model_dump(mode="json", include={"id", "home_plane_id", "grantee_plane_id", "issued_at", "expires_at"})
    row.update(
        direction=direction if plane_id else "unknown",
        active=active,
        revoked=grant.state == fed.GrantState.REVOKED,
        expired=grant.state == fed.GrantState.EXPIRED or now >= grant.expires_at,
        remaining="unknown" if active else 0,
        peer={
            "plane_id": peer_id,
            "enabled": enabled.get(peer_id) if peer_id else None,
            "health": "unknown",
            "last_evidence_at": evidence.isoformat() if evidence else None,
            "evidence_age_seconds": _elapsed(evidence, now),
        },
    )
    if isinstance(grant, fed.BudgetGrantRecord):
        row.update(
            kind="budget_grant",
            amount=grant.amount,
            currency=grant.currency,
            reported_spend=grant.reported_spend if grant.reported_at else None,
            reported_at=grant.reported_at.isoformat() if grant.reported_at else None,
            report_age_seconds=_elapsed(grant.reported_at, now),
        )
        if active and grant.reported_at and direction == "outbound":
            row["remaining"] = fed.issuable_amount(grant.amount, [], now=now, local_spent=grant.reported_spend)
    else:
        row.update(kind="quota_grant", limits=rec.resource_quantities(grant.limits))
    return row


def _lease_entry(lease: rec.LeaseRecord, now: datetime) -> _Obj:
    active = lease.state in ACTIVE_LEASE_STATES
    return {
        "kind": "lease",
        "id": lease.id,
        "workload_id": lease.workload_id,
        "grant_id": "unknown",  # The ledger has no lease-to-grant allocation.
        "state": lease.state.value,
        "reserved_cost": lease.reserved_cost,
        "reservation_active": active,
        "reservation_age_seconds": _elapsed(lease.created_at, now) if active else None,
        "settled_cost": lease.settled_cost if lease.settled_at else None,
        "settled_at": lease.settled_at.isoformat() if lease.settled_at else None,
        "reservation_to_settlement_seconds": _elapsed(lease.created_at, lease.settled_at) if lease.settled_at else None,
    }


async def _local_ledger(
    svc: ControlPlaneService,
    scope: dict[str, str],
    budgets: list[fed.BudgetGrantRecord],
    quotas: list[fed.QuotaGrantRecord],
    now: datetime,
) -> tuple[_Obj, list[rec.LeaseRecord]]:
    # Use admission's partition and landed resource accounting. Inactive outbound
    # rights remain committed; inactive inbound rights confer no local allowance.
    usage: dict[str, Decimal] = {}
    complete = True
    async with svc._read_session() as tx:
        budget = await tx.get_budget(**scope)
        quota = await tx.get_quota(**scope, principal_id=None)
        leases = await tx.list_leases(**scope)
        active = [lease for lease in leases if lease.state in ACTIVE_LEASE_STATES]
        for lease in active:
            workload = await tx.get_workload(lease.workload_id)
            cell = await tx.get_cell(lease.cell_id)
            if (
                workload is None
                or cell is None
                or workload.org_id != scope["org_id"]
                or workload.project_id != scope["project_id"]
            ):
                complete = False
                break
            core = to_core_lease(lease, workload, landed_worker_count=cell.worker_count)
            with localcontext(prec=fed._QUOTA_PRECISION):
                for name, qty in core.resources.items():
                    usage[name] = usage.get(name, Decimal(0)) + qty
    money = federated_budgets([budget] if budget else [], budgets, plane_id=svc.plane_id, now=now)
    limits = federated_quotas([quota] if quota else [], quotas, plane_id=svc.plane_id, now=now, resource_names=usage)
    reserved = fed._sum_money(lease.reserved_cost for lease in active)
    last = max((lease.settled_at for lease in leases if lease.settled_at), default=None)
    local: _Obj = {
        "plane_id": svc.plane_id or None,
        "remaining_budget": "unknown",
        "remaining_quota": "unknown",
        "reserved_cost": float(reserved),
        "active_reservations": len(active),
        "oldest_reservation_age_seconds": _elapsed(min((lease.created_at for lease in active), default=None), now),
        "terminal_unsettled": sum(lease.state not in ACTIVE_LEASE_STATES and not lease.settled_at for lease in leases),
        "last_settlement_at": last.isoformat() if last else None,
        "last_settlement_age_seconds": _elapsed(last, now),
    }
    if money:
        with localcontext(prec=fed._MONEY_PRECISION):
            balance = max(Decimal(0), money[0].limit - money[0].spent - reserved)
        local["remaining_budget"] = fed._project_float(balance, round_up=False)
    if limits and complete:
        with localcontext(prec=fed._QUOTA_PRECISION):
            local["remaining_quota"] = {
                name: fed._project_float(max(Decimal(0), qty - usage.get(name, Decimal(0))), round_up=False)
                for name, qty in limits[0].limit.items()
            }
    return local, leases


async def federation_status(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    scope = {"org_id": org, "project_id": project}
    svc.authorizer.require(p, Permission.MANAGE_FLEET)
    svc.authorizer.require(p, Permission.READ, **scope)
    context = ("federation", p.subject, org, project, svc.plane_id)
    anchor = resume_position(context, _opt_str(args, "cursor"))
    limit = _integer(args, "limit", default=20, low=1, high=50)
    now = rec.utcnow()
    peers = await svc.list_plane_peers(p)
    enabled = {peer.plane_id: peer.enabled for peer in peers}
    budgets = await svc.list_budget_grants(p, **scope, include_inactive=True)
    quotas = await svc.list_quota_grants(p, **scope, include_inactive=True)
    try:
        budget = await svc.federated_budget_status(p, **scope, now=now)
    except NotFoundError:
        budget = None
    local, leases = await _local_ledger(svc, scope, budgets, quotas, now)
    reports: dict[str, datetime] = {}
    for grant in budgets:
        if grant.home_plane_id == svc.plane_id and grant.reported_at:
            peer_id = grant.grantee_plane_id
            reports[peer_id] = max(reports.get(peer_id, grant.reported_at), grant.reported_at)

    ledger: dict[str, fed.BudgetGrantRecord | fed.QuotaGrantRecord | rec.LeaseRecord] = {
        **{f"budget:{g.id}": g for g in budgets},
        **{f"quota:{g.id}": g for g in quotas},
        **{f"lease:{lease.id}": lease for lease in leases},
    }
    if anchor and anchor not in ledger:
        raise McpToolError("Ledger changed; restart from the first page.", status=409)
    keys = sorted(key for key in ledger if key > anchor)
    rows: list[_Obj] = []
    doc: _Obj = {
        **scope,
        "observed_at": now.isoformat(),
        "configured_peers": len(peers),
        "enabled_peers": sum(enabled.values()),
        "active_quota_grants": sum(g.active_at(now) for g in quotas),
        "budget": budget.model_dump(mode="json") if budget else None,
        "local": local,
        "entries": rows,
        "next_cursor": None,
        "basis": (
            "Only peer counts are plane-wide. Last evidence is a project spend increase, not a health probe. "
            "Grant remaining is at last report, not live availability. No peer quota usage, remote settlement or "
            "revocation acknowledgement is recorded. Local project headroom includes active reservations and retained "
            "outbound grants, even expired or revoked. Excludes org and principal constraints; not admission approval. "
            "Lease history spans budget periods; reservation-to-settlement time includes execution."
        ),
    }
    if not fits_result(doc):
        raise McpToolError("Project summary exceeds the MCP limit; inspect it in the REST API.", status=413)
    for i, key in enumerate(keys[:limit], 1):
        record = ledger[key]
        if isinstance(record, rec.LeaseRecord):
            row = _lease_entry(record, now)
        else:
            row = _grant_entry(record, svc.plane_id, enabled, reports, now)
        cursor = page_cursor(context, key) if i < len(keys) else None
        if not fits_result({**doc, "entries": [*rows, row], "next_cursor": cursor}):
            if not rows:
                raise McpToolError("Ledger entry exceeds the MCP limit; inspect it in the REST API.", status=413)
            break
        rows.append(row)
        doc["next_cursor"] = cursor
    return doc
