# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from dataclasses import asdict
from math import isfinite
from urllib.parse import urlsplit

from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.webhooks import TEST_REQUESTED, WebhookTargetRefused


class WebhooksMixin:
    """Transactional webhooks, workload cost, and lease read operations."""

    async def create_webhook(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        url: str,
        secret: str,
        watch_subject: str | None = None,
        entity_types: tuple[str, ...] = (),
        actions: tuple[str, ...] = (),
        allow_private_targets: bool = False,
    ) -> s.rec.WebhookRecord:
        """Register a project lifecycle webhook starting from the current ledger head."""
        self._auth(principal, s.Permission.MANAGE_PROJECT, org_id, project_id)
        if watch_subject is not None:
            parsed = urlsplit(url)
            if parsed.scheme != "https" or parsed.username is not None or parsed.fragment or entity_types or actions:
                raise s.InputError("A personal receiver needs HTTPS, no credentials or fragment, and no audit filters")
        try:
            s.validate_webhook_target(url, allow_private=allow_private_targets)
        except WebhookTargetRefused as exc:
            raise s.InputError(str(exc)) from exc
        async with self.repository.transaction() as tx:
            latest = await tx.list_events(org_id=org_id, project_id=project_id, newest_first=True, limit=1)
            webhook = s.rec.WebhookRecord(
                id=s._new_id("wh"),
                org_id=org_id,
                project_id=project_id,
                url=url,
                secret=secret,
                watch_subject=watch_subject,
                entity_types=entity_types,
                actions=actions,
                delivered_sequence=latest[0].sequence if latest else 0,
                created_by=principal.subject,
            )
            await tx.put_webhook(webhook)
            await self._audit_scoped(tx, principal, "webhook", webhook.id, "webhook.created", scope=(org_id, project_id))
        return webhook

    async def list_webhooks(self, principal: s.Principal, *, org_id: str, project_id: str) -> list[s.rec.WebhookRecord]:
        self._auth(principal, s.Permission.MANAGE_PROJECT, org_id, project_id)
        async with self.repository.transaction() as tx:
            return [w.redacted() for w in await tx.list_webhooks(org_id=org_id, project_id=project_id)]

    async def delete_webhook(self, principal: s.Principal, webhook_id: str) -> s.rec.WebhookRecord:
        async with self.repository.transaction() as tx:
            webhook = s.require_record(await tx.get_webhook(webhook_id), "webhook", webhook_id)
            self._auth(principal, s.Permission.MANAGE_PROJECT, webhook.org_id, webhook.project_id)
            await tx.delete_webhook(webhook_id)
            sc = (webhook.org_id, webhook.project_id)
            await self._audit_scoped(tx, principal, "webhook", webhook_id, "webhook.deleted", scope=sc)
        return webhook.redacted()

    async def webhook_for_test(self, principal: s.Principal, webhook_id: str) -> s.rec.WebhookRecord:
        """Authorize one test delivery. The record keeps its signing secret, so it must never reach a caller."""
        async with self.repository.transaction() as tx:
            webhook = s.require_record(await tx.get_webhook(webhook_id), "webhook", webhook_id)
            scope = (webhook.org_id, webhook.project_id)
            self._auth(principal, s.Permission.MANAGE_PROJECT, *scope)
            if webhook.watch_subject is not None:
                raise s.InputError("A personal receiver gets workload alerts, not project events; it has no test event")
            await self._audit_scoped(tx, principal, "webhook", webhook_id, TEST_REQUESTED, scope=scope)
        return webhook

    async def workload_cost(
        self, principal: s.Principal, workload_id: str, *, on_demand_hourly: float | None = None
    ) -> s.rec.WorkloadSpendRecord:
        """Total one workload's capacity spend and compare against on-demand pricing."""
        workload = await self.get_workload(principal, workload_id)
        async with self._read_session() as tx:
            leases = await tx.list_leases(workload_id=workload_id)
            pools = await tx.list_capacity_pools()
            cells = {cid: await tx.get_cell(cid) for cid in {ls.cell_id for ls in leases}}
        observed = [c for ls in leases if (c := cells[ls.cell_id]) is not None and c.generation == ls.cell_generation]
        shapes = {c.accelerator_type for c in observed}
        classes = {c.capacity_class.value for c in observed}
        complete = bool(leases) and len(observed) == len(leases)
        shape = next(iter(shapes)) if complete and len(shapes) == 1 else None
        capacity_class = next(iter(classes)) if complete and len(classes) == 1 else None
        priced = (
            {ls.cell_id for ls in leases}
            if all(isfinite(ls.hourly_cost) and ls.hourly_cost > 0 for ls in leases)
            else None
        )
        spend = s.spend_of([ls.model_dump(mode="json") for ls in leases], priced_cells=priced)
        hourly, source = s._on_demand_price(shape, pools, on_demand_hourly)
        return s.rec.WorkloadSpendRecord(
            workload_id=workload_id,
            state=workload.state.value,
            **asdict(spend),
            shape=shape,
            capacity_class=capacity_class,
            on_demand_hourly=hourly,
            on_demand_source=source,
        )

    async def list_leases(
        self,
        principal: s.Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        workload_id: str | None = None,
    ) -> list[s.LeaseRecord]:
        if org_id is None and project_id is None:
            self._auth(principal, s.Permission.MANAGE_FLEET)
        elif org_id is not None and project_id is not None:
            self._auth(principal, s.Permission.READ, org_id, project_id)
        else:
            raise s.InputError("org_id and project_id must either both be provided or both be omitted")
        async with self._read_session() as tx:
            return await tx.list_leases(org_id=org_id, project_id=project_id, workload_id=workload_id)

    async def get_lease(self, principal: s.Principal, lease_id: str) -> s.LeaseRecord:
        async with self._read_session() as tx:
            lease = s.require_record(await tx.get_lease(lease_id), "lease", lease_id)
            self._auth(principal, s.Permission.READ, lease.org_id, lease.project_id)
            return lease
