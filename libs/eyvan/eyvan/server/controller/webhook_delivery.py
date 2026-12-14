# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Delivering committed audit events to registered webhook subscriptions."""

from __future__ import annotations

import ipaddress
import json
import typing as tp

import httpx

from eyvan._internal.json_types import JsonObject
from eyvan.records import AuditEvent, WebhookRecord, utcnow
from eyvan.server.controller._support import logger, run_bounded
from eyvan.server.service import webhooks as _wh

_DELIVERY_BATCH = 50
_FAILURE_LIMIT = 10
_DELIVERY_TIMEOUT_S = 10.0


def delivery_body(webhook: WebhookRecord, events: tp.Sequence[AuditEvent]) -> JsonObject:
    return {
        "webhook_id": webhook.id,
        "org_id": webhook.org_id,
        "project_id": webhook.project_id,
        "delivered_at": utcnow().isoformat(),
        "events": [e.model_dump(mode="json") for e in events],
    }


def _host_header(url: httpx.URL) -> str:
    host = f"[{url.host}]" if ":" in url.host else url.host
    return host if url.port is None else f"{host}:{url.port}"


class _ControllerWebhookDelivery:
    """Deliver committed audit events to each project's webhook subscriptions."""

    async def deliver_webhooks_once(self) -> int:
        async with self.repository.transaction() as tx:
            webhooks = [item for item in await tx.list_webhooks() if item.enabled]
        if not webhooks:
            return 0

        async def _try_one(webhook: WebhookRecord) -> int:
            try:
                return int(await self._deliver_one(webhook))
            except Exception as err:
                logger.warning("webhook %s delivery failed unexpectedly (%s)", webhook.id, type(err).__name__)
                return 0

        return sum(await run_bounded(webhooks, _try_one, concurrency=max(1, self.settings.service_health_concurrency)))

    async def _deliver_one(self, webhook: WebhookRecord) -> bool:
        async with self.repository.transaction() as tx:
            events = await tx.list_events(
                org_id=webhook.org_id,
                project_id=webhook.project_id,
                after_sequence=webhook.delivered_sequence,
                limit=_DELIVERY_BATCH,
            )
        if not events:
            return False
        highest = max(e.sequence for e in events)
        wanted = [e for e in events if _wh.matches(e.entity_type, e.action, webhook.entity_types, webhook.actions)]
        if not wanted:
            await self._advance(webhook, highest)
            return False

        body = json.dumps(delivery_body(webhook, wanted), separators=(",", ":")).encode()
        try:
            allow_priv = self.settings.webhook_allow_private_targets
            resolved = () if allow_priv else _wh.resolve_target_addresses(webhook.url)
            target = httpx.URL(webhook.url)
            headers = {
                "Content-Type": "application/json",
                _wh.SIGNATURE_HEADER: _wh.sign(webhook.secret, body),
                _wh.SEQUENCE_HEADER: str(highest),
            }
            extensions: dict[str, str] = {}
            if resolved:
                _wh.validate_target(webhook.url, allow_private=allow_priv, resolve=lambda _host: resolved)
                headers["Host"] = _host_header(target)
                if target.scheme == "https":
                    extensions["sni_hostname"] = target.host
                target = target.copy_with(host=str(resolved[0]))
            elif allow_priv:
                _wh.validate_target(webhook.url, allow_private=True)
            else:
                try:
                    ipaddress.ip_address(target.host)
                except ValueError:
                    raise _wh.WebhookTargetRefused("webhook hostname did not resolve to an address") from None
                _wh.validate_target(webhook.url, allow_private=False)
            async with httpx.AsyncClient(timeout=_DELIVERY_TIMEOUT_S, follow_redirects=False) as client:
                resp = await client.post(str(target), content=body, headers=headers, extensions=extensions)
            resp.raise_for_status()
        except (httpx.HTTPError, _wh.WebhookTargetRefused) as err:
            detail = (
                f"{type(err).__name__}: HTTP {err.response.status_code}"
                if isinstance(err, httpx.HTTPStatusError)
                else type(err).__name__
            )
            await self._record_failure(webhook, detail)
            return False

        await self._advance(webhook, highest)
        return True

    async def _update_webhook(
        self, webhook_id: str, build_update: tp.Callable[[WebhookRecord], dict[str, tp.Any]]
    ) -> None:
        async with self.repository.transaction() as tx:
            if (cur := await tx.get_webhook(webhook_id)) is not None:
                await tx.put_webhook(cur.model_copy(update={**build_update(cur), "updated_at": utcnow()}))

    async def _advance(self, webhook: WebhookRecord, sequence: int) -> None:
        await self._update_webhook(
            webhook.id,
            lambda cur: {"delivered_sequence": max(cur.delivered_sequence, sequence), "consecutive_failures": 0},
        )

    async def _record_failure(self, webhook: WebhookRecord, detail: str) -> None:
        failures = 0

        def _upd(cur: WebhookRecord) -> dict[str, tp.Any]:
            nonlocal failures
            failures = cur.consecutive_failures + 1
            disabled = failures >= _FAILURE_LIMIT
            return {
                "consecutive_failures": failures,
                "enabled": not disabled,
                "disabled_reason": f"disabled after {failures} consecutive failures; last: {detail}"[:512]
                if disabled
                else None,
            }

        await self._update_webhook(webhook.id, _upd)
        logger.warning("webhook %s delivery failed (%d consecutive): %s", webhook.id, failures, detail)
