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
from eyvan.server.service.webhooks import (
    SEQUENCE_HEADER,
    SIGNATURE_HEADER,
    WebhookTargetRefused,
    matches,
    resolve_target_addresses,
    sign,
    validate_target,
)

_DELIVERY_BATCH = 50
_FAILURE_LIMIT = 10
_DELIVERY_TIMEOUT_S = 10.0


def delivery_body(webhook: WebhookRecord, events: tp.Sequence[AuditEvent]) -> JsonObject:
    return {
        "webhook_id": webhook.id,
        "org_id": webhook.org_id,
        "project_id": webhook.project_id,
        "delivered_at": utcnow().isoformat(),
        "events": [event.model_dump(mode="json") for event in events],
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
            except Exception as error:
                logger.warning("webhook %s delivery failed unexpectedly (%s)", webhook.id, type(error).__name__)
                return 0

        counts = await run_bounded(webhooks, _try_one, concurrency=max(1, self.settings.service_health_concurrency))
        return sum(counts)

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

        highest = max(event.sequence for event in events)
        wanted = [
            event for event in events if matches(event.entity_type, event.action, webhook.entity_types, webhook.actions)
        ]
        if not wanted:
            await self._advance(webhook, highest)
            return False

        body = json.dumps(delivery_body(webhook, wanted), separators=(",", ":")).encode()
        try:
            allow_private = self.settings.webhook_allow_private_targets
            resolved = () if allow_private else resolve_target_addresses(webhook.url)
            target = httpx.URL(webhook.url)
            headers = {
                "Content-Type": "application/json",
                SIGNATURE_HEADER: sign(webhook.secret, body),
                SEQUENCE_HEADER: str(highest),
            }
            extensions: dict[str, str] = {}
            if resolved:
                validate_target(webhook.url, allow_private=allow_private, resolve=lambda _host: resolved)
                headers["Host"] = _host_header(target)
                if target.scheme == "https":
                    extensions["sni_hostname"] = target.host
                target = target.copy_with(host=str(resolved[0]))
            elif allow_private:
                validate_target(webhook.url, allow_private=True)
            else:
                try:
                    ipaddress.ip_address(target.host)
                except ValueError:
                    raise WebhookTargetRefused("webhook hostname did not resolve to an address") from None
                validate_target(webhook.url, allow_private=False)
            async with httpx.AsyncClient(timeout=_DELIVERY_TIMEOUT_S, follow_redirects=False) as client:
                response = await client.post(str(target), content=body, headers=headers, extensions=extensions)
            response.raise_for_status()
        except (httpx.HTTPError, WebhookTargetRefused) as error:
            detail = type(error).__name__
            if isinstance(error, httpx.HTTPStatusError):
                detail += f": HTTP {error.response.status_code}"
            await self._record_failure(webhook, detail)
            return False

        await self._advance(webhook, highest)
        return True

    async def _advance(self, webhook: WebhookRecord, sequence: int) -> None:
        async with self.repository.transaction() as tx:
            current = await tx.get_webhook(webhook.id)
            if current is None:
                return
            await tx.put_webhook(
                current.model_copy(
                    update={
                        "delivered_sequence": max(current.delivered_sequence, sequence),
                        "consecutive_failures": 0,
                        "updated_at": utcnow(),
                    }
                )
            )

    async def _record_failure(self, webhook: WebhookRecord, detail: str) -> None:
        async with self.repository.transaction() as tx:
            current = await tx.get_webhook(webhook.id)
            if current is None:
                return
            failures = current.consecutive_failures + 1
            disabled = failures >= _FAILURE_LIMIT
            await tx.put_webhook(
                current.model_copy(
                    update={
                        "consecutive_failures": failures,
                        "enabled": not disabled,
                        "disabled_reason": (
                            f"disabled after {failures} consecutive failures; last: {detail}"[:512] if disabled else None
                        ),
                        "updated_at": utcnow(),
                    }
                )
            )
        logger.warning("webhook %s delivery failed (%d consecutive): %s", webhook.id, failures, detail)
