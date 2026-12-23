# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Delivering committed audit events to registered webhook subscriptions."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import typing as tp
from contextvars import ContextVar
from datetime import datetime

import httpx

from eyvan._internal.json_types import JsonObject
from eyvan.records import AuditEvent, Principal, WebhookRecord, WorkloadWatchRecord, utcnow
from eyvan.server.controller._support import _system_principal, logger, run_bounded
from eyvan.server.service import webhooks as _wh

_DELIVERY_BATCH = 50
_FAILURE_LIMIT = 10
_DELIVERY_TIMEOUT_S = 10.0


def _delivery_budget(expires_at: datetime | None) -> float:
    if expires_at is None:
        return _DELIVERY_TIMEOUT_S
    remaining = (expires_at - utcnow()).total_seconds()
    if remaining <= 0:
        raise TimeoutError
    return min(_DELIVERY_TIMEOUT_S, remaining)


# HTTPX logs the entire request URL at INFO; HTTP/1.1 traces can also include
# receiver headers and exception text. Suppress only this task's outbound traffic.
_sending_webhook = ContextVar("sending_webhook", default=False)


def _outside_webhook(record: logging.LogRecord) -> bool:
    return not _sending_webhook.get()


for _name in ("httpx", "httpcore.connection", "httpcore.http11"):
    logging.getLogger(_name).addFilter(_outside_webhook)


def delivery_body(webhook: WebhookRecord, events: tp.Sequence[AuditEvent]) -> JsonObject:
    return {
        "webhook_id": webhook.id,
        "org_id": webhook.org_id,
        "project_id": webhook.project_id,
        "delivered_at": utcnow().isoformat(),
        "events": [e.model_dump(mode="json") for e in events],
    }


class _StatusOnlyTransport(httpx.AsyncHTTPTransport):
    """Close the wire stream at the headers, before HTTPX can buffer or decode a body."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await super().handle_async_request(request)
        await response.aclose()
        return httpx.Response(response.status_code)


class _ControllerWebhookDelivery:
    """Deliver committed audit events to each project's webhook subscriptions."""

    async def deliver_webhooks_once(self) -> int:
        async with self.repository.transaction() as tx:
            webhooks = [item for item in await tx.list_webhooks() if item.enabled and item.watch_subject is None]
        if not webhooks:
            return 0

        async def _try_one(webhook: WebhookRecord) -> int:
            try:
                return int(await self._deliver_one(webhook))
            except Exception:
                logger.warning("webhook %s delivery failed unexpectedly", webhook.id)
                return 0

        return sum(await run_bounded(webhooks, _try_one, concurrency=max(1, self.settings.service_health_concurrency)))

    async def test_webhook(self, principal: Principal, webhook_id: str) -> str | None:
        """Send one signed test body now and return why it failed, or None.

        It carries no events and repeats the delivered sequence, so a receiver that tracks
        sequences skips nothing. The cursor and the failure count stay as they are.
        """
        webhook = await self.service.webhook_for_test(principal, webhook_id)
        body = json.dumps({**delivery_body(webhook, ()), "test": True}, separators=(",", ":")).encode()
        try:
            return await self._send_signed(webhook, body, webhook.delivered_sequence)
        except Exception:
            # Transport diagnostics can carry the receiver URL or its credentials.
            return "UnexpectedSendError"

    async def deliver_watch_alerts_once(self) -> int:
        """Only opted-in watches are due. The subscriber's inbox remains independent of delivery."""
        async with self.repository.transaction() as tx:
            due = await tx.list_due_watch_deliveries(now=utcnow(), limit=_DELIVERY_BATCH)
        if not due:
            return 0
        principal = _system_principal()

        async def send(watch: WorkloadWatchRecord) -> int:
            try:
                claim = await self.service.claim_watch_delivery(principal, watch.id)
                if claim is None:
                    return 0
                try:
                    body = json.dumps(
                        {
                            "watch_id": claim.watch_id,
                            "workload_id": claim.workload_id,
                            "destination_id": claim.receiver.id,
                            "alerts": claim.alerts,
                        },
                        separators=(",", ":"),
                    ).encode()
                    detail = await self._send_signed(claim.receiver, body, claim.sequence, expires_at=claim.expires_at)
                    success = detail is None
                except Exception:
                    # Ordinary send errors spend the same budget as a refusal. Cancellation propagates.
                    success = False
                return int(await self.service.finish_watch_delivery(principal, claim, success=success))
            except Exception:
                # The claim times out even on process loss. Never log the URL, payload or exception text.
                logger.warning("watch delivery failed unexpectedly")
                return 0

        return sum(await run_bounded(due, send, concurrency=max(1, self.settings.service_health_concurrency)))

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
            await self._advance(webhook, highest, delivered=False)
            return False

        try:
            body = json.dumps(delivery_body(webhook, wanted), separators=(",", ":")).encode()
            detail = await self._send_signed(webhook, body, highest)
        except Exception:
            # Never persist arbitrary transport diagnostics or charge repository errors to the receiver.
            detail = "UnexpectedSendError"
        if detail is not None:
            await self._record_failure(webhook, detail)
            return False
        await self._advance(webhook, highest, delivered=True)
        return True

    async def _send_signed(
        self, webhook: WebhookRecord, body: bytes, highest: int, *, expires_at: datetime | None = None
    ) -> str | None:
        token = _sending_webhook.set(True)
        try:
            # HTTPX timeouts are per operation, not a deadline for DNS plus the entire POST.
            async with asyncio.timeout(_delivery_budget(expires_at)):
                status = await self._post_signed(webhook, body, highest, expires_at=expires_at)
            return None if 200 <= status < 300 else f"HTTPStatusError: HTTP {status}"
        except (TimeoutError, httpx.TimeoutException):
            return "TimeoutError"
        except httpx.ConnectError:
            return "ConnectError"
        except (_wh.WebhookTargetRefused, httpx.InvalidURL):
            return "WebhookTargetRefused"
        except httpx.HTTPError:
            return "HTTPError"
        finally:
            _sending_webhook.reset(token)

    async def _post_signed(
        self, webhook: WebhookRecord, body: bytes, highest: int, *, expires_at: datetime | None = None
    ) -> int:
        target = httpx.URL(webhook.url)
        allow_priv = self.settings.webhook_allow_private_targets
        resolved = [] if allow_priv else await asyncio.to_thread(_wh.resolve_target_addresses, str(target))
        _wh.validate_target(str(target), allow_private=allow_priv, resolve=lambda _host: resolved)
        headers = {
            "Content-Type": "application/json",
            _wh.SIGNATURE_HEADER: _wh.sign(webhook.secret, body),
            _wh.SEQUENCE_HEADER: str(highest),
        }
        extensions: dict[str, str] = {}
        if resolved:
            # Use the same ASCII (IDNA) name for DNS, virtual hosting and certificate verification.
            headers["Host"] = target.netloc.decode("ascii")
            if target.scheme == "https":
                extensions["sni_hostname"] = target.raw_host.decode("ascii")
            target = target.copy_with(host=str(resolved[0]))
        elif not allow_priv:
            try:
                ipaddress.ip_address(target.host)
            except ValueError:
                raise _wh.WebhookTargetRefused("webhook hostname did not resolve to an address") from None
        async with httpx.AsyncClient(
            timeout=_DELIVERY_TIMEOUT_S,
            follow_redirects=False,
            trust_env=False,
            transport=_StatusOnlyTransport(trust_env=False),
        ) as client:
            # Recheck wall time after DNS without extending the outer monotonic deadline.
            async with asyncio.timeout(_delivery_budget(expires_at) if expires_at is not None else None):
                resp = await client.post(str(target), content=body, headers=headers, extensions=extensions)
            return resp.status_code

    async def _update_webhook(
        self, webhook_id: str, build_update: tp.Callable[[WebhookRecord], dict[str, tp.Any]]
    ) -> None:
        async with self.repository.transaction() as tx:
            if (cur := await tx.get_webhook(webhook_id)) is not None:
                await tx.put_webhook(cur.model_copy(update={**build_update(cur), "updated_at": utcnow()}))

    async def _advance(self, webhook: WebhookRecord, sequence: int, *, delivered: bool) -> None:
        await self._update_webhook(
            webhook.id,
            lambda cur: {
                "delivered_sequence": max(cur.delivered_sequence, sequence),
                "consecutive_failures": 0 if delivered else cur.consecutive_failures,
            },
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
