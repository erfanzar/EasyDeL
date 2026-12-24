# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Webhook target SSRF validation, DNS pinning, HMAC signing, and event matching."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import socket
import typing as tp
from urllib.parse import urlparse

SIGNATURE_HEADER = "X-Eyvan-Signature"
SEQUENCE_HEADER = "X-Eyvan-Sequence"
TEST_REQUESTED = "webhook.test_requested"
_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class WebhookTargetRefused(ValueError):
    """Raised when a subscription names an address the plane must not fetch."""


def sign(secret: str, body: bytes) -> str:
    """Return the ``sha256=<hex>`` HMAC signature for a delivery body."""

    return f"sha256={hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()}"


def _resolved_addresses(host: str) -> list[_IPAddress]:
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return []
    addresses: list[_IPAddress] = []
    for info in infos:
        try:
            addresses.append(ipaddress.ip_address(info[4][0]))
        except ValueError:  # pragma: no cover
            continue
    return addresses


def validate_target(
    url: str,
    *,
    allow_private: bool = False,
    resolve: tp.Callable[[str], list[_IPAddress]] | None = None,
) -> None:
    """Reject non-HTTP(S) URLs or hosts resolving to private/loopback/link-local/reserved IPs."""

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise WebhookTargetRefused(f"webhook URL must be http or https, not {parsed.scheme or 'a missing scheme'}")
    if not parsed.hostname:
        raise WebhookTargetRefused("webhook URL must name a host")
    if allow_private:
        return
    try:
        addresses: list[_IPAddress] = [ipaddress.ip_address(parsed.hostname)]
    except ValueError:
        addresses = (resolve or _resolved_addresses)(parsed.hostname)
    for address in addresses:
        if address.is_loopback or address.is_private or address.is_link_local or address.is_reserved:
            raise WebhookTargetRefused(
                f"webhook URL resolves to {address}, which is on this plane's own network rather than "
                "the receiver's; a subscription is a request the control plane makes, so an internal "
                "address makes it a way to reach what the submitter cannot"
            )


def resolve_target_addresses(
    url: str,
    *,
    resolve: tp.Callable[[str], list[_IPAddress]] | None = None,
) -> list[_IPAddress]:
    """Resolve hostname targets to concrete IPs for pinned delivery (empty for literals/failures)."""

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return []
    try:
        ipaddress.ip_address(parsed.hostname)
    except ValueError:
        return (resolve or _resolved_addresses)(parsed.hostname)
    return []


def matches(
    event_entity_type: str,
    event_action: str,
    entity_types: tp.Sequence[str],
    actions: tp.Sequence[str],
) -> bool:
    """Return whether an audit event matches a subscription's optional filters."""

    # The diagnostic POST is sent directly. Its audit record must not trigger another delivery.
    if event_action == TEST_REQUESTED:
        return False
    return (not entity_types or event_entity_type in entity_types) and (not actions or event_action in actions)


__all__ = (
    "SEQUENCE_HEADER",
    "SIGNATURE_HEADER",
    "TEST_REQUESTED",
    "WebhookTargetRefused",
    "matches",
    "resolve_target_addresses",
    "sign",
    "validate_target",
)
