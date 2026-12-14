# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""AWS Signature Version 4 request signing without external SDK dependencies."""

from __future__ import annotations

import hashlib
import hmac
import typing as tp
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import quote

ALGORITHM = "AWS4-HMAC-SHA256"
EMPTY_PAYLOAD_SHA256 = hashlib.sha256(b"").hexdigest()


@dataclass(frozen=True, slots=True)
class AwsCredentials:
    """Static or temporary AWS credentials used for SigV4 request signing."""

    access_key_id: str
    secret_access_key: str
    session_token: str | None = None


def _sign(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode(), hashlib.sha256).digest()


def signing_key(secret_access_key: str, *, date: str, region: str, service: str) -> bytes:
    """Derive the scoped SigV4 signing key for ``(date, region, service)``."""

    key = _sign(f"AWS4{secret_access_key}".encode(), date)
    for part in (region, service, "aws4_request"):
        key = _sign(key, part)
    return key


def canonical_query(params: tp.Mapping[str, str]) -> str:
    """Return the sorted, percent-encoded SigV4 canonical query string."""

    return "&".join(f"{quote(key, safe='-_.~')}={quote(params[key], safe='-_.~')}" for key in sorted(params))


def canonical_request(
    *,
    method: str,
    path: str,
    query: str,
    headers: tp.Mapping[str, str],
    payload_sha256: str,
) -> tuple[str, str]:
    """Return ``(canonical_request_text, signed_header_names)``."""

    ordered = sorted((name.lower(), " ".join(value.split())) for name, value in headers.items())
    signed = ";".join(name for name, _ in ordered)
    canonical_headers = "".join(f"{name}:{value}\n" for name, value in ordered)
    request = "\n".join((method.upper(), path or "/", query, canonical_headers, signed, payload_sha256))
    return request, signed


def authorization_header(
    credentials: AwsCredentials,
    *,
    method: str,
    path: str,
    params: tp.Mapping[str, str],
    headers: tp.Mapping[str, str],
    region: str,
    service: str,
    moment: datetime,
    payload_sha256: str = EMPTY_PAYLOAD_SHA256,
) -> dict[str, str]:
    """Return request headers signed with AWS SigV4."""

    stamp = moment.strftime("%Y%m%dT%H%M%SZ")
    date = moment.strftime("%Y%m%d")
    signed_headers = {**headers, "x-amz-date": stamp}
    if credentials.session_token:
        signed_headers["x-amz-security-token"] = credentials.session_token
    request, signed = canonical_request(
        method=method,
        path=path,
        query=canonical_query(params),
        headers=signed_headers,
        payload_sha256=payload_sha256,
    )
    scope = f"{date}/{region}/{service}/aws4_request"
    to_sign = "\n".join((ALGORITHM, stamp, scope, hashlib.sha256(request.encode()).hexdigest()))
    signature = hmac.new(
        signing_key(credentials.secret_access_key, date=date, region=region, service=service),
        to_sign.encode(),
        hashlib.sha256,
    ).hexdigest()
    return {
        **signed_headers,
        "Authorization": (
            f"{ALGORITHM} Credential={credentials.access_key_id}/{scope}, SignedHeaders={signed}, Signature={signature}"
        ),
    }


__all__ = (
    "ALGORITHM",
    "EMPTY_PAYLOAD_SHA256",
    "AwsCredentials",
    "authorization_header",
    "canonical_query",
    "canonical_request",
    "signing_key",
)
