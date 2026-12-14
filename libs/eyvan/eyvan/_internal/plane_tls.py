# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Trust for HTTPS connections to an Eyvan control plane with its own CA."""

from __future__ import annotations

import base64
import binascii
import os
import re
import ssl
import typing as tp
from pathlib import Path

CONTROL_PLANE_CA_FILE_ENV = "EYVAN_CONTROL_PLANE_CA_FILE"
CONTROL_PLANE_CA_B64_ENV = "EYVAN_CONTROL_PLANE_CA_B64"
HEAD_CONTROL_PLANE_CA_PATH = Path("/etc/eyvan/control-plane-ca.pem")
_CERTIFICATE_BLOCK = re.compile(rb"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", re.DOTALL)


class ControlPlaneCAError(ValueError):
    """A configured CA bundle is unsafe to distribute to jobs."""


def control_plane_ssl_context(environment: tp.Mapping[str, str] | None = None) -> ssl.SSLContext | None:
    """Return a verifying context that also trusts the control plane's CA, or ``None``."""

    values = os.environ if environment is None else environment
    cafile = values.get(CONTROL_PLANE_CA_FILE_ENV) or None
    if cafile is None and environment is None and HEAD_CONTROL_PLANE_CA_PATH.is_file():
        cafile = str(HEAD_CONTROL_PLANE_CA_PATH)
    cadata = _decoded_pem(values.get(CONTROL_PLANE_CA_B64_ENV))
    if cafile is None and cadata is None:
        return None
    context = ssl.create_default_context()
    if cafile is not None:
        context.load_verify_locations(cafile=cafile)
    if cadata is not None:
        context.load_verify_locations(cadata=cadata)
    return context


def _certificate_pem(data: bytes) -> str | None:
    blocks = _CERTIFICATE_BLOCK.findall(data)
    if len(blocks) != data.count(b"-----BEGIN CERTIFICATE-----"):
        raise ValueError("incomplete certificate block")
    certificates: list[str] = []
    for raw in blocks:
        block = raw.decode("ascii")
        body = block.removeprefix("-----BEGIN CERTIFICATE-----").removesuffix("-----END CERTIFICATE-----")
        base64.b64decode("".join(body.split()), validate=True)
        try:
            ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cadata=block)
        except ssl.SSLError as exc:
            raise ValueError("not an X.509 certificate") from exc
        certificates.append(block + "\n")
    return "".join(certificates) or None


def _decoded_pem(encoded: str | None) -> str | None:
    if not encoded:
        return None
    try:
        return _certificate_pem(base64.b64decode(encoded, validate=True))
    except (ValueError, binascii.Error):
        return None


def control_plane_urlopen_options(environment: tp.Mapping[str, str] | None = None) -> dict[str, ssl.SSLContext]:
    context = control_plane_ssl_context(environment)
    return {} if context is None else {"context": context}


def control_plane_httpx_options() -> dict[str, ssl.SSLContext]:
    context = control_plane_ssl_context()
    return {} if context is None else {"verify": context}


def control_plane_ca_b64() -> str | None:
    """Return this plane's CA, base64-encoded, for dispatched jobs."""

    configured = os.environ.get(CONTROL_PLANE_CA_FILE_ENV)
    if not configured:
        return None
    try:
        data = Path(configured).read_bytes()
    except OSError:
        return None
    if re.search(rb"-----BEGIN [^-\r\n]*PRIVATE KEY[^-\r\n]*-----", data):
        raise ControlPlaneCAError(
            f"control-plane CA file {configured!r} contains a private key; use a certificate-only file"
        )
    try:
        certificates = _certificate_pem(data)
    except (ValueError, binascii.Error):
        raise ControlPlaneCAError(f"control-plane CA file {configured!r} contains an invalid certificate") from None
    return None if certificates is None else base64.b64encode(certificates.encode("ascii")).decode("ascii")


__all__ = (
    "CONTROL_PLANE_CA_B64_ENV",
    "CONTROL_PLANE_CA_FILE_ENV",
    "HEAD_CONTROL_PLANE_CA_PATH",
    "ControlPlaneCAError",
    "control_plane_ca_b64",
    "control_plane_httpx_options",
    "control_plane_ssl_context",
    "control_plane_urlopen_options",
)
