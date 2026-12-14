# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Workload principal resolution via provider metadata (identity only, never credentials)."""

from __future__ import annotations

import http.client
import re
import typing as tp
import urllib.error
import urllib.request
from dataclasses import dataclass

from eyvan._internal.compat import StrEnum

GCP_METADATA_IDENTITY_URL: tp.Final = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email"
)
METADATA_FLAVOR_HEADER: tp.Final = "Metadata-Flavor"
METADATA_FLAVOR_GOOGLE: tp.Final = "Google"
_MAX_IDENTITY_BYTES: tp.Final = 4096
_PRINCIPAL = re.compile(r"[A-Za-z0-9._%+-]{1,128}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,8}\Z")


class WorkloadIdentitySource(StrEnum):
    DISABLED = "disabled"
    METADATA = "metadata"
    ABSENT = "absent"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class WorkloadIdentity:
    source: WorkloadIdentitySource
    principal: str = ""
    detail: str = ""

    @property
    def is_proven(self) -> bool:
        return self.source is WorkloadIdentitySource.METADATA

    def describe(self) -> str:
        if self.source is WorkloadIdentitySource.METADATA:
            return f"provider metadata identity: {self.principal}"
        return f"provider metadata identity unavailable ({self.source}): {self.detail}"


class MetadataResponse(tp.NamedTuple):
    status: int
    flavor: str
    body: str


MetadataFetch: tp.TypeAlias = tp.Callable[[str, float], MetadataResponse]


def resolve_workload_identity(
    *, enabled: bool, url: str = GCP_METADATA_IDENTITY_URL, timeout_s: float = 2.0, fetch: MetadataFetch | None = None
) -> WorkloadIdentity:
    """Resolve the host workload principal via provider metadata without touching tokens."""
    src = WorkloadIdentitySource
    if not enabled:
        return WorkloadIdentity(
            src.DISABLED, detail="provider metadata identity is disabled; this host's identity was not probed"
        )
    try:
        resp = (fetch or _fetch)(url, float(timeout_s))
    except Exception:
        return WorkloadIdentity(src.UNKNOWN, detail="the provider metadata service could not be reached")
    if not isinstance(resp, MetadataResponse):
        detail = "the provider metadata transport returned an unusable reply"
    elif resp.flavor != METADATA_FLAVOR_GOOGLE:
        detail = "the reply on the metadata path did not identify itself as the provider metadata service"
    elif resp.status == 404:
        return WorkloadIdentity(
            src.ABSENT, detail="the provider metadata service reports no workload identity for this host"
        )
    elif resp.status != 200:
        detail = f"the provider metadata service answered with HTTP {int(resp.status)}"
    elif isinstance(resp.body, str) and _PRINCIPAL.fullmatch(principal := resp.body.strip()):
        return WorkloadIdentity(src.METADATA, principal=principal)
    else:
        detail = "the provider metadata service returned a value that is not a workload principal"
    return WorkloadIdentity(src.UNKNOWN, detail=detail)


def _fetch(url: str, timeout_s: float) -> MetadataResponse:
    req = urllib.request.Request(url, method="GET", headers={METADATA_FLAVOR_HEADER: METADATA_FLAVOR_GOOGLE})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = resp.read(_MAX_IDENTITY_BYTES)
            flavor = str(resp.headers.get(METADATA_FLAVOR_HEADER, ""))
            return MetadataResponse(int(resp.status), flavor, payload.decode("ascii") if payload.isascii() else "")
    except urllib.error.HTTPError as exc:
        flavor = str(exc.headers.get(METADATA_FLAVOR_HEADER, "")) if exc.headers is not None else ""
        status = int(exc.code)
        exc.close()
        return MetadataResponse(status, flavor, "")
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as exc:
        raise RuntimeError("the provider metadata service could not be reached") from exc
