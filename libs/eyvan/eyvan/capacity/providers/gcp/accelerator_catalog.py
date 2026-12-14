# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fast parallel Cloud TPU accelerator-type listing over HTTPS using gcloud credentials."""

from __future__ import annotations

import subprocess
import threading
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from eyvan.capacity.providers._common import AUTH_FAILURES, BearerTokenMixin, run_gcloud_subprocess

DEFAULT_CONCURRENCY = 48
REQUEST_TIMEOUT_S = 20.0
PAGE_SIZE = 500
_ENDPOINT = "https://tpu.googleapis.com/v2/projects/{project}/locations/{zone}/acceleratorTypes"


class AcceleratorCatalogError(RuntimeError):
    """The accelerator catalogue could not be read over the API."""


def gcloud_access_token(timeout_s: float = 30.0, *, account: str | None = None) -> str:
    """Mint a bearer token from whatever credentials gcloud already holds."""

    try:
        result = run_gcloud_subprocess(("auth", "print-access-token"), timeout_s=timeout_s, account=account)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AcceleratorCatalogError(f"could not run gcloud to mint a token: {exc}") from exc
    token = (result.stdout or "").strip()
    if result.returncode != 0 or not token:
        detail = (result.stderr or "").strip()[:200]
        raise AcceleratorCatalogError(f"gcloud could not mint an access token: {detail or result.returncode}")
    return token


@dataclass
class ApiAcceleratorCatalog(BearerTokenMixin):
    """Read each zone's accelerator types over the Cloud TPU REST API."""

    token_source: tp.Callable[[], str] = gcloud_access_token
    concurrency: int = DEFAULT_CONCURRENCY
    _token: str | None = field(default=None, init=False, repr=False)
    _token_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.concurrency, bool) or not isinstance(self.concurrency, int) or self.concurrency < 1:
            raise ValueError("concurrency must be a positive integer")

    def types_for_zones(self, project: str, zones: tp.Sequence[str]) -> dict[str, tuple[str, ...]]:
        """Return each zone's accelerator types, omitting zones that could not be read."""

        if not zones:
            return {}
        import httpx

        token = self._current_token()
        limits = httpx.Limits(max_connections=self.concurrency, max_keepalive_connections=self.concurrency)

        def read(client: httpx.Client, zone: str, tok: str) -> tuple[str, tuple[str, ...] | None]:
            found: list[str] = []
            page: str | None = None
            url = _ENDPOINT.format(project=project, zone=zone)
            try:
                while True:
                    params: dict[str, object] = {"pageSize": PAGE_SIZE}
                    if page:
                        params["pageToken"] = page
                    response, tok = self._get_with_auth_retry(client, url, params=params, token=tok)
                    if response.status_code != 200:
                        return zone, None
                    payload = response.json()
                    for item in payload.get("acceleratorTypes", []) or []:
                        name = item.get("type") if isinstance(item, dict) else None
                        if isinstance(name, str) and name:
                            found.append(name.lower())
                    page = payload.get("nextPageToken")
                    if not page:
                        break
            except (httpx.HTTPError, ValueError):
                return zone, None
            return zone, tuple(sorted(set(found)))

        results: dict[str, tuple[str, ...]] = {}
        with (
            httpx.Client(timeout=REQUEST_TIMEOUT_S, limits=limits, trust_env=False) as client,
            ThreadPoolExecutor(max_workers=min(self.concurrency, len(zones))) as pool,
        ):
            for zone, types in pool.map(lambda z: read(client, z, token), zones):
                if types is not None:
                    results[zone] = types
        if not results:
            raise AcceleratorCatalogError(
                f"no zone of {project!r} could be read over the Cloud TPU API; falling back to gcloud"
            )
        return results


__all__ = (
    "AUTH_FAILURES",
    "DEFAULT_CONCURRENCY",
    "PAGE_SIZE",
    "REQUEST_TIMEOUT_S",
    "AcceleratorCatalogError",
    "ApiAcceleratorCatalog",
    "gcloud_access_token",
)
