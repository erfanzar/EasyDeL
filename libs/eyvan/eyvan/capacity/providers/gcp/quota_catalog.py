# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read a project's Cloud Quotas limits over HTTPS without spawning gcloud."""

from __future__ import annotations

import threading
import typing as tp
from dataclasses import dataclass, field

from eyvan.capacity.providers._common import BearerTokenMixin
from eyvan.capacity.providers.gcp.accelerator_catalog import AcceleratorCatalogError, gcloud_access_token

REQUEST_TIMEOUT_S = 30.0
PAGE_SIZE = 500
_ENDPOINT = "https://cloudquotas.googleapis.com/v1/projects/{project}/locations/global/services/{service}/quotaInfos"


class QuotaCatalogError(RuntimeError):
    """The quota limits could not be read over the Cloud Quotas API."""


@dataclass
class ApiQuotaCatalog(BearerTokenMixin):
    """Read one project's quota limits over the Cloud Quotas REST API."""

    service: str
    token_source: tp.Callable[[], str] = gcloud_access_token
    _token: str | None = field(default=None, init=False, repr=False)
    _token_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def limits(self, project: str) -> list[dict[str, object]]:
        """Return raw quota entries matching the gcloud schema."""

        import httpx

        entries: list[dict[str, object]] = []
        page: str | None = None
        url = _ENDPOINT.format(project=project, service=self.service)
        try:
            token = self._current_token()
            with httpx.Client(timeout=REQUEST_TIMEOUT_S, trust_env=False) as client:
                while True:
                    params: dict[str, object] = {"pageSize": PAGE_SIZE}
                    if page:
                        params["pageToken"] = page
                    response, token = self._get_with_auth_retry(client, url, params=params, token=token)
                    if response.status_code != 200:
                        raise QuotaCatalogError(
                            f"Cloud Quotas API answered {response.status_code} for {project!r}; falling back to gcloud"
                        )
                    payload = response.json()
                    entries.extend(item for item in payload.get("quotaInfos", []) or [] if isinstance(item, dict))
                    page = payload.get("nextPageToken")
                    if not page:
                        break
        except (httpx.HTTPError, ValueError) as exc:
            raise QuotaCatalogError(f"could not read quotas for {project!r}: {exc}") from exc
        except AcceleratorCatalogError as exc:
            raise QuotaCatalogError(str(exc)) from exc
        return entries


__all__ = ("PAGE_SIZE", "REQUEST_TIMEOUT_S", "ApiQuotaCatalog", "QuotaCatalogError")
