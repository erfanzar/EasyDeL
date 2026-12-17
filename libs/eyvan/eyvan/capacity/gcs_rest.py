# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Conditional GCS object read/write over the JSON API without spawning gcloud."""

from __future__ import annotations

import json
import typing as tp
from dataclasses import dataclass, field
from urllib.parse import quote

from eyvan._internal.json_types import JsonObject

REQUEST_TIMEOUT_S = 30.0
_AUTH_FAILURES = frozenset({401, 403})
_OBJECT = "https://storage.googleapis.com/storage/v1/b/{bucket}/o/{object}"
_UPLOAD = "https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o"


def _default_token() -> str:
    from eyvan.capacity.providers.gcp.accelerator_catalog import gcloud_access_token

    return gcloud_access_token()


class GcsRestError(RuntimeError):
    """The object could not be read or written over the GCS JSON API."""


class GcsPreconditionFailed(GcsRestError):
    """The object changed since it was read, so the conditional write was refused."""


def split_uri(uri: str) -> tuple[str, str]:
    """Split ``gs://bucket/path/to/object`` into its bucket and object name."""

    if not uri.startswith("gs://") or uri.endswith("/"):
        raise ValueError("fleet state URI must be a gs:// object path")
    bucket, _, name = uri[len("gs://") :].partition("/")
    if not bucket or not name:
        raise ValueError("fleet state URI must name a bucket and an object")
    return bucket, name


@dataclass
class GcsRestObject:
    """One GCS object, read and conditionally written over the JSON API."""

    uri: str
    token_source: tp.Callable[[], str] = _default_token
    _token: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.bucket, self.name = split_uri(self.uri)

    def _headers(self, *, refresh: bool = False, extra: dict[str, str] | None = None) -> dict[str, str]:
        if refresh or self._token is None:
            from eyvan.capacity.providers.gcp.accelerator_catalog import AcceleratorCatalogError

            try:
                self._token = self.token_source()
            except AcceleratorCatalogError:
                raise GcsRestError("could not mint a GCS access token") from None
        headers = {"Authorization": f"Bearer {self._token}"}
        if extra:
            headers.update(extra)
        return headers

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str],
        extra_headers: dict[str, str] | None = None,
        content: bytes | None = None,
        action: str,
    ) -> tp.Any:
        import httpx

        try:
            with httpx.Client(timeout=REQUEST_TIMEOUT_S, trust_env=False) as client:

                def _send(*, refresh: bool = False) -> tp.Any:
                    headers = self._headers(refresh=refresh, extra=extra_headers)
                    if method == "GET":
                        return client.get(url, params=params, headers=headers)
                    if method == "POST":
                        return client.post(url, params=params, headers=headers, content=content)
                    return client.request(method, url, params=params, headers=headers, content=content)

                response = _send()
                if response.status_code in _AUTH_FAILURES:
                    response = _send(refresh=True)
                return response
        except httpx.HTTPError as exc:
            raise GcsRestError(f"could not {action} {self.uri}: {exc}") from exc

    def read(self) -> tuple[JsonObject | None, int]:
        """Return ``(parsed_body, generation)`` or ``(None, 0)`` when absent."""

        url = _OBJECT.format(bucket=self.bucket, object=quote(self.name, safe=""))
        response = self._request("GET", url, params={"alt": "media"}, action="read")
        if response.status_code == 404:
            return None, 0
        if response.status_code != 200:
            raise GcsRestError(f"reading {self.uri} answered {response.status_code}")
        generation = response.headers.get("x-goog-generation")
        if generation is None or not generation.isdigit():
            raise GcsRestError(f"{self.uri} was read without a generation header")
        try:
            body = response.json()
        except ValueError as exc:
            raise GcsRestError(f"{self.uri} is not valid JSON") from exc
        if not isinstance(body, dict):
            raise GcsRestError(f"{self.uri} is not a JSON object")
        return tp.cast("JsonObject", body), int(generation)

    def write(self, document: JsonObject, generation: int) -> None:
        """Replace the object only while it is still at ``generation``."""

        payload = json.dumps(document, indent=2, sort_keys=True).encode()
        response = self._request(
            "POST",
            _UPLOAD.format(bucket=self.bucket),
            params={"uploadType": "media", "name": self.name, "ifGenerationMatch": str(generation)},
            extra_headers={"Content-Type": "application/json"},
            content=payload,
            action="write",
        )
        if response.status_code == 412:
            raise GcsPreconditionFailed(f"{self.uri} changed since it was read at generation {generation}")
        if response.status_code not in {200, 201}:
            raise GcsRestError(f"writing {self.uri} answered {response.status_code}")


__all__ = ("REQUEST_TIMEOUT_S", "GcsPreconditionFailed", "GcsRestError", "GcsRestObject", "split_uri")
