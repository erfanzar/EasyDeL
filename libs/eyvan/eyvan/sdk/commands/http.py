# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Click-facing adapter over Eyvan's shared synchronous HTTP transport."""

from __future__ import annotations

import json
import typing as tp

import click
import httpx

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object, is_json_value
from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
from eyvan.sdk.client.transport import EyvanUnavailableError, SyncApiTransport
from eyvan.sdk.client.types import HeaderMap, QueryParams

_MUTATING_METHODS = frozenset({"DELETE", "PATCH", "POST", "PUT"})
_IDENTITY_HEADERS = (
    "Authorization",
    "X-Eyvan-Local-Credential",
    "X-Eyvan-Org",
    "X-Eyvan-Project",
    "X-Eyvan-Roles",
    "X-Eyvan-User",
)


class EyvanApiError(click.ClickException):
    """An HTTP API failure with its status available to Click commands."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        super().__init__(f"{status_code}: {detail}")


class EyvanCliUnavailableError(EyvanUnavailableError, click.ClickException):
    """An unreachable control plane carried as both ``EyvanUnavailableError`` and ``ClickException``."""

    def __init__(self, endpoint: ControlPlaneEndpoint, method: str) -> None:
        EyvanUnavailableError.__init__(self, endpoint, method)
        click.ClickException.__init__(self, self.args[0])


def _name_a_version_skew(status_code: int, detail: object) -> str | None:
    if status_code != 422 or not isinstance(detail, list):
        return None
    unknown = [
        ".".join(str(part) for part in item.get("loc", [])[1:])
        for item in detail
        if isinstance(item, dict) and item.get("type") == "extra_forbidden"
    ]
    if not unknown:
        return None
    fields = ", ".join(name for name in unknown if name) or "a field"
    return (
        f"the control plane does not know {fields}, which this client sends. That is a version "
        "skew rather than a bad request: the plane is older than this CLI. Upgrade it -- "
        "`eyvan runtime deploy --yes` for a local plane, or redeploy the head's wheel -- "
        "or use a client matching the plane"
    )


class EyvanClient:
    """JSON CLI adapter that delegates HTTP behavior to ``SyncApiTransport``."""

    def __init__(self, base_url: str, *, headers: HeaderMap):
        endpoint = ControlPlaneEndpoint.parse(base_url)
        self._transport = SyncApiTransport(endpoint, headers=headers, trust_env=not endpoint.is_loopback)

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text
        if is_json_object(payload) and (api_detail := payload.get("detail")) is not None:
            return _name_a_version_skew(response.status_code, api_detail) or str(api_detail)
        return response.text

    @staticmethod
    def _json(response: httpx.Response) -> JsonValue:
        if response.status_code == httpx.codes.NO_CONTENT:
            return None
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            excerpt = " ".join(response.text.split())[:200]
            raise EyvanApiError(
                response.status_code, f"control plane returned a non-JSON response body: {excerpt!r}"
            ) from exc
        if not is_json_value(payload):
            raise EyvanApiError(response.status_code, "control plane returned a non-JSON response value")
        return payload

    def _response(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        json: JsonObject | None = None,
        headers: HeaderMap | None = None,
        content: bytes | None = None,
    ) -> httpx.Response:
        req_headers = dict(headers or {})
        idempotency_key = req_headers.pop("Idempotency-Key", None)
        try:
            if method.upper() in _MUTATING_METHODS:
                return self._transport.mutate(
                    method,
                    path,
                    idempotency_key=idempotency_key,
                    params=params,
                    json=json,
                    content=content,
                    headers=req_headers,
                )
            return self._transport.request_checked(method, path, params=params, json=json, headers=req_headers)
        except httpx.HTTPStatusError as exc:
            raise EyvanApiError(exc.response.status_code, self._error_detail(exc.response)) from exc
        except EyvanUnavailableError as exc:
            raise EyvanCliUnavailableError(exc.endpoint, exc.method) from exc

    def request(self, method: str, path: str, **kwargs: tp.Any) -> JsonValue:
        return self._json(self._response(method, path, **kwargs))

    def replace_identity_headers(self, headers: HeaderMap) -> None:
        for name in _IDENTITY_HEADERS:
            self._transport.client.headers.pop(name, None)
        self._transport.client.headers.update(headers)

    def request_text(self, method: str, path: str, **kwargs: tp.Any) -> str:
        return self._response(method, path, **kwargs).text

    def request_bytes(self, method: str, path: str, **kwargs: tp.Any) -> tuple[bytes, str]:
        response = self._response(method, path, **kwargs)
        return response.content, response.headers.get("content-type", "").split(";", 1)[0].strip().lower()

    def stream_lines(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        headers: HeaderMap | None = None,
        json: JsonObject | None = None,
    ) -> tp.Iterator[str]:
        try:
            with self._transport.client.stream(
                method, path, params=dict(params or {}), headers=dict(headers or {}), json=json, timeout=None
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise EyvanApiError(response.status_code, self._error_detail(response))
                yield from response.iter_lines()
        except httpx.HTTPError as exc:
            raise click.ClickException(f"event stream failed: {exc}") from exc


__all__ = ("EyvanApiError", "EyvanCliUnavailableError", "EyvanClient")
