# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Synchronous and asynchronous HTTP transports for Eyvan API clients."""

from __future__ import annotations

import asyncio
import json
import time
import typing as tp
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

from eyvan._internal.client_version import CLIENT_VERSION_HEADER, client_version
from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan._internal.plane_tls import control_plane_httpx_options
from eyvan.sdk.client.endpoint import DEFAULT_CONTROL_PLANE_URL, ControlPlaneEndpoint
from eyvan.sdk.client.idempotency import IdempotencyKeyFactory
from eyvan.sdk.client.identity import ClientIdentity
from eyvan.sdk.client.retry import RetryPolicy
from eyvan.sdk.client.types import HeaderMap, QueryParams
from eyvan.sdk.team_credentials import plane_trust_httpx_options
from eyvan.server.local.auth import LOCAL_DEVELOPMENT_CREDENTIAL_REQUIRED_DETAIL

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_SAFE_METHODS = frozenset({"GET", "HEAD"})
_READ_DEADLINE: ContextVar[float | None] = ContextVar("eyvan_sdk_read_deadline", default=None)


def _plane_httpx_options(url: str) -> dict[str, tp.Any]:
    return plane_trust_httpx_options(url) or control_plane_httpx_options()


def _local_credential_refusal_diagnosis(url: httpx.URL) -> str:
    """Explain a loopback credential refusal using this machine's local daemon record."""

    from eyvan.server.local.auth import DEFAULT_LOCAL_DEVELOPMENT_CREDENTIAL_PATH
    from eyvan.server.local.daemon import LocalDaemonError, LocalDaemonPaths, LocalDaemonTarget, read_owner_only_record

    endpoint = ControlPlaneEndpoint(str(url.copy_with(path="/", query=None, fragment=None)))
    record: object = None
    try:
        if (target := LocalDaemonTarget.from_endpoint(endpoint)) is not None:
            record = read_owner_only_record(LocalDaemonPaths().record_path(target))
    except (LocalDaemonError, OSError):
        record = None
    credential = DEFAULT_LOCAL_DEVELOPMENT_CREDENTIAL_PATH
    state = "present" if credential.expanduser().exists() else "absent"
    pid = getattr(record, "pid", None)
    tail = (
        [f"This profile's PID record names pid {pid}: stop that process and retry."]
        if pid is not None
        else [
            "This profile has no PID record for that endpoint, so it did not start it;",
            "find that process (its host and port are above) and stop it, then retry.",
        ]
    )
    return "\n".join(
        [
            f"A control plane is listening at {endpoint.url} but refused this machine's local",
            f"development credential ({credential}, {state}). That plane holds a",
            "credential of its own: typically one started under a different HOME -- a stray",
            "test daemon, or a plane from another checkout -- or one started before this",
            "credential was issued.",
            *tail,
        ]
    )


class EyvanHTTPError(httpx.HTTPStatusError):
    """An unsuccessful Eyvan response with its structured API detail preserved."""

    def __init__(self, response: httpx.Response, detail: str) -> None:
        self.status_code = response.status_code
        self.detail = detail
        message = f"Eyvan API returned {response.status_code} {response.reason_phrase}"
        if detail:
            message = f"{message}: {detail}"
        if response.status_code == 422 and "extra_forbidden" in detail:
            message = (
                f"{message}\n\nThis is a version skew: the control plane rejected a field this client sent. "
                "Compare builds with 'eyvan capacity builds', then bring the plane up to this source with "
                "'eyvan runtime deploy'."
            )
        if (
            response.status_code == 401
            and detail == LOCAL_DEVELOPMENT_CREDENTIAL_REQUIRED_DETAIL
            and (response.request.url.host or "") in _LOOPBACK_HOSTS
        ):
            message = f"{message}\n\n{_local_credential_refusal_diagnosis(response.request.url)}"
        super().__init__(message, request=response.request, response=response)


class EyvanUnavailableError(ConnectionError):
    """A request that could not reach the configured Eyvan control plane."""

    idempotency_key: str | None = None

    def __init__(self, endpoint: ControlPlaneEndpoint, method: str) -> None:
        self.endpoint = endpoint
        self.method = method.upper()
        hint = (
            "Start it with 'eyvan-server --log-level info' and keep it running while jobs are active."
            if endpoint.is_loopback
            else "Check the configured control-plane URL and network access."
        )
        super().__init__(f"Eyvan control plane is unavailable at {endpoint.url}. {hint}")


def _response_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip()
    if is_json_object(payload) and "detail" in payload:
        detail = payload["detail"]
        return detail if isinstance(detail, str) else json.dumps(detail, separators=(",", ":"), sort_keys=True)
    return response.text.strip()


def raise_for_status(response: httpx.Response) -> httpx.Response:
    if not response.is_success:
        raise EyvanHTTPError(response, _response_detail(response))
    return response


@contextmanager
def read_deadline(deadline: float | None) -> Iterator[None]:
    """Bound SDK reads in this execution context, including observer progress reads."""

    previous = _READ_DEADLINE.get()
    if previous is not None:
        deadline = previous if deadline is None else min(previous, deadline)
    token = _READ_DEADLINE.set(deadline)
    try:
        yield
    finally:
        _READ_DEADLINE.reset(token)


def _remaining_read_time() -> float | None:
    if (deadline := _READ_DEADLINE.get()) is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("SDK read deadline expired")
    return remaining


def _read_retry_delay(delay: float) -> float:
    remaining = _remaining_read_time()
    return delay if remaining is None else min(delay, remaining)


def _mutation_headers(
    headers: HeaderMap | None, idempotency_key: str | None, factory: IdempotencyKeyFactory
) -> tuple[str, dict[str, str]]:
    items = headers.multi_items() if isinstance(headers, httpx.Headers) else list((headers or {}).items())
    supplied = [value for name, value in items if name.lower() == "idempotency-key"]
    if supplied and any(value != supplied[0] for value in supplied[1:]):
        raise ValueError("conflicting Idempotency-Key header values")
    key = factory.create(supplied=supplied[0] if supplied else idempotency_key)
    outgoing = {k: v for k, v in dict(headers or {}).items() if k.lower() != "idempotency-key"}
    outgoing["Idempotency-Key"] = key
    return key, outgoing


_ClientT = tp.TypeVar("_ClientT", httpx.Client, httpx.AsyncClient)


class _BaseApiTransport(tp.Generic[_ClientT]):
    """Shared initialization, header merging, and retry-decision helpers for HTTP transports."""

    _client_cls_name: tp.ClassVar[str]

    def __init__(
        self,
        endpoint: str | ControlPlaneEndpoint = DEFAULT_CONTROL_PLANE_URL,
        *,
        identity: ClientIdentity | None = None,
        headers: HeaderMap | None = None,
        client: _ClientT | None = None,
        trust_env: bool = True,
        retry_policy: RetryPolicy = RetryPolicy(),
        idempotency_factory: IdempotencyKeyFactory = IdempotencyKeyFactory(),
    ) -> None:
        self.endpoint = ControlPlaneEndpoint.parse(endpoint)
        self.retry_policy = retry_policy
        self.idempotency_factory = idempotency_factory
        client_headers = {
            CLIENT_VERSION_HEADER: client_version(),
            **(identity or ClientIdentity()).headers(),
            **dict(headers or {}),
        }
        if client is None:
            self._client: _ClientT = getattr(httpx, self._client_cls_name)(
                base_url=self.endpoint.url,
                headers=client_headers,
                timeout=30,
                trust_env=trust_env,
                **_plane_httpx_options(self.endpoint.url),
            )
            self._own_client = True
            self._injected_headers: HeaderMap = {}
        else:
            self._client = client
            self._own_client = False
            self._injected_headers = client_headers

    @property
    def client(self) -> _ClientT:
        return self._client

    def _prepare_request(
        self,
        method: str,
        *,
        params: QueryParams | None = None,
        json: JsonObject | None = None,
        content: bytes | None = None,
        headers: HeaderMap | None = None,
    ) -> tuple[float | None, dict[str, tp.Any]]:
        caller = dict(headers or {})
        overridden = {name.lower() for name in caller}
        merged = {**{k: v for k, v in self._injected_headers.items() if k.lower() not in overridden}, **caller} or None
        kwargs: dict[str, tp.Any] = {"params": params, "json": json, "content": content, "headers": merged}
        remaining = _remaining_read_time() if method.upper() in _SAFE_METHODS else None
        if remaining is not None:
            kwargs["timeout"] = httpx.Timeout(
                **{k: remaining if v is None else min(v, remaining) for k, v in self._client.timeout.as_dict().items()}
            )
        return remaining, kwargs

    def _on_transport_error(self, remaining: float | None, method: str) -> tp.NoReturn:
        if remaining is not None:
            _remaining_read_time()
        raise EyvanUnavailableError(self.endpoint, method) from None

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float | None:
        if attempt >= self.retry_policy.max_attempts - 1:
            return None
        return self.retry_policy.delay(status_code=response.status_code, headers=response.headers, attempt=attempt)

    def _unavailable_backoff(self, exc: EyvanUnavailableError, attempt: int, key: str) -> float:
        if attempt == self.retry_policy.max_attempts - 1:
            exc.idempotency_key = key
            raise exc
        return self.retry_policy.backoff(attempt)


class SyncApiTransport(_BaseApiTransport[httpx.Client]):
    """Typed synchronous HTTP boundary with mutation retry handling."""

    _client_cls_name = "Client"

    def request(self, method: str, path: str, **kwargs: tp.Any) -> httpx.Response:
        remaining, req_kwargs = self._prepare_request(method, **kwargs)
        try:
            response = self._client.request(method, path, **req_kwargs)
        except httpx.TransportError:
            self._on_transport_error(remaining, method)
        if remaining is not None:
            _remaining_read_time()
        return response

    def request_checked(self, method: str, path: str, **kwargs: tp.Any) -> httpx.Response:
        if method.upper() not in _SAFE_METHODS:
            return raise_for_status(self.request(method, path, **kwargs))
        for attempt in range(self.retry_policy.max_attempts):
            response = self.request(method, path, **kwargs)
            if (delay := self._retry_delay(response, attempt)) is None:
                return raise_for_status(response)
            time.sleep(_read_retry_delay(delay))
        raise AssertionError("retry policy must allow at least one attempt")

    def mutate(
        self,
        method: str,
        path: str,
        *,
        idempotency_key: str | None = None,
        headers: HeaderMap | None = None,
        **kwargs: tp.Any,
    ) -> httpx.Response:
        key, req_headers = _mutation_headers(headers, idempotency_key, self.idempotency_factory)
        for attempt in range(self.retry_policy.max_attempts):
            try:
                response = self.request(method, path, headers=req_headers, **kwargs)
            except EyvanUnavailableError as exc:
                time.sleep(self._unavailable_backoff(exc, attempt, key))
                continue
            if (delay := self._retry_delay(response, attempt)) is None:
                return raise_for_status(response)
            time.sleep(delay)
        raise AssertionError("retry policy must allow at least one attempt")

    def close(self) -> None:
        if self._own_client:
            self._client.close()


class AsyncApiTransport(_BaseApiTransport[httpx.AsyncClient]):
    """Typed asynchronous HTTP boundary with mutation retry handling."""

    _client_cls_name = "AsyncClient"

    async def request(self, method: str, path: str, **kwargs: tp.Any) -> httpx.Response:
        remaining, req_kwargs = self._prepare_request(method, **kwargs)
        try:
            async with asyncio.timeout(remaining):
                response = await self._client.request(method, path, **req_kwargs)
        except httpx.TransportError:
            self._on_transport_error(remaining, method)
        if remaining is not None:
            _remaining_read_time()
        return response

    async def request_checked(self, method: str, path: str, **kwargs: tp.Any) -> httpx.Response:
        if method.upper() not in _SAFE_METHODS:
            return raise_for_status(await self.request(method, path, **kwargs))
        for attempt in range(self.retry_policy.max_attempts):
            response = await self.request(method, path, **kwargs)
            if (delay := self._retry_delay(response, attempt)) is None:
                return raise_for_status(response)
            await asyncio.sleep(_read_retry_delay(delay))
        raise AssertionError("retry policy must allow at least one attempt")

    async def mutate(
        self,
        method: str,
        path: str,
        *,
        idempotency_key: str | None = None,
        headers: HeaderMap | None = None,
        **kwargs: tp.Any,
    ) -> httpx.Response:
        key, req_headers = _mutation_headers(headers, idempotency_key, self.idempotency_factory)
        for attempt in range(self.retry_policy.max_attempts):
            try:
                response = await self.request(method, path, headers=req_headers, **kwargs)
            except EyvanUnavailableError as exc:
                await asyncio.sleep(self._unavailable_backoff(exc, attempt, key))
                continue
            if (delay := self._retry_delay(response, attempt)) is None:
                return raise_for_status(response)
            await asyncio.sleep(delay)
        raise AssertionError("retry policy must allow at least one attempt")

    async def aclose(self) -> None:
        if self._own_client:
            await self._client.aclose()


__all__ = ("AsyncApiTransport", "EyvanHTTPError", "EyvanUnavailableError", "SyncApiTransport", "raise_for_status")
