# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FastAPI proxy router forwarding OpenAI-compatible requests to OpenAI or EasyDeL backends."""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import os
import time
import typing as tp
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from http import HTTPStatus

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from easydel.workers.esurge.auth.credentials import api_key_from_headers

# Re-exported so ``easydel.inference.oai_proxies.<name>`` remains stable.
from .inference_engine_interface import (
    TIMEOUT_KEEP_ALIVE,  # noqa: F401
    BaseInferenceApiServer,
    EndpointConfig,
    ErrorResponse,  # noqa: F401
    ServerMetrics,
    ServerStatus,
    create_error_response,
)
from .openai_api_modules import ChatCompletionRequest, CompletionRequest, ResponsesRequest, ResponsesToolChoice

_SDK_TRANSPORT_PARAMS = frozenset(("extra_headers", "extra_query", "timeout"))
_SHARED_COMPLETION_SDK_PARAMS = _SDK_TRANSPORT_PARAMS | frozenset(
    "model temperature max_tokens top_p frequency_penalty presence_penalty stop stream n "
    "logit_bias user seed stream_options logprobs".split()
)
_CHAT_SDK_PARAMS = _SHARED_COMPLETION_SDK_PARAMS | frozenset(
    "messages max_completion_tokens tools tool_choice functions function_call response_format "
    "parallel_tool_calls top_logprobs service_tier store metadata reasoning_effort modalities "
    "audio prediction web_search_options".split()
)
_COMPLETION_SDK_PARAMS = _SHARED_COMPLETION_SDK_PARAMS | frozenset(("prompt", "echo", "best_of", "suffix"))
_RESPONSES_SDK_PARAMS = _SDK_TRANSPORT_PARAMS | frozenset(
    "model input instructions store previous_response_id max_output_tokens temperature top_p "
    "tools tool_choice parallel_tool_calls reasoning stream truncation include metadata".split()
)
_NON_DEFAULT_EXTENSIONS: tuple[tuple[str, tp.Any], ...] = (
    ("repetition_penalty", 1.0),
    ("top_k", 0),
    ("min_p", 0.0),
)
_ROUTE_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("/v1/responses", "responses", "POST", "Responses", "Create a response (OpenAI Responses API)"),
    ("/v1/chat/completions", "chat_completions", "POST", "Chat", "Create a chat completion"),
    ("/v1/completions", "completions", "POST", "Completions", "Create a completion"),
    ("/health", "health_check", "GET", "Health", "Comprehensive health check"),
    ("/liveness", "liveness", "GET", "Health", "Liveness check"),
    ("/readiness", "readiness", "GET", "Health", "Readiness check"),
    ("/v1/models", "list_models", "GET", "Models", "List available models"),
    ("/v1/models/{model_id}", "get_model", "GET", "Models", "Get model details"),
    ("/metrics", "get_metrics", "GET", "Monitoring", "Get server metrics"),
)


def _backend_error_status(error: BaseException) -> int:
    """Map an ``openai.APIError`` to an HTTP status (504 timeout, 502 transport, else backend status)."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    if "timeout" in type(error).__name__.lower():
        return HTTPStatus.GATEWAY_TIMEOUT.value
    return HTTPStatus.BAD_GATEWAY.value


async def _close_resource(resource: tp.Any) -> None:
    """Best-effort close of a sync/async client, session, or stream."""
    for attr in ("close", "aclose"):
        fn = getattr(resource, attr, None)
        if callable(fn):
            try:
                result = fn()
                if inspect.isawaitable(result):
                    await result
            except Exception:
                pass
            return


_close_upstream_stream = _close_resource


class _CloseOnce:
    __slots__ = ("_closed", "_stream")

    def __init__(self, stream: tp.Any) -> None:
        self._stream, self._closed = stream, False

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await _close_resource(self._stream)


class _ManagedStreamBody:
    """Async iterator wrapper guaranteeing shielded upstream closure even before first ``__anext__``."""

    def __init__(self, body_iter: AsyncGenerator[bytes, None], upstream_stream: tp.Any) -> None:
        self._body_iter = body_iter
        self._upstream_closer = (
            upstream_stream if isinstance(upstream_stream, _CloseOnce) else _CloseOnce(upstream_stream)
        )
        self._closed = False

    def __aiter__(self) -> _ManagedStreamBody:
        return self

    async def __anext__(self) -> bytes:
        if self._closed:
            raise StopAsyncIteration
        try:
            return await self._body_iter.__anext__()
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        with anyio.CancelScope(shield=True):
            try:
                await self._body_iter.aclose()
            finally:
                await self._upstream_closer.close()


class _ManagedStreamingResponse(StreamingResponse):
    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            if callable(aclose := getattr(self.body_iterator, "aclose", None)):
                with anyio.CancelScope(shield=True):
                    await aclose()


def _serialize_oai_value(value: tp.Any) -> tp.Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if isinstance(value, list):
        return [_serialize_oai_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _serialize_oai_value(v) for k, v in value.items() if v is not None}
    return value


class InferenceApiRouter:
    """FastAPI server proxying OpenAI-compatible requests to OpenAI or an EasyDeL backend."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        organization: str | None = None,
        enable_function_calling: bool = True,
        http_timeout: float = 30.0,
        require_api_key: bool = False,
        proxy_api_key: str | None = None,
        **kwargs,
    ) -> None:
        import openai  # type:ignore
        from openai import AsyncOpenAI  # type:ignore

        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = AsyncOpenAI(api_key=resolved_api_key, base_url=base_url, organization=organization, **kwargs)
        self.openai_module = openai
        self._api_key = resolved_api_key
        self._http_timeout = max(0.1, float(http_timeout))
        self._require_api_key = bool(require_api_key)
        self._proxy_api_key = proxy_api_key or resolved_api_key
        self._http_session = self._http_session_loop = self._http_session_cls = None
        self._http_session_lock = self._http_session_lock_loop = None
        self.enable_function_calling = enable_function_calling
        self.status = ServerStatus.STARTING
        self.metrics = ServerMetrics()
        self.base_url = str(base_url) if base_url else None

        self.app = FastAPI(
            title="EasyDeL Inference API Hub",
            description="High-performance inference server with OpenAI API compatibility",
            version="2.0.0",
            lifespan=self._lifespan,
        )
        self._register_endpoints()
        if enable_function_calling:
            self._add_function_calling_endpoints()
        self.status = ServerStatus.READY

    @asynccontextmanager
    async def _lifespan(self, app: FastAPI):
        del app
        self.status = ServerStatus.READY
        try:
            yield
        finally:
            self.status = ServerStatus.SHUTTING_DOWN
            await self.aclose()

    def _get_http_session_lock(self, loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
        lock = getattr(self, "_http_session_lock", None)
        if lock is None or getattr(self, "_http_session_lock_loop", None) is not loop:
            lock = self._http_session_lock = asyncio.Lock()
            self._http_session_lock_loop = loop
        return lock

    async def _reset_http_session(self) -> None:
        session = getattr(self, "_http_session", None)
        self._http_session = self._http_session_loop = self._http_session_cls = None
        if session is not None and not getattr(session, "closed", False):
            await _close_resource(session)

    async def aclose(self) -> None:
        """Close the shared backend HTTP session and OpenAI SDK client."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            async with self._get_http_session_lock(loop):
                await self._reset_http_session()
        else:
            await self._reset_http_session()
        if (client := getattr(self, "client", None)) is not None:
            await _close_resource(client)

    def _presented_proxy_key(self, raw_request: Request | None) -> str | None:
        headers = getattr(raw_request, "headers", None) if raw_request is not None else None
        return api_key_from_headers(headers) if headers is not None else None

    def _check_proxy_auth(self, raw_request: Request | None) -> None:
        """Enforce proxy-level API key authentication when ``require_api_key=True``."""
        if not getattr(self, "_require_api_key", False):
            return
        expected = getattr(self, "_proxy_api_key", None) or getattr(self, "_api_key", None)
        presented = self._presented_proxy_key(raw_request)
        if not expected or not presented or not hmac.compare_digest(presented, str(expected)):
            raise HTTPException(status_code=401, detail="Missing or invalid API key")

    def _backend_auth_headers(self, raw_request: Request | None = None) -> dict[str, str]:
        """Build upstream authorization headers from the proxy's configured backend key only."""
        del raw_request
        api_key = getattr(self, "_api_key", None) or getattr(getattr(self, "client", None), "api_key", None)
        return {"Authorization": f"Bearer {api_key.strip()}"} if isinstance(api_key, str) and api_key.strip() else {}

    def _live_http_session(self, loop: asyncio.AbstractEventLoop, session_cls: tp.Any) -> tp.Any | None:
        session = getattr(self, "_http_session", None)
        ok = (
            session is not None
            and not getattr(session, "closed", False)
            and getattr(self, "_http_session_loop", None) is loop
            and getattr(self, "_http_session_cls", None) is session_cls
        )
        return session if ok else None

    async def _get_or_create_http_session(self, client_session_cls: tp.Any, client_timeout_cls: tp.Any) -> tp.Any:
        loop = asyncio.get_running_loop()
        if (session := self._live_http_session(loop, client_session_cls)) is not None:
            return session
        async with self._get_http_session_lock(loop):
            if (session := self._live_http_session(loop, client_session_cls)) is not None:
                return session
            await self._reset_http_session()
            new_session = client_session_cls(
                timeout=client_timeout_cls(total=float(getattr(self, "_http_timeout", 30.0)))
            )
            self._http_session, self._http_session_loop, self._http_session_cls = new_session, loop, client_session_cls
            return new_session

    async def _request_backend_http(
        self, method: str, url: str, *, raw_request: Request | None = None, json_body: tp.Any = None
    ) -> tuple[int, tp.Any, bool]:
        """Execute a backend HTTP request reusing a shared ``aiohttp.ClientSession`` when available."""
        import aiohttp

        headers = self._backend_auth_headers(raw_request)
        session_cls, timeout_cls = aiohttp.ClientSession, getattr(aiohttp, "ClientTimeout", None)

        async def _send(session: tp.Any) -> tuple[int, tp.Any, bool]:
            req_fn = session.get if method == "GET" else session.post
            req_kwargs: dict[str, tp.Any] = {} if method == "GET" else {"json": json_body}
            if headers:
                try:
                    params = inspect.signature(req_fn).parameters
                    accepts = "headers" in params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                    )
                except (TypeError, ValueError):
                    accepts = True
                if accepts:
                    req_kwargs["headers"] = headers
            async with req_fn(url, **req_kwargs) as response:
                status = int(response.status)
                try:
                    return status, await response.json(), True
                except Exception:
                    text_fn = getattr(response, "text", None)
                    return status, (await text_fn() if callable(text_fn) else ""), False

        if timeout_cls is not None:
            return await _send(await self._get_or_create_http_session(session_cls, timeout_cls))
        async with session_cls() as session:
            return await _send(session)

    async def _forward_json(
        self, method: str, path: str, *, raw_request: Request | None = None, json_body: tp.Any = None
    ) -> tuple[int, tp.Any, bool] | None:
        if not self.base_url:
            return None
        return await self._request_backend_http(
            method, f"{self.server_root_url}{path}", raw_request=raw_request, json_body=json_body
        )

    @property
    def _endpoints(self) -> list[EndpointConfig]:
        """Declarative API route table matching EasyDeL API servers."""
        return [
            EndpointConfig(path=path, handler=getattr(self, attr), methods=[method], tags=[tag], summary=summary)
            for path, attr, method, tag, summary in _ROUTE_SPECS
        ]

    def _add_function_calling_endpoints(self) -> None:
        BaseInferenceApiServer._add_function_calling_endpoints(self)

    def _register_endpoints(self) -> None:
        BaseInferenceApiServer._register_endpoints(self)

    @staticmethod
    def _server_root(base_url: str | None) -> str | None:
        if not base_url:
            return None
        root = base_url.rstrip("/")
        return (root[:-3] if root.endswith("/v1") else root).rstrip("/")

    @property
    def server_root_url(self) -> str | None:
        return self._server_root(getattr(self, "base_url", None))

    def build_oai_params_from_responses_request(self, request: ResponsesRequest) -> dict[str, tp.Any]:
        """Build ``client.responses.create`` kwargs, routing EasyDeL extensions into ``extra_body``."""
        dumped = request.model_dump(exclude_none=True)
        if dumped.get("input") is None and dumped.get("messages"):
            dumped["input"] = dumped["messages"]
        if dumped.get("max_output_tokens") is None:
            for alias in ("max_completion_tokens", "max_tokens"):
                if dumped.get(alias) is not None:
                    dumped["max_output_tokens"] = dumped[alias]
                    break
        if dumped.get("repetition_penalty") == 1.0:
            dumped.pop("repetition_penalty")

        params: dict[str, tp.Any] = {}
        extra_body: dict[str, tp.Any] = dict(dumped.pop("extra_body", None) or {})
        for key, value in dumped.items():
            if key in ("messages", "max_tokens", "max_completion_tokens"):
                continue
            if key == "reasoning" and not isinstance(value, dict):
                extra_body[key] = value
            elif key in _RESPONSES_SDK_PARAMS:
                params[key] = value
            else:
                extra_body[key] = value
        if extra_body:
            params["extra_body"] = extra_body
        return params

    @staticmethod
    def _merge_extensions_and_extras(
        params: dict[str, tp.Any],
        request: ChatCompletionRequest | CompletionRequest,
        sdk_params: frozenset[str],
    ) -> None:
        """Forward SDK extras directly and non-default EasyDeL extensions through ``extra_body``."""
        extra_body: dict[str, tp.Any] = {}
        if isinstance(existing := params.get("extra_body"), dict):
            extra_body.update(existing)
        if isinstance(req_extra := getattr(request, "extra_body", None), dict):
            extra_body.update(_serialize_oai_value(req_extra))

        for field_name, default_val in _NON_DEFAULT_EXTENSIONS:
            val = getattr(request, field_name, None)
            if val is not None and val != default_val:
                extra_body[field_name] = val
        if bool(getattr(request, "ignore_eos", False)):
            extra_body["ignore_eos"] = True
        if suppress_tokens := getattr(request, "suppress_tokens", None):
            extra_body["suppress_tokens"] = list(suppress_tokens)
        if (ctk := getattr(request, "chat_template_kwargs", None)) is not None:
            extra_body["chat_template_kwargs"] = _serialize_oai_value(ctk)

        if isinstance(model_extra := getattr(request, "model_extra", None), dict):
            for key, value in model_extra.items():
                if value is None or key in ("extra_body", "request_id"):
                    continue
                serialized = _serialize_oai_value(value)
                (params if key in sdk_params else extra_body)[key] = serialized

        if extra_body:
            params["extra_body"] = extra_body

    def _build_base_completion_params(
        self, request: ChatCompletionRequest | CompletionRequest, sdk_params: frozenset[str], **extra: tp.Any
    ) -> dict[str, tp.Any]:
        fields = ("temperature", "max_tokens", "top_p", "frequency_penalty", "presence_penalty", "stop", "stream", "n")
        params: dict[str, tp.Any] = {"model": request.model, **extra, **{k: getattr(request, k) for k in fields}}
        if request.logit_bias is not None:
            params["logit_bias"] = dict(request.logit_bias)
        if request.user is not None:
            params["user"] = request.user
        self._merge_extensions_and_extras(params, request, sdk_params)
        return params

    def build_oai_params_from_request(self, request: CompletionRequest) -> dict[str, tp.Any]:
        """Build OpenAI SDK kwargs from a :class:`CompletionRequest`."""
        return self._build_base_completion_params(request, _COMPLETION_SDK_PARAMS, prompt=request.prompt)

    def build_oai_params_from_chat_request(self, request: ChatCompletionRequest) -> dict[str, tp.Any]:
        """Build OpenAI SDK kwargs from a :class:`ChatCompletionRequest`."""
        extra: dict[str, tp.Any] = {"messages": [msg.model_dump(exclude_none=True) for msg in request.messages]}
        if (mct := getattr(request, "max_completion_tokens", None)) is not None:
            extra["max_completion_tokens"] = mct
        if request.tools:
            extra["tools"] = [tool.model_dump(exclude_none=True) for tool in request.tools]
        if request.tool_choice is not None:
            if isinstance(request.tool_choice, ResponsesToolChoice):
                extra["tool_choice"] = {"type": request.tool_choice.type, "function": {"name": request.tool_choice.name}}
            else:
                extra["tool_choice"] = _serialize_oai_value(request.tool_choice)
        if request.functions:
            extra["functions"] = [func.model_dump(exclude_none=True) for func in request.functions]
        if request.function_call is not None:
            extra["function_call"] = _serialize_oai_value(request.function_call)
        return self._build_base_completion_params(request, _CHAT_SDK_PARAMS, **extra)

    def process_request_params(
        self,
        openai_params: dict,
        request: ChatCompletionRequest | CompletionRequest,
    ) -> tuple[dict, BaseModel | None]:
        """Subclass hook to adjust backend parameters or attach leading SSE metadata."""
        del request
        return openai_params, None

    @staticmethod
    def _format_metadata_sse(metadata: BaseModel | dict[str, tp.Any] | tp.Any) -> bytes:
        """Format ``metadata`` as an ``event: metadata`` SSE frame."""
        if hasattr(metadata, "model_dump_json"):
            payload = metadata.model_dump_json(exclude_unset=True)
        else:
            payload = json.dumps(metadata, separators=(",", ":"), ensure_ascii=False, default=str)
        return f"event: metadata\ndata: {payload}\n\n".encode()

    @staticmethod
    def _sse_response(
        body_iter: AsyncGenerator[bytes, None], closer: _CloseOnce, request_id: str | None
    ) -> StreamingResponse:
        return _ManagedStreamingResponse(
            _ManagedStreamBody(body_iter, closer),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Request-ID": request_id or ""},
        )

    async def _stream_oai_chunks(
        self,
        create_fn: tp.Callable[..., tp.Awaitable[tp.Any]],
        stream_or_params: tp.Any,
        metadata: dict | None,
        request_id: str | None = None,
        *,
        _closer: _CloseOnce | None = None,
        event_framed: bool = False,
    ) -> AsyncGenerator[bytes, None]:
        """Stream OpenAI SDK chunks/events as SSE frames with guaranteed upstream closure."""
        closer = _closer
        try:
            stream = await create_fn(**stream_or_params) if isinstance(stream_or_params, dict) else stream_or_params
            if stream is None:
                raise RuntimeError("Upstream OpenAI client returned None instead of an async stream")
            if closer is None:
                closer = _CloseOnce(stream)
            if metadata is not None:
                yield self._format_metadata_sse(metadata)
            async for item in stream:
                data = item.model_dump_json(exclude_unset=True) if hasattr(item, "model_dump_json") else json.dumps(item)
                if event_framed:
                    event_type = getattr(item, "type", None) or getattr(item, "event", None)
                    yield (f"event: {event_type}\ndata: {data}\n\n" if event_type else f"data: {data}\n\n").encode()
                else:
                    yield f"data: {data}\n\n".encode()
            if not event_framed:
                yield b"data: [DONE]\n\n"
            self.metrics.successful_requests += 1
        except Exception as e:
            self.metrics.failed_requests += 1
            error_response = create_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(e), request_id)
            yield f"data: {error_response.body.decode()}\n\n".encode()
        finally:
            if closer is not None:
                with anyio.CancelScope(shield=True):
                    await closer.close()

    async def _proxy_sdk_call(
        self,
        request: tp.Any,
        raw_request: Request | None,
        *,
        build_params: tp.Callable[[tp.Any], dict[str, tp.Any]],
        create_fn: tp.Callable[..., tp.Awaitable[tp.Any]],
        stream_fn: tp.Callable[..., AsyncGenerator[bytes, None]],
        run_hook: bool = True,
    ) -> tp.Any:
        """Proxy an OpenAI SDK creation call (streaming or non-streaming) with shared auth/metrics/error handling."""
        request_id = getattr(request, "request_id", None) or (
            raw_request.headers.get("X-Request-ID") if raw_request is not None else None
        )
        try:
            self._check_proxy_auth(raw_request)
            self.metrics.total_requests += 1
            params = build_params(request)
            metadata = None
            if run_hook:
                params = {k: v for k, v in params.items() if v is not None}
                params, metadata = self.process_request_params(openai_params=params, request=request)
            if not bool(params.get("stream", False)):
                response = await create_fn(**params)
                self.metrics.successful_requests += 1
                return response
            stream = await create_fn(**params)
            closer = _CloseOnce(stream)
            return self._sse_response(stream_fn(stream, metadata, request_id, _closer=closer), closer, request_id)
        except self.openai_module.APIError as e:
            self.metrics.failed_requests += 1
            raise HTTPException(status_code=_backend_error_status(e), detail=str(e)) from e
        except HTTPException:
            self.metrics.failed_requests += 1
            raise
        except Exception as e:
            self.metrics.failed_requests += 1
            return create_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(e), request_id)

    async def responses(self, request: ResponsesRequest, raw_request: Request) -> tp.Any:
        """Proxy ``POST /v1/responses`` to the configured backend."""
        return await self._proxy_sdk_call(
            request,
            raw_request,
            build_params=self.build_oai_params_from_responses_request,
            create_fn=self.client.responses.create,
            stream_fn=lambda s, m, rid, _closer=None: self._stream_oai_chunks(
                self.client.responses.create, s, m, rid, _closer=_closer, event_framed=True
            ),
            run_hook=False,
        )

    async def chat_completions(self, request: ChatCompletionRequest, raw_request: Request = None) -> tp.Any:
        """Proxy ``POST /v1/chat/completions`` to the configured backend."""
        return await self._proxy_sdk_call(
            request,
            raw_request,
            build_params=self.build_oai_params_from_chat_request,
            create_fn=self.client.chat.completions.create,
            stream_fn=self._stream_chat_completion,
        )

    def _stream_chat_completion(
        self,
        stream_or_params: tp.Any,
        metadata: dict | None,
        request_id: str | None = None,
        *,
        _closer: _CloseOnce | None = None,
    ) -> AsyncGenerator[bytes, None]:
        return self._stream_oai_chunks(
            self.client.chat.completions.create, stream_or_params, metadata, request_id, _closer=_closer
        )

    async def completions(self, request: CompletionRequest, raw_request: Request = None) -> tp.Any:
        """Proxy ``POST /v1/completions`` to the configured backend."""
        return await self._proxy_sdk_call(
            request,
            raw_request,
            build_params=self.build_oai_params_from_request,
            create_fn=self.client.completions.create,
            stream_fn=self._stream_completion,
        )

    def _stream_completion(
        self,
        stream_or_params: tp.Any,
        metadata: dict | None,
        request_id: str | None = None,
        *,
        _closer: _CloseOnce | None = None,
    ) -> AsyncGenerator[bytes, None]:
        return self._stream_oai_chunks(
            self.client.completions.create, stream_or_params, metadata, request_id, _closer=_closer
        )

    def _format_model_info(self, model: tp.Any, *, root_id: str | None = None) -> dict[str, tp.Any]:
        info: dict[str, tp.Any] = {
            "id": model.id,
            "object": "model",
            "created": model.created,
            "owned_by": model.owned_by,
            "permission": [],
            "root": root_id or model.id,
            "parent": None,
        }
        if self.base_url:
            info["metadata"] = {
                "supports_chat": True,
                "supports_function_calling": self.enable_function_calling,
                "backend_type": "custom",
            }
        return info

    async def health_check(self, raw_request: Request = None) -> JSONResponse:
        """Check backend connectivity and return server health and counters."""
        self._check_proxy_auth(raw_request)
        try:
            models = await self.client.models.list()
            m = self.metrics
            return JSONResponse(
                {
                    "status": self.status.value,
                    "timestamp": time.time(),
                    "uptime_seconds": time.time() - m.start_time,
                    "models": {
                        "count": len(models.data) if hasattr(models, "data") else 0,
                        "backend_url": self.base_url or "default",
                    },
                    "metrics": {
                        "total_requests": m.total_requests,
                        "successful_requests": m.successful_requests,
                        "failed_requests": m.failed_requests,
                    },
                },
                status_code=200 if self.status == ServerStatus.READY else 503,
            )
        except Exception as e:
            return JSONResponse(
                {"status": ServerStatus.ERROR.value, "error": str(e), "timestamp": time.time()}, status_code=503
            )

    async def liveness(self) -> JSONResponse:
        return JSONResponse({"status": "alive"}, status_code=200)

    async def readiness(self, raw_request: Request = None) -> JSONResponse:
        """Readiness probe; unauthenticated probes skip upstream checks when ``require_api_key=True``."""
        authenticated = False
        if getattr(self, "_require_api_key", False):
            if self._presented_proxy_key(raw_request) is None:
                ready = self.status == ServerStatus.READY
                return JSONResponse({"status": "ready" if ready else "not ready"}, status_code=200 if ready else 503)
            self._check_proxy_auth(raw_request)
            authenticated = True
        if self.status != ServerStatus.READY:
            return JSONResponse({"status": "not ready"}, status_code=503)
        try:
            await self.client.models.list()
            return JSONResponse({"status": "ready"}, status_code=200)
        except Exception as e:
            return JSONResponse({"status": "not ready", **({"error": str(e)} if authenticated else {})}, status_code=503)

    async def _try_forward_get_json(self, path: str, raw_request: Request | None) -> tp.Any | None:
        try:
            res = await self._forward_json("GET", path, raw_request=raw_request)
            return res[1] if res is not None and res[0] == 200 and res[2] else None
        except Exception:
            return None

    async def get_metrics(self, raw_request: Request = None) -> JSONResponse:
        """Return router metrics enriched with optional backend ``/metrics``."""
        self._check_proxy_auth(raw_request)
        m = self.metrics
        m.uptime_seconds = time.time() - m.start_time
        payload: dict[str, tp.Any] = {
            "api_router_metrics": {
                "uptime_seconds": m.uptime_seconds,
                "total_requests": m.total_requests,
                "successful_requests": m.successful_requests,
                "failed_requests": m.failed_requests,
                "total_tokens_generated": m.total_tokens_generated,
                "average_tokens_per_second": round(m.average_tokens_per_second, 2),
                "status": self.status.value,
            }
        }
        if backend_metrics := await self._try_forward_get_json("/metrics", raw_request):
            payload["backend_metrics"] = backend_metrics
        return JSONResponse(payload, status_code=200)

    async def list_models(self, raw_request: Request = None) -> JSONResponse:
        self._check_proxy_auth(raw_request)
        try:
            data = [self._format_model_info(m) for m in (await self.client.models.list()).data]
            return JSONResponse({"object": "list", "data": data, "total": len(data)}, status_code=200)
        except Exception as e:
            return create_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(e))

    async def get_model(self, model_id: str, raw_request: Request = None) -> JSONResponse:
        self._check_proxy_auth(raw_request)
        try:
            return JSONResponse(
                self._format_model_info(await self.client.models.retrieve(model_id), root_id=model_id), status_code=200
            )
        except self.openai_module.NotFoundError:
            return create_error_response(HTTPStatus.NOT_FOUND, f"Model '{model_id}' not found")
        except Exception as e:
            return create_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(e))

    async def list_tools(self, raw_request: Request = None) -> JSONResponse:
        self._check_proxy_auth(raw_request)
        if not self.enable_function_calling:
            return JSONResponse({"message": "Function calling is disabled", "tools": []}, status_code=200)
        if (backend_tools := await self._try_forward_get_json("/v1/tools", raw_request)) is not None:
            return JSONResponse(backend_tools, status_code=200)
        return JSONResponse(
            {"models": {}, "default_format": "openai", "message": "Backend does not provide tools information"},
            status_code=200,
        )

    async def execute_tool(self, request: Request) -> JSONResponse:
        self._check_proxy_auth(request)
        if not self.enable_function_calling:
            return create_error_response(HTTPStatus.NOT_IMPLEMENTED, "Function calling is disabled")
        if not self.base_url:
            return create_error_response(
                HTTPStatus.NOT_IMPLEMENTED, "Tool execution endpoint is not implemented for this backend"
            )
        try:
            body = await request.json()
        except Exception as e:
            return create_error_response(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {e!s}")
        try:
            status, response_data, is_json = (
                await self._forward_json("POST", "/v1/tools/execute", raw_request=request, json_body=body)
            ) or (502, "", False)
            if not is_json:
                try:
                    http_status = HTTPStatus(status) if status >= 400 else HTTPStatus.BAD_GATEWAY
                except ValueError:
                    http_status = HTTPStatus.BAD_GATEWAY
                return create_error_response(
                    http_status, str(response_data).strip() or f"Backend returned non-JSON response (status {status})"
                )
            return JSONResponse(response_data, status_code=status)
        except Exception as e:
            return create_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, f"Failed to execute tool: {e!s}")

    def run(
        self,
        host: str = "0.0.0.0",
        port: int = 8084,
        log_level: str = "info",
        ssl_keyfile: str | None = None,
        ssl_certfile: str | None = None,
        workers: int = 1,
        reload: bool = False,
    ) -> None:
        """Launch the proxy server via uvicorn."""
        BaseInferenceApiServer.run(
            self,
            host=host,
            port=port,
            workers=workers,
            log_level=log_level,
            ssl_keyfile=ssl_keyfile,
            ssl_certfile=ssl_certfile,
            reload=reload,
        )

    fire = run
