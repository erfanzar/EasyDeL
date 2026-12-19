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

"""Base FastAPI server scaffolding and engine adapter contract for EasyDeL inference servers."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import queue as queue_lib
import threading
import time
import traceback
import typing as tp
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from http import HTTPStatus

import uvicorn
from eformer.loggings import get_logger
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders

from .openai_api_modules import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    ConversationReference,
    FunctionCallFormat,
    FunctionDefinition,
    ResponsesRequest,
    ToolDefinition,
)
from .sampling_params import SamplingParams
from .stream_protocol import (
    build_responses_object,
    build_responses_output_items,
    coerce_stream_delta_message,
    compute_stream_delta_text,
    jsonify_tool_calls,
    responses_assistant_message_from_output_items,
)

if tp.TYPE_CHECKING:
    from ..utils import ReturnSample

TIMEOUT_KEEP_ALIVE = 5.0
logger = get_logger("InferenceApiServer")
MONITORING_PATHS = frozenset({"/metrics", "/health"})

_BASE_ROUTE_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("/v1/responses", "responses", "POST", "Responses", "Unified OpenAI Responses API endpoint."),
    ("/v1/chat/completions", "chat_completions", "POST", "Chat", "Create an OpenAI-compatible chat completion."),
    ("/v1/completions", "completions", "POST", "Completions", "Generate text from a raw prompt."),
    ("/health", "health_check", "GET", "Health", "Report server status, uptime, and model metadata."),
    ("/v1/models", "list_models", "GET", "Models", "List loaded models and capabilities."),
    ("/v1/models/{model_id}", "get_model", "GET", "Models", "Return detailed metadata for a single model."),
    ("/metrics", "get_metrics", "GET", "Monitoring", "Expose aggregate server and engine metrics."),
)


class ServerStatus(StrEnum):
    """Lifecycle states reported by EasyDeL inference servers."""

    STARTING = "starting"
    READY = "ready"
    BUSY = "busy"
    ERROR = "error"
    SHUTTING_DOWN = "shutting_down"


class RequestTrackingMiddleware:
    """Pure ASGI middleware attaching ``X-Request-ID``, active-request tracking, and request counters."""

    def __init__(self, app: tp.Any, *, server: tp.Any) -> None:
        self.app = app
        self.server = server

    async def __call__(self, scope: dict[str, tp.Any], receive: tp.Any, send: tp.Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        server = self.server
        request_id = f"req_{uuid.uuid4().hex}"
        scope.setdefault("state", {})["request_id"] = request_id
        tracked = scope.get("path") not in MONITORING_PATHS
        status: int | None = None

        async def send_with_request_id(message: dict[str, tp.Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
                headers = MutableHeaders(scope=message)
                if "x-request-id" not in headers:
                    headers["X-Request-ID"] = request_id
                if tracked:
                    if status < 400:
                        server.metrics.successful_requests += 1
                    else:
                        server.metrics.failed_requests += 1
            await send(message)

        if not tracked:
            await self.app(scope, receive, send_with_request_id)
            return
        server.metrics.total_requests += 1
        server._active_requests.add(request_id)
        try:
            await self.app(scope, receive, send_with_request_id)
        except BaseException:
            if status is None:
                server.metrics.failed_requests += 1
            raise
        finally:
            server._active_requests.discard(request_id)
            server.metrics.uptime_seconds = time.time() - server.metrics.start_time


@dataclass
class ServerMetrics:
    """Aggregate per-server counters exposed via ``/metrics``."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_tokens_generated: int = 0
    average_tokens_per_second: float = 0.0
    uptime_seconds: float = 0.0
    start_time: float = field(default_factory=time.time)


class EndpointConfig(BaseModel):
    """Declarative description of one FastAPI route registered by the server."""

    path: str
    handler: tp.Callable
    methods: list[str]
    summary: str | None = None
    tags: list[str] | None = None
    response_model: tp.Any = None


class ErrorResponse(BaseModel):
    """Standardized JSON error envelope."""

    error: dict[str, str]
    request_id: str | None = None
    timestamp: float = Field(default_factory=time.time)


def create_error_response(status_code: HTTPStatus, message: str, request_id: str | None = None) -> JSONResponse:
    """Create a standardized JSON error response."""
    error_response = ErrorResponse(error={"message": message, "type": status_code.name}, request_id=request_id)
    return JSONResponse(content=error_response.model_dump(), status_code=status_code.value)


def _as_payload_dict(obj: tp.Any) -> dict[str, tp.Any] | None:
    if hasattr(obj, "model_dump"):
        dumped = obj.model_dump(exclude_none=True)
        return dumped if isinstance(dumped, dict) else None
    return dict(obj) if isinstance(obj, dict) else None


def _coerce_finite_float(
    raw: tp.Any, name: str, default: float, *, lo: float | None = None, hi: float | None = None
) -> float:
    raw = default if raw is None else raw
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    if lo is not None and hi is not None and not (lo <= val <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val}")
    return val


def validate_sampling_kwargs(
    *,
    temperature: tp.Any,
    top_p: tp.Any,
    top_k: tp.Any,
    presence_penalty: tp.Any,
    frequency_penalty: tp.Any,
    repetition_penalty: tp.Any,
    min_p: tp.Any,
    n: tp.Any,
) -> dict[str, tp.Any]:
    """Validate and coerce common sampling fields shared across chat, completion, and Responses requests."""
    if top_k is None:
        top_k_i = 0
    else:
        try:
            top_k_i = int(top_k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid top_k: {top_k!r}") from exc
        if top_k_i < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k_i}")
    return {
        "temperature": _coerce_finite_float(temperature, "temperature", 1.0, lo=0.0, hi=2.0),
        "top_p": _coerce_finite_float(top_p, "top_p", 1.0),
        "top_k": top_k_i,
        "presence_penalty": _coerce_finite_float(presence_penalty, "presence_penalty", 0.0),
        "frequency_penalty": _coerce_finite_float(frequency_penalty, "frequency_penalty", 0.0, lo=-2.0, hi=2.0),
        "repetition_penalty": _coerce_finite_float(repetition_penalty, "repetition_penalty", 1.0),
        "min_p": _coerce_finite_float(min_p, "min_p", 0.0, lo=0.0, hi=1.0),
        "n": int(1 if n is None else n),
    }


class BaseInferenceApiServer(ABC):
    """Abstract FastAPI server scaffolding shared by EasyDeL inference servers."""

    stream_queue_maxsize: int = 256
    _max_stream_producers: int = 64
    _stream_pool: ThreadPoolExecutor | None = None
    _stream_pool_lock = threading.Lock()

    def __init__(
        self,
        max_workers: int | None = None,
        enable_cors: bool = True,
        cors_origins: list[str] | None = None,
        max_request_size: int = 10 * 1024 * 1024,
        request_timeout: float = 300.0,
        enable_function_calling: bool = True,
        default_function_format: FunctionCallFormat = FunctionCallFormat.OPENAI,
        server_name: str = "EasyDeL Inference API Server",
        server_description: str = "High-performance inference server with OpenAI API compatibility",
        server_version: str = "2.0.0",
        enable_auth_ui: bool = True,
        max_concurrent_generations: int | None = None,
        overload_message: str = "Server is busy, please try again later",
        enable_response_store: bool = True,
        default_store_responses: bool = True,
        max_stored_responses: int = 10_000,
        max_stored_conversations: int = 1_000,
        response_store_client: tp.Any | None = None,
        stream_queue_maxsize: int = 256,
        max_stream_producers: int | None = None,
    ) -> None:
        if int(stream_queue_maxsize) <= 0:
            raise ValueError(f"stream_queue_maxsize must be positive, got {stream_queue_maxsize}.")
        if max_stream_producers is not None and int(max_stream_producers) <= 0:
            raise ValueError(f"max_stream_producers must be positive, got {max_stream_producers}.")
        self.stream_queue_maxsize = int(stream_queue_maxsize)
        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="inference-worker")
        self.max_request_size, self.request_timeout = max_request_size, request_timeout
        self.status, self.metrics, self._active_requests = ServerStatus.STARTING, ServerMetrics(), set()
        self.enable_function_calling, self.default_function_format, self._overload_message = (
            enable_function_calling,
            default_function_format,
            overload_message,
        )

        max_slots = 0
        if max_concurrent_generations is not None:
            try:
                max_slots = int(max_concurrent_generations)
            except (TypeError, ValueError):
                max_slots = 0
        self._max_generation_slots = max(0, max_slots)
        self._generation_slots: asyncio.Queue[int] | None = None
        if self._max_generation_slots > 0:
            self._generation_slots = asyncio.Queue(self._max_generation_slots)
            for slot in range(self._max_generation_slots):
                self._generation_slots.put_nowait(slot)

        self._max_stream_producers = (
            int(max_stream_producers)
            if max_stream_producers is not None
            else 2 * max(1, self._max_generation_slots or int(max_workers or 16))
        )
        self._enable_response_store, self._default_store_responses = (
            bool(enable_response_store),
            bool(default_store_responses),
        )
        self._max_stored_responses, self._max_stored_conversations = (
            max(0, int(max_stored_responses)),
            max(0, int(max_stored_conversations)),
        )
        self._stored_responses: OrderedDict[str, dict[str, tp.Any]] = OrderedDict()
        self._stored_conversations: OrderedDict[str, list[dict[str, tp.Any]]] = OrderedDict()
        self._response_store_lock, self._response_store_client = asyncio.Lock(), response_store_client

        oauth = (
            {"clientId": "swagger-ui", "appName": "Swagger UI", "usePkceWithAuthorizationCodeGrant": True}
            if enable_auth_ui
            else None
        )
        self.app = FastAPI(
            title=server_name,
            description=server_description,
            version=server_version,
            lifespan=self._lifespan,
            swagger_ui_init_oauth=oauth,
        )
        if enable_auth_ui:
            self.app.openapi_schema = None
            self._configure_openapi_security()
        if enable_cors:
            self._setup_cors(cors_origins)
        self._setup_middleware()
        self._register_endpoints()
        if enable_function_calling:
            self._add_function_calling_endpoints()
        logger.info(f"{server_name} initialized")

    @asynccontextmanager
    async def _lifespan(self, app: FastAPI):
        del app
        logger.info(f"Starting {self.app.title}...")
        await self.on_startup()
        self.status = ServerStatus.READY
        yield
        logger.info(f"Shutting down {self.app.title}...")
        self.status = ServerStatus.SHUTTING_DOWN
        await self._graceful_shutdown()
        await self.on_shutdown()

    async def on_startup(self) -> None:  # noqa: B027
        """Lifecycle hook called once on server startup."""

    async def on_shutdown(self) -> None:  # noqa: B027
        """Lifecycle hook called once on server shutdown after draining active requests."""

    def _configure_openapi_security(self) -> None:
        """Attach BearerAuth and ApiKeyAuth schemes to the OpenAPI schema."""

        def custom_openapi():
            if self.app.openapi_schema:
                return self.app.openapi_schema
            from fastapi.openapi.utils import get_openapi

            schema = get_openapi(
                title=self.app.title, version=self.app.version, description=self.app.description, routes=self.app.routes
            )
            schema.setdefault("components", {})["securitySchemes"] = {
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "bearerFormat": "API Key",
                    "description": "API key as Bearer token (`sk-...`)",
                },
                "ApiKeyAuth": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-API-Key",
                    "description": "API key in X-API-Key header",
                },
            }
            schema["security"] = [{"BearerAuth": []}, {"ApiKeyAuth": []}]
            self.app.openapi_schema = schema
            return schema

        self.app.openapi = custom_openapi

    def _setup_cors(self, origins: list[str] | None) -> None:
        resolved_origins = list(origins) if origins else ["*"]
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_origins,
            allow_credentials="*" not in resolved_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def _setup_middleware(self) -> None:
        self.app.add_middleware(RequestTrackingMiddleware, server=self)

    @property
    def _endpoints(self) -> list[EndpointConfig]:
        return [
            EndpointConfig(path=path, handler=getattr(self, attr), methods=[method], tags=[tag], summary=summary)
            for path, attr, method, tag, summary in _BASE_ROUTE_SPECS
        ]

    def _add_function_calling_endpoints(self) -> None:
        for path, handler, method, summary in (
            ("/v1/tools", self.list_tools, "GET", "List available tools/functions"),
            ("/v1/tools/execute", self.execute_tool, "POST", "Execute a tool/function call"),
        ):
            self.app.add_api_route(path=path, endpoint=handler, methods=[method], summary=summary, tags=["Tools"])

    def _register_endpoints(self) -> None:
        for ep in self._endpoints:
            self.app.add_api_route(
                path=ep.path,
                endpoint=ep.handler,
                methods=ep.methods,
                summary=ep.summary,
                tags=ep.tags,
                response_model=ep.response_model,
            )

    async def _graceful_shutdown(self) -> None:
        start = time.time()
        while self._active_requests and (time.time() - start) < 30:
            logger.info(f"Waiting for {len(self._active_requests)} active requests...")
            await asyncio.sleep(1)
        if self._active_requests:
            logger.warning(f"Force closing {len(self._active_requests)} active requests")
        self.thread_pool.shutdown(wait=True)
        with self._stream_pool_lock:
            stream_pool, self._stream_pool = self._stream_pool, None
        if stream_pool is not None:
            stream_pool.shutdown(wait=False, cancel_futures=True)
        logger.info("Thread pool shut down")

    def extract_tools(self, request: ChatCompletionRequest) -> list[dict] | None:
        """Extract normalized OpenAI-style tool definitions from ``request.tools`` or legacy ``request.functions``."""
        resolved: list[dict] = []
        for tool in request.tools or ():
            raw = _as_payload_dict(tool)
            if raw is None:
                continue
            if isinstance(fn := raw.get("function"), dict):
                resolved.append({"type": str(raw.get("type") or "function"), "function": fn})
            elif isinstance(raw.get("name"), str):
                resolved.append({"type": "function", "function": raw})

        if not resolved and request.functions:
            for func in request.functions:
                raw = _as_payload_dict(func)
                if raw is not None and isinstance(raw.get("name"), str):
                    resolved.append({"type": "function", "function": raw})
        return resolved or None

    def _mark_stream_failure(self) -> None:
        """Reconcile request counters when an SSE stream fails after HTTP 200 headers were sent."""
        if self.metrics.successful_requests > 0:
            self.metrics.successful_requests -= 1
        self.metrics.failed_requests += 1

    _compute_delta_text = staticmethod(compute_stream_delta_text)
    _build_responses_output_items = staticmethod(build_responses_output_items)
    _responses_assistant_message_from_output_items = staticmethod(responses_assistant_message_from_output_items)
    _build_responses_object = staticmethod(build_responses_object)
    _jsonify_tool_calls = staticmethod(jsonify_tool_calls)
    _coerce_stream_delta_message = staticmethod(coerce_stream_delta_message)

    @staticmethod
    def _required_generation_slots(server: tp.Any, count: int) -> tuple[int, int]:
        max_slots = int(getattr(server, "_max_generation_slots", 0) or 0)
        required = max(1, int(count))
        return max_slots, (min(required, max_slots) if max_slots > 0 else required)

    @staticmethod
    def _reject_overloaded(server: tp.Any, phase: str, max_slots: int, avail: int | None, **meta: tp.Any) -> tp.NoReturn:
        raw_req = meta.get("raw_request")
        client, headers = getattr(raw_req, "client", None), getattr(raw_req, "headers", None)
        status_val = getattr(server, "status", None)
        active_slots = max(0, max_slots - avail) if max_slots > 0 and avail is not None else None
        msg = getattr(server, "_overload_message", "Server is busy; please retry.")
        logger.warning(
            "Rejecting request with HTTP 503 (%s) because all generation slots are busy. "
            "endpoint=%s request_id=%s model=%s stream=%s client_host=%s client_port=%s "
            "forwarded_for=%s server_status=%s active_http_requests=%s "
            "max_generation_slots=%s available_generation_slots=%s active_generation_slots=%s "
            "overload_message=%s",
            phase,
            meta.get("endpoint"),
            meta.get("request_id"),
            meta.get("model"),
            meta.get("stream"),
            getattr(client, "host", None),
            getattr(client, "port", None),
            headers.get("x-forwarded-for") if headers is not None and hasattr(headers, "get") else None,
            getattr(status_val, "value", status_val),
            len(getattr(server, "_active_requests", ()) or ()),
            max_slots,
            avail,
            active_slots,
            msg,
        )
        raise HTTPException(status_code=HTTPStatus.SERVICE_UNAVAILABLE, detail=msg)

    def _check_generation_slot_capacity(self, *, count: int = 1, **meta: tp.Any) -> None:
        """Pre-flight check raising HTTP 503 when not enough generation slots are free."""
        if (queue := getattr(self, "_generation_slots", None)) is None:
            return
        max_slots, required = BaseInferenceApiServer._required_generation_slots(self, count)
        if queue.qsize() < required:
            BaseInferenceApiServer._reject_overloaded(self, "pre-flight", max_slots, queue.qsize(), **meta)

    @asynccontextmanager
    async def _acquire_generation_slot(self, *, count: int = 1, **meta: tp.Any) -> AsyncIterator[None]:
        """Acquire ``min(count, max_concurrent_generations)`` generation slots or raise HTTP 503."""
        if (queue := getattr(self, "_generation_slots", None)) is None:
            yield
            return
        max_slots, required = BaseInferenceApiServer._required_generation_slots(self, count)
        acquired: list[int] = []
        try:
            for _ in range(required):
                acquired.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            for token in acquired:
                try:
                    queue.put_nowait(token)
                except asyncio.QueueFull:
                    logger.warning("Generation slot queue overfilled while rolling back token")
            BaseInferenceApiServer._reject_overloaded(self, "acquire", max_slots, queue.qsize(), **meta)
        try:
            yield
        finally:
            for token in acquired:
                try:
                    queue.put_nowait(token)
                except asyncio.QueueFull:
                    logger.warning("Generation slot queue overfilled while releasing token")

    @staticmethod
    def _close_stream_queue(stream_queue: tp.Any) -> None:
        close = getattr(stream_queue, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.debug("Failed to close stream queue", exc_info=True)

    def _get_stream_pool(self) -> ThreadPoolExecutor:
        pool = self._stream_pool
        if pool is None:
            with self._stream_pool_lock:
                pool = self._stream_pool
                if pool is None:
                    pool = ThreadPoolExecutor(
                        max_workers=max(1, int(self._max_stream_producers)),
                        thread_name_prefix="stream-producer",
                    )
                    self._stream_pool = pool
        return pool

    def _start_stream_task(
        self, stream_fn: tp.Callable[[], Iterator[tp.Any]], on_abandon: tp.Callable[[], None] | None = None
    ) -> tp.Any:
        """Bridge a blocking engine iterator to an event-driven async queue on the stream-producer pool."""
        queue: queue_lib.Queue[tuple[str, tp.Any]] = queue_lib.Queue(maxsize=self.stream_queue_maxsize)
        closed, state_lock, waiter_lock = threading.Event(), threading.Lock(), threading.Lock()
        started = exhausted = aborted_on_close = False
        waiter: list[tuple[asyncio.AbstractEventLoop, asyncio.Event] | None] = [None]

        def _wake() -> None:
            with waiter_lock:
                reg = waiter[0]
            if reg is not None:
                try:
                    reg[0].call_soon_threadsafe(reg[1].set)
                except RuntimeError:
                    pass

        def _abandon() -> None:
            if on_abandon is not None:
                try:
                    on_abandon()
                except Exception:
                    logger.debug("Failed to abort abandoned stream", exc_info=True)

        class _AsyncStreamQueue:
            def __init__(self, producer_future: Future[None]) -> None:
                self._producer_future = producer_future

            async def get(self) -> tuple[str, tp.Any]:
                loop = asyncio.get_running_loop()
                with waiter_lock:
                    if waiter[0] is None or waiter[0][0] is not loop:
                        waiter[0] = (loop, asyncio.Event())
                    event = waiter[0][1]
                while True:
                    event.clear()
                    try:
                        return queue.get_nowait()
                    except queue_lib.Empty:
                        if closed.is_set():
                            return ("end", None)
                        try:
                            await asyncio.wait_for(event.wait(), timeout=1.0)
                        except TimeoutError:
                            continue

            def close(self) -> None:
                nonlocal aborted_on_close
                with state_lock:
                    closed.set()
                    notify = started and not exhausted and not aborted_on_close
                    aborted_on_close = aborted_on_close or notify
                if notify:
                    _abandon()
                while True:
                    try:
                        queue.get_nowait()
                    except queue_lib.Empty:
                        break
                _wake()

        def _enqueue(kind: str, payload: tp.Any) -> bool:
            while not closed.is_set():
                try:
                    queue.put((kind, payload), timeout=0.05)
                except queue_lib.Full:
                    continue
                _wake()
                return True
            return False

        def _producer() -> None:
            nonlocal started, exhausted
            iterator: tp.Any = None
            try:
                with state_lock:
                    if closed.is_set():
                        return
                    started = True
                iterator = stream_fn()
                while not closed.is_set():
                    try:
                        output = next(iterator)
                    except StopIteration:
                        with state_lock:
                            exhausted = True
                        break
                    if closed.is_set() or not _enqueue("data", output):
                        break
            except Exception as exc:
                exc.__stream_producer_traceback__ = traceback.format_exc()
                _enqueue("error", exc)
            finally:
                if closed.is_set() and started and not exhausted:
                    _abandon()
                if callable(close_it := getattr(iterator, "close", None)):
                    try:
                        close_it()
                    except Exception:
                        logger.debug("Failed to close stream iterator", exc_info=True)
                _enqueue("end", None)

        return _AsyncStreamQueue(self._get_stream_pool().submit(_producer))

    @staticmethod
    def _normalize_conversation_id(value: tp.Any) -> str | None:
        if isinstance(value, str):
            return value.strip() or None
        if isinstance(value, ConversationReference):
            raw = value.id or value.conversation_id or value.conversation
        elif isinstance(value, dict):
            raw = value.get("id") or value.get("conversation_id") or value.get("conversation")
        else:
            return None
        return raw.strip() or None if isinstance(raw, str) else None

    @staticmethod
    def _lru_set(store: OrderedDict[str, tp.Any], key: str, value: tp.Any, max_size: int) -> None:
        store[key] = value
        store.move_to_end(key)
        if max_size <= 0:
            store.clear()
        else:
            while len(store) > max_size:
                store.popitem(last=False)

    @staticmethod
    def _conversation_from_messages(
        messages: list[ChatMessage], assistant_turn: str | ChatMessage
    ) -> list[dict[str, tp.Any]]:
        last = (
            assistant_turn.model_dump(exclude_none=True)
            if isinstance(assistant_turn, ChatMessage)
            else {"role": "assistant", "content": assistant_turn}
        )
        return [*(m.model_dump(exclude_none=True) for m in messages), last]

    @staticmethod
    def _responses_reasoning_summary_requested(request: ResponsesRequest) -> bool:
        if isinstance(request.include, list) and any(
            isinstance(e, str) and ((n := e.strip().lower()) == "reasoning" or n.startswith("reasoning.summary"))
            for e in request.include
        ):
            return True
        reasoning = request.reasoning
        if isinstance(reasoning, bool):
            return reasoning
        if reasoning is not None and (summary := reasoning.summary) is not None:
            if isinstance(summary, bool):
                return summary
            if isinstance(summary, str):
                return summary.strip().lower() not in {"", "none", "off", "disabled", "false", "0", "null"}
        return True

    @staticmethod
    def _normalize_chat_message(message: ChatMessage) -> ChatMessage:
        if not isinstance(message.content, list):
            return message.model_copy(deep=True)
        parts: list[dict[str, tp.Any]] = []
        for part in message.content:
            if not isinstance(part, dict):
                parts.append({"type": "text", "text": str(part)})
                continue
            ptype = part.get("type")
            if ptype in {"input_text", "output_text"}:
                parts.append({"type": "text", "text": part.get("text", part.get("content", ""))})
            elif ptype == "text":
                parts.append({"type": "text", "text": part.get("text", "")})
            elif ptype == "input_image":
                if (img := part.get("image_url") or part.get("image") or part.get("url")) is not None:
                    parts.append({"type": "image_url", "image_url": img})
            elif ptype == "input_video":
                if (vid := part.get("video")) is not None:
                    parts.append({"type": "video", "video": vid})
            else:
                parts.append(part)
        return message.model_copy(update={"content": parts})

    @classmethod
    def _responses_payload_to_messages(
        cls, request: ResponsesRequest, *, include_instructions: bool = False
    ) -> list[ChatMessage]:
        """Convert an OpenAI Responses API payload into normalized chat messages."""
        msgs: list[ChatMessage] = []
        if include_instructions and isinstance(request.instructions, str) and request.instructions.strip():
            msgs.append(ChatMessage(role="system", content=request.instructions.strip()))
        if request.messages:
            return [*msgs, *(cls._normalize_chat_message(m) for m in request.messages)]
        val = request.input
        if isinstance(val, str):
            msgs.append(ChatMessage(role="user", content=val))
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, ChatMessage):
                    msgs.append(cls._normalize_chat_message(item))
                elif not isinstance(item, dict):
                    msgs.append(ChatMessage(role="user", content=str(item)))
                elif (itype := str(item.get("type", "")).strip().lower()) == "function_call":
                    raw_args = item.get("arguments", "")
                    args = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    call = {
                        "id": str(item.get("call_id") or item.get("id") or ""),
                        "type": "function",
                        "function": {"name": item.get("name", ""), "arguments": args},
                    }
                    if msgs and msgs[-1].role == "assistant" and msgs[-1].tool_calls:
                        msgs[-1].tool_calls.append(call)
                    else:
                        msgs.append(ChatMessage(role="assistant", content=None, tool_calls=[call]))
                elif itype == "function_call_output":
                    out = item.get("output", item.get("content", ""))
                    text = (
                        json.dumps(out, ensure_ascii=False)
                        if isinstance(out, dict | list)
                        else ("" if out is None else str(out))
                    )
                    cid = str(item.get("call_id") or item.get("tool_call_id") or item.get("id") or "")
                    msgs.append(ChatMessage(role="tool", content=text, tool_call_id=cid))
                elif itype == "message" or "role" in item:
                    msgs.append(
                        cls._normalize_chat_message(ChatMessage.model_validate({"role": "user", "content": "", **item}))
                    )
                elif itype in {"input_text", "output_text", "text"}:
                    msgs.append(ChatMessage(role="user", content=str(item.get("text", item.get("content", "")))))
                else:
                    msgs.append(ChatMessage(role="user", content=json.dumps(item, ensure_ascii=False)))
        elif val is not None:
            msgs.append(ChatMessage(role="user", content=str(val)))
        return msgs

    @staticmethod
    def _extract_responses_tools(
        request: ResponsesRequest,
    ) -> tuple[list[ToolDefinition | FunctionDefinition] | None, list[dict[str, tp.Any]] | None]:
        raw_tools = request.tools or request.functions
        if not raw_tools:
            return None, None
        tools_for_template: list[dict[str, tp.Any]] = []
        for tool in raw_tools:
            if isinstance(tool, ToolDefinition):
                tools_for_template.append(tool.model_dump(exclude_none=True))
            elif isinstance(tool, FunctionDefinition):
                payload = tool.model_dump(exclude_none=True)
                payload.pop("type", None)
                tools_for_template.append({"type": "function", "function": payload})
            elif (payload := _as_payload_dict(tool)) is not None:
                if isinstance(payload.get("function"), dict):
                    tools_for_template.append(payload)
                else:
                    tool_type = str(payload.pop("type", None) or "function")
                    tools_for_template.append({"type": tool_type, "function": payload})
        return list(raw_tools), tools_for_template or None

    def _infer_sequence_length_from_engine(self, engine: tp.Any | None = None) -> int:
        rc = getattr(engine, "runtime_config", None)
        max_len = getattr(rc, "max_model_len", None) if rc is not None else None
        if max_len:
            try:
                return int(max_len)
            except (TypeError, ValueError):
                pass
        return 128

    def _parse_responses_max_tokens(self, request: ResponsesRequest, engine: tp.Any | None) -> tuple[int, int | None]:
        raw = next(
            (v for v in (request.max_output_tokens, request.max_tokens, request.max_completion_tokens) if v is not None),
            None,
        )
        if raw is None:
            return self._infer_sequence_length_from_engine(engine), None
        try:
            parsed = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid max_output_tokens value: {raw!r}") from exc
        if parsed == -1:
            return self._infer_sequence_length_from_engine(engine), None
        if parsed <= 0:
            raise ValueError(f"max_output_tokens must be >= 1 or -1 (unlimited), got {parsed}.")
        return parsed, parsed

    @staticmethod
    def _create_sampling_params_from_responses(request: ResponsesRequest, max_tokens: int | None) -> SamplingParams:
        validated = validate_sampling_kwargs(
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            presence_penalty=request.presence_penalty,
            frequency_penalty=request.frequency_penalty,
            repetition_penalty=request.repetition_penalty,
            min_p=request.min_p,
            n=request.n,
        )
        return SamplingParams(max_tokens=max_tokens, stop=request.stop or [], **validated)

    @staticmethod
    def _sse_event(event: str, payload: BaseModel | dict[str, tp.Any]) -> str:
        payload_json = (
            payload.model_dump_json(exclude_none=True)
            if isinstance(payload, BaseModel)
            else json.dumps(payload, separators=(",", ":"))
        )
        return f"event: {event}\ndata: {payload_json}\n\n"

    async def _store_get(self, store: OrderedDict[str, tp.Any], client_method: str, key: str) -> tp.Any | None:
        if not self._enable_response_store:
            return None
        if self._response_store_client is not None:
            rec = await asyncio.to_thread(getattr(self._response_store_client, client_method), key)
            return copy.deepcopy(rec) if rec is not None else None
        async with self._response_store_lock:
            if (rec := store.get(key)) is None:
                return None
            store.move_to_end(key)
            return copy.deepcopy(rec)

    async def _store_put(
        self, store: OrderedDict[str, tp.Any], client_method: str, key: str, value: tp.Any, max_size: int
    ) -> None:
        if not self._enable_response_store:
            return
        stored = copy.deepcopy(value)
        if self._response_store_client is not None:
            await asyncio.to_thread(getattr(self._response_store_client, client_method), key, stored)
            return
        async with self._response_store_lock:
            self._lru_set(store, key, stored, max_size)

    async def _response_store_get_response(self, response_id: str) -> dict[str, tp.Any] | None:
        return await self._store_get(self._stored_responses, "get_response", response_id)

    async def _response_store_put_response(self, response_id: str, record: dict[str, tp.Any]) -> None:
        await self._store_put(self._stored_responses, "put_response", response_id, record, self._max_stored_responses)

    async def _response_store_get_conversation(self, conversation_id: str) -> list[dict[str, tp.Any]] | None:
        return await self._store_get(self._stored_conversations, "get_conversation", conversation_id)

    async def _response_store_put_conversation(self, conversation_id: str, history: list[dict[str, tp.Any]]) -> None:
        await self._store_put(
            self._stored_conversations, "put_conversation", conversation_id, history, self._max_stored_conversations
        )

    async def responses(self, request: ResponsesRequest, raw_request: Request) -> JSONResponse:
        del request, raw_request
        return create_error_response(
            HTTPStatus.NOT_IMPLEMENTED, "This server does not implement the OpenAI Responses API (/v1/responses)."
        )

    @abstractmethod
    async def chat_completions(
        self, request: ChatCompletionRequest, raw_request: Request
    ) -> ChatCompletionResponse | StreamingResponse | JSONResponse: ...

    @abstractmethod
    async def completions(
        self, request: CompletionRequest, raw_request: Request
    ) -> CompletionResponse | StreamingResponse | JSONResponse: ...

    @abstractmethod
    async def health_check(self, raw_request: Request) -> JSONResponse: ...

    @abstractmethod
    async def get_metrics(self, raw_request: Request) -> JSONResponse: ...

    @abstractmethod
    async def list_models(self, raw_request: Request) -> JSONResponse: ...

    @abstractmethod
    async def get_model(self, model_id: str, raw_request: Request) -> JSONResponse: ...

    @abstractmethod
    async def list_tools(self, raw_request: Request) -> JSONResponse: ...

    @abstractmethod
    async def execute_tool(self, request: Request) -> JSONResponse: ...

    @abstractmethod
    def _create_sampling_params(self, request: ChatCompletionRequest | CompletionRequest) -> SamplingParams: ...

    def _determine_finish_reason(self, tokens_generated: int, max_tokens: float, text: str) -> str:
        del text
        return "length" if tokens_generated >= max_tokens else "stop"

    async def _count_tokens_async(self, content: str, model_name: str | None = None) -> int:
        return await asyncio.get_running_loop().run_in_executor(
            self.thread_pool, self._count_tokens, content, model_name
        )

    @abstractmethod
    def _count_tokens(self, content: str, model_name: str | None = None) -> int: ...

    def run(
        self,
        host: str = "0.0.0.0",
        port: int = 11556,
        workers: int = 1,
        log_level: str = "info",
        ssl_keyfile: str | None = None,
        ssl_certfile: str | None = None,
        reload: bool = False,
    ) -> None:
        """Launch the FastAPI application via uvicorn."""
        cfg: dict[str, tp.Any] = {
            "app": self.app,
            "host": host,
            "port": port,
            "workers": 1 if reload else workers,
            "log_level": log_level,
            "timeout_keep_alive": TIMEOUT_KEEP_ALIVE,
            "reload": reload,
            "server_header": False,
            "date_header": True,
            **({"ssl_keyfile": ssl_keyfile, "ssl_certfile": ssl_certfile} if ssl_keyfile and ssl_certfile else {}),
        }
        try:
            import uvloop

            asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
            logger.info("Using uvloop for enhanced performance")
        except ImportError:
            logger.info("uvloop not available, using default event loop")
        uvicorn.run(**cfg)

    fire = run


class InferenceEngineAdapter(ABC):
    """Minimal adapter contract bridging :class:`BaseInferenceApiServer` to an inference engine."""

    @abstractmethod
    async def generate(
        self, prompts: str | list[str], sampling_params: SamplingParams, stream: bool = False
    ) -> list[ReturnSample] | AsyncGenerator[list[ReturnSample], None]: ...

    @abstractmethod
    def count_tokens(self, content: str) -> int: ...

    @abstractmethod
    def get_model_info(self) -> dict[str, tp.Any]: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def processor(self) -> tp.Any: ...
