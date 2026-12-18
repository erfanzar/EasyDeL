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

"""FastAPI OpenAI- and Anthropic-compatible API server for eSurge inference engines."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import threading
import time
import traceback
import typing as tp
import uuid
from collections.abc import AsyncGenerator, Iterator, Sequence
from http import HTTPStatus

import anyio
from eformer.loggings import get_logger
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import ProcessorMixin

from easydel.workers.esurge.auth import (
    ApiKeyRole,
    EnhancedApiKeyManager,
    InvalidApiKey,
    PermissionDenied,
    QuotaExceeded,
    RateLimitExceeded,
)
from easydel.workers.esurge.auth.credentials import api_key_from_headers

from ...inference_engine_interface import (
    BaseInferenceApiServer,
    EndpointConfig,
    InferenceEngineAdapter,
    ServerStatus,
    create_error_response,
    validate_sampling_kwargs,
)
from ...openai_api_modules import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    DeltaMessage,
    ResponsesRequest,
    UsageInfo,
)
from ...sampling_params import SamplingParams
from ...stream_protocol import StreamEventFrame
from ...typed_models import ResponseCompletedEvent, ResponsesFinalizationOptions, ResponsesOutputItem, ResponsesResponse
from ..engine.chat_templating import normalize_stop_sequences
from ..esurge_engine import RequestOutput, eSurge
from ..metrics import get_metrics_collector, initialize_metrics
from ._streaming import (
    ChatSSECodec,
    CompletionSSECodec,
    ResponsesSSECodec,
    StreamingEndpointDriver,
    _AdmissionStream,  # noqa: F401
    _AdmissionStreamingResponse,
    _fast_json_dumps,  # noqa: F401
)
from .anthropic_endpoints import AnthropicEndpointsMixin
from .auth_endpoints import AuthEndpointsMixin

logger = get_logger("eSurgeApiServer")

__all__ = (
    "RefineChatRequestFn",
    "RefineSamplingParamsFn",
    "ServerStatus",
    "create_error_response",
    "eSurgeAdapter",
    "eSurgeApiServer",
)

_UNSET: tp.Any = object()
_METRICS_WINDOW_S = 300.0
_MEDIA_REFERENCE_FIELDS = ("image", "image_url", "input_image", "video", "video_url", "input_video")
_ENGINE_SURFACE = ("generate", "stream", "chat", "abort_request", "tokenizer", "max_model_len", "max_num_seqs")

# ``/v1/admin/keys/stats`` MUST precede ``/v1/admin/keys/{key_id}`` so Starlette matches the literal path first.
_ADMIN_ROUTE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("/v1/admin/keys", "create_api_key_endpoint", "POST", "Create a new API key."),
    ("/v1/admin/keys", "list_api_keys_endpoint", "GET", "List API key metadata."),
    ("/v1/admin/keys/stats", "get_api_key_stats_endpoint", "GET", "Aggregate API key stats."),
    ("/v1/admin/keys/{key_id}", "get_api_key_endpoint", "GET", "Get API key metadata."),
    ("/v1/admin/keys/{key_id}", "update_api_key_endpoint", "PATCH", "Update an API key."),
    ("/v1/admin/keys/{key_id}/revoke", "revoke_api_key_endpoint", "DELETE", "Revoke an API key."),
    ("/v1/admin/keys/{key_id}/suspend", "suspend_api_key_endpoint", "POST", "Suspend an API key."),
    ("/v1/admin/keys/{key_id}/reactivate", "reactivate_api_key_endpoint", "POST", "Reactivate a suspended key."),
    ("/v1/admin/keys/{key_id}", "delete_api_key_endpoint", "DELETE", "Delete an API key permanently."),
    ("/v1/admin/keys/{key_id}/rotate", "rotate_api_key_endpoint", "POST", "Rotate an API key secret."),
    ("/v1/admin/audit-logs", "get_audit_logs_endpoint", "GET", "Retrieve auth audit logs."),
)

RefineSamplingParamsFn = tp.Callable[
    [SamplingParams, ChatCompletionRequest | CompletionRequest, "eSurge"],
    SamplingParams | None,
]
RefineChatRequestFn = tp.Callable[[ChatCompletionRequest], ChatCompletionRequest | None]


def _collect_string_references(value: tp.Any, out: list[str]) -> None:
    """Recursively collect string media references from strings, URL mappings, and nested sequences."""
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for key in ("url", "image_url", "video_url"):
            if key in value:
                _collect_string_references(value[key], out)
    elif isinstance(value, list | tuple):
        for element in value:
            _collect_string_references(element, out)


def _coerce_optional_bool(value: tp.Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


async def _await_shielded(pending: asyncio.Future[tp.Any], *, reraise_cancel: bool = False) -> None:
    """Drain ``pending`` inside a shielded cancel scope so slots stay held until unwind completes."""
    cancellation: asyncio.CancelledError | None = None
    with anyio.CancelScope(shield=True):
        while not pending.done():
            try:
                await asyncio.shield(pending)
                break
            except asyncio.CancelledError as exc:
                if pending.cancelled():
                    if reraise_cancel:
                        raise
                    break
                cancellation = exc
            except Exception:
                if reraise_cancel:
                    raise
                break
    if reraise_cancel and cancellation is not None:
        raise cancellation


class eSurgeAdapter(InferenceEngineAdapter):
    """Adapter bridging an :class:`eSurge` engine instance to :class:`BaseInferenceApiServer`."""

    def __init__(self, esurge_instance: eSurge, model_name: str):
        self.esurge = esurge_instance
        self._model_name = model_name

    async def generate(
        self, prompts: str | list[str], sampling_params: SamplingParams, stream: bool = False
    ) -> list[RequestOutput] | AsyncGenerator[RequestOutput, None]:
        if stream:
            raise NotImplementedError()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.esurge.generate, prompts, sampling_params, None, False)

    def count_tokens(self, content: str) -> int:
        return len(self.esurge.tokenizer(content)["input_ids"])

    def get_model_info(self) -> dict[str, tp.Any]:
        return {
            "name": self._model_name,
            "type": "esurge",
            "max_model_len": self.esurge.max_model_len,
            "max_num_seqs": self.esurge.max_num_seqs,
        }

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def processor(self) -> tp.Any:
        return self.esurge.tokenizer


class eSurgeApiServer(BaseInferenceApiServer, AuthEndpointsMixin, AnthropicEndpointsMixin):
    """OpenAI- and Anthropic-compatible FastAPI server exposing one or more eSurge engines."""

    def __init__(
        self,
        esurge_map: dict[str, eSurge] | eSurge,
        oai_like_processor: bool = True,
        enable_function_calling: bool = True,
        require_api_key: bool = False,
        admin_key: str | None = None,
        enable_audit_logging: bool = True,
        max_audit_entries: int = 10000,
        storage_dir: str | None = None,
        enable_persistence: bool = True,
        auto_save_interval: float = 60.0,
        auth_worker_client: tp.Any | None = None,
        response_store_worker_client: tp.Any | None = None,
        max_concurrent_generations: int | None = None,
        overload_message: str = "Server is busy, please try again later",
        extra_stops: str | list[str] | None = None,
        refine_sampling_params: RefineSamplingParamsFn | None = None,
        refine_chat_request: RefineChatRequestFn | None = None,
        enable_response_store: bool = True,
        default_store_responses: bool = True,
        max_stored_responses: int = 10_000,
        max_stored_conversations: int = 1_000,
        allow_local_media_paths: bool = False,
        **kwargs,
    ) -> None:
        if not isinstance(esurge_map, dict):
            esurge_map = {getattr(esurge_map, "esurge_name", None) or "esurge": esurge_map}

        self.esurge_map = esurge_map
        self.adapters: dict[str, eSurgeAdapter] = {}
        for name, esurge in esurge_map.items():
            if missing := [attr for attr in _ENGINE_SURFACE if not hasattr(esurge, attr)]:
                raise TypeError(f"Value for key '{name}' does not expose the eSurge engine surface; missing: {missing}")
            coordinator = getattr(esurge, "_step_coordinator", None)
            if coordinator is not None and not getattr(coordinator, "is_leader", True):
                raise ValueError(
                    f"Model '{name}' is a step-coordination worker rank "
                    f"{getattr(coordinator, 'rank', '?')}; only the leader rank can run eSurgeApiServer."
                )
            if isinstance(esurge, eSurge):
                self._reject_uncoordinated_multihost(name, esurge, coordinator)
            self.adapters[name] = eSurgeAdapter(esurge, name)

        self.oai_like_processor, self._allow_local_media_paths = oai_like_processor, bool(allow_local_media_paths)
        self._refine_sampling_params_callback, self._refine_chat_request_callback = (
            refine_sampling_params,
            refine_chat_request,
        )
        self._extra_stops = self._normalize_stop_sequences(extra_stops)
        try:
            esurge_max_concurrency = min(self._resolve_esurge_runtime_request_cap(e) for e in esurge_map.values())
        except (AttributeError, TypeError, ValueError) as e:
            raise ValueError(
                "Loaded eSurge instances must expose a positive runtime request cap or `max_num_seqs`."
            ) from e
        if esurge_max_concurrency <= 0:
            raise ValueError("Loaded eSurge instances must expose a positive runtime request cap or `max_num_seqs`.")

        try:
            max_slots = max(
                0, int(esurge_max_concurrency if max_concurrent_generations is None else max_concurrent_generations)
            )
        except (TypeError, ValueError):
            max_slots = 0
        self._resolved_generation_slot_cap = max_slots
        kwargs["max_workers"] = esurge_max_concurrency * 2
        if get_metrics_collector() is None:
            initialize_metrics(enable_detailed_logging=False)

        self._require_api_key = bool(require_api_key)
        if auth_worker_client is not None:
            self.auth_manager = auth_worker_client
            logger.info("Using ZMQ auth worker for authentication")
        else:
            self.auth_manager = EnhancedApiKeyManager(
                require_api_key=require_api_key,
                admin_key=admin_key,
                enable_audit_logging=enable_audit_logging,
                max_audit_entries=max_audit_entries,
                storage_dir=storage_dir,
                enable_persistence=enable_persistence,
                auto_save=enable_persistence,
                save_interval=auto_save_interval,
            )
            desc = (
                f"persistent storage at: {storage_dir or '~/.cache/esurge-auth'}"
                if enable_persistence
                else "in-memory only"
            )
            logger.info(f"Enhanced authentication system initialized ({desc})")

        super().__init__(
            server_name="EasyDeL eSurge API Server",
            server_description="High-performance eSurge inference server with OpenAI compatibility",
            enable_function_calling=enable_function_calling,
            max_concurrent_generations=max_slots,
            overload_message=overload_message,
            enable_response_store=enable_response_store,
            default_store_responses=default_store_responses,
            max_stored_responses=max_stored_responses,
            max_stored_conversations=max_stored_conversations,
            response_store_client=response_store_worker_client,
            **kwargs,
        )

    async def on_startup(self) -> None:
        logger.info(f"Loaded {len(self.adapters)} eSurge models")
        for name in self.adapters:
            logger.info(f"  - {name}")
        logger.info("eSurge API Server is ready")

    async def on_shutdown(self) -> None:
        logger.info("eSurge API Server shutting down")
        self.status = ServerStatus.SHUTTING_DOWN
        self.auth_manager.flush()
        logger.info("eSurge API Server shutdown complete")

    def _get_adapter(self, model_name: str) -> eSurgeAdapter:
        adapter = self.adapters.get(model_name)
        if adapter is None:
            raise HTTPException(
                status_code=404, detail=f"Model '{model_name}' not found. Available: {list(self.adapters.keys())}"
            )
        return adapter

    def _peek_esurge(self, model_name: str | None) -> eSurge | None:
        adapters = getattr(self, "adapters", None)
        adapter = adapters.get(model_name) if (model_name and isinstance(adapters, dict)) else None
        return adapter.esurge if adapter is not None else None

    def _count_tokens(self, content: str, model_name: str | None = None) -> int:
        adapter = self._get_adapter(model_name) if model_name else next(iter(self.adapters.values()))
        return adapter.count_tokens(content)

    def generate_api_key(self, name: str, role: tp.Any = None, **kwargs) -> tuple[str, tp.Any]:
        """Create and register a new API key via the configured auth manager."""
        return self.auth_manager.generate_api_key(name=name, role=ApiKeyRole.USER if role is None else role, **kwargs)

    def _extract_api_key(self, raw_request: Request) -> str | None:
        return api_key_from_headers(raw_request.headers)

    def _auth_system_enabled(self) -> bool:
        if getattr(self, "_require_api_key", False):
            return True
        manager = getattr(self, "auth_manager", None)
        if manager is None:
            return False
        enabled = getattr(manager, "enabled", None)
        if enabled is not None:
            return bool(enabled)
        return True if hasattr(manager, "authorize_request") else self._require_api_key

    def _authorize_request(
        self,
        raw_request: Request,
        endpoint: str | None = None,
        model: str | None = None,
        requested_tokens: int = 0,
        stream: bool = False,
        uses_tools: bool = False,
        reconcile_immediately: bool | None = None,
    ) -> str | None:
        """Authorize a request against RBAC, rate-limit, quota, and model/endpoint policies."""
        if not self._auth_system_enabled():
            return None
        if getattr(self, "auth_manager", None) is None:
            raise HTTPException(status_code=401, detail="Missing or invalid API key")

        raw_key = self._extract_api_key(raw_request)
        candidate = raw_key.strip() if isinstance(raw_key, str) else ""
        if candidate:
            reservation_id = uuid.uuid4().hex
            try:
                metadata = self.auth_manager.authorize_request(
                    raw_key=candidate,
                    ip_address=raw_request.client.host if raw_request.client else None,
                    endpoint=endpoint,
                    model=model,
                    requested_tokens=requested_tokens,
                    stream=stream,
                    uses_tools=uses_tools,
                    reservation_id=reservation_id,
                )
            except (RateLimitExceeded, QuotaExceeded) as e:
                raise HTTPException(status_code=429, detail=str(e)) from e
            except InvalidApiKey as e:
                raise HTTPException(status_code=401, detail=str(e)) from e
            except PermissionDenied as e:
                raise HTTPException(status_code=403, detail=str(e)) from e

            raw_request.state.api_key = candidate
            raw_request.state.api_key_metadata = metadata
            raw_request.state.auth_reservation_id = reservation_id
            raw_request.state.auth_reservation_completed = False
            if (model is None) if reconcile_immediately is None else bool(reconcile_immediately):
                self._record_api_key_usage(raw_request, 0, 0)
            return candidate

        if bool(getattr(self, "_require_api_key", False)) or bool(getattr(self.auth_manager, "require_api_key", False)):
            raise HTTPException(status_code=401, detail="Missing or invalid API key")
        return None

    def _authorize_endpoint(self, raw_request: Request, **kwargs: tp.Any) -> str | None:
        """Invoke ``_authorize_request`` while supporting legacy single-arg test overrides."""
        auth = self._authorize_request
        if getattr(auth, "__func__", None) is eSurgeApiServer._authorize_request:
            return auth(raw_request, **kwargs)
        try:
            params = inspect.signature(auth).parameters
        except (TypeError, ValueError):
            return auth(raw_request, **kwargs)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return auth(raw_request, **kwargs)
        return auth(raw_request, **{k: v for k, v in kwargs.items() if k in params})

    def _request_auth_metadata(self, raw_request: Request | None) -> tp.Any | None:
        state = getattr(raw_request, "state", None)
        return getattr(state, "api_key_metadata", None) if state is not None else None

    def _is_privileged_metrics_caller(self, raw_request: Request | None) -> bool:
        if not self._auth_system_enabled():
            return True
        metadata = self._request_auth_metadata(raw_request)
        if metadata is None:
            return False
        role = getattr(metadata, "role", None)
        return role == ApiKeyRole.ADMIN or getattr(role, "value", None) == ApiKeyRole.ADMIN.value

    def _allowed_models_for_request(self, raw_request: Request | None) -> set[str] | None:
        if not self._auth_system_enabled():
            return None
        metadata = self._request_auth_metadata(raw_request)
        permissions = getattr(metadata, "permissions", None) if metadata is not None else None
        allowed = getattr(permissions, "allowed_models", None) if permissions is not None else None
        return set(allowed) if allowed is not None else None

    @staticmethod
    def _response_store_owner_id(raw_request: Request | None) -> str | None:
        state = getattr(raw_request, "state", None)
        if state is None:
            return None
        key_id = getattr(getattr(state, "api_key_metadata", None), "key_id", None)
        if isinstance(key_id, str) and key_id:
            return key_id
        api_key = getattr(state, "api_key", None)
        if isinstance(api_key, str) and api_key:
            return f"keyhash:{hashlib.sha256(api_key.encode('utf-8')).hexdigest()}"
        return None

    @staticmethod
    def _scoped_conversation_store_key(conversation_id: str, owner_key_id: str | None) -> str:
        return f"owner:{owner_key_id}:{conversation_id}" if owner_key_id is not None else f"anon:{conversation_id}"

    @staticmethod
    def _resolved_tool_call_visible_text(completion: tp.Any | None, output: tp.Any | None = None) -> str | None:
        text = getattr(completion, "text", "") or "" if completion is not None else ""
        raw_text = getattr(completion, "raw_text", None) if completion is not None else None
        if not text and output is not None:
            text = getattr(output, "accumulated_text", "") or ""
        if raw_text is None and output is not None:
            raw_text = getattr(output, "raw_accumulated_text", None) or None
        return text if (raw_text is not None and text) else None

    async def _run_in_thread_with_cancel_abort(
        self,
        fn: tp.Callable[[], tp.Any],
        *,
        abort_fn: tp.Callable[[], None],
        on_cancelled_result: tp.Callable[[tp.Any], None] | None = None,
    ) -> tp.Any:
        """Execute blocking engine work in the thread pool and hold slots until cancellation unwinds."""
        executor = getattr(self, "thread_pool", None)
        cf_future = executor.submit(fn) if executor is not None else None
        pending = (
            asyncio.wrap_future(cf_future)
            if cf_future is not None
            else asyncio.get_running_loop().run_in_executor(None, fn)
        )
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            if cf_future is not None and cf_future.cancel():
                raise
            abort_fn()
            await _await_shielded(pending)
            if pending.done() and not pending.cancelled() and on_cancelled_result is not None:
                with contextlib.suppress(Exception):
                    if (result := pending.result()) is not None:
                        on_cancelled_result(result)
            raise

    @staticmethod
    def _request_uses_tools(request: tp.Any) -> bool:
        if getattr(request, "tools", None) or getattr(request, "functions", None):
            return True
        return any(
            choice is not None and choice != "none"
            for choice in (getattr(request, "tool_choice", None), getattr(request, "function_call", None))
        )

    def _record_api_key_usage(self, raw_request: Request | None, prompt_tokens: int, completion_tokens: int) -> None:
        if raw_request is None:
            return
        api_key = getattr(raw_request.state, "api_key", None)
        if not api_key or getattr(raw_request.state, "auth_reservation_completed", False):
            return
        self.auth_manager.record_usage(
            api_key,
            prompt_tokens,
            completion_tokens,
            reservation_id=getattr(raw_request.state, "auth_reservation_id", None),
        )
        raw_request.state.auth_reservation_completed = True

    def _observe_api_key_stream_usage(
        self, raw_request: Request, prompt_tokens: int, completion_tokens: int, *, usage_key: str = "stream"
    ) -> None:
        state = getattr(raw_request, "state", None)
        if state is None:
            return
        with getattr(state, "auth_stream_lock", contextlib.nullcontext()):
            children = getattr(state, "auth_stream_children", None)
            if children is None:
                children = state.auth_stream_children = {}
            prev = children.get(usage_key, (0, 0))
            children[usage_key] = (max(prev[0], int(prompt_tokens)), max(prev[1], int(completion_tokens)))
            state.auth_stream_usage = tuple(sum(c[i] for c in children.values()) for i in range(2))

    def _observe_stream_outputs(
        self, outputs: Iterator[tp.Any], raw_request: Request, *, usage_key: str = "stream"
    ) -> Iterator[tp.Any]:
        iterator = iter(outputs)
        try:
            for output in iterator:
                if isinstance(output, RequestOutput):
                    self._observe_api_key_stream_usage(
                        raw_request,
                        self._prompt_token_count_from_output(output),
                        int(output.num_generated_tokens or 0),
                        usage_key=usage_key,
                    )
                elif isinstance(output, ChatCompletionStreamResponse) and output.usage is not None:
                    self._observe_api_key_stream_usage(
                        raw_request, output.usage.prompt_tokens or 0, output.usage.completion_tokens or 0
                    )
                elif isinstance(output, StreamEventFrame) and isinstance(output.payload, ResponseCompletedEvent):
                    if (usage := output.payload.response.usage) is not None:
                        self._observe_api_key_stream_usage(raw_request, usage.input_tokens, usage.output_tokens)
                yield output
        finally:
            if (close := getattr(iterator, "close", None)) is not None:
                close()

    def _start_observed_stream_task(
        self,
        stream_fn: tp.Callable[[], Iterator[tp.Any]],
        on_abandon: tp.Callable[[], None],
        raw_request: Request,
        *,
        usage_key: str = "stream",
    ) -> tp.Any:
        return self._start_stream_task(
            lambda: self._observe_stream_outputs(stream_fn(), raw_request, usage_key=usage_key), on_abandon
        )

    async def _close_stream_queue_and_wait(self, queue: tp.Any) -> None:
        self._close_stream_queue(queue)
        if (producer := getattr(queue, "_producer_future", None)) is not None:
            await _await_shielded(asyncio.wrap_future(producer), reraise_cancel=True)

    def _stream_usage_callback_kwargs(self, stream_fn: tp.Callable, raw_request: Request) -> dict[str, tp.Any]:
        try:
            params = inspect.signature(stream_fn).parameters
        except (TypeError, ValueError):
            return {}
        if "usage_callback" not in params:
            return {}
        return {"usage_callback": lambda p, c: self._observe_api_key_stream_usage(raw_request, p, c)}

    def _release_api_key_reservation(self, raw_request: Request | None) -> None:
        state = getattr(raw_request, "state", None)
        reservation_id = getattr(state, "auth_reservation_id", None)
        if reservation_id is None or getattr(state, "auth_reservation_completed", False):
            return
        if (completed_usage := getattr(state, "auth_stream_usage", None)) is not None:
            self._record_api_key_usage(raw_request, *completed_usage)
            return
        self.auth_manager.release_reservation(state.api_key, reservation_id=reservation_id)
        state.auth_reservation_completed = True

    def _track_api_key_stream(self, response: StreamingResponse, raw_request: Request) -> StreamingResponse:
        state = getattr(raw_request, "state", None)
        if state is None:
            return response
        state.auth_stream_lock = threading.RLock()
        return _AdmissionStreamingResponse(response, lambda: self._release_api_key_reservation(raw_request))

    def _infer_sequence_length_from_engine(self, esurge: eSurge | None) -> int:
        for candidate in (
            esurge,
            getattr(next(iter(self.adapters.values()), None), "esurge", None) if self.adapters else None,
        ):
            if candidate is not None and (max_len := getattr(candidate, "max_model_len", None)):
                try:
                    return int(max_len)
                except (TypeError, ValueError):
                    pass
        return 128

    @staticmethod
    def _get_engine_tool_parser(esurge: eSurge) -> str | None:
        engine_name = getattr(esurge, "tool_parser", None)
        return engine_name.strip() or None if isinstance(engine_name, str) else None

    @staticmethod
    def _example_tool_definitions() -> list[dict[str, tp.Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "example_function",
                    "description": "An example function for demonstration",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "param1": {"type": "string", "description": "First parameter"},
                            "param2": {"type": "number", "description": "Second parameter"},
                        },
                        "required": ["param1"],
                    },
                },
            }
        ]

    def _create_tools_response(self, *, allowed_models: set[str] | None = None) -> dict[str, tp.Any]:
        tools_by_model: dict[str, dict[str, tp.Any]] = {}
        for model_name, adapter in self.adapters.items():
            if allowed_models is not None and model_name not in allowed_models:
                continue
            tool_parser = self._get_engine_tool_parser(adapter.esurge) if self.enable_function_calling else None
            tools_by_model[model_name] = {
                "tools": self._example_tool_definitions(),
                "tool_parser": tool_parser,
                "formats_supported": [tool_parser] if tool_parser else [],
                "parallel_calls": True,
            }
        return {"models": tools_by_model, "default_format": "openai"}

    @staticmethod
    def _create_tool_execution_placeholder_response() -> JSONResponse:
        return JSONResponse(
            {
                "error": {
                    "message": "Tool execution endpoint is a placeholder. Implement based on your needs.",
                    "type": HTTPStatus.NOT_IMPLEMENTED.name,
                }
            },
            status_code=HTTPStatus.NOT_IMPLEMENTED.value,
        )

    def _ensure_request_max_tokens(
        self, request: ChatCompletionRequest | CompletionRequest, esurge: eSurge | None = None
    ) -> int:
        raw = getattr(request, "max_completion_tokens", None)
        if raw is None:
            raw = getattr(request, "max_tokens", None)
        parsed: int | None = None
        if raw is not None:
            with contextlib.suppress(TypeError, ValueError):
                candidate = int(raw)
                if candidate >= 0:
                    parsed = candidate
        if parsed is not None:
            with contextlib.suppress(AttributeError, ValueError):
                request._auto_max_tokens = False
            return parsed
        inferred = self._infer_sequence_length_from_engine(esurge)
        with contextlib.suppress(AttributeError, ValueError):
            request.max_tokens = inferred
        with contextlib.suppress(AttributeError, ValueError):
            request._auto_max_tokens = True
        return inferred

    def _prepare_sampling_params(
        self, request: ChatCompletionRequest | CompletionRequest, esurge: eSurge
    ) -> SamplingParams:
        sampling_params = self._create_sampling_params(request)
        if self._refine_sampling_params_callback:
            if (refined := self._refine_sampling_params_callback(sampling_params, request, esurge)) is not None:
                sampling_params = refined
        return self._apply_extra_stops_to_sampling_params(sampling_params)

    @staticmethod
    def _stream_debug_preview(text: tp.Any, *, max_chars: int = 160) -> str | None:
        if not isinstance(text, str):
            return None
        escaped = text.replace("\n", "\\n").replace("\r", "\\r")
        return escaped if len(escaped) <= max_chars else f"{escaped[:max_chars]}..."

    @staticmethod
    def _stream_debug_len(value: tp.Any) -> int | None:
        return len(value) if isinstance(value, str | list | tuple | dict) else None

    async def _abort_non_stream_request_on_disconnect(
        self,
        *,
        raw_request: Request,
        esurge: eSurge,
        request_id: str | Sequence[str],
        endpoint: str,
        model: str | None,
        done_event: asyncio.Event,
        poll_interval_s: float = 0.1,
    ) -> None:
        target_ids = [request_id] if isinstance(request_id, str) else list(request_id)
        disconnect_logged = False
        while not done_event.is_set():
            try:
                disconnected = await raw_request.is_disconnected()
            except Exception:
                disconnected = False
            if disconnected:
                if not disconnect_logged:
                    client = getattr(raw_request, "client", None)
                    logger.warning(
                        "Client disconnected during non-stream request; attempting abort until completion. "
                        "endpoint=%s request_id=%s model=%s client_host=%s client_port=%s",
                        endpoint,
                        request_id,
                        model,
                        getattr(client, "host", None),
                        getattr(client, "port", None),
                    )
                    disconnect_logged = True
                for target_id in target_ids:
                    with contextlib.suppress(Exception):
                        esurge.abort_request(target_id)
            await asyncio.sleep(poll_interval_s)

    @staticmethod
    def _abort_request_after_handler_cancel(
        *, esurge: eSurge, request_id: str, endpoint: str, model: str | None
    ) -> None:
        logger.warning(
            "HTTP handler cancelled; aborting engine request. endpoint=%s request_id=%s model=%s",
            endpoint,
            request_id,
            model,
        )
        with contextlib.suppress(Exception):
            esurge.abort_request(request_id)

    @classmethod
    def _build_stream_debug_context(cls, **kw: tp.Any) -> dict[str, tp.Any]:
        """Build a size-bounded diagnostic dict for streaming failures."""
        obs = kw.get("output") or kw.get("last_output")
        primary = obs.outputs[0] if (obs is not None and obs.outputs) else None
        tools, messages, err, dm = kw.get("tools"), kw.get("messages"), kw.get("stream_error"), kw.get("delta_message")
        tname = lambda v: type(v).__name__ if v is not None else None  # noqa: E731
        dlen, dprev = cls._stream_debug_len, cls._stream_debug_preview
        raw_keys = "endpoint request_id model queue_kind disconnected saw_tool_call_delta saw_function_call_delta"
        type_keys = "tools messages stream_error raw_delta_message delta_message delta_tool_calls_raw delta_text"
        len_keys = (
            "tools messages delta_tool_calls_raw delta_text previous_text current_text "
            "previous_token_ids current_token_ids delta_token_ids"
        )
        ctx: dict[str, tp.Any] = {
            **{k: kw.get(k) for k in raw_keys.split()},
            **{f"{k}_type": tname(kw.get(k)) for k in type_keys.split()},
            **{f"{k}_len": dlen(kw.get(k)) for k in len_keys.split()},
            **{f"{k}_preview": dprev(kw.get(k)) for k in ("delta_text", "previous_text", "current_text")},
            "first_tool_type": type(tools[0]).__name__ if isinstance(tools, list) and tools else None,
            "stream_error_message": str(err) if err is not None else None,
        }
        if isinstance(dm, DeltaMessage):
            ctx.update(
                delta_message_content_type=tname(dm.content),
                delta_message_content_len=dlen(dm.content),
                delta_message_content_preview=dprev(dm.content),
                delta_message_tool_calls_type=tname(dm.tool_calls),
                delta_message_tool_calls_len=dlen(dm.tool_calls),
                delta_message_reasoning_len=dlen(dm.reasoning_content),
            )
        if obs is not None:
            out_fields = (
                ("accumulated_text", "accumulated_text"),
                ("delta_text", "delta_text"),
                ("reasoning", "reasoning_content"),
                ("delta_reasoning", "delta_reasoning_content"),
            )
            ctx.update(
                output_request_id=obs.request_id,
                output_finished=obs.finished,
                output_num_generated_tokens=int(obs.num_generated_tokens or 0),
                **{f"output_{k}_len": dlen(getattr(obs, a)) for k, a in out_fields},
                output_tool_calls_type=tname(obs.tool_calls) if obs.tool_calls else None,
                output_delta_tool_calls_type=tname(obs.delta_tool_calls) if obs.delta_tool_calls else None,
                output_primary_token_ids_len=dlen(primary.token_ids) if primary is not None else None,
            )
        if isinstance(tb := getattr(err, "__stream_producer_traceback__", None), str):
            ctx["stream_error_producer_traceback"] = tb if len(tb) <= 6000 else f"{tb[:6000]}..."
        if isinstance(messages, list) and messages:
            if isinstance(first := messages[0], dict):
                ctx["first_message_role"] = first.get("role")
                ctx["first_message_content_type"] = tname(first.get("content")) if "content" in first else None
            for msg in messages:
                if (
                    isinstance(msg, dict)
                    and isinstance(tcs := msg.get("tool_calls"), list)
                    and tcs
                    and isinstance(tcs[0], dict)
                ):
                    ctx["message_tool_calls_type"], ctx["message_tool_calls_len"] = type(tcs).__name__, len(tcs)
                    if isinstance(fn := tcs[0].get("function"), dict):
                        ctx["message_tool_call_arguments_type"] = type(fn.get("arguments")).__name__
                        ctx["message_tool_call_arguments_len"] = dlen(fn.get("arguments"))
                    break
        return ctx

    _normalize_stop_sequences = staticmethod(normalize_stop_sequences)

    @staticmethod
    def _reject_uncoordinated_multihost(name: str, esurge: eSurge, coordinator) -> None:
        del esurge
        try:
            import jax

            process_count = int(jax.process_count())
        except Exception:
            return
        if process_count <= 1 or (coordinator is not None and int(getattr(coordinator, "world_size", 1) or 1) > 1):
            return
        raise ValueError(
            f"Model '{name}' runs on a {process_count}-process JAX runtime but has no multi-host "
            "step coordination: HTTP requests would reach only this host while the jitted step "
            "requires every process, deadlocking on the first request. Configure the engine with "
            'distributed={"coordination": "zmq", "distributed_auth_token": "<same-on-all-hosts>"} '
            "and start one engine process per host (rank 0 serves; other ranks replay steps)."
        )

    @staticmethod
    def _resolve_esurge_runtime_request_cap(esurge: eSurge) -> int:
        def _pos_int(val: tp.Any) -> int:
            try:
                return int(val or 0)
            except (TypeError, ValueError):
                return 0

        configured_cap = _pos_int(getattr(esurge, "max_num_seqs", 0))
        runner = getattr(esurge, "runner", None)
        metadata = getattr(runner, "metadata", None)
        runtime_cap = (
            _pos_int(metadata.get_max_num_seqs())
            if (metadata is not None and hasattr(metadata, "get_max_num_seqs"))
            else 0
        )
        if runtime_cap <= 0 and runner is not None:
            runtime_cap = _pos_int(getattr(runner, "num_reqs_max_model_len", 0))
        candidates = [c for c in (runtime_cap, configured_cap) if c > 0]
        if not candidates:
            raise ValueError("Loaded eSurge instances must expose a positive runtime request cap or `max_num_seqs`.")
        return min(candidates)

    def _apply_extra_stops_to_sampling_params(self, sampling_params: SamplingParams) -> SamplingParams:
        if not self._extra_stops:
            return sampling_params
        merged = self._normalize_stop_sequences(getattr(sampling_params, "stop", None))
        seen = set(merged)
        for stop in self._extra_stops:
            if stop not in seen:
                seen.add(stop)
                merged.append(stop)
        sampling_params.stop = merged
        return sampling_params

    def _create_sampling_params(self, request: ChatCompletionRequest | CompletionRequest) -> SamplingParams:
        raw_max = getattr(request, "max_completion_tokens", None)
        if raw_max is None:
            raw_max = getattr(request, "max_tokens", None)
        if raw_max is None or bool(getattr(request, "_auto_max_tokens", False)):
            max_tokens = None
        else:
            try:
                max_tokens = int(raw_max)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid max_tokens value: {raw_max!r}") from exc
            if max_tokens < 0:
                max_tokens = None

        validated = validate_sampling_kwargs(
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=getattr(request, "top_k", None),
            presence_penalty=request.presence_penalty,
            frequency_penalty=request.frequency_penalty,
            repetition_penalty=getattr(request, "repetition_penalty", 1.0),
            min_p=getattr(request, "min_p", 0.0),
            n=request.n,
        )
        return SamplingParams(
            max_tokens=max_tokens,
            stop=request.stop or [],
            ignore_eos=_coerce_optional_bool(getattr(request, "ignore_eos", None), False),
            skip_special_tokens=_coerce_optional_bool(getattr(request, "skip_special_tokens", None), False),
            spaces_between_special_tokens=_coerce_optional_bool(
                getattr(request, "spaces_between_special_tokens", None), True
            ),
            **validated,
        )

    def _update_tps_metric(self, tps: float, *, ignore_zero: bool = False) -> None:
        if self.metrics.average_tokens_per_second == 0:
            self.metrics.average_tokens_per_second = tps
        elif not ignore_zero or tps > 0:
            self.metrics.average_tokens_per_second = self.metrics.average_tokens_per_second * 0.9 + tps * 0.1

    async def _run_guarded_endpoint(
        self, raw_request: Request, request_id: str, label: str, coro: tp.Awaitable[tp.Any], *, print_tb: bool = False
    ) -> tp.Any:
        try:
            return await coro
        except (HTTPException, asyncio.CancelledError):
            self._release_api_key_reservation(raw_request)
            raise
        except Exception as e:
            self._release_api_key_reservation(raw_request)
            if print_tb:
                traceback.print_exc()
            logger.exception(f"Error in {label}: {e}")
            return create_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(e), request_id)

    @staticmethod
    def _convert_messages_for_processor(
        server: tp.Any, messages: Sequence[ChatMessage], esurge: eSurge
    ) -> list[dict[str, tp.Any]]:
        conversation = [m.model_dump(exclude_none=True) for m in messages]
        if isinstance(getattr(esurge, "tokenizer", None), ProcessorMixin) and getattr(
            server, "oai_like_processor", False
        ):
            from easydel.utils.prompt_utils import convert_to_openai_format

            conversation = tp.cast(list[dict[str, tp.Any]], convert_to_openai_format(conversation))
        return conversation

    def _normalize_engine_messages(self, messages: Sequence[ChatMessage], esurge: eSurge) -> list[dict[str, tp.Any]]:
        conversation = eSurgeApiServer._convert_messages_for_processor(self, messages, esurge)
        if self._messages_have_multimodal_content(conversation):
            self._reject_local_media_references(conversation)
            return conversation
        return self._prepare_text_messages_for_chat(conversation)

    async def chat_completions(self, request: ChatCompletionRequest, raw_request: Request) -> tp.Any:
        """Handle ``POST /v1/chat/completions`` (streaming and non-streaming)."""
        request_id = str(uuid.uuid4())
        if self._refine_chat_request_callback and (refined := self._refine_chat_request_callback(request)) is not None:
            request = refined

        async def _impl() -> tp.Any:
            max_tokens = self._ensure_request_max_tokens(request, self._peek_esurge(request.model))
            self._authorize_endpoint(
                raw_request,
                endpoint="/v1/chat/completions",
                model=request.model,
                requested_tokens=max_tokens * max(1, int(request.n or 1)),
                stream=bool(request.stream),
                uses_tools=self._request_uses_tools(request),
                reconcile_immediately=False,
            )
            esurge = self._get_adapter(request.model).esurge
            if not request.messages:
                raise HTTPException(400, "Messages cannot be empty")
            messages = self._normalize_engine_messages(request.messages, esurge)
            if request.stream:
                return self._track_api_key_stream(
                    await self._handle_chat_streaming(request, esurge, messages, request_id, raw_request), raw_request
                )
            return await self._handle_chat_completion(request, esurge, messages, request_id, raw_request)

        return await self._run_guarded_endpoint(raw_request, request_id, "chat completion", _impl(), print_tb=True)

    @staticmethod
    def _messages_have_multimodal_content(messages: list[dict[str, tp.Any]]) -> bool:
        for msg in messages:
            if not isinstance(content := msg.get("content", []), list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type", "") in _MEDIA_REFERENCE_FIELDS or any(
                    k in item for k in ("image", "image_url", "video", "video_url")
                ):
                    return True
        return False

    def _reject_local_media_references(self, messages: list[dict[str, tp.Any]]) -> None:
        allow_local = getattr(self, "_allow_local_media_paths", False)
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                if "video" not in item and (item.get("type") == "video_url" or "video_url" in item):
                    raise HTTPException(
                        400,
                        "video_url content is not supported; send video frames or inline data via the `video` field.",
                    )
                if allow_local:
                    continue
                refs: list[str] = []
                for field in _MEDIA_REFERENCE_FIELDS:
                    if field in item:
                        _collect_string_references(item[field], refs)
                for ref in refs:
                    if not ref.startswith("data:"):
                        raise HTTPException(
                            400,
                            "Images and videos must be sent inline as base64 `data:` URLs. Server-local paths "
                            "and file:// URLs are disabled (start the server with allow_local_media_paths=True "
                            "to allow them for trusted clients); remote http(s) URLs are not fetched.",
                        )

    def _prepare_messages_for_engine(self, request: ChatCompletionRequest, esurge: eSurge) -> list[dict[str, tp.Any]]:
        return eSurgeApiServer._convert_messages_for_processor(self, request.messages, esurge)

    @staticmethod
    def _prepare_text_messages_for_chat(messages: list[dict[str, tp.Any]]) -> list[dict[str, tp.Any]]:
        normalized: list[dict[str, tp.Any]] = []
        for msg in messages:
            msg_copy = dict(msg)
            if not isinstance(content := msg_copy.get("content"), list):
                normalized.append(msg_copy)
                continue
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, str) and part:
                    text_parts.append(part)
                elif isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
                    if text := part.get("text", part.get("content", "")):
                        text_parts.append(str(text))
            msg_copy["content"] = " ".join(text_parts)
            normalized.append(msg_copy)
        return normalized

    @staticmethod
    def _prompt_token_count_from_output(output: RequestOutput) -> int:
        prompt_ids = output.prompt_token_ids
        if isinstance(prompt_ids, list) and prompt_ids and isinstance(prompt_ids[0], list):
            return sum(len(seg) for seg in prompt_ids)
        return len(prompt_ids) if isinstance(prompt_ids, list) else 0

    async def responses(self, request: ResponsesRequest, raw_request: Request) -> tp.Any:
        """Handle ``POST /v1/responses`` (stateful/stateless, streaming and non-streaming)."""
        response_id = f"resp_{uuid.uuid4().hex}"

        async def _impl() -> tp.Any:
            store_resp = self._default_store_responses if request.store is None else bool(request.store)
            prev_id = (
                request.previous_response_id.strip() or None if isinstance(request.previous_response_id, str) else None
            )
            conv_id = self._normalize_conversation_id(request.conversation)
            model = request.model.strip() if isinstance(request.model, str) else ""
            try:
                req_toks, max_toks = self._parse_responses_max_tokens(request, self._peek_esurge(model))
            except ValueError as e:
                raise HTTPException(400, str(e)) from e

            self._authorize_endpoint(
                raw_request,
                endpoint="/v1/responses",
                model=model or None,
                requested_tokens=req_toks * max(1, int(request.n or 1)),
                stream=bool(request.stream),
                uses_tools=self._request_uses_tools(request),
                reconcile_immediately=False,
            )
            if prev_id and conv_id:
                raise HTTPException(400, "Cannot use both 'previous_response_id' and 'conversation'")
            if not model:
                raise HTTPException(400, "Field 'model' is required")

            esurge = self._get_adapter(model).esurge
            in_msgs = [
                m if isinstance(m, ChatMessage) else ChatMessage.model_validate(m)
                for m in self._responses_payload_to_messages(request, include_instructions=False)
            ]
            if not in_msgs:
                raise HTTPException(400, "Field 'input' (or 'messages') cannot be empty")
            instr = request.instructions.strip() or None if isinstance(request.instructions, str) else None
            owner_key_id = self._response_store_owner_id(raw_request)
            conv_key = self._scoped_conversation_store_key(conv_id, owner_key_id) if conv_id else None

            history: list[ChatMessage] = []
            if prev_id:
                if not self._enable_response_store:
                    raise HTTPException(400, "previous_response_id requires enable_response_store=True")
                if (prev := await self._response_store_get_response(prev_id)) is None:
                    raise HTTPException(400, f"Unknown previous_response_id '{prev_id}'")
                if prev.get("owner_key_id") != owner_key_id:
                    raise HTTPException(403, f"Access denied to previous_response_id '{prev_id}'")
                history = [
                    ChatMessage.model_validate(m) for m in tp.cast(list[dict[str, tp.Any]], prev.get("conversation", []))
                ]
            elif conv_id and conv_key is not None:
                if not self._enable_response_store:
                    raise HTTPException(400, "conversation requires enable_response_store=True")
                history = [
                    ChatMessage.model_validate(m) for m in (await self._response_store_get_conversation(conv_key)) or []
                ]

            full_msgs = [*history, *in_msgs]
            eng_msgs = [ChatMessage(role="system", content=instr), *full_msgs] if instr else list(full_msgs)
            eng_payload = self._normalize_engine_messages(eng_msgs, esurge)
            raw_tools, tpl_tools = self._extract_responses_tools(request)
            try:
                sp = self._apply_extra_stops_to_sampling_params(
                    self._create_sampling_params_from_responses(request, max_toks)
                )
            except ValueError as e:
                raise HTTPException(400, str(e)) from e

            r_sum = self._responses_reasoning_summary_requested(request)
            overrides = ResponsesFinalizationOptions(
                error=None,
                incomplete_details=None,
                instructions=instr,
                max_output_tokens=request.max_output_tokens,
                previous_response_id=prev_id,
                store=store_resp,
                temperature=1.0 if request.temperature is None else request.temperature,
                top_p=1.0 if request.top_p is None else request.top_p,
                truncation=request.truncation or "disabled",
                tool_choice=request.tool_choice or "auto",
                tools=list(raw_tools or []),
                parallel_tool_calls=True if request.parallel_tool_calls is None else request.parallel_tool_calls,
                metadata=request.metadata if isinstance(request.metadata, dict) else {},
            )

            async def _persist(resp_obj: ResponsesResponse, items: list[ResponsesOutputItem]) -> None:
                if not (store_resp and self._enable_response_store):
                    return
                conv_after = self._conversation_from_messages(
                    full_msgs, self._responses_assistant_message_from_output_items(items)
                )
                await self._response_store_put_response(
                    response_id,
                    {
                        "id": response_id,
                        "owner_key_id": owner_key_id,
                        "model": model,
                        "created_at": resp_obj.created_at,
                        "previous_response_id": prev_id,
                        "conversation_id": conv_id,
                        "conversation": conv_after,
                        "response": resp_obj.model_dump(exclude_none=False),
                    },
                )
                if conv_id and conv_key is not None:
                    await self._response_store_put_conversation(conv_key, conv_after)

            if not bool(request.stream):
                out = await self._run_non_streaming_chat(
                    endpoint="/v1/responses",
                    esurge=esurge,
                    model=model,
                    messages=eng_payload,
                    tools=tpl_tools,
                    tool_choice=request.tool_choice,
                    sampling_params=sp,
                    request_id=response_id,
                    raw_request=raw_request,
                )
                c_tok, p_tok = int(out.num_generated_tokens or 0), self._prompt_token_count_from_output(out)
                primary = out.outputs[0] if out.outputs else None
                r_text = out.reasoning_content or (primary.reasoning_content if primary is not None else None)
                tcs = self._jsonify_tool_calls(out.tool_calls or (primary.tool_calls if primary is not None else None))
                r_out = (
                    (self._resolved_tool_call_visible_text(primary, out) or "")
                    if tcs
                    else (out.accumulated_text or out.get_text())
                )
                items = self._build_responses_output_items(
                    output_text=r_out, tool_calls=tcs, reasoning_text=r_text, include_reasoning_summary=r_sum
                )
                self.metrics.total_tokens_generated += c_tok
                self._record_api_key_usage(raw_request, p_tok, c_tok)
                resp_obj = self._build_responses_object(
                    response_id=response_id,
                    model=model,
                    output_text=r_out,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    tool_calls=tcs,
                    reasoning_text=r_text,
                    include_reasoning_summary=r_sum,
                    output_items=items,
                ).model_copy(update=overrides.as_update_dict())
                await _persist(resp_obj, items)
                return resp_obj.model_dump(exclude_none=False)

            created_at = int(time.time())
            persist_cb = (
                (lambda obj: _persist(obj, list(tp.cast(list[ResponsesOutputItem], obj.output))))
                if (store_resp and self._enable_response_store)
                else None
            )
            codec = ResponsesSSECodec(
                self,
                "/v1/responses",
                model,
                response_id,
                raw_request,
                persist_fn=persist_cb,
                tools=tpl_tools,
                messages=eng_msgs,
                log=logger,
            )
            response = StreamingEndpointDriver(
                esurge,
                codec,
                stream_fn=lambda: tp.cast(
                    Iterator[StreamEventFrame],
                    esurge.iter_responses_stream(
                        response_id=response_id,
                        model=model,
                        messages=eng_payload,
                        tools=tpl_tools,
                        tool_choice=request.tool_choice,
                        sampling_params=sp,
                        request_id=response_id,
                        include_reasoning_summary=r_sum,
                        final_response_overrides=overrides,
                        created_at=created_at,
                        **self._stream_usage_callback_kwargs(esurge.iter_responses_stream, raw_request),
                    ),
                ),
            ).build_response()
            return self._track_api_key_stream(response, raw_request)

        return await self._run_guarded_endpoint(raw_request, response_id, "/v1/responses", _impl())

    @staticmethod
    def _build_completion_choices(output: RequestOutput) -> list[CompletionResponseChoice]:
        return [
            CompletionResponseChoice(index=idx, text=c.text, finish_reason=c.finish_reason or "stop")
            for idx, c in enumerate(output.outputs)
        ]

    def _build_chat_completion_response(
        self, request: ChatCompletionRequest, esurge: eSurge, output: RequestOutput, raw_request: Request
    ) -> ChatCompletionResponse:
        del esurge
        completion_tokens = int(output.num_generated_tokens or 0)
        prompt_tokens = self._prompt_token_count_from_output(output)
        self.metrics.total_tokens_generated += completion_tokens
        tps = output.tokens_per_second
        self._update_tps_metric(tps)

        choices: list[ChatCompletionResponseChoice] = []
        for idx, comp in enumerate(output.outputs):
            if comp.tool_calls:
                message = ChatMessage(
                    role="assistant",
                    content=self._resolved_tool_call_visible_text(comp, output if idx == 0 else None),
                    tool_calls=comp.tool_calls,
                    reasoning_content=comp.reasoning_content,
                )
                finish_reason = "tool_calls"
            else:
                message = ChatMessage(role="assistant", content=comp.text, reasoning_content=comp.reasoning_content)
                finish_reason = (
                    "stop" if (not comp.finish_reason or comp.finish_reason == "finished") else comp.finish_reason
                )
            choices.append(ChatCompletionResponseChoice(index=idx, message=message, finish_reason=finish_reason))

        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            tokens_per_second=tps,
            processing_time=output.processing_time,
            first_token_time=output.first_token_time,
            **UsageInfo.cache_fields(output),
        )
        self._record_api_key_usage(raw_request, prompt_tokens, completion_tokens)
        return ChatCompletionResponse(model=request.model, choices=choices, usage=usage)

    async def _run_non_streaming_with_disconnect(
        self,
        *,
        endpoint: str,
        esurge: eSurge,
        model: str,
        request_ids: str | list[str],
        raw_request: Request,
        fn: tp.Callable[[], tp.Any],
        on_cancelled_result: tp.Callable[[tp.Any], None],
    ) -> tp.Any:
        ids_list = [request_ids] if isinstance(request_ids, str) else list(request_ids)
        done = asyncio.Event()
        watcher = asyncio.create_task(
            self._abort_non_stream_request_on_disconnect(
                raw_request=raw_request,
                esurge=esurge,
                request_id=request_ids,
                endpoint=endpoint,
                model=model,
                done_event=done,
            )
        )
        try:
            return await self._run_in_thread_with_cancel_abort(
                fn,
                abort_fn=lambda: [
                    self._abort_request_after_handler_cancel(
                        esurge=esurge, request_id=rid, endpoint=endpoint, model=model
                    )
                    for rid in ids_list
                ],
                on_cancelled_result=on_cancelled_result,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            done.set()
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    async def _run_non_streaming_chat(
        self,
        *,
        endpoint: str,
        esurge: eSurge,
        model: str,
        messages: list[dict[str, tp.Any]],
        tools: list[dict[str, tp.Any]] | None,
        tool_choice: tp.Any,
        sampling_params: SamplingParams | tp.Callable[[], SamplingParams],
        request_id: str,
        raw_request: Request,
        chat_template_kwargs: tp.Any = _UNSET,
    ) -> RequestOutput:
        async with self._acquire_generation_slot(
            endpoint=endpoint, request_id=request_id, model=model, raw_request=raw_request, stream=False
        ):
            if callable(sampling_params):
                try:
                    resolved_sp = sampling_params()
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            else:
                resolved_sp = sampling_params

            def _run_chat() -> RequestOutput:
                chat_kw: dict[str, tp.Any] = {
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "sampling_params": resolved_sp,
                    "request_id": request_id,
                    "stream": False,
                }
                if chat_template_kwargs is not _UNSET:
                    chat_kw["chat_template_kwargs"] = chat_template_kwargs
                return tp.cast(RequestOutput, esurge.chat(**chat_kw))

            def _reconcile(partial: RequestOutput) -> None:
                p_tok, c_tok = (
                    self._prompt_token_count_from_output(partial),
                    int(getattr(partial, "num_generated_tokens", 0) or 0),
                )
                if p_tok > 0 or c_tok > 0:
                    self.metrics.total_tokens_generated += c_tok
                    self._record_api_key_usage(raw_request, p_tok, c_tok)

            return await self._run_non_streaming_with_disconnect(
                endpoint=endpoint,
                esurge=esurge,
                model=model,
                request_ids=request_id,
                raw_request=raw_request,
                fn=_run_chat,
                on_cancelled_result=_reconcile,
            )

    async def _handle_chat_completion(
        self,
        request: ChatCompletionRequest,
        esurge: eSurge,
        messages: list[dict[str, tp.Any]],
        request_id: str,
        raw_request: Request,
    ) -> ChatCompletionResponse:
        output = await self._run_non_streaming_chat(
            endpoint="/v1/chat/completions",
            esurge=esurge,
            model=request.model,
            messages=messages,
            tools=self.extract_tools(request=request),
            tool_choice=request.tool_choice,
            sampling_params=lambda: self._prepare_sampling_params(request, esurge),
            request_id=request_id,
            raw_request=raw_request,
            chat_template_kwargs=request.chat_template_kwargs,
        )
        return self._build_chat_completion_response(request, esurge, output, raw_request)

    async def _handle_chat_streaming(
        self,
        request: ChatCompletionRequest,
        esurge: eSurge,
        messages: list[dict[str, tp.Any]],
        request_id: str,
        raw_request: Request,
    ) -> StreamingResponse:
        try:
            sampling_params = self._prepare_sampling_params(request, esurge)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        tools = self.extract_tools(request=request)
        codec = ChatSSECodec(
            self,
            "/v1/chat/completions",
            request.model,
            request_id,
            raw_request,
            tools=tools,
            messages=messages,
            log=logger,
        )
        return StreamingEndpointDriver(
            esurge,
            codec,
            stream_fn=lambda: tp.cast(
                Iterator[ChatCompletionStreamResponse],
                esurge.iter_chat_completion_stream(
                    model=request.model,
                    messages=messages,
                    tools=tools,
                    tool_choice=request.tool_choice,
                    sampling_params=sampling_params,
                    request_id=request_id,
                    chat_template_kwargs=request.chat_template_kwargs,
                    **self._stream_usage_callback_kwargs(esurge.iter_chat_completion_stream, raw_request),
                ),
            ),
        ).build_response()

    async def completions(self, request: CompletionRequest, raw_request: Request) -> tp.Any:
        """Handle ``POST /v1/completions`` (single/batch, streaming and non-streaming)."""
        request_id = str(uuid.uuid4())

        async def _impl() -> tp.Any:
            prompts = [request.prompt] if isinstance(request.prompt, str) else list(request.prompt)
            max_tokens = self._ensure_request_max_tokens(request, self._peek_esurge(request.model))
            self._authorize_endpoint(
                raw_request,
                endpoint="/v1/completions",
                model=request.model,
                requested_tokens=max_tokens * max(1, len(prompts)) * max(1, int(request.n or 1)),
                stream=bool(request.stream),
                uses_tools=self._request_uses_tools(request),
                reconcile_immediately=False,
            )
            esurge = self._get_adapter(request.model).esurge
            if not prompts or any(not p for p in prompts):
                raise HTTPException(400, "Prompt cannot be empty")
            if request.stream:
                resp = (
                    await self._handle_completion_batch_streaming(request, esurge, prompts, request_id, raw_request)
                    if len(prompts) > 1
                    else await self._handle_completion_streaming(request, esurge, prompts[0], request_id, raw_request)
                )
                return self._track_api_key_stream(resp, raw_request)
            return await self._handle_completion_response(
                request, esurge, prompts if len(prompts) > 1 else prompts[0], request_id, raw_request
            )

        return await self._run_guarded_endpoint(raw_request, request_id, "completion", _impl())

    async def _handle_completion_response(
        self, request: CompletionRequest, esurge: eSurge, prompt: str | list[str], request_id: str, raw_request: Request
    ) -> CompletionResponse:
        multi_prompt = not isinstance(prompt, str)
        prompts = list(prompt) if multi_prompt else [prompt]
        slot_kw: dict[str, tp.Any] = {
            "endpoint": "/v1/completions",
            "request_id": request_id,
            "model": request.model,
            "raw_request": raw_request,
            "stream": False,
        }
        if len(prompts) > 1:
            slot_kw["count"] = len(prompts)

        async with self._acquire_generation_slot(**slot_kw):
            request_ids = [f"{request_id}-{i}" for i in range(len(prompts))] if multi_prompt else [request_id]
            try:
                sampling_params = self._prepare_sampling_params(request, esurge)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            prompt_tokens = await asyncio.get_running_loop().run_in_executor(
                getattr(self, "thread_pool", None),
                lambda: sum(len(esurge.tokenizer(p)["input_ids"]) for p in prompts),
            )

            def _reconcile(partial_outputs: list[RequestOutput]) -> None:
                if not partial_outputs:
                    return
                c_tok = sum(int(getattr(o, "num_generated_tokens", 0) or 0) for o in partial_outputs)
                if c_tok > 0 or prompt_tokens > 0:
                    self.metrics.total_tokens_generated += c_tok
                    self._record_api_key_usage(raw_request, prompt_tokens, c_tok)

            outputs = await self._run_non_streaming_with_disconnect(
                endpoint="/v1/completions",
                esurge=esurge,
                model=request.model,
                request_ids=request_ids if multi_prompt else request_ids[0],
                raw_request=raw_request,
                fn=lambda: esurge.generate(
                    prompts if multi_prompt else prompts[0],
                    sampling_params,
                    request_id=request_ids if multi_prompt else request_ids[0],
                    use_tqdm=False,
                ),
                on_cancelled_result=_reconcile,
            )
            if not outputs:
                raise RuntimeError("Generation failed to produce output")

            choices: list[CompletionResponseChoice] = []
            for output in outputs:
                for choice in self._build_completion_choices(output):
                    choice.index = len(choices)
                    choices.append(choice)
            completion_tokens = sum(o.num_generated_tokens for o in outputs)
            self.metrics.total_tokens_generated += completion_tokens
            proc_time = max(o.processing_time for o in outputs)
            tps = (
                outputs[0].tokens_per_second
                if len(outputs) == 1
                else (completion_tokens / proc_time if proc_time > 0 else 0.0)
            )
            ftts = [o.first_token_time for o in outputs if o.first_token_time is not None]
            usage = UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                tokens_per_second=tps,
                processing_time=proc_time,
                first_token_time=min(ftts) if ftts else None,
                **UsageInfo.cache_fields(outputs),
            )
            self._record_api_key_usage(raw_request, prompt_tokens, completion_tokens)
            return CompletionResponse(model=request.model, choices=choices, usage=usage)

    async def _handle_completion_batch_streaming(
        self, request: CompletionRequest, esurge: eSurge, prompts: list[str], request_id: str, raw_request: Request
    ) -> StreamingResponse:
        try:
            self._prepare_sampling_params(request, esurge)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        self._check_generation_slot_capacity(
            endpoint="/v1/completions", request_id=request_id, model=request.model, raw_request=raw_request, stream=True
        )

        async def generate_stream():
            sid, created = f"cmpl-{uuid.uuid4().hex}", int(time.time())
            offset = p_tok = c_tok = c_read = c_written = uncached = 0
            proc_t, c_hit, cw_unknown = 0.0, False, False
            for idx, prompt in enumerate(prompts):
                if await raw_request.is_disconnected():
                    return
                try:
                    resp = await self._handle_completion_streaming(
                        request, esurge, prompt, f"{request_id}-{idx}", raw_request, record_usage=False
                    )
                except HTTPException as exc:
                    self._mark_stream_failure()
                    try:
                        code = HTTPStatus(exc.status_code)
                    except ValueError:
                        code = HTTPStatus.INTERNAL_SERVER_ERROR
                    yield f"data: {create_error_response(code, str(exc.detail), request_id).body.decode()}\n\n"
                    return
                it, next_off, done = resp.body_iterator, offset, False
                try:
                    async for ev in it:
                        ev = ev.decode() if isinstance(ev, bytes) else ev
                        if (raw := ev.removeprefix("data: ").strip()) == "[DONE]":
                            done = True
                            continue
                        chunk = json.loads(raw)
                        if "error" in chunk:
                            yield ev
                            return
                        chunk["id"], chunk["created"] = sid, created
                        for ch in chunk.get("choices", []):
                            ch["index"] += offset
                            next_off = max(next_off, ch["index"] + 1)
                        if (u := chunk.pop("usage", None)) is not None:
                            p_tok, c_tok = p_tok + u["prompt_tokens"], c_tok + u["completion_tokens"]
                            proc_t, c_hit = (
                                proc_t + u.get("processing_time", 0.0),
                                c_hit or bool(u.get("cache_hit", False)),
                            )
                            c_read, uncached = (
                                c_read + int(u.get("cache_read", 0)),
                                uncached + int(u.get("uncached_input", 0)),
                            )
                            if u.get("cache_written") is None:
                                cw_unknown = True
                            else:
                                c_written += int(u["cache_written"])
                            if idx == len(prompts) - 1:
                                self._record_api_key_usage(raw_request, p_tok, c_tok)
                                chunk["usage"] = UsageInfo(
                                    prompt_tokens=p_tok,
                                    completion_tokens=c_tok,
                                    total_tokens=p_tok + c_tok,
                                    processing_time=proc_t,
                                    tokens_per_second=c_tok / proc_t if proc_t else 0.0,
                                    cache_hit=c_hit,
                                    cache_read=c_read,
                                    cache_written=None if cw_unknown else c_written,
                                    uncached_input=uncached,
                                ).model_dump(exclude_none=True)
                        yield f"data: {json.dumps(chunk)}\n\n"
                finally:
                    await it.aclose()
                if not done:
                    return
                offset = next_off
            self._record_api_key_usage(raw_request, p_tok, c_tok)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Request-ID": request_id},
        )

    async def _handle_completion_streaming(
        self,
        request: CompletionRequest,
        esurge: eSurge,
        prompt: str,
        request_id: str,
        raw_request: Request,
        record_usage: bool = True,
    ) -> StreamingResponse:
        try:
            sampling_params = self._prepare_sampling_params(request, esurge)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        astream_fn = getattr(esurge, "astream", None)
        use_async = inspect.isasyncgenfunction(astream_fn)
        codec = CompletionSSECodec(
            self, "/v1/completions", request.model, request_id, raw_request, record_usage=record_usage, log=logger
        )
        return StreamingEndpointDriver(
            esurge,
            codec,
            stream_fn=None if use_async else (lambda: esurge.stream(prompt, sampling_params, request_id=request_id)),
            async_stream_iter_fn=(lambda: astream_fn(prompt, sampling_params, request_id=request_id))
            if use_async
            else None,
            usage_key=request_id,
        ).build_response()

    async def health_check(self, raw_request: Request) -> JSONResponse:
        """Return health status, per-model queue counts, and generation-slot occupancy."""
        self._authorize_endpoint(raw_request, endpoint="/health", reconcile_immediately=True)
        allowed_models = self._allowed_models_for_request(raw_request)
        self.metrics.uptime_seconds = time.time() - self.metrics.start_time

        model_health: dict[str, tp.Any] = {}
        total_pending = total_running = 0
        for name, adapter in self.adapters.items():
            if allowed_models is not None and name not in allowed_models:
                continue
            pending = int(getattr(adapter.esurge, "num_pending_requests", 0) or 0)
            running = int(getattr(adapter.esurge, "num_running_requests", 0) or 0)
            total_pending += pending
            total_running += running
            info = adapter.get_model_info()
            model_health[name] = {
                "loaded": True,
                "type": info["type"],
                "max_model_len": info["max_model_len"],
                "pending_requests": pending,
                "running_requests": running,
            }

        max_slots = int(getattr(self, "_max_generation_slots", 0) or 0)
        slot_q = getattr(self, "_generation_slots", None)
        avail_slots = int(slot_q.qsize()) if (slot_q is not None and max_slots > 0) else None
        active_slots = max(0, max_slots - avail_slots) if avail_slots is not None else None
        active_http = len(self._active_requests)
        return JSONResponse(
            {
                "status": self.status.value,
                "timestamp": time.time(),
                "uptime_seconds": self.metrics.uptime_seconds,
                "models": model_health,
                "active_requests": active_http,
                "active_http_requests": active_http,
                "pending_requests": total_pending,
                "running_requests": total_running,
                "max_generation_slots": max_slots,
                "available_generation_slots": avail_slots,
                "active_generation_slots": active_slots,
            },
            status_code=200 if self.status == ServerStatus.READY else 503,
        )

    def _engine_metrics_snapshot(
        self, *, allowed_models: set[str] | None = None, include_recent_requests: bool = True
    ) -> dict[str, tp.Any]:
        collector = get_metrics_collector()
        snapshots: dict[str, tp.Any] = {}
        for model_name, engine in self.esurge_map.items():
            if allowed_models is not None and model_name not in allowed_models:
                continue
            summary = (
                collector.model_summary(getattr(engine, "esurge_name", model_name), window_seconds=_METRICS_WINDOW_S)
                if collector is not None
                else {"window_seconds": _METRICS_WINDOW_S, "aggregate": {}, "recent_requests": []}
            )
            if not include_recent_requests:
                summary = {k: v for k, v in summary.items() if k != "recent_requests"}
            snap_fn = getattr(engine, "prefix_snapshot_stats", None)
            snapshots[model_name] = {
                "running_requests": int(getattr(engine, "num_running_requests", 0) or 0),
                "waiting_requests": int(getattr(engine, "num_pending_requests", 0) or 0),
                **summary,
                "prefix_snapshots": snap_fn() if callable(snap_fn) else None,
                "phase": collector.phase_summary(window_seconds=_METRICS_WINDOW_S) if collector is not None else None,
            }
        return snapshots

    async def get_metrics(self, raw_request: Request) -> JSONResponse:
        self._authorize_endpoint(raw_request, endpoint="/metrics", reconcile_immediately=True)
        return JSONResponse(
            self.metrics_payload(
                include_admin_details=self._is_privileged_metrics_caller(raw_request),
                allowed_models=self._allowed_models_for_request(raw_request),
            )
        )

    def metrics_payload(
        self, *, include_admin_details: bool = True, allowed_models: set[str] | None = None
    ) -> dict[str, tp.Any]:
        """Return the ``/metrics`` JSON body without running authorization."""
        self.metrics.uptime_seconds = time.time() - self.metrics.start_time
        engine_metrics = self._engine_metrics_snapshot(
            allowed_models=allowed_models, include_recent_requests=include_admin_details
        )
        payload: dict[str, tp.Any] = {
            "uptime_seconds": self.metrics.uptime_seconds,
            "total_requests": self.metrics.total_requests,
            "successful_requests": self.metrics.successful_requests,
            "failed_requests": self.metrics.failed_requests,
            "total_tokens_generated": self.metrics.total_tokens_generated,
            "average_tokens_per_second": round(self.metrics.average_tokens_per_second, 2),
            "active_requests": len(self._active_requests),
            "models_loaded": len(engine_metrics) if allowed_models is not None else len(self.adapters),
            "status": self.status.value,
            "engine_metrics": engine_metrics,
        }
        if include_admin_details:
            payload["auth_stats"] = self.auth_manager.get_statistics()
        return payload

    def _model_entry(self, model_id: str, adapter: eSurgeAdapter, *, include_max_len: bool = False) -> dict[str, tp.Any]:
        entry: dict[str, tp.Any] = {
            "id": model_id,
            "object": "model",
            "created": int(self.metrics.start_time),
            "owned_by": "easydel",
            "metadata": {
                **adapter.get_model_info(),
                "supports_chat": hasattr(adapter.processor, "apply_chat_template"),
                "supports_function_calling": self.enable_function_calling,
            },
        }
        if include_max_len:
            entry["max_model_len"] = adapter.esurge.max_model_len
        return entry

    async def list_models(self, raw_request: Request) -> JSONResponse:
        self._authorize_endpoint(raw_request, endpoint="/v1/models", reconcile_immediately=True)
        allowed = self._allowed_models_for_request(raw_request)
        data = [
            self._model_entry(mid, adapter, include_max_len=True)
            for mid, adapter in self.adapters.items()
            if allowed is None or mid in allowed
        ]
        return JSONResponse({"object": "list", "data": data, "total": len(data)})

    async def get_model(self, model_id: str, raw_request: Request) -> JSONResponse:
        self._authorize_endpoint(
            raw_request, endpoint=f"/v1/models/{model_id}", model=model_id, reconcile_immediately=True
        )
        return JSONResponse(self._model_entry(model_id, self._get_adapter(model_id)))

    async def list_tools(self, raw_request: Request) -> JSONResponse:
        self._authorize_endpoint(raw_request, endpoint="/v1/tools", reconcile_immediately=True)
        return JSONResponse(self._create_tools_response(allowed_models=self._allowed_models_for_request(raw_request)))

    async def execute_tool(self, raw_request: Request) -> JSONResponse:
        self._authorize_endpoint(raw_request, endpoint="/v1/tools/execute", uses_tools=True, reconcile_immediately=True)
        return self._create_tool_execution_placeholder_response()

    @property
    def _endpoints(self) -> list[EndpointConfig]:
        admin_endpoints = [
            EndpointConfig(
                path=path,
                handler=getattr(self, attr),
                methods=[method],
                tags=["Admin", "Audit"] if path.endswith("/audit-logs") else ["Admin", "Authentication"],
                summary=summary,
            )
            for path, attr, method, summary in _ADMIN_ROUTE_SPECS
        ]
        return super()._endpoints + self._anthropic_endpoints() + admin_endpoints
