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

"""Unified SSE streaming driver, admission wrappers, and OpenAI protocol codecs for eSurge servers."""

from __future__ import annotations

import asyncio
import json
import time
import typing as tp
import uuid
from collections.abc import AsyncIterator, Iterator
from http import HTTPStatus

import anyio
from eformer.loggings import get_logger
from fastapi import Request
from fastapi.responses import StreamingResponse

from ...inference_engine_interface import create_error_response
from ...openai_api_modules import ChatCompletionStreamResponse, UsageInfo
from ...stream_protocol import StreamEventFrame
from ...typed_models import ResponseCompletedEvent, ResponsesResponse
from ..esurge_engine import RequestOutput

logger = get_logger("eSurgeStreaming")

try:
    import orjson as _orjson  # pyright: ignore[reportMissingImports]
except ImportError:
    _orjson = None

_STREAM_END, _STREAM_ERROR = "end", "error"


def _fast_json_dumps(payload: tp.Any) -> str:
    """Serialize an SSE JSON payload using ``orjson`` when available."""
    return _orjson.dumps(payload).decode("utf-8") if _orjson is not None else json.dumps(payload)


class _AdmissionStream:
    """Close the source and release auth admission even before the first body iteration."""

    def __init__(self, iterator: tp.Any, release: tp.Callable[[], None]) -> None:
        self._iterator, self._release, self._closed = iterator, release, False

    def __aiter__(self) -> _AdmissionStream:
        return self

    async def __anext__(self) -> tp.Any:
        if self._closed:
            raise StopAsyncIteration
        try:
            return await anext(self._iterator)
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        with anyio.CancelScope(shield=True):
            try:
                if (close := getattr(self._iterator, "aclose", None)) is not None:
                    await close()
            finally:
                self._release()


class _AdmissionStreamingResponse(StreamingResponse):
    """Tie source cleanup and auth reservation release to every ASGI exit path."""

    def __init__(self, response: StreamingResponse, release: tp.Callable[[], None]) -> None:
        super().__init__(
            _AdmissionStream(response.body_iterator, release),
            status_code=response.status_code,
            media_type=response.media_type,
            background=response.background,
        )
        self.raw_headers = response.raw_headers

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()


class StreamCodec:
    """Protocol codec plugged into :class:`StreamingEndpointDriver`."""

    def __init__(
        self,
        server: tp.Any,
        endpoint: str,
        model: str,
        request_id: str,
        raw_request: Request,
        *,
        log: tp.Any = None,
    ) -> None:
        self.server, self.endpoint, self.model, self.request_id, self.raw_request = (
            server,
            endpoint,
            model,
            request_id,
            raw_request,
        )
        self.log, self._stream_ended = log or logger, False

    def mark_stream_ended(self) -> None:
        self._stream_ended = True

    def is_completed(self) -> bool:
        return self._stream_ended

    def on_timeout(self) -> list[str]:
        return []

    async def on_item(self, payload: tp.Any) -> list[str]:
        raise NotImplementedError

    async def on_finish(self) -> list[str]:
        return []

    def debug_context_kwargs(self) -> dict[str, tp.Any]:
        return {}

    def _log_and_build_error(
        self, exc: Exception, *, queue_kind: str | None, disconnected: bool, stream_error: Exception | None
    ) -> str:
        ctx = self.server._build_stream_debug_context(
            endpoint=self.endpoint,
            request_id=self.request_id,
            model=self.model,
            queue_kind=queue_kind,
            disconnected=disconnected,
            stream_error=stream_error,
            **self.debug_context_kwargs(),
        )
        self.log.exception("Error during %s streaming: %s | context=%s", self.endpoint, exc, ctx)
        return create_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), self.request_id).body.decode()

    def on_error(
        self, exc: Exception, *, queue_kind: str | None, disconnected: bool, stream_error: Exception | None
    ) -> str:
        body = self._log_and_build_error(
            exc, queue_kind=queue_kind, disconnected=disconnected, stream_error=stream_error
        )
        return f"data: {body}\n\n"


class StreamingEndpointDriver:
    """Reusable SSE streaming driver handling slot admission, disconnect abort, and cleanup."""

    def __init__(
        self,
        esurge: tp.Any,
        codec: StreamCodec,
        *,
        stream_fn: tp.Callable[[], Iterator[tp.Any]] | None = None,
        async_stream_iter_fn: tp.Callable[[], AsyncIterator[tp.Any]] | None = None,
        usage_key: str = "stream",
        ping_interval_s: float | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.server, self.esurge, self.codec = codec.server, esurge, codec
        self.stream_fn, self.async_stream_iter_fn = stream_fn, async_stream_iter_fn
        self.usage_key, self.ping_interval_s, self.extra_headers = usage_key, ping_interval_s, extra_headers or {}

    def _safe_abort(self, reason: str) -> None:
        try:
            self.esurge.abort_request(self.codec.request_id)
        except Exception:
            self.codec.log.debug(
                "Failed to abort %s %s (%s)", self.codec.endpoint, self.codec.request_id, reason, exc_info=True
            )

    def _slot_kwargs(self) -> dict[str, tp.Any]:
        c = self.codec
        return {
            "endpoint": c.endpoint,
            "request_id": c.request_id,
            "model": c.model,
            "raw_request": c.raw_request,
            "stream": True,
        }

    def build_response(self) -> StreamingResponse:
        """Perform pre-flight slot capacity check and return an SSE :class:`StreamingResponse`."""
        self.server._check_generation_slot_capacity(**self._slot_kwargs())
        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            **self.extra_headers,
            "X-Request-ID": self.codec.request_id,
        }
        return StreamingResponse(self._generate(), media_type="text/event-stream", headers=headers)

    async def _generate(self) -> AsyncIterator[str]:
        codec, server, raw_req = self.codec, self.server, self.codec.raw_request
        async with server._acquire_generation_slot(**self._slot_kwargs()):
            queue = (
                None
                if self.async_stream_iter_fn is not None
                else server._start_observed_stream_task(
                    self.stream_fn,
                    lambda: self.esurge.abort_request(codec.request_id),
                    raw_req,
                    usage_key=self.usage_key,
                )
            )
            disconnected, last_kind, stream_error = False, None, None
            try:
                if self.async_stream_iter_fn is not None:
                    stream_iter = self.async_stream_iter_fn()
                    try:
                        async for payload in stream_iter:
                            if isinstance(payload, RequestOutput):
                                server._observe_api_key_stream_usage(
                                    raw_req,
                                    server._prompt_token_count_from_output(payload),
                                    int(payload.num_generated_tokens or 0),
                                    usage_key=self.usage_key,
                                )
                            if await raw_req.is_disconnected():
                                self._safe_abort("after disconnect")
                                disconnected = True
                                break
                            for frame in await codec.on_item(payload):
                                yield frame
                        else:
                            codec.mark_stream_ended()
                    finally:
                        with anyio.CancelScope(shield=True):
                            await stream_iter.aclose()
                else:
                    assert queue is not None
                    while True:
                        if await raw_req.is_disconnected():
                            self._safe_abort("after disconnect")
                            disconnected = True
                            break
                        if self.ping_interval_s is not None:
                            try:
                                kind, payload = await asyncio.wait_for(queue.get(), timeout=self.ping_interval_s)
                            except TimeoutError:
                                for frame in codec.on_timeout():
                                    yield frame
                                continue
                        else:
                            kind, payload = await queue.get()
                        last_kind = kind
                        if kind == _STREAM_END:
                            codec.mark_stream_ended()
                            break
                        if kind == _STREAM_ERROR:
                            stream_error = tp.cast(Exception, payload)
                            raise stream_error
                        for frame in await codec.on_item(payload):
                            yield frame

                if not disconnected:
                    for frame in await codec.on_finish():
                        yield frame
            except Exception as exc:
                server._mark_stream_failure()
                yield codec.on_error(exc, queue_kind=last_kind, disconnected=disconnected, stream_error=stream_error)
            finally:
                if queue is not None:
                    await server._close_stream_queue_and_wait(queue)
                if not codec.is_completed():
                    self._safe_abort("unfinished")


class ChatSSECodec(StreamCodec):
    """OpenAI ``/v1/chat/completions`` SSE codec preserving authoritative engine ``tool_calls``."""

    def __init__(self, *args: tp.Any, tools: tp.Any, messages: tp.Any, **kwargs: tp.Any) -> None:
        super().__init__(*args, **kwargs)
        self.tools, self.messages = tools, messages
        self.last_chunk: ChatCompletionStreamResponse | None = None
        self.last_delta: tp.Any = None

    async def on_item(self, payload: tp.Any) -> list[str]:
        chunk = tp.cast(ChatCompletionStreamResponse, payload)
        self.last_chunk = chunk
        self.last_delta = chunk.choices[0].delta if chunk.choices else None
        if (usage := getattr(chunk, "usage", None)) is not None:
            p_tok, c_tok = usage.prompt_tokens or 0, usage.completion_tokens or 0
            self.server._observe_api_key_stream_usage(self.raw_request, p_tok, c_tok)
            if any(choice.finish_reason is not None for choice in chunk.choices):
                self.server._record_api_key_usage(self.raw_request, p_tok, c_tok)
        return [f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"]

    async def on_finish(self) -> list[str]:
        if self.last_chunk is None:
            raise RuntimeError("Streaming finished without any output")
        usage = getattr(self.last_chunk, "usage", None)
        p_tok, c_tok = (
            (int(usage.prompt_tokens or 0), int(usage.completion_tokens or 0)) if usage is not None else (0, 0)
        )
        self.server.metrics.total_tokens_generated += c_tok
        self.server._record_api_key_usage(self.raw_request, p_tok, c_tok)
        return ["data: [DONE]\n\n"]

    def debug_context_kwargs(self) -> dict[str, tp.Any]:
        c = self.last_chunk
        return {
            "delta_text": c.model_dump_json(exclude_unset=True, exclude_none=True) if c is not None else None,
            "raw_delta_message": c,
            "delta_message": self.last_delta,
            "tools": self.tools,
            "messages": self.messages,
        }


class CompletionSSECodec(StreamCodec):
    """OpenAI ``/v1/completions`` SSE codec computing per-choice text deltas and final usage."""

    def __init__(self, *args: tp.Any, record_usage: bool = True, **kwargs: tp.Any) -> None:
        super().__init__(*args, **kwargs)
        self.record_usage, self.stream_id, self.created_at = record_usage, f"cmpl-{uuid.uuid4().hex}", int(time.time())
        self.previous_texts: dict[int, str] = {}
        self.prompt_tokens = self.total_generated = 0
        self.generation_time = self.tokens_per_second = 0.0
        self.last_output: RequestOutput | None = None

    def is_completed(self) -> bool:
        return bool(self.last_output is not None and self.last_output.finished)

    def _chunk(self, choices: list[dict[str, tp.Any]], usage: dict[str, tp.Any] | None = None) -> str:
        body: dict[str, tp.Any] = {
            "id": self.stream_id,
            "object": "text_completion",
            "created": self.created_at,
            "model": self.model,
            "choices": choices,
            **({"usage": usage} if usage is not None else {}),
        }
        return f"data: {_fast_json_dumps(body)}\n\n"

    async def on_item(self, payload: tp.Any) -> list[str]:
        out = tp.cast(RequestOutput, payload)
        self.last_output = out
        self.prompt_tokens, self.total_generated = (
            self.server._prompt_token_count_from_output(out),
            int(out.num_generated_tokens or 0),
        )
        self.generation_time, self.tokens_per_second = out.processing_time, out.tokens_per_second
        choices = []
        for comp in out.outputs:
            idx, cur = comp.index, comp.text or ""
            delta = self.server._compute_delta_text(cur, self.previous_texts.get(idx, ""), "")
            self.previous_texts[idx] = cur
            if delta:
                choices.append({"index": idx, "text": delta, "logprobs": None, "finish_reason": None})
        return [self._chunk(choices)] if choices else []

    async def on_finish(self) -> list[str]:
        if self.last_output is None:
            raise RuntimeError("Streaming finished without any output")
        usage = UsageInfo(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.total_generated,
            total_tokens=self.prompt_tokens + self.total_generated,
            tokens_per_second=self.tokens_per_second,
            processing_time=self.generation_time,
            first_token_time=self.last_output.first_token_time,
            **UsageInfo.cache_fields(self.last_output),
        )
        choices = [
            {
                "index": c.index,
                "text": "",
                "logprobs": None,
                "finish_reason": "stop" if (not c.finish_reason or c.finish_reason == "finished") else c.finish_reason,
            }
            for c in self.last_output.outputs
        ]
        self.server.metrics.total_tokens_generated += self.total_generated
        if self.record_usage:
            self.server._record_api_key_usage(self.raw_request, self.prompt_tokens, self.total_generated)
        return [self._chunk(choices, usage.model_dump(exclude_none=True)), "data: [DONE]\n\n"]

    def debug_context_kwargs(self) -> dict[str, tp.Any]:
        return {"output": self.last_output, "last_output": self.last_output}


class ResponsesSSECodec(StreamCodec):
    """OpenAI ``/v1/responses`` SSE codec persisting conversation state before yielding ``response.completed``."""

    def __init__(
        self,
        *args: tp.Any,
        persist_fn: tp.Callable[[ResponsesResponse], tp.Awaitable[None]] | None,
        tools: tp.Any,
        messages: tp.Any,
        **kwargs: tp.Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.persist_fn, self.tools, self.messages = persist_fn, tools, messages
        self.final_obj: ResponsesResponse | None = None
        self._persisted = self._accounted = False
        self._last_event = self._last_payload = None

    def is_completed(self) -> bool:
        return self.final_obj is not None

    async def on_item(self, payload: tp.Any) -> list[str]:
        frame = tp.cast(StreamEventFrame, payload)
        self._last_event, self._last_payload = frame.event, frame.payload
        if frame.event == "response.completed" and isinstance(frame.payload, ResponseCompletedEvent):
            self.final_obj = frame.payload.response
            if self.persist_fn is not None and not self._persisted:
                await self.persist_fn(self.final_obj)
                self._persisted = True
            if not self._accounted:
                u = self.final_obj.usage
                p_tok, c_tok = (int(u.input_tokens), int(u.output_tokens)) if u is not None else (0, 0)
                self.server.metrics.total_tokens_generated += c_tok
                self.server._record_api_key_usage(self.raw_request, p_tok, c_tok)
                self._accounted = True
        return [self.server._sse_event(frame.event, frame.payload)]

    async def on_finish(self) -> list[str]:
        if self.final_obj is None:
            raise RuntimeError("Streaming finished without response.completed")
        return []

    def debug_context_kwargs(self) -> dict[str, tp.Any]:
        return {
            "delta_text": self._last_event,
            "raw_delta_message": self._last_payload,
            "tools": self.tools,
            "messages": self.messages,
        }

    def on_error(
        self, exc: Exception, *, queue_kind: str | None, disconnected: bool, stream_error: Exception | None
    ) -> str:
        body = self._log_and_build_error(
            exc, queue_kind=queue_kind, disconnected=disconnected, stream_error=stream_error
        )
        return self.server._sse_event("response.error", {"type": "response.error", "error": json.loads(body)})
