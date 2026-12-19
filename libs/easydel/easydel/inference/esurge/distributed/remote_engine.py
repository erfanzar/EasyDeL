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

"""Client-side engine handle over the distributed request plane."""

from __future__ import annotations

import copy
import dataclasses
import threading
import time
import typing
import uuid

from easydel.inference.sampling_params import SamplingParams
from easydel.workers.esurge.pipeline import WorkerManager

from ..config import eSurgeContextConfig
from ..engine.admission import RequestAdmission
from ..engine.output_pipeline import OutputPipeline
from ..engine.registry import RequestRegistry
from ..logger import logger
from ..metrics import get_metrics_collector
from . import wire
from ._zmq import (
    InprocWakeOutbox,
    close_sockets,
    decode_wire_frame,
    dial_dealer_hello,
    flush_and_heartbeat,
    normalize_prompts_and_ids,
    normalize_single_prompt,
    open_poller,
)
from .coordinator import format_tcp_endpoint
from .request_plane import OriginRequestPlane, RequestPlaneError, RequestPlaneUnavailable

if typing.TYPE_CHECKING:
    from ..esurge_engine import RequestOutput

_POLL_MS = 50
_MAX_FRAMES_PER_ROUND = 256
_CLIENT_RANK = -1


def resolve_handle_parsers(
    *, tokenizer: typing.Any, tool_parser: str | None, reasoning_parser: str | None, model_type: str | None
) -> tuple[str | None, type | None, str | None, type | None]:
    """Resolve tool and reasoning parser names/classes for a remote handle."""
    from ..engine import bootstrap

    if model_type is not None:
        if tool_parser is None:
            tool_parser = bootstrap.auto_detect_tool_parser(tokenizer=tokenizer, model_type=model_type)
        if reasoning_parser is None:
            reasoning_parser = bootstrap.auto_detect_reasoning_parser_name(tokenizer=tokenizer, model_type=model_type)
    tool_cls: type | None = None
    reasoning_cls: type | None = None
    if tool_parser:
        from easydel.inference.tools import ToolParserManager
        from easydel.inference.tools.tool_calling_mixin import build_tool_parser_or_none

        try:
            cls = ToolParserManager.get_tool_parser(tool_parser)
        except KeyError:
            logger.warning("Tool parser '%s' not found; the remote handle runs without one", tool_parser)
            cls = None
        if cls is not None and build_tool_parser_or_none(cls, tokenizer, context=f"tool parser '{tool_parser}'"):
            tool_cls = cls
        else:
            tool_parser = None
    if reasoning_parser:
        from easydel.inference.reasoning import ReasoningParserManager

        try:
            reasoning_cls = ReasoningParserManager.get_reasoning_parser(reasoning_parser)
        except KeyError:
            logger.warning("Reasoning parser '%s' not found; the remote handle runs without one", reasoning_parser)
            reasoning_parser = None
    return tool_parser, tool_cls, reasoning_parser, reasoning_cls


class _ClientChannel:
    """Single DEALER + IO thread speaking the request plane's client role."""

    def __init__(
        self,
        *,
        leader_addr: str,
        control_port: int,
        auth_token: str,
        client_id: str,
        connect_timeout_s: float = 15.0,
        heartbeat_interval_s: float = 1.0,
        heartbeat_timeout_s: float = 10.0,
        on_dead: typing.Callable[[str], None],
    ) -> None:
        self._endpoint = format_tcp_endpoint(leader_addr, int(control_port))
        self._auth_token, self.client_id, self._on_dead = str(auth_token), str(client_id), on_dead
        self._connect_timeout_s, self._heartbeat_interval_s, self._heartbeat_timeout_s = (
            float(connect_timeout_s),
            float(heartbeat_interval_s),
            float(heartbeat_timeout_s),
        )
        self.engine_spec: wire.EngineSpec | None = None
        self.queue_stats = wire.QueueStats()
        self._plane_handler: typing.Callable[[wire.WireMessage, bytes | None], None] | None = None
        self._sock = self._ctx = self._io_thread = self._dead_reason = None
        self._wake, self._stop = InprocWakeOutbox("client"), threading.Event()

    def set_plane_handler(self, handler: typing.Callable[[wire.WireMessage, bytes | None], None] | None) -> None:
        self._plane_handler = handler

    def send_to_leader(self, header: wire.WireMessage, payload: bytes | None = None) -> None:
        self._wake.put((wire.encode_message(header), payload))

    @property
    def alive(self) -> bool:
        return self._dead_reason is None and self._sock is not None

    @property
    def dead_reason(self) -> str | None:
        return self._dead_reason

    def start(self) -> None:
        """Connect, complete client ``Hello`` handshake, and spawn the IO thread."""
        import zmq

        if self._sock is not None:
            return
        self._ctx = zmq.Context.instance()
        hello = wire.Hello(
            rank=_CLIENT_RANK,
            world_size=0,
            config_fingerprint="",
            auth=self._auth_token,
            role=wire.ROLE_CLIENT,
            client_id=self.client_id,
        )
        sock, message = dial_dealer_hello(
            self._ctx,
            zmq,
            endpoint=self._endpoint,
            identity=self.client_id.encode(),
            hello=hello,
            timeout_s=self._connect_timeout_s,
            timeout_exc=RequestPlaneUnavailable,
            error_exc=RequestPlaneError,
            label="engine owner",
        )
        try:
            self.engine_spec = message.engine_spec
            thread = threading.Thread(target=self._io_loop, args=(sock,), name="eSurgeRemoteEngineIO", daemon=True)
            self._sock, self._io_thread, started = sock, thread, False
            try:
                thread.start()
                started = True
            finally:
                if not started:
                    self._io_thread = self._sock = None
        except BaseException:
            if self._sock is None:
                sock.close(linger=0)
            raise

    def close(self) -> None:
        self._stop.set()
        self._wake.poke()
        if (thread := self._io_thread) is not None and thread.is_alive():
            thread.join(timeout=5.0)
        close_sockets((self._sock, 500))
        self._sock = None

    def _mark_dead(self, reason: str) -> None:
        if self._dead_reason is not None:
            return
        self._dead_reason = reason
        try:
            self._on_dead(reason)
        except Exception:
            logger.exception("Remote engine handle: on_dead callback failed")

    def _io_loop(self, sock=None) -> None:
        import zmq

        sock = self._sock if sock is None else sock
        poller, wake_pull, wake_push = open_poller(self._ctx, zmq, sock, self._wake)
        try:
            last_owner_beat, last_beat_sent = time.monotonic(), 0.0
            while not self._stop.is_set():
                last_beat_sent = flush_and_heartbeat(
                    sock,
                    self._wake,
                    rank=_CLIENT_RANK,
                    hb_interval_s=self._heartbeat_interval_s,
                    last_beat_sent=last_beat_sent,
                )
                if wake_pull in dict(poller.poll(_POLL_MS)):
                    self._wake.drain_wake(wake_pull)
                received = 0
                while sock.poll(0) and received < _MAX_FRAMES_PER_ROUND:
                    received += 1
                    last_owner_beat = time.monotonic()
                    if self._handle_inbound(sock.recv_multipart()):
                        return
                if not received and time.monotonic() - last_owner_beat > self._heartbeat_timeout_s:
                    self._mark_dead(f"engine owner silent for more than {self._heartbeat_timeout_s}s")
                    return
        finally:
            self._wake.close(wake_pull, wake_push)

    def _handle_inbound(self, frames: list[bytes]) -> bool:
        if (decoded := decode_wire_frame(frames, 0, label="Remote engine handle")) is None:
            return False
        message, payload = decoded
        if isinstance(message, wire.Heartbeat):
            return False
        if isinstance(message, wire.QueueStats):
            self.queue_stats = message
            return False
        if isinstance(message, wire.Shutdown):
            self._mark_dead(f"engine owner shut down ({message.reason})")
            return True
        if self._plane_handler is not None:
            try:
                self._plane_handler(message, payload)
            except Exception:
                logger.exception("Remote engine handle: plane handler failed")
        return False


class RemoteEngineHandle:
    """Engine-shaped client for one remote eSurge replica over the request plane."""

    def __init__(
        self,
        leader_addr: str,
        control_port: int,
        *,
        auth_token: str,
        client_id: str | None = None,
        tokenizer_source: str | None = None,
        connect_timeout_s: float = 15.0,
        admit_timeout_s: float = 120.0,
        heartbeat_timeout_s: float = 10.0,
        decode_interval_tokens: int = 4,
        decode_interval_secs: float = 0.05,
        tool_parser: str | None = None,
        reasoning_parser: str | None = None,
        model_type: str | None = None,
    ) -> None:
        self._spec = self._registry = self._worker_manager = self._tokenizer_client = self._detokenizer_client = None
        self.tokenizer = self._plane = self._output_pipeline = self._admission = self._fatal = None
        self._channel = _ClientChannel(
            leader_addr=leader_addr,
            control_port=control_port,
            auth_token=auth_token,
            client_id=client_id or f"esurge-client-{uuid.uuid4().hex[:12]}",
            connect_timeout_s=connect_timeout_s,
            heartbeat_timeout_s=heartbeat_timeout_s,
            on_dead=self._on_owner_dead,
        )
        source_label = tokenizer_source
        try:
            self._channel.start()
            spec = self._channel.engine_spec
            source_label = tokenizer_source or (spec.tokenizer_source if spec is not None else None)
            if spec is None or not source_label:
                raise RequestPlaneError(
                    "engine owner returned no usable EngineSpec (missing tokenizer source); cannot bootstrap a remote handle"
                )
            self._spec, self._registry = spec, RequestRegistry()
            self._worker_manager = WorkerManager(source_label)
            self._tokenizer_client, self._detokenizer_client = self._worker_manager.start(
                detokenizer_max_states=max(64, int(spec.max_num_seqs) * 4), tokenizer_endpoint=None
            )
            from easydel.utils.tokenizer_utils import load_tokenizer

            self.tokenizer = load_tokenizer(source_label)
            self._plane = OriginRequestPlane(
                coordinator=self._channel,
                submit_outputs=self._submit_outputs,
                alive=lambda: self._channel.alive,
                rank=_CLIENT_RANK,
                admit_timeout_s=admit_timeout_s,
                info=logger.debug,
            )
            self._output_pipeline = OutputPipeline(
                registry=self._registry,
                detokenizer_client=self._detokenizer_client,
                eos_token_ids=list(spec.eos_token_ids),
                decode_interval_tokens=decode_interval_tokens,
                decode_interval_secs=decode_interval_secs,
                on_stop_strings=self._on_stop_strings,
                on_activity=lambda: None,
                on_fatal=self._on_pipeline_fatal,
            )
            self._output_pipeline.start()
            self.tool_parser, tool_cls, self.reasoning_parser_name, reasoning_cls = resolve_handle_parsers(
                tokenizer=self.tokenizer,
                tool_parser=tool_parser,
                reasoning_parser=reasoning_parser,
                model_type=model_type,
            )
            self._admission = RequestAdmission(
                registry=self._registry,
                scheduler_submit=self._plane.submit_remote,
                tokenizer_client=self._tokenizer_client,
                tokenizer=self.tokenizer,
                context_config=eSurgeContextConfig.coerce_config(None),
                reserve_tokens=int(spec.reserve_tokens),
                max_model_len=int(spec.max_model_len),
                tool_parser_class=tool_cls,
                reasoning_parser_class=reasoning_cls,
                sampling_params_callback=lambda: None,
                generation_config_dict=None,
                primary_eos_token_id=int(spec.eos_token_ids[0]) if spec.eos_token_ids else None,
                eos_token_ids=list(spec.eos_token_ids),
                extra_stops=[],
                ignore_stop_strings_in_reasoning=False,
                on_activity=lambda: None,
                info=logger.debug,
                model_name=spec.esurge_name,
            )
            if not self._channel.alive:
                raise RequestPlaneError(
                    f"engine owner died during remote handle bootstrap: {self._channel.dead_reason or 'link closed'}"
                )
        except BaseException as exc:
            self._cleanup_resources()
            if isinstance(exc, RequestPlaneError) or not isinstance(exc, Exception):
                raise
            raise RequestPlaneError(
                f"remote handle bootstrap failed (tokenizer source {source_label!r}): {exc}"
            ) from exc

    def _abort_inflight_registry(self, *, signal: bool) -> None:
        if (reg := getattr(self, "_registry", None)) is None:
            return
        aborted: list[str] = []
        try:
            with reg.request_lock, reg.output_lock:
                for pid, out in reg.outputs.items():
                    if out.finished:
                        continue
                    out.finished = True
                    aborted.append(pid)
                    for c in out.outputs:
                        if c.finish_reason is None:
                            c.finish_reason = "abort"
                reg.records.clear()
        except Exception:
            if signal:
                raise
            logger.debug("Remote engine handle registry cleanup failed", exc_info=True)
        if signal:
            reg.signal_all()
        elif aborted:
            reg.mark_finished_many(aborted)
        if aborted and (collector := get_metrics_collector()) is not None:
            for pid in aborted:
                collector.complete_request(pid, finish_reason="abort")

    def _cleanup_resources(self) -> None:
        for attr, method, label in (
            ("_channel", "close", "channel close"),
            ("_output_pipeline", "stop", "pipeline stop"),
        ):
            if (obj := getattr(self, attr, None)) is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    logger.debug("Remote engine handle %s failed", label, exc_info=True)
        self._abort_inflight_registry(signal=False)
        if (manager := getattr(self, "_worker_manager", None)) is not None:
            try:
                manager.shutdown()
            except Exception:
                logger.debug("Remote engine handle worker shutdown failed", exc_info=True)

    def _on_owner_dead(self, reason: str) -> None:
        if (plane := getattr(self, "_plane", None)) is not None:
            plane.fail_pending(reason)
        self._abort_inflight_registry(signal=True)
        cid = getattr(getattr(self, "_channel", None), "client_id", "<uninitialized>")
        logger.error("Remote engine handle %s lost its owner: %s", cid, reason)

    def _on_pipeline_fatal(self, exc: BaseException, tb: str) -> None:
        self._fatal = (exc, tb)
        self._registry.signal_all()

    def _on_stop_strings(self, hits: dict[str, str]) -> None:
        self._plane.forward_stop_hits(hits)

    def _submit_outputs(self, bundle) -> None:
        self._output_pipeline.submit(bundle)

    def _raise_if_unusable(self) -> None:
        if self._fatal is not None:
            raise RequestPlaneError(f"remote handle output pipeline failed: {self._fatal[0]}")
        if not self._channel.alive:
            raise RequestPlaneError(f"remote engine is unreachable: {self._channel.dead_reason or 'link closed'}")

    @property
    def esurge_name(self) -> str:
        return self._spec.esurge_name

    @property
    def max_model_len(self) -> int:
        return int(self._spec.max_model_len)

    @property
    def max_num_seqs(self) -> int:
        return int(self._spec.max_num_seqs)

    @property
    def page_size(self) -> int:
        return int(self._spec.page_size)

    @property
    def alive(self) -> bool:
        return self._channel.alive and self._fatal is None

    @property
    def num_pending_requests(self) -> int:
        return int(self._channel.queue_stats.num_waiting)

    @property
    def num_running_requests(self) -> int:
        return int(self._channel.queue_stats.num_running)

    @property
    def pending_prefill_tokens(self) -> int:
        return int(self._channel.queue_stats.pending_prefill_tokens)

    def generate(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | list[str] | None = None,
        use_tqdm: bool = False,
        tool_parser_request: typing.Any | None = None,
    ) -> list[RequestOutput]:
        """Generate completions on the remote engine (blocking)."""
        del use_tqdm
        self._raise_if_unusable()
        prompt_list, raw_ids = normalize_prompts_and_ids(
            prompts, request_id, default_id_factory=self._admission.generate_request_id
        )
        request_ids = typing.cast("list[str]", raw_ids)
        base_params = sampling_params or SamplingParams(max_tokens=128)
        extra = {} if tool_parser_request is None else {"tool_parser_request": tool_parser_request}
        admitted: list[str] = []
        outputs: dict[str, RequestOutput] = {}
        try:
            for prompt, rid in zip(prompt_list, request_ids, strict=True):
                params = self._admission.prepare_sampling_params_for_request(base_params, request_id=rid, prompt=prompt)
                admitted.append(rid)
                self._admission.add_request(rid, prompt, params, **extra)
            for rid in request_ids:
                while True:
                    self._raise_if_unusable()
                    with self._registry.output_lock:
                        out = self._registry.outputs.get(rid)
                        done = out is not None and out.finished
                    if done:
                        self._raise_if_unusable()
                        outputs[rid] = out
                        break
                    self._registry.wait_request(rid, timeout=0.5)
        finally:
            with self._registry.output_lock:
                unfinished = [
                    rid for rid in admitted if (o := self._registry.outputs.get(rid)) is not None and not o.finished
                ]
            for rid in unfinished:
                try:
                    self.abort_request(rid)
                except Exception:
                    logger.debug("Failed to abort unfinished remote request %s", rid, exc_info=True)
            self._forget(admitted)
        return [outputs[rid] for rid in request_ids]

    def _forget(self, request_ids: typing.Iterable[str]) -> None:
        reg = self._registry
        waiters = (reg.events, reg.finish_events, reg.async_waiters)
        with reg.request_lock, reg.output_lock:
            for rid in request_ids:
                output = reg.outputs.pop(rid, None)
                for m in waiters:
                    m.pop(rid, None)
                if output is not None:
                    for c in output.outputs:
                        for m in waiters:
                            m.pop(f"{rid}-{c.index}", None)
                else:
                    prefix, plen = f"{rid}-", len(rid) + 1
                    reg.records.pop(rid, None)
                    for m in (*waiters, reg.records):
                        for k in [k for k in m if k.startswith(prefix) and k[plen:].isdigit()]:
                            m.pop(k, None)

    def stream(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: typing.Any | None = None,
    ) -> typing.Iterator[RequestOutput]:
        """Stream one request's incremental outputs from the remote engine."""
        from easydel.inference.stream_protocol import compute_stream_delta_text

        self._raise_if_unusable()
        prompt = normalize_single_prompt(prompts)
        rid = request_id or self._admission.generate_request_id()
        params = self._admission.prepare_sampling_params_for_request(
            sampling_params or SamplingParams(max_tokens=128), request_id=rid, prompt=prompt
        )
        extra = {} if tool_parser_request is None else {"tool_parser_request": tool_parser_request}
        last_seq, last_text, last_raw, last_reason = -1, "", "", ""
        try:
            self._admission.add_request(rid, prompt, params, **extra)
            while True:
                self._registry.wait_request(rid, timeout=0.5)
                self._raise_if_unusable()
                snapshot = None
                with self._registry.output_lock:
                    out = self._registry.outputs.get(rid)
                    if out is not None and out.update_seq != last_seq:
                        last_seq = out.update_seq
                        delta = compute_stream_delta_text(out.accumulated_text, last_text, out.delta_text)
                        raw_delta = compute_stream_delta_text(
                            out.raw_accumulated_text, last_raw, out.raw_delta_text or ""
                        )
                        reason_delta = compute_stream_delta_text(
                            out.reasoning_content or "", last_reason, out.delta_reasoning_content or ""
                        )
                        last_text, last_raw, last_reason = (
                            out.accumulated_text,
                            out.raw_accumulated_text,
                            out.reasoning_content or "",
                        )
                        snapshot = dataclasses.replace(
                            out,
                            prompt_token_ids=list(out.prompt_token_ids),
                            outputs=[
                                dataclasses.replace(c, token_ids=list(c.token_ids), logprobs=copy.deepcopy(c.logprobs))
                                for c in out.outputs
                            ],
                            delta_text=delta,
                            raw_delta_text=raw_delta,
                            delta_reasoning_content=reason_delta or None,
                            metrics=None,
                            tool_call_delta_history=[],
                        )
                if snapshot is not None:
                    if (
                        not snapshot.finished
                        and snapshot.num_generated_tokens == 0
                        and not (
                            snapshot.delta_text
                            or snapshot.raw_delta_text
                            or snapshot.delta_reasoning_content
                            or snapshot.delta_tool_calls
                        )
                    ):
                        continue
                    yield snapshot
                    if snapshot.finished:
                        return
        finally:
            with self._registry.output_lock:
                unfinished = (out := self._registry.outputs.get(rid)) is not None and not out.finished
            if unfinished:
                self.abort_request(rid)
            self._forget([rid])

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        stream: bool = False,
        chat_template: str | None = None,
        chat_template_kwargs: dict | None = None,
    ):
        """Render a text-only chat prompt through the tokenizer template and run generation."""
        from ..engine.admission import clone_sampling_params
        from ..engine.chat_templating import format_chat_prompt
        from ..esurge_engine import eSurge

        params = clone_sampling_params(sampling_params or SamplingParams(max_tokens=128))
        params.skip_special_tokens = not bool(tools)
        prompt = format_chat_prompt(
            self.tokenizer,
            messages,
            add_generation_prompt=True,
            chat_template=chat_template,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
        )
        tool_req = eSurge._build_tool_parser_request(prompt=prompt, tools=tools, tool_choice=tool_choice)
        if stream:
            return self.stream(prompt, sampling_params=params, request_id=request_id, tool_parser_request=tool_req)
        return self.generate(prompt, sampling_params=params, request_id=request_id, tool_parser_request=tool_req)[0]

    def iter_chat_completion_stream(
        self,
        *,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        chat_template: str | None = None,
        chat_template_kwargs: dict | None = None,
        usage_callback: typing.Callable[[int, int], None] | None = None,
    ):
        """Bridge chat snapshots into OpenAI completion chunks with usage progress."""
        from ...stream_protocol import iter_chat_completion_stream_responses

        outputs = self.chat(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            sampling_params=sampling_params,
            request_id=request_id,
            stream=True,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
        )
        yield from iter_chat_completion_stream_responses(outputs, model=model, usage_callback=usage_callback)

    def iter_responses_stream(
        self,
        *,
        response_id: str,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        include_reasoning_summary: bool = False,
        final_response_overrides=None,
        created_at: int | None = None,
        chat_template: str | None = None,
        chat_template_kwargs: dict | None = None,
        usage_callback: typing.Callable[[int, int], None] | None = None,
    ):
        """Bridge chat snapshots into Responses API frames with usage progress."""
        from ...stream_protocol import iter_responses_stream_frames

        outputs = self.chat(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            sampling_params=sampling_params,
            request_id=request_id,
            stream=True,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
        )
        yield from iter_responses_stream_frames(
            outputs,
            response_id=response_id,
            model=model,
            include_reasoning_summary=include_reasoning_summary,
            final_response_overrides=final_response_overrides,
            created_at=created_at,
            usage_callback=usage_callback,
        )

    def abort_request(self, request_id: str) -> None:
        """Cancel a request: notify the owner and render the abort locally."""
        self._plane.notify_abort(request_id)
        completed_parent_id: str | None = None
        reg = self._registry
        with reg.request_lock, reg.output_lock:
            rec = reg.records.get(request_id)
            parent_id = (rec.parent_request_id or request_id) if rec is not None else request_id
            sample_idx = int(rec.sample_index or 0) if rec is not None and request_id != parent_id else 0
            child_ids = [rid for rid, r in reg.records.items() if rid == request_id or r.parent_request_id == request_id]
            for rid in child_ids:
                reg.records.pop(rid, None)
                if rid != parent_id:
                    reg.events.pop(rid, None)
            if (out := reg.outputs.get(parent_id)) is not None and not out.finished:
                comps = out.outputs if request_id == parent_id else out.outputs[sample_idx : sample_idx + 1]
                changed = False
                for c in comps:
                    if c.finish_reason is None:
                        c.finish_reason, changed = "abort", True
                out.finished = all(c.finish_reason is not None for c in out.outputs)
                if out.finished:
                    completed_parent_id = parent_id
                if changed:
                    out.update_seq += 1
        if completed_parent_id is not None:
            if (collector := get_metrics_collector()) is not None:
                collector.complete_request(completed_parent_id, finish_reason="abort")
            reg.mark_finished(completed_parent_id)
        for rid in child_ids:
            try:
                self._detokenizer_client.reset(rid)
            except Exception:
                logger.debug("Failed to reset detokenizer state for %s", rid, exc_info=True)
        reg.signal(parent_id)

    def close(self) -> None:
        """Tear down the transport, pipeline, and tokenizer workers."""
        self._cleanup_resources()
