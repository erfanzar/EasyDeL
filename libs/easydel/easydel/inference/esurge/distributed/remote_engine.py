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

"""A client-side engine handle over the unified request plane.

:class:`RemoteEngineHandle` speaks to a remote eSurge engine's request
plane exactly like an in-group origin rank does — admissions forward as
``Admit`` messages, raw token deltas come back, and a private local
rendering stack (request registry, tokenizer worker, native detokenizer and
output pipeline) turns them into ``RequestOutput`` objects — except it lives in a
process that is *not* part of the engine's JAX world. It authenticates
with the client role from the P0 handshake, bootstraps its admission
limits from the ``HelloOk`` engine spec, and exposes the engine-adapter
surface (``generate`` / ``stream`` / ``abort_request`` / limits /
``tokenizer``) so API servers and routers can treat it as an engine.

The transport is a single DEALER socket owned by one IO thread
(:class:`_ClientChannel`); caller threads enqueue sends through an outbox
with an inproc wakeup, mirroring the worker coordinator. All plane
semantics (blocking admits, delta application, abort/stop forwarding, id
retirement) are reused verbatim from :class:`OriginRequestPlane` — the
channel just presents the ``send_to_leader`` / ``set_plane_handler``
surface it expects.

Failure model is fail-fast per group: heartbeat loss or a ``Shutdown``
from the owner marks the handle dead, NACKs pending admissions, finishes
every in-flight request as aborted, and makes subsequent calls raise
:class:`RequestPlaneError`. There is no reconnect or request migration —
a router in front (``RoutedEngine``) simply stops picking this handle.
"""

from __future__ import annotations

import copy
import itertools
import queue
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
from .coordinator import format_tcp_endpoint
from .request_plane import OriginRequestPlane, RequestPlaneError, RequestPlaneUnavailable

if typing.TYPE_CHECKING:
    from ..esurge_engine import RequestOutput

_POLL_MS = 50
_CLIENT_WAKE_IDS = itertools.count()

#: Inbound frames handled per IO round before outbound traffic and heartbeats get a turn again.
_MAX_FRAMES_PER_ROUND = 256

#: Client identities never coalesce; the rank field only labels logs/ids.
_CLIENT_RANK = -1


def resolve_handle_parsers(
    *,
    tokenizer: typing.Any,
    tool_parser: str | None,
    reasoning_parser: str | None,
    model_type: str | None,
) -> tuple[str | None, type | None, str | None, type | None]:
    """Resolve the tool and reasoning parsers a remote handle runs, as the owner engine does.

    Explicit names win; ``None`` auto-detects from ``model_type`` and the tokenizer when ``model_type`` is given (a
    handle told nothing about the served model runs no parsers, as before). A tool parser that cannot be built
    against this tokenizer, or an unknown name, disables that parser instead of failing the handle.

    Returns:
        ``(tool_parser_name, tool_parser_class, reasoning_parser_name, reasoning_parser_class)``.
    """
    from ..engine import bootstrap

    if tool_parser is None and model_type is not None:
        tool_parser = bootstrap.auto_detect_tool_parser(tokenizer=tokenizer, model_type=model_type)
    if reasoning_parser is None and model_type is not None:
        reasoning_parser = bootstrap.auto_detect_reasoning_parser_name(tokenizer=tokenizer, model_type=model_type)
    tool_parser_class: type | None = None
    reasoning_parser_class: type | None = None
    if tool_parser:
        from easydel.inference.tools import ToolParserManager
        from easydel.inference.tools.tool_calling_mixin import build_tool_parser_or_none

        try:
            parser_class = ToolParserManager.get_tool_parser(tool_parser)
        except KeyError:
            logger.warning("Tool parser '%s' not found; the remote handle runs without one", tool_parser)
            parser_class = None
        if parser_class is not None and build_tool_parser_or_none(
            parser_class, tokenizer, context=f"tool parser '{tool_parser}'"
        ):
            tool_parser_class = parser_class
        else:
            tool_parser = None
    if reasoning_parser:
        from easydel.inference.reasoning import ReasoningParserManager

        try:
            reasoning_parser_class = ReasoningParserManager.get_reasoning_parser(reasoning_parser)
        except KeyError:
            logger.warning("Reasoning parser '%s' not found; the remote handle runs without one", reasoning_parser)
            reasoning_parser = None
    return tool_parser, tool_parser_class, reasoning_parser, reasoning_parser_class


class _ClientChannel:
    """One DEALER + IO thread speaking the request plane's client role.

    Presents the two-method surface :class:`OriginRequestPlane` expects
    from its coordinator (``send_to_leader`` / ``set_plane_handler``) while
    owning the handshake, heartbeat liveness watch, and queue-stats intake
    itself.

    Args:
        leader_addr: Owner engine's control-plane host.
        control_port: Owner engine's control-plane port.
        auth_token: Shared plane secret.
        client_id: Stable identity string (also the ZMQ identity).
        connect_timeout_s: HelloOk wait budget.
        heartbeat_interval_s: Client beacon cadence (keeps ROUTER paths warm).
        heartbeat_timeout_s: Owner silence tolerated before declaring death.
        on_dead: Callback invoked once (with a reason) when the owner is lost.
    """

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
        self._auth_token = str(auth_token)
        self.client_id = str(client_id)
        self._connect_timeout_s = float(connect_timeout_s)
        self._heartbeat_interval_s = float(heartbeat_interval_s)
        self._heartbeat_timeout_s = float(heartbeat_timeout_s)
        self._on_dead = on_dead

        self.engine_spec: wire.EngineSpec | None = None
        self.queue_stats: wire.QueueStats = wire.QueueStats()
        self._plane_handler: typing.Callable[[wire.WireMessage, bytes | None], None] | None = None

        self._sock = None
        self._ctx = None
        self._outbox: queue.Queue = queue.Queue()
        self._wake_endpoint = f"inproc://esurge-client-wake-{next(_CLIENT_WAKE_IDS)}"
        self._wake_push = None
        self._wake_lock = threading.Lock()
        self._stop = threading.Event()
        self._io_thread: threading.Thread | None = None
        self._dead_reason: str | None = None

    def set_plane_handler(self, handler: typing.Callable[[wire.WireMessage, bytes | None], None] | None) -> None:
        """Install the request-plane inbound handler (AdmitAck/OutputUpdate)."""
        self._plane_handler = handler

    def send_to_leader(self, header: wire.WireMessage, payload: bytes | None = None) -> None:
        """Queue a message for the owner from any thread."""
        self._outbox.put((wire.encode_message(header), payload))
        with self._wake_lock:
            if self._wake_push is not None:
                try:
                    self._wake_push.send(b"", flags=1)  # zmq.DONTWAIT
                except Exception:
                    pass

    @property
    def alive(self) -> bool:
        """Whether the owner link is up (handshaken and heartbeating)."""
        return self._dead_reason is None and self._sock is not None

    @property
    def dead_reason(self) -> str | None:
        """Why the link died, or ``None`` while healthy."""
        return self._dead_reason

    def start(self) -> None:
        """Connect, Hello as a client, and spawn the IO thread."""
        import zmq

        if self._sock is not None:
            return
        self._ctx = zmq.Context.instance()
        sock = self._ctx.socket(zmq.DEALER)
        try:
            sock.setsockopt(zmq.IDENTITY, self.client_id.encode())
            sock.setsockopt(zmq.LINGER, 500)
            sock.setsockopt(zmq.SNDHWM, 0)
            sock.setsockopt(zmq.RCVHWM, 0)
            try:
                sock.setsockopt(zmq.IPV6, 1)
            except zmq.ZMQError:
                pass
            sock.connect(self._endpoint)
            sock.send_multipart(
                [
                    wire.encode_message(
                        wire.Hello(
                            rank=_CLIENT_RANK,
                            world_size=0,
                            config_fingerprint="",
                            auth=self._auth_token,
                            role=wire.ROLE_CLIENT,
                            client_id=self.client_id,
                        )
                    )
                ]
            )
            if not sock.poll(int(self._connect_timeout_s * 1000)):
                raise RequestPlaneUnavailable(
                    f"no HelloOk from engine owner at {self._endpoint} within {self._connect_timeout_s}s"
                )
            frames = sock.recv_multipart()
            if not frames:
                raise RequestPlaneError(f"empty handshake reply from {self._endpoint}")
            try:
                message = wire.decode_message(frames[0])
            except Exception as exc:
                raise RequestPlaneError(f"undecodable handshake reply from {self._endpoint}: {exc}") from exc
            if not isinstance(message, wire.HelloOk):
                raise RequestPlaneError(f"unexpected handshake reply {type(message).__name__}")
            self.engine_spec = message.engine_spec
            thread = threading.Thread(target=self._io_loop, args=(sock,), name="eSurgeRemoteEngineIO", daemon=True)
            self._sock = sock
            self._io_thread = thread
            started = False
            try:
                thread.start()
                started = True
            finally:
                if not started:
                    self._io_thread = None
                    self._sock = None
        except BaseException:
            if self._sock is None:
                sock.close(linger=0)
            raise

    def close(self) -> None:
        """Stop the IO thread and close the socket."""
        self._stop.set()
        with self._wake_lock:
            if self._wake_push is not None:
                try:
                    self._wake_push.send(b"", flags=1)  # zmq.DONTWAIT
                except Exception:
                    pass
        thread = self._io_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        if self._sock is not None:
            self._sock.close(linger=500)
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

        if sock is None:
            sock = self._sock
        wake_pull = None
        wake_push = None
        try:
            wake_pull = self._ctx.socket(zmq.PULL)
            wake_pull.bind(self._wake_endpoint)
            wake_push = self._ctx.socket(zmq.PUSH)
            wake_push.connect(self._wake_endpoint)
            with self._wake_lock:
                self._wake_push = wake_push
            poller = zmq.Poller()
            poller.register(sock, zmq.POLLIN)
            poller.register(wake_pull, zmq.POLLIN)
            last_owner_beat = time.monotonic()
            last_beat_sent = 0.0
            while not self._stop.is_set():
                try:
                    while True:
                        header, payload = self._outbox.get_nowait()
                        frames = [header]
                        if payload is not None:
                            frames.append(payload)
                        sock.send_multipart(frames)
                except queue.Empty:
                    pass

                now = time.monotonic()
                if now - last_beat_sent >= self._heartbeat_interval_s:
                    sock.send_multipart([wire.encode_message(wire.Heartbeat(rank=_CLIENT_RANK, ts=time.time()))])
                    last_beat_sent = now

                events = dict(poller.poll(_POLL_MS))
                if wake_pull in events:
                    while wake_pull.poll(0):
                        wake_pull.recv()
                # Drain everything already queued before judging liveness: a busy process that reaches this loop late
                # must not declare a healthy owner dead while its heartbeats sit unread in the socket.
                received = 0
                while sock.poll(0) and received < _MAX_FRAMES_PER_ROUND:
                    frames = sock.recv_multipart()
                    received += 1
                    last_owner_beat = time.monotonic()
                    if self._handle_inbound(frames):
                        return
                if not received and time.monotonic() - last_owner_beat > self._heartbeat_timeout_s:
                    self._mark_dead(f"engine owner silent for more than {self._heartbeat_timeout_s}s")
                    return
        finally:
            with self._wake_lock:
                if self._wake_push is wake_push:
                    self._wake_push = None
            if wake_push is not None:
                try:
                    wake_push.close(linger=0)
                except Exception:
                    pass
            if wake_pull is not None:
                try:
                    wake_pull.close(linger=0)
                except Exception:
                    pass

    def _handle_inbound(self, frames: list[bytes]) -> bool:
        """Dispatch one inbound frame set; returns ``True`` when the link is over (owner shut down)."""
        if not frames:
            logger.warning("Remote engine handle: dropping empty frame set")
            return False
        try:
            message = wire.decode_message(frames[0])
        except Exception:
            logger.warning("Remote engine handle: dropping undecodable frame")
            return False
        if isinstance(message, wire.Heartbeat):
            return False
        if isinstance(message, wire.QueueStats):
            self.queue_stats = message
            return False
        if isinstance(message, wire.Shutdown):
            self._mark_dead(f"engine owner shut down ({message.reason})")
            return True
        handler = self._plane_handler
        if handler is not None:
            payload = frames[1] if len(frames) > 1 else None
            try:
                handler(message, payload)
            except Exception:
                logger.exception("Remote engine handle: plane handler failed")
        return False


class RemoteEngineHandle:
    """An engine-shaped client for one remote eSurge replica.

    Exposes the adapter surface (``generate``/``stream``/``abort_request``/
    ``esurge_name``/``max_model_len``/``max_num_seqs``/``tokenizer``/queue
    counters) backed entirely by the remote engine's request plane and a
    local rendering stack. Construction blocks until the handshake returns
    the engine spec and the tokenizer/detokenizer workers are up.

    Args:
        leader_addr: Owner engine's control-plane host.
        control_port: Owner engine's control-plane port.
        auth_token: Shared plane secret.
        client_id: Stable identity; auto-generated when omitted.
        tokenizer_source: Override for the tokenizer id/path; defaults to
            the owner's ``engine_spec.tokenizer_source``.
        connect_timeout_s: Handshake wait budget.
        admit_timeout_s: Per-admission ack deadline.
        heartbeat_timeout_s: Owner silence tolerated before the handle dies.
        decode_interval_tokens: Streaming decode cadence (tokens).
        decode_interval_secs: Streaming decode cadence (seconds).
        tool_parser: Tool parser name the handle runs on outputs; ``None``
            auto-detects from ``model_type`` and the tokenizer.
        reasoning_parser: Reasoning parser name; ``None`` auto-detects.
        model_type: The served model's ``model_type`` (auto-detection hint).
    """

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
        # Pre-initialize attributes touched by _on_owner_dead and cleanup before
        # starting the channel IO thread, so an early owner death never raises AttributeError.
        self._spec: wire.EngineSpec | None = None
        self._registry: RequestRegistry | None = None
        self._worker_manager: WorkerManager | None = None
        self._tokenizer_client = None
        self._detokenizer_client = None
        self.tokenizer = None
        self._plane: OriginRequestPlane | None = None
        self._output_pipeline: OutputPipeline | None = None
        self._admission: RequestAdmission | None = None
        self._fatal: tuple[BaseException, str] | None = None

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
        # Bootstrap failures (including channel start interruption, bad tokenizer id,
        # worker spawn trouble, pipeline/parser/admission init errors, or owner
        # death mid-bootstrap) close every acquired resource; RequestPlaneUnavailable
        # and other RequestPlaneErrors propagate unchanged so callers can retry
        # unavailable endpoints without masking permanent failures.
        try:
            self._channel.start()
            spec = self._channel.engine_spec
            source_label = tokenizer_source or (spec.tokenizer_source if spec is not None else None)
            if spec is None or (not spec.tokenizer_source and not tokenizer_source):
                raise RequestPlaneError(
                    "engine owner returned no usable EngineSpec (missing tokenizer source); "
                    "cannot bootstrap a remote handle"
                )
            self._spec = spec
            self._registry = RequestRegistry()
            self._worker_manager = WorkerManager(tokenizer_source or spec.tokenizer_source)
            self._tokenizer_client, self._detokenizer_client = self._worker_manager.start(
                detokenizer_max_states=max(64, int(spec.max_num_seqs) * 4),
                tokenizer_endpoint=None,
            )
            from easydel.utils.tokenizer_utils import load_tokenizer

            self.tokenizer = load_tokenizer(tokenizer_source or spec.tokenizer_source)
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
            # The handle renders outputs itself, so it runs the tool/reasoning parsers the owner engine would.
            self.tool_parser, tool_parser_class, self.reasoning_parser_name, reasoning_parser_class = (
                resolve_handle_parsers(
                    tokenizer=self.tokenizer,
                    tool_parser=tool_parser,
                    reasoning_parser=reasoning_parser,
                    model_type=model_type,
                )
            )
            self._admission = RequestAdmission(
                registry=self._registry,
                scheduler_submit=self._plane.submit_remote,
                tokenizer_client=self._tokenizer_client,
                tokenizer=self.tokenizer,
                context_config=eSurgeContextConfig.coerce_config(None),
                reserve_tokens=int(spec.reserve_tokens),
                max_model_len=int(spec.max_model_len),
                tool_parser_class=tool_parser_class,
                reasoning_parser_class=reasoning_parser_class,
                sampling_params_callback=lambda: None,
                generation_config_dict=None,
                primary_eos_token_id=(int(spec.eos_token_ids[0]) if spec.eos_token_ids else None),
                eos_token_ids=list(spec.eos_token_ids),
                extra_stops=[],
                ignore_stop_strings_in_reasoning=False,
                on_activity=lambda: None,
                info=logger.debug,
                # Tag requests with the served engine name: ``/metrics`` summarizes the collector per engine name, so
                # untagged requests never show up in it.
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

    def _cleanup_resources(self) -> None:
        """Best-effort teardown of any resources initialized so far."""
        channel = getattr(self, "_channel", None)
        if channel is not None:
            try:
                channel.close()
            except Exception:
                logger.debug("Remote engine handle channel close failed", exc_info=True)
        pipeline = getattr(self, "_output_pipeline", None)
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                logger.debug("Remote engine handle pipeline stop failed", exc_info=True)
        registry = getattr(self, "_registry", None)
        if registry is not None:
            aborted_parent_ids: list[str] = []
            try:
                with registry.request_lock, registry.output_lock:
                    for parent_id, output in registry.outputs.items():
                        if output.finished:
                            continue
                        output.finished = True
                        aborted_parent_ids.append(parent_id)
                        for completion in output.outputs:
                            if completion.finish_reason is None:
                                completion.finish_reason = "abort"
                    registry.records.clear()
            except Exception:
                logger.debug("Remote engine handle registry cleanup failed", exc_info=True)
            if aborted_parent_ids:
                registry.mark_finished_many(aborted_parent_ids)
                metrics_collector = get_metrics_collector()
                if metrics_collector is not None:
                    for parent_id in aborted_parent_ids:
                        metrics_collector.complete_request(parent_id, finish_reason="abort")
        manager = getattr(self, "_worker_manager", None)
        if manager is not None:
            try:
                manager.shutdown()
            except Exception:
                logger.debug("Remote engine handle worker shutdown failed", exc_info=True)

    def _on_owner_dead(self, reason: str) -> None:
        plane = getattr(self, "_plane", None)
        if plane is not None:
            plane.fail_pending(reason)
        registry = getattr(self, "_registry", None)
        aborted_parent_ids: list[str] = []
        if registry is not None:
            with registry.request_lock, registry.output_lock:
                for parent_id, output in registry.outputs.items():
                    if output.finished:
                        continue
                    output.finished = True
                    aborted_parent_ids.append(parent_id)
                    for completion in output.outputs:
                        if completion.finish_reason is None:
                            completion.finish_reason = "abort"
                registry.records.clear()
            registry.signal_all()
        if aborted_parent_ids:
            metrics_collector = get_metrics_collector()
            if metrics_collector is not None:
                for parent_id in aborted_parent_ids:
                    metrics_collector.complete_request(parent_id, finish_reason="abort")
        channel = getattr(self, "_channel", None)
        client_id = getattr(channel, "client_id", "<uninitialized>") if channel is not None else "<uninitialized>"
        logger.error("Remote engine handle %s lost its owner: %s", client_id, reason)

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
        """The remote engine's display name."""
        return self._spec.esurge_name

    @property
    def max_model_len(self) -> int:
        """The remote engine's context limit."""
        return int(self._spec.max_model_len)

    @property
    def max_num_seqs(self) -> int:
        """The remote engine's concurrency limit."""
        return int(self._spec.max_num_seqs)

    @property
    def page_size(self) -> int:
        """The remote engine's KV page size (prefix-affinity alignment)."""
        return int(self._spec.page_size)

    @property
    def alive(self) -> bool:
        """Whether the owner link is healthy."""
        return self._channel.alive and self._fatal is None

    @property
    def num_pending_requests(self) -> int:
        """Owner-reported waiting-queue depth (heartbeat-fresh)."""
        return int(self._channel.queue_stats.num_waiting)

    @property
    def num_running_requests(self) -> int:
        """Owner-reported running-set size (heartbeat-fresh)."""
        return int(self._channel.queue_stats.num_running)

    @property
    def pending_prefill_tokens(self) -> int:
        """Owner-reported uncomputed prompt tokens — the JSQ cost signal."""
        return int(self._channel.queue_stats.pending_prefill_tokens)

    def generate(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | list[str] | None = None,
        use_tqdm: bool = False,
        tool_parser_request: typing.Any | None = None,
    ) -> list[RequestOutput]:
        """Generate completions on the remote engine (blocking).

        Mirrors ``eSurge.generate`` semantics for the adapter surface.

        Args:
            prompts: One prompt or a batch.
            sampling_params: Generation parameters (default ``max_tokens=128``).
            request_id: Optional explicit id(s).
            use_tqdm: Accepted for signature parity; ignored.
            tool_parser_request: Request context (tools, tool_choice) for
                the handle's tool parser.

        Returns:
            One finished ``RequestOutput`` per prompt.

        Raises:
            RequestPlaneError: If the owner rejects an admission or dies
                mid-generation.
        """
        del use_tqdm
        self._raise_if_unusable()
        if isinstance(prompts, str):
            prompts = [prompts]
        elif len(prompts) == 0:
            raise ValueError("Empty prompt list provided")
        if request_id is None:
            request_ids = [self._admission.generate_request_id() for _ in prompts]
        elif isinstance(request_id, str):
            if len(prompts) != 1:
                raise ValueError("request_id must be a list when providing multiple prompts.")
            request_ids = [request_id]
        else:
            request_ids = list(request_id)
            if len(request_ids) != len(prompts):
                raise ValueError("Length of request_id list must match number of prompts.")

        base_params = sampling_params or SamplingParams(max_tokens=128)
        admitted_ids: list[str] = []
        outputs: dict[str, RequestOutput] = {}
        try:
            for prompt, rid in zip(prompts, request_ids, strict=True):
                params = self._admission.prepare_sampling_params_for_request(base_params, request_id=rid, prompt=prompt)
                extra = {} if tool_parser_request is None else {"tool_parser_request": tool_parser_request}
                admitted_ids.append(rid)
                self._admission.add_request(rid, prompt, params, **extra)

            for rid in request_ids:
                # Wait on this request's own event: a shared wakeup would rouse every waiting caller on every
                # token update of any request, which at hundreds in flight costs the front a core by itself.
                while True:
                    self._raise_if_unusable()
                    with self._registry.output_lock:
                        output = self._registry.outputs.get(rid)
                        finished = output is not None and output.finished
                    if finished:
                        # Re-check liveness after observing finished: _on_owner_dead marks in-flight outputs
                        # finished with finish_reason="abort", which must surface as RequestPlaneError.
                        self._raise_if_unusable()
                        outputs[rid] = output
                        break
                    self._registry.wait_request(rid, timeout=0.5)
        finally:
            unfinished_ids: list[str] = []
            with self._registry.output_lock:
                for rid in admitted_ids:
                    output = self._registry.outputs.get(rid)
                    if output is not None and not output.finished:
                        unfinished_ids.append(rid)
            for rid in unfinished_ids:
                try:
                    self.abort_request(rid)
                except Exception:
                    logger.debug("Failed to abort unfinished remote request %s", rid, exc_info=True)
            self._forget(admitted_ids)
        return [outputs[rid] for rid in request_ids]

    def _forget(self, request_ids: typing.Iterable[str]) -> None:
        """Drop a caller's finished (or abandoned) requests from the handle: nothing else ever reads them again."""
        with self._registry.request_lock, self._registry.output_lock:
            for rid in request_ids:
                output = self._registry.outputs.pop(rid, None)
                self._registry.events.pop(rid, None)
                self._registry.finish_events.pop(rid, None)
                self._registry.async_waiters.pop(rid, None)
                if output is not None:
                    for completion in output.outputs:
                        child_rid = f"{rid}-{completion.index}"
                        self._registry.events.pop(child_rid, None)
                        self._registry.finish_events.pop(child_rid, None)
                        self._registry.async_waiters.pop(child_rid, None)
                else:
                    # Clean up any child event or partial record entries left by a failed admission.
                    prefix = f"{rid}-"
                    for key in [k for k in self._registry.events if k.startswith(prefix) and k[len(prefix) :].isdigit()]:
                        self._registry.events.pop(key, None)
                    for key in [
                        k for k in self._registry.finish_events if k.startswith(prefix) and k[len(prefix) :].isdigit()
                    ]:
                        self._registry.finish_events.pop(key, None)
                    for key in [
                        k for k in self._registry.async_waiters if k.startswith(prefix) and k[len(prefix) :].isdigit()
                    ]:
                        self._registry.async_waiters.pop(key, None)
                    self._registry.records.pop(rid, None)
                    for key in [
                        k for k in self._registry.records if k.startswith(prefix) and k[len(prefix) :].isdigit()
                    ]:
                        self._registry.records.pop(key, None)

    def stream(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: typing.Any | None = None,
    ) -> typing.Iterator[RequestOutput]:
        """Stream one request's incremental outputs from the remote engine.

        Args:
            prompts: One prompt (or single-element list).
            sampling_params: Generation parameters (default ``max_tokens=128``).
            request_id: Optional explicit id.
            tool_parser_request: Request context (tools, tool_choice) for
                the handle's tool parser.

        Yields:
            ``RequestOutput`` snapshots as the origin-side pipeline renders
            new deltas, ending with ``finished=True``.
        """
        from easydel.inference.stream_protocol import compute_stream_delta_text

        from ..esurge_engine import CompletionOutput, RequestOutput

        self._raise_if_unusable()
        if isinstance(prompts, list):
            if len(prompts) == 0:
                raise ValueError("Empty prompt list provided")
            prompt = prompts[0]
        else:
            prompt = prompts
        rid = request_id or self._admission.generate_request_id()
        params = self._admission.prepare_sampling_params_for_request(
            sampling_params or SamplingParams(max_tokens=128), request_id=rid, prompt=prompt
        )
        extra = {} if tool_parser_request is None else {"tool_parser_request": tool_parser_request}

        last_update_seq = -1
        last_accumulated_text = ""
        last_raw_accumulated_text = ""
        last_accumulated_reasoning = ""
        try:
            self._admission.add_request(rid, prompt, params, **extra)
            while True:
                self._registry.wait_request(rid, timeout=0.5)
                self._raise_if_unusable()
                snapshot = None
                with self._registry.output_lock:
                    output = self._registry.outputs.get(rid)
                    if output is not None and output.update_seq != last_update_seq:
                        last_update_seq = output.update_seq
                        # Snapshot-diff every delta against the last *yielded*
                        # snapshot: pipeline updates between wakeups must not
                        # drop stream chunks (text, raw text or reasoning).
                        snapshot_delta = compute_stream_delta_text(
                            output.accumulated_text, last_accumulated_text, output.delta_text
                        )
                        snapshot_raw_delta = compute_stream_delta_text(
                            output.raw_accumulated_text, last_raw_accumulated_text, output.raw_delta_text or ""
                        )
                        snapshot_reasoning_delta = compute_stream_delta_text(
                            output.reasoning_content or "",
                            last_accumulated_reasoning,
                            output.delta_reasoning_content or "",
                        )
                        last_accumulated_text = output.accumulated_text
                        last_raw_accumulated_text = output.raw_accumulated_text
                        last_accumulated_reasoning = output.reasoning_content or ""
                        snapshot = RequestOutput(
                            request_id=output.request_id,
                            prompt=output.prompt,
                            prompt_token_ids=list(output.prompt_token_ids),
                            outputs=[
                                CompletionOutput(
                                    index=completion.index,
                                    text=completion.text,
                                    token_ids=list(completion.token_ids),
                                    logprobs=copy.deepcopy(completion.logprobs),
                                    cumulative_logprob=completion.cumulative_logprob,
                                    finish_reason=completion.finish_reason,
                                    tool_calls=completion.tool_calls,
                                    reasoning_content=completion.reasoning_content,
                                    raw_text=completion.raw_text,
                                    weight_version_segments=completion.weight_version_segments,
                                    oldest_kv_weight_version=completion.oldest_kv_weight_version,
                                )
                                for completion in output.outputs
                            ],
                            finished=output.finished,
                            accumulated_text=output.accumulated_text,
                            delta_text=snapshot_delta,
                            raw_accumulated_text=output.raw_accumulated_text,
                            raw_delta_text=snapshot_raw_delta,
                            tokens_per_second=output.tokens_per_second,
                            num_generated_tokens=output.num_generated_tokens,
                            time_spent_generating=output.time_spent_generating,
                            first_token_time=output.first_token_time,
                            processing_time=output.processing_time,
                            update_seq=output.update_seq,
                            delta_seq=output.delta_seq,
                            tool_calls=output.tool_calls,
                            delta_tool_calls=output.delta_tool_calls,
                            reasoning_content=output.reasoning_content,
                            delta_reasoning_content=snapshot_reasoning_delta or None,
                        )
                if snapshot is not None:
                    if (
                        not snapshot.finished
                        and snapshot.num_generated_tokens == 0
                        and not snapshot.delta_text
                        and not snapshot.raw_delta_text
                        and not snapshot.delta_reasoning_content
                        and not snapshot.delta_tool_calls
                    ):
                        continue
                    yield snapshot
                    if snapshot.finished:
                        return
        finally:
            with self._registry.output_lock:
                output = self._registry.outputs.get(rid)
                unfinished = output is not None and not output.finished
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
        """Chat interface over the remote engine (text-only).

        Renders the conversation through the handle's tokenizer chat
        template and forwards it as a plain generation. Multimodal content
        needs the owner's processor and is not supported through a remote
        handle.

        Args:
            messages: OpenAI-style message dicts.
            tools: Tool definitions rendered into the template; when
                present, special tokens are preserved so the model can emit
                tool calls.
            tool_choice: Passed to the tool parser with ``tools``.
            sampling_params: Generation parameters (default ``max_tokens=128``).
            request_id: Optional explicit id.
            stream: Yield incremental snapshots instead of blocking.
            chat_template: Optional template override.
            chat_template_kwargs: Extra ``apply_chat_template`` kwargs.

        Returns:
            A finished ``RequestOutput`` (``stream=False``) or an iterator
            of incremental snapshots (``stream=True``).
        """
        from ..engine.admission import clone_sampling_params
        from ..engine.chat_templating import format_chat_prompt
        from ..esurge_engine import eSurge

        params = clone_sampling_params(sampling_params or SamplingParams(max_tokens=128))
        if tools:
            params.skip_special_tokens = False
        else:
            params.skip_special_tokens = True
        prompt = format_chat_prompt(
            self.tokenizer,
            messages,
            add_generation_prompt=True,
            chat_template=chat_template,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
        )
        # The tool parser reads the request's tools and tool_choice, exactly as on the owner engine's chat path.
        tool_request = eSurge._build_tool_parser_request(prompt=prompt, tools=tools, tool_choice=tool_choice)
        if stream:
            return self.stream(prompt, sampling_params=params, request_id=request_id, tool_parser_request=tool_request)
        return self.generate(prompt, sampling_params=params, request_id=request_id, tool_parser_request=tool_request)[0]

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
        """Bridge chat snapshots into chunks, reporting cumulative usage before deltas."""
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
        """Bridge chat snapshots into Responses frames with cumulative usage progress."""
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
        """Cancel a request: notify the owner, render the abort locally."""
        self._plane.notify_abort(request_id)
        completed_parent_id: str | None = None
        with self._registry.request_lock, self._registry.output_lock:
            record = self._registry.records.get(request_id)
            parent_id = (record.parent_request_id or request_id) if record is not None else request_id
            sample_index = int(record.sample_index or 0) if record is not None and request_id != parent_id else 0
            child_ids = [
                rid
                for rid, child_record in self._registry.records.items()
                if rid == request_id or child_record.parent_request_id == request_id
            ]
            for rid in child_ids:
                self._registry.records.pop(rid, None)
                if rid != parent_id:
                    self._registry.events.pop(rid, None)
            output = self._registry.outputs.get(parent_id)
            if output is not None and not output.finished:
                completions = (
                    output.outputs if request_id == parent_id else output.outputs[sample_index : sample_index + 1]
                )
                changed = False
                for completion in completions:
                    if completion.finish_reason is None:
                        completion.finish_reason = "abort"
                        changed = True
                output.finished = all(completion.finish_reason is not None for completion in output.outputs)
                if output.finished:
                    completed_parent_id = parent_id
                if changed:
                    output.update_seq += 1
        if completed_parent_id is not None:
            metrics_collector = get_metrics_collector()
            if metrics_collector is not None:
                metrics_collector.complete_request(completed_parent_id, finish_reason="abort")
            self._registry.mark_finished(completed_parent_id)
        for rid in child_ids:
            try:
                self._detokenizer_client.reset(rid)
            except Exception:
                logger.debug("Failed to reset detokenizer state for %s", rid, exc_info=True)
        self._registry.signal(parent_id)

    def close(self) -> None:
        """Tear down the transport, pipeline, and tokenizer workers."""
        self._cleanup_resources()
