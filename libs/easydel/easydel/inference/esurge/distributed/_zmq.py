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

"""Shared ZeroMQ socket, inproc-wakeup outbox, handshake, and prompt-normalization helpers."""

from __future__ import annotations

import contextlib
import itertools
import queue
import threading
import time
import typing as tp

from ..logger import logger
from . import wire

_WAKE_IDS = itertools.count()


def configure_zmq_socket(sock: tp.Any, zmq: tp.Any) -> None:
    """Apply standard control-plane ZMQ options (no HWM drops, dual-stack IPv6, 500ms linger)."""
    for opt, val in ((zmq.LINGER, 500), (zmq.SNDHWM, 0), (zmq.RCVHWM, 0)):
        sock.setsockopt(opt, val)
    with contextlib.suppress(zmq.ZMQError):
        sock.setsockopt(zmq.IPV6, 1)


def close_sockets(*pairs: tuple[tp.Any, int]) -> None:
    """Best-effort close of ``(socket, linger_ms)`` pairs."""
    for sock, linger in pairs:
        if sock is not None:
            with contextlib.suppress(Exception):
                sock.close(linger=linger)


def send_wire(sock: tp.Any, header_bytes: bytes, payload: bytes | None = None, *, identity: bytes | None = None) -> None:
    """Send a 1-, 2-, or 3-frame ZeroMQ wire message."""
    frames = [header_bytes] if identity is None else [identity, header_bytes]
    if payload is not None:
        frames.append(payload)
    sock.send_multipart(frames)


def decode_wire_frame(
    frames: list[bytes], header_idx: int, *, label: str
) -> tuple[wire.WireMessage, bytes | None] | None:
    """Decode header at ``header_idx`` and return ``(message, optional_payload)`` or ``None``."""
    if len(frames) <= header_idx:
        logger.warning("%s: dropping malformed %d-frame message", label, len(frames))
        return None
    try:
        message = wire.decode_message(frames[header_idx])
    except Exception:
        logger.warning("%s: dropping undecodable frame", label)
        return None
    return message, (frames[header_idx + 1] if len(frames) > header_idx + 1 else None)


class InprocWakeOutbox:
    """Thread-safe outbox paired with an inproc PULL/PUSH socket to interrupt ZMQ poll loops."""

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self.queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._push: tp.Any = None

    def put(self, item: tp.Any) -> None:
        self.queue.put(item)
        self.poke()

    def poke(self) -> None:
        with self._lock:
            if self._push is not None:
                with contextlib.suppress(Exception):
                    self._push.send(b"", flags=1)  # zmq.DONTWAIT

    def clear(self) -> None:
        for _ in self.drain_items():
            pass

    def drain_items(self) -> tp.Iterator[tp.Any]:
        while True:
            try:
                yield self.queue.get_nowait()
            except queue.Empty:
                return

    def open(self, ctx: tp.Any, zmq: tp.Any) -> tuple[tp.Any, tp.Any]:
        endpoint = f"inproc://esurge-{self._prefix}-wake-{next(_WAKE_IDS)}"
        pull = push = None
        try:
            pull = ctx.socket(zmq.PULL)
            pull.bind(endpoint)
            push = ctx.socket(zmq.PUSH)
            push.connect(endpoint)
        except BaseException:
            close_sockets((push, 0), (pull, 0))
            raise
        with self._lock:
            self._push = push
        return pull, push

    @staticmethod
    def drain_wake(pull: tp.Any) -> None:
        while pull.poll(0):
            pull.recv()

    def close(self, pull: tp.Any, push: tp.Any) -> None:
        with self._lock:
            if self._push is push:
                self._push = None
        close_sockets((push, 0), (pull, 0))


def open_poller(ctx: tp.Any, zmq: tp.Any, sock: tp.Any, wake: InprocWakeOutbox) -> tuple[tp.Any, tp.Any, tp.Any]:
    """Open ``wake`` inproc sockets and register ``(sock, wake_pull)`` on a fresh ZMQ poller."""
    wake_pull, wake_push = wake.open(ctx, zmq)
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    poller.register(wake_pull, zmq.POLLIN)
    return poller, wake_pull, wake_push


def flush_and_heartbeat(
    sock: tp.Any, wake: InprocWakeOutbox, *, rank: int, hb_interval_s: float, last_beat_sent: float
) -> float:
    """Drain queued outbound frames onto ``sock`` and send a periodic ``Heartbeat``."""
    for header, payload in wake.drain_items():
        send_wire(sock, header, payload)
    now = time.monotonic()
    if now - last_beat_sent >= hb_interval_s:
        send_wire(sock, wire.encode_message(wire.Heartbeat(rank=rank, ts=time.time())))
        return now
    return last_beat_sent


def dial_dealer_hello(
    ctx: tp.Any,
    zmq: tp.Any,
    *,
    endpoint: str,
    identity: bytes,
    hello: wire.Hello,
    timeout_s: float,
    timeout_exc: type[Exception],
    error_exc: type[Exception],
    label: str,
) -> tuple[tp.Any, wire.HelloOk]:
    """Connect a DEALER socket, perform the ``Hello``/``HelloOk`` handshake, and close on error."""
    sock = ctx.socket(zmq.DEALER)
    prefix = f"{label}: " if label else ""
    try:
        sock.setsockopt(zmq.IDENTITY, identity)
        configure_zmq_socket(sock, zmq)
        sock.connect(endpoint)
        sock.send_multipart([wire.encode_message(hello)])
        if not sock.poll(int(timeout_s * 1000)):
            raise timeout_exc(f"{prefix}no HelloOk from {endpoint} within {timeout_s}s")
        if not (frames := sock.recv_multipart()):
            raise error_exc(f"{prefix}empty handshake reply from {endpoint}")
        try:
            message = wire.decode_message(frames[0])
        except Exception as exc:
            raise error_exc(f"{prefix}undecodable handshake reply from {endpoint}: {exc}") from exc
        if not isinstance(message, wire.HelloOk):
            raise error_exc(f"{prefix}unexpected handshake reply {type(message).__name__}")
        return sock, message
    except BaseException:
        sock.close(linger=0)
        raise


def normalize_prompts_and_ids(
    prompts: str | list[str],
    request_id: str | list[str] | None,
    *,
    default_id_factory: tp.Callable[[], str] | None = None,
) -> tuple[list[str], list[str | None]]:
    """Validate and normalize batch ``prompts`` and ``request_id`` arguments."""
    prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
    if not prompt_list:
        raise ValueError("Empty prompt list provided")
    if request_id is None:
        ids: list[str | None] = (
            [default_id_factory() for _ in prompt_list] if default_id_factory is not None else [None] * len(prompt_list)
        )
    elif isinstance(request_id, str):
        if len(prompt_list) != 1:
            raise ValueError("request_id must be a list when providing multiple prompts.")
        ids = [request_id]
    else:
        ids = list(request_id)
        if len(ids) != len(prompt_list):
            raise ValueError("Length of request_id list must match number of prompts.")
    return prompt_list, ids


def normalize_single_prompt(prompts: str | list[str]) -> str:
    """Validate and extract a single prompt from ``str | list[str]``."""
    if isinstance(prompts, list):
        if not prompts:
            raise ValueError("Empty prompt list provided")
        return prompts[0]
    return prompts
