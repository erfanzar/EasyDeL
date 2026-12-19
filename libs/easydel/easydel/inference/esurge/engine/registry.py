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

"""Request bookkeeping and synchronization primitives for the eSurge engine."""

from __future__ import annotations

import threading
import typing
from collections import deque
from dataclasses import dataclass, field
from typing import Any

if typing.TYPE_CHECKING:
    from ..esurge_engine import RequestOutput


@dataclass
class RequestRecord:
    """Mutable per-request tracking state mutated under ``RequestRegistry.request_lock``."""

    prompt: str = ""
    prompt_token_ids: list[int] = field(default_factory=list)
    sampling_params: Any = None
    generated_tokens: list[int] = field(default_factory=list)
    decodable_tokens: list[int] = field(default_factory=list)
    reported_generated_count: int = 0
    last_decoded_index: int = 0
    detokenizer_token_count: int = 0
    detokenized_text: str = ""
    start_time: float = 0.0
    first_token_time: float | None = None
    last_decode_time: float = 0.0
    decoder_visible_text: str = ""
    stop_scan_chars: int = 0
    stop_scan_tail: str = ""
    truncated: bool = False
    tokens_dropped: int = 0
    requested_new_tokens_original: int | None = None
    requested_new_tokens_final: int | None = None
    reserve_tokens: int = 0
    max_model_len: int = 0
    delegating_parser: Any = None
    parser_previous_text: str = ""
    parser_previous_token_ids: Any = field(default_factory=list)
    sample_index: int = 0
    parent_request_id: str | None = None
    defer_detokenize_until_finish: bool = False


def _set_events(events: typing.Iterable[Any]) -> None:
    for ev in events:
        ev.set()


def _signal_async_waiters(waiters: list[tuple[Any, Any]]) -> None:
    if not waiters:
        return
    by_loop: dict[int, tuple[Any, list[Any]]] = {}
    for loop, event in waiters:
        by_loop.setdefault(id(loop), (loop, []))[1].append(event)
    for loop, events in by_loop.values():
        try:
            if not loop.is_closed():
                loop.call_soon_threadsafe(_set_events, events)
        except RuntimeError:
            pass


def _wake_waiters(
    events: typing.Iterable[threading.Event],
    async_waiters: list[tuple[Any, Any]],
    finish_events: typing.Iterable[threading.Event] = (),
) -> None:
    _set_events(events)
    _signal_async_waiters(async_waiters)
    _set_events(finish_events)


def _wait_and_clear(event: threading.Event, timeout: float) -> bool:
    if result := event.wait(timeout):
        event.clear()
    return result


class RequestRegistry:
    """Owner of request-scoped records, outputs, events, and locks (order: ``request_lock -> output_lock``)."""

    _CLEARABLE = ("records", "outputs", "events", "async_waiters", "finish_events", "finished_ids", "_output_leases")

    def __init__(self, *, max_outputs: int | None = None) -> None:
        self.records: dict[str, RequestRecord] = {}
        self.outputs: dict[str, RequestOutput] = {}
        self.events: dict[str, threading.Event] = {}
        self.async_waiters: dict[str, tuple[Any, Any]] = {}
        self.finish_events: dict[str, threading.Event] = {}
        self.finished_ids: deque[str] = deque()
        self.request_lock, self.output_lock, self.output_event = threading.RLock(), threading.RLock(), threading.Event()
        self._output_cond, self._output_version = threading.Condition(self.output_lock), 0
        self._finish_cond, self._finish_version = threading.Condition(self.output_lock), 0
        self.max_outputs, self._output_leases = max_outputs, set()

    def _drop_request_locked(self, request_id: str) -> None:
        for d in (self.records, self.events, self.async_waiters, self.finish_events):
            d.pop(request_id, None)

    def _bump_version(self, cond: threading.Condition, attr: str) -> None:
        with cond:
            setattr(self, attr, getattr(self, attr) + 1)
            cond.notify_all()

    def _wait_version(self, cond: threading.Condition, attr: str, last_version: int, timeout: float) -> tuple[bool, int]:
        with cond:
            if (cur := getattr(self, attr)) != last_version:
                return True, cur
            cond.wait(timeout=timeout)
            cur = getattr(self, attr)
            return cur != last_version, cur

    def retain_output(self, request_id: str) -> None:
        with self.output_lock:
            self._output_leases.add(request_id)

    def release_output(self, request_id: str) -> None:
        with self.output_lock:
            self._output_leases.discard(request_id)

    def output_is_retained(self, request_id: str) -> bool:
        with self.output_lock:
            return request_id in self._output_leases

    def register(self, request_id: str, record: RequestRecord, output: RequestOutput) -> threading.Event:
        """Register a request's tracking state, output, and wake events atomically."""
        event, finish_event = threading.Event(), threading.Event()
        with self.request_lock, self.output_lock:
            self.events[request_id], self.finish_events[request_id] = event, finish_event
            self.records[request_id], self.outputs[request_id] = record, output
        return event

    def get_finish_event(self, request_id: str) -> threading.Event | None:
        with self.request_lock:
            return self.finish_events.get(request_id)

    def pop_finish_event(self, request_id: str) -> None:
        with self.request_lock:
            self.finish_events.pop(request_id, None)

    def register_async_waiter(self, request_id: str, loop: Any, event: Any) -> None:
        with self.request_lock:
            self.async_waiters[request_id] = (loop, event)

    def unregister_async_waiter(self, request_id: str, event: Any | None = None) -> None:
        with self.request_lock:
            if (existing := self.async_waiters.get(request_id)) is not None and (event is None or existing[1] is event):
                self.async_waiters.pop(request_id, None)

    def notify_requests_many(self, request_ids: typing.Iterable[str]) -> None:
        """Wake sync and async per-request waiters for ``request_ids`` in one batched pass."""
        if not (ids := tuple(request_ids)):
            return
        with self.request_lock:
            sync_evs = [ev for rid in ids if (ev := self.events.get(rid)) is not None]
            async_ws = [w for rid in ids if (w := self.async_waiters.get(rid)) is not None]
        _wake_waiters(sync_evs, async_ws)

    def get_record(self, request_id: str) -> RequestRecord | None:
        with self.request_lock:
            return self.records.get(request_id)

    def get_output(self, request_id: str) -> RequestOutput | None:
        with self.output_lock:
            return self.outputs.get(request_id)

    def remove(self, request_id: str) -> None:
        with self.request_lock:
            self._drop_request_locked(request_id)

    def rollback(self, request_id: str, child_request_ids: typing.Iterable[str] = ()) -> None:
        """Undo registration of an admitted request and any child samples after enqueue failure."""
        with self.request_lock, self.output_lock:
            for rid in (request_id, *child_request_ids):
                self._drop_request_locked(rid)
            self.outputs.pop(request_id, None)
            self._output_leases.discard(request_id)
            try:
                self.finished_ids.remove(request_id)
            except ValueError:
                pass

    def clear_all(self) -> None:
        """Clear all request records, outputs, events, leases, and finished history atomically."""
        with self.request_lock, self.output_lock:
            evs, async_ws, fin_evs = (
                list(self.events.values()),
                list(self.async_waiters.values()),
                list(self.finish_events.values()),
            )
            for attr in self._CLEARABLE:
                getattr(self, attr).clear()
            self._bump_version(self._output_cond, "_output_version")
            self._bump_version(self._finish_cond, "_finish_version")
        _wake_waiters(evs, async_ws, fin_evs)
        self.output_event.set()

    def notify_output_change(self) -> None:
        self._bump_version(self._output_cond, "_output_version")
        self.output_event.set()

    def mark_finished(self, request_id: str) -> None:
        self.mark_finished_many((request_id,))

    def mark_finished_many(self, request_ids: typing.Iterable[str]) -> None:
        """Wake completion-only waiters for finished ``request_ids``."""
        if not (ids := tuple(request_ids)):
            return
        with self.request_lock:
            events = [ev for rid in ids if (ev := self.finish_events.get(rid)) is not None]
        _set_events(events)
        self._bump_version(self._finish_cond, "_finish_version")

    def finish_version(self) -> int:
        with self.output_lock:
            return self._finish_version

    def wait_for_finish_change(self, last_version: int, timeout: float) -> tuple[bool, int]:
        return self._wait_version(self._finish_cond, "_finish_version", last_version, timeout)

    def output_version(self) -> int:
        with self.output_lock:
            return self._output_version

    def wait_for_output_change(self, last_version: int, timeout: float) -> tuple[bool, int]:
        return self._wait_version(self._output_cond, "_output_version", last_version, timeout)

    def signal(self, request_id: str) -> None:
        self.notify_requests_many((request_id,))
        self.notify_output_change()

    def signal_all(self) -> None:
        """Wake every registered waiter and the global output/finish events."""
        with self.request_lock:
            evs, async_ws, fin_evs = (
                list(self.events.values()),
                list(self.async_waiters.values()),
                list(self.finish_events.values()),
            )
        _wake_waiters(evs, async_ws, fin_evs)
        self._bump_version(self._finish_cond, "_finish_version")
        self.notify_output_change()

    def wait_any(self, timeout: float) -> bool:
        return _wait_and_clear(self.output_event, timeout)

    def wait_request(self, request_id: str, timeout: float) -> bool:
        return False if (event := self.events.get(request_id)) is None else _wait_and_clear(event, timeout)

    def track_finished(self, request_id: str) -> None:
        """Record a finished request id and evict the oldest unleased outputs beyond ``max_outputs``."""
        if (max_outputs := self.max_outputs) is None:
            return
        with self.output_lock:
            if request_id in self._output_leases:
                return
            if max_outputs <= 0:
                self.outputs.pop(request_id, None)
                return
            if request_id in self.finished_ids:
                return
            self.finished_ids.append(request_id)
            while len(self.finished_ids) > max_outputs:
                if (evicted := self.finished_ids.popleft()) not in self._output_leases:
                    self.outputs.pop(evicted, None)
