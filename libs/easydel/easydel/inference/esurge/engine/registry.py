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

"""Request bookkeeping for the eSurge engine.

:class:`RequestRecord` is the typed per-request tracking state (replacing an
untyped dict-of-string-keys), and :class:`RequestRegistry` owns every
request-scoped container and synchronization primitive: active records,
client-facing outputs, per-request wake events, the finished-id ring, and
the request/output locks. Producers (admission, output pipeline) and
consumers (generate/stream waiters) share exactly this object instead of a
bag of engine attributes.
"""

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
    """Mutable per-request tracking state used by admission and streaming.

    One record exists per engine request id (child requests of an ``n>1``
    parent get their own records). All mutation happens under the registry's
    request lock.

    Attributes:
        prompt: Prompt text as submitted to the engine (post-truncation).
        prompt_token_ids: Tokenized prompt ids.
        sampling_params: The request's ``SamplingParams``.
        generated_tokens: Exact engine-emitted token ids (EOS included).
        decodable_tokens: Incrementally-filtered tokens for detokenization.
        reported_generated_count: Last generated-count reported to metrics.
        last_decoded_index: Index into decodable tokens of the last decode.
        detokenizer_token_count: Tokens already submitted to native detokenization.
        detokenized_text: Raw text reconstructed from bounded native deltas.
        start_time: ``perf_counter`` timestamp at admission.
        first_token_time: Seconds from admission to the first token, once known.
        last_decode_time: ``perf_counter`` timestamp of the last decode flush.
        decoder_visible_text: Client-visible accumulated text (stop-trimmed).
        stop_scan_chars: Length of the text already searched for stop strings without a match.
        stop_scan_tail: That text's last (longest stop - 1) characters, to detect a rewritten text.
        truncated: Whether the prompt was truncated at admission.
        tokens_dropped: Number of prompt tokens dropped by truncation.
        requested_new_tokens_original: ``max_tokens`` as requested.
        requested_new_tokens_final: ``max_tokens`` after context capping.
        reserve_tokens: Engine reserve-token setting at admission.
        max_model_len: Engine context limit at admission.
        delegating_parser: Per-request tool/reasoning parser pipeline.
        parser_previous_text: Parser's last-seen accumulated text.
        parser_previous_token_ids: Parser's last-seen token-id prefix.
        sample_index: Sample index for ``n>1`` child requests.
        parent_request_id: Parent id for ``n>1`` child requests, else ``None``.
        defer_detokenize_until_finish: Skip intermediate incremental
            detokenization/parsing while unfinished (for non-streaming
            ``generate()`` callers when no stop strings require mid-generation
            scanning), decoding once cleanly on completion.
    """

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


def _set_async_events(events: list[Any]) -> None:
    """Set a batch of ``asyncio.Event`` waiters on their owning event loop."""
    for event in events:
        event.set()


def _signal_async_waiters(waiters: list[tuple[Any, Any]]) -> None:
    """Signal ``(loop, asyncio.Event)`` waiters with one thread-safe callback per loop."""
    if not waiters:
        return
    by_loop: dict[int, tuple[Any, list[Any]]] = {}
    for loop, event in waiters:
        loop_id = id(loop)
        entry = by_loop.get(loop_id)
        if entry is None:
            by_loop[loop_id] = (loop, [event])
        else:
            entry[1].append(event)
    for loop, events in by_loop.values():
        try:
            if not loop.is_closed():
                loop.call_soon_threadsafe(_set_async_events, events)
        except RuntimeError:
            pass


class RequestRegistry:
    """Owner of request-scoped state shared between engine components.

    Consolidates what used to be seven separate engine attributes
    (``_active_requests``, ``_request_outputs``, ``_request_events``,
    ``_finished_request_ids``, ``_request_lock``, ``_output_lock``,
    ``_output_event``) behind one object with an explicit API. The lock
    ordering contract is: ``request_lock`` before ``output_lock``; never the
    reverse.

    Args:
        max_outputs: Retention cap for finished request outputs; ``None``
            keeps everything until explicitly removed.
    """

    def __init__(self, *, max_outputs: int | None = None) -> None:
        self.records: dict[str, RequestRecord] = {}
        self.outputs: dict[str, RequestOutput] = {}
        self.events: dict[str, threading.Event] = {}
        self.async_waiters: dict[str, tuple[Any, Any]] = {}
        self.finish_events: dict[str, threading.Event] = {}
        self.finished_ids: deque[str] = deque()
        self.request_lock = threading.RLock()
        self.output_lock = threading.RLock()
        self.output_event = threading.Event()
        self._output_cond = threading.Condition(self.output_lock)
        self._output_version: int = 0
        self._finish_cond = threading.Condition(self.output_lock)
        self._finish_version: int = 0
        self.max_outputs = max_outputs
        self._output_leases: set[str] = set()

    def retain_output(self, request_id: str) -> None:
        """Protect an admitted consumer's result until it acknowledges completion."""
        with self.output_lock:
            self._output_leases.add(request_id)

    def release_output(self, request_id: str) -> None:
        """Release a consumer's protection; subsequent retention may evict it."""
        with self.output_lock:
            self._output_leases.discard(request_id)

    def output_is_retained(self, request_id: str) -> bool:
        """Return whether a consumer still needs this request's terminal result."""
        with self.output_lock:
            return request_id in self._output_leases

    def register(self, request_id: str, record: RequestRecord, output: RequestOutput) -> threading.Event:
        """Register a request's tracking state, output, and wake event atomically.

        Args:
            request_id: Engine request id.
            record: The request's tracking record.
            output: The client-facing output container.

        Returns:
            The per-request wake event streaming waiters block on.
        """
        event = threading.Event()
        finish_event = threading.Event()
        with self.request_lock, self.output_lock:
            self.events[request_id] = event
            self.finish_events[request_id] = finish_event
            self.records[request_id] = record
            self.outputs[request_id] = output
        return event

    def get_finish_event(self, request_id: str) -> threading.Event | None:
        """Return the completion-only wake event for ``request_id``, or ``None``."""
        with self.request_lock:
            return self.finish_events.get(request_id)

    def pop_finish_event(self, request_id: str) -> None:
        """Remove the completion-only wake event for ``request_id`` if present."""
        with self.request_lock:
            self.finish_events.pop(request_id, None)

    def register_async_waiter(self, request_id: str, loop: Any, event: Any) -> None:
        """Register an ``(asyncio_loop, asyncio.Event)`` waiter for native async streaming."""
        with self.request_lock:
            self.async_waiters[request_id] = (loop, event)

    def unregister_async_waiter(self, request_id: str, event: Any | None = None) -> None:
        """Remove the async waiter for ``request_id`` (optionally only if matching ``event``)."""
        with self.request_lock:
            existing = self.async_waiters.get(request_id)
            if existing is not None and (event is None or existing[1] is event):
                self.async_waiters.pop(request_id, None)

    def notify_requests_many(self, request_ids: typing.Iterable[str]) -> None:
        """Wake sync and async per-request waiters for ``request_ids`` in one batched pass.

        Sync ``threading.Event`` waiters are set directly; async waiters are grouped
        by owning event loop so the output worker performs at most one
        ``loop.call_soon_threadsafe`` per loop per step regardless of concurrency.
        """
        ids = tuple(request_ids)
        if not ids:
            return
        with self.request_lock:
            sync_events = [ev for rid in ids if (ev := self.events.get(rid)) is not None]
            async_waiters = [w for rid in ids if (w := self.async_waiters.get(rid)) is not None]
        for event in sync_events:
            event.set()
        _signal_async_waiters(async_waiters)

    def get_record(self, request_id: str) -> RequestRecord | None:
        """Return the record for ``request_id``, or ``None``."""
        with self.request_lock:
            return self.records.get(request_id)

    def get_output(self, request_id: str) -> RequestOutput | None:
        """Return the output for ``request_id``, or ``None``."""
        with self.output_lock:
            return self.outputs.get(request_id)

    def remove(self, request_id: str) -> None:
        """Drop the record and event for ``request_id`` (output retained)."""
        with self.request_lock:
            self.records.pop(request_id, None)
            self.events.pop(request_id, None)
            self.async_waiters.pop(request_id, None)
            self.finish_events.pop(request_id, None)

    def rollback(self, request_id: str, child_request_ids: typing.Iterable[str] = ()) -> None:
        """Undo registration of an admitted request and any child samples after enqueue failure."""
        with self.request_lock, self.output_lock:
            self.records.pop(request_id, None)
            self.events.pop(request_id, None)
            self.async_waiters.pop(request_id, None)
            self.finish_events.pop(request_id, None)
            for child_id in child_request_ids:
                self.records.pop(child_id, None)
                self.events.pop(child_id, None)
                self.async_waiters.pop(child_id, None)
                self.finish_events.pop(child_id, None)
            self.outputs.pop(request_id, None)
            self._output_leases.discard(request_id)
            try:
                self.finished_ids.remove(request_id)
            except ValueError:
                pass

    def clear_all(self) -> None:
        """Clear all request records, outputs, events, leases, and finished history atomically."""
        with self.request_lock, self.output_lock:
            events = list(self.events.values())
            async_waiters = list(self.async_waiters.values())
            finish_events = list(self.finish_events.values())
            self.records.clear()
            self.outputs.clear()
            self.events.clear()
            self.async_waiters.clear()
            self.finish_events.clear()
            self.finished_ids.clear()
            self._output_leases.clear()
            self._output_version += 1
            self._output_cond.notify_all()
            self._finish_version += 1
            self._finish_cond.notify_all()
        for event in events:
            event.set()
        _signal_async_waiters(async_waiters)
        for event in finish_events:
            event.set()
        self.output_event.set()

    def notify_output_change(self) -> None:
        """Increment the output version counter and wake all batch/global output waiters."""
        with self._output_cond:
            self._output_version += 1
            self._output_cond.notify_all()
        self.output_event.set()

    def mark_finished(self, request_id: str) -> None:
        """Wake completion-only waiters for ``request_id`` and multi-request batch waiters."""
        self.mark_finished_many((request_id,))

    def mark_finished_many(self, request_ids: typing.Iterable[str]) -> None:
        """Wake completion-only waiters for finished ``request_ids`` without waking in-flight waiters."""
        ids = tuple(request_ids)
        if not ids:
            return
        with self.request_lock:
            events = [ev for rid in ids if (ev := self.finish_events.get(rid)) is not None]
        for event in events:
            event.set()
        with self._finish_cond:
            self._finish_version += 1
            self._finish_cond.notify_all()

    def finish_version(self) -> int:
        """Return the current monotonic completion version."""
        with self.output_lock:
            return self._finish_version

    def wait_for_finish_change(self, last_version: int, timeout: float) -> tuple[bool, int]:
        """Block until any request finishes (version advances past ``last_version``) or ``timeout`` elapses."""
        with self._finish_cond:
            if self._finish_version != last_version:
                return True, self._finish_version
            self._finish_cond.wait(timeout=timeout)
            return self._finish_version != last_version, self._finish_version

    def output_version(self) -> int:
        """Return the current monotonic output-change version."""
        with self.output_lock:
            return self._output_version

    def wait_for_output_change(self, last_version: int, timeout: float) -> tuple[bool, int]:
        """Block until the output version advances past ``last_version`` or ``timeout`` elapses.

        Unlike ``output_event.wait()`` + ``clear()``, every concurrent waiter tracks its own
        ``last_version`` cursor so wakeups are never stolen across threads.
        """
        with self._output_cond:
            if self._output_version != last_version:
                return True, self._output_version
            self._output_cond.wait(timeout=timeout)
            return self._output_version != last_version, self._output_version

    def signal(self, request_id: str) -> None:
        """Wake the request's waiter (if any) and the global output event."""
        self.notify_requests_many((request_id,))
        self.notify_output_change()

    def signal_all(self) -> None:
        """Wake every registered waiter and the global output/finish events."""
        with self.request_lock:
            events = list(self.events.values())
            async_waiters = list(self.async_waiters.values())
            finish_events = list(self.finish_events.values())
        for event in events:
            event.set()
        _signal_async_waiters(async_waiters)
        for event in finish_events:
            event.set()
        with self._finish_cond:
            self._finish_version += 1
            self._finish_cond.notify_all()
        self.notify_output_change()

    def wait_any(self, timeout: float) -> bool:
        """Block until any request output changes (or the timeout elapses)."""
        result = self.output_event.wait(timeout)
        if result:
            self.output_event.clear()
        return result

    def wait_request(self, request_id: str, timeout: float) -> bool:
        """Block until ``request_id``'s output changes (or timeout elapses)."""
        event = self.events.get(request_id)
        if event is None:
            return False
        result = event.wait(timeout)
        if result:
            event.clear()
        return result

    def track_finished(self, request_id: str) -> None:
        """Record a finished request id and evict the oldest retained outputs (FIFO).

        Outputs leased by active consumers are protected until acknowledgement.
        For unleased history, ``max_outputs=None`` keeps every output and
        ``max_outputs <= 0`` drops the finished output immediately; otherwise
        the id is appended once and the oldest outputs beyond the cap are evicted.

        Args:
            request_id: Id of the request that just finished.
        """
        max_outputs = self.max_outputs
        if max_outputs is None:
            return
        with self.output_lock:
            # Retention caps apply to unconsumed history, never to a result
            # whose active generate/stream caller has yet to see termination.
            if request_id in self._output_leases:
                return
            if max_outputs <= 0:
                self.outputs.pop(request_id, None)
                return
            if request_id in self.finished_ids:
                return
            self.finished_ids.append(request_id)
            while len(self.finished_ids) > max_outputs:
                evicted = self.finished_ids.popleft()
                if evicted in self._output_leases:
                    continue
                self.outputs.pop(evicted, None)
