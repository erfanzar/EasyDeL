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

"""The off-hot-path output worker for the eSurge engine.

The scheduler loop is the hot generation path: it applies model tokens to
scheduler state and must immediately return to launching device work.
Detokenization, reasoning/tool parsing, stream-delta assembly, stop-string
policy, and request-event wakeups happen on this single FIFO worker thread
instead, so output processing overlaps the next device step while preserving
per-token ordering.

:class:`OutputPipeline` owns the full token→text pipeline: EOS filtering,
interval-gated incremental detokenization, the per-request
:class:`DelegatingParser` drive, stop-string trimming (raw or parsed
domain), completion/metrics updates, and terminal finalization. Stop-string
matches are forwarded to the scheduler through the injected
``on_stop_strings`` callback — the worker never takes the scheduler lock.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
import traceback
import typing
from collections.abc import Sequence
from dataclasses import dataclass

from easydel.inference.stream_protocol import compute_stream_delta_text
from easydel.workers.esurge.pipeline import DetokenizerResult

from ..logger import logger
from ..metrics import get_metrics_collector

if typing.TYPE_CHECKING:
    from ..engine_types import EngineCoreOutputs
    from ..outputs import LogprobsLists
    from .registry import RequestRegistry

_STOP_SENTINEL = None
_MAX_TOOL_CALL_DELTA_HISTORY = 4096


def _cache_usage_metrics(num_prompt_tokens: int, cached_tokens: int, prefix_cache_page_size: int) -> dict:
    """Return request-level prefix-cache usage.

    Args:
        num_prompt_tokens: Prompt length in tokens.
        cached_tokens: Prompt tokens read from the prefix cache.
        prefix_cache_page_size: KV page size when prefix caching is enabled, ``0`` when it is disabled.

    Returns:
        ``cache_read`` (prompt tokens served from cache), ``uncached_input`` (prompt tokens prefilled),
        ``cache_written`` (prompt tokens newly committed to the prefix cache: only whole pages are hashed,
        so a partial last page is not counted) and ``cache_hit``.
    """
    prompt = max(0, int(num_prompt_tokens))
    cache_read = max(0, min(int(cached_tokens), prompt))
    uncached_input = prompt - cache_read
    page = int(prefix_cache_page_size)
    cache_written = max(0, (prompt // page) * page - cache_read) if page > 0 else 0
    return {
        "cache_hit": cache_read > 0,
        "cache_read": cache_read,
        "cache_written": cache_written,
        "uncached_input": uncached_input,
    }


def _record_weight_version(comp, start_token_index: int, weight_version: int) -> None:
    """Open a ``(start_token_index, weight_version)`` segment on ``comp`` when the version changes.

    Segments stay run-length encoded: consecutive steps under the same version extend the last segment
    instead of adding one. The list is replaced rather than mutated so snapshots already handed to
    consumers keep their own value.

    Args:
        comp: Completion output receiving tokens starting at ``start_token_index``.
        start_token_index: Index of the first new token within the completion.
        weight_version: Engine weight version whose forward produced the new tokens.
    """
    segments = comp.weight_version_segments
    if segments and segments[-1][1] == weight_version:
        return
    comp.weight_version_segments = [*(segments or ()), (int(start_token_index), int(weight_version))]


def _record_kv_weight_version(comp, weight_version: int) -> None:
    """Lower ``comp.oldest_kv_weight_version`` to ``weight_version`` (set it when unset).

    Args:
        comp: Completion output of the request whose KV was computed with ``weight_version``.
        weight_version: Engine weight version that computed some of the request's KV.
    """
    current = comp.oldest_kv_weight_version
    if current is None or int(weight_version) < current:
        comp.oldest_kv_weight_version = int(weight_version)


@dataclass(frozen=True)
class _KVVersionUpdate:
    """Queue item: requests whose live KV was computed with an older weight version (see ``submit_kv_versions``)."""

    versions: dict[str, int]
    targets: dict[str, tuple[str, int]] | None = None


@dataclass(frozen=True)
class _KVVersionClear:
    """Queue item: requests whose live KV was freed by preemption (clear pre-token ``oldest_kv_weight_version``)."""

    request_ids: frozenset[str]


@dataclass
class _Barrier:
    """Queue item: signals ``event`` once all earlier items in ``OutputPipeline.queue`` have been processed."""

    event: threading.Event
    completed: bool = False


class _PrefixView(Sequence):
    """Fixed-length view over an append-only list.

    Streaming parsers need the previous token count, and every streamed
    snapshot needs the token ids and log probabilities emitted so far. A
    prefix view of the growing list gives each of them a stable value without
    copying the whole history on every step, while behaving like the list it
    stands for under ``len()``, iteration, indexing, slicing, membership and
    equality. Finished outputs get a real list instead.
    """

    __slots__ = ("_items", "_length")

    def __init__(self, items: list, length: int):
        """Bind this view to the live ``items`` list at the given prefix ``length``."""
        self._items = items
        self._length = int(length)

    def __len__(self) -> int:
        """Return the prefix length captured at view construction."""
        return self._length

    def __getitem__(self, index):
        """Index into the live token list, bounded by the captured prefix length.

        Slices are materialized into a fresh list (matching the historical
        ``list[int]`` behaviour parsers rely on); integer indices honour
        negative indexing relative to the prefix length and raise
        :class:`IndexError` if they fall outside ``[0, length)``.
        """
        if isinstance(index, slice):
            start, stop, step = index.indices(self._length)
            if step == 1:
                return self._items[start:stop]
            return [self._items[idx] for idx in range(start, stop, step)]
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        return self._items[index]

    def __iter__(self):
        """Iterate over the prefix window without copying it."""
        return itertools.islice(self._items, self._length)

    def __contains__(self, value: object) -> bool:
        """Return whether ``value`` appears in the prefix window."""
        try:
            self._items.index(value, 0, self._length)
        except ValueError:
            return False
        return True

    def __eq__(self, other: object) -> bool:
        """Compare element-wise with any sequence, like the list it stands for."""
        if not isinstance(other, list | _PrefixView):
            return NotImplemented
        return len(other) == self._length and all(a == b for a, b in zip(self, other, strict=False))

    __hash__ = None

    def __repr__(self) -> str:
        """Render like the list prefix it views."""
        return repr(self._items[: self._length])

    @property
    def items(self) -> list:
        """The live backing list."""
        return self._items

    def covers_items(self) -> bool:
        """Whether this view spans the whole backing list, so the list may grow in place."""
        return self._length == len(self._items)


class OutputPipeline:
    """FIFO worker thread turning raw engine outputs into client-visible text.

    Bundles submitted via :meth:`submit` are processed strictly in order by
    :meth:`_process_engine_outputs` on a dedicated daemon thread. On a
    processing failure ``on_fatal`` receives the exception (so the engine
    can record it and wake every blocked caller); the worker keeps draining
    subsequent bundles so producers never block on a full pipeline.

    Args:
        registry: Shared :class:`RequestRegistry` with request records,
            outputs, events, and the request/output locks. The lock order
            contract inside the pipeline is ``request_lock -> output_lock``;
            the scheduler lock is never taken here.
        detokenizer_client: Worker-pipeline detokenizer client used for
            incremental decoding and per-request state resets.
        eos_token_ids: Engine-normalized EOS ids filtered out of the decode
            stream.
        decode_interval_tokens: Decode every N tokens during streaming.
        decode_interval_secs: Or decode every N seconds during streaming.
        on_stop_strings: Callback receiving ``{request_id: stop_string}``
            for parser-detected stop matches; routes them to the scheduler
            without this worker taking the scheduler lock.
        on_activity: Callback marking engine activity for the idle watchdog.
        on_fatal: Callback invoked with ``(exc, formatted_traceback)`` when
            processing raises; runs on the worker thread.
    """

    def __init__(
        self,
        *,
        registry: RequestRegistry,
        detokenizer_client,
        eos_token_ids: Sequence[int],
        decode_interval_tokens: int,
        decode_interval_secs: float,
        on_stop_strings: typing.Callable[[dict[str, str]], None],
        on_activity: typing.Callable[[], None],
        on_fatal: typing.Callable[[BaseException, str], None],
        prefix_cache_page_size: int = 0,
        flush_first_token: bool = False,
    ) -> None:
        self.queue: queue.Queue = queue.Queue()
        self._on_fatal = on_fatal
        self._thread: threading.Thread | None = None

        self._registry = registry
        self._detokenizer_client = detokenizer_client
        self._eos_set = {int(tid) for tid in eos_token_ids if tid is not None}
        self.decode_interval_tokens = int(decode_interval_tokens)
        self.decode_interval_secs = float(decode_interval_secs)
        self.flush_first_token = bool(flush_first_token)
        self._prefix_cache_page_size = max(0, int(prefix_cache_page_size))
        self._on_stop_strings = on_stop_strings
        self._on_activity = on_activity

        # Registry aliases keep the moved method bodies verbatim.
        self._request_lock = registry.request_lock
        self._output_lock = registry.output_lock
        self._active_requests = registry.records
        self._request_outputs = registry.outputs
        self._request_events = registry.events
        self._output_event = registry.output_event

    # Worker thread plumbing

    @property
    def running(self) -> bool:
        """Whether the worker thread is alive."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self) -> None:
        """Start the worker thread (no-op if it is already running)."""
        if self.running:
            return
        self._thread = threading.Thread(target=self._loop, name="eSurgeOutputWorker", daemon=True)
        self._thread.start()

    def submit(self, engine_outputs, weight_version: int | None = None) -> None:
        """Queue a bundle for ordered processing; process inline if stopped.

        The inline fallback keeps lightweight harnesses (and the window
        between worker death and engine teardown) functional at the cost of
        running on the caller's thread.

        Args:
            engine_outputs: Scheduler-produced output bundle from
                ``update_from_output``. Falsy bundles are ignored.
            weight_version: Engine weight version whose forward produced the
                bundle's tokens; recorded on each completion's
                ``weight_version_segments``. ``None`` records nothing.
        """
        if not engine_outputs:
            return
        if not self.running:
            self._process_engine_outputs(engine_outputs, weight_version=weight_version)
            return
        self.queue.put((engine_outputs, weight_version))

    def submit_kv_versions(
        self,
        versions: dict[str, int],
        *,
        targets: dict[str, tuple[str, int]] | None = None,
    ) -> None:
        """Queue KV weight versions for requests, in order with the token bundles; apply inline if stopped.

        Each request's completion lowers ``oldest_kv_weight_version`` to the given version. Queued with the bundles,
        the update lands after every token sampled before it and before every token sampled after it.

        Args:
            versions: Engine request id (an ``n>1`` child id for samples) -> weight version that computed some of
                its live KV. Unknown ids are ignored; an empty mapping does nothing.
            targets: Optional mapping from engine request id to ``(parent_request_id, sample_index)`` so updates can
                still be applied to ``_request_outputs`` if the request is aborted before the worker drains.
        """
        if not versions:
            return
        item = _KVVersionUpdate(dict(versions), dict(targets) if targets else None)
        if not self.running:
            self._apply_kv_versions(item)
            return
        self.queue.put(item)

    def clear_kv_versions(self, request_ids: typing.Iterable[str]) -> None:
        """Queue clearing pre-token ``oldest_kv_weight_version`` for preempted requests whose KV was freed.

        Ordered in FIFO with token bundles and KV version updates; applies inline when the worker is stopped.
        Completions that already emitted at least one token keep their ``oldest_kv_weight_version``.
        """
        frozen = frozenset(request_ids)
        if not frozen:
            return
        item = _KVVersionClear(frozen)
        if not self.running:
            self._clear_kv_versions(item)
            return
        self.queue.put(item)

    def flush(self, timeout: float | None = 5.0) -> bool:
        """Wait until all items already queued on the output worker have been processed.

        Returns ``True`` if the barrier completed (or the worker is not running), ``False`` on timeout or if the
        worker exited before reaching the barrier.
        """
        thread = self._thread
        if thread is None or not thread.is_alive():
            return True
        if threading.current_thread() is thread:
            return True
        barrier = _Barrier(threading.Event())
        self.queue.put(barrier)
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            if deadline is None:
                step = 0.05
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return barrier.event.is_set() and barrier.completed
                step = min(0.05, remaining)
            if barrier.event.wait(timeout=step):
                return barrier.completed
            if not thread.is_alive():
                return barrier.event.is_set() and barrier.completed

    def _resolve_output_slot_locked(
        self,
        request_id: str,
        targets: dict[str, tuple[str, int]] | None = None,
    ) -> tuple[typing.Any, int] | None:
        """Resolve ``(RequestOutput, sample_index)`` even if ``abort_request`` already cleared ``_active_requests``."""
        rd = self._active_requests.get(request_id)
        if rd is not None:
            parent_id = rd.parent_request_id or request_id
            sample_index = rd.sample_index
        elif targets is not None and request_id in targets:
            parent_id, sample_index = targets[request_id]
        elif request_id in self._request_outputs:
            parent_id, sample_index = request_id, 0
        else:
            parent_id, sep, idx_str = request_id.rpartition("-")
            if sep and idx_str.isdigit() and parent_id in self._request_outputs:
                sample_index = int(idx_str)
            else:
                return None
        ro = self._request_outputs.get(parent_id)
        if ro is None or not 0 <= sample_index < len(ro.outputs):
            return None
        return ro, sample_index

    def _apply_kv_versions(self, item: _KVVersionUpdate) -> None:
        with self._request_lock, self._output_lock:
            for request_id, version in item.versions.items():
                slot = self._resolve_output_slot_locked(request_id, item.targets)
                if slot is None:
                    continue
                ro, sample_index = slot
                _record_kv_weight_version(ro.outputs[sample_index], int(version))
                ro.update_seq += 1

    def _clear_kv_versions(self, item: _KVVersionClear) -> None:
        with self._request_lock, self._output_lock:
            for request_id in item.request_ids:
                rd = self._active_requests.get(request_id)
                if rd is None:
                    continue
                # Once a completion has emitted any token, that token attended to the earlier KV; never clear it.
                if rd.generated_tokens:
                    continue
                ro = self._request_outputs.get(rd.parent_request_id or request_id)
                if ro is None or not 0 <= rd.sample_index < len(ro.outputs):
                    continue
                comp = ro.outputs[rd.sample_index]
                if comp.weight_version_segments:
                    continue
                if comp.oldest_kv_weight_version is not None:
                    comp.oldest_kv_weight_version = None
                    ro.update_seq += 1

    def stop(self, timeout: float = 5.0) -> None:
        """Drain the queue and stop the worker via the ``None`` sentinel."""
        thread = self._thread
        if thread is None:
            return
        if thread.is_alive():
            self.queue.put(_STOP_SENTINEL)
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning("Engine output worker did not stop gracefully")
                return
        if self._thread is thread:
            self._thread = None

    def close(self, timeout: float = 5.0) -> None:
        """Stop the worker thread and break engine callback references."""
        self.stop(timeout=timeout)
        self._on_stop_strings = None
        self._on_activity = None
        self._on_fatal = None

    def _loop(self) -> None:
        """Drain bundles in FIFO order until the sentinel or a fatal error."""
        try:
            while True:
                item = self.queue.get()
                try:
                    if item is _STOP_SENTINEL:
                        return
                    if isinstance(item, _Barrier):
                        item.completed = True
                        item.event.set()
                        continue
                    if isinstance(item, _KVVersionUpdate):
                        self._apply_kv_versions(item)
                        continue
                    if isinstance(item, _KVVersionClear):
                        self._clear_kv_versions(item)
                        continue
                    engine_outputs, weight_version = item
                    self._process_engine_outputs(engine_outputs, weight_version=weight_version)
                except Exception as exc:
                    traceback.print_exc()
                    logger.error("Engine output worker failed: %s", exc)
                    self._on_fatal(exc, traceback.format_exc())
                finally:
                    self.queue.task_done()
        finally:
            while True:
                try:
                    pending = self.queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    if isinstance(pending, _Barrier):
                        pending.event.set()
                finally:
                    self.queue.task_done()

    # Decode helpers

    @staticmethod
    def _compute_snapshot_delta_text(current_text: str, previous_text: str, fallback_delta: str) -> str:
        """Compute a safe streaming delta from accumulated text snapshots.

        Prefer exact prefix-diff semantics and avoid replaying stale fallback
        chunks when text has not advanced. If prefix alignment is lost, attempt
        suffix-prefix overlap recovery before falling back.

        Args:
            current_text: New accumulated text snapshot.
            previous_text: Accumulated text snapshot recorded at the
                previous yield.
            fallback_delta: Delta to surface when prefix alignment cannot
                be re-established between the two snapshots.

        Returns:
            Delta string safe to emit to the streaming consumer
            (guaranteed monotonic with respect to ``previous_text``).
        """
        return compute_stream_delta_text(current_text, previous_text, fallback_delta)

    def _filter_eos_tokens(self, tokens: list[int]) -> list[int]:
        """Remove EOS tokens from a token list before decoding.

        Args:
            tokens: List of token IDs.

        Returns:
            Token list with EOS tokens removed.
        """
        eos_set = self._eos_set
        if not eos_set:
            return tokens
        return [tok for tok in tokens if tok not in eos_set]

    @staticmethod
    def _decode_request(
        request_id: str,
        tokens: list[int],
        *,
        token_offset: int,
        text_offset: int,
        finished: bool,
        skip_special_tokens: bool,
        spaces_between_special_tokens: bool,
        prompt_context: list[int] | None,
        tokens_delta: list[int] | None = None,
    ) -> dict:
        """Build one bounded native decode request, carrying only unsubmitted tokens."""
        if tokens_delta is None:
            if token_offset < 0 or token_offset > len(tokens):
                token_offset = 0
            delta = tokens[token_offset:]
        else:
            delta = tokens_delta
        return {
            "request_id": request_id,
            "tokens_delta": delta,
            "token_offset": token_offset,
            "text_offset": text_offset,
            "finished": finished,
            "skip_special_tokens": skip_special_tokens,
            "spaces_between_special_tokens": spaces_between_special_tokens,
            "prompt_context": prompt_context,
        }

    def _decode_with_pipeline(
        self,
        request_id: str,
        generated_tokens: list[int],
        *,
        finished: bool,
        skip_special_tokens: bool = False,
        spaces_between_special_tokens: bool = True,
        prompt_context: list[int] | None = None,
        tokens_are_eos_filtered: bool = False,
        token_offset: int = 0,
        text_offset: int = 0,
        decode_results: dict[tuple[str, bool], DetokenizerResult] | None = None,
    ) -> DetokenizerResult:
        """Consume a planned native decode or submit one terminal flush through the same batch API."""
        tokens_for_decode = generated_tokens if tokens_are_eos_filtered else self._filter_eos_tokens(generated_tokens)
        key = (request_id, finished)
        if decode_results is not None:
            planned = decode_results.pop(key, None)
            if planned is not None:
                if planned.last_decoded_index != len(tokens_for_decode):
                    raise RuntimeError(
                        f"Planned detokenization for {request_id!r} decoded {planned.last_decoded_index} tokens, "
                        f"but the output stream has {len(tokens_for_decode)}."
                    )
                return planned
        request = self._decode_request(
            request_id,
            tokens_for_decode,
            token_offset=token_offset,
            text_offset=text_offset,
            finished=finished,
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
            prompt_context=prompt_context,
        )
        return self._detokenizer_client.decode_batch([request])[0]

    def _should_decode(
        self,
        rd,
        num_decodable: int,
        now: float,
        finished: bool,
        *,
        active_count: int | None = None,
    ) -> bool:
        """Apply the streaming interval policy without mutating request state."""
        sampling_params = rd.sampling_params
        has_stop = bool(getattr(sampling_params, "stop", None))
        if not bool(getattr(sampling_params, "detokenize", True)) and not has_stop:
            return False
        last_idx = rd.last_decoded_index
        if finished:
            return num_decodable != 0 or last_idx != 0
        if bool(getattr(rd, "defer_detokenize_until_finish", False)) and not has_stop:
            return False
        if self.flush_first_token and last_idx == 0 and num_decodable > 0:
            return True
        if has_stop:
            interval_tokens = min(self.decode_interval_tokens, 4)
            interval_secs = min(self.decode_interval_secs, 0.02)
        elif self.flush_first_token:
            # Scale steady-state streaming flush cadence with concurrency while keeping
            # token #1 immediate (TTFT). High-concurrency batches avoid waking dozens
            # of streams and serializing JSON every single device step.
            # Callers pass a per-batch ``active_count`` snapshot so ``_plan_decode_batch``
            # and ``_decode_and_parse`` always agree even as requests finish mid-batch.
            count = len(self._active_requests) if active_count is None else active_count
            if count > 64:
                interval_tokens = max(self.decode_interval_tokens, 24)
                interval_secs = max(self.decode_interval_secs, 0.20)
            elif count > 16:
                interval_tokens = max(self.decode_interval_tokens, 12)
                interval_secs = max(self.decode_interval_secs, 0.10)
            else:
                interval_tokens = self.decode_interval_tokens
                interval_secs = self.decode_interval_secs
        else:
            interval_tokens = self.decode_interval_tokens
            interval_secs = self.decode_interval_secs
        should_decode = num_decodable - last_idx >= interval_tokens or (now - rd.last_decode_time) >= interval_secs
        return should_decode and num_decodable > last_idx

    def _plan_decode_batch(
        self,
        engine_outputs,
        *,
        active_count: int | None = None,
    ) -> dict[tuple[str, bool], DetokenizerResult]:
        """Decode every due request in an output bundle with one native call.

        Token/logprob bookkeeping still happens in the main ordered pass. This planning pass only reads it and sends
        the unsubmitted suffix, so its cost does not grow with text already emitted. Terminal calls carrying new
        tokens first need their ordinary streaming decode; their final flush is submitted later through the same API.
        """
        requests = []
        keys = []
        for client_outputs in engine_outputs.values():
            now = float(client_outputs.timestamp or time.perf_counter())
            for engine_output in client_outputs.outputs:
                request_id = engine_output.request_id
                rd = self._active_requests.get(request_id)
                if rd is None:
                    continue
                parent_request_id = rd.parent_request_id or request_id
                if parent_request_id not in self._request_outputs:
                    continue
                new_tokens = engine_output.new_token_ids
                if new_tokens:
                    decodable = rd.decodable_tokens
                    filtered_new = [token for token in new_tokens if token not in self._eos_set]
                    num_decodable = len(decodable) + len(filtered_new)
                    finished = False
                    if not self._should_decode(rd, num_decodable, now, finished, active_count=active_count):
                        if engine_output.finished and self._should_decode(
                            rd, num_decodable, now, True, active_count=active_count
                        ):
                            finished = True
                        else:
                            continue
                elif engine_output.finished:
                    decodable = self._get_decodable_tokens_for_final(rd)
                    filtered_new = []
                    num_decodable = len(decodable)
                    finished = True
                    if not self._should_decode(rd, num_decodable, now, finished, active_count=active_count):
                        continue
                else:
                    continue

                token_offset = rd.detokenizer_token_count
                if token_offset < 0 or token_offset > num_decodable:
                    token_offset = 0
                previous = decodable[token_offset:] if token_offset <= len(decodable) else []
                sampling_params = rd.sampling_params
                prompt_ctx = rd.prompt_token_ids if rd.last_decoded_index == 0 else None
                request = self._decode_request(
                    request_id,
                    decodable if not new_tokens else [],
                    token_offset=token_offset,
                    text_offset=len(rd.detokenized_text),
                    finished=finished,
                    skip_special_tokens=bool(getattr(sampling_params, "skip_special_tokens", False)),
                    spaces_between_special_tokens=bool(getattr(sampling_params, "spaces_between_special_tokens", True)),
                    prompt_context=prompt_ctx[-8:] if prompt_ctx else None,
                    tokens_delta=[*previous, *filtered_new],
                )
                requests.append(request)
                keys.append((request_id, finished))

        if not requests:
            return {}
        results = self._detokenizer_client.decode_batch(requests)
        if len(results) != len(keys):
            raise RuntimeError(f"Detokenizer returned {len(results)} results for {len(keys)} requests.")
        return dict(zip(keys, results, strict=True))

    # Stop-string policy and parser drive

    @staticmethod
    def _find_first_stop_string(text: str, stop_sequences: list[str]) -> tuple[int, str] | None:
        """Locate the earliest stop sequence in ``text`` (longest wins on tie).

        Iterates over ``stop_sequences`` and finds each one's first
        occurrence in ``text`` via ``str.find``. Returns the match with the
        smallest index; ties are broken in favour of the *longest* stop
        sequence so that a more specific marker like ``"</tool_call>"``
        wins over a generic ``">"``.

        Args:
            text: Currently-accumulated detokenized output to search.
            stop_sequences: List of strings; empty entries are skipped.

        Returns:
            ``(index, matched_string)`` for the earliest/longest match, or
            ``None`` when no stop sequence appears in ``text``.
        """
        best_index: int | None = None
        best_stop: str | None = None
        for stop_seq in stop_sequences:
            if not stop_seq:
                continue
            idx = text.find(stop_seq)
            if idx < 0:
                continue
            if best_index is None or idx < best_index or (idx == best_index and len(stop_seq) > len(best_stop or "")):
                best_index = idx
                best_stop = stop_seq
        if best_index is None or best_stop is None:
            return None
        return best_index, best_stop

    def _apply_stop_string_policy(
        self,
        rd,
        *,
        accumulated_text: str,
        fallback_delta: str,
        finished: bool = False,
    ) -> tuple[str, str, bool, str | None]:
        """Trim ``accumulated_text`` at the first stop string per sampling-params policy.

        Each request's :class:`SamplingParams` may carry a ``stop`` list and
        an ``include_stop_str_in_output`` flag. This helper consults both
        and either:

        * withholds a possible stop prefix until it is disambiguated or
          generation ends when no complete stop sequence matches, or
        * cuts the text at the start of the first match (default), or
        * cuts after the match when ``include_stop_str_in_output=True``.

        It then computes a "visible delta" against the previous visible
        text recorded in ``rd.decoder_visible_text`` so the streaming
        client never sees retracted (post-stop) tokens. ``fallback_delta``
        is used only when the visible text equals the accumulated text
        (no trimming happened) — otherwise it would replay text that was
        just cut off.

        Args:
            rd: Per-request bookkeeping record; ``decoder_visible_text`` is
                read here to compute the delta but updated by the caller.
            accumulated_text: Full detokenized text seen so far for this
                sample.
            fallback_delta: Delta to surface when no trimming occurred (i.e.
                the standard streaming delta from the detokenizer).
            finished: Flush any partial stop prefix if generation ended without
                a complete match. While unfinished, such suffixes are withheld.

        Returns:
            ``(visible_text, visible_delta, stop_triggered, stop_reason)``
            where ``visible_text`` is what downstream parsers/clients may
            see, ``visible_delta`` is its delta against the prior visible
            text, ``stop_triggered`` is ``True`` when a stop sequence
            matched, and ``stop_reason`` is the matched string (or
            ``None``).
        """
        sampling_params = rd.sampling_params
        previous_visible_text = rd.decoder_visible_text or ""
        visible_text = accumulated_text
        stop_triggered = False
        stop_reason = None

        if sampling_params is not None:
            stop_sequences = [str(s) for s in (getattr(sampling_params, "stop", None) or []) if s]
            include_stop = bool(getattr(sampling_params, "include_stop_str_in_output", False))
            if stop_sequences:
                # Text already scanned without a match cannot hold one, so a streaming step searches only the
                # new text plus the longest stop's length - 1 characters before it. The final step scans it all.
                # The window is used only while the scanned text still ends the same way (append-only growth).
                scan_from = 0
                scanned = rd.stop_scan_chars
                overlap = max(len(stop) for stop in stop_sequences) - 1
                # Keep at least a 1-character tail guard so 1-char stop strings (overlap == 0)
                # still detect rewrites instead of comparing "" == "".
                tail_guard = max(1, overlap)
                if (
                    not finished
                    and 0 < scanned <= len(accumulated_text)
                    and accumulated_text[max(0, scanned - tail_guard) : scanned] == rd.stop_scan_tail
                ):
                    scan_from = max(0, scanned - overlap)
                matched = self._find_first_stop_string(accumulated_text[scan_from:], stop_sequences)
                if matched is None:
                    rd.stop_scan_chars = len(accumulated_text)
                    rd.stop_scan_tail = accumulated_text[max(0, len(accumulated_text) - tail_guard) :]
                if matched is not None:
                    stop_index, stop_reason = matched
                    stop_index += scan_from
                    cutoff = stop_index + len(stop_reason) if include_stop else stop_index
                    visible_text = accumulated_text[:cutoff]
                    stop_triggered = True
                elif not finished and not include_stop:
                    # A streamed prefix cannot be retracted after the next
                    # decode completes a stop marker. Hold only the longest
                    # suffix that is a proper prefix of any configured stop.
                    held = max(
                        (
                            size
                            for stop in stop_sequences
                            for size in range(1, min(len(stop), len(accumulated_text) + 1))
                            if accumulated_text.endswith(stop[:size])
                        ),
                        default=0,
                    )
                    if held:
                        visible_text = accumulated_text[:-held]

        # Avoid replaying buffered/retracted text via stale fallback deltas.
        delta_fallback = fallback_delta if visible_text == accumulated_text else ""
        visible_delta = self._compute_snapshot_delta_text(visible_text, previous_visible_text, delta_fallback)
        return visible_text, visible_delta, stop_triggered, stop_reason

    @staticmethod
    def _stop_strings_ignore_reasoning(rd) -> bool:
        """Whether stop-string matching is suppressed inside reasoning blocks.

        When both (a) the request opted into
        ``ignore_stop_strings_in_reasoning`` on its sampling params and
        (b) a reasoning parser is wired up via the request's
        ``DelegatingParser``, stop strings should match only against the
        *visible content* the reasoning parser has emitted, not the raw
        accumulated text — so a stop sequence that happens to occur inside
        an open chain-of-thought block does not prematurely terminate the
        request.

        Args:
            rd: Per-request bookkeeping record (carries
                ``sampling_params`` and ``delegating_parser``).

        Returns:
            ``True`` iff the request is configured to defer stop-string
            matching until after the reasoning parser has classified text,
            and a reasoning parser is actually present.
        """
        sampling_params = rd.sampling_params
        if sampling_params is None:
            return False
        if not bool(getattr(sampling_params, "ignore_stop_strings_in_reasoning", False)):
            return False
        dp = rd.delegating_parser
        return dp is not None and dp.reasoning_parser is not None

    def _parse_with_stop_string_policy(
        self,
        rd,
        *,
        accumulated_text: str,
        delta_text: str,
        token_ids: list[int],
        finished: bool,
    ) -> tuple[dict, str, str, bool, str | None]:
        """Run reasoning/tool parsers and stop-string trimming in the right order.

        Two operating regimes:

        * **Stop in raw domain** (default) — apply :meth:`_apply_stop_string_policy`
          to the accumulated text *before* feeding it to
          :meth:`_run_output_parsers`, so the reasoning/tool parsers only see
          text up to the stop boundary. Stop strings can match anywhere,
          including inside reasoning blocks.
        * **Stop in parsed domain** (when
          :meth:`_stop_strings_ignore_reasoning` is True) — run the
          parsers first, then apply the stop policy to the parser's
          ``accumulated_content`` so reasoning blocks shield their text from
          stop-string matching.

        In either branch, ``rd.decoder_visible_text`` is updated to the
        new visible text so subsequent calls compute correct deltas.

        Args:
            rd: Per-request bookkeeping record.
            accumulated_text: Full detokenized text so far for this sample.
            delta_text: Newly-decoded text since the previous call.
            token_ids: Token-id sequence aligned with ``accumulated_text``;
                forwarded into the parser for token-level decisions.
            finished: ``True`` iff the request has finished (engine-side
                EOS / length / abort). Forces the parser into final mode.

        Returns:
            ``(parsed, visible_text, visible_delta, stop_hit, stop_reason)``
            — the parser-output dict (with content/reasoning/tool fields),
            the post-policy visible text and delta, a stop-hit flag, and
            the matched stop string (or ``None``).
        """
        if self._stop_strings_ignore_reasoning(rd):
            parsed = self._run_output_parsers(
                rd=rd,
                accumulated_text=accumulated_text,
                delta_text=delta_text,
                token_ids=token_ids,
                finished=finished,
            )
            visible_text, visible_delta, stop_hit, stop_reason = self._apply_stop_string_policy(
                rd,
                accumulated_text=parsed["accumulated_content"],
                fallback_delta=parsed["delta_content"] or "",
                finished=finished,
            )
            rd.decoder_visible_text = visible_text
            parsed["accumulated_content"] = visible_text
            parsed["delta_content"] = visible_delta
            return parsed, visible_text, visible_delta, stop_hit, stop_reason

        visible_text, visible_delta, stop_hit, stop_reason = self._apply_stop_string_policy(
            rd,
            accumulated_text=accumulated_text,
            fallback_delta=delta_text,
            finished=finished,
        )
        rd.decoder_visible_text = visible_text
        parsed = self._run_output_parsers(
            rd=rd,
            accumulated_text=visible_text,
            delta_text=visible_delta,
            token_ids=token_ids,
            finished=finished or stop_hit,
        )
        return parsed, visible_text, visible_delta, stop_hit, stop_reason

    def _run_output_parsers(
        self,
        rd,
        accumulated_text: str,
        delta_text: str,
        token_ids: list[int],
        finished: bool,
    ) -> dict:
        """Drive the per-request :class:`DelegatingParser` for one decode step.

        The :class:`DelegatingParser` instance held in ``rd`` chains a
        reasoning parser and a tool-call parser; this method picks the
        right entry point — ``process_delta`` for streaming updates,
        ``process_final`` for terminal ones — and threads the previous
        ``parser_previous_text`` / ``parser_previous_token_ids`` so the
        parser can compute cumulative state correctly. After invocation
        those previous-* slots are advanced in ``rd``.

        When no parser is configured for the request (``rd.delegating_parser
        is None``), returns a pass-through dict where ``content`` carries
        the verbatim text and ``reasoning`` / ``tool_calls`` are empty.

        Args:
            rd: Per-request bookkeeping record; reads ``delegating_parser``,
                ``parser_previous_text``, ``parser_previous_token_ids`` and
                writes the latter two on exit. Token ids are stored as a
                prefix view so the hot path keeps the old length without
                copying the full generated-token history.
            accumulated_text: Full detokenized text so far.
            delta_text: New text since the previous call.
            token_ids: Token-id sequence aligned with ``accumulated_text``.
            finished: When ``True``, switches the parser into final mode
                (it may flush partial reasoning blocks or close open tool
                calls).

        Returns:
            Plain ``dict`` with keys ``delta_reasoning``,
            ``delta_content``, ``accumulated_reasoning``,
            ``accumulated_content``, ``tool_calls``, and
            ``delta_tool_calls`` (any may be ``None`` when not applicable
            to the current step).
        """
        dp = rd.delegating_parser
        if dp is None:
            return {
                "delta_reasoning": None,
                "delta_content": delta_text,
                "accumulated_reasoning": "",
                "accumulated_content": accumulated_text,
                "tool_calls": None,
                "delta_tool_calls": None,
            }

        prev_text = rd.parser_previous_text
        prev_token_ids = rd.parser_previous_token_ids

        if finished:
            result = dp.process_final(accumulated_text, token_ids)
            # Batch extraction creates fresh ToolCall ids. Preserve the ids
            # already announced in streaming deltas for the same indices.
            for index, call in enumerate(result.tool_calls or []):
                tool_call_id = dp.streamed_tool_call_id(index)
                if tool_call_id:
                    call.id = tool_call_id
        else:
            result = dp.process_delta(accumulated_text, delta_text, token_ids, prev_text, prev_token_ids)

        rd.parser_previous_text = accumulated_text
        rd.parser_previous_token_ids = _PrefixView(token_ids, len(token_ids))

        return result.to_dict()

    @staticmethod
    def _resolve_public_finish_reason(outputs) -> str | None:
        """Reduce per-sample finish reasons into the parent's single OpenAI reason.

        For ``n>1`` parallel sampling, each sample carries its own
        ``finish_reason``. The parent ``RequestOutput`` exposes one string
        to the client; this helper picks the most informative one using the
        priority order ``"abort" > "length" > "tool_calls" > "stop"``.

        ``"tool_calls"`` outranks ``"stop"`` because the client needs to
        know to execute tools (and re-prompt the model with their results)
        even if other samples in the same request happened to finish on a
        natural stop. ``"abort"`` and ``"length"`` are explicit failure
        modes and override anything else.

        Args:
            outputs: Iterable of ``CompletionOutput`` objects (one per
                sample) carrying a ``finish_reason`` field.

        Returns:
            Highest-priority finish reason found, the first sample's
            reason if none of the priority labels matched, or ``None``
            when ``outputs`` is empty.
        """
        finish_reason = outputs[0].finish_reason if outputs else None
        if any(output.finish_reason == "abort" for output in outputs):
            return "abort"
        if any(output.finish_reason == "length" for output in outputs):
            return "length"
        if any(output.finish_reason == "tool_calls" for output in outputs):
            return "tool_calls"
        if any(output.finish_reason == "stop" for output in outputs):
            return "stop"
        return finish_reason

    def _finish_request_from_scheduler_signal(
        self,
        request_id: str,
        *,
        metrics_collector,
        now: float,
        notified_parents: set[str] | None = None,
    ) -> str | None:
        """Close out a request that the scheduler ended without a final token.

        The normal finish path runs through :meth:`_finalize_request` when
        an :class:`EngineCoreOutput` carries ``finished=True``. Some
        scheduler-side terminations (preemption that didn't recover, hard
        aborts, fatal cache errors) skip that final output and instead
        list the request id in
        ``SchedulerOutput.finished_req_ids``/``finished_requests``. For
        those, the pipeline still needs to update the per-sample
        ``CompletionOutput`` (defaulting ``finish_reason`` to
        ``"abort"`` with a WARNING when no upstream reason was set),
        bump processing time, mark the parent ``RequestOutput`` finished,
        notify the metrics collector, and drop the entry from
        ``_active_requests``. Streaming clients waiting on the
        per-request event are woken so they can observe the terminal
        state.

        Args:
            request_id: Sample-level id reported by the scheduler.
            metrics_collector: Optional metrics collector;
                ``complete_request`` is invoked when the parent finishes.
            now: Generation-loop timestamp for the scheduler output that
                reported the finish. Metrics use this instead of output-worker
                wall time so parser latency cannot depress generation TPS.
        """

        rd = self._active_requests.get(request_id)
        if rd is None:
            return

        parent_request_id = rd.parent_request_id or request_id
        sample_index = int(rd.sample_index or 0)
        ro = self._request_outputs.get(parent_request_id)
        if ro is None:
            self._active_requests.pop(request_id, None)
            return
        if sample_index < 0 or sample_index >= len(ro.outputs):
            self._active_requests.pop(request_id, None)
            return

        comp = ro.outputs[sample_index]
        self._materialize_completion(rd, comp)
        if comp.finish_reason is None:
            logger.warning(
                "Finishing request %s from scheduler finished_requests without a terminal EngineCoreOutput; "
                "defaulting finish_reason=abort.",
                request_id,
            )
            comp.finish_reason = "abort"

        start_time = rd.start_time
        if start_time is not None:
            elapsed = max(0.0, now - float(start_time))
            ro.processing_time = max(ro.processing_time, elapsed)
            ro.time_spent_generating = max(ro.time_spent_generating, elapsed)

        if sample_index == 0:
            ro.delta_text = ""
            ro.raw_delta_text = ""
            ro.delta_reasoning_content = None
            ro.delta_tool_calls = None

        if len(ro.outputs) == 1:
            ro.finished = True
        else:
            ro.finished = all(output.finish_reason is not None for output in ro.outputs)

        if ro.finished and metrics_collector:
            metrics_collector.complete_request(
                parent_request_id,
                finish_reason=self._resolve_public_finish_reason(ro.outputs),
            )

        if rd.detokenizer_token_count > 0:
            try:
                self._detokenizer_client.reset(request_id)
            except Exception:
                logger.debug("Failed to reset detokenizer state for %s", request_id, exc_info=True)

        self._active_requests.pop(request_id, None)
        if ro.finished and parent_request_id != request_id:
            self._active_requests.pop(parent_request_id, None)

        ro.update_seq += 1
        if notified_parents is not None:
            notified_parents.add(parent_request_id)
        else:
            ev = self._request_events.get(parent_request_id)
            if ev:
                ev.set()
        if ro.finished:
            finish_events = getattr(self._registry, "finish_events", None)
            if finish_events is not None:
                fev = finish_events.get(parent_request_id)
                if fev is not None:
                    fev.set()
            return parent_request_id
        return None

    def _decode_and_parse(
        self,
        request_id: str,
        rd,
        decodable_tokens: list[int],
        now: float,
        finished: bool,
        decode_results: dict[tuple[str, bool], DetokenizerResult] | None = None,
        active_count: int | None = None,
    ) -> tuple[dict | None, str, str, bool, str | None]:
        """Decode tokens and run the parser pipeline for a single update.

        Decides via the interval-based gating policy whether a decode pass
        is due for this request, runs the detokenizer pipeline when so,
        then forwards the result through
        :meth:`_parse_with_stop_string_policy` to apply reasoning/tool
        parsers and stop-string trimming.

        Args:
            request_id: Sample-level request id used to key into the
                detokenizer client.
            rd: Per-request bookkeeping record; reads ``last_decoded_index``,
                ``last_decode_time``, ``sampling_params``, and
                ``prompt_token_ids``; updates ``last_decoded_index`` and
                ``last_decode_time``.
            decodable_tokens: EOS-filtered token-id stream for this sample.
            now: Current scheduler timestamp used for interval-based gating.
            finished: ``True`` when this is the terminal decode pass; forces
                the parser/detokenizer to flush any held-back partial state.

        Returns:
            ``(parsed, raw_accumulated_text, raw_delta_text, stop_hit, stop_reason)``
            or ``(None, "", "", False, None)`` if decode was skipped due to
            interval gating.
        """
        last_idx = rd.last_decoded_index
        num_decodable = len(decodable_tokens)
        sampling_params = rd.sampling_params
        skip_special_tokens = bool(getattr(sampling_params, "skip_special_tokens", False))
        spaces_between_special_tokens = bool(getattr(sampling_params, "spaces_between_special_tokens", True))

        if not self._should_decode(rd, num_decodable, now, finished, active_count=active_count):
            return None, "", "", False, None

        prompt_ctx = rd.prompt_token_ids if last_idx == 0 else None
        pipeline_result = self._decode_with_pipeline(
            request_id,
            decodable_tokens,
            finished=finished,
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
            prompt_context=prompt_ctx[-8:] if prompt_ctx else None,
            tokens_are_eos_filtered=True,
            token_offset=rd.detokenizer_token_count,
            text_offset=len(rd.detokenized_text),
            decode_results=decode_results,
        )
        rd.last_decoded_index = pipeline_result.last_decoded_index
        rd.detokenizer_token_count = len(decodable_tokens)
        if not finished:
            rd.last_decode_time = now

        raw_delta = pipeline_result.delta_text or ""
        if pipeline_result.accumulated_text is None:
            raw_accumulated = rd.detokenized_text + raw_delta
        else:
            raw_accumulated = pipeline_result.accumulated_text
        rd.detokenized_text = raw_accumulated

        parsed, _visible, _vis_delta, stop_hit, stop_reason = self._parse_with_stop_string_policy(
            rd,
            accumulated_text=raw_accumulated,
            delta_text=raw_delta,
            token_ids=decodable_tokens,
            finished=finished,
        )
        return parsed, raw_accumulated, raw_delta, stop_hit, stop_reason

    @staticmethod
    def _append_token_logprobs(
        comp, new_tokens: list[int], new_logprobs: LogprobsLists | None, previous_count: int
    ) -> None:
        """Accumulate sampled-token maps in exact engine-token order, including EOS.

        Text decoding and stop-string trimming must not filter these positions:
        ``CompletionOutput.token_ids`` records the raw sampled sequence, and
        rollout consumers look up each sampled id in the corresponding map.
        A backend may omit probabilities altogether, but partially populated
        sequences or malformed rows are rejected rather than silently shifted.
        The maps are appended in place to the completion's backing list and
        exposed as a new prefix view, so previously yielded streaming
        snapshots keep their length without copying the whole history.

        Args:
            comp: Completion receiving the token maps and sampled logprob sum.
            new_tokens: Raw newly emitted token ids (before EOS filtering).
            new_logprobs: Candidate ids and logprobs for each new position, or
                None when the backend does not report probabilities.
            previous_count: Number of tokens emitted before this update.

        Raises:
            ValueError: Probability positions or candidates do not align with
                the emitted tokens, or probabilities are missing for only part
                of the sequence.
        """
        if new_logprobs is None:
            if comp.logprobs is not None:
                raise ValueError("Engine omitted log probabilities for part of a completion.")
            return
        if previous_count and comp.logprobs is None:
            raise ValueError("Engine omitted log probabilities for part of a completion.")
        if comp.logprobs is not None and len(comp.logprobs) != previous_count:
            raise ValueError("Completion log probabilities do not align with previously emitted tokens.")
        if len(new_logprobs.logprob_token_ids) != len(new_tokens) or len(new_logprobs.logprobs) != len(new_tokens):
            raise ValueError("Engine log probabilities do not align with newly emitted tokens.")

        maps = []
        sampled_sum = 0.0
        for token, candidates, values in zip(
            new_tokens, new_logprobs.logprob_token_ids, new_logprobs.logprobs, strict=True
        ):
            if len(candidates) != len(values):
                raise ValueError("Engine log probability candidate ids and values have different lengths.")
            probabilities = {int(candidate): float(value) for candidate, value in zip(candidates, values, strict=True)}
            if token not in probabilities:
                raise ValueError(f"Engine log probabilities omit sampled token {token}.")
            maps.append(probabilities)
            sampled_sum += probabilities[token]
        existing = comp.logprobs
        if isinstance(existing, _PrefixView) and existing.covers_items():
            backing = existing.items
        else:
            backing = list(existing or [])
        backing.extend(maps)
        comp.logprobs = _PrefixView(backing, len(backing))
        comp.cumulative_logprob = (comp.cumulative_logprob or 0.0) + sampled_sum

    @staticmethod
    def _materialize_completion(rd, comp) -> None:
        """Give a finishing completion real lists, built once from the streamed prefix views."""
        comp.token_ids = list(rd.generated_tokens)
        if isinstance(comp.logprobs, _PrefixView):
            comp.logprobs = list(comp.logprobs)

    def _append_decodable_tokens(self, rd, new_tokens: list[int]) -> list[int]:
        """Append newly generated tokens to the per-request decode stream.

        ``rd.generated_tokens`` intentionally records the exact engine
        output, including EOS ids for accounting and final ``token_ids``.
        The detokenizer wants the same stream with EOS ids removed. Keeping
        ``rd.decodable_tokens`` incremental avoids re-filtering the full
        generated list on every streaming update.

        Args:
            rd: Per-request bookkeeping record; ``decodable_tokens`` is
                created on first access and extended in place.
            new_tokens: Tokens just produced by the engine for this sample
                (may contain EOS ids which are filtered out before
                detokenization).

        Returns:
            The live ``decodable_tokens`` list after extension, suitable
            for forwarding straight into the detokenizer.
        """
        decodable_tokens = rd.decodable_tokens
        eos_set = self._eos_set
        if eos_set:
            decodable_tokens.extend(token_id for token_id in new_tokens if token_id not in eos_set)
        else:
            decodable_tokens.extend(new_tokens)
        return decodable_tokens

    def _get_decodable_tokens_for_final(self, rd) -> list[int]:
        """Return the EOS-filtered decode stream for a terminal parse pass.

        Normal generation updates keep this list incrementally. The fallback
        preserves correctness for older request records or tests that
        construct ``rd`` directly without ``decodable_tokens``.

        Args:
            rd: Per-request bookkeeping record; ``decodable_tokens`` is read
                when present, otherwise rebuilt from ``generated_tokens``.

        Returns:
            EOS-filtered list of decoded token ids for the request's
            final detokenizer pass.
        """
        decodable_tokens = rd.decodable_tokens
        if decodable_tokens:
            return decodable_tokens
        return self._filter_eos_tokens(rd.generated_tokens)

    @staticmethod
    def _update_outputs(
        comp,
        ro,
        sample_index: int,
        parsed: dict,
        raw_accumulated: str,
        raw_delta: str,
        visible_delta: str = "",
        step_tool_deltas: list | None = None,
    ) -> tuple[bool, bool]:
        """Write parser output back into ``CompletionOutput`` / ``RequestOutput``.

        Updates the per-sample :class:`CompletionOutput` (``comp``) for any
        ``sample_index``; only the *first* sample (index 0) is mirrored
        onto the parent :class:`RequestOutput` (``ro``) because that's the
        view streaming clients see. The first-sample branch also computes
        an ``effective_delta`` against ``ro.accumulated_text`` to guarantee
        clients always observe a strictly-growing visible text — useful
        when stop-string trimming or reasoning-block retraction would
        otherwise produce a non-monotonic delta.

        Args:
            comp: Per-sample completion output to update.
            ro: Parent request output (only mutated when ``sample_index == 0``).
            sample_index: Position of this sample within ``ro.outputs``.
            parsed: Output dict from :meth:`_run_output_parsers` /
                :meth:`_parse_with_stop_string_policy`.
            raw_accumulated: Pre-parser detokenized text so far (also
                surfaced on ``comp.raw_text`` / ``ro.raw_accumulated_text``).
            raw_delta: Newly-decoded raw text for this step.
            visible_delta: Stop-policy-trimmed delta from
                :meth:`_apply_stop_string_policy`; used as a fallback when
                the parser emits no delta but the visible text changed.

        Returns:
            ``(text_changed, structured_changed)``: the first flag is
            ``True`` when the visible text moved (so streamers should be
            woken), the second when reasoning or tool-call structure
            changed (used to bump update sequencing without forcing a
            text refresh).
        """
        text_changed = False
        structured_changed = False

        comp.text = parsed["accumulated_content"]
        comp.raw_text = raw_accumulated
        if parsed["accumulated_reasoning"]:
            comp.reasoning_content = parsed["accumulated_reasoning"]
        if parsed["tool_calls"]:
            comp.tool_calls = parsed["tool_calls"]

        if sample_index == 0:
            previous_accumulated_text = ro.accumulated_text
            ro.raw_accumulated_text = raw_accumulated
            ro.raw_delta_text = raw_delta or ""
            ro.accumulated_text = parsed["accumulated_content"]
            effective_delta = compute_stream_delta_text(
                parsed["accumulated_content"],
                previous_accumulated_text,
                parsed["delta_content"] or visible_delta,
            )
            ro.delta_text = effective_delta or ""
            ro.delta_reasoning_content = parsed["delta_reasoning"]
            ro.reasoning_content = parsed["accumulated_reasoning"] or None
            if parsed["delta_tool_calls"]:
                if step_tool_deltas is not None:
                    step_tool_deltas.extend(parsed["delta_tool_calls"])
                history = getattr(ro, "tool_call_delta_history", None)
                if history is not None:
                    history.extend(parsed["delta_tool_calls"])
                    overflow = len(history) - _MAX_TOOL_CALL_DELTA_HISTORY
                    if overflow > 0:
                        del history[:overflow]
            ro.delta_tool_calls = parsed["delta_tool_calls"]
            if parsed["tool_calls"]:
                ro.tool_calls = parsed["tool_calls"]
            if effective_delta:
                ro.delta_seq += 1
                text_changed = True
            if parsed["delta_reasoning"] is not None or parsed["delta_tool_calls"]:
                structured_changed = True

        return text_changed, structured_changed

    @staticmethod
    def _update_metrics(rd, ro, now: float, num_generated: int) -> None:
        """Recompute the per-request streaming metrics shown on ``RequestOutput``.

        Recomputed every time the parser advances (so streaming clients can
        poll ``tokens_per_second`` mid-flight). The token count is treated
        idempotently: ``rd.reported_generated_count`` records the last
        observed total so out-of-order or duplicate updates don't double-
        count, and a regression (lower count than reported) silently resets
        the watermark.

        Args:
            rd: Per-request bookkeeping record; reads ``start_time`` and
                ``reported_generated_count``, mutates the latter.
            ro: Parent :class:`RequestOutput` whose ``processing_time`` /
                ``time_spent_generating`` / ``num_generated_tokens`` /
                ``tokens_per_second`` fields are refreshed.
            now: Scheduler-output timestamp used for elapsed computation.
                This is intentionally produced before asynchronous output
                parsing so host-side parsing latency does not change the
                reported generation TPS.
            num_generated: Cumulative count of generated tokens reported
                for this step.
        """
        elapsed = now - rd.start_time
        ro.processing_time = elapsed
        ro.time_spent_generating = elapsed

        prev_reported = rd.reported_generated_count
        if num_generated >= prev_reported:
            ro.num_generated_tokens += num_generated - prev_reported
            rd.reported_generated_count = num_generated
        else:
            rd.reported_generated_count = num_generated

        if ro.first_token_time is not None and ro.num_generated_tokens > 0:
            generation_time = elapsed - ro.first_token_time
            ro.tokens_per_second = ro.num_generated_tokens / generation_time if generation_time > 0 else 0.0
        else:
            ro.tokens_per_second = 0.0

    def _finalize_request(
        self,
        request_id: str,
        rd,
        ro,
        comp,
        sample_index: int,
        parent_request_id: str,
        engine_output,
        force_finished: bool,
        stop_string_finishes: dict[str, str],
        metrics_collector,
        now: float,
        decode_results: dict[tuple[str, bool], DetokenizerResult] | None = None,
        step_tool_deltas: list | None = None,
        active_count: int | None = None,
    ) -> tuple[bool, bool]:
        """Run the terminal-step pipeline for a finishing request/sample.

        Called when the engine output indicates this sample has finished
        (either naturally or because ``force_finished`` was raised by a
        stop-string match upstream). Sets ``comp.finish_reason``, marks
        the parent ``ro.finished`` if all samples are done, runs a *final*
        decode pass through :meth:`_decode_and_parse` (which flushes any
        held-back partial reasoning blocks / tool calls), updates the
        completion outputs, recomputes final metrics, and reports
        completion to the metrics collector.

        Args:
            request_id: Sample-level request id (parent or child for n>1).
            rd: Per-request bookkeeping record.
            ro: Parent :class:`RequestOutput`.
            comp: Per-sample completion output being finalized.
            sample_index: Position within ``ro.outputs``.
            parent_request_id: Id used for metrics-collector accounting.
            engine_output: Engine-side ``EngineCoreOutput`` carrying the
                raw ``finish_reason``.
            force_finished: ``True`` when the parser detected a stop
                string that the engine has not yet acted on; promotes the
                finish reason to ``"stop"``.
            stop_string_finishes: Out-parameter dict; populated with
                ``request_id -> matched_stop`` so the engine can record
                which stop string ended each request.
            metrics_collector: Optional metrics collector;
                ``complete_request`` is called when ``ro.finished``.
            now: Scheduler-output timestamp used for elapsed-time computations.

        Returns:
            ``(text_changed, structured_changed)`` flags for the streaming
            event-signal logic, mirroring :meth:`_update_outputs`.
        """
        text_changed = False
        structured_changed = False

        if force_finished and not engine_output.finished:
            comp.finish_reason = "stop"
        else:
            comp.finish_reason = (
                str(engine_output.finish_reason) if engine_output.finish_reason is not None else "finished"
            )

        n_samples = len(ro.outputs)
        if n_samples == 1:
            ro.finished = True
        else:
            ro.finished = all(output.finish_reason is not None for output in ro.outputs)

        decodable_tokens = self._get_decodable_tokens_for_final(rd)
        parsed, raw_accumulated, raw_delta, stop_hit, stop_reason = self._decode_and_parse(
            request_id,
            rd,
            decodable_tokens,
            now,
            finished=True,
            decode_results=decode_results,
            active_count=active_count,
        )

        if stop_hit:
            if stop_reason:
                stop_string_finishes[request_id] = stop_reason
            if comp.finish_reason != "abort":
                comp.finish_reason = "stop"

        self._materialize_completion(rd, comp)
        if parsed is not None:
            if parsed["tool_calls"] and not (force_finished or stop_hit):
                comp.finish_reason = "tool_calls"
            text_changed, structured_changed = self._update_outputs(
                comp,
                ro,
                sample_index,
                parsed,
                raw_accumulated,
                raw_delta,
                step_tool_deltas=step_tool_deltas,
            )

        elapsed = now - rd.start_time
        num_prompt_tokens = (
            len(rd.prompt_token_ids) if rd.prompt_token_ids else sum(len(seg) for seg in ro.prompt_token_ids)
        )
        ro.processing_time = elapsed
        ro.time_spent_generating = elapsed
        if ro.first_token_time is not None and ro.num_generated_tokens > 0:
            generation_time = elapsed - ro.first_token_time
            ro.tokens_per_second = ro.num_generated_tokens / generation_time if generation_time > 0 else 0.0
        else:
            ro.tokens_per_second = 0.0
        cache_metrics = _cache_usage_metrics(
            num_prompt_tokens,
            engine_output.num_cached_tokens,
            self._prefix_cache_page_size,
        )
        ro.metrics = {
            "prompt_tokens": num_prompt_tokens,
            "generated_tokens": ro.num_generated_tokens,
            "total_tokens": num_prompt_tokens + ro.num_generated_tokens,
            "processing_time": elapsed,
            "first_token_time": ro.first_token_time,
            "tokens_per_second": ro.tokens_per_second,
            **cache_metrics,
        }

        if metrics_collector:
            metrics_collector.record_cache_read(parent_request_id, cache_metrics["cache_read"])
        if metrics_collector and ro.finished:
            metrics_collector.complete_request(
                parent_request_id,
                finish_reason=self._resolve_public_finish_reason(ro.outputs),
            )
        if rd.detokenizer_token_count > 0:
            try:
                self._detokenizer_client.reset(request_id)
            except Exception:
                logger.debug("Failed to reset detokenizer state for %s", request_id, exc_info=True)
        self._active_requests.pop(request_id, None)
        if ro.finished and parent_request_id != request_id:
            self._active_requests.pop(parent_request_id, None)

        return text_changed, structured_changed

    def _process_engine_outputs(
        self, engine_outputs: dict[int, EngineCoreOutputs], weight_version: int | None = None
    ) -> None:
        """Process engine outputs and update request outputs (thread-safe).

        Decodes tokens, runs reasoning + tool parsers, updates metrics, and
        signals streaming consumers. Uses interval-based decoding to reduce
        tokenizer overhead. Stop-string matches discovered during parsing
        are forwarded back to the scheduler via the injected
        ``on_stop_strings`` callback so the engine can mark the request
        finished on the next iteration — this worker never takes the
        scheduler lock. Scheduler-side finished requests that arrive
        without a terminal :class:`EngineCoreOutput` are closed out via
        :meth:`_finish_request_from_scheduler_signal`.

        Args:
            engine_outputs: Mapping from client index to
                :class:`EngineCoreOutputs` produced by the scheduler's
                ``update_from_output``.
        """
        metrics_collector = get_metrics_collector()
        if engine_outputs:
            self._on_activity()

        stop_string_finishes: dict[str, str] = {}
        finished_parent_ids: list[str] = []
        notified_parents: set[str] = set()

        with self._request_lock, self._output_lock:
            batch_active_count = len(self._active_requests)
            decode_results = self._plan_decode_batch(engine_outputs, active_count=batch_active_count)
            for client_outputs in engine_outputs.values():
                now = float(client_outputs.timestamp or time.perf_counter())
                for engine_output in client_outputs.outputs:
                    request_id = engine_output.request_id
                    rd = self._active_requests.get(request_id)
                    if rd is None:
                        continue

                    parent_request_id = rd.parent_request_id or request_id
                    sample_index = rd.sample_index
                    ro = self._request_outputs.get(parent_request_id)
                    if ro is None:
                        continue

                    text_changed = False
                    structured_changed = False
                    force_finished = False
                    new_tokens = engine_output.new_token_ids
                    step_tool_deltas: list | None = [] if sample_index == 0 else None

                    if new_tokens:
                        comp = ro.outputs[sample_index]
                        if weight_version is not None:
                            _record_weight_version(comp, len(rd.generated_tokens), int(weight_version))
                            if comp.oldest_kv_weight_version is None:
                                # No swap reported older KV, so the weights that sampled this token computed it all.
                                comp.oldest_kv_weight_version = int(weight_version)
                        self._append_token_logprobs(
                            comp, new_tokens, engine_output.new_logprobs, len(rd.generated_tokens)
                        )
                        rd.generated_tokens.extend(new_tokens)
                        # Token/probability alignment is independent of decoding
                        # intervals, EOS-only updates and text stop trimming.
                        comp.token_ids = _PrefixView(rd.generated_tokens, len(rd.generated_tokens))
                        num_generated = len(rd.generated_tokens)

                        if rd.first_token_time is None and num_generated > 0:
                            rd.first_token_time = now - rd.start_time
                        if rd.first_token_time is not None:
                            if ro.first_token_time is None:
                                ro.first_token_time = rd.first_token_time
                                if metrics_collector:
                                    metrics_collector.record_first_token(parent_request_id)
                            else:
                                ro.first_token_time = min(ro.first_token_time, rd.first_token_time)
                        if metrics_collector:
                            metrics_collector.add_generated_tokens(parent_request_id, len(new_tokens))

                        decodable_tokens = self._append_decodable_tokens(rd, new_tokens)
                        parsed, raw_accumulated, raw_delta, stop_hit, stop_reason = self._decode_and_parse(
                            request_id,
                            rd,
                            decodable_tokens,
                            now,
                            finished=False,
                            decode_results=decode_results,
                            active_count=batch_active_count,
                        )
                        if stop_hit:
                            force_finished = True
                            if stop_reason:
                                stop_string_finishes[request_id] = stop_reason

                        if parsed is not None:
                            text_changed, structured_changed = self._update_outputs(
                                comp,
                                ro,
                                sample_index,
                                parsed,
                                raw_accumulated,
                                raw_delta,
                                step_tool_deltas=step_tool_deltas,
                            )

                        self._update_metrics(rd, ro, now, num_generated)

                    if engine_output.finished or force_finished:
                        comp = ro.outputs[sample_index]
                        tc, sc = self._finalize_request(
                            request_id,
                            rd,
                            ro,
                            comp,
                            sample_index,
                            parent_request_id,
                            engine_output,
                            force_finished,
                            stop_string_finishes,
                            metrics_collector,
                            now,
                            decode_results=decode_results,
                            step_tool_deltas=step_tool_deltas,
                            active_count=batch_active_count,
                        )
                        text_changed = text_changed or tc
                        structured_changed = structured_changed or sc

                    if step_tool_deltas:
                        # Preserve all tool-call deltas emitted during this step (including when
                        # _decode_and_parse(finished=False) and _finalize_request(finished=True)
                        # both run inside the same _output_lock critical section).
                        ro.delta_tool_calls = list(step_tool_deltas)
                        structured_changed = True

                    ro.update_seq += 1
                    if ro.finished:
                        finished_parent_ids.append(parent_request_id)
                    if text_changed or structured_changed or engine_output.finished or force_finished:
                        notified_parents.add(parent_request_id)

                for finished_request_id in client_outputs.finished_requests or ():
                    fin_parent = self._finish_request_from_scheduler_signal(
                        finished_request_id,
                        metrics_collector=metrics_collector,
                        now=now,
                        notified_parents=notified_parents,
                    )
                    if fin_parent is not None:
                        finished_parent_ids.append(fin_parent)

        if stop_string_finishes:
            self._on_stop_strings(stop_string_finishes)

        if notified_parents:
            if hasattr(self._registry, "notify_requests_many"):
                self._registry.notify_requests_many(notified_parents)
            else:
                for pid in notified_parents:
                    ev = self._request_events.get(pid)
                    if ev:
                        ev.set()

        if finished_parent_ids and hasattr(self._registry, "mark_finished_many"):
            self._registry.mark_finished_many(finished_parent_ids)

        if hasattr(self._registry, "notify_output_change"):
            self._registry.notify_output_change()
        else:
            self._output_event.set()
