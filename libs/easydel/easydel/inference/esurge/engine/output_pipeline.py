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

"""Off-hot-path FIFO worker thread turning raw engine tokens into parsed client outputs."""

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
_CONCURRENCY_DECODE_TIERS = ((64, 24, 0.20), (16, 12, 0.10))
_FINISH_REASON_PRIORITY = ("abort", "length", "tool_calls", "stop")


def _cache_usage_metrics(num_prompt_tokens: int, cached_tokens: int, prefix_cache_page_size: int) -> dict:
    """Compute request-level prefix-cache read/written/uncached token counts."""
    prompt = max(0, int(num_prompt_tokens))
    cache_read = max(0, min(int(cached_tokens), prompt))
    page = int(prefix_cache_page_size)
    cache_written = max(0, (prompt // page) * page - cache_read) if page > 0 else 0
    return {
        "cache_hit": cache_read > 0,
        "cache_read": cache_read,
        "cache_written": cache_written,
        "uncached_input": prompt - cache_read,
    }


def _record_weight_version(comp, start_token_index: int, weight_version: int) -> None:
    """Open a ``(start_token_index, weight_version)`` segment on ``comp`` when the version changes."""
    segments = comp.weight_version_segments
    if segments and segments[-1][1] == weight_version:
        return
    comp.weight_version_segments = [*(segments or ()), (int(start_token_index), int(weight_version))]


def _record_kv_weight_version(comp, weight_version: int) -> None:
    """Lower ``comp.oldest_kv_weight_version`` to ``weight_version`` (or initialize it)."""
    current = comp.oldest_kv_weight_version
    if current is None or int(weight_version) < current:
        comp.oldest_kv_weight_version = int(weight_version)


@dataclass(frozen=True)
class _KVVersionUpdate:
    """Queue item recording requests whose live KV was computed with an older weight version."""

    versions: dict[str, int]
    targets: dict[str, tuple[str, int]] | None = None


@dataclass(frozen=True)
class _KVVersionClear:
    """Queue item clearing pre-token ``oldest_kv_weight_version`` for preempted requests."""

    request_ids: frozenset[str]


@dataclass
class _Barrier:
    """Queue item signalling ``event`` once all earlier queued items have been processed."""

    event: threading.Event
    completed: bool = False


class _PrefixView(Sequence):
    """Fixed-length zero-copy view over an append-only list."""

    __slots__ = ("_items", "_length")

    def __init__(self, items: list, length: int):
        self._items, self._length = items, int(length)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index):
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
        return itertools.islice(self._items, self._length)

    def __contains__(self, value: object) -> bool:
        try:
            self._items.index(value, 0, self._length)
        except ValueError:
            return False
        return True

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, list | _PrefixView):
            return NotImplemented
        return len(other) == self._length and all(a == b for a, b in zip(self, other, strict=False))

    __hash__ = None

    def __repr__(self) -> str:
        return repr(self._items[: self._length])

    @property
    def items(self) -> list:
        return self._items

    def covers_items(self) -> bool:
        return self._length == len(self._items)


class OutputPipeline:
    """FIFO worker thread turning raw engine outputs into parsed client outputs (``request_lock -> output_lock``)."""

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
        self._on_fatal, self._thread, self._registry = on_fatal, None, registry
        self._detokenizer_client = detokenizer_client
        self._eos_set = {int(tid) for tid in eos_token_ids if tid is not None}
        self.decode_interval_tokens = int(decode_interval_tokens)
        self.decode_interval_secs = float(decode_interval_secs)
        self.flush_first_token = bool(flush_first_token)
        self._prefix_cache_page_size = max(0, int(prefix_cache_page_size))
        self._on_stop_strings, self._on_activity = on_stop_strings, on_activity
        self._request_lock, self._output_lock = registry.request_lock, registry.output_lock
        self._active_requests, self._request_outputs = registry.records, registry.outputs
        self._request_events, self._output_event = registry.events, registry.output_event

    @property
    def running(self) -> bool:
        """Whether the worker thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the worker thread if not already running."""
        if not self.running:
            self._thread = threading.Thread(target=self._loop, name="eSurgeOutputWorker", daemon=True)
            self._thread.start()

    def _enqueue_or_run(self, item: typing.Any, inline_fn: typing.Callable[[], None]) -> None:
        if self.running:
            self.queue.put(item)
        else:
            inline_fn()

    def submit(self, engine_outputs, weight_version: int | None = None) -> None:
        """Queue an output bundle for ordered processing (or process inline if stopped)."""
        if engine_outputs:
            self._enqueue_or_run(
                (engine_outputs, weight_version),
                lambda: self._process_engine_outputs(engine_outputs, weight_version=weight_version),
            )

    def submit_kv_versions(self, versions: dict[str, int], *, targets: dict[str, tuple[str, int]] | None = None) -> None:
        """Queue KV weight-version updates in FIFO order with token bundles (or apply inline)."""
        if versions:
            item = _KVVersionUpdate(dict(versions), dict(targets) if targets else None)
            self._enqueue_or_run(item, lambda: self._apply_kv_versions(item))

    def clear_kv_versions(self, request_ids: typing.Iterable[str]) -> None:
        """Queue clearing pre-token ``oldest_kv_weight_version`` for preempted requests."""
        if frozen := frozenset(request_ids):
            item = _KVVersionClear(frozen)
            self._enqueue_or_run(item, lambda: self._clear_kv_versions(item))

    def flush(self, timeout: float | None = 5.0) -> bool:
        """Block until every currently queued item has been processed (or ``timeout`` elapses)."""
        thread = self._thread
        if thread is None or not thread.is_alive() or threading.current_thread() is thread:
            return True
        barrier = _Barrier(threading.Event())
        self.queue.put(barrier)
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            step = 0.05
            if deadline is not None:
                if (remaining := deadline - time.monotonic()) <= 0:
                    return barrier.event.is_set() and barrier.completed
                step = min(step, remaining)
            if barrier.event.wait(timeout=step):
                return barrier.completed
            if not thread.is_alive():
                return barrier.event.is_set() and barrier.completed

    def _resolve_output_slot_locked(
        self, request_id: str, targets: dict[str, tuple[str, int]] | None = None
    ) -> tuple[typing.Any, int] | None:
        """Resolve ``(RequestOutput, sample_index)`` under ``request_lock`` + ``output_lock``."""
        if (rd := self._active_requests.get(request_id)) is not None:
            parent_id, sample_index = rd.parent_request_id or request_id, int(rd.sample_index or 0)
        elif targets is not None and request_id in targets:
            parent_id, sample_index = targets[request_id]
        elif request_id in self._request_outputs:
            parent_id, sample_index = request_id, 0
        else:
            parent_id, sep, idx_str = request_id.rpartition("-")
            if not (sep and idx_str.isdigit() and parent_id in self._request_outputs):
                return None
            sample_index = int(idx_str)
        ro = self._request_outputs.get(parent_id)
        return (ro, sample_index) if (ro is not None and 0 <= sample_index < len(ro.outputs)) else None

    def _apply_kv_versions(self, item: _KVVersionUpdate) -> None:
        with self._request_lock, self._output_lock:
            for request_id, version in item.versions.items():
                if (slot := self._resolve_output_slot_locked(request_id, item.targets)) is not None:
                    ro, sample_index = slot
                    _record_kv_weight_version(ro.outputs[sample_index], int(version))
                    ro.update_seq += 1

    def _clear_kv_versions(self, item: _KVVersionClear) -> None:
        with self._request_lock, self._output_lock:
            for request_id in item.request_ids:
                rd = self._active_requests.get(request_id)
                if rd is None or rd.generated_tokens or (slot := self._resolve_output_slot_locked(request_id)) is None:
                    continue
                ro, sample_index = slot
                comp = ro.outputs[sample_index]
                if not comp.weight_version_segments and comp.oldest_kv_weight_version is not None:
                    comp.oldest_kv_weight_version = None
                    ro.update_seq += 1

    def stop(self, timeout: float = 5.0) -> None:
        """Drain the queue and stop the worker thread via the ``None`` sentinel."""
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
        self._on_stop_strings = self._on_activity = self._on_fatal = None

    def _loop(self) -> None:
        """Drain queued items in strict FIFO order until ``_STOP_SENTINEL``."""
        try:
            while True:
                item = self.queue.get()
                try:
                    if item is _STOP_SENTINEL:
                        return
                    if isinstance(item, _Barrier):
                        item.completed = True
                        item.event.set()
                    elif isinstance(item, _KVVersionUpdate):
                        self._apply_kv_versions(item)
                    elif isinstance(item, _KVVersionClear):
                        self._clear_kv_versions(item)
                    else:
                        self._process_engine_outputs(item[0], weight_version=item[1])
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

    _compute_snapshot_delta_text = staticmethod(compute_stream_delta_text)

    def _filter_eos_tokens(self, tokens: list[int]) -> list[int]:
        return [tok for tok in tokens if tok not in self._eos_set] if self._eos_set else tokens

    @staticmethod
    def _decode_opts(rd) -> tuple[bool, bool, list[int] | None]:
        sp = rd.sampling_params
        prompt_ctx = rd.prompt_token_ids if rd.last_decoded_index == 0 else None
        return (
            bool(getattr(sp, "skip_special_tokens", False)),
            bool(getattr(sp, "spaces_between_special_tokens", True)),
            (prompt_ctx[-8:] if prompt_ctx else None),
        )

    def _build_decode_req(
        self,
        request_id: str,
        rd,
        tokens: list[int],
        *,
        finished: bool,
        token_offset: int,
        tokens_delta: list[int] | None = None,
    ) -> dict:
        if tokens_delta is None:
            token_offset = 0 if (token_offset < 0 or token_offset > len(tokens)) else token_offset
            delta = tokens[token_offset:]
        else:
            delta = tokens_delta
        skip_special, spaces_between, prompt_context = self._decode_opts(rd)
        return {
            "request_id": request_id,
            "tokens_delta": delta,
            "token_offset": token_offset,
            "text_offset": len(rd.detokenized_text),
            "finished": finished,
            "skip_special_tokens": skip_special,
            "spaces_between_special_tokens": spaces_between,
            "prompt_context": prompt_context,
        }

    def _should_decode(
        self, rd, num_decodable: int, now: float, finished: bool, *, active_count: int | None = None
    ) -> bool:
        sp = rd.sampling_params
        has_stop = bool(getattr(sp, "stop", None))
        if not bool(getattr(sp, "detokenize", True)) and not has_stop:
            return False
        last_idx = rd.last_decoded_index
        if finished:
            return num_decodable != 0 or last_idx != 0
        if bool(getattr(rd, "defer_detokenize_until_finish", False)) and not has_stop:
            return False
        if self.flush_first_token and last_idx == 0 and num_decodable > 0:
            return True
        if has_stop:
            interval_tokens, interval_secs = min(self.decode_interval_tokens, 4), min(self.decode_interval_secs, 0.02)
        else:
            interval_tokens, interval_secs = self.decode_interval_tokens, self.decode_interval_secs
            if self.flush_first_token:
                count = len(self._active_requests) if active_count is None else active_count
                for threshold, min_tok, min_sec in _CONCURRENCY_DECODE_TIERS:
                    if count > threshold:
                        interval_tokens, interval_secs = max(interval_tokens, min_tok), max(interval_secs, min_sec)
                        break
        return num_decodable > last_idx and (
            num_decodable - last_idx >= interval_tokens or (now - rd.last_decode_time) >= interval_secs
        )

    def _plan_decode_batch(
        self, engine_outputs, *, active_count: int | None = None
    ) -> dict[tuple[str, bool], DetokenizerResult]:
        """Batch-decode every due request in ``engine_outputs`` in a single native call."""
        requests, keys = [], []
        for client_outputs in engine_outputs.values():
            now = float(client_outputs.timestamp or time.perf_counter())
            for engine_output in client_outputs.outputs:
                request_id = engine_output.request_id
                rd = self._active_requests.get(request_id)
                if rd is None or (rd.parent_request_id or request_id) not in self._request_outputs:
                    continue
                new_tokens = engine_output.new_token_ids
                if new_tokens:
                    decodable = rd.decodable_tokens
                    filtered_new = [tok for tok in new_tokens if tok not in self._eos_set]
                    num_decodable, finished = len(decodable) + len(filtered_new), False
                    if not self._should_decode(rd, num_decodable, now, False, active_count=active_count):
                        if engine_output.finished and self._should_decode(
                            rd, num_decodable, now, True, active_count=active_count
                        ):
                            finished = True
                        else:
                            continue
                elif engine_output.finished:
                    decodable = self._get_decodable_tokens_for_final(rd)
                    filtered_new, num_decodable, finished = [], len(decodable), True
                    if not self._should_decode(rd, num_decodable, now, True, active_count=active_count):
                        continue
                else:
                    continue

                token_offset = rd.detokenizer_token_count
                if token_offset < 0 or token_offset > num_decodable:
                    token_offset = 0
                previous = decodable[token_offset:] if token_offset <= len(decodable) else []
                requests.append(
                    self._build_decode_req(
                        request_id,
                        rd,
                        decodable if not new_tokens else [],
                        finished=finished,
                        token_offset=token_offset,
                        tokens_delta=[*previous, *filtered_new],
                    )
                )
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
        """Locate the earliest stop sequence in ``text`` (longest match wins ties)."""
        best_index: int | None = None
        best_stop: str | None = None
        for stop_seq in stop_sequences:
            if not stop_seq:
                continue
            idx = text.find(stop_seq)
            if idx >= 0 and (
                best_index is None or idx < best_index or (idx == best_index and len(stop_seq) > len(best_stop or ""))
            ):
                best_index, best_stop = idx, stop_seq
        return None if best_index is None or best_stop is None else (best_index, best_stop)

    def _apply_stop_string_policy(
        self, rd, *, accumulated_text: str, fallback_delta: str, finished: bool = False
    ) -> tuple[str, str, bool, str | None]:
        """Trim ``accumulated_text`` at the first stop string (or withhold partial stop prefixes)."""
        sp = rd.sampling_params
        visible_text, stop_triggered, stop_reason = accumulated_text, False, None
        if sp is not None:
            stop_sequences = [str(s) for s in (getattr(sp, "stop", None) or []) if s]
            include_stop = bool(getattr(sp, "include_stop_str_in_output", False))
            if stop_sequences:
                scan_from, scanned = 0, rd.stop_scan_chars
                overlap = max(len(stop) for stop in stop_sequences) - 1
                tail_guard = max(1, overlap)
                if (
                    not finished
                    and 0 < scanned <= len(accumulated_text)
                    and accumulated_text[max(0, scanned - tail_guard) : scanned] == rd.stop_scan_tail
                ):
                    scan_from = max(0, scanned - overlap)
                matched = self._find_first_stop_string(accumulated_text[scan_from:], stop_sequences)
                if matched is not None:
                    stop_index, stop_reason = matched
                    visible_text = accumulated_text[: stop_index + scan_from + (len(stop_reason) if include_stop else 0)]
                    stop_triggered = True
                else:
                    rd.stop_scan_chars = len(accumulated_text)
                    rd.stop_scan_tail = accumulated_text[max(0, len(accumulated_text) - tail_guard) :]
                    if not finished and not include_stop:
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

        delta_fallback = fallback_delta if visible_text == accumulated_text else ""
        visible_delta = self._compute_snapshot_delta_text(visible_text, rd.decoder_visible_text or "", delta_fallback)
        return visible_text, visible_delta, stop_triggered, stop_reason

    @staticmethod
    def _stop_strings_ignore_reasoning(rd) -> bool:
        """Return whether stop-string matching is deferred until after reasoning classification."""
        sp, dp = rd.sampling_params, rd.delegating_parser
        return (
            sp is not None
            and bool(getattr(sp, "ignore_stop_strings_in_reasoning", False))
            and dp is not None
            and dp.reasoning_parser is not None
        )

    def _parse_with_stop_string_policy(
        self, rd, *, accumulated_text: str, delta_text: str, token_ids: list[int], finished: bool
    ) -> tuple[dict, str, str, bool, str | None]:
        """Run reasoning/tool parsers and stop-string trimming in raw or post-reasoning order."""
        if self._stop_strings_ignore_reasoning(rd):
            parsed = self._run_output_parsers(rd, accumulated_text, delta_text, token_ids, finished)
            visible_text, visible_delta, stop_hit, stop_reason = self._apply_stop_string_policy(
                rd,
                accumulated_text=parsed["accumulated_content"],
                fallback_delta=parsed["delta_content"] or "",
                finished=finished,
            )
            rd.decoder_visible_text = parsed["accumulated_content"] = visible_text
            parsed["delta_content"] = visible_delta
        else:
            visible_text, visible_delta, stop_hit, stop_reason = self._apply_stop_string_policy(
                rd, accumulated_text=accumulated_text, fallback_delta=delta_text, finished=finished
            )
            rd.decoder_visible_text = visible_text
            parsed = self._run_output_parsers(rd, visible_text, visible_delta, token_ids, finished or stop_hit)
        return parsed, visible_text, visible_delta, stop_hit, stop_reason

    def _run_output_parsers(
        self, rd, accumulated_text: str, delta_text: str, token_ids: list[int], finished: bool
    ) -> dict:
        """Drive the per-request :class:`DelegatingParser` for one streaming or terminal update."""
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
        if finished:
            result = dp.process_final(accumulated_text, token_ids)
            for index, call in enumerate(result.tool_calls or []):
                if tool_call_id := dp.streamed_tool_call_id(index):
                    call.id = tool_call_id
        else:
            result = dp.process_delta(
                accumulated_text, delta_text, token_ids, rd.parser_previous_text, rd.parser_previous_token_ids
            )
        rd.parser_previous_text = accumulated_text
        rd.parser_previous_token_ids = _PrefixView(token_ids, len(token_ids))
        return result.to_dict()

    @staticmethod
    def _resolve_public_finish_reason(outputs) -> str | None:
        """Reduce per-sample finish reasons by priority: ``abort > length > tool_calls > stop``."""
        if not outputs:
            return None
        reasons = {output.finish_reason for output in outputs}
        for priority in _FINISH_REASON_PRIORITY:
            if priority in reasons:
                return priority
        return outputs[0].finish_reason

    def _complete_sample_cleanup(self, request_id: str, rd, ro, parent_request_id: str, metrics_collector) -> None:
        """Report metrics completion, reset native detokenizer state, and drop active records."""
        if ro.finished and metrics_collector:
            metrics_collector.complete_request(
                parent_request_id, finish_reason=self._resolve_public_finish_reason(ro.outputs)
            )
        if rd.detokenizer_token_count > 0:
            try:
                self._detokenizer_client.reset(request_id)
            except Exception:
                logger.debug("Failed to reset detokenizer state for %s", request_id, exc_info=True)
        self._active_requests.pop(request_id, None)
        if ro.finished and parent_request_id != request_id:
            self._active_requests.pop(parent_request_id, None)

    def _finish_request_from_scheduler_signal(
        self, request_id: str, *, metrics_collector, now: float, notified_parents: set[str] | None = None
    ) -> str | None:
        """Close out a request ended by scheduler ``finished_requests`` without a terminal output."""
        if (rd := self._active_requests.get(request_id)) is None:
            return None
        if (slot := self._resolve_output_slot_locked(request_id)) is None:
            self._active_requests.pop(request_id, None)
            return None
        ro, sample_index = slot
        parent_request_id = rd.parent_request_id or request_id
        comp = ro.outputs[sample_index]
        self._materialize_completion(rd, comp)
        if comp.finish_reason is None:
            logger.warning(
                "Finishing request %s from scheduler finished_requests without a terminal EngineCoreOutput; "
                "defaulting finish_reason=abort.",
                request_id,
            )
            comp.finish_reason = "abort"
        if rd.start_time is not None:
            elapsed = max(0.0, now - float(rd.start_time))
            ro.processing_time = max(ro.processing_time, elapsed)
            ro.time_spent_generating = max(ro.time_spent_generating, elapsed)
        if sample_index == 0:
            ro.delta_text = ro.raw_delta_text = ""
            ro.delta_reasoning_content = ro.delta_tool_calls = None
        ro.finished = len(ro.outputs) == 1 or all(output.finish_reason is not None for output in ro.outputs)
        self._complete_sample_cleanup(request_id, rd, ro, parent_request_id, metrics_collector)
        ro.update_seq += 1
        if notified_parents is not None:
            notified_parents.add(parent_request_id)
        elif ev := self._request_events.get(parent_request_id):
            ev.set()
        if ro.finished:
            if (finish_events := getattr(self._registry, "finish_events", None)) is not None and (
                fev := finish_events.get(parent_request_id)
            ) is not None:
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
        """Decode due tokens and run stop-string policy + reasoning/tool parsers."""
        if not self._should_decode(rd, len(decodable_tokens), now, finished, active_count=active_count):
            return None, "", "", False, None

        planned = decode_results.pop((request_id, finished), None) if decode_results is not None else None
        if planned is not None:
            if planned.last_decoded_index != len(decodable_tokens):
                raise RuntimeError(
                    f"Planned detokenization for {request_id!r} decoded {planned.last_decoded_index} tokens, "
                    f"but the output stream has {len(decodable_tokens)}."
                )
            pipeline_result = planned
        else:
            req = self._build_decode_req(
                request_id, rd, decodable_tokens, finished=finished, token_offset=rd.detokenizer_token_count
            )
            pipeline_result = self._detokenizer_client.decode_batch([req])[0]

        rd.last_decoded_index = pipeline_result.last_decoded_index
        rd.detokenizer_token_count = len(decodable_tokens)
        if not finished:
            rd.last_decode_time = now

        raw_delta = pipeline_result.delta_text or ""
        raw_accumulated = (
            rd.detokenized_text + raw_delta
            if pipeline_result.accumulated_text is None
            else pipeline_result.accumulated_text
        )
        rd.detokenized_text = raw_accumulated
        parsed, _vis, _vis_delta, stop_hit, stop_reason = self._parse_with_stop_string_policy(
            rd, accumulated_text=raw_accumulated, delta_text=raw_delta, token_ids=decodable_tokens, finished=finished
        )
        return parsed, raw_accumulated, raw_delta, stop_hit, stop_reason

    @staticmethod
    def _append_token_logprobs(
        comp, new_tokens: list[int], new_logprobs: LogprobsLists | None, previous_count: int
    ) -> None:
        """Validate and append sampled-token logprob maps onto ``comp`` using a zero-copy prefix view."""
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

        maps, sampled_sum = [], 0.0
        for token, candidates, values in zip(
            new_tokens, new_logprobs.logprob_token_ids, new_logprobs.logprobs, strict=True
        ):
            if len(candidates) != len(values):
                raise ValueError("Engine log probability candidate ids and values have different lengths.")
            probabilities = {int(c): float(v) for c, v in zip(candidates, values, strict=True)}
            if token not in probabilities:
                raise ValueError(f"Engine log probabilities omit sampled token {token}.")
            maps.append(probabilities)
            sampled_sum += probabilities[token]
        existing = comp.logprobs
        backing = (
            existing.items if isinstance(existing, _PrefixView) and existing.covers_items() else list(existing or [])
        )
        backing.extend(maps)
        comp.logprobs = _PrefixView(backing, len(backing))
        comp.cumulative_logprob = (comp.cumulative_logprob or 0.0) + sampled_sum

    @staticmethod
    def _materialize_completion(rd, comp) -> None:
        """Convert streamed prefix views into concrete lists upon completion."""
        comp.token_ids = list(rd.generated_tokens)
        if isinstance(comp.logprobs, _PrefixView):
            comp.logprobs = list(comp.logprobs)

    def _append_decodable_tokens(self, rd, new_tokens: list[int]) -> list[int]:
        """Append EOS-filtered ``new_tokens`` to ``rd.decodable_tokens`` and return it."""
        decodable = rd.decodable_tokens
        decodable.extend(tok for tok in new_tokens if tok not in self._eos_set) if self._eos_set else decodable.extend(
            new_tokens
        )
        return decodable

    def _get_decodable_tokens_for_final(self, rd) -> list[int]:
        """Return the EOS-filtered decode stream for the terminal pass."""
        return rd.decodable_tokens if rd.decodable_tokens else self._filter_eos_tokens(rd.generated_tokens)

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
        """Write parser output into ``comp`` and (for sample 0) parent ``ro``."""
        text_changed = structured_changed = False
        comp.text, comp.raw_text = parsed["accumulated_content"], raw_accumulated
        if parsed["accumulated_reasoning"]:
            comp.reasoning_content = parsed["accumulated_reasoning"]
        if parsed["tool_calls"]:
            comp.tool_calls = parsed["tool_calls"]

        if sample_index == 0:
            prev_text = ro.accumulated_text
            ro.raw_accumulated_text, ro.raw_delta_text = raw_accumulated, raw_delta or ""
            ro.accumulated_text = parsed["accumulated_content"]
            effective_delta = compute_stream_delta_text(
                parsed["accumulated_content"], prev_text, parsed["delta_content"] or visible_delta
            )
            ro.delta_text = effective_delta or ""
            ro.delta_reasoning_content = parsed["delta_reasoning"]
            ro.reasoning_content = parsed["accumulated_reasoning"] or None
            if parsed["delta_tool_calls"]:
                if step_tool_deltas is not None:
                    step_tool_deltas.extend(parsed["delta_tool_calls"])
                if (history := getattr(ro, "tool_call_delta_history", None)) is not None:
                    history.extend(parsed["delta_tool_calls"])
                    if (overflow := len(history) - _MAX_TOOL_CALL_DELTA_HISTORY) > 0:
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
    def _set_elapsed_and_tps(ro, elapsed: float) -> None:
        """Update elapsed timing fields and ``tokens_per_second`` on ``ro``."""
        ro.processing_time = ro.time_spent_generating = elapsed
        if ro.first_token_time is not None and ro.num_generated_tokens > 0:
            gen_time = elapsed - ro.first_token_time
            ro.tokens_per_second = ro.num_generated_tokens / gen_time if gen_time > 0 else 0.0
        else:
            ro.tokens_per_second = 0.0

    @staticmethod
    def _update_metrics(rd, ro, now: float, num_generated: int) -> None:
        """Refresh streaming token counts, elapsed time, and TPS on ``ro``."""
        if num_generated >= rd.reported_generated_count:
            ro.num_generated_tokens += num_generated - rd.reported_generated_count
        rd.reported_generated_count = num_generated
        OutputPipeline._set_elapsed_and_tps(ro, now - rd.start_time)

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
        text_changed = structured_changed = False
        comp.finish_reason = (
            "stop"
            if (force_finished and not engine_output.finished)
            else (str(engine_output.finish_reason) if engine_output.finish_reason is not None else "finished")
        )
        ro.finished = len(ro.outputs) == 1 or all(o.finish_reason is not None for o in ro.outputs)

        parsed, raw_acc, raw_delta, stop_hit, stop_reason = self._decode_and_parse(
            request_id, rd, self._get_decodable_tokens_for_final(rd), now, True, decode_results, active_count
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
                comp, ro, sample_index, parsed, raw_acc, raw_delta, step_tool_deltas=step_tool_deltas
            )

        elapsed = now - rd.start_time
        self._set_elapsed_and_tps(ro, elapsed)
        num_prompt = len(rd.prompt_token_ids) if rd.prompt_token_ids else sum(len(s) for s in ro.prompt_token_ids)
        cache_m = _cache_usage_metrics(num_prompt, engine_output.num_cached_tokens, self._prefix_cache_page_size)
        ro.metrics = {
            "prompt_tokens": num_prompt,
            "generated_tokens": ro.num_generated_tokens,
            "total_tokens": num_prompt + ro.num_generated_tokens,
            "processing_time": elapsed,
            "first_token_time": ro.first_token_time,
            "tokens_per_second": ro.tokens_per_second,
            **cache_m,
        }
        if metrics_collector:
            metrics_collector.record_cache_read(parent_request_id, cache_m["cache_read"])
        self._complete_sample_cleanup(request_id, rd, ro, parent_request_id, metrics_collector)
        return text_changed, structured_changed

    def _process_engine_outputs(
        self, engine_outputs: dict[int, EngineCoreOutputs], weight_version: int | None = None
    ) -> None:
        """Process an output bundle under ``request_lock -> output_lock`` and wake consumers."""
        metrics_collector = get_metrics_collector()
        if engine_outputs:
            self._on_activity()

        stop_string_finishes: dict[str, str] = {}
        finished_parent_ids: list[str] = []
        notified_parents: set[str] = set()

        with self._request_lock, self._output_lock:
            batch_active = len(self._active_requests)
            decode_results = self._plan_decode_batch(engine_outputs, active_count=batch_active)
            for client_outputs in engine_outputs.values():
                now = float(client_outputs.timestamp or time.perf_counter())
                for eo in client_outputs.outputs:
                    rid = eo.request_id
                    if (rd := self._active_requests.get(rid)) is None:
                        continue
                    pid = rd.parent_request_id or rid
                    if (ro := self._request_outputs.get(pid)) is None:
                        continue
                    sidx, comp = rd.sample_index, ro.outputs[rd.sample_index]
                    text_changed = structured_changed = force_finished = False
                    step_tool_deltas: list | None = [] if sidx == 0 else None

                    if new_tokens := eo.new_token_ids:
                        if weight_version is not None:
                            ver = int(weight_version)
                            _record_weight_version(comp, len(rd.generated_tokens), ver)
                            if comp.oldest_kv_weight_version is None:
                                comp.oldest_kv_weight_version = ver
                        self._append_token_logprobs(comp, new_tokens, eo.new_logprobs, len(rd.generated_tokens))
                        rd.generated_tokens.extend(new_tokens)
                        num_gen = len(rd.generated_tokens)
                        comp.token_ids = _PrefixView(rd.generated_tokens, num_gen)
                        if rd.first_token_time is None and num_gen > 0:
                            rd.first_token_time = now - rd.start_time
                        if rd.first_token_time is not None:
                            if ro.first_token_time is None:
                                ro.first_token_time = rd.first_token_time
                                if metrics_collector:
                                    metrics_collector.record_first_token(pid)
                            else:
                                ro.first_token_time = min(ro.first_token_time, rd.first_token_time)
                        if metrics_collector:
                            metrics_collector.add_generated_tokens(pid, len(new_tokens))

                        decodable = self._append_decodable_tokens(rd, new_tokens)
                        parsed, raw_acc, raw_delta, force_finished, stop_reason = self._decode_and_parse(
                            rid, rd, decodable, now, False, decode_results, batch_active
                        )
                        if force_finished and stop_reason:
                            stop_string_finishes[rid] = stop_reason
                        if parsed is not None:
                            text_changed, structured_changed = self._update_outputs(
                                comp, ro, sidx, parsed, raw_acc, raw_delta, step_tool_deltas=step_tool_deltas
                            )
                        self._update_metrics(rd, ro, now, num_gen)

                    if eo.finished or force_finished:
                        tc, sc = self._finalize_request(
                            rid,
                            rd,
                            ro,
                            comp,
                            sidx,
                            pid,
                            eo,
                            force_finished,
                            stop_string_finishes,
                            metrics_collector,
                            now,
                            decode_results,
                            step_tool_deltas,
                            batch_active,
                        )
                        text_changed, structured_changed = text_changed or tc, structured_changed or sc
                    if step_tool_deltas:
                        ro.delta_tool_calls, structured_changed = list(step_tool_deltas), True

                    ro.update_seq += 1
                    if ro.finished:
                        finished_parent_ids.append(pid)
                    if text_changed or structured_changed or eo.finished or force_finished:
                        notified_parents.add(pid)

                for fin_rid in client_outputs.finished_requests or ():
                    if (
                        fin_pid := self._finish_request_from_scheduler_signal(
                            fin_rid, metrics_collector=metrics_collector, now=now, notified_parents=notified_parents
                        )
                    ) is not None:
                        finished_parent_ids.append(fin_pid)

        if stop_string_finishes:
            self._on_stop_strings(stop_string_finishes)
        if notified_parents:
            if hasattr(self._registry, "notify_requests_many"):
                self._registry.notify_requests_many(notified_parents)
            else:
                for pid in notified_parents:
                    if ev := self._request_events.get(pid):
                        ev.set()
        if finished_parent_ids and hasattr(self._registry, "mark_finished_many"):
            self._registry.mark_finished_many(finished_parent_ids)
        if hasattr(self._registry, "notify_output_change"):
            self._registry.notify_output_change()
        else:
            self._output_event.set()
