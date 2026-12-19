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

"""Request admission, context budgeting, and ``n>1`` fan-out for eSurge."""

from __future__ import annotations

import copy
import hashlib
import threading
import time
import typing
import uuid
from collections.abc import Sequence
from typing import Any

import jax

from easydel.inference.parsing import DelegatingParser
from easydel.inference.sampling_params import SamplingParams
from easydel.inference.tools.tool_calling_mixin import build_tool_parser_or_none

from ..logger import logger
from ..metrics import get_metrics_collector
from ..request import AdmissionRecord
from ..utils import truncate_tokens
from .chat_templating import merge_stop_sequences, normalize_stop_sequences
from .registry import RequestRecord, RequestRegistry


def compute_admission_key(prompt_token_ids: Sequence[int], sampling_params: Any, n: int, *, salt: str = "") -> str:
    """Return a SHA-256 content digest identifying a logical admission across ranks."""
    parts = [repr(tuple(int(tok) for tok in prompt_token_ids)), repr(int(n or 1)), str(salt)]
    if sampling_params is not None:
        state = {k: v for k, v in vars(sampling_params).items() if not k.startswith("_")}
        parts.append(repr(sorted((str(k), repr(v)) for k, v in state.items())))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _derive_child_seed(base_seed: int, sample_idx: int) -> int:
    """Derive a distinct, deterministic int64 child seed for ``n > 1`` parallel sampling."""
    if sample_idx == 0:
        return int(base_seed)
    digest = hashlib.blake2b(f"{int(base_seed)}:{int(sample_idx)}".encode(), digest_size=8).digest()
    derived = int.from_bytes(digest, "little") & ((1 << 63) - 1)
    return (derived + 1) & ((1 << 63) - 1) if derived == int(base_seed) else derived


class _ToolAdjustProxy:
    """Adapter exposing ``tools``/``tool_choice`` from a chat request while routing mutations to ``SamplingParams``."""

    def __init__(self, sampling_params: SamplingParams, tool_request: Any | None) -> None:
        object.__setattr__(self, "_sampling_params", sampling_params)
        object.__setattr__(self, "_tool_request", tool_request)

    @property
    def tools(self) -> Any:
        return getattr(self._tool_request, "tools", None)

    @property
    def tool_choice(self) -> Any:
        return getattr(self._tool_request, "tool_choice", None)

    def __getattr__(self, name: str) -> Any:
        for obj in (object.__getattribute__(self, "_sampling_params"), object.__getattribute__(self, "_tool_request")):
            if obj is not None and hasattr(obj, name):
                return getattr(obj, name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_sampling_params"), name, value)


def _apply_tool_parser_adjust_request(
    tool_parser: Any | None, sampling_params: SamplingParams, tool_request: Any | None
) -> None:
    """Invoke ``tool_parser.adjust_request(...)`` so special tool delimiters are preserved."""
    if tool_parser is None or not hasattr(tool_parser, "adjust_request"):
        return
    try:
        tool_parser.adjust_request(_ToolAdjustProxy(sampling_params, tool_request))
    except Exception:
        logger.debug("Failed to apply tool parser adjust_request hook", exc_info=True)


def clone_sampling_params(sampling_params: SamplingParams) -> SamplingParams:
    """Return a deep copy of ``sampling_params``, falling back to the original on error."""
    try:
        return copy.deepcopy(sampling_params)
    except Exception:
        logger.exception("Failed to clone sampling params; using original instance")
        return sampling_params


def _get_requested_new(sp) -> int | None:
    """Read ``max_tokens`` or ``max_new_tokens`` from ``sp``, returning ``None`` if unset."""
    for attr in ("max_tokens", "max_new_tokens"):
        if (val := getattr(sp, attr, None)) is not None:
            return int(val)
    return None


def _set_requested_new(sp, n: int) -> None:
    """Write ``int(n)`` to ``max_tokens`` and/or ``max_new_tokens`` when present on ``sp``."""
    for attr in ("max_tokens", "max_new_tokens"):
        if hasattr(sp, attr):
            setattr(sp, attr, int(n))


def check_image_spans_fit(spans: Sequence[tuple[int, int]], max_tokens: int, request_id: str) -> None:
    """Reject requests whose image span exceeds the per-step ``max_tokens`` budget."""
    for start, stop in spans:
        if stop - start > int(max_tokens):
            raise ValueError(
                f"Request {request_id} holds an image span of {stop - start} tokens (positions {start}..{stop}) "
                f"which exceeds max_num_batched_tokens={int(max_tokens)}; an image span must be prefilled in one "
                "step. Raise max_num_batched_tokens or send a smaller image."
            )


def expand_request_images(
    request: AdmissionRecord, image_expander: Any | None, *, max_num_scheduled_tokens: int, max_model_len: int
) -> None:
    """Expand image placeholders into spans/patches and validate per-step and context limits."""
    if image_expander is None:
        raise ValueError(
            f"Request {request.request_id} carries images but the served model does not declare image support."
        )
    expanded = image_expander.expand(request.prompt_token_ids, request.images)
    check_image_spans_fit(expanded.spans, max_num_scheduled_tokens, request.request_id)
    if len(expanded.token_ids) >= max_model_len:
        raise ValueError(
            f"Request {request.request_id}: image-expanded prompt has {len(expanded.token_ids)} tokens, "
            f"which does not fit max_model_len={max_model_len}."
        )
    request.set_expanded_prompt(expanded.token_ids, expanded.token_types, expanded.spans, expanded.features)


class RequestAdmission:
    """Admission component turning prompts into scheduler-ready :class:`AdmissionRecord` batches."""

    def __init__(
        self,
        *,
        registry: RequestRegistry,
        scheduler_submit: typing.Callable[[list[AdmissionRecord]], None],
        tokenizer_client,
        tokenizer,
        context_config,
        reserve_tokens: int,
        max_model_len: int,
        tool_parser_class,
        reasoning_parser_class,
        sampling_params_callback: typing.Callable[[], typing.Callable | None],
        generation_config_dict: dict | None,
        primary_eos_token_id: int | None,
        eos_token_ids: Sequence[int],
        extra_stops: Sequence[str],
        ignore_stop_strings_in_reasoning: bool,
        on_activity: typing.Callable[[], None],
        info: typing.Callable[..., None],
        callback_engine: Any = None,
        model_name: str | None = None,
    ) -> None:
        self._registry, self._scheduler_submit, self._tokenizer_client = registry, scheduler_submit, tokenizer_client
        self.tokenizer, self.context_config = tokenizer, context_config
        self.reserve_tokens, self._max_model_len = int(reserve_tokens), int(max_model_len)
        self._tool_parser_class, self._reasoning_parser_class = tool_parser_class, reasoning_parser_class
        self._sampling_params_callback = sampling_params_callback
        self._generation_config_dict, self._primary_eos_token_id = generation_config_dict, primary_eos_token_id
        self._eos_ids, self.extra_stops = list(eos_token_ids), list(extra_stops)
        self._ignore_stop_strings_in_reasoning = bool(ignore_stop_strings_in_reasoning)
        self._on_activity, self._info, self._callback_engine, self._model_name = (
            on_activity,
            info,
            callback_engine,
            model_name,
        )
        self._request_lock, self._output_lock = registry.request_lock, registry.output_lock
        self._active_requests, self._request_events, self._request_outputs = (
            registry.records,
            registry.events,
            registry.outputs,
        )
        self._request_counter, self._counter_lock = 0, threading.Lock()

    def close(self) -> None:
        """Break engine callback references so closed engines do not retain reference cycles."""
        self._callback_engine = self._scheduler_submit = self._sampling_params_callback = None
        self._on_activity = self._info = None

    def _next_counter(self) -> int:
        with self._counter_lock:
            self._request_counter = (self._request_counter + 1) % (1 << 32)
            return self._request_counter

    def generate_request_id(self) -> str:
        """Allocate a fresh request id (deterministic across ranks when ``jax.process_count() > 1``)."""
        counter = self._next_counter()
        return f"req-{counter:010d}" if jax.process_count() > 1 else f"req-{uuid.uuid4().hex}-{counter}"

    def next_arrival_stamp(self) -> float:
        """Advance the admission counter and return it as a float arrival timestamp."""
        return float(self._next_counter())

    def _apply_extra_stops_to_sampling_params(self, sampling_params: SamplingParams) -> SamplingParams:
        """Splice engine-level ``extra_stops`` into ``sampling_params.stop`` in place."""
        if not normalize_stop_sequences(self.extra_stops):
            return sampling_params
        sampling_params.stop = merge_stop_sequences(getattr(sampling_params, "stop", None), self.extra_stops)
        return sampling_params

    def _apply_generation_config_to_sampling_params(self, sampling_params: SamplingParams) -> SamplingParams:
        """Merge model ``generation_config`` EOS ids into ``sampling_params.stop_token_ids``."""
        if not self._generation_config_dict and self._primary_eos_token_id is None:
            return sampling_params
        try:
            sampling_params.update_with_generation_config(
                self._generation_config_dict or {}, model_eos_token_id=self._primary_eos_token_id
            )
        except Exception:
            logger.debug("Failed to merge generation_config EOS token IDs into sampling params", exc_info=True)
        return sampling_params

    _clone_sampling_params = staticmethod(clone_sampling_params)

    def prepare_sampling_params_for_request(
        self, template: SamplingParams, *, request_id: str, prompt: str
    ) -> SamplingParams:
        """Clone ``template``, run any sampling-params callback, and apply engine stop/EOS defaults."""
        params = self._clone_sampling_params(template)
        if (callback := self._sampling_params_callback()) is not None:
            metadata = {"request_id": request_id, "prompt": prompt, "engine": self._callback_engine}
            try:
                if (result := callback(params, metadata)) is not None:
                    params = result
            except Exception:
                logger.exception("Sampling params callback failed; falling back to unmodified parameters")
        if getattr(params, "ignore_stop_strings_in_reasoning", None) is None:
            params.ignore_stop_strings_in_reasoning = self._ignore_stop_strings_in_reasoning
        return self._apply_generation_config_to_sampling_params(self._apply_extra_stops_to_sampling_params(params))

    def _prepare_prompt_segments(self, prompt: typing.Any) -> list[str]:
        """Convert a prompt string or list into a list of string segments."""
        if isinstance(prompt, list):
            return [seg if isinstance(seg, str) else str(seg) for seg in prompt]
        return [prompt if isinstance(prompt, str) else str(prompt)]

    def _tokenize_prompt_segments(self, prompt: typing.Any) -> list[list[int]]:
        """Tokenize each prompt segment individually without special tokens."""
        token_segments: list[list[int]] = []
        for segment in self._prepare_prompt_segments(prompt):
            try:
                ids = self.tokenizer(segment, add_special_tokens=False, return_attention_mask=False).get("input_ids", [])
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
            except Exception:
                ids = []
            token_segments.append([int(tok) for tok in ids])
        return token_segments

    def _configure_reasoning_parser_for_prompt(
        self, reasoning_parser: Any | None, prompt_text: str, prompt_token_ids: Sequence[int]
    ) -> None:
        if reasoning_parser is None:
            return
        try:
            reasoning_parser.configure_prompt_context(prompt_text=prompt_text, prompt_token_ids=prompt_token_ids)
        except Exception:
            logger.debug("Failed to configure reasoning parser prompt context", exc_info=True)

    def rollback_request(self, request_id: str, child_request_ids: Sequence[str] = ()) -> None:
        """Roll back registry and metrics entries for a request whose admission failed."""
        self._registry.rollback(request_id, child_request_ids)
        if (metrics_collector := get_metrics_collector()) is None:
            return
        if hasattr(metrics_collector, "cancel_request"):
            metrics_collector.cancel_request(request_id)
        elif hasattr(metrics_collector, "request_metrics"):
            if (lock := getattr(metrics_collector, "_lock", None)) is not None:
                with lock:
                    metrics_collector.request_metrics.pop(request_id, None)
            else:
                metrics_collector.request_metrics.pop(request_id, None)

    def _build_parsers_for_sample(
        self,
        *,
        sample_request_id: str,
        sampling_params: SamplingParams,
        prompt_text: str,
        prompt_token_ids: Sequence[int],
        tool_parser_request: Any | None,
    ) -> DelegatingParser:
        """Instantiate per-sample reasoning/tool parsers and run each ``adjust_request`` hook once."""
        rp = self._reasoning_parser_class(self.tokenizer) if self._reasoning_parser_class else None
        if rp is not None:
            rp.adjust_request(sampling_params)
        self._configure_reasoning_parser_for_prompt(rp, prompt_text, prompt_token_ids)
        tp = build_tool_parser_or_none(self._tool_parser_class, self.tokenizer, context=f"request {sample_request_id}")
        _apply_tool_parser_adjust_request(tp, sampling_params, tool_parser_request)
        return DelegatingParser(reasoning_parser=rp, tool_parser=tp, tool_request=tool_parser_request)

    def _fit_context_budget(
        self, token_ids: list[int], sampling_params: SamplingParams, request_id: str
    ) -> tuple[list[int], int, int, bool, int]:
        """Apply prompt truncation and ``max_new_tokens`` capping to fit ``max_model_len``."""
        max_model_len, reserve, cfg = int(self._max_model_len), self.reserve_tokens, self.context_config
        requested_new_raw = _get_requested_new(sampling_params)
        auto_infer = requested_new_raw is None
        requested_new = 0 if auto_infer else int(requested_new_raw)
        original_requested_new = -1 if auto_infer else requested_new
        truncated, tokens_dropped = False, 0

        def _truncate_to(budget: int) -> int:
            nonlocal token_ids, truncated, tokens_dropped
            token_ids, dropped = truncate_tokens(token_ids, budget, cfg.truncate_mode)
            truncated = truncated or dropped > 0
            tokens_dropped += dropped
            return dropped

        def _cap_new(value: int) -> None:
            nonlocal requested_new
            requested_new = value
            _set_requested_new(sampling_params, requested_new)

        max_prompt_budget = max(0, max_model_len - reserve)
        if len(token_ids) > max_prompt_budget:
            if not cfg.auto_truncate_prompt and cfg.strict_context:
                raise ValueError(
                    f"Prompt too long: length={len(token_ids)} > budget={max_prompt_budget} "
                    f"(model_max={max_model_len}, reserve={reserve})."
                )
            dropped = _truncate_to(max_prompt_budget)
            logger.warn(
                f"Truncated prompt by {dropped} tokens to fit model budget "
                f"(mode={cfg.truncate_mode}, new_len={len(token_ids)}, budget={max_prompt_budget})."
            )

        if auto_infer:
            _cap_new(max(0, max_model_len - len(token_ids) - reserve))
            logger.debug(
                "Auto-inferred max_tokens=%s for request %s (prompt_len=%s, reserve=%s, model_max=%s).",
                requested_new,
                request_id,
                len(token_ids),
                reserve,
                max_model_len,
            )

        allowed_keep = max(0, max_model_len - len(token_ids) - reserve)
        if requested_new > allowed_keep:
            if cfg.prefer_preserve_prompt or not cfg.auto_truncate_prompt:
                if cfg.auto_cap_new_tokens:
                    logger.warn(
                        f"Capping max_new_tokens from {requested_new} to {allowed_keep} "
                        f"to preserve prompt (prompt_len={len(token_ids)}, reserve={reserve}, model_max={max_model_len})."
                    )
                else:
                    if cfg.strict_context:
                        raise ValueError(
                            f"Requested max_new_tokens={requested_new} exceeds allowed={allowed_keep} "
                            f"for prompt_len={len(token_ids)}."
                        )
                    logger.warn(
                        f"auto_cap_new_tokens disabled but strict_context=False; capping new tokens to {allowed_keep}."
                    )
                _cap_new(allowed_keep)
            else:
                target_prompt_budget = max(0, max_model_len - requested_new - reserve)
                if target_prompt_budget == 0 and requested_new > 0:
                    if cfg.auto_cap_new_tokens:
                        logger.warn(
                            f"Requested max_new_tokens={requested_new} leaves no room for prompt; "
                            f"capping to {allowed_keep} to preserve prompt."
                        )
                    elif cfg.strict_context:
                        raise ValueError("Requested output too large; would require dropping entire prompt.")
                    _cap_new(allowed_keep)
                elif len(token_ids) > target_prompt_budget:
                    dropped = _truncate_to(target_prompt_budget)
                    self._info(
                        f"Truncated prompt by {dropped} tokens (mode={cfg.truncate_mode}) "
                        f"to honor requested max_new_tokens={requested_new}. "
                        f"New prompt_len={len(token_ids)}, target_prompt_budget={target_prompt_budget}."
                    )

        allowed_final = max(0, max_model_len - len(token_ids) - reserve)
        if requested_new > allowed_final:
            if cfg.strict_context and not cfg.auto_cap_new_tokens:
                raise ValueError(
                    f"After adjustments, requested_new={requested_new} still exceeds allowed={allowed_final}."
                )
            logger.warn(
                f"Final cap: max_new_tokens {requested_new} -> {allowed_final} "
                f"(prompt_len={len(token_ids)}, reserve={reserve}, model_max={max_model_len})."
            )
            _cap_new(allowed_final)

        if requested_new < 1:
            if len(token_ids) + reserve >= max_model_len:
                if not cfg.auto_truncate_prompt or max_model_len - reserve < 2:
                    raise ValueError(
                        f"Prompt leaves no room for a new token: prompt_len={len(token_ids)}, "
                        f"max_model_len={max_model_len}, reserve={reserve}."
                    )
                _truncate_to(max_model_len - reserve - 1)
            _cap_new(1)

        return token_ids, original_requested_new, requested_new, truncated, tokens_dropped

    def _resolve_eos_and_stops(self, sampling_params: SamplingParams) -> int | None:
        """Resolve primary EOS id and merge non-ignored EOS ids into ``sampling_params.stop_token_ids``."""
        eos_ids = [int(tid) for tid in (self._eos_ids or []) if tid is not None]
        if not eos_ids:
            raw_eos = getattr(self.tokenizer, "eos_token_id", None)
            eos_ids = [int(tid) for tid in (raw_eos if isinstance(raw_eos, list) else [raw_eos]) if tid is not None]
        primary_eos = eos_ids[0] if eos_ids else self._primary_eos_token_id
        if eos_ids and not sampling_params.ignore_eos:
            all_stop_ids = getattr(sampling_params, "_all_stop_token_ids", None)
            if all_stop_ids is None:
                all_stop_ids = set(sampling_params.stop_token_ids or [])
                sampling_params._all_stop_token_ids = all_stop_ids
            for eos_id in eos_ids:
                if eos_id not in all_stop_ids:
                    sampling_params.stop_token_ids.append(eos_id)
                    all_stop_ids.add(eos_id)
        return primary_eos

    def add_request(
        self,
        request_id: str,
        prompt: str,
        sampling_params: SamplingParams,
        prompt_token_ids: list[int] | None = None,
        tool_parser_request: Any | None = None,
        defer_scheduler_enqueue: bool = False,
        pixel_values: Any | None = None,
        image_grid_thw: Any | None = None,
        pixel_values_videos: Any | None = None,
        video_grid_thw: Any | None = None,
        mm_features: list | None = None,
        *,
        track_tool_call_delta_history: bool = True,
        defer_detokenize_until_finish: bool = False,
    ) -> list[AdmissionRecord] | None:
        """Tokenize, budget, register, and enqueue a request (or return records if deferred)."""
        from ..esurge_engine import CompletionOutput, RequestOutput

        self._on_activity()
        max_model_len = int(self._max_model_len)
        token_ids_source = (
            prompt_token_ids if prompt_token_ids is not None else self._tokenizer_client.tokenize(request_id, prompt)
        )
        token_ids, original_requested_new, requested_new, truncated, tokens_dropped = self._fit_context_budget(
            list(token_ids_source), sampling_params, request_id
        )
        prompt_len = len(token_ids)

        prompt_for_engine = prompt
        if truncated and self.context_config.decode_truncated_prompt:
            try:
                prompt_for_engine = self.tokenizer.decode(token_ids, skip_special_tokens=False)
            except Exception:
                prompt_for_engine = prompt
                logger.warn("Failed to decode truncated prompt; keeping original prompt text.")

        start_ts = time.perf_counter()
        prompt_token_segments = [list(token_ids)]
        if isinstance(prompt_for_engine, (list, tuple)):
            segments = self._tokenize_prompt_segments(prompt_for_engine)
            if [tok for seg in segments for tok in seg] == token_ids:
                prompt_token_segments = segments

        n_samples = getattr(sampling_params, "n", 1) or 1
        primary_eos_token_id = self._resolve_eos_and_stops(sampling_params)
        output = RequestOutput(
            request_id=request_id,
            prompt=prompt_for_engine,
            prompt_token_ids=prompt_token_segments,
            outputs=[CompletionOutput(index=i, text="", token_ids=[]) for i in range(n_samples)],
            tool_call_delta_history=[] if track_tool_call_delta_history else None,
        )

        base_seed = getattr(sampling_params, "seed", None)
        base_template_sp = self._clone_sampling_params(sampling_params) if n_samples > 1 else sampling_params
        common_record_kw = dict(
            prompt=prompt_for_engine,
            prompt_token_ids=token_ids,
            start_time=start_ts,
            last_decode_time=start_ts,
            truncated=truncated,
            tokens_dropped=tokens_dropped,
            requested_new_tokens_original=original_requested_new,
            requested_new_tokens_final=requested_new,
            reserve_tokens=self.reserve_tokens,
            max_model_len=max_model_len,
            defer_detokenize_until_finish=bool(defer_detokenize_until_finish),
        )

        created_child_ids: list[str] = []
        metrics_started = False
        try:
            parent_record = RequestRecord(sampling_params=sampling_params, **common_record_kw)
            self._registry.register(request_id, parent_record, output)
            if metrics_collector := get_metrics_collector():
                metrics_collector.start_request(request_id, prompt_len, model_name=self._model_name)
                metrics_started = True

            scheduler_requests: list[AdmissionRecord] = []
            for sample_idx in range(n_samples):
                if n_samples == 1:
                    child_request_id, parent_id, child_sp = request_id, None, sampling_params
                else:
                    child_request_id, parent_id = f"{request_id}-{sample_idx}", request_id
                    created_child_ids.append(child_request_id)
                    child_sp = self._clone_sampling_params(base_template_sp)
                    if base_seed is not None:
                        child_sp.seed = _derive_child_seed(int(base_seed), sample_idx)

                sample_parser = self._build_parsers_for_sample(
                    sample_request_id=child_request_id,
                    sampling_params=child_sp,
                    prompt_text=prompt_for_engine,
                    prompt_token_ids=token_ids,
                    tool_parser_request=tool_parser_request,
                )
                if sample_idx == 0:
                    parent_record.sampling_params, parent_record.delegating_parser = child_sp, sample_parser
                if n_samples > 1:
                    with self._request_lock:
                        self._request_events[child_request_id] = self._request_events[request_id]
                        self._active_requests[child_request_id] = RequestRecord(
                            sampling_params=child_sp,
                            delegating_parser=sample_parser,
                            sample_index=sample_idx,
                            parent_request_id=request_id,
                            **common_record_kw,
                        )

                arrival = self.next_arrival_stamp() if jax.process_count() > 1 else None
                sibling_mm = [copy.copy(f) for f in mm_features] if (mm_features and n_samples > 1) else mm_features
                scheduler_requests.append(
                    AdmissionRecord(
                        request_id=child_request_id,
                        prompt_token_ids=token_ids,
                        sampling_params=child_sp,
                        eos_token_id=primary_eos_token_id,
                        parent_request_id=parent_id,
                        sample_index=sample_idx,
                        arrival_time=arrival,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                        pixel_values_videos=pixel_values_videos,
                        video_grid_thw=video_grid_thw,
                        mm_features=sibling_mm,
                    )
                )

            if defer_scheduler_enqueue:
                return scheduler_requests
            self._scheduler_submit(scheduler_requests)
        except BaseException:
            if metrics_started:
                self.rollback_request(request_id, created_child_ids)
            else:
                self._registry.rollback(request_id, created_child_ids)
            raise

        self._info(
            f"Queued request {request_id}: prompt_len={prompt_len}, max_tokens={requested_new}, n={n_samples}, "
            f"reserve={self.reserve_tokens}, model_max={max_model_len}, dropped={tokens_dropped}"
        )
        return None
