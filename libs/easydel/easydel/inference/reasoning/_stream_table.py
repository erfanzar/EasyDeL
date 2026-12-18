# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared stream-state table, delta normalization, and parser auto-detection helpers."""

from __future__ import annotations

import dataclasses
import threading
import typing as tp
from collections import OrderedDict
from collections.abc import Mapping, Sequence

from easydel.utils._parser_utils import model_type_matches as _model_type_matches

from ..openai_api_modules import DeltaMessage
from .abstract_reasoning import shared_vocab

_LOCK_INIT = threading.Lock()


@dataclasses.dataclass
class StreamParserState:
    """Per-stream isolated parser bookkeeping."""

    parser: tp.Any
    emitted: bool = False


def get_instance_lock(owner: object, lock_attr: str) -> threading.Lock:
    """Lazily initialize and return a per-instance lock stored at *lock_attr*."""
    if (lock := getattr(owner, lock_attr, None)) is None:
        with _LOCK_INIT:
            if (lock := getattr(owner, lock_attr, None)) is None:
                lock = threading.Lock()
                setattr(owner, lock_attr, lock)
    return lock


def evict_idle_streams(
    streams: OrderedDict,
    *,
    keep: tp.Hashable,
    soft_cap: int,
    hard_factor: int,
    on_soft_overflow: tp.Callable[[int], None] | None = None,
    on_hard_overflow: tp.Callable[[int], None] | None = None,
) -> None:
    """Evict oldest idle (non-emitted) streams first, then LRU entries past the hard cap."""
    excess = len(streams) - soft_cap
    for key in list(streams):
        if excess <= 0:
            return
        if key != keep and not streams[key].emitted:
            del streams[key]
            excess -= 1
    if excess <= 0:
        return
    hard_cap = hard_factor * soft_cap
    if len(streams) <= hard_cap:
        if on_soft_overflow is not None:
            on_soft_overflow(soft_cap)
        return
    if on_hard_overflow is not None:
        on_hard_overflow(hard_cap)
    for key in list(streams):
        if len(streams) <= hard_cap:
            return
        if key != keep:
            del streams[key]


def get_or_create_stream_state(
    owner: object,
    *,
    streams_attr: str,
    lock_attr: str,
    key: tp.Hashable,
    restart: bool,
    factory: tp.Callable[[], tp.Any],
    soft_cap: int,
    hard_factor: int,
    state_cls: type[tp.Any] = StreamParserState,
    allow_none_parser: bool = False,
    on_soft_overflow: tp.Callable[[int], None] | None = None,
    on_hard_overflow: tp.Callable[[int], None] | None = None,
) -> tp.Any:
    """Look up or allocate an isolated stream state under the owner's lock."""
    with get_instance_lock(owner, lock_attr):
        streams = getattr(owner, streams_attr, None)
        if not isinstance(streams, OrderedDict):
            streams = OrderedDict()
            setattr(owner, streams_attr, streams)
        state = None if restart else streams.get(key)
        if state is None:
            parser = factory()
            if parser is None and not allow_none_parser:
                return None
            state = state_cls(parser=parser)
            streams[key] = state
            streams.move_to_end(key)
            if len(streams) > soft_cap:
                evict_idle_streams(
                    streams,
                    keep=key,
                    soft_cap=soft_cap,
                    hard_factor=hard_factor,
                    on_soft_overflow=on_soft_overflow,
                    on_hard_overflow=on_hard_overflow,
                )
        else:
            streams.move_to_end(key)
        return state


def pop_stream_state(owner: object, *, streams_attr: str, lock_attr: str, key: tp.Hashable) -> None:
    """Remove *key* from the owner's stream table if present."""
    with get_instance_lock(owner, lock_attr):
        if isinstance(streams := getattr(owner, streams_attr, None), OrderedDict):
            streams.pop(key, None)


def has_stream_state(owner: object, *, streams_attr: str, lock_attr: str, key: tp.Hashable) -> bool:
    """Return ``True`` if *key* currently exists in the owner's stream table."""
    with get_instance_lock(owner, lock_attr):
        streams = getattr(owner, streams_attr, None)
        return isinstance(streams, OrderedDict) and key in streams


def normalize_delta_message(delta: tp.Any, delta_text: str, *, str_field: str = "content") -> DeltaMessage | None:
    """Coerce a parser's streaming return value into a :class:`DeltaMessage` or ``None``."""
    if delta is None or isinstance(delta, DeltaMessage):
        return delta
    if isinstance(delta, str):
        return DeltaMessage(**{str_field: delta})
    payload = (
        delta
        if isinstance(delta, dict)
        else (delta.model_dump(exclude_unset=True, exclude_none=True) if hasattr(delta, "model_dump") else None)
    )
    if isinstance(payload, dict):
        try:
            return DeltaMessage(**payload)
        except Exception:
            pass
    return DeltaMessage(content=delta_text)


def trailing_prefix_len_any(text: str, markers: Sequence[str], start: int = 0) -> int:
    """Return length of the longest proper prefix of any marker at the end of ``text[start:]``."""
    avail = len(text) - start
    if avail <= 0:
        return 0
    best = 0
    for marker in markers:
        if not isinstance(marker, str) or len(marker) < 2:
            continue
        for size in range(min(avail, len(marker) - 1), best, -1):
            if text.endswith(marker[:size]):
                best = size
                break
    return best


def expand_model_map(groups: Sequence[tuple[Sequence[str], tp.Any]]) -> dict[str, tp.Any]:
    """Expand ``((prefixes, parser_name), ...)`` pairs into a flat prefix mapping."""
    return {prefix: name for prefixes, name in groups for prefix in prefixes}


def detect_registered_parser(
    *,
    parser_name: str | None,
    model_type: str | None,
    tokenizer: tp.Any | None,
    registry: Mapping[str, tp.Any],
    model_type_map: Mapping[str, tp.Any],
    template_hints: Sequence[tuple[str, tp.Any]],
    vocab_hints: Sequence[tuple[str, tp.Any]],
    default: tp.Any,
) -> tp.Any:
    """Resolve a parser name from explicit name, model_type prefix, chat template, or vocab."""
    if parser_name is not None and parser_name in registry:
        return parser_name
    if model_type is not None:
        mt = model_type.lower()
        for prefix in sorted(model_type_map, key=len, reverse=True):
            if _model_type_matches(mt, prefix):
                return model_type_map[prefix]
    if tokenizer is not None:
        template = getattr(tokenizer, "chat_template", None) or ""
        if isinstance(template, str):
            for hint, name in template_hints:
                if hint in template:
                    return name
        if isinstance(vocab := shared_vocab(tokenizer), dict):
            for token, name in vocab_hints:
                if token in vocab:
                    return name
    return default
