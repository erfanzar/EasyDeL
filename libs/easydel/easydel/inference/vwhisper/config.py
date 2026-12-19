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

"""Configuration and deterministic JIT cache-key canonicalization for vWhisper."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import re
import typing as tp
from collections.abc import Mapping

import numpy as np
from eformer.pytree import auto_pytree

from easydel.utils.compiling_utils import get_safe_hash_int

if tp.TYPE_CHECKING:
    from transformers import GenerationConfig
else:
    GenerationConfig = tp.Any

_HEX_ADDR_RE = re.compile(r"\s+at\s+0x[0-9a-fA-F]+")


def _canonicalize_cache_value(value: tp.Any, _seen: frozenset[int] | None = None) -> tp.Any:
    """Return a deterministic, memory-address-free representation for JIT cache keys."""
    if value is None:
        return None
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int | float | str | bytes):
        return (type(value).__qualname__, value)
    if isinstance(value, type):
        return ("type", value.__module__, value.__qualname__)

    cls = type(value)
    obj_id = id(value)
    seen = frozenset() if _seen is None else _seen
    if obj_id in seen:
        return ("cycle", cls.__module__, cls.__qualname__)
    next_seen = seen | {obj_id}

    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, str(value.dtype), hashlib.sha256(value.tobytes()).hexdigest())
    if hasattr(value, "shape") and hasattr(value, "dtype") and cls.__module__.startswith("jax"):
        if hasattr(value, "aval") and not hasattr(value, "addressable_data"):
            return ("jax_tracer", tuple(value.shape), str(value.dtype))
        try:
            arr = np.asarray(value)
            return ("jax_array", arr.shape, str(arr.dtype), hashlib.sha256(arr.tobytes()).hexdigest())
        except Exception:
            return ("jax_value", tuple(value.shape), str(value.dtype))
    if isinstance(value, functools.partial):
        return (
            "partial",
            _canonicalize_cache_value(value.func, next_seen),
            _canonicalize_cache_value(value.args, next_seen),
            tuple((k, _canonicalize_cache_value(v, next_seen)) for k, v in sorted((value.keywords or {}).items())),
        )
    if inspect.ismethod(value):
        return (
            "method",
            value.__func__.__module__,
            value.__func__.__qualname__,
            _canonicalize_cache_value(value.__self__, next_seen),
        )
    if inspect.isfunction(value):
        closure_vals: list[tp.Any] = []
        for cell in value.__closure__ or ():
            try:
                closure_vals.append(_canonicalize_cache_value(cell.cell_contents, next_seen))
            except ValueError:
                closure_vals.append(("empty_cell",))
        return ("function", value.__module__, value.__qualname__, value.__code__.co_firstlineno, tuple(closure_vals))
    if isinstance(value, Mapping):
        items = sorted(
            (
                (_canonicalize_cache_value(k, next_seen), _canonicalize_cache_value(v, next_seen))
                for k, v in value.items()
            ),
            key=repr,
        )
        return (cls.__module__, cls.__qualname__, tuple(items))
    if isinstance(value, list | tuple):
        return (cls.__module__, cls.__qualname__, tuple(_canonicalize_cache_value(i, next_seen) for i in value))
    if isinstance(value, set | frozenset):
        return (
            cls.__module__,
            cls.__qualname__,
            tuple(sorted((_canonicalize_cache_value(i, next_seen) for i in value), key=repr)),
        )

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            dict_repr = to_dict()
        except TypeError:
            dict_repr = None
        if isinstance(dict_repr, Mapping):
            return ("to_dict", cls.__module__, cls.__qualname__, _canonicalize_cache_value(dict_repr, next_seen))
    if dataclasses.is_dataclass(value):
        return (
            "dataclass",
            cls.__module__,
            cls.__qualname__,
            tuple(
                (f.name, _canonicalize_cache_value(getattr(value, f.name), next_seen)) for f in dataclasses.fields(value)
            ),
        )

    attrs: dict[str, tp.Any] = {}
    has_state = hasattr(value, "__dict__")
    if has_state:
        attrs.update(vars(value))
    for base in cls.__mro__:
        slots = base.__dict__.get("__slots__", ())
        for slot in (slots,) if isinstance(slots, str) else slots:
            if slot not in {"__dict__", "__weakref__"}:
                has_state = True
                if hasattr(value, slot):
                    attrs[slot] = getattr(value, slot)
    if has_state:
        return (
            "object",
            cls.__module__,
            cls.__qualname__,
            tuple((k, _canonicalize_cache_value(v, next_seen)) for k, v in sorted(attrs.items())),
        )
    if cls.__repr__ is not object.__repr__:
        return ("repr", cls.__module__, cls.__qualname__, _HEX_ADDR_RE.sub("", repr(value)))
    return ("object", cls.__module__, cls.__qualname__)


@auto_pytree
class vWhisperInferenceConfig:
    """Configuration controlling vWhisper batching, generation, language, and JIT caching."""

    batch_size: int | None = 1
    max_length: int | None = None
    generation_config: GenerationConfig | None = None
    logits_processor: tp.Any = None
    return_timestamps: bool | None = None
    task: str | None = None
    language: str | None = None
    is_multilingual: bool | None = None

    def cache_key(self) -> tuple[tp.Any, ...]:
        """Build a canonical, memory-address-free key for static-arg JIT caching."""
        return (
            ("batch_size", _canonicalize_cache_value(1 if self.batch_size is None else self.batch_size)),
            ("max_length", _canonicalize_cache_value(self.max_length)),
            ("generation_config", _canonicalize_cache_value(self.generation_config)),
            ("logits_processor", _canonicalize_cache_value(self.logits_processor)),
            ("return_timestamps", _canonicalize_cache_value(bool(self.return_timestamps))),
            ("task", _canonicalize_cache_value(self.task)),
            ("language", _canonicalize_cache_value(self.language)),
            ("is_multilingual", _canonicalize_cache_value(self.is_multilingual)),
        )

    def get_generation_kwargs(self) -> dict[str, tp.Any]:
        """Return optional generation keyword arguments configured on this object."""
        kwargs: dict[str, tp.Any] = {}
        if self.max_length is not None:
            kwargs["max_length"] = self.max_length
        if self.logits_processor is not None:
            kwargs["logits_processor"] = self.logits_processor
        return kwargs

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, vWhisperInferenceConfig):
            return NotImplemented
        return self.cache_key() == other.cache_key()

    def __hash__(self) -> int:
        return get_safe_hash_int(repr(self.cache_key()))
