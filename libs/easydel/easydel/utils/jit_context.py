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

"""Utilities for propagating immutable compile-time context payloads into JAX JIT keys."""

from __future__ import annotations

import contextlib
import contextvars
import typing as tp
from collections.abc import Iterator, Mapping

import jax
from jax._src.lib import xla_client

config_ext = xla_client._xla.config


class CompilationContext(tp.NamedTuple):
    """Immutable compile-time context payload captured into JAX JIT cache keys."""

    name: str
    phase: str | None = None
    metadata: Mapping[str, tp.Any] | None = None
    flags: frozenset[str] = frozenset()


ContextPayload = tp.TypeVar("ContextPayload", bound=tuple)

_context_var: contextvars.ContextVar[ContextPayload | None] = contextvars.ContextVar("easydeL_jit_context", default=None)
_context_generation: contextvars.ContextVar[int] = contextvars.ContextVar("easydeL_jit_context_generation", default=0)

_JAX_USER_CONTEXT: tp.Any = None
try:
    _JAX_USER_CONTEXT = jax.make_user_context(default_value=None)  # pyright: ignore[reportConstantRedefinition]
except AttributeError:  # pragma: no cover - older JAX fallback
    pass

_JIT_CONTEXT_STATE: tp.Any = getattr(_JAX_USER_CONTEXT, "_obj", None) if _JAX_USER_CONTEXT is not None else None
if _JIT_CONTEXT_STATE is None:
    _JIT_CONTEXT_STATE = config_ext.Config("easydeL_jit_context_state", None, include_in_jit_key=True)  # pyright: ignore[reportConstantRedefinition]


def _get_state_value() -> ContextPayload | None:
    value = _context_var.get()
    return None if value is None else tp.cast(ContextPayload, value)


@contextlib.contextmanager
def jit_context(context: ContextPayload | None) -> Iterator[ContextPayload | None]:
    """Bind an immutable tuple/``NamedTuple`` payload into the active JAX JIT cache key."""
    if context is not None and not isinstance(context, tuple):
        raise TypeError("jit_context expects a NamedTuple (or tuple) payload.")

    token = _context_var.set(context)
    prev_generation = _context_generation.get()
    prev_state = _JIT_CONTEXT_STATE.swap_local(context) if _JIT_CONTEXT_STATE else None
    try:
        yield context
    finally:
        if prev_generation == _context_generation.get():
            _context_var.reset(token)
            if _JIT_CONTEXT_STATE:
                _JIT_CONTEXT_STATE.set_local(prev_state)
        else:
            _context_var.set(None)
            if _JIT_CONTEXT_STATE:
                _JIT_CONTEXT_STATE.set_local(config_ext.unset)


def get_jit_context(expected_type: type[ContextPayload] | None = None) -> ContextPayload:
    """Return the active JIT context payload, raising if absent or mismatched in type."""
    context = _get_state_value()
    if context is None:
        raise RuntimeError("JIT context is not available. Use `jit_context(...)` before tracing.")
    if expected_type is not None and not isinstance(context, expected_type):
        raise TypeError(f"Active JIT context is {type(context)!r}, expected {expected_type!r}")
    return context


def peek_jit_context(default: ContextPayload | None = None) -> ContextPayload | None:
    """Return the active JIT context payload if present, otherwise ``default``."""
    context = _get_state_value()
    return context if context is not None else default


def clear_jit_context() -> None:
    """Clear any active context in the current execution context and bump generation."""
    _context_var.set(None)
    _context_generation.set(_context_generation.get() + 1)
    if _JIT_CONTEXT_STATE:
        _JIT_CONTEXT_STATE.set_local(config_ext.unset)


def is_jit_context_available() -> bool:
    """Return whether a JIT context payload is currently active."""
    return _get_state_value() is not None


__all__ = (
    "CompilationContext",
    "clear_jit_context",
    "get_jit_context",
    "is_jit_context_available",
    "jit_context",
    "peek_jit_context",
)
