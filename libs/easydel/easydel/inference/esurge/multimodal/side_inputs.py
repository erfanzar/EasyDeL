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

"""Model-declared per-token side inputs (lightweight host module, no JAX imports)."""

from __future__ import annotations

import typing as tp

import numpy as np

from easydel.infra.side_inputs import SideInputProvider, SideInputSpec, SideInputWindow

TOKEN_TYPES = "token_types"
_TOKEN_TYPES_SPEC = SideInputSpec((), np.int32, -1)
TOKENS_TO_END = "tokens_to_end"
_TOKENS_TO_END_SPEC = SideInputSpec((), np.int32, 2**30)


def _declared_specs(model: tp.Any) -> dict[str, SideInputSpec]:
    hook = getattr(type(model), "esurge_side_input_specs", None)
    return dict(hook(model) or {}) if hook is not None else {}


def model_side_input_specs(model: tp.Any) -> dict[str, SideInputSpec]:
    """Return every side input ``model`` requires (declared + implicit token_types / tokens_to_end)."""
    specs = _declared_specs(model)
    if model_needs_token_types(model):
        specs.setdefault(TOKEN_TYPES, _TOKEN_TYPES_SPEC)
    if model_needs_tokens_to_end(model):
        specs.setdefault(TOKENS_TO_END, _TOKENS_TO_END_SPEC)
    return specs


def model_has_side_inputs(model: tp.Any) -> bool:
    return bool(model_side_input_specs(model))


class _WindowedSideInputWrapper:
    """Base wrapper appending one per-window int32 side input to an optional inner provider."""

    _NAME: str
    _SPEC: SideInputSpec

    def __init__(self, inner: SideInputProvider | None = None) -> None:
        self.inner = inner

    def _fill_window(self, arr: np.ndarray, off: int, window: SideInputWindow, start: int, end: int) -> None:
        raise NotImplementedError

    def build(self, windows: tp.Sequence[SideInputWindow], num_tokens: int) -> dict[str, np.ndarray]:
        out = {} if self.inner is None else dict(self.inner.build(windows, num_tokens))
        arr = np.full((int(num_tokens),), self._SPEC.fill, dtype=self._SPEC.dtype)
        off = 0
        for window in windows:
            start, end = int(window.start), int(window.end)
            if end <= start:
                continue
            self._fill_window(arr, off, window, start, end)
            off += end - start
        out[self._NAME] = arr
        return out


class TokenTypesSideInputProvider(_WindowedSideInputWrapper):
    """Appends ``token_types [num_tokens]`` (``-1`` past each prompt and in padding)."""

    _NAME = TOKEN_TYPES
    _SPEC = _TOKEN_TYPES_SPEC

    def _fill_window(self, arr: np.ndarray, off: int, window: SideInputWindow, start: int, end: int) -> None:
        types = window.token_types
        if types is not None and start < types.shape[0]:
            hi = min(end, int(types.shape[0]))
            arr[off : off + hi - start] = types[start:hi]


class TokensToEndSideInputProvider(_WindowedSideInputWrapper):
    """Appends ``tokens_to_end [num_tokens]`` (``-1`` when window length is unknown)."""

    _NAME = TOKENS_TO_END
    _SPEC = _TOKENS_TO_END_SPEC

    def _fill_window(self, arr: np.ndarray, off: int, window: SideInputWindow, start: int, end: int) -> None:
        known = int(window.num_tokens)
        arr[off : off + end - start] = -1 if known < 0 else known - 1 - np.arange(start, end, dtype=np.int64)


def build_side_input_provider(model: tp.Any, tokenizer_state: tp.Any = None) -> SideInputProvider:
    """Build the composed ``SideInputProvider`` covering all ``model_side_input_specs``."""
    inner = None
    if _declared_specs(model):
        hook = getattr(type(model), "esurge_side_input_provider", None)
        if hook is None:
            raise RuntimeError("The model declares eSurge side inputs but no `esurge_side_input_provider` hook.")
        inner = hook(model, tokenizer_state)
    if model_needs_token_types(model):
        inner = TokenTypesSideInputProvider(inner)
    if model_needs_tokens_to_end(model):
        inner = TokensToEndSideInputProvider(inner)
    if inner is None:
        raise RuntimeError("The model takes no eSurge side inputs.")
    return inner


def empty_side_inputs(model: tp.Any, num_tokens: int) -> dict[str, np.ndarray] | None:
    """Return padded placeholder arrays for every declared side input, or ``None``."""
    specs = model_side_input_specs(model)
    if not specs:
        return None
    return {
        name: np.full((int(num_tokens), *spec.per_token_shape), spec.fill, dtype=spec.dtype)
        for name, spec in specs.items()
    }


def model_needs_token_types(model: tp.Any) -> bool:
    return bool(getattr(model, "esurge_requires_token_types", False))


def model_needs_tokens_to_end(model: tp.Any) -> bool:
    return bool(getattr(model, "esurge_requires_tokens_to_end", False))


def prefill_embeds_dtype(model: tp.Any) -> tp.Any:
    """Host dtype for ``prefill_embeds``: float32 for token-type VLMs, float16 otherwise."""
    return np.float32 if model_needs_token_types(model) else np.float16


__all__ = [
    "TOKENS_TO_END",
    "TOKEN_TYPES",
    "SideInputProvider",
    "SideInputSpec",
    "SideInputWindow",
    "TokenTypesSideInputProvider",
    "TokensToEndSideInputProvider",
    "build_side_input_provider",
    "empty_side_inputs",
    "model_has_side_inputs",
    "model_needs_token_types",
    "model_needs_tokens_to_end",
    "model_side_input_specs",
    "prefill_embeds_dtype",
]
