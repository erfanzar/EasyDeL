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

"""Weight-safe ``jax.jit`` wrapper (:func:`module_jit`) and lowered-constant guard."""

from __future__ import annotations

import math
import re
import typing as tp

import jax
import spectrax as spx

__all__ = ["assert_no_large_constants", "max_constant_elements", "module_jit"]

ModuleGetter = tp.Callable[[], tp.Any]


def module_jit(
    fn: tp.Callable[..., tp.Any],
    module_getters: ModuleGetter | tp.Sequence[ModuleGetter],
    *,
    static_argnames: tp.Sequence[str] = (),
) -> tp.Callable[..., tp.Any]:
    """Wrap ``fn`` in ``jax.jit`` threading module weights as ``spx.State`` inputs instead of constants."""
    getters: list[ModuleGetter] = [module_getters] if callable(module_getters) else list(module_getters)
    static_argnames = tuple(static_argnames)
    graphdefs_cell: list[tuple[spx.GraphDef, ...] | None] = [None]
    jit_cache: dict[tuple[tuple[str, tp.Any], ...], tp.Callable] = {}

    def _graphdefs() -> tuple[spx.GraphDef, ...]:
        if graphdefs_cell[0] is None:
            graphdefs_cell[0] = tuple(spx.export(getter())[0] for getter in getters)
        return graphdefs_cell[0]

    def _jit_for(static_items: tuple[tuple[str, tp.Any], ...]) -> tp.Callable:
        if (cached := jit_cache.get(static_items)) is not None:
            return cached
        graphdefs = _graphdefs()
        static_kwargs = dict(static_items)

        @jax.jit
        def _inner(states: tuple[spx.State, ...], *args: tp.Any) -> tp.Any:
            bound = tuple(spx.bind(gd, st) for gd, st in zip(graphdefs, states, strict=True))
            return fn(*bound, *args, **static_kwargs)

        jit_cache[static_items] = _inner
        return _inner

    def _split_static(kwargs: dict[str, tp.Any]) -> tuple[tuple[str, tp.Any], ...]:
        leftover = [k for k in kwargs if k not in static_argnames]
        if leftover:
            raise TypeError(f"module_jit call got unexpected keyword argument(s): {', '.join(sorted(leftover))}.")
        return tuple((name, kwargs[name]) for name in static_argnames if name in kwargs)

    def _states() -> tuple[spx.State, ...]:
        return tuple(spx.export(getter())[1] for getter in getters)

    def run(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        return _jit_for(_split_static(kwargs))(_states(), *args)

    def lower(*args: tp.Any, **kwargs: tp.Any):
        """Lower the inner jit with current weights threaded as a ``State`` tuple."""
        return _jit_for(_split_static(kwargs)).lower(_states(), *args)

    run.lower = lower  # type: ignore[attr-defined]
    return run


def max_constant_elements(mlir_text: str) -> int:
    """Return the element count of the largest dense constant tensor in lowered MLIR text."""
    worst = 0
    for line in mlir_text.splitlines():
        if "constant" not in line:
            continue
        for shape in re.findall(r"tensor<([0-9x]+)x[a-z]", line):
            worst = max(worst, math.prod(int(dim) for dim in shape.split("x") if dim))
    return worst


def assert_no_large_constants(lowered: tp.Any, *, max_elements: int = 10_000) -> int:
    """Assert that a lowered MLIR program embeds no dense constant with ``>= max_elements`` elements."""
    mlir_text = lowered if isinstance(lowered, str) else lowered.as_text()
    worst = max_constant_elements(mlir_text)
    if worst >= max_elements:
        raise AssertionError(
            f"lowered program embeds a {worst}-element dense constant "
            f"(>= {max_elements}); model weights were captured as constants "
            f"instead of threaded as a State input."
        )
    return worst
