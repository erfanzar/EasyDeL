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

"""Replay-free rollback of speculative verify windows on compressed-window caches (DeepSeek-V4 / V4.1)."""

from __future__ import annotations

import functools
import typing as tp

import jax
from jax import numpy as jnp
from jaxtyping import Array

from .cache import CompressedWindowCache, CompressedWindowCacheView
from .shared import SharedCompressedWindowCache, SharedCompressedWindowCacheView

_StreamSpec = tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]

_SHARED_SPEC: _StreamSpec = (
    (("compressor_kv_state", "compressor_trace_kv"), ("compressor_score_state", "compressor_trace_score")),
    (),
)
_V4_SPEC: _StreamSpec = (
    (
        ("compressor_buffer_kv", "compressor_trace_kv"),
        ("compressor_buffer_gate", "compressor_trace_gate"),
        ("indexer_buffer_kv", "indexer_trace_kv"),
        ("indexer_buffer_gate", "indexer_trace_gate"),
    ),
    (
        ("compressor_overlap_kv", "compressor_trace_overlap_kv"),
        ("compressor_overlap_gate", "compressor_trace_overlap_gate"),
        ("indexer_overlap_kv", "indexer_trace_overlap_kv"),
        ("indexer_overlap_gate", "indexer_trace_overlap_gate"),
    ),
)


def _view_spec(view: tp.Any) -> _StreamSpec | None:
    if isinstance(view, SharedCompressedWindowCacheView):
        return _SHARED_SPEC
    if isinstance(view, CompressedWindowCacheView):
        return _V4_SPEC
    return None


def speculative_commit_limit(cache: tp.Any) -> int:
    """Return longest per-row verify window rollback limit, or 0 if unsupported or untraced."""
    if not isinstance(cache, CompressedWindowCache | SharedCompressedWindowCache):
        return 0
    limit: int | None = None
    for view in cache.views:
        if view is None:
            continue
        spec = _view_spec(view)
        if spec is None:
            return 0
        lengths = [] if view.window_kv is None else [int(view.window_kv.shape[1])]
        for state, trace in (*spec[0], *spec[1]):
            if getattr(view, state) is None:
                continue
            traced = getattr(view, trace)
            if traced is None:
                return 0
            lengths.append(int(traced.shape[1]))
        for length in lengths:
            limit = length if limit is None else min(limit, length)
    return 0 if limit is None else limit


def _commit_view(
    live: dict[str, Array | None], pre: dict[str, Array | None], committed: Array, spec: _StreamSpec
) -> dict[str, Array]:
    streams, overlaps = spec
    start = pre["cache_position"].astype(jnp.int32)
    count = live["cache_position"].astype(jnp.int32) - start
    committed = jnp.clip(committed.astype(jnp.int32), 0, jnp.maximum(count, 0))
    rollback = committed < count
    frontier = start + committed
    rows = jnp.arange(start.shape[0])
    out = {"cache_position": jnp.where(rollback, frontier, live["cache_position"]).astype(live["cache_position"].dtype)}
    if (ring := live["window_kv"]) is not None:
        width = ring.shape[1]
        dist = (jnp.arange(width, dtype=jnp.int32)[None, :] - frontier[:, None]) % width
        restore = (rollback[:, None] & (dist < (count - committed)[:, None])).reshape(
            start.shape[0], width, *([1] * (ring.ndim - 2))
        )
        out["window_kv"] = jnp.where(restore, pre["window_kv"], ring)
    keep = rollback[:, None, None]
    for state, trace in streams:
        if live[state] is None:
            continue
        ratio, length = live[state].shape[1], live[trace].shape[1]
        member = (frontier // ratio * ratio)[:, None] + jnp.arange(ratio, dtype=jnp.int32)[None, :]
        member = jnp.where(member < frontier[:, None], member, member - ratio)
        traced = jnp.take_along_axis(live[trace], jnp.mod(member, length)[..., None], axis=1).astype(live[state].dtype)
        out[state] = jnp.where(keep, jnp.where((member >= start[:, None])[..., None], traced, pre[state]), live[state])
    for state, trace in overlaps:
        if live[state] is None:
            continue
        rate, windows = live[state].shape[1], live[trace].shape[1]
        n_closed = frontier // rate
        last = n_closed - 1
        from_trace = ((last >= 0) & (n_closed * rate - 1 >= start))[:, None, None]
        traced = live[trace][rows, jnp.mod(last, windows)].astype(live[state].dtype)
        out[state] = jnp.where(keep, jnp.where(from_trace, traced, pre[state]), live[state])
    return out


def _commit_impl(live_states, pre_states, committed, specs):
    return [
        None if spec is None else _commit_view(live, pre, committed, spec)
        for live, pre, spec in zip(live_states, pre_states, specs, strict=True)
    ]


_commit_compiled = jax.jit(_commit_impl, static_argnums=(3,))


@functools.lru_cache(maxsize=32)
def _commit_pinned(specs: tuple, flat_shardings: tuple, treedef: tp.Any) -> tp.Callable:
    del specs
    out = jax.tree_util.tree_unflatten(treedef, list(flat_shardings))
    return jax.jit(_commit_impl, static_argnums=(3,), out_shardings=out)


def _output_names(view: tp.Any, spec: _StreamSpec) -> list[str]:
    names = ["cache_position"]
    if view.window_kv is not None:
        names.append("window_kv")
    names.extend(state for state, _ in (*spec[0], *spec[1]) if getattr(view, state) is not None)
    return names


def _fields(view: tp.Any, spec: _StreamSpec, *, with_traces: bool) -> dict[str, Array | None]:
    names = ["window_kv", "cache_position"]
    for state, trace in (*spec[0], *spec[1]):
        names.append(state)
        if with_traces:
            names.append(trace)
    return {name: getattr(view, name) for name in names}


def commit_speculative_window(live: tp.Any, pre: tp.Any, committed: tp.Any) -> tp.Any:
    """Roll back a verified speculative window to its accepted prefix without replaying the model."""
    active, specs, live_states, pre_states, out_shardings = [], [], [], [], []
    for index, (lv, pv) in enumerate(zip(live.views, pre.views, strict=True)):
        if lv is None:
            continue
        spec = _view_spec(lv)
        if spec is None:
            raise TypeError(f"commit_speculative_window does not support {type(lv).__name__}")
        for state, trace in (*spec[0], *spec[1]):
            if getattr(lv, state) is not None and getattr(lv, trace) is None:
                raise ValueError(f"commit_speculative_window needs spec_trace_len > 0 ({trace} is missing).")
        active.append(index)
        specs.append(spec)
        live_states.append(_fields(lv, spec, with_traces=True))
        pre_states.append(_fields(pv, spec, with_traces=False))
        out_shardings.append({name: getattr(getattr(lv, name), "sharding", None) for name in _output_names(lv, spec)})
    specs_key = tuple(specs)
    flat, treedef = jax.tree_util.tree_flatten(out_shardings, is_leaf=lambda x: x is None)
    fn = (
        _commit_pinned(specs_key, tuple(flat), treedef)
        if (flat and all(s is not None for s in flat))
        else _commit_compiled
    )
    new_states = fn(live_states, pre_states, jnp.asarray(committed, dtype=jnp.int32), specs_key)
    views = list(live.views)
    for index, new in zip(active, new_states, strict=True):
        lv = views[index]
        replaced = {
            name: val
            if (sharding := getattr(getattr(lv, name), "sharding", None)) is None or val.sharding == sharding
            else jax.device_put(val, sharding)
            for name, val in new.items()
        }
        views[index] = lv.replace(**replaced)
    return type(live)(views=views)


__all__ = ("commit_speculative_window", "speculative_commit_limit")
