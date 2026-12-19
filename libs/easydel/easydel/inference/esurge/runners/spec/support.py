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

"""Shared model-agnostic speculative-decoding helpers for the eSurge runner."""

from __future__ import annotations

import typing
from dataclasses import dataclass

import jax.numpy as jnp
from jaxtyping import Array


@dataclass
class SpecDecodeStats:
    """Per-generation statistics for speculative decoding."""

    num_target_forwards: int = 0
    num_draft_steps: int = 0
    num_drafts_generated: int = 0
    num_drafts_accepted: int = 0
    wallclock_s: float = 0.0
    tokens_generated: int = 0

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposed drafts accepted by the target."""
        return 0.0 if self.num_drafts_generated == 0 else self.num_drafts_accepted / self.num_drafts_generated

    @property
    def tokens_per_second(self) -> float:
        """End-to-end decoding throughput."""
        return 0.0 if self.wallclock_s == 0 else self.tokens_generated / self.wallclock_s

    @property
    def speedup_vs_baseline(self) -> float:
        """Tokens emitted per target forward pass (1.0 equals baseline)."""
        return 0.0 if self.num_target_forwards == 0 else self.tokens_generated / self.num_target_forwards

    @property
    def mean_accepted_per_step(self) -> float:
        """Average accepted drafts per speculative step."""
        return 0.0 if self.num_draft_steps == 0 else self.num_drafts_accepted / self.num_draft_steps


def default_assistant_layer_mapping(
    num_assistant_layers: int,
    num_target_layers: int,
    *,
    assistant_layer_types: typing.Sequence[str] | None = None,
    target_layer_types: typing.Sequence[str] | None = None,
    num_kv_shared_layers: int = 0,
) -> list[int]:
    """Map each assistant layer index to the target donor layer providing its K/V.

    Args:
        num_assistant_layers: Assistant drafter layer count.
        num_target_layers: Target model decoder layer count.
        assistant_layer_types: Optional per-assistant-layer attention types.
        target_layer_types: Optional per-target-layer attention types.
        num_kv_shared_layers: Trailing target layers that reuse donor K/V.

    Returns:
        List of length ``num_assistant_layers`` of target layer indices.
    """
    if num_target_layers < num_assistant_layers:
        heuristic = [num_target_layers - 1] * num_assistant_layers
    else:
        base = num_target_layers - num_assistant_layers
        heuristic = [base + i for i in range(num_assistant_layers)]
    if not assistant_layer_types or not target_layer_types:
        return heuristic

    target_types = list(target_layer_types)[: int(num_target_layers)]
    num_kv_shared = max(0, int(num_kv_shared_layers or 0))
    first_kv_shared = len(target_types) - num_kv_shared if num_kv_shared > 0 else len(target_types)
    last_of_type = {layer_type: idx for idx, layer_type in enumerate(target_types[: max(0, first_kv_shared)])}
    return [
        int(last_of_type.get(str(layer_type), heuristic[i]))
        for i, layer_type in enumerate(list(assistant_layer_types)[:num_assistant_layers])
    ] + heuristic[len(assistant_layer_types) :]


def gather_paged_kv(
    key_pages: Array,
    value_pages: Array,
    page_table_cpu: typing.Any,
    *,
    batch_index: int,
    kv_len: int | None,
    page_size: int,
) -> tuple[Array, Array]:
    """Gather one request's contiguous ``(K, V)`` from paged storage."""
    page_size = max(1, int(page_size))
    num_cols = int(page_table_cpu.shape[1])
    gather_len = num_cols * page_size if kv_len is None else int(kv_len)
    pages_needed = min(num_cols, max(1, (gather_len + page_size - 1) // page_size))
    gather_len = min(gather_len, pages_needed * page_size)
    page_ids = jnp.asarray(page_table_cpu[int(batch_index), :pages_needed], dtype=jnp.int32)
    token_offsets = jnp.arange(gather_len, dtype=jnp.int32)
    page_indices = page_ids[token_offsets // page_size]
    offsets = token_offsets % page_size
    return key_pages[page_indices, offsets][None, ...], value_pages[page_indices, offsets][None, ...]


def build_target_kv_pairs(
    target_cache: typing.Any,
    layer_mapping: list[int],
    *,
    page_tables: typing.Sequence[typing.Any] | None = None,
    layer_to_group: dict[int, int] | None = None,
    batch_index: int = 0,
    kv_len: int | None = None,
    page_size: int = 1,
) -> list[tuple[Array, Array] | None]:
    """Extract per-assistant-layer ``(K, V)`` pairs from a dense or paged target cache.

    Args:
        target_cache: Target KV cache exposing a ``views`` sequence.
        layer_mapping: Target layer index per assistant layer.
        page_tables: Optional per-group eSurge page tables for paged views.
        layer_to_group: Optional target-layer to page-table-group map.
        batch_index: Request row to extract.
        kv_len: Optional token prefix length to gather.
        page_size: Fallback page size when view metadata omits it.

    Returns:
        List of ``(K, V)`` tuples (or ``None`` for layers without K/V).

    Raises:
        ValueError: If ``target_cache`` does not expose ``views``.
    """
    views = getattr(target_cache, "views", None)
    if views is None:
        raise ValueError(
            "target_cache must expose a 'views' sequence of per-layer "
            f"cache views with .key/.value (got {type(target_cache).__name__})"
        )
    row = int(batch_index)
    pairs: list[tuple[Array, Array] | None] = []
    for tgt_idx in layer_mapping:
        if tgt_idx < 0 or tgt_idx >= len(views):
            pairs.append(None)
            continue
        view = getattr(views[tgt_idx], "transformer", views[tgt_idx])
        k, v = getattr(view, "key", None), getattr(view, "value", None)
        if k is not None and v is not None:
            sl = slice(None) if kv_len is None else slice(None, int(kv_len))
            pairs.append((k[row : row + 1, sl], v[row : row + 1, sl]))
            continue
        key_pages, value_pages = getattr(view, "key_pages", None), getattr(view, "value_pages", None)
        if key_pages is None or value_pages is None or page_tables is None:
            pairs.append(None)
            continue
        group_idx = (
            layer_to_group.get(int(tgt_idx)) if layer_to_group is not None else (0 if len(page_tables) == 1 else None)
        )
        if group_idx is None or not (0 <= group_idx < len(page_tables)):
            pairs.append(None)
            continue
        page_table = page_tables[group_idx]
        page_table_cpu = page_table.get_cpu_tensor() if hasattr(page_table, "get_cpu_tensor") else page_table
        if int(page_table_cpu.shape[1]) == 0:
            pairs.append(None)
            continue
        view_page_size = int(getattr(getattr(view, "metadata", None), "page_size", page_size) or page_size)
        pairs.append(
            gather_paged_kv(
                key_pages, value_pages, page_table_cpu, batch_index=row, kv_len=kv_len, page_size=view_page_size
            )
        )
    return pairs


__all__ = (
    "SpecDecodeStats",
    "build_target_kv_pairs",
    "default_assistant_layer_mapping",
    "gather_paged_kv",
)
