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

"""Packed-stream grid scatter/gather helpers for per-slot compressed-window serving."""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp
from jaxtyping import Array, Bool, Int

__all__ = (
    "PACKED_PREFILL_BLOCK",
    "PackedSlotMeta",
    "build_packed_slot_meta",
    "grid_to_tokens",
    "occupied_columns",
    "packed_block_size",
    "packed_row_of_token",
    "run_column_blocks",
    "tokens_to_grid",
)

PACKED_PREFILL_BLOCK = 64
_Carry = tp.TypeVar("_Carry")


def packed_block_size(
    total_tokens: int,
    num_slots: int,
    window: int,
    preferred: int = PACKED_PREFILL_BLOCK,
    *,
    cap_by_slot_share: bool = False,
) -> int:
    """Static columns per loop step: ``1`` for pure-decode buckets, else ``min(preferred, total, window)``."""
    if total_tokens <= num_slots:
        return 1
    block = min(int(preferred), int(total_tokens), int(window))
    if cap_by_slot_share:
        block = min(block, -(-int(total_tokens) // max(1, int(num_slots))))
    return max(1, block)


def tokens_to_grid(
    values: Array,
    slot_of_token: Int[Array, " tokens"],
    col_of_token: Int[Array, " tokens"],
    num_slots: int,
    width: int,
) -> Array:
    """Scatter per-token values ``[T, ...]`` into a zero ``[num_slots, width, ...]`` grid (padding tokens dropped)."""
    return (
        jnp.zeros((num_slots, width, *values.shape[1:]), dtype=values.dtype)
        .at[slot_of_token, col_of_token]
        .set(values, mode="drop")
    )


def occupied_columns(valid_grid: Bool[Array, "slots width"]) -> Array:
    """Number of leading grid columns carrying at least one real token (int32 scalar)."""
    col = jnp.arange(valid_grid.shape[1], dtype=jnp.int32)
    return jnp.max(jnp.where(jnp.any(valid_grid, axis=0), col + 1, 0))


def run_column_blocks(
    step: tp.Callable[[Array, _Carry], _Carry], init: _Carry, *, num_used: Array, block: int
) -> _Carry:
    """``while_loop`` invoking ``step(start_column, carry)`` for ``start = 0, block, ... < num_used``."""
    return jax.lax.while_loop(
        lambda state: state[0] * block < num_used,
        lambda state: (state[0] + 1, step(state[0] * block, state[1])),
        (jnp.int32(0), init),
    )[1]


def grid_to_tokens(
    columns: Array, slot_of_token: Int[Array, " tokens"], col_of_token: Int[Array, " tokens"], num_slots: int
) -> Array:
    """Gather a column-major ``[width, num_slots, ...]`` result back into packed token order ``[T, ...]``."""
    return columns[col_of_token, jnp.minimum(slot_of_token, num_slots - 1)]


def packed_row_of_token(
    query_start_loc: Array, token_index: Int[Array, " tokens"], *, max_row: int | Array | None = None
) -> Int[Array, " tokens"]:
    """Request row of each packed token: ``clip(searchsorted(qsl, t, 'right') - 1, 0, max_row)``."""
    qsl = query_start_loc.astype(jnp.int32).reshape(-1)
    upper = qsl.shape[0] - 2 if max_row is None else max_row
    return jnp.clip(jnp.searchsorted(qsl, token_index, side="right").astype(jnp.int32) - 1, 0, upper)


class PackedSlotMeta(tp.NamedTuple):
    """Token-to-slot grid scatter/gather mapping for eSurge packed multi-request serving."""

    slot_of_token: Array
    col_of_token: Array
    valid_grid: Array
    positions_grid: Array


def build_packed_slot_meta(
    query_start_loc: Array,
    num_seqs: Array,
    recurrent_state_indices: Array | None,
    position_ids: Array,
    num_slots: int,
) -> PackedSlotMeta:
    """Derive the packed token-to-slot grid mapping from ragged serving metadata."""
    qsl = query_start_loc.astype(jnp.int32).reshape(-1)
    num_rows, total_tokens = qsl.shape[0] - 1, position_ids.shape[-1]
    token_idx = jnp.arange(total_tokens, dtype=jnp.int32)
    row_of_token = packed_row_of_token(qsl, token_idx)
    live_rows = jnp.clip(num_seqs.reshape(-1)[0].astype(jnp.int32), 0, num_rows)
    valid_token = token_idx < jnp.take(qsl, live_rows)
    slots_by_row = (
        jnp.arange(num_rows, dtype=jnp.int32)
        if recurrent_state_indices is None
        else recurrent_state_indices.astype(jnp.int32).reshape(-1)[:num_rows]
    )
    slot_of_token = jnp.where(valid_token, jnp.take(slots_by_row, row_of_token, mode="clip"), num_slots)
    col_of_token = token_idx - jnp.take(qsl, row_of_token)
    return PackedSlotMeta(
        slot_of_token=slot_of_token,
        col_of_token=col_of_token,
        valid_grid=tokens_to_grid(valid_token, slot_of_token, col_of_token, num_slots, total_tokens),
        positions_grid=tokens_to_grid(
            position_ids.astype(jnp.int32).reshape(-1), slot_of_token, col_of_token, num_slots, total_tokens
        ),
    )
