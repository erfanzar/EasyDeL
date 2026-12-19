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

"""History penalties (presence / frequency / repetition) on the greedy speculative verify path."""

from __future__ import annotations

import typing
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial

import jax
import numpy as np
from jax import numpy as jnp

from ...core.sampler import apply_history_penalties_from_counts

__all__ = (
    "HistoryCountCache",
    "HistoryCounts",
    "VerifyPenaltyRows",
    "history_penalty_params",
    "penalized_verify_argmax",
)


def history_penalty_params(sampling_params: typing.Any) -> tuple[float, float, float] | None:
    """Return ``(presence, frequency, repetition)`` when any history penalty is active, else ``None``."""
    presence = float(getattr(sampling_params, "presence_penalty", 0.0) or 0.0)
    frequency = float(getattr(sampling_params, "frequency_penalty", 0.0) or 0.0)
    repetition_raw = getattr(sampling_params, "repetition_penalty", 1.0)
    repetition = 1.0 if repetition_raw is None else float(repetition_raw)
    if presence == 0.0 and frequency == 0.0 and repetition == 1.0:
        return None
    return presence, frequency, repetition


class HistoryCounts:
    """Append-only distinct token-count state for one request history."""

    __slots__ = ("_counts", "_ids", "_index", "_size", "length")

    def __init__(self, capacity: int = 64) -> None:
        capacity = max(1, int(capacity))
        self._ids = np.empty((capacity,), dtype=np.int32)
        self._counts = np.empty((capacity,), dtype=np.int32)
        self._index: dict[int, int] = {}
        self._size = 0
        self.length = 0

    def extend(self, tokens: Iterable[int]) -> None:
        """Consume subsequent history token ids in order (negative ids advance length only)."""
        for token in tokens:
            self.length += 1
            tok = int(token)
            if tok < 0:
                continue
            slot = self._index.get(tok)
            if slot is not None:
                self._counts[slot] += 1
                continue
            if self._size == int(self._ids.shape[0]):
                grown = 2 * self._size
                self._ids = np.resize(self._ids, (grown,))
                self._counts = np.resize(self._counts, (grown,))
            self._ids[self._size] = tok
            self._counts[self._size] = 1
            self._index[tok] = self._size
            self._size += 1

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return defensive copies of ``(token_ids, counts)`` in first-seen order."""
        return self._ids[: self._size].copy(), self._counts[: self._size].copy()


class HistoryCountCache:
    """Per-request :class:`HistoryCounts` advanced incrementally across steps."""

    def __init__(self) -> None:
        self._entries: dict[str, HistoryCounts] = {}

    def counts(self, req_id: str, token_at: Callable[[int], int], upto: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(token_ids, counts)`` for ``req_id`` over history positions ``[0, upto)``."""
        upto = max(0, int(upto))
        entry = self._entries.get(req_id)
        if entry is None or entry.length > upto:
            entry = HistoryCounts()
            self._entries[req_id] = entry
        if entry.length < upto:
            entry.extend(token_at(pos) for pos in range(entry.length, upto))
        return entry.arrays()

    def drop(self, req_id: str) -> None:
        """Remove cached history for ``req_id``."""
        self._entries.pop(req_id, None)

    def clear(self) -> None:
        """Remove all cached histories."""
        self._entries.clear()

    def __contains__(self, req_id: object) -> bool:
        """Return whether ``req_id`` has cached counts."""
        return req_id in self._entries


@dataclass(frozen=True)
class VerifyPenaltyRows:
    """Penalty specification for one request's consecutive verify logit rows."""

    offset: int
    num_rows: int
    history_ids: np.ndarray
    history_counts: np.ndarray
    draft_tokens: tuple[int, ...]
    presence_penalty: float
    frequency_penalty: float
    repetition_penalty: float
    draft_prefix: int = 0


def _bucket(n: int) -> int:
    """Return the smallest power of two ``>= max(n, 1)``."""
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


@partial(jax.jit, static_argnames=("num_groups",))
def _penalized_argmax_kernel(
    logits: jax.Array,
    penalized_rows: jax.Array,
    row_group: jax.Array,
    history_group: jax.Array,
    history_token: jax.Array,
    history_count: jax.Array,
    draft_row: jax.Array,
    draft_token: jax.Array,
    presence: jax.Array,
    frequency: jax.Array,
    repetition: jax.Array,
    active: jax.Array,
    *,
    num_groups: int,
) -> jax.Array:
    """Compute greedy argmaxes on device with sampler-identical history penalties on selected rows."""
    num_rows, vocab = logits.shape
    plain = jnp.argmax(logits, axis=-1).astype(jnp.int32)
    selected = logits[jnp.clip(penalized_rows, 0, num_rows - 1)]
    group_counts = (
        jnp.zeros((num_groups, vocab), dtype=jnp.uint32)
        .at[history_group, history_token]
        .add(history_count.astype(jnp.uint32), mode="drop")
    )
    slot_counts = group_counts[jnp.clip(row_group, 0, num_groups - 1)]
    slot_counts = slot_counts.at[draft_row, draft_token].add(jnp.ones_like(draft_row, dtype=jnp.uint32), mode="drop")
    penalized = apply_history_penalties_from_counts(
        selected,
        token_counts=slot_counts,
        active_mask=active,
        presence_penalties=presence,
        frequency_penalties=frequency,
        repetition_penalties=repetition,
    )
    penalized_tokens = jnp.argmax(penalized, axis=-1).astype(jnp.int32)
    return plain.at[penalized_rows].set(penalized_tokens, mode="drop")


def penalized_verify_argmax(logits: jax.Array, rows: Sequence[VerifyPenaltyRows]) -> np.ndarray:
    """Compute greedy argmaxes for every logit row, applying history penalties on covered ranges.

    Args:
        logits: ``[total_rows, vocab]`` device verify logits.
        rows: Non-overlapping per-request penalty specifications.

    Returns:
        ``[total_rows]`` int64 argmax token ids on host.

    Raises:
        ValueError: If ``logits`` is not rank 2, or any row range is invalid/overlapping.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be [rows, vocab], got shape {tuple(logits.shape)}")
    total_rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    num_groups = _bucket(len(rows))
    slots_pad = _bucket(sum(max(0, int(spec.num_rows)) for spec in rows))

    slot_row = np.full((slots_pad,), total_rows, dtype=np.int32)
    slot_group = np.full((slots_pad,), num_groups, dtype=np.int32)
    active = np.zeros((slots_pad,), dtype=np.bool_)
    presence = np.zeros((slots_pad,), dtype=np.float32)
    frequency = np.zeros((slots_pad,), dtype=np.float32)
    repetition = np.ones((slots_pad,), dtype=np.float32)
    covered = np.zeros((total_rows,), dtype=np.bool_)
    hist_group: list[np.ndarray] = []
    hist_token: list[np.ndarray] = []
    hist_count: list[np.ndarray] = []
    draft_slots: list[int] = []
    draft_tokens: list[int] = []

    slot = 0
    for group, spec in enumerate(rows):
        n_rows = int(spec.num_rows)
        start, stop = int(spec.offset), int(spec.offset) + n_rows
        if start < 0 or stop > total_rows or n_rows <= 0:
            raise ValueError(f"penalty rows [{start}, {stop}) fall outside {total_rows} logit rows")
        if bool(covered[start:stop].any()):
            raise ValueError(f"penalty rows [{start}, {stop}) overlap another request")
        if int(spec.draft_prefix) + n_rows - 1 > len(spec.draft_tokens):
            raise ValueError("penalty rows need more draft tokens than were provided")
        covered[start:stop] = True

        ids = np.asarray(spec.history_ids, dtype=np.int64).reshape(-1)
        counts = np.asarray(spec.history_counts, dtype=np.int64).reshape(-1)
        if ids.shape != counts.shape:
            raise ValueError(f"history ids {ids.shape} and counts {counts.shape} must match")
        keep = (ids >= 0) & (ids < vocab) & (counts > 0)
        hist_group.append(np.full((int(keep.sum()),), group, dtype=np.int32))
        hist_token.append(ids[keep].astype(np.int32))
        hist_count.append(counts[keep].astype(np.uint32))

        slot_end = slot + n_rows
        slot_row[slot:slot_end] = np.arange(start, stop, dtype=np.int32)
        slot_group[slot:slot_end] = group
        active[slot:slot_end] = True
        presence[slot:slot_end] = spec.presence_penalty
        frequency[slot:slot_end] = spec.frequency_penalty
        repetition[slot:slot_end] = spec.repetition_penalty
        for i in range(n_rows):
            for tok in spec.draft_tokens[: int(spec.draft_prefix) + i]:
                if 0 <= int(tok) < vocab:
                    draft_slots.append(slot + i)
                    draft_tokens.append(int(tok))
        slot = slot_end

    num_entries = sum(int(part.shape[0]) for part in hist_group)
    entries_pad = _bucket(num_entries)
    h_group = np.full((entries_pad,), num_groups, dtype=np.int32)
    h_token = np.zeros((entries_pad,), dtype=np.int32)
    h_count = np.zeros((entries_pad,), dtype=np.uint32)
    if num_entries:
        h_group[:num_entries] = np.concatenate(hist_group)
        h_token[:num_entries] = np.concatenate(hist_token)
        h_count[:num_entries] = np.concatenate(hist_count)

    drafts_pad = _bucket(len(draft_slots))
    d_slot = np.full((drafts_pad,), slots_pad, dtype=np.int32)
    d_token = np.zeros((drafts_pad,), dtype=np.int32)
    d_slot[: len(draft_slots)] = draft_slots
    d_token[: len(draft_tokens)] = draft_tokens

    out = _penalized_argmax_kernel(
        logits,
        slot_row,
        slot_group,
        h_group,
        h_token,
        h_count,
        d_slot,
        d_token,
        presence,
        frequency,
        repetition,
        active,
        num_groups=num_groups,
    )
    return np.asarray(jax.device_get(out)).astype(np.int64)
