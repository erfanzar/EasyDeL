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

"""Sequence buffer for managing token sequences during generation.

Provides efficient storage and management of token sequences, page tables,
and generation metadata for batch processing.

Classes:
    SequenceBuffer: Main buffer for managing sequences.
    DecodeRowInfo: Information about sequences in decode phase.
    ModelRunBatch: Host-side token and position batch for model execution.

Example:
    >>> buffer = SequenceBuffer(
    ...     max_num_reqs=32,
    ...     max_model_len=2048,
    ...     max_num_batched_tokens=4096,
    ...     vocab_size=50000,
    ...     page_sizes=[16, 32]
    ... )
    >>> buffer.begin_sequence("req_1", [1, 2, 3])
    >>> batch = buffer.prepare_batch()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.utils.compiling_utils import ejit

from ...sampling_params import SamplingParams, SamplingType
from ..outputs import LogprobsTensors, swap_dict_values
from ..page_table import MultiGroupPageTable
from .states import CachedRequestState

logger = get_logger(__name__)


@ejit(static_argnames=("padded_num_reqs", "padded_prompt_len"))
def pack_prompts(token_ids, num_prompt_tokens, padded_num_reqs, padded_prompt_len, pad_id):
    """Pack prompt tokens to ``[padded_num_reqs, padded_prompt_len]``.

    Args:
        token_ids: Token rows shaped [max_num_reqs, max_model_len].
        num_prompt_tokens: Valid prompt length per row.
        padded_num_reqs: Output row count.
        padded_prompt_len: Output token count per row.
        pad_id: Token ID for padding positions.

    Returns:
        Prompt rows with non-prompt and padded positions filled with pad_id.
    """
    tokens = jnp.pad(
        token_ids,
        ((0, max(0, padded_num_reqs - token_ids.shape[0])), (0, max(0, padded_prompt_len - token_ids.shape[1]))),
        constant_values=pad_id,
    )[:padded_num_reqs, :padded_prompt_len]
    lengths = jnp.pad(num_prompt_tokens, (0, max(0, padded_num_reqs - num_prompt_tokens.shape[0])))[:padded_num_reqs]
    return jnp.where(jnp.arange(padded_prompt_len)[None, :] < lengths[:, None], tokens, pad_id)


@ejit(static_argnames=("padded_num_reqs",))
def build_sampling_arrays(temperature, min_p, top_p, top_k, num_reqs, padded_num_reqs):
    """Build sampling arrays, padding inactive rows with neutral defaults.

    Args:
        temperature: Temperature values per row.
        min_p: Minimum probability thresholds per row.
        top_p: Nucleus thresholds per row.
        top_k: Top-k counts per row.
        num_reqs: Number of active rows (may be dynamic under JIT).
        padded_num_reqs: Output row count.

    Returns:
        Temperature, min-p, top-p and top-k arrays padded with -1, 0, 1 and 0.
    """

    def fill(arr, default, dtype):
        values = jnp.pad(arr, (0, max(0, padded_num_reqs - arr.shape[0])), constant_values=default)[:padded_num_reqs]
        return jnp.where(jnp.arange(padded_num_reqs) < num_reqs, values, default).astype(dtype)

    return (
        fill(temperature, -1.0, jnp.float32),
        fill(min_p, 0.0, jnp.float32),
        fill(top_p, 1.0, jnp.float32),
        fill(top_k, 0, jnp.int32),
    )


@ejit(static_argnames=("vocab_size", "max_allowed"))
def build_allowed_mask(allowed_ids_padded, allowed_lens, vocab_size, max_allowed):
    """Build a JIT-compatible mask with True for disallowed token IDs.

    Args:
        allowed_ids_padded: Allowed IDs shaped [rows, max_allowed].
        allowed_lens: Number of valid allowed IDs per row.
        vocab_size: Vocabulary size.
        max_allowed: Padded allowed-ID count.

    Returns:
        Boolean [rows, vocab_size] mask. Padded and invalid IDs are ignored.
    """
    rows = jnp.arange(allowed_ids_padded.shape[0])[:, None]
    valid = (jnp.arange(max_allowed)[None, :] < allowed_lens[:, None]) & (
        (allowed_ids_padded >= 0) & (allowed_ids_padded < vocab_size)
    )
    indices = jnp.where(valid, allowed_ids_padded, vocab_size)
    return jnp.ones((allowed_ids_padded.shape[0], vocab_size), dtype=bool).at[rows, indices].set(False, mode="drop")


@ejit(static_argnums=(2, 3))
def fill_slice(arr, fill_val, num_reqs, padded_num_reqs):
    """Fill inactive rows and return the padded prefix.

    Args:
        arr: Array whose first dimension contains request rows.
        fill_val: Value to store in inactive rows.
        num_reqs: Active request count.
        padded_num_reqs: Output row count.

    Returns:
        Array of padded_num_reqs rows with inactive rows filled with fill_val.
    """
    padding = ((0, max(0, padded_num_reqs - arr.shape[0])),) + ((0, 0),) * (arr.ndim - 1)
    values = jnp.pad(arr, padding, constant_values=fill_val)[:padded_num_reqs]
    active = (jnp.arange(padded_num_reqs) < num_reqs).reshape((padded_num_reqs,) + (1,) * (arr.ndim - 1))
    return jnp.where(active, values, fill_val)


@dataclass(frozen=True)
class DecodeRowInfo:
    """Host description of an active decode request and its batch token offset."""

    req_id: str
    req_index: int
    token_offset: int
    num_computed_tokens: int


@dataclass(frozen=True)
class ModelRunBatch:
    """Independent host snapshot of a flattened execution batch.

    Arrays contain scheduled tokens only, in request-row order; request_indices
    maps each token to its SequenceBuffer row. Preparing a batch does not advance
    compute progress or allocate KV pages.
    """

    req_ids: tuple[str, ...]
    input_ids: np.ndarray
    position_ids: np.ndarray
    request_indices: np.ndarray
    scheduled_token_counts: tuple[int, ...]
    decode_rows: tuple[DecodeRowInfo, ...]


def swap_rows(arr, i1, i2):
    """Swap two rows in an array.

    Args:
        arr: Input array to swap rows in.
        i1: Index of first row.
        i2: Index of second row.

    Returns:
        Array with rows i1 and i2 swapped.

    Note:
        - NumPy: swaps in-place and returns the same array (no full-array copy).
        - JAX: returns a new array via `.at[...]` updates.
    """
    if isinstance(arr, np.ndarray):
        tmp = arr[i1].copy()
        arr[i1] = arr[i2]
        arr[i2] = tmp
        return arr

    if hasattr(arr, "at"):
        row_i1 = arr[i1]
        row_i2 = arr[i2]
        arr = arr.at[i1].set(row_i2)
        arr = arr.at[i2].set(row_i1)
        return arr

    # Fallback for Python sequences
    out = np.asarray(arr).copy()
    tmp = out[i1].copy()
    out[i1] = out[i2]
    out[i2] = tmp
    return out


def move_row(arr, from_idx, to_idx):
    """Move a row from one index to another.

    Args:
        arr: Input array.
        from_idx: Source row index.
        to_idx: Destination row index.

    Returns:
        Array with row moved from from_idx to to_idx.

    Note:
        - NumPy: copies the source row into the destination in-place.
        - JAX: returns a new array via `.at[...]`.
    """
    if isinstance(arr, np.ndarray):
        arr[to_idx] = arr[from_idx]
        return arr

    if hasattr(arr, "at"):
        return arr.at[to_idx].set(arr[from_idx])

    out = np.asarray(arr).copy()
    out[to_idx] = out[from_idx]
    return out


class SequenceBuffer:
    """Buffer for managing token sequences during generation.

    Mutable, class-based design:
      - All arrays are mutable instance attributes
      - Methods modify state in-place (return None)
      - NumPy arrays stay on CPU for fast metadata operations
      - PageTable manages device-side KV cache allocations
      - Simplified mental model: direct state mutations

    Use SequenceBuffer() constructor to create instances.
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        vocab_size: int,
        page_sizes: list[int],
        sharding: jax.sharding.Sharding | None = None,
    ):
        """Initialize a SequenceBuffer with all arrays and page table.

        Args:
            max_num_reqs: Maximum number of concurrent requests.
            max_model_len: Maximum sequence length per request.
            max_num_batched_tokens: Maximum tokens in a batch.
            vocab_size: Size of the model vocabulary.
            page_sizes: List of page sizes for the page table.
            sharding: Optional JAX sharding for page table arrays.
        """
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        self.vocab_size = int(vocab_size)

        # Initialize all NumPy arrays (CPU-side)
        self.token_ids = np.zeros((max_num_reqs, max_model_len), dtype=np.int32)
        self.num_tokens = np.zeros((max_num_reqs,), dtype=np.int32)
        self.num_tokens_no_spec = np.zeros((max_num_reqs,), dtype=np.int32)
        self.num_prompt_tokens = np.zeros((max_num_reqs,), dtype=np.int32)
        self.num_computed_tokens = np.zeros((max_num_reqs,), dtype=np.int32)

        self.temperature = np.full((max_num_reqs,), -1.0, dtype=np.float32)
        self.top_p = np.ones((max_num_reqs,), dtype=np.float32)
        self.top_k = np.zeros((max_num_reqs,), dtype=np.int32)
        self.min_p = np.zeros((max_num_reqs,), dtype=np.float32)
        self.frequency_penalties = np.zeros((max_num_reqs,), dtype=np.float32)
        self.presence_penalties = np.zeros((max_num_reqs,), dtype=np.float32)
        self.repetition_penalties = np.ones((max_num_reqs,), dtype=np.float32)

        self.page_table = MultiGroupPageTable(
            max_num_reqs=max_num_reqs,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            page_sizes=page_sizes,
            sharding=sharding,
        )

        self._req_ids: list[str | None] = []
        self.req_id_to_index: dict[str, int] = {}
        self.req_output_token_ids: list[list[int] | None] = []
        self.request_distribution: list[int] = [0, 0, 0]
        self.greedy_reqs: set[str] = set()
        self.random_reqs: set[str] = set()
        self.top_p_reqs: set[str] = set()
        self.top_k_reqs: set[str] = set()
        self.min_p_reqs: set[str] = set()
        self.frequency_penalties_reqs: set[str] = set()
        self.presence_penalties_reqs: set[str] = set()
        self.repetition_penalties_reqs: set[str] = set()
        self.has_allowed_token_ids: set[str] = set()
        self.sampling_constraints_reqs: set[str] = set()

        self.min_tokens: dict[int, tuple[int, set[int]]] = {}
        self.generator_seeds: dict[int, int] = {}
        self.num_logprobs: dict[str, int] = {}
        self.num_prompt_logprobs: dict[str, int] = {}
        self.in_progress_prompt_logprobs_cpu: dict[str, LogprobsTensors] = {}
        self.logit_bias: list[dict[int, float] | None] = [None] * max_num_reqs
        self.bad_words_token_ids: dict[int, list[list[int]]] = {}
        self.allowed_token_ids_mask: jax.Array | None = None
        self._layout_version = 0

    def _update_request_distribution(self) -> None:
        """Update the request distribution triple [decode_only, chunked_prefill, total]."""
        total = len(self.req_id_to_index)
        self.request_distribution = [0, 0, total]

    @property
    def req_ids(self) -> list[str | None]:
        """List of request IDs indexed by row slot, with None for empty slots."""
        return self._req_ids

    @property
    def num_reqs(self) -> int:
        """Number of active requests currently in the buffer."""
        return len(self.req_id_to_index)

    @property
    def num_slots(self) -> int:
        """Number of materialized row slots (includes empty holes)."""
        return len(self._req_ids)

    @property
    def layout_version(self) -> int:
        """Monotonic version for row-layout or membership changes."""
        return self._layout_version

    @property
    def all_greedy(self) -> bool:
        """Whether all active requests use greedy (deterministic) sampling."""
        return len(self.random_reqs) == 0

    @property
    def all_random(self) -> bool:
        """Whether all active requests use random (stochastic) sampling."""
        return len(self.greedy_reqs) == 0

    @property
    def no_top_p(self) -> bool:
        """Whether no active requests use top-p (nucleus) sampling."""
        return len(self.top_p_reqs) == 0

    @property
    def no_top_k(self) -> bool:
        """Whether no active requests use top-k sampling."""
        return len(self.top_k_reqs) == 0

    @property
    def no_min_p(self) -> bool:
        """Whether no active requests use min-p sampling."""
        return len(self.min_p_reqs) == 0

    @property
    def no_penalties(self) -> bool:
        """Whether no active requests use any penalty (presence, frequency, or repetition)."""
        return (
            len(self.presence_penalties_reqs) == 0
            and len(self.frequency_penalties_reqs) == 0
            and len(self.repetition_penalties_reqs) == 0
        )

    @property
    def max_num_logprobs(self) -> int | None:
        """Maximum number of log probabilities requested across all active requests, or None if none."""
        return max(self.num_logprobs.values()) if self.num_logprobs else None

    @property
    def no_prompt_logprob(self) -> bool:
        """Whether no active requests need prompt log probabilities."""
        return not self.num_prompt_logprobs

    @property
    def no_allowed_token_ids(self) -> bool:
        """Whether no active requests have constrained token ID sets."""
        return len(self.has_allowed_token_ids) == 0

    def _ensure_logit_bias_capacity(self, upto_idx: int) -> None:
        """Ensure logit_bias list has sufficient capacity.

        Args:
            upto_idx: Index that needs to be accessible.

        Note:
            Extends the list with None values if needed.
        """
        if len(self.logit_bias) <= upto_idx:
            self.logit_bias.extend([None] * (upto_idx + 1 - len(self.logit_bias)))

    def begin_sequence(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        page_ids: tuple[list[int], ...] | None = None,
    ) -> int:
        """Admit a text sequence using the same bookkeeping as add_request.

        Args:
            req_id: Unique request identifier.
            prompt_token_ids: Prompt token IDs.
            sampling_params: Generation parameters; defaults to greedy sampling.
            page_ids: Preallocated KV pages per group. Empty groups are used
                when omitted; the caller remains responsible for allocating pages
                before executing the resulting model batch.

        Returns:
            The admitted sequence-buffer row index.
        """
        request = CachedRequestState(
            req_id=req_id,
            prompt_token_ids=list(prompt_token_ids),
            sampling_params=sampling_params if sampling_params is not None else SamplingParams(temperature=0.0),
            generator=None,
            page_ids=page_ids if page_ids is not None else tuple([] for _ in self.page_table.page_tables),
            num_computed_tokens=0,
            output_token_ids=[],
        )
        self.add_request(request)
        return self.req_id_to_index[req_id]

    def prepare_batch(self, max_num_tokens: int | None = None) -> ModelRunBatch:
        """Snapshot pending tokens into a host execution batch without advancing state.

        Args:
            max_num_tokens: Optional tighter token budget; defaults to
                max_num_batched_tokens. Requests are selected in row order,
                skipping empty slots and fully computed sequences.

        Returns:
            Independent flat token/position arrays, source rows, per-request
            scheduled counts, and decode-row descriptions.

        Raises:
            ValueError: If max_num_tokens is negative.
        """
        budget = self.max_num_batched_tokens if max_num_tokens is None else int(max_num_tokens)
        if budget < 0:
            raise ValueError("max_num_tokens must be nonnegative")
        budget = min(budget, self.max_num_batched_tokens)
        req_ids: list[str] = []
        counts: list[int] = []
        tokens: list[int] = []
        positions: list[int] = []
        rows: list[int] = []
        decode_rows: list[DecodeRowInfo] = []
        for row, req_id in enumerate(self._req_ids):
            if req_id is None or budget == 0:
                continue
            start = int(self.num_computed_tokens[row])
            count = min(budget, max(0, int(self.num_tokens[row]) - start))
            if count == 0:
                continue
            if start >= int(self.num_prompt_tokens[row]):
                decode_rows.append(DecodeRowInfo(req_id, row, len(tokens), start))
            req_ids.append(req_id)
            counts.append(count)
            tokens.extend(self.token_ids[row, start : start + count].tolist())
            positions.extend(range(start, start + count))
            rows.extend([row] * count)
            budget -= count
        return ModelRunBatch(
            tuple(req_ids),
            np.asarray(tokens, dtype=np.int32),
            np.asarray(positions, dtype=np.int32),
            np.asarray(rows, dtype=np.int32),
            tuple(counts),
            tuple(decode_rows),
        )

    def add_request(self, request: CachedRequestState, req_index: int | None = None) -> None:
        """Add a new request to the buffer.

        Adds a request with its tokens, sampling parameters, and metadata.
        Handles prompt truncation if it exceeds maximum length.

        Args:
            request: The engine request to add containing:
                - req_id: Unique request identifier
                - prompt_token_ids: Input prompt tokens
                - sampling_params: Sampling configuration
                - page_ids: Page allocation for KV cache
            req_index: Optional specific index to place the request.
                If None, finds the next available slot.

        Raises:
            ValueError: If the request ID already exists in the buffer.
            IndexError: If req_index is out of bounds.
            RuntimeError: If the buffer is full.

        Note:
            This method modifies the buffer in-place.
        """
        req_id = request.req_id
        if req_id in self.req_id_to_index:
            raise ValueError(f"Request ID {req_id} is already present at index {self.req_id_to_index[req_id]}.")

        req_index = self._allocate_index(req_index)

        if req_index == len(self._req_ids):
            self._req_ids.append(req_id)
            self.req_output_token_ids.append(request.output_token_ids)
        else:
            self._req_ids[req_index] = req_id
            self.req_output_token_ids[req_index] = request.output_token_ids
        self.req_id_to_index[req_id] = req_index

        # Copy tokens into arrays (NumPy in-place updates)
        num_prompt_tokens_val = min(len(request.prompt_token_ids), self.max_model_len)
        self.num_prompt_tokens[req_index] = num_prompt_tokens_val
        if num_prompt_tokens_val:
            self.token_ids[req_index, :num_prompt_tokens_val] = np.asarray(
                request.prompt_token_ids[:num_prompt_tokens_val], dtype=np.int32
            )

        if request.output_token_ids:
            start_idx = num_prompt_tokens_val
            max_output_tokens = self.max_model_len - num_prompt_tokens_val
            output_tokens_to_copy = request.output_token_ids[:max_output_tokens]
            if output_tokens_to_copy:
                end_idx = min(start_idx + len(output_tokens_to_copy), self.max_model_len)
                self.token_ids[req_index, start_idx:end_idx] = np.asarray(output_tokens_to_copy, dtype=np.int32)

        capped_num_tokens = min(int(request.num_tokens), self.max_model_len)
        self.num_tokens[req_index] = capped_num_tokens
        self.num_tokens_no_spec[req_index] = capped_num_tokens
        self.num_computed_tokens[req_index] = min(int(request.num_computed_tokens), self.max_model_len)

        # Page table - mutate in-place
        self.page_table.add_row(request.page_ids, req_index)

        sampling_params = request.sampling_params
        if sampling_params is None:
            raise ValueError("pooling requests not supported yet")
        self._process_sampling_params(sampling_params, req_id, req_index)
        self._process_optional_params(request, sampling_params, req_id, req_index)
        self._update_request_distribution()
        self._layout_version += 1

    def remove_request(self, req_id: str) -> int | None:
        """Remove a request from the buffer.

        Removes all data associated with a request ID and cleans up
        related bookkeeping structures.

        Args:
            req_id: The request ID to remove.

        Returns:
            The index where the request was removed, or None if not found.

        Note:
            This method modifies the buffer in-place.
            Should typically be followed by condense() to remove gaps
            in the buffer and maintain efficiency.
        """
        req_index = self.req_id_to_index.pop(req_id, None)

        if req_index is None:
            return None

        if req_index < 0 or req_index >= len(self._req_ids) or req_index >= len(self.req_output_token_ids):
            logger.warning(
                "Ignoring stale request index while removing %s: req_index=%s req_ids_len=%s output_ids_len=%s",
                req_id,
                req_index,
                len(self._req_ids),
                len(self.req_output_token_ids),
            )
            self._update_request_distribution()
            return None

        self._req_ids[req_index] = None
        self.req_output_token_ids[req_index] = None
        self.token_ids[req_index].fill(0)
        self.num_tokens[req_index] = 0
        self.num_tokens_no_spec[req_index] = 0
        self.num_prompt_tokens[req_index] = 0
        self.num_computed_tokens[req_index] = 0
        self.page_table.clear_row(req_index)

        for req_set in [
            self.greedy_reqs,
            self.random_reqs,
            self.top_p_reqs,
            self.top_k_reqs,
            self.min_p_reqs,
            self.frequency_penalties_reqs,
            self.presence_penalties_reqs,
            self.repetition_penalties_reqs,
            self.has_allowed_token_ids,
            self.sampling_constraints_reqs,
        ]:
            req_set.discard(req_id)

        self.temperature[req_index] = -1.0
        self.top_p[req_index] = 1.0
        self.top_k[req_index] = 0
        self.min_p[req_index] = 0.0
        self.frequency_penalties[req_index] = 0.0
        self.presence_penalties[req_index] = 0.0
        self.repetition_penalties[req_index] = 1.0

        self.min_tokens.pop(req_index, None)
        self.generator_seeds.pop(req_index, None)
        self.num_logprobs.pop(req_id, None)
        self.num_prompt_logprobs.pop(req_id, None)
        self.in_progress_prompt_logprobs_cpu.pop(req_id, None)
        self.bad_words_token_ids.pop(req_index, None)

        self._ensure_logit_bias_capacity(req_index)
        self.logit_bias[req_index] = None

        if self.allowed_token_ids_mask is not None:
            self.allowed_token_ids_mask = self.allowed_token_ids_mask.at[req_index].set(False)

        self._update_request_distribution()
        self._layout_version += 1
        return req_index

    def compact_holes_in_range(self, lo: int, hi: int) -> None:
        """Move all None (hole) slots to the end within [lo, hi).

        Shifts non-None rows forward to fill holes, keeping their relative
        order. This is used under DP-local row sharding to ensure empty
        rows are at the end of each shard range so the attention kernel
        never encounters a 0-token row in its processing range.

        Args:
            lo: Start of the range (inclusive).
            hi: End of the range (exclusive).
        """
        lo = max(0, int(lo))
        hi = min(int(hi), len(self._req_ids))
        if lo >= hi:
            return
        write = lo
        vacated_sources: list[int] = []
        for read in range(lo, hi):
            if self._req_ids[read] is not None:
                if read != write:
                    # Every source row below the final write position is overwritten in full by a later move, so only
                    # the sources left vacated at the tail need their (max_model_len-wide) token row zeroed.
                    self._move_request(read, write, clear_source_tokens=False)
                    vacated_sources.append(read)
                write += 1
        for row in vacated_sources:
            if row >= write:
                self.token_ids[row] = 0
        if write < hi:
            self._update_request_distribution()

    def trim_trailing_empty_slots(self) -> None:
        """Drop trailing empty (None) slots from the materialized slot lists."""
        trimmed = False
        while self._req_ids and self._req_ids[-1] is None:
            self._req_ids.pop()
            if self.req_output_token_ids:
                self.req_output_token_ids.pop()
            trimmed = True
        if trimmed:
            self._update_request_distribution()

    def swap_states(self, i1: int, i2: int) -> None:
        """Swap the states of two requests at given indices.

        Exchanges all data (tokens, parameters, metadata) between two
        request positions in the buffer.

        Args:
            i1: Index of the first request.
            i2: Index of the second request.

        Raises:
            RuntimeError: If either index doesn't contain a valid request.

        Note:
            This method modifies the buffer in-place.
            Useful for buffer reorganization and optimization.
        """
        old_id_i1, old_id_i2 = self._req_ids[i1], self._req_ids[i2]
        if old_id_i1 is None or old_id_i2 is None:
            raise RuntimeError(
                f"both indices must contain valid requests, but got req_id at i1={old_id_i1}, req_id at i2={old_id_i2}"
            )
        self._req_ids[i1], self._req_ids[i2] = old_id_i2, old_id_i1
        self.req_output_token_ids[i1], self.req_output_token_ids[i2] = (
            self.req_output_token_ids[i2],
            self.req_output_token_ids[i1],
        )
        self.req_id_to_index[old_id_i1] = i2
        self.req_id_to_index[old_id_i2] = i1

        # Swap arrays in-place
        self.num_tokens = swap_rows(self.num_tokens, i1, i2)
        self.num_tokens_no_spec = swap_rows(self.num_tokens_no_spec, i1, i2)
        self.num_prompt_tokens = swap_rows(self.num_prompt_tokens, i1, i2)
        self.num_computed_tokens = swap_rows(self.num_computed_tokens, i1, i2)
        self.temperature = swap_rows(self.temperature, i1, i2)
        self.top_p = swap_rows(self.top_p, i1, i2)
        self.top_k = swap_rows(self.top_k, i1, i2)
        self.frequency_penalties = swap_rows(self.frequency_penalties, i1, i2)
        self.presence_penalties = swap_rows(self.presence_penalties, i1, i2)
        self.repetition_penalties = swap_rows(self.repetition_penalties, i1, i2)
        self.min_p = swap_rows(self.min_p, i1, i2)
        self.token_ids = swap_rows(self.token_ids, i1, i2)

        if self.allowed_token_ids_mask is not None:
            self.allowed_token_ids_mask = swap_rows(self.allowed_token_ids_mask, i1, i2)

        swap_dict_values(self.generator_seeds, i1, i2)
        swap_dict_values(self.min_tokens, i1, i2)
        swap_dict_values(self.bad_words_token_ids, i1, i2)
        self.logit_bias[i1], self.logit_bias[i2] = self.logit_bias[i2], self.logit_bias[i1]

        # Page table - mutate in-place
        self.page_table.swap_row(i1, i2)

        self._update_request_distribution()
        self._layout_version += 1

    def condense(self, empty_req_indices: list[int]) -> None:
        """Condense the buffer by removing gaps.

        Moves requests from the end of the buffer to fill empty slots,
        maintaining a contiguous block of active requests at the beginning.

        Args:
            empty_req_indices: List of indices that are now empty and need filling.

        Note:
            This operation is important for maintaining buffer efficiency
            after removing requests. It ensures active requests are packed
            at the beginning of the buffer. Modifies the buffer in-place.
        """
        num_reqs = self.num_reqs
        if num_reqs == 0:
            self._req_ids.clear()
            self.req_output_token_ids.clear()
            return

        if not empty_req_indices:
            return

        # Fill each hole below num_reqs with the last live row above it: one move per hole. Shifting every later row
        # forward instead copied up to num_reqs full max_model_len-wide token rows when a request near row 0 finished.
        live_end = min(num_reqs, len(self._req_ids))
        holes = [i for i in range(live_end) if self._req_ids[i] is None]
        sources = [i for i in range(len(self._req_ids) - 1, live_end - 1, -1) if self._req_ids[i] is not None]
        for hole, src in zip(holes, sources, strict=True):
            self._move_request(src, hole)

        del self._req_ids[self.num_reqs :]
        del self.req_output_token_ids[self.num_reqs :]
        self._update_request_distribution()

    def _move_request(self, from_idx: int, to_idx: int, *, clear_source_tokens: bool = True) -> None:
        """Move a request from one index to another.

        Internal method for relocating a request within the buffer.
        Gracefully skips empty slots (None req_id) to avoid crashes
        during dynamic batching when prompt count < max_num_seqs.

        Args:
            from_idx: Source index of the request.
            to_idx: Destination index for the request.
            clear_source_tokens: Zero the source's token row. A caller that overwrites or zeroes that row itself
                (order-preserving compaction) passes False to skip the full-row write.

        Note:
            This is an internal method used by condense() and other
            buffer reorganization operations. Modifies the buffer in-place.
            If from_idx contains an empty slot (None req_id), the call
            is a no-op to prevent desync between bookkeeping and arrays.
        """
        req_id = self._req_ids[from_idx]
        if req_id is None:
            logger.debug("_move_request called on empty slot from_idx=%s", from_idx)
            return

        self._req_ids[to_idx] = req_id
        self._req_ids[from_idx] = None
        self.req_output_token_ids[to_idx] = self.req_output_token_ids[from_idx]
        self.req_output_token_ids[from_idx] = None
        self.req_id_to_index[req_id] = to_idx

        # Arrays - copy to destination then zero source to keep
        # JAX array pointers and internal bookkeeping in sync.
        self.token_ids = move_row(self.token_ids, from_idx, to_idx)
        if clear_source_tokens:
            self.token_ids[from_idx] = 0
        self.num_tokens = move_row(self.num_tokens, from_idx, to_idx)
        self.num_tokens[from_idx] = 0
        self.num_tokens_no_spec = move_row(self.num_tokens_no_spec, from_idx, to_idx)
        self.num_tokens_no_spec[from_idx] = 0
        self.num_prompt_tokens = move_row(self.num_prompt_tokens, from_idx, to_idx)
        self.num_prompt_tokens[from_idx] = 0
        self.num_computed_tokens = move_row(self.num_computed_tokens, from_idx, to_idx)
        self.num_computed_tokens[from_idx] = 0
        self.temperature = move_row(self.temperature, from_idx, to_idx)
        self.temperature[from_idx] = -1.0
        self.top_p = move_row(self.top_p, from_idx, to_idx)
        self.top_p[from_idx] = 1.0
        self.top_k = move_row(self.top_k, from_idx, to_idx)
        self.top_k[from_idx] = 0
        self.frequency_penalties = move_row(self.frequency_penalties, from_idx, to_idx)
        self.frequency_penalties[from_idx] = 0.0
        self.presence_penalties = move_row(self.presence_penalties, from_idx, to_idx)
        self.presence_penalties[from_idx] = 0.0
        self.repetition_penalties = move_row(self.repetition_penalties, from_idx, to_idx)
        self.repetition_penalties[from_idx] = 1.0
        self.min_p = move_row(self.min_p, from_idx, to_idx)
        self.min_p[from_idx] = 0.0

        # Page table - copy then clear source to prevent stale pointers.
        self.page_table.move_row(from_idx, to_idx)
        self.page_table.clear_row(from_idx)

        self._move_sparse_data(from_idx, to_idx)
        self._layout_version += 1

    def _move_sparse_data(self, from_idx: int, to_idx: int) -> None:
        """Move sparse and optional data between indices.

        Handles the movement of data that may not exist for all requests,
        such as generator seeds, min_tokens, bad words, etc.

        Args:
            from_idx: Source index.
            to_idx: Destination index.

        Note:
            This method complements _move_request() by handling
            optional parameters that aren't stored in the main arrays.
            Modifies the buffer in-place.
        """
        if from_idx in self.generator_seeds:
            self.generator_seeds[to_idx] = self.generator_seeds.pop(from_idx)

        if from_idx in self.min_tokens:
            self.min_tokens[to_idx] = self.min_tokens.pop(from_idx)

        if from_idx in self.bad_words_token_ids:
            self.bad_words_token_ids[to_idx] = self.bad_words_token_ids.pop(from_idx)

        self.logit_bias[to_idx] = self.logit_bias[from_idx]
        self.logit_bias[from_idx] = None

        if self.allowed_token_ids_mask is not None:
            self.allowed_token_ids_mask = self.allowed_token_ids_mask.at[to_idx].set(
                self.allowed_token_ids_mask[from_idx]
            )
            self.allowed_token_ids_mask = self.allowed_token_ids_mask.at[from_idx].set(False)

    def _process_sampling_params(self, sampling_params: SamplingParams, req_id: str, req_index: int) -> None:
        """Process and store core sampling parameters.

        Updates arrays with sampling configuration like temperature, top_p, top_k, etc.
        Also maintains sets tracking which requests use which sampling strategies.

        Args:
            sampling_params: Sampling configuration containing temperature, top_p, etc.
            req_id: Request identifier for bookkeeping.
            req_index: Index where parameters should be stored.

        Note:
            Maintains separate tracking sets for different sampling strategies
            to enable optimized execution paths. Modifies the buffer in-place.
        """
        # Reset defaults for reused slots to avoid stale params.
        self.temperature[req_index] = -1.0
        self.top_p[req_index] = 1.0
        self.top_k[req_index] = 0
        self.min_p[req_index] = 0.0
        self.frequency_penalties[req_index] = 0.0
        self.presence_penalties[req_index] = 0.0
        self.repetition_penalties[req_index] = 1.0

        if sampling_params.sampling_type == SamplingType.GREEDY:
            self.greedy_reqs.add(req_id)
        else:
            self.temperature[req_index] = sampling_params.temperature
            self.random_reqs.add(req_id)

        self.top_p[req_index] = sampling_params.top_p
        if sampling_params.top_p < 1:
            self.top_p_reqs.add(req_id)

        tk = sampling_params.top_k
        if 0 < tk < self.vocab_size:
            self.top_k_reqs.add(req_id)
            self.top_k[req_index] = tk
        else:
            self.top_k[req_index] = 0

        self.min_p[req_index] = sampling_params.min_p
        if sampling_params.min_p > 0.0:
            self.min_p_reqs.add(req_id)

        if sampling_params.frequency_penalty != 0.0:
            self.frequency_penalties[req_index] = sampling_params.frequency_penalty
            self.frequency_penalties_reqs.add(req_id)

        if sampling_params.presence_penalty != 0.0:
            self.presence_penalties[req_index] = sampling_params.presence_penalty
            self.presence_penalties_reqs.add(req_id)

        if sampling_params.repetition_penalty != 1.0:
            self.repetition_penalties[req_index] = sampling_params.repetition_penalty
            self.repetition_penalties_reqs.add(req_id)

    def _process_optional_params(
        self,
        request: CachedRequestState,
        sampling_params: SamplingParams,
        req_id: str,
        req_index: int,
    ) -> None:
        """Process optional and sparse sampling parameters.

        Handles parameters that may not be present for all requests,
        such as logit bias, allowed tokens, bad words, etc.

        Args:
            request: The engine request containing optional metadata.
            sampling_params: Sampling parameters with optional fields.
            req_id: Request identifier.
            req_index: Index for parameter storage.

        Note:
            These parameters are stored in sparse data structures
            to avoid memory overhead for unused features.
            Modifies the buffer in-place.
        """
        if sampling_params.min_tokens:
            self.min_tokens[req_index] = (sampling_params.min_tokens, sampling_params.all_stop_token_ids)

        seed = sampling_params.seed
        if seed is None:
            seed = getattr(request, "generator_seed", None)
        if seed is not None:
            self.generator_seeds[req_index] = seed
        else:
            self.generator_seeds.pop(req_index, None)

        if sampling_params.logprobs is not None:
            self.num_logprobs[req_id] = sampling_params.logprobs

        if sampling_params.prompt_logprobs is not None:
            self.num_prompt_logprobs[req_id] = sampling_params.prompt_logprobs

        if sampling_params.logit_bias is not None:
            if len(self.logit_bias) < self.max_num_reqs:
                self.logit_bias.extend([None] * (self.max_num_reqs - len(self.logit_bias)))
            self.logit_bias[req_index] = sampling_params.logit_bias

        if sampling_params.allowed_token_ids:
            self._set_allowed_token_ids(req_id, req_index, sampling_params.allowed_token_ids)

        if sampling_params.bad_words_token_ids:
            self.bad_words_token_ids[req_index] = sampling_params.bad_words_token_ids

        if (
            sampling_params.logit_bias
            or sampling_params.allowed_token_ids is not None
            or sampling_params.bad_words_token_ids
        ):
            self.sampling_constraints_reqs.add(req_id)

    def _set_allowed_token_ids(self, req_id: str, req_index: int, allowed_token_ids: list[int]) -> None:
        """Set the allowed token IDs for a request.

        Creates or updates a mask indicating which tokens are allowed for generation.
        Uses inverted logic where True means disallowed.

        Args:
            req_id: Request identifier.
            req_index: Index of the request.
            allowed_token_ids: List of token IDs that are allowed.

        Raises:
            ValueError: If any token ID is outside the valid vocabulary range.

        Note:
            The mask uses inverted logic (True=disallowed) for compatibility
            with JAX masking operations. Modifies the buffer in-place.
        """
        if any((t < 0 or t >= self.vocab_size) for t in allowed_token_ids):
            raise ValueError(f"allowed_token_ids must be within [0, {self.vocab_size})")

        self.has_allowed_token_ids.add(req_id)
        mask = self.allowed_token_ids_mask
        if mask is None:
            mask = jnp.zeros((self.max_num_reqs, self.vocab_size), dtype=bool)

        # Start with all True (disallowed) for this row, then set allowed ones to False
        mask = mask.at[req_index].set(True)
        if allowed_token_ids:
            mask = mask.at[req_index, allowed_token_ids].set(False)

        self.allowed_token_ids_mask = mask

    def _allocate_index(self, req_index: int | None) -> int:
        """Allocate an index for a new request.

        Finds or validates an index position for placing a new request.

        Args:
            req_index: Optional preferred index. If None, finds next available.

        Returns:
            The allocated index.

        Raises:
            IndexError: If req_index exceeds maximum capacity.
            ValueError: If req_index is already occupied.
            RuntimeError: If buffer is full and no index is available.

        Note:
            This method may extend internal bookkeeping lists as needed.
        """
        if req_index is not None:
            if req_index >= self.max_num_reqs:
                raise IndexError(f"req_index {req_index} >= max_num_reqs {self.max_num_reqs}")
            while len(self._req_ids) < req_index:
                self._req_ids.append(None)
                self.req_output_token_ids.append(None)
            if req_index < len(self._req_ids) and self._req_ids[req_index] is not None:
                raise ValueError(f"req_index {req_index} is already occupied by {self._req_ids[req_index]}")
            return req_index

        for i, rid in enumerate(self._req_ids):
            if rid is None:
                return i

        if len(self._req_ids) < self.max_num_reqs:
            return len(self._req_ids)

        raise RuntimeError("SequenceBuffer is full; cannot allocate a new request index.")

    def get_request_indices_with_penalty(self) -> jax.Array:
        """Get indices of requests with penalties.

        Returns:
            Array of indices for requests that have frequency, presence,
            or repetition penalties applied.

        Note:
            Used to optimize penalty application by only processing
            requests that actually need it.
        """
        penalty_req_ids = self.frequency_penalties_reqs | self.presence_penalties_reqs | self.repetition_penalties_reqs
        if not penalty_req_ids:
            return jnp.array([], dtype=jnp.int32)

        indices = [self.req_id_to_index[req_id] for req_id in penalty_req_ids]
        return jnp.array(indices, dtype=jnp.int32)

    def get_active_sampling_params(self, req_index: int) -> dict[str, Any]:
        """Get active sampling parameters for a request.

        Args:
            req_index: Index of the request.

        Returns:
            Dictionary containing active sampling parameters for the request.
            Only includes parameters that are actually in use.

        Note:
            Returns empty dict if the index doesn't contain a valid request.
        """
        if req_index < 0 or req_index >= len(self._req_ids):
            return {}
        req_id = self._req_ids[req_index]
        if req_id is None:
            return {}

        params = {
            "temperature": self.temperature[req_index],
            "top_p": self.top_p[req_index],
            "top_k": self.top_k[req_index],
        }

        if req_id in self.min_p_reqs:
            params["min_p"] = self.min_p[req_index]
        if req_id in self.frequency_penalties_reqs:
            params["frequency_penalty"] = self.frequency_penalties[req_index]
        if req_id in self.presence_penalties_reqs:
            params["presence_penalty"] = self.presence_penalties[req_index]
        if req_id in self.repetition_penalties_reqs:
            params["repetition_penalty"] = self.repetition_penalties[req_index]

        return params

    def clear(self) -> None:
        """Clear all data in the buffer.

        Resets all arrays to their initial values and clears all bookkeeping.

        Note:
            This maintains the buffer structure and capacity but removes
            all request data. Modifies the buffer in-place.
        """
        self._req_ids.clear()
        self.req_id_to_index.clear()
        self.req_output_token_ids.clear()

        self.token_ids = np.zeros_like(self.token_ids)
        self.num_tokens = np.zeros_like(self.num_tokens)
        self.num_tokens_no_spec = np.zeros_like(self.num_tokens_no_spec)
        self.num_prompt_tokens = np.zeros_like(self.num_prompt_tokens)
        self.num_computed_tokens = np.zeros_like(self.num_computed_tokens)

        self.temperature = np.full_like(self.temperature, -1.0)
        self.top_p = np.ones_like(self.top_p)
        self.top_k = np.zeros_like(self.top_k)
        self.min_p = np.zeros_like(self.min_p)
        self.frequency_penalties = np.zeros_like(self.frequency_penalties)
        self.presence_penalties = np.zeros_like(self.presence_penalties)
        self.repetition_penalties = np.ones_like(self.repetition_penalties)

        for req_set in [
            self.greedy_reqs,
            self.random_reqs,
            self.top_p_reqs,
            self.top_k_reqs,
            self.min_p_reqs,
            self.frequency_penalties_reqs,
            self.presence_penalties_reqs,
            self.repetition_penalties_reqs,
            self.has_allowed_token_ids,
            self.sampling_constraints_reqs,
        ]:
            req_set.clear()

        self.min_tokens.clear()
        self.generator_seeds.clear()
        self.num_logprobs.clear()
        self.num_prompt_logprobs.clear()
        self.in_progress_prompt_logprobs_cpu.clear()
        self.bad_words_token_ids.clear()
        self.logit_bias = [None] * self.max_num_reqs

        # Page table - mutate in-place (no commit needed for clear)
        self.page_table.clear()

        if self.allowed_token_ids_mask is not None:
            self.allowed_token_ids_mask = jnp.zeros_like(self.allowed_token_ids_mask, dtype=bool)

        self._update_request_distribution()
        self._layout_version += 1
