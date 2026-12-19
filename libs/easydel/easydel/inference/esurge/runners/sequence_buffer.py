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

"""Sequence buffer for managing active token sequences, page tables, and sampling metadata."""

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


def _fill_slice(arr, fill_val, num_reqs, padded_num_reqs):
    """Pad/trim ``arr`` along axis 0 to ``padded_num_reqs`` and fill rows ``>= num_reqs`` with ``fill_val``."""
    padding = ((0, max(0, padded_num_reqs - arr.shape[0])),) + ((0, 0),) * (arr.ndim - 1)
    values = jnp.pad(arr, padding, constant_values=fill_val)[:padded_num_reqs]
    active = (jnp.arange(padded_num_reqs) < num_reqs).reshape((padded_num_reqs,) + (1,) * (arr.ndim - 1))
    return jnp.where(active, values, fill_val)


@ejit(static_argnames=("padded_num_reqs", "padded_prompt_len"))
def pack_prompts(token_ids, num_prompt_tokens, padded_num_reqs, padded_prompt_len, pad_id):
    """Pack prompt tokens to ``[padded_num_reqs, padded_prompt_len]``, filling non-prompt positions with ``pad_id``."""
    tokens = jnp.pad(
        token_ids,
        ((0, max(0, padded_num_reqs - token_ids.shape[0])), (0, max(0, padded_prompt_len - token_ids.shape[1]))),
        constant_values=pad_id,
    )[:padded_num_reqs, :padded_prompt_len]
    lengths = jnp.pad(num_prompt_tokens, (0, max(0, padded_num_reqs - num_prompt_tokens.shape[0])))[:padded_num_reqs]
    return jnp.where(jnp.arange(padded_prompt_len)[None, :] < lengths[:, None], tokens, pad_id)


@ejit(static_argnames=("padded_num_reqs",))
def build_sampling_arrays(temperature, min_p, top_p, top_k, num_reqs, padded_num_reqs):
    """Build padded sampling arrays with neutral defaults ``(-1, 0, 1, 0)`` for inactive rows."""
    return (
        _fill_slice(temperature, -1.0, num_reqs, padded_num_reqs).astype(jnp.float32),
        _fill_slice(min_p, 0.0, num_reqs, padded_num_reqs).astype(jnp.float32),
        _fill_slice(top_p, 1.0, num_reqs, padded_num_reqs).astype(jnp.float32),
        _fill_slice(top_k, 0, num_reqs, padded_num_reqs).astype(jnp.int32),
    )


@ejit(static_argnames=("vocab_size", "max_allowed"))
def build_allowed_mask(allowed_ids_padded, allowed_lens, vocab_size, max_allowed):
    """Build a ``[rows, vocab_size]`` boolean mask with ``True`` for disallowed token IDs."""
    rows = jnp.arange(allowed_ids_padded.shape[0])[:, None]
    valid = (jnp.arange(max_allowed)[None, :] < allowed_lens[:, None]) & (
        (allowed_ids_padded >= 0) & (allowed_ids_padded < vocab_size)
    )
    indices = jnp.where(valid, allowed_ids_padded, vocab_size)
    return jnp.ones((allowed_ids_padded.shape[0], vocab_size), dtype=bool).at[rows, indices].set(False, mode="drop")


@ejit(static_argnums=(2, 3))
def fill_slice(arr, fill_val, num_reqs, padded_num_reqs):
    """Fill inactive rows ``>= num_reqs`` with ``fill_val`` and return the ``padded_num_reqs`` prefix."""
    return _fill_slice(arr, fill_val, num_reqs, padded_num_reqs)


@dataclass(frozen=True)
class DecodeRowInfo:
    """Host description of an active decode request and its batch token offset."""

    req_id: str
    req_index: int
    token_offset: int
    num_computed_tokens: int


@dataclass(frozen=True)
class ModelRunBatch:
    """Independent host snapshot of a flattened execution batch in request-row order."""

    req_ids: tuple[str, ...]
    input_ids: np.ndarray
    position_ids: np.ndarray
    request_indices: np.ndarray
    scheduled_token_counts: tuple[int, ...]
    decode_rows: tuple[DecodeRowInfo, ...]


def swap_rows(arr, i1, i2):
    """Swap rows ``i1`` and ``i2`` (in-place for NumPy, functional update for JAX)."""
    if isinstance(arr, np.ndarray):
        tmp = arr[i1].copy()
        arr[i1] = arr[i2]
        arr[i2] = tmp
        return arr
    if hasattr(arr, "at"):
        row_i1, row_i2 = arr[i1], arr[i2]
        return arr.at[i1].set(row_i2).at[i2].set(row_i1)
    out = np.asarray(arr).copy()
    tmp = out[i1].copy()
    out[i1] = out[i2]
    out[i2] = tmp
    return out


def move_row(arr, from_idx, to_idx):
    """Copy row ``from_idx`` to ``to_idx`` (in-place for NumPy, functional update for JAX)."""
    if isinstance(arr, np.ndarray):
        arr[to_idx] = arr[from_idx]
        return arr
    if hasattr(arr, "at"):
        return arr.at[to_idx].set(arr[from_idx])
    out = np.asarray(arr).copy()
    out[to_idx] = out[from_idx]
    return out


class SequenceBuffer:
    """Mutable CPU-side buffer tracking active requests, tokens, sampling params, and page tables."""

    _COUNT_DEFAULTS: tuple[tuple[str, int, Any], ...] = (
        ("num_tokens", 0, np.int32),
        ("num_tokens_no_spec", 0, np.int32),
        ("num_prompt_tokens", 0, np.int32),
        ("num_computed_tokens", 0, np.int32),
    )
    _SAMPLING_DEFAULTS: tuple[tuple[str, int | float, Any], ...] = (
        ("temperature", -1.0, np.float32),
        ("top_p", 1.0, np.float32),
        ("top_k", 0, np.int32),
        ("min_p", 0.0, np.float32),
        ("frequency_penalties", 0.0, np.float32),
        ("presence_penalties", 0.0, np.float32),
        ("repetition_penalties", 1.0, np.float32),
    )
    _ROW_DEFAULTS = _COUNT_DEFAULTS + _SAMPLING_DEFAULTS
    _REQ_SET_NAMES: tuple[str, ...] = (
        "greedy_reqs",
        "random_reqs",
        "top_p_reqs",
        "top_k_reqs",
        "min_p_reqs",
        "frequency_penalties_reqs",
        "presence_penalties_reqs",
        "repetition_penalties_reqs",
        "has_allowed_token_ids",
    )
    _INDEX_DICT_NAMES: tuple[str, ...] = ("min_tokens", "generator_seeds", "bad_words_token_ids")
    _REQ_DICT_NAMES: tuple[str, ...] = ("num_logprobs", "num_prompt_logprobs", "in_progress_prompt_logprobs_cpu")

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        vocab_size: int,
        page_sizes: list[int],
        sharding: jax.sharding.Sharding | None = None,
    ):
        """Initialize sequence arrays, tracking sets, sparse metadata, and page table."""
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        self.vocab_size = int(vocab_size)

        self.token_ids = np.zeros((max_num_reqs, max_model_len), dtype=np.int32)
        for name, default, dtype in self._ROW_DEFAULTS:
            setattr(self, name, np.full((max_num_reqs,), default, dtype=dtype))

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
        self.request_distribution = [0, 0, len(self.req_id_to_index)]

    @property
    def req_ids(self) -> list[str | None]:
        """Request IDs indexed by row slot, with ``None`` for holes."""
        return self._req_ids

    @property
    def num_reqs(self) -> int:
        """Number of active requests currently in the buffer."""
        return len(self.req_id_to_index)

    @property
    def num_slots(self) -> int:
        """Number of materialized row slots (including holes)."""
        return len(self._req_ids)

    @property
    def layout_version(self) -> int:
        """Monotonic version incremented on row-layout or membership changes."""
        return self._layout_version

    @property
    def all_greedy(self) -> bool:
        """Whether all active requests use greedy sampling."""
        return len(self.random_reqs) == 0

    @property
    def all_random(self) -> bool:
        """Whether all active requests use stochastic sampling."""
        return len(self.greedy_reqs) == 0

    @property
    def no_top_p(self) -> bool:
        """Whether no active request uses top-p sampling."""
        return len(self.top_p_reqs) == 0

    @property
    def no_top_k(self) -> bool:
        """Whether no active request uses top-k sampling."""
        return len(self.top_k_reqs) == 0

    @property
    def no_min_p(self) -> bool:
        """Whether no active request uses min-p sampling."""
        return len(self.min_p_reqs) == 0

    @property
    def no_penalties(self) -> bool:
        """Whether no active request uses presence, frequency, or repetition penalties."""
        return not (self.presence_penalties_reqs or self.frequency_penalties_reqs or self.repetition_penalties_reqs)

    @property
    def max_num_logprobs(self) -> int | None:
        """Maximum requested logprobs across active requests, or ``None``."""
        return max(self.num_logprobs.values()) if self.num_logprobs else None

    @property
    def no_prompt_logprob(self) -> bool:
        """Whether no active request needs prompt log probabilities."""
        return not self.num_prompt_logprobs

    @property
    def no_allowed_token_ids(self) -> bool:
        """Whether no active request restricts allowed token IDs."""
        return len(self.has_allowed_token_ids) == 0

    def _ensure_logit_bias_capacity(self, upto_idx: int) -> None:
        if len(self.logit_bias) <= upto_idx:
            self.logit_bias.extend([None] * (upto_idx + 1 - len(self.logit_bias)))

    def begin_sequence(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        page_ids: tuple[list[int], ...] | None = None,
    ) -> int:
        """Admit a text sequence and return its allocated row index."""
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
        """Snapshot pending tokens into a host execution batch without advancing state."""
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
        """Add a request's tokens, page-table entries, and sampling parameters in-place."""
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

        num_prompt_tokens_val = min(len(request.prompt_token_ids), self.max_model_len)
        self.num_prompt_tokens[req_index] = num_prompt_tokens_val
        if num_prompt_tokens_val:
            self.token_ids[req_index, :num_prompt_tokens_val] = np.asarray(
                request.prompt_token_ids[:num_prompt_tokens_val], dtype=np.int32
            )

        if request.output_token_ids:
            output_tokens_to_copy = request.output_token_ids[: self.max_model_len - num_prompt_tokens_val]
            if output_tokens_to_copy:
                end_idx = min(num_prompt_tokens_val + len(output_tokens_to_copy), self.max_model_len)
                self.token_ids[req_index, num_prompt_tokens_val:end_idx] = np.asarray(
                    output_tokens_to_copy, dtype=np.int32
                )

        capped_num_tokens = min(int(request.num_tokens), self.max_model_len)
        self.num_tokens[req_index] = capped_num_tokens
        self.num_tokens_no_spec[req_index] = capped_num_tokens
        self.num_computed_tokens[req_index] = min(int(request.num_computed_tokens), self.max_model_len)
        self.page_table.add_row(request.page_ids, req_index)

        sampling_params = request.sampling_params
        if sampling_params is None:
            raise ValueError("pooling requests not supported yet")
        self._process_sampling_params(sampling_params, req_id, req_index)
        self._process_optional_params(request, sampling_params, req_id, req_index)
        self._update_request_distribution()
        self._layout_version += 1

    def remove_request(self, req_id: str) -> int | None:
        """Remove a request and clear its slot in-place; return its former index or ``None``."""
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
        for name, default, _ in self._ROW_DEFAULTS:
            getattr(self, name)[req_index] = default
        self.page_table.clear_row(req_index)

        for name in self._REQ_SET_NAMES:
            getattr(self, name).discard(req_id)
        for name in self._INDEX_DICT_NAMES:
            getattr(self, name).pop(req_index, None)
        for name in self._REQ_DICT_NAMES:
            getattr(self, name).pop(req_id, None)

        self._ensure_logit_bias_capacity(req_index)
        self.logit_bias[req_index] = None
        if self.allowed_token_ids_mask is not None:
            self.allowed_token_ids_mask = self.allowed_token_ids_mask.at[req_index].set(False)

        self._update_request_distribution()
        self._layout_version += 1
        return req_index

    def compact_holes_in_range(self, lo: int, hi: int) -> None:
        """Shift non-empty rows forward within ``[lo, hi)`` to push holes to the tail."""
        lo = max(0, int(lo))
        hi = min(int(hi), len(self._req_ids))
        if lo >= hi:
            return
        write = lo
        vacated_sources: list[int] = []
        for read in range(lo, hi):
            if self._req_ids[read] is not None:
                if read != write:
                    self._move_request(read, write, clear_source_tokens=False)
                    vacated_sources.append(read)
                write += 1
        for row in vacated_sources:
            if row >= write:
                self.token_ids[row] = 0
        if write < hi:
            self._update_request_distribution()

    def trim_trailing_empty_slots(self) -> None:
        """Drop trailing ``None`` slots from materialized slot lists."""
        trimmed = False
        while self._req_ids and self._req_ids[-1] is None:
            self._req_ids.pop()
            if self.req_output_token_ids:
                self.req_output_token_ids.pop()
            trimmed = True
        if trimmed:
            self._update_request_distribution()

    def swap_states(self, i1: int, i2: int) -> None:
        """Exchange all request data between row indices ``i1`` and ``i2`` in-place."""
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

        self.token_ids = swap_rows(self.token_ids, i1, i2)
        for name, _, _ in self._ROW_DEFAULTS:
            setattr(self, name, swap_rows(getattr(self, name), i1, i2))
        if self.allowed_token_ids_mask is not None:
            self.allowed_token_ids_mask = swap_rows(self.allowed_token_ids_mask, i1, i2)

        for name in self._INDEX_DICT_NAMES:
            swap_dict_values(getattr(self, name), i1, i2)
        self.logit_bias[i1], self.logit_bias[i2] = self.logit_bias[i2], self.logit_bias[i1]
        self.page_table.swap_row(i1, i2)

        self._update_request_distribution()
        self._layout_version += 1

    def condense(self, empty_req_indices: list[int]) -> None:
        """Fill holes below ``num_reqs`` from trailing live rows so active requests stay contiguous."""
        num_reqs = self.num_reqs
        if num_reqs == 0:
            self._req_ids.clear()
            self.req_output_token_ids.clear()
            return
        if not empty_req_indices:
            return

        live_end = min(num_reqs, len(self._req_ids))
        holes = [i for i in range(live_end) if self._req_ids[i] is None]
        sources = [i for i in range(len(self._req_ids) - 1, live_end - 1, -1) if self._req_ids[i] is not None]
        for hole, src in zip(holes, sources, strict=True):
            self._move_request(src, hole)

        del self._req_ids[self.num_reqs :]
        del self.req_output_token_ids[self.num_reqs :]
        self._update_request_distribution()

    def _move_request(self, from_idx: int, to_idx: int, *, clear_source_tokens: bool = True) -> None:
        """Relocate a request row from ``from_idx`` to ``to_idx`` and reset the source slot."""
        req_id = self._req_ids[from_idx]
        if req_id is None:
            logger.debug("_move_request called on empty slot from_idx=%s", from_idx)
            return

        self._req_ids[to_idx] = req_id
        self._req_ids[from_idx] = None
        self.req_output_token_ids[to_idx] = self.req_output_token_ids[from_idx]
        self.req_output_token_ids[from_idx] = None
        self.req_id_to_index[req_id] = to_idx

        self.token_ids = move_row(self.token_ids, from_idx, to_idx)
        if clear_source_tokens:
            self.token_ids[from_idx] = 0
        for name, default, _ in self._ROW_DEFAULTS:
            arr = move_row(getattr(self, name), from_idx, to_idx)
            arr[from_idx] = default
            setattr(self, name, arr)

        self.page_table.move_row(from_idx, to_idx)
        self.page_table.clear_row(from_idx)
        self._move_sparse_data(from_idx, to_idx)
        self._layout_version += 1

    def _move_sparse_data(self, from_idx: int, to_idx: int) -> None:
        """Move sparse row-indexed metadata from ``from_idx`` to ``to_idx``."""
        for name in self._INDEX_DICT_NAMES:
            mapping = getattr(self, name)
            if from_idx in mapping:
                mapping[to_idx] = mapping.pop(from_idx)
        self.logit_bias[to_idx] = self.logit_bias[from_idx]
        self.logit_bias[from_idx] = None
        if self.allowed_token_ids_mask is not None:
            mask = self.allowed_token_ids_mask.at[to_idx].set(self.allowed_token_ids_mask[from_idx])
            self.allowed_token_ids_mask = mask.at[from_idx].set(False)

    def _process_sampling_params(self, sampling_params: SamplingParams, req_id: str, req_index: int) -> None:
        """Store core sampling parameters and update active-strategy tracking sets."""
        for name, default, _ in self._SAMPLING_DEFAULTS:
            getattr(self, name)[req_index] = default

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

        for param_attr, arr_name, set_name, neutral in (
            ("frequency_penalty", "frequency_penalties", "frequency_penalties_reqs", 0.0),
            ("presence_penalty", "presence_penalties", "presence_penalties_reqs", 0.0),
            ("repetition_penalty", "repetition_penalties", "repetition_penalties_reqs", 1.0),
        ):
            val = getattr(sampling_params, param_attr)
            if val != neutral:
                getattr(self, arr_name)[req_index] = val
                getattr(self, set_name).add(req_id)

    def _process_optional_params(
        self,
        request: CachedRequestState,
        sampling_params: SamplingParams,
        req_id: str,
        req_index: int,
    ) -> None:
        """Store sparse/optional sampling constraints and logprob settings."""
        if sampling_params.min_tokens:
            self.min_tokens[req_index] = (sampling_params.min_tokens, sampling_params.all_stop_token_ids)

        seed = sampling_params.seed if sampling_params.seed is not None else getattr(request, "generator_seed", None)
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

    def _set_allowed_token_ids(self, req_id: str, req_index: int, allowed_token_ids: list[int]) -> None:
        """Update the inverted disallowed-token mask (``True`` = disallowed) for ``req_index``."""
        if any((t < 0 or t >= self.vocab_size) for t in allowed_token_ids):
            raise ValueError(f"allowed_token_ids must be within [0, {self.vocab_size})")
        self.has_allowed_token_ids.add(req_id)
        mask = self.allowed_token_ids_mask
        if mask is None:
            mask = jnp.zeros((self.max_num_reqs, self.vocab_size), dtype=bool)
        mask = mask.at[req_index].set(True)
        if allowed_token_ids:
            mask = mask.at[req_index, allowed_token_ids].set(False)
        self.allowed_token_ids_mask = mask

    def _allocate_index(self, req_index: int | None) -> int:
        """Allocate or validate a slot index for a newly admitted request."""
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
        """Return int32 row indices of requests with any active history penalty."""
        penalty_req_ids = self.frequency_penalties_reqs | self.presence_penalties_reqs | self.repetition_penalties_reqs
        if not penalty_req_ids:
            return jnp.array([], dtype=jnp.int32)
        return jnp.array([self.req_id_to_index[req_id] for req_id in penalty_req_ids], dtype=jnp.int32)

    def get_active_sampling_params(self, req_index: int) -> dict[str, Any]:
        """Return active sampling parameter values for ``req_index``, or ``{}`` if empty."""
        if req_index < 0 or req_index >= len(self._req_ids) or self._req_ids[req_index] is None:
            return {}
        req_id = self._req_ids[req_index]
        params = {
            "temperature": self.temperature[req_index],
            "top_p": self.top_p[req_index],
            "top_k": self.top_k[req_index],
        }
        for key, arr_name, set_name in (
            ("min_p", "min_p", "min_p_reqs"),
            ("frequency_penalty", "frequency_penalties", "frequency_penalties_reqs"),
            ("presence_penalty", "presence_penalties", "presence_penalties_reqs"),
            ("repetition_penalty", "repetition_penalties", "repetition_penalties_reqs"),
        ):
            if req_id in getattr(self, set_name):
                params[key] = getattr(self, arr_name)[req_index]
        return params

    def clear(self) -> None:
        """Reset all arrays, bookkeeping maps/sets, and page-table state in-place."""
        self._req_ids.clear()
        self.req_id_to_index.clear()
        self.req_output_token_ids.clear()

        self.token_ids.fill(0)
        for name, default, _ in self._ROW_DEFAULTS:
            getattr(self, name).fill(default)
        for name in self._REQ_SET_NAMES + self._INDEX_DICT_NAMES + self._REQ_DICT_NAMES:
            getattr(self, name).clear()

        self.logit_bias = [None] * self.max_num_reqs
        self.page_table.clear()
        if self.allowed_token_ids_mask is not None:
            self.allowed_token_ids_mask = jnp.zeros_like(self.allowed_token_ids_mask, dtype=bool)
        self._update_request_distribution()
        self._layout_version += 1
