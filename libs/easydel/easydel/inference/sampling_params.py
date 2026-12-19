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

"""Sampling parameters and JAX-compatible containers for text generation."""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import field
from enum import Enum, IntEnum
from functools import cached_property
from typing import Annotated, Any

import jax
import numpy as np
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from eformer.pytree import field as pytree_field
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint
from transformers import AutoTokenizer

from .logits_process import (
    FrequencyPenaltyLogitsProcessor,
    LogitsProcessorList,
    MinPLogitsWarper,
    PresencePenaltyLogitsProcessor,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

logger = get_logger(__name__)

_SCALAR_PARAM_FIELDS: tuple[str, ...] = (
    "random_sampling",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "max_tokens",
    "min_tokens",
)


class SamplingType(IntEnum):
    """Sampling strategy (deterministic greedy vs stochastic random)."""

    GREEDY = 0
    RANDOM = 1


class RequestOutputKind(Enum):
    """Output reporting mode for streaming/batch generation requests."""

    CUMULATIVE = 0
    DELTA = 1
    FINAL_ONLY = 2


@auto_pytree
class GuidedDecodingParams:
    """Constrained (guided) decoding configuration; at most one mode may be active."""

    json: str | dict | None = pytree_field(pytree_node=False, default=None)
    regex: str | None = pytree_field(pytree_node=False, default=None)
    choice: list[str] | None = pytree_field(pytree_node=False, default=None)
    grammar: str | None = pytree_field(pytree_node=False, default=None)
    json_object: bool | None = pytree_field(pytree_node=False, default=None)
    backend: str | None = pytree_field(pytree_node=False, default=None)
    backend_was_auto: bool = pytree_field(pytree_node=False, default=False)
    disable_fallback: bool = pytree_field(pytree_node=False, default=False)
    disable_any_whitespace: bool = pytree_field(pytree_node=False, default=False)
    disable_additional_properties: bool = pytree_field(pytree_node=False, default=False)
    whitespace_pattern: str | None = pytree_field(pytree_node=False, default=None)
    structural_tag: str | None = pytree_field(pytree_node=False, default=None)

    def __post_init__(self):
        guide_count = sum(
            (
                self.json is not None,
                self.regex is not None,
                self.choice is not None,
                self.grammar is not None,
                bool(self.json_object),
            )
        )
        if guide_count > 1:
            raise ValueError(
                f"Only one guided decoding mode can be used, but multiple were specified: {dataclasses.asdict(self)}"
            )


def _update_idx1d(x: jax.Array, y: jax.Array, slot: int) -> jax.Array:
    sharding = getattr(x, "sharding", None)
    updated = jax.lax.dynamic_update_slice(x, jnp.asarray(y, dtype=x.dtype).reshape(-1), (slot,))
    if isinstance(sharding, (jax.sharding.NamedSharding, PartitionSpec)):
        return with_sharding_constraint(updated, sharding)
    return updated


def _pad_and_update_row(
    dst: jax.Array,
    src: jax.Array,
    slot: int,
    batch_size: int,
    pad_value: int,
    *,
    ndim: int,
) -> jax.Array:
    """Update row ``slot`` of a 2D ``(B, W)`` or 3D ``(B, N, W)`` int32 buffer, resizing and trimming pad tails."""
    dst_arr = jnp.asarray(dst, dtype=jnp.int32)
    src_arr = jnp.asarray(src, dtype=jnp.int32)
    if ndim == 2:
        if dst_arr.ndim == 1:
            dst_arr = (
                dst_arr.reshape(batch_size, -1)
                if dst_arr.size % batch_size == 0
                else jnp.full((batch_size, dst_arr.size), pad_value, dtype=jnp.int32)
            )
        elif dst_arr.shape[0] != batch_size:
            dst_arr = jnp.full((batch_size, dst_arr.shape[-1]), pad_value, dtype=jnp.int32)
        src_arr = src_arr.reshape(1, -1) if src_arr.ndim <= 1 else src_arr
    else:
        if dst_arr.ndim != 3 or int(dst_arr.shape[0]) != batch_size:
            dst_arr = jnp.empty((batch_size, 0, 0), dtype=jnp.int32)
        if src_arr.ndim == 2:
            src_arr = jnp.empty((1, 0, 0), dtype=jnp.int32) if src_arr.size == 0 else src_arr[None, :, :]
        elif src_arr.ndim != 3:
            src_arr = jnp.empty((1, 0, 0), dtype=jnp.int32)

    target_tail = tuple(max(int(d), int(s)) for d, s in zip(dst_arr.shape[1:], src_arr.shape[1:], strict=True))
    if any(t == 0 for t in target_tail):
        return dst_arr

    def _pad_to(arr: jax.Array) -> jax.Array:
        pads = [(0, 0)] + [(0, t - int(c)) for c, t in zip(arr.shape[1:], target_tail, strict=True)]
        return jnp.pad(arr, pads, constant_values=pad_value) if any(p[1] > 0 for p in pads) else arr

    updated = jax.lax.dynamic_update_slice(_pad_to(dst_arr), _pad_to(src_arr), (slot, *([0] * (ndim - 1))))
    if not isinstance(updated, jax.core.Tracer) and all(int(s) > 0 for s in updated.shape[1:]):
        non_pad = np.asarray(updated != pad_value)
        slices: list[slice] = [slice(None)]
        for axis in range(1, ndim):
            reduce_axes = tuple(a for a in range(ndim) if a != axis)
            has_data = np.any(non_pad, axis=reduce_axes)
            if not np.any(has_data):
                return jnp.empty((batch_size, *([0] * (ndim - 1))), dtype=updated.dtype)
            slices.append(slice(0, int(np.max(np.flatnonzero(has_data))) + 1))
        updated = updated[tuple(slices)]
    return updated


@auto_pytree(frozen=True)
class JitableSamplingParams:
    """JAX-native pytree container of sampling parameters for JIT-compiled paths."""

    random_sampling: jax.Array
    temperature: jax.Array
    top_k: jax.Array
    top_p: jax.Array
    min_p: jax.Array
    repetition_penalty: jax.Array
    frequency_penalty: jax.Array
    presence_penalty: jax.Array
    max_tokens: jax.Array
    min_tokens: jax.Array
    all_stop_token_ids: jax.Array
    bad_words_token_ids: jax.Array
    bad_words_lengths: jax.Array
    allowed_token_ids: jax.Array | None = None

    def insert(self, second_sample: JitableSamplingParams, slot: int) -> JitableSamplingParams:
        """Insert ``second_sample`` at row ``slot`` of this batched parameter container."""
        self = self.view_1d()
        batch_size = int(self.temperature.shape[0])
        all_stop = _pad_and_update_row(
            self.all_stop_token_ids, second_sample.all_stop_token_ids, slot, batch_size, -1, ndim=2
        )
        bad_lens = _pad_and_update_row(
            self.bad_words_lengths, second_sample.bad_words_lengths, slot, batch_size, 0, ndim=2
        )
        bad_ids = _pad_and_update_row(
            self.bad_words_token_ids, second_sample.bad_words_token_ids, slot, batch_size, -100, ndim=3
        )
        if self.allowed_token_ids is None and second_sample.allowed_token_ids is None:
            allowed = None
        else:
            base = (
                self.allowed_token_ids
                if self.allowed_token_ids is not None
                else jnp.empty((batch_size, 0), dtype=jnp.int32)
            )
            src = (
                second_sample.allowed_token_ids
                if second_sample.allowed_token_ids is not None
                else jnp.empty((1, 0), dtype=jnp.int32)
            )
            allowed = _pad_and_update_row(base, src, slot, batch_size, -1, ndim=2)
            if not isinstance(allowed, jax.core.Tracer) and int(allowed.shape[1]) == 0:
                allowed = None

        scalar_updates = {
            f: _update_idx1d(getattr(self, f), getattr(second_sample, f), slot) for f in _SCALAR_PARAM_FIELDS
        }
        return JitableSamplingParams(
            **scalar_updates,
            all_stop_token_ids=all_stop,
            bad_words_token_ids=bad_ids,
            bad_words_lengths=bad_lens,
            allowed_token_ids=allowed,
        )

    def _reshape_scalars(self, *shape: int) -> JitableSamplingParams:
        return dataclasses.replace(self, **{f: getattr(self, f).reshape(*shape) for f in _SCALAR_PARAM_FIELDS})

    def view_1d(self) -> JitableSamplingParams:
        """Reshape per-sample scalar fields to 1D ``(batch_size,)``."""
        return self._reshape_scalars(-1)

    def view_2d(self) -> JitableSamplingParams:
        """Reshape per-sample scalar fields to 2D ``(batch_size, 1)``."""
        return self._reshape_scalars(-1, 1)

    @classmethod
    def init_empty(cls, batch_size: int) -> JitableSamplingParams:
        """Create a neutral no-op ``JitableSamplingParams`` for ``batch_size`` rows."""
        return cls(
            random_sampling=jnp.zeros([batch_size], dtype=jnp.bool_),
            temperature=jnp.full([batch_size], -1.0, dtype=jnp.float32),
            top_k=jnp.zeros([batch_size], dtype=jnp.int32),
            top_p=jnp.ones([batch_size], dtype=jnp.float32),
            min_p=jnp.zeros([batch_size], dtype=jnp.float32),
            repetition_penalty=jnp.ones([batch_size], dtype=jnp.float32),
            frequency_penalty=jnp.zeros([batch_size], dtype=jnp.float32),
            presence_penalty=jnp.zeros([batch_size], dtype=jnp.float32),
            max_tokens=jnp.full([batch_size], -1, dtype=jnp.int32),
            min_tokens=jnp.zeros([batch_size], dtype=jnp.int32),
            all_stop_token_ids=jnp.empty((batch_size, 0), dtype=jnp.int32),
            bad_words_token_ids=jnp.empty((batch_size, 0, 0), dtype=jnp.int32),
            bad_words_lengths=jnp.empty((batch_size, 0), dtype=jnp.int32),
        )

    @classmethod
    def from_host_params(cls, params: SamplingParams) -> JitableSamplingParams:
        """Convert host ``SamplingParams`` to device-ready JAX arrays."""
        if params._bad_words_token_ids:
            max_len = max(len(ids) for ids in params._bad_words_token_ids)
            lengths = jnp.array([len(ids) for ids in params._bad_words_token_ids], dtype=jnp.int32)
            padded_ids = jnp.array(
                [ids + [-100] * (max_len - len(ids)) for ids in params._bad_words_token_ids],
                dtype=jnp.int32,
            )
        else:
            lengths = jnp.empty((0,), dtype=jnp.int32)
            padded_ids = jnp.empty((0, 0), dtype=jnp.int32)

        return cls(
            random_sampling=jnp.asarray(params.sampling_type.value == SamplingType.RANDOM.value, dtype=jnp.bool),
            temperature=jnp.asarray(params.temperature, dtype=jnp.float32),
            top_k=jnp.asarray(params.top_k, dtype=jnp.int32),
            top_p=jnp.asarray(params.top_p, dtype=jnp.float32),
            min_p=jnp.asarray(params.min_p, dtype=jnp.float32),
            repetition_penalty=jnp.asarray(params.repetition_penalty, dtype=jnp.float32),
            frequency_penalty=jnp.asarray(params.frequency_penalty, dtype=jnp.float32),
            presence_penalty=jnp.asarray(params.presence_penalty, dtype=jnp.float32),
            max_tokens=jnp.asarray(params.max_tokens if params.max_tokens is not None else -1, dtype=jnp.int32),
            min_tokens=jnp.asarray(params.min_tokens, dtype=jnp.int32),
            all_stop_token_ids=jnp.asarray(list(params.all_stop_token_ids), dtype=jnp.int32),
            bad_words_token_ids=padded_ids,
            bad_words_lengths=lengths,
            allowed_token_ids=jnp.asarray(params.allowed_token_ids, dtype=jnp.int32)
            if params.allowed_token_ids
            else None,
        )

    def get_logits_warper(self) -> LogitsProcessorList:
        """Build a ``LogitsProcessorList`` of temperature, top-k, top-p, and min-p warpers."""
        return LogitsProcessorList(
            [
                TemperatureLogitsWarper(temperature=self.temperature),
                TopKLogitsWarper(top_k=self.top_k, min_tokens_to_keep=1),
                TopPLogitsWarper(top_p=self.top_p, min_tokens_to_keep=1),
                MinPLogitsWarper(min_p=self.min_p, min_tokens_to_keep=1),
            ]
        )

    def get_logits_processor(self) -> LogitsProcessorList:
        """Build a ``LogitsProcessorList`` of presence, frequency, and repetition penalty processors."""
        return LogitsProcessorList(
            [
                PresencePenaltyLogitsProcessor(self.presence_penalty),
                FrequencyPenaltyLogitsProcessor(self.frequency_penalty),
                RepetitionPenaltyLogitsProcessor(self.repetition_penalty),
            ]
        )

    @cached_property
    def logits_processor(self) -> LogitsProcessorList:
        return self.get_logits_processor()

    @cached_property
    def logits_warper(self) -> LogitsProcessorList:
        return self.get_logits_warper()

    def make_jitable(self) -> JitableSamplingParams:
        return self


@auto_pytree
class SamplingParams:
    """Host-side sampling configuration for text generation."""

    n: int = 1
    best_of: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    temperature: float | None = 1.0
    top_p: float = 1.0
    min_p: float = 0.0
    top_k: int = 0
    seed: int | None = None

    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    stop_pattern: str | None = None
    bad_words: list[str] = field(default_factory=list)
    ignore_eos: bool = False
    max_tokens: int | None = 16
    min_tokens: int = 0

    logprobs: int | None = None
    prompt_logprobs: int | None = None
    detokenize: bool = True
    skip_special_tokens: bool = False
    spaces_between_special_tokens: bool = True
    include_stop_str_in_output: bool = False
    output_kind: RequestOutputKind = RequestOutputKind.CUMULATIVE
    ignore_stop_strings_in_reasoning: bool | None = True

    truncate_prompt_tokens: Annotated[int, "ge=1"] | None = None
    guided_decoding: GuidedDecodingParams | None = None
    logit_bias: dict[int, float] | None = None
    allowed_token_ids: list[int] | None = None
    extra_args: dict[str, Any] | None = field(default_factory=dict)

    _real_n: int | None = field(default=None, init=False)
    _output_text_buffer_length: int = field(default=0, init=False)
    _all_stop_token_ids: set[int] = field(default_factory=set, init=False)
    _bad_words_token_ids: list[list[int]] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.best_of is not None:
            if self.best_of < self.n:
                raise ValueError(f"best_of ({self.best_of}) must be >= n ({self.n}).")
            if not self._real_n:
                self._real_n = self.n
                self.n = self.best_of
        if self.temperature is None:
            self.temperature = 1
        if 0 < self.temperature < 1e-2:
            logger.warning(
                f"temperature {self.temperature} is below {1e-2}, which may cause numerical instability. "
                f"Clamping to {1e-2}."
            )
            self.temperature = 1e-2
        if self.seed == -1:
            self.seed = None
        if self.max_tokens is not None and self.max_tokens < 0:
            logger.debug("Received negative max_tokens (%s); treating as auto-infer.", self.max_tokens)
            self.max_tokens = None
        if isinstance(self.stop, str):
            self.stop = [self.stop]
        if self.logprobs is True:
            self.logprobs = 1
        if self.prompt_logprobs is True:
            self.prompt_logprobs = 1
        if self.stop and not self.include_stop_str_in_output:
            self._output_text_buffer_length = max(0, max(len(s) for s in self.stop) - 1)

        self._verify_args()

        if self.temperature < 1e-5:
            self.top_p = 1.0
            self.top_k = 0
            self.min_p = 0.0
            self._verify_greedy_sampling()

        self._all_stop_token_ids = set(self.stop_token_ids)

    def _verify_args(self) -> None:
        if self.n < 1:
            raise ValueError(f"n must be at least 1, got {self.n}.")
        if not math.isfinite(self.presence_penalty) or not -2.0 <= self.presence_penalty <= 2.0:
            raise ValueError(f"presence_penalty must be in [-2, 2], got {self.presence_penalty}.")
        if not math.isfinite(self.frequency_penalty) or not -2.0 <= self.frequency_penalty <= 2.0:
            raise ValueError(f"frequency_penalty must be in [-2, 2], got {self.frequency_penalty}.")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}.")
        if self.temperature is None:
            raise ValueError("temperature must be set before validation")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {self.temperature}.")
        if not math.isfinite(self.top_p) or not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}.")
        if not math.isfinite(self.min_p) or not 0.0 <= self.min_p <= 1.0:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}.")
        if self.top_k < -1:
            raise ValueError(f"top_k must be >= -1, got {self.top_k}.")
        if self.min_tokens < 0:
            raise ValueError(f"min_tokens must be non-negative, got {self.min_tokens}.")
        if self.max_tokens is not None and self.min_tokens > self.max_tokens:
            raise ValueError(f"min_tokens ({self.min_tokens}) must be <= max_tokens ({self.max_tokens}).")
        if self.truncate_prompt_tokens is not None and self.truncate_prompt_tokens < 1:
            raise ValueError(f"truncate_prompt_tokens must be >= 1, got {self.truncate_prompt_tokens}.")
        if self.stop and not self.detokenize:
            raise ValueError("stop strings require detokenize=True.")

    def _verify_greedy_sampling(self) -> None:
        if self.n > 1:
            raise ValueError(f"n must be 1 for greedy sampling, got {self.n}.")

    def update_with_generation_config(
        self,
        generation_config: dict[str, Any],
        model_eos_token_id: int | list[int] | tuple[int, ...] | None = None,
    ) -> SamplingParams:
        """Incorporate model and generation-config EOS token IDs unless ``ignore_eos`` is set."""
        all_stop_ids = self._all_stop_token_ids.copy()
        model_eos_set: set[int] = set()
        if model_eos_token_id is not None:
            if isinstance(model_eos_token_id, int):
                model_eos_set.add(model_eos_token_id)
            else:
                model_eos_set.update(int(tid) for tid in model_eos_token_id if tid is not None)
        if model_eos_set and not self.ignore_eos:
            all_stop_ids.update(model_eos_set)

        new_stop_token_ids = self.stop_token_ids
        if (eos_ids := generation_config.get("eos_token_id")) is not None:
            eos_ids_set = {eos_ids} if isinstance(eos_ids, int) else {int(tid) for tid in eos_ids if tid is not None}
            eos_ids_set -= model_eos_set
            if eos_ids_set and not self.ignore_eos:
                new_stop_token_ids = list(set(self.stop_token_ids) | eos_ids_set)
                all_stop_ids.update(eos_ids_set)

        self.stop_token_ids = new_stop_token_ids
        self._all_stop_token_ids = all_stop_ids
        return self

    def update_with_tokenizer(self, tokenizer: AutoTokenizer) -> SamplingParams:
        """Encode ``bad_words`` strings into token ID sequences and validate against vocab bounds."""
        if not self.bad_words:
            return self
        bad_words_token_ids: list[list[int]] = []
        for word in self.bad_words:
            for add_prefix_space in (False, True):
                token_ids = tokenizer.encode(
                    text=(" " if add_prefix_space else "") + word.lstrip(), add_special_tokens=False
                )
                if not add_prefix_space or (bad_words_token_ids and token_ids != bad_words_token_ids[-1]):
                    bad_words_token_ids.append(token_ids)

        raw_vocab = getattr(tokenizer, "vocab_size", 0) or 0
        try:
            total_vocab = len(tokenizer)
        except TypeError:
            total_vocab = 0
        vocab_size = max(int(raw_vocab), int(total_vocab)) or int(getattr(tokenizer, "model_max_length", 0) or 0)
        invalid_ids = [tid for ids in bad_words_token_ids for tid in ids if not (0 <= tid < vocab_size)]
        if invalid_ids:
            raise ValueError(
                f"Bad words resulted in invalid token IDs: {invalid_ids}. "
                f"All token IDs must be within the vocab size of {vocab_size}."
            )
        self._bad_words_token_ids = bad_words_token_ids
        return self

    @property
    def sampling_type(self) -> SamplingType:
        return SamplingType.GREEDY if (self.temperature is None or self.temperature < 1e-5) else SamplingType.RANDOM

    @property
    def all_stop_token_ids(self) -> set[int]:
        return self._all_stop_token_ids

    @property
    def bad_words_token_ids(self) -> list[list[int]] | None:
        return self._bad_words_token_ids

    def make_jitable(self) -> JitableSamplingParams:
        """Convert to a device-ready ``JitableSamplingParams`` instance."""
        if self.bad_words and self._bad_words_token_ids is None:
            raise RuntimeError("Must call `update_with_tokenizer()` before `make_jitable()` when `bad_words` is set.")
        return JitableSamplingParams.from_host_params(self)

    def clone(self) -> SamplingParams:
        return copy.deepcopy(self)


@auto_pytree
class BeamSearchParams:
    """Beam search decoding parameters."""

    beam_width: int
    max_tokens: int
    ignore_eos: bool = False
    temperature: float = 0.0
    length_penalty: float = 1.0
    include_stop_str_in_output: bool = False
