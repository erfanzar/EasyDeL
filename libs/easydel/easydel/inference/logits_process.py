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

"""Logits processors and warpers for controlling token probability distributions during decoding."""

from __future__ import annotations

import inspect
import typing as tp

import jax
import jax.lax as lax
import jax.numpy as jnp
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree

from easydel.infra.utils import add_start_docstrings
from easydel.utils.compiling_utils import hash_fn

logger = get_logger(__name__)


def _token_counts_from_ids(input_ids: jnp.ndarray, vocab_size: int, cur_len: int | jnp.ndarray) -> jnp.ndarray:
    """Compute per-row token occurrence counts ``[B, V]`` in ``int32`` via sparse scatter."""
    batch_size, seq_len = input_ids.shape
    cur_len_arr = jnp.asarray(cur_len)
    bound = cur_len_arr[:, None] if cur_len_arr.ndim == 1 else cur_len_arr
    valid = jnp.arange(seq_len)[None, :] < bound
    ids = input_ids.astype(jnp.int32)
    in_bounds = valid & (ids >= 0) & (ids < vocab_size)
    safe_ids = jnp.where(in_bounds, ids, vocab_size)
    rows = jnp.broadcast_to(jnp.arange(batch_size, dtype=jnp.int32)[:, None], safe_ids.shape)
    return (
        jnp.zeros((batch_size, vocab_size + 1), dtype=jnp.int32)
        .at[rows, safe_ids]
        .add(in_bounds.astype(jnp.int32), mode="drop")[:, :vocab_size]
    )


def _hash_processor_configuration(self) -> int:
    """Hash dataclass callables by type so equality remains consistent without touching device arrays."""
    return hash(type(self))


def _apply_conditional_param(
    param: tp.Any,
    scores: jnp.ndarray,
    active_predicate: tp.Callable[[jnp.ndarray], jnp.ndarray],
    apply_fn: tp.Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    *,
    dtype: jnp.dtype = jnp.float32,
    mask_rows: bool = True,
) -> jnp.ndarray:
    """Dispatch a scalar or per-row parameter through ``lax.cond`` without tracing inactive branches."""
    arr = jnp.asarray(param)
    if arr.ndim == 0:
        val = arr.astype(dtype)
        return lax.cond(active_predicate(val), lambda s: apply_fn(s, val), lambda s: s, scores)
    col = arr.reshape(scores.shape[0], 1).astype(dtype)
    active = active_predicate(col)
    return lax.cond(
        jnp.any(active),
        lambda s: jnp.where(active, apply_fn(s, col), s) if mask_rows else apply_fn(s, col),
        lambda s: s,
        scores,
    )


def _force_token_at_step(scores: jnp.ndarray, token_id: int, condition: jnp.ndarray) -> jnp.ndarray:
    """Force ``token_id`` to logit ``0`` and all others to ``-inf`` when ``condition`` holds."""
    forced = (
        jnp.full(scores.shape, -float("inf"), dtype=scores.dtype).at[:, token_id].set(jnp.asarray(0, dtype=scores.dtype))
    )
    return jnp.where(condition, forced, scores)


LOGITS_PROCESSOR_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`jnp.ndarray` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary.
        scores (`jnp.ndarray` of shape `(batch_size, config.vocab_size)`):
            Prediction scores of a language modeling head.
        kwargs (`Dict[str, Any]`, *optional*):
            Additional logits processor specific kwargs.

    Return:
        `jnp.ndarray` of shape `(batch_size, config.vocab_size)`: The processed prediction scores.
"""


class LogitsProcessor:
    """Abstract base class for logits processors applied before sampling."""

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        """Apply processor to ``scores``."""
        raise NotImplementedError(
            f"{self.__class__} is an abstract class. Only classes inheriting this class can be called."
        )

    __hash__ = hash_fn


class LogitsWarper:
    """Abstract base class for logits warpers that rescale/filter next-token distributions."""

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        """Apply warper to ``scores``."""
        raise NotImplementedError(
            f"{self.__class__} is an abstract class. Only classes inheriting this class can be called."
        )

    __hash__ = hash_fn


@auto_pytree
class EmptyProcessor(LogitsProcessor):
    """No-op ``LogitsProcessor`` returning scores unchanged."""

    __hash__ = _hash_processor_configuration

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        return scores


class LogitsProcessorList(list):
    """Sequential chain of ``LogitsProcessor`` / ``LogitsWarper`` callables with kwarg routing."""

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int, **kwargs) -> jnp.ndarray:
        """Apply every processor/warper in order, forwarding accepted extra keyword arguments."""
        for processor in self:
            extra_args = list(inspect.signature(processor.__call__).parameters.values())[3:]
            required = [
                arg.name
                for arg in extra_args
                if arg.default is inspect.Parameter.empty
                and arg.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ]
            missing = [name for name in required if name not in kwargs]
            if missing:
                raise ValueError(f"Missing required parameters {missing} for logits processor {processor.__class__}.")
            accepts_kwargs = any(arg.kind is inspect.Parameter.VAR_KEYWORD for arg in extra_args)
            accepted = {arg.name for arg in extra_args if arg.kind is not inspect.Parameter.POSITIONAL_ONLY}
            processor_kwargs = kwargs if accepts_kwargs else {k: v for k, v in kwargs.items() if k in accepted}
            positional = [
                kwargs.get(arg.name, arg.default) for arg in extra_args if arg.kind is inspect.Parameter.POSITIONAL_ONLY
            ]
            scores = processor(input_ids, scores, cur_len, *positional, **processor_kwargs)
        return scores

    __hash__ = hash_fn


@auto_pytree
class TemperatureLogitsWarper(LogitsWarper):
    """Divide logits by ``temperature`` in float32 (non-positive values disable scaling)."""

    __hash__ = _hash_processor_configuration
    temperature: jnp.ndarray

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        temp = jnp.asarray(self.temperature)
        if temp.ndim == 0:
            return lax.cond(
                temp > 0,
                lambda x, t: (x.astype(jnp.float32) / t.astype(jnp.float32)).astype(x.dtype),
                lambda x, _t: x,
                scores,
                temp,
            )
        temp_col = temp.reshape(scores.shape[0], 1).astype(jnp.float32)
        active = temp_col > 0
        scaled = (scores.astype(jnp.float32) / jnp.where(active, temp_col, 1.0)).astype(scores.dtype)
        return jnp.where(active, scaled, scores)


@auto_pytree
class TopPLogitsWarper(LogitsWarper):
    """Nucleus (top-p) sampling warper keeping minimal cumulative mass ``>= top_p``."""

    __hash__ = _hash_processor_configuration
    top_p: float
    filter_value: float = -float("Inf")
    min_tokens_to_keep: int = 1

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        def _apply(x: jnp.ndarray, thresh: jnp.ndarray) -> jnp.ndarray:
            topk_scores, topk_indices = lax.top_k(x, x.shape[-1])
            cumprobs = jax.nn.softmax(topk_scores.astype(jnp.float32), axis=-1).cumsum(axis=-1)
            mask = jnp.roll(cumprobs < thresh, 1, axis=-1).at[:, 0].set(True)
            mask = mask.at[:, : self.min_tokens_to_keep].set(True)
            masked = jnp.where(mask, topk_scores, jnp.full_like(x, self.filter_value))
            return lax.sort_key_val(topk_indices, masked)[-1]

        return _apply_conditional_param(self.top_p, scores, lambda p: (p > 0) & (p < 1), _apply)


@auto_pytree
class TopKLogitsWarper(LogitsWarper):
    """Top-k warper keeping only the ``top_k`` highest-scoring tokens."""

    __hash__ = _hash_processor_configuration
    top_k: int
    filter_value: float = -float("Inf")
    min_tokens_to_keep: int = 1

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        k_val = jnp.asarray(self.top_k)
        vocab_size = scores.shape[-1]

        if k_val.ndim == 0:
            eff_k = jnp.minimum(jnp.maximum(k_val, self.min_tokens_to_keep), vocab_size).astype(jnp.int32)

            def _filter_scalar(s: jnp.ndarray) -> jnp.ndarray:
                threshold = jnp.sort(s, axis=-1)[:, ::-1][:, jnp.maximum(0, eff_k - 1)][:, None]
                return jnp.where(s >= threshold, s, jnp.asarray(self.filter_value, dtype=s.dtype))

            return lax.cond((k_val > 0) & (eff_k < vocab_size), _filter_scalar, lambda s: s, scores)

        k_col = k_val.reshape(scores.shape[0]).astype(jnp.int32)
        eff_k = jnp.minimum(jnp.maximum(k_col, self.min_tokens_to_keep), vocab_size).astype(jnp.int32)
        active = (k_col > 0) & (eff_k < vocab_size)

        def _filter_batched(s: jnp.ndarray) -> jnp.ndarray:
            threshold = jnp.sort(s, axis=-1)[:, ::-1][jnp.arange(s.shape[0]), jnp.maximum(0, eff_k - 1)][:, None]
            filtered = jnp.where(s >= threshold, s, jnp.asarray(self.filter_value, dtype=s.dtype))
            return jnp.where(active[:, None], filtered, s)

        return lax.cond(jnp.any(active), _filter_batched, lambda s: s, scores)


@auto_pytree
class ForcedBOSTokenLogitsProcessor(LogitsProcessor):
    """Force ``bos_token_id`` as the first generated token (``cur_len == 1``)."""

    __hash__ = _hash_processor_configuration
    bos_token_id: int

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        return _force_token_at_step(scores, self.bos_token_id, 1 - jnp.bool_(cur_len - 1))


@auto_pytree
class ForcedEOSTokenLogitsProcessor(LogitsProcessor):
    """Force ``eos_token_id`` when ``cur_len == max_length - 1``."""

    __hash__ = _hash_processor_configuration
    max_length: int
    eos_token_id: int

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        return _force_token_at_step(scores, self.eos_token_id, 1 - jnp.bool_(cur_len - self.max_length + 1))


@auto_pytree
class MinLengthLogitsProcessor(LogitsProcessor):
    """Suppress ``eos_token_id`` until ``cur_len`` reaches ``min_length``."""

    __hash__ = _hash_processor_configuration
    min_length: int
    eos_token_id: int

    def __post_init__(self):
        if not isinstance(self.min_length, int) or self.min_length < 0:
            raise ValueError(f"`min_length` has to be a positive integer, but is {self.min_length}")
        if not isinstance(self.eos_token_id, int) or self.eos_token_id < 0:
            raise ValueError(f"`eos_token_id` has to be a positive integer, but is {self.eos_token_id},")

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        apply_penalty = 1 - jnp.clip(cur_len - self.min_length, 0, 1)
        return jnp.where(apply_penalty, scores.at[:, self.eos_token_id].set(-float("inf")), scores)


@auto_pytree
class SuppressTokensAtBeginLogitsProcessor(LogitsProcessor):
    """Suppress ``begin_suppress_tokens`` when ``cur_len == begin_index``."""

    __hash__ = _hash_processor_configuration
    begin_suppress_tokens: list
    begin_index: int

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        if len(self.begin_suppress_tokens) == 0:
            return scores
        suppress_ids = jnp.asarray(self.begin_suppress_tokens, dtype=jnp.int32)
        return jnp.where(
            1 - jnp.bool_(cur_len - self.begin_index),
            scores.at[:, suppress_ids].set(jnp.asarray(-float("inf"), dtype=scores.dtype)),
            scores,
        )


@auto_pytree
class SuppressTokensLogitsProcessor(LogitsProcessor):
    """Suppress ``suppress_tokens`` at every generation step."""

    __hash__ = _hash_processor_configuration
    suppress_tokens: list

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        if len(self.suppress_tokens) != 0:
            scores = scores.at[..., self.suppress_tokens].set(-float("inf"))
        return scores


class ForceTokensLogitsProcessor(LogitsProcessor):
    """Force specific token IDs at predefined 0-based generation step indices."""

    def __init__(self, force_token_map):
        if not isinstance(force_token_map, dict):
            raise TypeError(f"force_token_map must be a dict, got {type(force_token_map)}")
        valid_items = [
            (int(index), int(token)) for index, token in force_token_map.items() if token is not None and int(index) >= 0
        ]
        if not valid_items:
            self.force_token_array = jnp.empty((0,), dtype=jnp.int32)
            return
        max_index = max(index for index, _ in valid_items)
        arr = jnp.full((max_index + 1,), -1, dtype=jnp.int32)
        for index, token in valid_items:
            arr = arr.at[index].set(token)
        self.force_token_array = jnp.int32(arr)

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        if self.force_token_array.shape[0] == 0:
            return scores

        def _force_token(gen_idx):
            tok = self.force_token_array[gen_idx]
            new_scores = jnp.full_like(scores, -float("inf"))
            return lax.dynamic_update_slice(new_scores, jnp.zeros((scores.shape[0], 1), dtype=scores.dtype), (0, tok))

        in_range = (cur_len >= 0) & (cur_len < self.force_token_array.shape[0])
        safe_idx = jnp.clip(cur_len, 0, self.force_token_array.shape[0] - 1)
        return lax.cond(
            in_range,
            lambda: lax.cond(self.force_token_array[safe_idx] >= 0, lambda: _force_token(safe_idx), lambda: scores),
            lambda: scores,
        )


class WhisperTimeStampLogitsProcessor(LogitsProcessor):
    """Apply Whisper-style timestamp alternation, initial-bound, and mass constraints."""

    def __init__(self, generate_config, model_config, decoder_input_length):
        self.eos_token_id = generate_config.eos_token_id
        self.no_timestamps_token_id = generate_config.no_timestamps_token_id
        self.timestamp_begin = generate_config.no_timestamps_token_id + 1
        self.begin_index = decoder_input_length + 1 + (2 if generate_config.is_multilingual else 0)
        max_ts = getattr(generate_config, "max_initial_timestamp_index", None)
        self.max_initial_timestamp_index = model_config.vocab_size if max_ts is None else max_ts

    def __call__(self, input_ids, scores, cur_len):
        scores = scores.at[:, self.no_timestamps_token_id].set(-float("inf"))

        def handle_pairs(ids_k, scores_k):
            last_ts = ((cur_len - self.begin_index) >= 1) & (ids_k[cur_len - 1] >= self.timestamp_begin)
            penult_ts = ((cur_len - self.begin_index) < 2) | (ids_k[cur_len - 2] >= self.timestamp_begin)
            return jnp.where(
                last_ts,
                jnp.where(
                    penult_ts,
                    scores_k.at[self.timestamp_begin :].set(-float("inf")),
                    scores_k.at[: self.eos_token_id].set(-float("inf")),
                ),
                scores_k,
            )

        scores = jax.vmap(handle_pairs)(input_ids, scores)
        if self.max_initial_timestamp_index is not None:
            last_allowed = self.timestamp_begin + self.max_initial_timestamp_index
            scores = jnp.where(cur_len == self.begin_index, scores.at[:, last_allowed + 1 :].set(-float("inf")), scores)

        logprobs = jax.nn.log_softmax(scores, axis=-1)

        def handle_cumulative_probs(lp_k, scores_k):
            ts_lp = jax.nn.logsumexp(lp_k[self.timestamp_begin :], axis=-1)
            max_text_lp = jnp.max(lp_k[: self.timestamp_begin])
            return jnp.where(ts_lp > max_text_lp, scores_k.at[: self.timestamp_begin].set(-float("inf")), scores_k)

        return jax.vmap(handle_cumulative_probs)(logprobs, scores)


@auto_pytree
class PresencePenaltyLogitsProcessor(LogitsProcessor):
    """Subtract a fixed ``presence_penalty`` from tokens already present in ``input_ids``."""

    __hash__ = _hash_processor_configuration
    presence_penalty: float

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        def _apply(x: jnp.ndarray, pen: jnp.ndarray) -> jnp.ndarray:
            mask = _token_counts_from_ids(input_ids, x.shape[-1], cur_len) > 0
            return (x.astype(jnp.float32) - jnp.where(mask, pen, 0.0)).astype(x.dtype)

        return _apply_conditional_param(self.presence_penalty, scores, lambda p: p != 0.0, _apply, mask_rows=False)


@auto_pytree
class FrequencyPenaltyLogitsProcessor(LogitsProcessor):
    """Subtract ``count * frequency_penalty`` from logits of tokens seen in ``input_ids``."""

    __hash__ = _hash_processor_configuration
    frequency_penalty: float

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        def _apply(x: jnp.ndarray, pen: jnp.ndarray) -> jnp.ndarray:
            counts = _token_counts_from_ids(input_ids, x.shape[-1], cur_len).astype(jnp.float32)
            return (x.astype(jnp.float32) - counts * pen).astype(x.dtype)

        return _apply_conditional_param(self.frequency_penalty, scores, lambda p: p != 0.0, _apply, mask_rows=False)


@auto_pytree
class RepetitionPenaltyLogitsProcessor(LogitsProcessor):
    """Apply CTRL-style multiplicative repetition penalty to previously seen tokens."""

    __hash__ = _hash_processor_configuration
    repetition_penalty: float

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        def _apply(x: jnp.ndarray, rep: jnp.ndarray) -> jnp.ndarray:
            mask = _token_counts_from_ids(input_ids, x.shape[-1], cur_len) > 0
            safe_rep = jnp.where(rep > 0.0, rep, 1.0)
            x_f32 = x.astype(jnp.float32)
            penalized = jnp.where(x_f32 > 0, x_f32 / safe_rep, jnp.where(x_f32 < 0, x_f32 * safe_rep, x_f32))
            return jnp.where(mask & (rep > 0.0), penalized, x_f32).astype(x.dtype)

        return _apply_conditional_param(
            self.repetition_penalty, scores, lambda p: (p != 1.0) & (p > 0.0), _apply, mask_rows=False
        )


@auto_pytree
class MinPLogitsWarper(LogitsWarper):
    """Filter tokens whose probability is below ``min_p * max_prob``."""

    __hash__ = _hash_processor_configuration
    min_p: float
    filter_value: float = -float("Inf")
    min_tokens_to_keep: int = 1

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        def _apply(x: jnp.ndarray, thresh: jnp.ndarray) -> jnp.ndarray:
            batch_size, vocab_size = x.shape
            sorted_logits, sorted_indices = lax.top_k(x, k=vocab_size)
            sorted_probs = jax.nn.softmax(sorted_logits.astype(jnp.float32), axis=-1)
            to_remove = (sorted_probs < thresh * sorted_probs[:, 0:1]) & ~(
                jnp.arange(vocab_size) < self.min_tokens_to_keep
            )
            batch_mesh, _ = jnp.meshgrid(jnp.arange(batch_size), jnp.arange(vocab_size), indexing="ij")
            remove_mask = jnp.zeros_like(x, dtype=jnp.bool_).at[(batch_mesh, sorted_indices)].set(to_remove)
            return jnp.where(remove_mask, jnp.asarray(self.filter_value, dtype=x.dtype), x)

        return _apply_conditional_param(self.min_p, scores, lambda p: (p > 0) & (p < 1), _apply)


@auto_pytree
class NoRepeatNGramLogitsProcessor(LogitsProcessor):
    """Forbid generating n-grams of length ``ngram_size`` that already appeared in ``input_ids``."""

    __hash__ = _hash_processor_configuration
    ngram_size: int

    def forward(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        """Mask tokens completing any previously occurring ``ngram_size``-gram."""
        n = self.ngram_size
        batch_size, seq_len = input_ids.shape
        vocab_size = scores.shape[-1]
        if n <= 0 or seq_len < n:
            return scores
        starts = jnp.arange(seq_len)
        usable = (starts + n) <= cur_len
        prefixes = input_ids[:, jnp.clip(starts[:, None] + jnp.arange(n - 1)[None, :], 0, seq_len - 1)]
        completions = input_ids[:, jnp.clip(starts + n - 1, 0, seq_len - 1)]
        suffix = input_ids[:, jnp.clip(cur_len - (n - 1) + jnp.arange(n - 1), 0, seq_len - 1)]
        matches = jnp.all(prefixes == suffix[:, None, :], axis=-1) & usable[None, :]
        valid_targets = matches & (completions >= 0) & (completions < vocab_size)
        targets = jnp.where(valid_targets, completions, vocab_size)
        rows = jnp.broadcast_to(jnp.arange(batch_size)[:, None], targets.shape)
        banned = (
            jnp.zeros((batch_size, vocab_size + 1), dtype=jnp.bool_)
            .at[rows, targets]
            .set(True, mode="drop")[:, :vocab_size]
        )
        return jnp.where(banned, jnp.asarray(-float("Inf"), dtype=scores.dtype), scores)

    def __call__(self, input_ids: jnp.ndarray, scores: jnp.ndarray, cur_len: int) -> jnp.ndarray:
        if self.ngram_size <= 0:
            return scores
        return self.forward(input_ids, scores, cur_len)
