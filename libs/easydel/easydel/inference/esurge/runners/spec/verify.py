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
"""On-device verification, resolution, and host-packing helpers for speculative steps."""

from __future__ import annotations

import functools
import typing

import jax
import jax.numpy as jnp
import numpy as np

from easydel.inference.sampling_processors import apply_sampling_constraints

from ...core.binary_search import apply_topk_mask, apply_topk_mask_bf16, apply_topp_mask, apply_topp_mask_bf16

ROW_LIVE = 0
ROW_SEQ = 1
ROW_OFFSET = 2
ROW_REAL = 3
ROW_DRAFTS = 4
ROW_START = 5
ROW_DRAFTER = 6
ROW_FRESH = 7
ROW_GREEDY = 8
ROW_SPEC = 9
NUM_ROW_FIELDS = 10

PARAM_TEMPERATURE = 0
PARAM_TOP_P = 1
PARAM_TOP_K = 2
PARAM_MIN_P = 3
NUM_PARAM_FIELDS = 4

_MASKED = -1e10


def _expand_3d(arr: jax.Array | None) -> jax.Array | None:
    """Broadcast a 2D ``[P, V]`` constraint array to ``[P, 1, V]`` for 3D logits."""
    return None if arr is None else (arr[:, None, :] if arr.ndim == 2 else arr)


def _align_cols(arr: jax.Array, target_cols: int) -> jax.Array:
    """Right-pad with ``-1`` or trim a 2D int32 array to ``target_cols`` columns."""
    cols = int(arr.shape[1])
    if cols < target_cols:
        return jnp.concatenate([arr, jnp.full((int(arr.shape[0]), target_cols - cols), -1, jnp.int32)], axis=1)
    if cols > target_cols:
        return arr[:, :target_cols]
    return arr


def filter_logits(
    logits: jax.Array,
    temperature: jax.Array,
    top_p: jax.Array,
    top_k: jax.Array,
    min_p: jax.Array,
) -> jax.Array:
    """Apply top-k, top-p, temperature, and min-p filters in sampler order.

    Args:
        logits: ``[rows, vocab]`` logits for one request.
        temperature: Scalar temperature (``<= 0`` skips scaling).
        top_p: Scalar nucleus threshold (``>= 1`` skips).
        top_k: Scalar top-k count (``<= 0`` skips).
        min_p: Scalar relative min-p threshold (``<= 0`` skips).

    Returns:
        Filtered float32 logits with the same shape as ``logits``.
    """
    use_bf16 = logits.dtype == jnp.bfloat16
    x = logits if use_bf16 else logits.astype(jnp.float32)
    topk_mask = apply_topk_mask_bf16 if use_bf16 else apply_topk_mask
    topp_mask = apply_topp_mask_bf16 if use_bf16 else apply_topp_mask
    top_p_val = top_p.astype(jnp.bfloat16 if use_bf16 else jnp.float32)
    x = jax.lax.cond(top_k > 0, lambda v: topk_mask(v, top_k.astype(jnp.int32), _MASKED), lambda v: v, x)
    x = jax.lax.cond(top_p < 1.0, lambda v: topp_mask(v, top_p_val, _MASKED), lambda v: v, x)
    x = x.astype(jnp.float32)
    x = jax.lax.cond(temperature > 0.0, lambda v: v / temperature.astype(jnp.float32), lambda v: v, x)

    def _min_p(v: jax.Array) -> jax.Array:
        probs = jax.nn.softmax(v, axis=-1)
        keep = probs >= min_p.astype(jnp.float32) * jnp.max(probs, axis=-1, keepdims=True)
        return jnp.where(keep, v, jnp.full_like(v, _MASKED))

    return jax.lax.cond(min_p > 0.0, _min_p, lambda v: v, x)


def gather_rows(
    hidden: jax.Array,
    sampled: jax.Array,
    input_ids: jax.Array,
    rows: jax.Array,
    *,
    num_draft_tokens: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gather each row's verify stripe, scheduled drafts, and sampled token.

    Args:
        hidden: ``[T, H]`` hidden rows for the step.
        sampled: ``[R >= P]`` sampled token ids in window-row order.
        input_ids: Flat input token ids of the step.
        rows: ``[P, NUM_ROW_FIELDS]`` int32 row metadata.
        num_draft_tokens: Static maximum draft count ``K``.

    Returns:
        ``(stripe [P, K + 1, H], drafts [P, K], sampled [P])``.
    """
    k = int(num_draft_tokens)
    p = int(rows.shape[0])
    num_hidden = int(hidden.shape[0])
    num_ids = int(input_ids.shape[0])
    col = jnp.arange(k + 1, dtype=jnp.int32)[None, :]
    count = rows[:, ROW_DRAFTS][:, None]
    first = rows[:, ROW_OFFSET] + rows[:, ROW_REAL]
    stripe = hidden[jnp.clip((first - 1)[:, None] + jnp.minimum(col, count), 0, num_hidden - 1)]
    draft_col = col[:, :k]
    draft_ids = input_ids[jnp.clip(first[:, None] + draft_col, 0, num_ids - 1)].astype(jnp.int32)
    drafts = jnp.where(draft_col < count, draft_ids, -1)
    return stripe, drafts, sampled[:p].astype(jnp.int32)


class Resolution(typing.NamedTuple):
    """Per-row verification result produced by :func:`resolve_rows`."""

    emitted: jax.Array
    accepted: jax.Array
    seed_tokens: jax.Array
    seed_positions: jax.Array
    seed_index: jax.Array
    rng_key: jax.Array


def resolve_rows(
    logits: jax.Array | None,
    drafts: jax.Array,
    sampled: jax.Array,
    rows: jax.Array,
    params: jax.Array,
    rng_key: jax.Array,
    logit_bias: jax.Array | None = None,
    allowed_token_ids_mask: jax.Array | None = None,
    bad_words_token_ids: jax.Array | None = None,
) -> Resolution:
    """Verify every row's drafts and select emitted tokens and next-draft seeds.

    Args:
        logits: ``[P, K, V]`` target logits at draft positions, or ``None`` when ``K == 0``.
        drafts: ``[P, K]`` scheduled draft ids (``-1`` past each row's draft count).
        sampled: ``[P]`` sampler bonus token per row.
        rows: ``[P, NUM_ROW_FIELDS]`` int32 row metadata.
        params: ``[P, NUM_PARAM_FIELDS]`` float32 sampling parameters.
        rng_key: PRNG key for acceptance and residual draws.
        logit_bias: Optional logit bias constraint tensor.
        allowed_token_ids_mask: Optional allowed-token mask tensor.
        bad_words_token_ids: Optional bad-words token id tensor.

    Returns:
        :class:`Resolution` containing emitted tokens, accepted counts, seeds, and advanced RNG key.
    """
    p, k = int(drafts.shape[0]), int(drafts.shape[1])
    count = rows[:, ROW_DRAFTS]
    live = rows[:, ROW_LIVE] > 0
    greedy = rows[:, ROW_GREEDY] > 0
    if k > 0 and logits is not None:
        if logits.ndim == 3:
            logits = apply_sampling_constraints(
                logits,
                _expand_3d(logit_bias),
                _expand_3d(allowed_token_ids_mask),
                _expand_3d(bad_words_token_ids),
            )
        else:
            logits = apply_sampling_constraints(logits, logit_bias, allowed_token_ids_mask, bad_words_token_ids)
        logits = logits.astype(jnp.float32)
        vocab = int(logits.shape[-1])
        argmax = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        rng_key, key_u, key_r = jax.random.split(rng_key, 3)
        filtered = jax.vmap(filter_logits)(
            logits,
            params[:, PARAM_TEMPERATURE],
            params[:, PARAM_TOP_P],
            params[:, PARAM_TOP_K],
            params[:, PARAM_MIN_P],
        )
        log_p = jax.nn.log_softmax(filtered, axis=-1)
        x = jnp.clip(drafts, 0, vocab - 1)
        p_x = jnp.exp(jnp.take_along_axis(log_p, x[..., None], axis=-1)[..., 0])
        accept = jax.random.uniform(key_u, (p, k), dtype=jnp.float32) < p_x
        residual = jnp.where(jnp.arange(vocab, dtype=jnp.int32)[None, None, :] == x[..., None], -jnp.inf, log_p)
        resampled = jax.random.categorical(key_r, residual, axis=-1).astype(jnp.int32)
        resampled = jnp.where(p_x >= 1.0, jnp.argmax(filtered, axis=-1).astype(jnp.int32), resampled)
        target = jnp.where(greedy[:, None], argmax, jnp.where(accept, x, resampled))
        valid = jnp.arange(k, dtype=jnp.int32)[None, :] < count[:, None]
        match = jnp.logical_and(target == drafts, valid)
        accepted = jnp.sum(jnp.cumprod(match.astype(jnp.int32), axis=1), axis=1).astype(jnp.int32)
        target = jnp.concatenate([target, jnp.zeros((p, 1), jnp.int32)], axis=1)
    else:
        accepted = jnp.zeros((p,), jnp.int32)
        target = jnp.zeros((p, k + 1), jnp.int32)
    col = jnp.arange(k + 1, dtype=jnp.int32)[None, :]
    tokens = jnp.where(col < count[:, None], target, sampled[:, None])
    emitted = jnp.where(jnp.logical_and(col <= accepted[:, None], live[:, None]), tokens, -1)
    seed_index = jnp.where(live, accepted, 0)
    seed_tokens = jnp.take_along_axis(tokens, seed_index[:, None], axis=1)[:, 0]
    seed_positions = jnp.maximum(rows[:, ROW_START] + rows[:, ROW_REAL] - 1 + seed_index, 0)
    return Resolution(
        emitted=emitted.astype(jnp.int32),
        accepted=jnp.where(live, accepted, -1).astype(jnp.int32),
        seed_tokens=seed_tokens.astype(jnp.int32),
        seed_positions=seed_positions.astype(jnp.int32),
        seed_index=seed_index.astype(jnp.int32),
        rng_key=rng_key,
    )


def pack_rows(
    rows: jax.Array,
    emitted: jax.Array,
    accepted: jax.Array,
    drafts: jax.Array | None,
    *,
    num_rows: int,
    num_draft_tokens: int,
) -> jax.Array:
    """Pack step results into ``[num_rows, 2K + 2]`` int32 host-transfer layout."""
    k = int(num_draft_tokens)
    p = int(emitted.shape[0])
    emitted_i32 = _align_cols(emitted.astype(jnp.int32), k + 1)
    drafts_i32 = jnp.full((p, k), -1, jnp.int32) if drafts is None else _align_cols(drafts.astype(jnp.int32), k)
    packed = jnp.concatenate([emitted_i32, accepted[:, None].astype(jnp.int32), drafts_i32], axis=1).astype(jnp.int32)
    seq = jnp.where(rows[:, ROW_SEQ] >= 0, rows[:, ROW_SEQ], int(num_rows))
    return jnp.full((int(num_rows), 2 * k + 2), -1, jnp.int32).at[seq].set(packed, mode="drop")


@functools.partial(jax.jit, static_argnames=("num_rows", "num_draft_tokens"))
def pack_pooled_drafts(
    seed_tokens: jax.Array,
    drafts: jax.Array,
    output_rows: jax.Array,
    *,
    num_rows: int,
    num_draft_tokens: int | None = None,
) -> jax.Array:
    """Pack a pooled first draft as ``spec_out``: ``seed_tokens`` in col 0, ``accepted=-1``, then drafts."""
    k = int(drafts.shape[1]) if num_draft_tokens is None else int(num_draft_tokens)
    drafts_i32 = _align_cols(drafts.astype(jnp.int32), k)
    safe_rows = jnp.where(output_rows >= 0, output_rows, int(num_rows))
    packed = jnp.full((int(num_rows), 2 * k + 2), -1, jnp.int32)
    packed = packed.at[safe_rows, 0].set(seed_tokens.astype(jnp.int32), mode="drop")
    return packed.at[safe_rows, k + 2 :].set(drafts_i32, mode="drop")


@functools.partial(jax.jit, static_argnames=("num_draft_tokens",))
def widen_spec_out(spec_out: jax.Array, *, num_draft_tokens: int) -> jax.Array:
    """Align a packed ``[num_rows, 2*k_in + 2]`` result to ``[num_rows, 2*K + 2]``."""
    k = int(num_draft_tokens)
    spec_i32 = spec_out.astype(jnp.int32)
    width = int(spec_i32.shape[1])
    if width == 2 * k + 2:
        return spec_i32
    k_in = max(0, (width - 2) // 2)
    emitted = _align_cols(spec_i32[:, : k_in + 1], k + 1)
    accepted = spec_i32[:, k_in + 1 : k_in + 2]
    drafts = _align_cols(spec_i32[:, k_in + 2 : 2 * k_in + 2], k)
    return jnp.concatenate([emitted, accepted, drafts], axis=1)


def split_packed(packed: np.ndarray, num_draft_tokens: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return host views ``(emitted [N, K + 1], accepted [N], drafts [N, K])``."""
    k = int(num_draft_tokens)
    return packed[:, : k + 1], packed[:, k + 1], packed[:, k + 2 :]


__all__ = (
    "NUM_PARAM_FIELDS",
    "NUM_ROW_FIELDS",
    "Resolution",
    "filter_logits",
    "gather_rows",
    "pack_pooled_drafts",
    "pack_rows",
    "resolve_rows",
    "split_packed",
    "widen_spec_out",
)
