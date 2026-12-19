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

"""Bit-level binary-search top-k / top-p / min-p masking and linear penalty helpers."""

from collections.abc import Callable, Sequence

import jax
from jax import lax
from jax import numpy as jnp

from .sampling_metadata import SamplingMetadata


def int32_bsearch(
    batch_shape: Sequence[int],
    predicate: Callable[[jnp.ndarray], jnp.ndarray],
    unroll: bool = False,
):
    """Find the largest int32 per batch element for which monotonic ``predicate`` returns False."""
    current_bits = jnp.zeros(batch_shape, dtype=jnp.int32)
    # Keep operands strictly int32 so jax_enable_x64=True never promotes to int64.
    current_bits = current_bits | jnp.where(predicate(current_bits), jnp.int32(-2147483648), jnp.int32(0))

    def loop_body(i, bits):
        bit = jnp.left_shift(jnp.int32(1), jnp.int32(30) - jnp.int32(i))
        return bits | jnp.where(predicate(bits | bit), jnp.int32(0), bit)

    return lax.fori_loop(0, 31, loop_body, current_bits, unroll=bool(unroll))


def _monotonic_int32_to_float32_bit_pattern(x: int) -> int:
    """Map int32 to IEEE 754 total-order float32 bit pattern (as int32)."""
    return x ^ jnp.where(x < 0, jnp.int32((1 << 31) - 1), jnp.int32(0))


def _monotonic_int32_to_float32(x: int) -> jax.Array:
    """Bitcast monotonic int32 representation to float32."""
    return lax.bitcast_convert_type(_monotonic_int32_to_float32_bit_pattern(x), jnp.float32)


def apply_float32_bsearch(batch_shape, predicate, unroll: bool = False):
    """Find the largest finite non-NaN float32 per batch element where ``predicate`` is False."""
    exponent_bits = jnp.int32((1 << 31) - (1 << (31 - 8)))

    def int32_predicate(x):
        x = _monotonic_int32_to_float32_bit_pattern(x)
        is_finite = (x & exponent_bits) != exponent_bits
        return jnp.where(is_finite, predicate(lax.bitcast_convert_type(x, jnp.float32)), x >= 0)

    return _monotonic_int32_to_float32(int32_bsearch(batch_shape, int32_predicate, unroll=unroll))


def _prepare_reduction_view(arr: jnp.ndarray) -> tuple[jnp.ndarray, int]:
    """Swap last two axes when ``ndim > 1`` to avoid expensive last-dimension reductions."""
    if arr.ndim > 1:
        return jnp.swapaxes(arr, -1, -2), arr.ndim - 2
    return arr, arr.ndim - 1


def _apply_topk_mask_impl(x: jnp.ndarray, k: jax.Array, replace_val: float, *, cast_f32: bool) -> jnp.ndarray:
    batch_shape = tuple(x.shape[:-1])
    x_search = x.astype(jnp.float32) if cast_f32 else x
    x_loop, reduce_axis = _prepare_reduction_view(x_search)

    def predicate(threshold):
        return jnp.sum(x_loop > lax.expand_dims(-threshold, (reduce_axis,)), axis=reduce_axis) >= k

    cutoff = -apply_float32_bsearch(batch_shape, predicate)
    cutoff = lax.expand_dims(cutoff, (cutoff.ndim,))
    return jnp.where(x_search >= cutoff, x, jnp.full_like(x, replace_val))


def apply_topk_mask_bf16(x: jnp.ndarray, k: jax.Array, replace_val: float) -> jnp.ndarray:
    """Apply top-k masking using float32 binary search while preserving input dtype."""
    return _apply_topk_mask_impl(x, k, replace_val, cast_f32=True)


def apply_topk_mask(x: jnp.ndarray, k: jax.Array, replace_val: float) -> jnp.ndarray:
    """Apply top-k masking using binary search without explicit sorting."""
    return _apply_topk_mask_impl(x, k, replace_val, cast_f32=False)


def _apply_topp_mask_impl(
    logits: jnp.ndarray, p: jax.Array, replace_val: float, *, cast_f32: bool, unroll: bool = False
) -> jnp.ndarray:
    batch_shape = tuple(logits.shape[:-1])
    probs = jax.nn.softmax(logits.astype(jnp.float32) if cast_f32 else logits, axis=-1)
    probs_loop, reduce_axis = _prepare_reduction_view(probs)

    def predicate(threshold):
        thresh = lax.expand_dims(threshold, (reduce_axis,))
        return jnp.sum(jnp.where(probs_loop >= thresh, probs_loop, 0.0), axis=reduce_axis) < p

    threshold = apply_float32_bsearch(batch_shape, predicate, unroll=unroll)
    threshold = lax.expand_dims(threshold, (threshold.ndim,))
    return jnp.where(probs >= threshold, logits, jnp.full_like(logits, replace_val))


def apply_topp_mask_bf16(logits: jnp.ndarray, p: jax.Array, replace_val: float, unroll: bool = False) -> jnp.ndarray:
    """Apply nucleus (top-p) masking with float32 softmax/search while preserving input dtype."""
    return _apply_topp_mask_impl(logits, p, replace_val, cast_f32=True, unroll=unroll)


def apply_topp_mask(logits: jnp.ndarray, p: jax.Array, replace_val: float) -> jnp.ndarray:
    """Apply nucleus (top-p) masking using binary search."""
    return _apply_topp_mask_impl(logits, p, replace_val, cast_f32=False)


def apply_min_p_mask(logits: jax.Array, sampling_metadata: SamplingMetadata) -> jax.Array:
    """Mask tokens whose probability is below ``min_p * max_prob`` (no-op when ``min_p == 0``)."""
    probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    threshold = sampling_metadata.min_ps[:, None] * jnp.max(probs, axis=-1, keepdims=True)
    return jnp.where(probs >= threshold, logits, jnp.full_like(logits, -1e10))


def apply_penalties(logits: jax.Array, sampling_metadata: SamplingMetadata) -> jax.Array:
    """Add ``sampling_metadata.linear_penalty`` (cast to ``logits.dtype``) if present."""
    if sampling_metadata.linear_penalty is None:
        return logits
    return logits + sampling_metadata.linear_penalty.astype(logits.dtype)
