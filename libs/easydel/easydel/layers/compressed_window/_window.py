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

"""Ring-window and selected-entry helpers for sliding-window + compressed-KV attention.

A sliding window of ``window`` token KV vectors is stored as a ring: stream position ``p`` lives in slot
``p % window``. The helpers here write that ring (prefill and single-token decode), recover which stream position each
slot currently holds, and gather the compressed entries an indexer selected. They are pure array functions with no
model-config dependency.
"""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

__all__ = (
    "DECODE_ATTEND_PLATFORM",
    "MASK_MIN",
    "TRAIN_ATTEND_PLATFORM",
    "block_sink_attention",
    "block_token_bias",
    "entry_reach",
    "entry_visibility",
    "gather_selected_entries",
    "resolve_decode_attend_platform",
    "resolve_extend_attend_platform",
    "ring_decode_write",
    "ring_prefill_write",
    "ring_slot_positions",
    "ring_visibility_bias",
    "sink_attention",
    "use_fused_extend_attend",
    "window_token_bias",
    "window_visible",
)

MASK_MIN = float(jnp.finfo(jnp.float32).min)
"""Additive fp32 bias for keys a query may not see (shared by ring, entry and selection masks)."""

# Platform of the compressed-window decode attend, passed per call to the registered ``CompressedWindowDecodeAttn``
# adapter. "xla" is the GSPMD-partitionable, numerically exact reference on TPU/CPU; call
# :func:`resolve_decode_attend_platform` for accelerator-aware dispatch (auto -> priority=100 Triton on GPU unless
# ``FORCE_NATIVE_RUNTIME=1``, ``"xla"`` on TPU/CPU).
DECODE_ATTEND_PLATFORM = "xla"

# Platform of the training / prefill (full-sequence) attend through ``CompressedWindowAttn``: ``None`` lets the
# adapter choose (tiled-flash Pallas on TPU -- KV streaming, online softmax, sliding-window band skip -- and the
# differentiable XLA reference elsewhere, identical f32 math).
TRAIN_ATTEND_PLATFORM: str | None = None


def resolve_decode_attend_platform(platform: str | None = None) -> str | None:
    """Resolve the compressed-window decode platform for the active accelerator.

    An explicit ``platform`` override is preserved verbatim unless ``FORCE_NATIVE_RUNTIME=1``
    is set (which always forces ``"xla"``). When ``platform`` is ``None``, GPU backends return
    ``None`` (letting the registered adapter/``ejkernel`` auto-dispatch to the ``priority=100``
    Triton ``compressed_window_decode`` kernel with automatic XLA fallback for unsupported
    shapes/dtypes), while TPU and CPU stay on ``"xla"``.
    """
    from easydel.utils.helpers import check_bool_flag

    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return "xla"
    if platform is not None:
        return platform
    if jax.default_backend() in ("gpu", "cuda"):
        return None
    return DECODE_ATTEND_PLATFORM


def resolve_extend_attend_platform(platform: str | None = None) -> str | None:
    """Resolve the compressed-window block-extend platform for the active accelerator.

    An explicit ``platform`` override is preserved verbatim unless
    ``FORCE_NATIVE_RUNTIME=1`` is set (which always forces ``"xla"``). When
    ``platform`` is ``None``, GPU backends return ``None`` (auto-dispatching to
    the ``priority=200`` zero-gather TileLang ``compressed_window_extend``
    kernel), while TPU and CPU stay on ``"xla"``.
    """
    from easydel.utils.helpers import check_bool_flag

    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return "xla"
    if platform is not None:
        return platform
    if jax.default_backend() in ("gpu", "cuda"):
        return None
    return "xla"


def use_fused_extend_attend() -> bool:
    """Return whether the zero-gather TileLang ``compressed_window_extend`` path is active on GPU."""
    from ejkernel.callib import has_tilelang_ffi_support

    from easydel.utils.helpers import check_bool_flag

    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return False
    if jax.default_backend() not in ("gpu", "cuda"):
        return False
    return bool(has_tilelang_ffi_support())


def entry_reach(positions: Int[Array, "..."], rate: int) -> Int[Array, "..."]:
    """Number of compressed entries a query at ``positions`` may see: ``(position + 1) // rate``.

    Entry ``w`` pools tokens ``[w * rate, (w + 1) * rate)``, so it is complete (and causal) for a query at ``t`` iff
    ``w < (t + 1) // rate``. A position of ``-1`` reaches nothing.

    Args:
        positions: Query (or stream) positions, any shape.
        rate: Source tokens per entry.

    Returns:
        int32 entry counts, same shape as ``positions``.
    """
    return (positions.astype(jnp.int32) + 1) // rate


def entry_visibility(
    positions: Int[Array, "batch seq"],
    num_entries: int,
    rate: int,
    *,
    emitted_position: Int[Array, " batch"] | None = None,
) -> Bool[Array, "batch seq entries"]:
    """Causal visibility of compressed-entry slots: query ``t`` sees entry ``w`` iff ``w < (t + 1) // rate``.

    Args:
        positions: Query positions ``[B, S]``.
        num_entries: Width of the entry axis.
        rate: Source tokens per entry.
        emitted_position: Optional per-row stream position of the newest token written to a cache ``[B]``. Entries
            not yet emitted (``w >= (emitted_position + 1) // rate``) are hidden too (decode over a padded buffer).

    Returns:
        Boolean visibility ``[B, S, num_entries]``.
    """
    entries = jnp.arange(num_entries, dtype=jnp.int32)
    visible = entries[None, None, :] < entry_reach(positions, rate)[..., None]
    if emitted_position is not None:
        visible = visible & (entries[None, None, :] < entry_reach(emitted_position, rate)[:, None, None])
    return visible


def window_visible(q_pos: Int[Array, "..."], k_pos: Int[Array, "..."], window: int) -> Bool[Array, "..."]:
    """Sliding-window causal visibility: key ``k_pos`` is visible to query ``q_pos`` iff ``q_pos - window < k_pos <=
    q_pos`` (broadcasting)."""
    return (k_pos <= q_pos) & (k_pos > q_pos - window)


def window_token_bias(token_valid: Bool[Array, "batch seq"], window: int) -> Float[Array, "batch 1 seq seq"]:
    """Dense additive bias of a sequence's own sliding-window token region.

    Key ``k`` is visible to query ``q`` iff ``q - window < k <= q`` and ``token_valid[k]``. Only dense fallback paths
    need this; the registered compressed-window op builds the same mask in-kernel from ``token_valid``.

    Args:
        token_valid: Per-key validity ``[B, S]``.
        window: Sliding-window size.

    Returns:
        Additive fp32 bias ``[B, 1, S, S]``.
    """
    positions = jnp.arange(token_valid.shape[1], dtype=jnp.int32)
    allowed = window_visible(positions[:, None], positions[None, :], window)[None, None]
    allowed = allowed & token_valid.astype(bool)[:, None, None, :]
    return jnp.where(allowed, 0.0, MASK_MIN).astype(jnp.float32)


def sink_attention(
    q: Float[Array, "batch heads seq dim"],
    kv: Float[Array, "batch kv_len dim"],
    attn_bias: Float[Array, "batch 1 seq kv_len"],
    sinks: Float[Array, " heads"],
    *,
    scaling: float,
    precision: tp.Any = None,
) -> Float[Array, "batch heads seq dim"]:
    """Dense sink-augmented shared-KV attention (``K == V``, one KV head broadcast over all query heads).

    ``softmax([scaling * q.kv + bias, sink[h]])`` in fp32 with the sink column dropped before weighting the values:
    the sink only enters the denominator. This is the reference math of the compressed-window attention operations
    and the fallback the DeepSeek-V4 family uses when the fused op is off.

    Args:
        q: Rotated queries ``[B, H, S, D]``.
        kv: Shared key/value axis ``[B, T, D]``.
        attn_bias: Additive fp32 bias ``[B, 1, S, T]`` (head-broadcast).
        sinks: Per-head sink logits ``[H]``.
        scaling: Logit scale.
        precision: Matmul precision.

    Returns:
        Attention output ``[B, H, S, D]`` in ``kv``'s dtype.
    """
    batch, heads, seq, _ = q.shape
    logits = jnp.einsum("bhsd,btd->bhst", q, kv, precision=precision).astype(jnp.float32)
    logits = logits * scaling + attn_bias
    sink = jnp.broadcast_to(sinks.astype(jnp.float32).reshape(1, heads, 1, 1), (batch, heads, seq, 1))
    combined = jnp.concatenate([logits, sink], axis=-1)
    combined = combined - jnp.max(combined, axis=-1, keepdims=True)
    probs = jax.nn.softmax(combined, axis=-1)
    return jnp.einsum("bhst,btd->bhsd", probs[..., :-1].astype(kv.dtype), kv, precision=precision)


def ring_prefill_write(
    ring: Float[Array, "batch window dim"],
    kv: Float[Array, "batch seq dim"],
    window: int,
    *,
    start_position: int = 0,
) -> Float[Array, "batch window dim"]:
    """Seed a ring with the last ``window`` token KVs of a prefill.

    Args:
        ring: Ring buffer ``[B, window, D]``.
        kv: Prefill token KVs ``[B, S, D]``.
        window: Ring length.
        start_position: Absolute position of the first KV, for pre-projected prompt tails.

    Returns:
        The updated ring (slot ``p % window`` holds position ``p`` for the last ``window`` positions).
    """
    seq = kv.shape[1]
    start = max(0, seq - window)
    slot_idx = (start_position + jnp.arange(start, seq)) % window
    return ring.at[:, slot_idx].set(kv[:, start:].astype(ring.dtype))


def ring_decode_write(
    ring: Float[Array, "batch window dim"],
    kv_t: Float[Array, "batch dim"],
    position: Int[Array, " batch"],
    window: int,
) -> Float[Array, "batch window dim"]:
    """Write one token KV per row into slot ``position % window``.

    Args:
        ring: Ring buffer ``[B, window, D]``.
        kv_t: The new token KV per row ``[B, D]``.
        position: Stream position of that token per row ``[B]``.
        window: Ring length.

    Returns:
        The updated ring.
    """
    rows = jnp.arange(kv_t.shape[0])
    return ring.at[rows, position % window].set(kv_t.astype(ring.dtype))


def ring_slot_positions(position: Int[Array, " batch"], window: int) -> Int[Array, "batch window"]:
    """Stream position held by every ring slot once ``position`` has been written.

    Slot ``s`` holds the latest position ``<= position`` congruent to ``s`` modulo ``window``; a negative value
    means the slot has not been written yet.

    Args:
        position: Newest written position per row ``[B]``.
        window: Ring length.

    Returns:
        Integer positions ``[B, window]``.
    """
    return position[:, None] - ((position[:, None] - jnp.arange(window)[None, :]) % window)


def ring_visibility_bias(slot_positions: Int[Array, "batch window"]) -> Float[Array, "batch window"]:
    """Additive fp32 bias that hides ring slots which have not been written (``slot_positions < 0``)."""
    return jnp.where(slot_positions >= 0, 0.0, MASK_MIN).astype(jnp.float32)


def block_token_bias(
    positions: Int[Array, "batch block"],
    valid: Bool[Array, "batch block"],
    window: int,
) -> Float[Array, "batch block keys"]:
    """Token-region bias for a block of queries attending to ``[pre-block ring | the block's own keys]``.

    Each row's valid cells are a prefix of the block at consecutive positions starting at ``positions[:, 0]``. A query
    sees a ring slot when it was written before the block and is still inside the query's window, and a block key when
    it is valid and not after the query. This is the same visibility as running a single-token decode per column.

    Args:
        positions: Stream positions ``[B, blk]`` (garbage at invalid cells).
        valid: ``[B, blk]`` bool, a prefix per row.
        window: Ring length (sliding window).

    Returns:
        Additive fp32 bias ``[B, blk, window + blk]``.
    """
    positions = positions.astype(jnp.int32)
    block = positions.shape[1]
    slot_pos = ring_slot_positions(positions[:, 0] - 1, window)  # pre-block ring contents (negative = empty)
    ring_vis = (slot_pos[:, None, :] >= 0) & (slot_pos[:, None, :] > positions[:, :, None] - window)
    col = jnp.arange(block, dtype=jnp.int32)
    block_vis = (col[None, None, :] <= col[None, :, None]) & valid[:, None, :]
    return jnp.where(jnp.concatenate([ring_vis, block_vis], axis=-1), 0.0, MASK_MIN).astype(jnp.float32)


def block_sink_attention(
    q: Float[Array, "batch heads block dim"],
    token_keys: Float[Array, "batch keys dim"],
    token_bias: Float[Array, "batch block keys"],
    sinks: Float[Array, " heads"],
    *,
    scaling: float,
    gathered: Float[Array, "batch block k dim"] | None = None,
    gathered_bias: Float[Array, "batch block k"] | None = None,
    precision: tp.Any = None,
) -> Float[Array, "batch heads block dim"]:
    """Sink-augmented shared-KV attention of a query block over shared token keys plus per-query gathered entries.

    ``softmax([scaling * q.k + bias | scaling * q.e + entry_bias | sink])`` in fp32, the sink entering only the
    denominator (the block form of :func:`sink_attention`; ``K == V``). Gathered entries differ per query, so they are
    contracted separately and never broadcast into a ``[B, blk, blk * k]`` key axis.

    Args:
        q: Rotated queries ``[B, H, blk, D]``.
        token_keys: Keys shared by the block ``[B, L, D]`` (ring + block).
        token_bias: Additive fp32 bias ``[B, blk, L]`` (see :func:`block_token_bias`).
        sinks: Per-head sink logits ``[H]``.
        scaling: Logit scale.
        gathered: Optional per-query selected entries ``[B, blk, k, D]``.
        gathered_bias: Their fp32 validity bias ``[B, blk, k]`` (required with ``gathered``).
        precision: Matmul precision.

    Returns:
        ``[B, H, blk, D]`` in ``token_keys``' dtype.
    """
    batch, heads, block, _ = q.shape
    dtype = token_keys.dtype
    logits = jnp.einsum("shqd,skd->shqk", q, token_keys, precision=precision).astype(jnp.float32)
    parts = [logits * scaling + token_bias[:, None]]
    if gathered is not None:
        entry_logits = jnp.einsum("shqd,sqkd->shqk", q, gathered, precision=precision).astype(jnp.float32)
        parts.append(entry_logits * scaling + gathered_bias[:, None])
    sink = jnp.broadcast_to(sinks.astype(jnp.float32).reshape(1, heads, 1, 1), (batch, heads, block, 1))
    combined = jnp.concatenate([*parts, sink], axis=-1)
    probs = jax.nn.softmax(combined - jnp.max(combined, axis=-1, keepdims=True), axis=-1).astype(dtype)
    n_tok = token_keys.shape[1]
    out = jnp.einsum("shqk,skd->shqd", probs[..., :n_tok], token_keys, precision=precision)
    if gathered is not None:
        out = out + jnp.einsum("shqk,sqkd->shqd", probs[..., n_tok:-1], gathered, precision=precision)
    return out


def gather_selected_entries(
    entries: Float[Array, "batch entries dim"],
    topk: Int[Array, "batch k"],
) -> tuple[Float[Array, "batch k dim"], Float[Array, "batch k"]]:
    """Gather the compressed entries picked by one decode step and their validity bias.

    Args:
        entries: Compressed entries ``[B, T, D]``.
        topk: Selected entry offsets ``[B, k]``; ``-1`` means no entry.

    Returns:
        ``(gathered [B, k, D], bias [B, k])``; the fp32 bias is ``0`` for valid picks and the fp32 minimum otherwise.
    """
    # Padding picks (``-1``) read distinct rows instead of all hitting row 0: on TPU a gather whose padding cells all
    # target one address measured ~2.7x slower than the same gather over spread rows (DeepSeek-V4.1 verify block,
    # [8 slots, 8 cells x 512] over [8, 262144, 512] bf16). Their bias is the fp32 minimum, so the row read is unused.
    valid = topk >= 0
    spread = jnp.broadcast_to(jnp.arange(topk.shape[-1], dtype=topk.dtype) % entries.shape[1], topk.shape)
    gathered = jnp.take_along_axis(entries, jnp.where(valid, topk, spread)[..., None], axis=1)
    gathered = jnp.where(valid[..., None], gathered, jnp.zeros((), dtype=entries.dtype))
    bias = jnp.where(valid, 0.0, MASK_MIN).astype(jnp.float32)
    return gathered, bias
