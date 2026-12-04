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

"""Unified Attention Module for EasyDeL.

This module provides a single base class (UnifiedAttention) that supports multiple
attention mechanisms through method-based routing. It enables building attention
layers for various model architectures without code duplication.

Supported Attention Types:
    Standard RoPE:
        Rotary Position Embedding-based attention used by most modern models
        including Llama, Mistral, Gemma, Qwen, and others.

    Multi-head Latent Attention (MLA):
        DeepSeek V2/V3 style attention with LoRA-compressed queries and
        compressed key-value projections for memory efficiency.

    ALiBi (Attention with Linear Biases):
        Position-independent attention with learned linear biases,
        used by models like Falcon and MPT.

Key Features:
    Multiple Forward Paths:
        - forward_standard(): Standard RoPE-based attention
        - forward_mla(): Multi-head Latent Attention
        - forward_alibi(): ALiBi positional bias attention

    Post-processing Hooks:
        - _preprocess_qkv(): Transform Q/K/V before reshape
        - _postprocess_qkv(): Apply Q/K normalization after reshape

    Projection Customization:
        - Fused or separate Q/K/V projections
        - Customizable projection names via projection_mapping
        - Support for MLA-specific projections

    Memory Optimization:
        - Sliding window attention for local context
        - KV caching for autoregressive generation
        - Grouped Query Attention (GQA) support

Classes:
    UnifiedAttention:
        Base attention module supporting standard, MLA, and ALiBi attention.

Functions:
    apply_rotary_pos_emb:
        Apply rotary position embeddings to query and key tensors.

Example:
    Creating a standard attention layer::

        >>> from easydel.layers.attention import UnifiedAttention
        >>>
        >>> class LlamaAttention(UnifiedAttention):
        ...     '''Llama-style attention with Q/K normalization.'''
        ...
        ...     def _postprocess_qkv(self, q, k, v):
        ...         q = self.q_norm(q)
        ...         k = self.k_norm(k)
        ...         return q, k, v

    Creating MLA attention (DeepSeek)::

        >>> class DeepseekAttention(UnifiedAttention):
        ...     def __init__(self, config, rngs, layer_idx, ...):
        ...         super().__init__(
        ...             config, rngs=rngs, layer_idx=layer_idx,
        ...             attention_type='mla',
        ...             use_mla_lora=True
        ...         )

    Creating ALiBi attention (Falcon)::

        >>> class FalconAttention(UnifiedAttention):
        ...     def __init__(self, config, rngs, layer_idx, ...):
        ...         super().__init__(
        ...             config, rngs=rngs, layer_idx=layer_idx,
        ...             attention_type='alibi'
        ...         )

Note:
    The UnifiedAttention class is designed to be subclassed for specific model
    architectures. Override methods like _postprocess_qkv(), _create_rotary(),
    or the projection creation methods to customize behavior.

See Also:
    - easydel.layers.attention: FlexibleAttentionModule for attention computation
    - easydel.layers.components.rotary_embedding: RoPE implementations
    - easydel.layers.caching: KV cache implementations
"""

from __future__ import annotations

import copy
import inspect
import math
import warnings
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, TypeVar, cast

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, DTypeLike, Float, Int, PRNGKeyArray
from spectrax import common_types, nn, with_sharding_constraint

from easydel.caching import (
    MLARaggedPagesCacheView,
    OperationsMetadata,
    ParallelHybridCacheView,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
    UnifiedAttentionCacheView,
)
from easydel.infra.modeling_outputs import AttentionLayerOutput
from easydel.operations import AttentionOutput, OperationRegistry
from easydel.operations.requirements import CacheType, ExecutionMode

from ..layouts import build_fused_qkv_projection
from ..linears import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from ..norms._norms import RMSNorm
from ..rotary import apply_mla_rope, yarn_get_mscale
from ._flexible import AttentionMechanisms, AttentionModule, FlexibleAttentionModule, get_optimal_config

if TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig
else:
    EasyDeLBaseConfig = object


Cfg = TypeVar("BaseModuleCfg", bound=EasyDeLBaseConfig)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    """Apply split-half rotary embeddings to query and key tensors.

    Args:
        q: Queries ``[batch, heads, seq, dim]``.
        k: Keys ``[batch, kv_heads, seq, dim]``.
        cos: Cosine lookup table ``[max_seq_len, dim]``.
        sin: Sine lookup table ``[max_seq_len, dim]``.
        position_ids: Lookup positions ``[batch, seq]``.

    Returns:
        Rotated query and key tensors, preserving their shapes.
    """
    cos = cos[position_ids][:, None, :, :]
    sin = sin[position_ids][:, None, :, :]

    def rotate(x):
        half = x.shape[-1] // 2
        return x * cos + jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1) * sin

    return rotate(q), rotate(k)


def _impl_names(impl: object) -> set[str]:
    """Return the normalized lowercase implementation name set for an attention op."""
    raw = getattr(impl, "get_impl_name", lambda: None)()
    if raw is None:
        return set()
    if isinstance(raw, tuple):
        return {str(name).lower() for name in raw}
    return {str(raw).lower()}


def cu_seqlens_to_segment_ids(cu_seqlens: Array, seq_length: int) -> Int[Array, "1 seq_length"]:
    """Convert cumulative segment boundaries into ``(1, seq_length)`` segment IDs in O(L).

    Works identically on concrete NumPy/Python sequences and traced JAX arrays
    inside ``jax.jit``. Positions inside segment ``i``
    (``cu_seqlens[i] <= pos < cu_seqlens[i + 1]``) receive segment ID ``i``;
    out-of-range or trailing padded positions receive ``-1`` (the ``MaskInfo``
    padding sentinel).

    Args:
        cu_seqlens: 1-D non-decreasing exclusive-prefix offsets
            ``[c_0, c_1, ..., c_M]`` of shape ``(num_segments + 1,)``.
        seq_length: Total packed sequence length ``L``.

    Returns:
        Integer array of shape ``(1, seq_length)`` with non-negative segment
        IDs for valid tokens and ``-1`` for out-of-range/padded tokens.
    """
    cu = jnp.asarray(cu_seqlens, dtype=jnp.int32).reshape(-1)
    if cu.shape[0] < 2:
        raise ValueError(f"cu_seqlens must have at least 2 boundary entries, got shape {cu.shape}.")
    positions = jnp.arange(seq_length, dtype=jnp.int32)
    raw_seg = jnp.searchsorted(cu[1:], positions, side="right").astype(jnp.int32)
    valid = (positions >= cu[0]) & (positions < cu[-1])
    segment_ids = jnp.where(valid, raw_seg, jnp.int32(-1))
    return segment_ids[None, :]


def cu_seqlens_to_mask_info(cu_seqlens: Array, seq_length: int) -> MaskInfo:
    """Build a lazy O(L) :class:`MaskInfo` from cumulative segment boundaries.

    Avoids materializing an ``O(L^2)`` block-diagonal additive bias tensor by
    encoding segment boundaries as ``(1, seq_length)`` integer segment IDs.

    Args:
        cu_seqlens: 1-D cumulative segment boundaries ``(num_segments + 1,)``.
        seq_length: Total packed sequence length ``L``.

    Returns:
        Lazy :class:`MaskInfo` with ``_attention_mask=None`` and ``q_segment_ids``
        populated for bidirectional segment-isolated attention.
    """
    return MaskInfo.from_segments(q_segment_ids=cu_seqlens_to_segment_ids(cu_seqlens, seq_length))


def resolve_dense_encoder_attn_mechanism(config: EasyDeLBaseConfig) -> AttentionMechanisms | str | None:
    """Resolve the attention mechanism for cache-free encoder towers (vision/audio/codec).

    Honors ``config.attn_mechanism`` whenever it supports cache-free dense
    execution (``auto``, ``blocksparse``/``splash``, ``flash_attn2``, ``sdpa``,
    ``ring``, ``cudnn``, ``vanilla``, ...). Only when serving stacks
    recursively retarget ``config.attn_mechanism`` onto a paged-only or
    decode-only mechanism (e.g. ``ragged_page_attention_v3``,
    ``unified_attention``, ``multi_latent_ragged_page_attention_v2``,
    ``ring_paged``, ``autoregressive_decodeattn``) does this fall back to the
    hardware-optimal non-paged mechanism via :func:`get_optimal_config` without
    mutating ``config.attn_dtype``.

    Args:
        config: Encoder or model configuration carrying ``attn_mechanism``.

    Returns:
        ``None`` to let :class:`FlexibleAttentionModule` honor
        ``config.attn_mechanism`` verbatim, or a non-paged
        :class:`AttentionMechanisms` fallback when ``config.attn_mechanism``
        requires a paged/decode-only cache.
    """
    raw_mech = getattr(config, "attn_mechanism", None)
    if raw_mech is None:
        return None
    mech_name = str(getattr(raw_mech, "value", raw_mech)).lower()
    if mech_name == AttentionMechanisms.AUTO.value:
        return None
    if mech_name == AttentionMechanisms.REGRESSIVE_DECODE.value:
        return get_optimal_config()[0]
    try:
        op_cls = OperationRegistry.get(mech_name)
    except ValueError:
        return None
    reqs = op_cls.get_requirements(ExecutionMode.PREFILL)
    if not reqs.cache.is_compatible_with(CacheType.TRANSFORMER):
        return get_optimal_config()[0]
    return None


def _resolve_tpu_blocksparse_alignment(performer: FlexibleAttentionModule) -> int:
    """Return the sequence alignment multiple required by TPU Pallas BlockSparseAttn."""
    cfg = performer.metadata.get_operation_config("blocksparse")
    if cfg is not None:
        fwd = getattr(cfg, "fwd_params", None)
        bwd = getattr(cfg, "bwd_params", None)
        blocks = [
            int(v)
            for v in (
                getattr(fwd, "q_blocksize", None),
                getattr(fwd, "kv_blocksize", None),
                getattr(bwd, "q_blocksize", None),
                getattr(bwd, "kv_blocksize", None),
            )
            if v is not None and int(v) > 0
        ]
        if blocks:
            align = math.lcm(*(((b + 127) // 128) * 128 for b in blocks))
            return align
    return 512


def run_dense_encoder_attention(
    performer: FlexibleAttentionModule,
    *,
    query_states: Float[Array, "batch seq_q heads dim"],
    key_states: Float[Array, "batch seq_k kv_heads dim"],
    value_states: Float[Array, "batch seq_k kv_heads dim"],
    mask_info: MaskInfo | None = None,
    causal: bool = False,
    output_attentions: bool = False,
    precision: jax.lax.PrecisionLike = None,
    compute_dtype: jnp.dtype | None = None,
    bias: Array | None = None,
    sliding_window: int | tuple[int, int] | None = None,
) -> AttentionOutput:
    """Execute cache-free encoder attention safely across all backends and shapes.

    Dispatches directly through ``performer.forward`` on every compatible
    backend. When ``performer.impl`` is TPU ``BlockSparseAttn`` (SplashAttention)
    and an encoder runs with arbitrary patch counts or ViT head dimensions
    (e.g. ``head_dim=72`` or ``seq_len=1025`` with CLS tokens):

    * If ``output_attentions`` is requested, an explicit additive ``bias`` is
      supplied, or ``seq_len < 128`` (tiny unit-test grids), delegates cleanly
      to registered ``vanilla`` attention with exact ``compute_dtype`` and
      ``precision``.
    * Otherwise, if ``seq_len`` or ``head_dim`` does not meet TPU Pallas block
      alignment (multiple of ``512``/``128``), pads ``Q, K, V`` with zero
      features and ``segment_id = -1`` tail tokens (preserving ``softmax_scale``
      and exact segment isolation), executes O(L) TPU BlockSparse attention,
      and slices back to ``[:, :q_len, :, :head_dim]``.

    Args:
        performer: Cache-free :class:`FlexibleAttentionModule`.
        query_states: Query tensor ``(batch, q_len, num_heads, head_dim)``.
        key_states: Key tensor ``(batch, kv_len, num_kv_heads, head_dim)``.
        value_states: Value tensor ``(batch, kv_len, num_kv_heads, head_dim)``.
        mask_info: Optional lazy :class:`MaskInfo`.
        causal: Whether attention is causal. Defaults to ``False``.
        output_attentions: Whether to return attention weights.
        precision: Optional JAX matmul precision.
        compute_dtype: Optional compute dtype override.
        bias: Optional explicit additive bias tensor.
        sliding_window: Optional sliding window size or ``(left, right)`` tuple.

    Returns:
        :class:`AttentionOutput` matching the unpadded query shape.
    """
    impl_names = _impl_names(performer.impl)
    is_tpu_blocksparse = (
        jax.default_backend() == "tpu"
        and bool(impl_names & {AttentionMechanisms.BLOCKSPARSE.value, "splash"})
        and not (performer.dropout_prob > 0.0 and performer.training and performer.deterministic is not True)
    )
    if not is_tpu_blocksparse:
        return performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=common_types.MODE_TRAIN,
            mask_info=mask_info,
            bias=bias,
            causal=causal,
            sliding_window=sliding_window,
            output_attentions=output_attentions,
            precision=precision,
            compute_dtype=compute_dtype,
        )

    batch_size, q_len, _, head_dim = query_states.shape
    kv_len = key_states.shape[1]
    v_dim = value_states.shape[-1]
    has_custom_dense_mask = (
        mask_info is not None
        and getattr(mask_info, "_attention_mask", None) is not None
        and not getattr(mask_info, "padding_only", False)
    )
    align = _resolve_tpu_blocksparse_alignment(performer)
    needs_seq_pad = (q_len % align != 0) or (kv_len % align != 0)
    needs_head_pad = (head_dim % 128 != 0) or (v_dim % 128 != 0)
    effective_softmax_scale = performer.softmax_scale if performer.softmax_scale is not None else float(head_dim**-0.5)
    cannot_use_blocksparse = (
        bias is not None or output_attentions or q_len < 128 or kv_len < 128 or has_custom_dense_mask
    )
    if cannot_use_blocksparse:
        vanilla_op = OperationRegistry.create(
            AttentionMechanisms.VANILLA.value,
            performer.metadata,
            requires_cache=False,
        )
        out = vanilla_op(
            query=query_states,
            key=key_states,
            value=value_states,
            mask_info=mask_info,
            bias=bias,
            causal=causal,
            sliding_window=sliding_window,
            softmax_scale=effective_softmax_scale,
            deterministic=True,
            dropout_prob=0.0,
            precision=precision,
            compute_dtype=compute_dtype,
        )
        target_dtype = compute_dtype if compute_dtype is not None else performer.impl.metadata.runtime_dtype
        return AttentionOutput(
            attention_outputs=out.attention_outputs.astype(target_dtype),
            attention_weights=(
                out.attention_weights.astype(target_dtype)
                if output_attentions and out.attention_weights is not None
                else None
            ),
            cache_view=out.cache_view,
        )

    if not needs_seq_pad and not needs_head_pad:
        return performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=common_types.MODE_TRAIN,
            mask_info=mask_info,
            causal=causal,
            sliding_window=sliding_window,
            output_attentions=False,
            precision=precision,
            compute_dtype=compute_dtype,
        )

    pad_q = (-q_len) % align
    pad_kv = (-kv_len) % align
    target_d = ((max(head_dim, v_dim) + 127) // 128) * 128
    pad_d = target_d - head_dim
    pad_vd = target_d - v_dim
    q_padded = jnp.pad(query_states, ((0, 0), (0, pad_q), (0, 0), (0, pad_d)))
    k_padded = jnp.pad(key_states, ((0, 0), (0, pad_kv), (0, 0), (0, pad_d)))
    v_padded = jnp.pad(value_states, ((0, 0), (0, pad_kv), (0, 0), (0, pad_vd)))

    padded_mask_info = mask_info
    if pad_q > 0 or pad_kv > 0:
        q_pos_pad = None
        kv_pos_pad = None
        if mask_info is None:
            q_seg = jnp.zeros((batch_size, q_len), dtype=jnp.int32)
            kv_seg = jnp.zeros((batch_size, kv_len), dtype=jnp.int32)
        else:
            q_seg = getattr(mask_info, "_q_segment_ids", None)
            kv_seg = getattr(mask_info, "_kv_segment_ids", None)
            if q_seg is None or kv_seg is None:
                q_seg, kv_seg = mask_info.get_or_compute_segment_ids(per_head=False)
            q_seg = jnp.asarray(q_seg, dtype=jnp.int32)
            kv_seg = jnp.asarray(kv_seg, dtype=jnp.int32)
            if q_seg.ndim == 3:
                q_seg = q_seg[:, 0, :]
            if kv_seg.ndim == 3:
                kv_seg = kv_seg[:, 0, :]
            raw_q_pos = getattr(mask_info, "q_positions", None)
            raw_kv_pos = getattr(mask_info, "kv_positions", None)
            if raw_q_pos is not None:
                q_pos_pad = jnp.pad(jnp.asarray(raw_q_pos, dtype=jnp.int32)[:, :q_len], ((0, 0), (0, pad_q)))
            if raw_kv_pos is not None:
                kv_pos_pad = jnp.pad(jnp.asarray(raw_kv_pos, dtype=jnp.int32)[:, :kv_len], ((0, 0), (0, pad_kv)))
        # Give TPU-alignment tail tokens their own isolated non-negative segment ID
        # whenever tail queries have matching tail keys (always true for self-attention).
        # Because real tokens have strictly smaller segment IDs, tail tokens remain 100%
        # isolated from real tokens while always having >= 1 valid zero-valued self-key,
        # avoiding 0/0 NaNs in SplashAttention forward/backward on all-masked tail rows.
        if pad_q > 0 and pad_kv > 0 and (not causal or q_len == kv_len):
            tail_seg_id = jnp.maximum(jnp.maximum(jnp.max(q_seg[:, :q_len]), jnp.max(kv_seg[:, :kv_len])), jnp.int32(0))
            tail_seg_id = tail_seg_id + jnp.int32(1)
        else:
            tail_seg_id = jnp.int32(-1)
        q_seg = jnp.pad(q_seg[:, :q_len], ((0, 0), (0, pad_q)), constant_values=tail_seg_id)
        kv_seg = jnp.pad(kv_seg[:, :kv_len], ((0, 0), (0, pad_kv)), constant_values=tail_seg_id)
        padded_mask_info = MaskInfo.from_segments(
            q_segment_ids=q_seg,
            kv_segment_ids=kv_seg,
            q_positions=q_pos_pad,
            kv_positions=kv_pos_pad,
        )

    out = performer.forward(
        query_states=q_padded,
        key_states=k_padded,
        value_states=v_padded,
        mode=common_types.MODE_TRAIN,
        mask_info=padded_mask_info,
        causal=causal,
        sliding_window=sliding_window,
        softmax_scale=effective_softmax_scale,
        output_attentions=False,
        precision=precision,
        compute_dtype=compute_dtype,
    )
    return AttentionOutput(
        attention_outputs=out.attention_outputs[:, :q_len, :, :v_dim],
        attention_weights=None,
        cache_view=out.cache_view,
    )


def _segment_local_positions(segment_ids: Array) -> Int[Array, "batch seq_len"]:
    """Compute 0-based per-segment token positions with padding zeroed (non-mutating, O(L))."""
    seg = jnp.asarray(segment_ids, dtype=jnp.int32)
    if seg.ndim == 3:
        seg = seg[:, 0, :]
    if seg.shape[-1] == 0:
        return seg
    is_pad = seg < 0
    prev = jnp.pad(seg[:, :-1], ((0, 0), (1, 0)), constant_values=jnp.int32(-1))
    is_new = (~is_pad) & (seg != prev)
    idx = jnp.broadcast_to(jnp.arange(seg.shape[1], dtype=jnp.int32)[None, :], seg.shape)
    start = jax.lax.cummax(jnp.where(is_new, idx, jnp.int32(-1)), axis=1)
    return jnp.where(is_pad, jnp.int32(0), idx - start)


def _has_packed_segments(mask_info: MaskInfo | None) -> bool:
    """Return True when ``mask_info`` carries non-padding-only segment IDs (packed documents)."""
    if mask_info is None or getattr(mask_info, "padding_only", False):
        return False
    return (
        getattr(mask_info, "_q_segment_ids", None) is not None or getattr(mask_info, "_kv_segment_ids", None) is not None
    )


def _op_supports_alibi_slopes(impl: object) -> bool:
    """Return True when an attention op accepts 1-D ``alibi_slopes`` natively."""
    names = _impl_names(impl)
    if AttentionMechanisms.RAGGED_PAGE_ATTENTION_V2.value in names:
        return False
    if names & {AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3.value, "paged_attention_reference"}:
        return True
    fn = getattr(impl, "forward_native", None)
    if fn is None:
        return False
    try:
        return "alibi_slopes" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _op_supports_bias(impl: object) -> bool:
    """Return True when an attention op honors an additive ``bias`` tensor."""
    names = _impl_names(impl)
    if AttentionMechanisms.RING.value in names:
        return True
    fn = getattr(impl, "forward_native", None)
    if fn is None:
        return False
    try:
        return "bias" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _op_supports_broadcast_q_bias(
    impl: object,
    mask_info: MaskInfo | None,
    *,
    dropout_prob: float = 0.0,
    deterministic: bool = True,
    softmax_aux: Array | None = None,
) -> bool:
    """Return True when ``impl`` accepts ``(batch, heads, 1, kv_len)`` bias without Q expansion."""
    names = _impl_names(impl)
    if AttentionMechanisms.VANILLA.value not in names:
        return False
    can_segmented = (
        mask_info is not None
        and getattr(mask_info, "_attention_mask", None) is None
        and (
            getattr(mask_info, "_q_segment_ids", None) is not None
            or getattr(mask_info, "_kv_segment_ids", None) is not None
        )
    )
    return bool(
        can_segmented
        or (dropout_prob > 0.0 and not deterministic)
        or (softmax_aux is not None and softmax_aux.ndim == 4)
    )


def _alibi_blockwise_attention(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    *,
    alibi_bias: Array | None,
    alibi_slopes: Array | None,
    mask_info: MaskInfo | None,
    q_positions: Int[Array, "batch q_len"] | None,
    kv_positions: Int[Array, "batch kv_len"] | None,
    causal: bool,
    sliding_window: int | tuple[int, int] | None,
    softmax_scale: float,
    logits_soft_cap: float | None = None,
    softmax_aux: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
    out_dtype: jnp.dtype | None = None,
    mesh: jax.sharding.Mesh | None = None,
    output_sharding: jax.sharding.PartitionSpec | None = None,
    block_q: int = 128,
    block_k: int = 512,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Exact O(block_q * block_k) tiled ALiBi attention via ``jax.lax.scan`` in float32.

    Used when the configured non-paged attention backend (e.g. TPU ``blocksparse``)
    accepts neither ``alibi_slopes`` nor an additive ``bias`` tensor, or when
    expanding a per-key ALiBi tensor to ``(B, H, Q, K)`` would trigger quadratic
    HBM materialization at long context lengths.
    """
    batch_size, q_len, num_q_heads, head_dim = query.shape
    kv_len = key.shape[1]
    num_kv_heads = key.shape[2]
    vhead_dim = value.shape[-1]
    kv_reps = num_q_heads // num_kv_heads
    target_dtype = out_dtype if out_dtype is not None else query.dtype
    if q_len == 0 or kv_len == 0:
        return jnp.zeros((batch_size, q_len, num_q_heads, vhead_dim), dtype=target_dtype)

    bq = min(block_q, q_len)
    bk = min(block_k, kv_len)
    pad_q = (-q_len) % bq
    pad_k = (-kv_len) % bk
    q_len_pad = q_len + pad_q
    kv_len_pad = kv_len + pad_k
    n_q = q_len_pad // bq
    n_k = kv_len_pad // bk

    q_pad = jnp.pad(query, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
    k_pad = jnp.pad(key, ((0, 0), (0, pad_k), (0, 0), (0, 0)))
    v_pad = jnp.pad(value, ((0, 0), (0, pad_k), (0, 0), (0, 0)))
    k_valid_tail = jnp.arange(kv_len_pad, dtype=jnp.int32) < kv_len

    q_seg = getattr(mask_info, "_q_segment_ids", None) if mask_info is not None else None
    kv_seg = getattr(mask_info, "_kv_segment_ids", None) if mask_info is not None else None
    if q_seg is not None or kv_seg is not None:
        if q_seg is None:
            q_seg = kv_seg
        if kv_seg is None:
            kv_seg = q_seg
        q_seg = jnp.asarray(q_seg, dtype=jnp.int32)
        kv_seg = jnp.asarray(kv_seg, dtype=jnp.int32)
        if q_seg.ndim == 3:
            q_seg = q_seg[:, 0, :]
        if kv_seg.ndim == 3:
            kv_seg = kv_seg[:, 0, :]
        q_seg = jnp.pad(q_seg[:, :q_len], ((0, 0), (0, pad_q)), constant_values=jnp.int32(-1))
        kv_seg = jnp.pad(kv_seg[:, :kv_len], ((0, 0), (0, pad_k)), constant_values=jnp.int32(-1))
    else:
        q_seg = None
        kv_seg = None

    if q_positions is None:
        q_pos = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (batch_size, q_len))
    else:
        q_pos = jnp.broadcast_to(jnp.asarray(q_positions, dtype=jnp.int32)[:, :q_len], (batch_size, q_len))
    if kv_positions is None:
        kv_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (batch_size, kv_len))
    else:
        kv_pos = jnp.broadcast_to(jnp.asarray(kv_positions, dtype=jnp.int32)[:, :kv_len], (batch_size, kv_len))
    q_pos_pad = jnp.pad(q_pos, ((0, 0), (0, pad_q)))
    kv_pos_pad = jnp.pad(kv_pos, ((0, 0), (0, pad_k)))

    dense_mask = getattr(mask_info, "_attention_mask", None) if mask_info is not None else None
    if dense_mask is not None:
        dm = jnp.asarray(dense_mask, dtype=jnp.bool_)
        if dm.ndim == 2:
            dm = dm[:, None, None, :kv_len]
        elif dm.ndim == 3:
            dm = dm[:, None, :q_len, :kv_len]
        else:
            dm = dm[:, :, :q_len, :kv_len]
        dm_pad_q = pad_q if dm.shape[2] == q_len else 0
        dm_pad_k = pad_k if dm.shape[3] == kv_len else 0
        dense_mask = jnp.pad(dm, ((0, 0), (0, 0), (0, dm_pad_q), (0, dm_pad_k)), constant_values=False)

    bias_pad = None
    if alibi_bias is not None:
        b = jnp.asarray(alibi_bias, dtype=jnp.float32)
        if b.ndim == 2:
            b = b[None, :, None, :]
        elif b.ndim == 3:
            b = b[None, :, :, :]
        b_pad_q = pad_q if b.shape[2] == q_len else 0
        b_pad_k = pad_k if b.shape[3] == kv_len else 0
        bias_pad = jnp.pad(b, ((0, 0), (0, 0), (0, b_pad_q), (0, b_pad_k)))

    causal_eff = (
        causal
        and not (q_len == 1 and kv_len > 1)
        and not (mask_info is not None and getattr(mask_info, "causal_mask_baked_in", False))
    )
    window_eff = (
        None
        if (sliding_window is None or (mask_info is not None and getattr(mask_info, "sliding_window_baked_in", False)))
        else sliding_window
    )
    if window_eff is not None:
        if isinstance(window_eff, tuple):
            left_win, right_win = int(window_eff[0]), int(window_eff[1])
        else:
            left_win = right_win = max(int(window_eff) - 1, 0)
    else:
        left_win = right_win = 0

    slopes_f32 = alibi_slopes.astype(jnp.float32) if alibi_slopes is not None else None
    scale_f32 = jnp.asarray(softmax_scale, dtype=jnp.float32)
    cap_f32 = jnp.asarray(logits_soft_cap, dtype=jnp.float32) if logits_soft_cap else None

    q_blocks = q_pad.reshape(batch_size, n_q, bq, num_q_heads, head_dim)
    k_blocks = k_pad.reshape(batch_size, n_k, bk, num_kv_heads, head_dim)
    v_blocks = v_pad.reshape(batch_size, n_k, bk, num_kv_heads, vhead_dim)
    q_pos_blocks = q_pos_pad.reshape(batch_size, n_q, bq)
    kv_pos_blocks = kv_pos_pad.reshape(batch_size, n_k, bk)
    k_tail_blocks = k_valid_tail.reshape(n_k, bk)
    q_seg_blocks = q_seg.reshape(batch_size, n_q, bq) if q_seg is not None else None
    kv_seg_blocks = kv_seg.reshape(batch_size, n_k, bk) if kv_seg is not None else None

    aux_lse_pad = None
    if softmax_aux is not None:
        aux = jnp.asarray(softmax_aux, dtype=jnp.float32)
        if aux.ndim == 4:
            if aux.shape[0] not in (1, batch_size) or aux.shape[2] not in (1, q_len):
                raise ValueError(
                    f"4-D softmax_aux must match batch ({batch_size}) and q_len ({q_len}) or 1; got shape {aux.shape}."
                )
            if aux.shape[1] in (num_q_heads, 1):
                pass
            elif aux.shape[1] == num_kv_heads and num_q_heads % num_kv_heads == 0:
                aux = jnp.repeat(aux, kv_reps, axis=1)
            else:
                raise ValueError(
                    f"4-D softmax_aux head dim must be 1, num_kv_heads ({num_kv_heads}) or "
                    f"num_q_heads ({num_q_heads}); got shape {aux.shape}."
                )
            aux_lse = jax.scipy.special.logsumexp(aux, axis=-1, keepdims=True)
            if aux_lse.shape[2] == q_len and pad_q > 0:
                aux_lse_pad = jnp.pad(
                    aux_lse,
                    ((0, 0), (0, 0), (0, pad_q), (0, 0)),
                    constant_values=jnp.float32(-jnp.inf),
                )
            else:
                aux_lse_pad = aux_lse
        else:
            if aux.ndim == 1:
                aux = aux[:, None] if aux.shape[0] == num_q_heads else aux[None, :]
            if aux.ndim != 2:
                raise ValueError(f"softmax_aux must be 1-D, 2-D, or 4-D, got shape {aux.shape}.")
            if aux.shape[0] in (num_q_heads, 1):
                pass
            elif aux.shape[0] == num_kv_heads and num_q_heads % num_kv_heads == 0:
                aux = jnp.repeat(aux, kv_reps, axis=0)
            else:
                raise ValueError(
                    f"softmax_aux rows must be 1, num_kv_heads ({num_kv_heads}) or num_q_heads ({num_q_heads}); "
                    f"got shape {aux.shape}."
                )
            aux_lse_pad = jax.scipy.special.logsumexp(aux, axis=-1, keepdims=True)[None, :, None, :]

    @jax.checkpoint
    def _q_body(_, q_idx):
        q_tile = q_blocks[:, q_idx].astype(jnp.float32)
        qp_tile = q_pos_blocks[:, q_idx]
        qs_tile = q_seg_blocks[:, q_idx] if q_seg_blocks is not None else None
        q_start = q_idx * bq

        @jax.checkpoint
        def _k_body(carry, k_idx):
            m, denom, acc = carry
            k_tile = k_blocks[:, k_idx].astype(jnp.float32)
            v_tile = v_blocks[:, k_idx].astype(jnp.float32)
            if kv_reps > 1:
                k_tile = jnp.repeat(k_tile, kv_reps, axis=2)
                v_tile = jnp.repeat(v_tile, kv_reps, axis=2)
            kp_tile = kv_pos_blocks[:, k_idx]
            k_start = k_idx * bk

            scores = (
                jnp.einsum("bqhd,bkhd->bhqk", q_tile, k_tile, preferred_element_type=jnp.float32, precision=precision)
                * scale_f32
            )
            if bias_pad is not None:
                b_q_start = 0 if bias_pad.shape[2] == 1 else q_start
                b_q_size = 1 if bias_pad.shape[2] == 1 else bq
                b_k_start = 0 if bias_pad.shape[3] == 1 else k_start
                b_k_size = 1 if bias_pad.shape[3] == 1 else bk
                b_tile = jax.lax.dynamic_slice(
                    bias_pad,
                    (0, 0, b_q_start, b_k_start),
                    (bias_pad.shape[0], bias_pad.shape[1], b_q_size, b_k_size),
                )
                scores = scores + b_tile
            elif slopes_f32 is not None:
                rel = (kp_tile[:, None, :] - qp_tile[:, :, None]).astype(jnp.float32)
                scores = scores + slopes_f32[None, :, None, None] * rel[:, None, :, :]

            if cap_f32 is not None:
                scores = cap_f32 * jnp.tanh(scores / cap_f32)

            valid = k_tail_blocks[k_idx][None, None, None, :]
            if qs_tile is not None and kv_seg_blocks is not None:
                ks_tile = kv_seg_blocks[:, k_idx]
                seg_ok = (
                    (qs_tile[:, :, None] >= 0)
                    & (ks_tile[:, None, :] >= 0)
                    & (qs_tile[:, :, None] == ks_tile[:, None, :])
                )
                valid = valid & seg_ok[:, None, :, :]
            if causal_eff:
                valid = valid & (kp_tile[:, None, None, :] <= qp_tile[:, None, :, None])
            if window_eff is not None:
                valid = valid & (kp_tile[:, None, None, :] >= qp_tile[:, None, :, None] - left_win)
                valid = valid & (kp_tile[:, None, None, :] <= qp_tile[:, None, :, None] + right_win)
            if dense_mask is not None:
                m_q_start = 0 if dense_mask.shape[2] == 1 else q_start
                m_q_size = 1 if dense_mask.shape[2] == 1 else bq
                m_k_start = 0 if dense_mask.shape[3] == 1 else k_start
                m_k_size = 1 if dense_mask.shape[3] == 1 else bk
                dm_tile = jax.lax.dynamic_slice(
                    dense_mask,
                    (0, 0, m_q_start, m_k_start),
                    (dense_mask.shape[0], dense_mask.shape[1], m_q_size, m_k_size),
                )
                valid = valid & dm_tile

            masked_scores = jnp.where(valid, scores, jnp.float32(-jnp.inf))
            tile_max = jnp.max(masked_scores, axis=-1, keepdims=True)
            m_new = jnp.maximum(m, tile_max)
            m_safe = jnp.where(jnp.isfinite(m_new), m_new, jnp.float32(0.0))
            alpha = jnp.where(jnp.isfinite(m), jnp.exp(m - m_safe), jnp.float32(0.0))
            probs = jnp.where(valid, jnp.exp(masked_scores - m_safe), jnp.float32(0.0))
            denom_new = denom * alpha + jnp.sum(probs, axis=-1, keepdims=True)
            acc_new = acc * alpha.transpose(0, 2, 1, 3) + jnp.einsum(
                "bhqk,bkhd->bqhd", probs, v_tile, preferred_element_type=jnp.float32, precision=precision
            )
            return (m_new, denom_new, acc_new), None

        init_m = jnp.full((batch_size, num_q_heads, bq, 1), -jnp.inf, dtype=jnp.float32)
        init_denom = jnp.zeros((batch_size, num_q_heads, bq, 1), dtype=jnp.float32)
        init_acc = jnp.zeros((batch_size, bq, num_q_heads, vhead_dim), dtype=jnp.float32)
        (m_fin, denom_fin, acc_fin), _ = jax.lax.scan(_k_body, (init_m, init_denom, init_acc), jnp.arange(n_k))

        if aux_lse_pad is not None:
            if aux_lse_pad.shape[2] == 1:
                aux_lse = aux_lse_pad
            else:
                aux_lse = jax.lax.dynamic_slice(
                    aux_lse_pad,
                    (0, 0, q_start, 0),
                    (aux_lse_pad.shape[0], aux_lse_pad.shape[1], bq, 1),
                )
            m_total = jnp.maximum(m_fin, aux_lse)
            m_safe = jnp.where(jnp.isfinite(m_total), m_total, jnp.float32(0.0))
            alpha = jnp.where(jnp.isfinite(m_fin), jnp.exp(m_fin - m_safe), jnp.float32(0.0))
            aux_exp = jnp.where(jnp.isfinite(aux_lse), jnp.exp(aux_lse - m_safe), jnp.float32(0.0))
            denom_fin = denom_fin * alpha + aux_exp
            acc_fin = acc_fin * alpha.transpose(0, 2, 1, 3)

        denom_bthd = denom_fin.transpose(0, 2, 1, 3)
        out_tile = jnp.where(denom_bthd > 0.0, acc_fin / jnp.maximum(denom_bthd, jnp.float32(1e-30)), jnp.float32(0.0))
        return None, out_tile.astype(target_dtype)

    _, out_blocks = jax.lax.scan(_q_body, None, jnp.arange(n_q))
    out = out_blocks.transpose(1, 0, 2, 3, 4).reshape(batch_size, q_len_pad, num_q_heads, vhead_dim)[:, :q_len]
    if mesh is not None and output_sharding is not None:
        out = with_sharding_constraint(arr=out, sharding=output_sharding, mesh=mesh)
    return out


class UnifiedAttention(AttentionModule, Generic[Cfg]):
    """Unified attention module supporting multiple attention mechanisms.

    A single base class that handles all common attention patterns through:
    1. Multiple forward paths (methods) for different attention types
    2. Post-processing hooks for Q/K normalization and other transformations
    3. Automatic routing based on configuration

    Supported Attention Types:
        - standard: RoPE-based attention (default, most models)
        - mla: Multi-head Latent Attention (DeepSeek V2/V3)
        - alibi: ALiBi positional bias (Falcon, MPT)

    Key Features:
        - Q/K normalization via _postprocess_qkv() hook
        - Fused or separate QKV projections
        - Sliding window attention
        - Grouped Query Attention (GQA)
        - KV caching support
        - Residual dropout

    Model-specific customizations via override methods:
        - define_network(): Custom projection structure (e.g., fused QKV)
        - _postprocess_qkv(): Apply Q/K normalization or other transformations
        - _create_rotary(): Custom RoPE configuration
        - _create_alibi_slopes(): Custom ALiBi slopes
        - forward(), forward_mla(), forward_alibi(): Full attention path override

    Example:
        >>> # Standard attention with Q/K norm
        >>> class Gemma3Attention(UnifiedAttention):
        ...     def _postprocess_qkv(self, q, k, v):
        ...         q = self.q_norm(q)
        ...         k = self.k_norm(k)
        ...         return q, k, v
        >>>
        >>> # MLA attention (DeepSeek)
        >>> class DeepseekV2Attention(UnifiedAttention):
        ...     def __init__(self, config, ...):
        ...         config.attention_type = 'mla'
        ...         super().__init__(config, ...)
        >>>
        >>> # ALiBi attention (Falcon)
        >>> class FalconAttention(UnifiedAttention):
        ...     def __init__(self, config, ...):
        ...         config.attention_type = 'alibi'
        ...         super().__init__(config, ...)
        >>>
        >>> # Custom projection names (e.g., matching HuggingFace names)
        >>> class CustomAttention(UnifiedAttention):
        ...     projection_mapping: ClassVar = {
        ...         "query_projection": "query_projection",
        ...         "key_projection": "key_projection",
        ...         "value_projection": "value_projection",
        ...         "output_projection": "output_projection",
        ...         "query_key_value_projection": "query_key_value_projection",
        ...     }
    """

    norms_mapping: ClassVar[dict[str, str]] = {
        "query_normalization": "q_norm",
        "key_normalization": "k_norm",
        "value_normalization": "v_norm",
        "output_normalization": "o_norm",
    }
    _spx_scan_safe_static_fields: ClassVar[frozenset[str]] = frozenset({"layer_idx"})
    projection_mapping: ClassVar[dict[str, str]] = {
        "query_projection": "q_proj",
        "key_projection": "k_proj",
        "value_projection": "v_proj",
        "output_projection": "o_proj",
        "query_key_value_projection": "qkv_proj",
        "qkv_projection": "qkv_proj",
        # MLA-specific projections (DeepSeek V2/V3)
        "mla_q_proj": "q_proj",
        "mla_q_a_proj": "q_a_proj",
        "mla_q_a_layernorm": "q_a_layernorm",
        "mla_q_b_proj": "q_b_proj",
        "mla_kv_a_proj_with_mqa": "kv_a_proj_with_mqa",
        "mla_kv_a_layernorm": "kv_a_layernorm",
        "mla_kv_b_proj": "kv_b_proj",
    }
    fused_qkv_layout: ClassVar[Literal["contiguous", "gqa_grouped"]] = "contiguous"

    def _projection_attr(self, logical_name: str) -> str:
        """Resolve a logical projection name to its concrete attribute name.

        Consults :attr:`projection_mapping`, with one wrinkle: the fused
        QKV projection has two historical logical names
        (``"query_key_value_projection"`` and the older ``"qkv_projection"``).
        Lookups for the former first try the canonical key, then the
        legacy key, and finally fall back to the literal default
        ``"qkv_proj"`` so subclasses that override only one of the two
        keys still work.

        Args:
            logical_name: Logical projection name (e.g.
                ``"query_projection"``, ``"output_projection"``,
                ``"query_key_value_projection"``).

        Returns:
            Concrete attribute name on the module (e.g. ``"q_proj"``,
            ``"o_proj"``, ``"qkv_proj"``).
        """
        if logical_name == "query_key_value_projection":
            return self.projection_mapping.get(
                "query_key_value_projection",
                self.projection_mapping.get("qkv_projection", "qkv_proj"),
            )
        return self.projection_mapping[logical_name]

    def __init__(
        self,
        config: Cfg,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
        attention_type: Literal["standard", "mla", "alibi"] = "standard",
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        use_qk_norm: bool = False,
        use_fused_qkv: bool = True,
        use_gqa: bool = False,
        use_mla_lora: bool = False,
    ) -> None:
        """Build the QKV/output projections, RoPE/ALiBi, and the attention performer.

        The constructor reads the standard transformer attention quantities
        from ``config`` (``hidden_size``, ``num_attention_heads``,
        ``num_key_value_heads``, ``head_dim``) — falling back to sensible
        defaults when fields are missing — and then delegates the actual
        layer creation to :meth:`define_network`, which can be overridden
        to swap in fused QKV / model-specific norms / partial-rotary RoPE.

        Args:
            config: Owning model config (an :class:`EasyDeLBaseConfig`
                subclass). Provides hidden size, head counts, RoPE base,
                attention dropout, optional ``head_dim``, ``rms_norm_eps``,
                and ``attention_bias`` flags.
            dtype: Compute dtype for projections, normalisations, and
                attention. Defaults to ``bfloat16``.
            param_dtype: Storage dtype for projection / norm parameters.
                Defaults to ``bfloat16``.
            precision: JAX matmul precision flag forwarded to every linear
                in the block. ``None`` defers to the JIT compiler default.
            rngs: SpecTrax random-number generators consumed in turn by
                each created sub-module's parameter initializer.
            layer_idx: Zero-based index of this layer in the decoder stack.
                Recorded as a static field (see ``_spx_scan_safe_static_fields``)
                so that scanned-stage attention layers stay trace-stable.
            attention_type: Selects the forward path that :meth:`forward`
                routes to:

                * ``"standard"`` — RoPE-based MHA/GQA used by Llama, Mistral,
                  Qwen, Gemma, etc.
                * ``"mla"`` — Multi-head Latent Attention (DeepSeek V2/V3)
                  with optional ``use_mla_lora`` query compression.
                * ``"alibi"`` — ALiBi linear-bias attention (Falcon, MPT);
                  rotary is replaced with a learned per-head slope.
            causal: When ``True`` the attention performer applies a causal
                mask. Set ``False`` for encoder-style cross attention.
            sliding_window: Optional Mistral-style local window. Either an
                integer (symmetric ``[w, w]``) or a ``(left, right)`` tuple.
                ``None`` disables local masking; the kernel still applies
                the causal mask when ``causal=True``.
            use_qk_norm: Enable per-head RMSNorm on the query and key
                tensors (Gemma3, Olmoe). Norms are created via
                :meth:`_create_q_norm` / :meth:`_create_k_norm` and applied
                in :meth:`_postprocess_qkv`.
            use_fused_qkv: Deprecated compatibility argument. Dense attention
                is always structurally fused in EasyDeL.
            use_gqa: Documentation-only flag indicating GQA is in effect
                — the actual GQA broadcasting follows from
                ``num_key_value_heads < num_attention_heads`` regardless.
            use_mla_lora: For ``attention_type="mla"``, switch to the
                LoRA-compressed query path (``q_a_proj`` ->
                ``q_a_layernorm`` -> ``q_b_proj``) used by DeepSeek V3.
        """
        super().__init__(config=config)
        if not use_fused_qkv:
            warnings.warn(
                "use_fused_qkv=False is no longer supported; dense attention is structurally fused. "
                "The argument is ignored.",
                DeprecationWarning,
                stacklevel=2,
            )

        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.layer_idx = layer_idx

        self.attention_type = attention_type
        self.causal = causal
        self.sliding_window = sliding_window
        self.use_qk_norm = use_qk_norm
        self.use_fused_qkv = True
        self.use_tp_interleaved_qkv = False
        self.use_gqa = use_gqa
        self.use_mla_lora = use_mla_lora

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads

        self.num_key_value_heads = getattr(config, "num_key_value_heads", self.num_heads)
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.define_network(config, dtype, param_dtype, precision, rngs)

    def define_network(
        self,
        config: Cfg,
        dtype: DTypeLike,
        param_dtype: DTypeLike,
        precision: jax.lax.Precision,
        rngs: PRNGKeyArray,
    ) -> None:
        """Materialize the attention block's sub-modules.

        Default behaviour:

        * Build the fused QKV projection via :meth:`_create_fused_qkv_proj`
          (independent ``q_proj`` / ``k_proj`` / ``v_proj`` are *not*
          instantiated), bind it under the name from
          :attr:`projection_mapping`, and accumulate the checkpoint reform
          rules so HF q/k/v checkpoints can be loaded into the fused tensor.
        * Build the output projection via :meth:`_create_o_proj`.
        * For ALiBi attention, build the per-head slopes; otherwise build
          the rotary embedding module.
        * Build the :class:`FlexibleAttentionModule` performer.
        * Optionally build Q/K RMSNorms when ``use_qk_norm`` was set.
        * Build an :class:`spx.nn.Dropout` for residual dropout when the
          config requests it.

        Override this method to swap in custom projection structures
        (model-specific norms, partial-rotary RoPE, MLA-only branches, etc.).

        Args:
            config: Owning model configuration.
            dtype: Compute dtype for projections, norms and attention.
            param_dtype: Storage dtype for projection / norm parameters.
            precision: JAX matmul precision flag.
            rngs: SpecTrax RNGs consumed sequentially by each sub-module
                being created.

        Raises:
            ValueError: When the fused QKV projection does not carry a
                :class:`FusedColumnLayout`, which is required to derive
                checkpoint reform rules.
        """
        qkv_attr = self._projection_attr("query_key_value_projection")
        setattr(self, qkv_attr, self._create_fused_qkv_proj(config, dtype, param_dtype, precision, rngs))
        self.use_tp_interleaved_qkv = True
        include_bias = any(bool(getattr(config, attr, False)) for attr in ("attention_bias", "qkv_bias", "bias"))
        if getattr(self.query_key_value_projection, "layout", None) is None:
            raise ValueError(
                f"{type(self).__name__} uses fused QKV with source Q/K/V checkpoint keys, "
                "but query_key_value_projection does not carry a FusedColumnLayout."
            )
        self.query_key_value_projection.build_reform_param(
            qkv_attr,
            config=config,
            include_bias=include_bias,
        )

        setattr(
            self,
            self.projection_mapping["output_projection"],
            self._create_o_proj(config, dtype, param_dtype, precision, rngs),
        )

        if self.attention_type == "alibi":
            self._create_alibi_slopes(config)
            self.rotary = None  # ALiBi does not use rotary embeddings
        else:
            self.rotary = self._create_rotary(config, dtype)

        self.attention_performer: FlexibleAttentionModule | None = self._create_attention_performer(config, rngs)

        if self.use_qk_norm:
            setattr(
                self,
                self.norms_mapping["query_normalization"],
                self._create_q_norm(config, dtype, param_dtype, rngs),
            )

            setattr(
                self,
                self.norms_mapping["key_normalization"],
                self._create_k_norm(config, dtype, param_dtype, rngs),
            )

        if hasattr(config, "resid_pdrop") and config.resid_pdrop > 0:
            # Training-mode dropout draws its key from the stashed Rngs; without
            # it every forward with resid_pdrop > 0 raises outside eval().
            self.resid_dropout = nn.Dropout(rate=config.resid_pdrop, rngs=rngs)

    def _build_mla_projections(
        self,
        config: Cfg,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.Precision,
        rngs: spx.Rngs,
    ):
        """Build the DeepSeek-style MLA projection stack.

        Four families -- ``deepseek_v2``, ``deepseek_v3``, ``glm4_moe_lite`` and
        ``mistral4`` -- carried this method with byte-identical bodies once the
        family-name tokens are normalised; ``glm_moe_dsa`` matched at 0.967,
        differing only by its extra indexer construction. It is parameterised
        entirely through ``self.projection_mapping``, so the HF attribute names
        each family expects are already an input rather than a hardcode.

        When ``q_lora_rank`` is unset a single dense ``q_proj`` is built;
        otherwise the low-rank ``q_a_proj -> q_a_layernorm -> q_b_proj`` chain
        is materialised. Callers override ``define_network`` and delegate here.

        Required on the caller (set in its ``__init__`` before delegating);
        this base class does not define them, so calling this on a non-MLA
        attention layer raises ``AttributeError`` rather than silently
        misbuilding:

        - ``self.use_mla_lora`` -- selects the dense vs low-rank query path
        - ``self.q_head_dim`` -- per-head query width (nope + rope halves)
        - ``self.v_head_dim`` -- per-head value width
        - ``self.projection_mapping`` -- HF attribute names to bind under

        Args:
            config: Model configuration.
            dtype: Computation dtype.
            param_dtype: Parameter dtype.
            precision: JAX matmul precision.
            rngs: Random number generator collection.
        """
        if not self.use_mla_lora:
            setattr(
                self,
                self.projection_mapping["mla_q_proj"],
                ColumnParallelLinear(
                    config.hidden_size,
                    config.num_attention_heads * self.q_head_dim,
                    rngs=rngs,
                    use_bias=False,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    kernel_init=jax.nn.initializers.normal(config.initializer_range),
                    precision=precision,
                ),
            )
        else:
            setattr(
                self,
                self.projection_mapping["mla_q_a_proj"],
                ColumnParallelLinear(
                    config.hidden_size,
                    config.q_lora_rank,
                    rngs=rngs,
                    use_bias=config.attention_bias,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    kernel_init=jax.nn.initializers.normal(config.initializer_range),
                    precision=precision,
                ),
            )
            setattr(
                self,
                self.projection_mapping["mla_q_a_layernorm"],
                RMSNorm(
                    config.q_lora_rank,
                    eps=self._mla_norm_eps(config),
                    rngs=rngs,
                    dtype=dtype,
                    param_dtype=param_dtype,
                ),
            )
            setattr(
                self,
                self.projection_mapping["mla_q_b_proj"],
                ColumnParallelLinear(
                    config.q_lora_rank,
                    config.num_attention_heads * self.q_head_dim,
                    rngs=rngs,
                    use_bias=False,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    kernel_init=jax.nn.initializers.normal(config.initializer_range),
                    precision=precision,
                ),
            )

        setattr(
            self,
            self.projection_mapping["mla_kv_a_proj_with_mqa"],
            ColumnParallelLinear(
                config.hidden_size,
                config.kv_lora_rank + config.qk_rope_head_dim,
                rngs=rngs,
                use_bias=config.attention_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
                precision=precision,
            ),
        )
        setattr(
            self,
            self.projection_mapping["mla_kv_a_layernorm"],
            RMSNorm(
                config.kv_lora_rank,
                eps=self._mla_norm_eps(config),
                rngs=rngs,
                dtype=dtype,
                param_dtype=param_dtype,
            ),
        )
        setattr(
            self,
            self.projection_mapping["mla_kv_b_proj"],
            ColumnParallelLinear(
                config.kv_lora_rank,
                config.num_attention_heads * (config.qk_nope_head_dim + config.v_head_dim),
                rngs=rngs,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
                precision=precision,
            ),
        )
        setattr(
            self,
            self.projection_mapping["output_projection"],
            RowParallelLinear(
                config.num_attention_heads * self.v_head_dim,
                config.hidden_size,
                rngs=rngs,
                use_bias=config.attention_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
                precision=precision,
            ),
        )

        self.attention_performer = self._create_attention_performer(config, rngs)

    @property
    def reform_param(self) -> dict[str, dict[str, object]]:
        """Derive fused-QKV checkpoint reform rules from the projection layout."""
        qkv_attr = self._projection_attr("query_key_value_projection")
        qkv_proj = getattr(self, qkv_attr, None)
        if qkv_proj is None or getattr(qkv_proj, "layout", None) is None:
            return {}
        include_bias = any(bool(getattr(self.config, attr, False)) for attr in ("attention_bias", "qkv_bias", "bias"))
        return qkv_proj.build_reform_param(qkv_attr, config=self.config, include_bias=include_bias)

    def _create_o_proj(
        self,
        config: Cfg,
        dtype: DTypeLike,
        param_dtype: DTypeLike,
        precision: jax.lax.Precision,
        rngs: PRNGKeyArray,
    ) -> RowParallelLinear:
        """Create output projection layer.

        Creates a row-parallel linear layer for projecting attention output
        back to the hidden dimension.

        Args:
            config: Model configuration containing hidden_size.
            dtype: Data type for computation.
            param_dtype: Data type for parameters.
            precision: JAX precision setting for matrix operations.
            rngs: Random number generators for parameter initialization.

        Returns:
            RowParallelLinear layer mapping num_heads * head_dim to hidden_size.

        Note:
            Row-parallel is used for the output projection as it follows
            column-parallel attention computation, enabling efficient all-reduce.
        """
        return RowParallelLinear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=getattr(config, "attention_bias", False),
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(getattr(config, "initializer_range", 0.02)),
            precision=precision,
        )

    def _create_fused_qkv_proj(
        self,
        config: Cfg,
        dtype: DTypeLike,
        param_dtype: DTypeLike,
        precision: jax.lax.Precision,
        rngs: PRNGKeyArray,
    ) -> ColumnParallelLinear:
        """Build the single fused ``[Q | K | V]`` projection (Phi-3 / DBRX / MPT).

        Returns a column-parallel linear of width
        ``(num_heads + 2 * num_kv_heads) * head_dim`` so that one matmul
        produces all three streams concatenated along the feature axis;
        the caller (``forward_*``) is responsible for splitting the result
        with the correct head counts (the K and V slices have
        ``num_key_value_heads * head_dim`` features when GQA is in play).
        Tensor-parallelism is preserved because the fused width still
        partitions cleanly along the head axis.

        Args:
            config: Owning model config; ``hidden_size`` and the
                ``attention_bias`` / ``initializer_range`` flags are read.
            dtype: Compute dtype for the fused linear.
            param_dtype: Storage dtype for the fused weight.
            precision: JAX matmul precision flag.
            rngs: SpecTrax RNGs supplying the parameter initializer key.

        Returns:
            A :class:`ColumnParallelLinear` mapping
            ``hidden_size -> (num_heads + 2*num_kv_heads) * head_dim``.
        """
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        return build_fused_qkv_projection(
            config=config,
            q_size=q_size,
            kv_size=kv_size,
            rngs=rngs,
            use_bias=bool(getattr(config, "attention_bias", False)),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            target_prefix=self._projection_attr("query_key_value_projection"),
            query_prefix=self.projection_mapping["query_projection"],
            key_prefix=self.projection_mapping["key_projection"],
            value_prefix=self.projection_mapping["value_projection"],
        )

    def _project_qkv(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
    ) -> tuple[Array, Array, Array]:
        """Run the fused QKV projection and split the output into Q, K, V.

        Splitting is layout-aware:

        * If the fused projection carries a :class:`FusedColumnLayout`
          (the common case for dense attention) the layout's TP-aware
          split is used so each rank sees correctly-sized slices under
          tensor parallelism.
        * Otherwise, when ``fused_qkv_layout == "gqa_grouped"``, the
          fused tensor is reshaped to expose the GQA group axis and the
          Q / K / V slices are sliced from it.
        * As a last resort the tensor is split contiguously at
          ``[q_size, q_size + kv_size]`` boundaries.

        Args:
            hidden_states: Residual stream of shape
                ``[batch, seq_len, hidden_dim]``.

        Returns:
            Tuple ``(query_states, key_states, value_states)`` each of
            shape ``[batch, seq_len, *_features]``; downstream code is
            responsible for the head reshape.
        """
        qkv = checkpoint_name(self.query_key_value_projection(hidden_states), "attn_qkv")
        qkv_layout = getattr(self.query_key_value_projection, "layout", None)
        if qkv_layout is not None:
            parts = qkv_layout.split(qkv, config=self.config)
            return cast(tuple[Array, Array, Array], parts)
        if self.fused_qkv_layout == "gqa_grouped":
            qkv_states = jnp.reshape(
                qkv,
                (*qkv.shape[:-1], self.num_key_value_heads, self.num_key_value_groups + 2, self.head_dim),
            )
            query_states = jnp.reshape(
                qkv_states[..., : self.num_key_value_groups, :],
                (*qkv.shape[:-1], self.num_heads, self.head_dim),
            )
            key_states = qkv_states[..., -2, :]
            value_states = qkv_states[..., -1, :]
            return query_states, key_states, value_states
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        return tuple(jnp.split(qkv, (q_size, q_size + kv_size), axis=-1))

    def _create_rotary(self, config: Cfg, dtype: DTypeLike):
        """Build the rotary position embedding module for this layer.

        Default builds a full-head-dim RoPE via
        :meth:`EasyDeLBaseConfig.get_basic_rope` using ``config.rope_theta``
        (default ``10000.0``). Override for partial-rotary (e.g.
        ``rotary_dim < head_dim`` for Phi), Llama3-style scaling,
        Linear/Dynamic-NTK, YaRN, etc.

        Args:
            config: Owning model config providing ``rope_theta`` / scaling
                hyperparameters.
            dtype: Compute dtype for the RoPE module.

        Returns:
            Rotary embedding module compatible with :meth:`_apply_rotary`.
        """
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=getattr(config, "rope_theta", 10000.0),
        )

    def _apply_rotary(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        position_ids: Int[Array, "batch_size seq_len"],
        frequencies: Float[Array, "max_seq_len head_dim"] | None = None,
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ]:
        """Apply rotary position embeddings to query and key tensors.

        Uses the rotary embedding module to encode positional information
        into the query and key representations.

        Args:
            query_states: Query tensor [batch_size, seq_len, num_heads, head_dim].
            key_states: Key tensor [batch_size, seq_len, num_kv_heads, head_dim].
            position_ids: Position indices [batch_size, seq_len].
            frequencies: Optional precomputed frequencies. If None, uses
                the rotary module's internal frequency computation.

        Returns:
            Tuple of (rotated_query, rotated_key) with positional information
            encoded via rotation.

        Note:
            If self.rotary is None (e.g., for ALiBi attention), returns the
            input tensors unchanged.
        """
        rotary = getattr(self, "rotary", None)
        if rotary is None:
            return query_states, key_states
        q_rotated: Float[Array, "batch_size seq_len num_heads head_dim"]
        k_rotated: Float[Array, "batch_size seq_len num_kv_heads head_dim"]
        q_rotated, k_rotated = rotary(
            query=query_states,
            key=key_states,
            positions=position_ids,
            frequencies=frequencies,
        )
        return q_rotated, k_rotated

    def _create_alibi_slopes(self, config: Cfg) -> None:
        """Build the per-head ALiBi slopes ``m_i = 2^(-8(i+1)/n)``.

        Implements the geometric slope schedule from the ALiBi paper
        (Press et al., 2022): each head ``i`` (1-indexed in the formula)
        receives a fixed multiplicative slope that is applied to the
        relative-position matrix to produce a head-specific positional
        bias. The schedule places head 1 at ``2^(-8/n)`` (slowest decay,
        global view) and head ``n`` at ``2^(-8)`` (fastest decay, local
        view) so that different heads attend to different distance scales
        for free.

        Subclasses can override this method (for example, Falcon-180B
        uses a non-power-of-two head count and falls back to a slightly
        different schedule).

        Args:
            config: Owning model config (currently unused — present for
                signature parity with subclass overrides).
        """
        n: int = self.num_heads
        slopes = jnp.array([2 ** (-8 * (i + 1) / n) for i in range(n)])
        self.alibi_slopes = slopes

    def _get_alibi_slopes(self) -> Array:
        """Return 1-D per-head float32 ALiBi slopes for native slope-aware kernels.

        Subclasses whose native paged kernel slopes differ from the fallback
        ``self.alibi_slopes`` (for example, Falcon folds ``1 / sqrt(head_dim)``
        and bf16 slope rounding into its HF bias) override this hook.
        """
        return jnp.asarray(self.alibi_slopes, dtype=jnp.float32)

    def _resolve_alibi_positions(
        self,
        *,
        batch_size: int,
        q_len: int,
        kv_len: int,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
    ) -> tuple[Int[Array, "batch q_len"], Int[Array, "batch kv_len"]]:
        """Resolve packed-aware query and key positions for ALiBi without mutating ``mask_info``.

        When ``mask_info`` carries packed segments (non-padding-only segment IDs),
        prefers explicit ``mask_info.q_positions`` / ``mask_info.kv_positions`` and
        otherwise computes 0-based per-segment positions via
        :func:`_segment_local_positions` in O(L) without mutating ``mask_info``.
        """
        raw_q_pos = getattr(mask_info, "q_positions", None) if mask_info is not None else None
        raw_kv_pos = getattr(mask_info, "kv_positions", None) if mask_info is not None else None
        packed = _has_packed_segments(mask_info)

        if raw_kv_pos is not None and raw_kv_pos.shape[-1] >= kv_len:
            kv_pos = jnp.broadcast_to(jnp.asarray(raw_kv_pos, dtype=jnp.int32)[:, :kv_len], (batch_size, kv_len))
        elif packed:
            kv_seg = getattr(mask_info, "_kv_segment_ids", None)
            if kv_seg is None:
                kv_seg = getattr(mask_info, "_q_segment_ids", None)
            kv_pos = jnp.broadcast_to(_segment_local_positions(kv_seg)[:, :kv_len], (batch_size, kv_len))
        else:
            kv_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (batch_size, kv_len))

        if raw_q_pos is not None and raw_q_pos.shape[-1] >= q_len:
            q_pos = jnp.broadcast_to(jnp.asarray(raw_q_pos, dtype=jnp.int32)[:, :q_len], (batch_size, q_len))
        elif packed:
            q_seg = getattr(mask_info, "_q_segment_ids", None)
            if q_seg is None:
                q_seg = getattr(mask_info, "_kv_segment_ids", None)
            q_pos = jnp.broadcast_to(_segment_local_positions(q_seg)[:, :q_len], (batch_size, q_len))
        elif position_ids is not None and position_ids.shape[-1] == q_len:
            q_pos = jnp.broadcast_to(jnp.asarray(position_ids, dtype=jnp.int32), (batch_size, q_len))
        elif q_len <= kv_len:
            q_pos = jnp.broadcast_to(
                jnp.arange(kv_len - q_len, kv_len, dtype=jnp.int32)[None, :],
                (batch_size, q_len),
            )
        else:
            q_pos = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (batch_size, q_len))

        return q_pos, kv_pos

    def _compute_alibi_bias(
        self,
        sequence_length: int,
        *,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        mask_info: MaskInfo | None = None,
        per_key: bool = False,
    ) -> Array:
        """Build the ALiBi additive bias tensor from :attr:`alibi_slopes`.

        When ``per_key=True``, returns an O(B * H * K) per-key bias
        ``m_h * kv_pos`` of shape ``[batch_or_1, num_heads, 1, kv_len]``
        (shift-equivalent to ``m_h * (kv_pos - q_pos)`` under standard softmax).
        Otherwise materializes ``m_h * (kv_pos - q_pos)`` using packed-aware
        positions when ``q_positions``/``kv_positions`` or packed ``mask_info``
        are supplied, or ``[num_heads, seq_len, seq_len]`` for single-argument
        callers.

        Args:
            sequence_length: Key/value sequence length ``K``.
            q_positions: Optional query positions ``[batch, q_len]``.
            kv_positions: Optional key positions ``[batch, kv_len]``.
            mask_info: Optional :class:`MaskInfo` used for packed segment-local
                positions when explicit positions are absent.
            per_key: If ``True``, return ``[batch_or_1, num_heads, 1, kv_len]``
                without materializing an ``O(Q * K)`` bias matrix.

        Returns:
            ALiBi bias array broadcastable to ``[batch, num_heads, q_len, kv_len]``.
        """
        slopes = self.alibi_slopes
        if kv_positions is None and _has_packed_segments(mask_info):
            kv_seg = getattr(mask_info, "_kv_segment_ids", None)
            if kv_seg is None:
                kv_seg = getattr(mask_info, "_q_segment_ids", None)
            kv_positions = _segment_local_positions(kv_seg)[:, :sequence_length]
        if q_positions is None and _has_packed_segments(mask_info):
            q_seg = getattr(mask_info, "_q_segment_ids", None)
            if q_seg is None:
                q_seg = getattr(mask_info, "_kv_segment_ids", None)
            q_positions = _segment_local_positions(q_seg)[:, :sequence_length]

        if per_key:
            if kv_positions is None:
                kv_pos = jnp.arange(sequence_length, dtype=jnp.int32)[None, None, None, :]
            else:
                kv_pos = jnp.asarray(kv_positions, dtype=jnp.int32)[:, None, None, :sequence_length]
            return kv_pos * slopes[None, :, None, None]

        if q_positions is None and kv_positions is None:
            positions = jnp.arange(sequence_length, dtype=jnp.int32)
            relative_positions: Int[Array, "seq_len seq_len"] = positions[None, :] - positions[:, None]
            return relative_positions[None, :, :] * slopes[:, None, None]

        if kv_positions is None:
            kv_positions = jnp.arange(sequence_length, dtype=jnp.int32)[None, :]
        else:
            kv_positions = jnp.asarray(kv_positions, dtype=jnp.int32)[:, :sequence_length]
        if q_positions is None:
            q_positions = kv_positions
        else:
            q_positions = jnp.asarray(q_positions, dtype=jnp.int32)
        relative_positions = kv_positions[:, None, :] - q_positions[:, :, None]
        return relative_positions[:, None, :, :] * slopes[None, :, None, None]

    def _fit_alibi_bias(
        self,
        alibi_bias: Array,
        batch_size: int,
        q_len: int,
        kv_len: int,
        *,
        broadcast_q: bool = True,
    ) -> Array:
        """Shape an ALiBi bias to ``[batch, heads, q_len_or_1, kv_len]``.

        Accepts ``[heads, K]`` (per-key), ``[heads, Q, K]`` (square) or
        ``[batch|1, heads, Q|1, K]`` biases. Keys are aligned to the end of the
        window (the newest ``kv_len`` columns; missing columns are zero-padded on
        the right, where the mask hides them), and queries to the last ``q_len``
        rows. When ``broadcast_q=False`` and the input already has a singleton
        query axis (``shape[-2] == 1``), preserves ``shape[-2] == 1`` to avoid
        materializing ``[batch, heads, q_len, kv_len]``.
        """
        alibi_bias = jnp.asarray(alibi_bias, dtype=self.dtype)
        if alibi_bias.ndim == 3:
            alibi_bias = alibi_bias[None, ...]
        elif alibi_bias.ndim == 2:
            alibi_bias = alibi_bias[None, :, None, :]
        if alibi_bias.shape[-1] > kv_len:
            alibi_bias = alibi_bias[..., alibi_bias.shape[-1] - kv_len :]
        elif alibi_bias.shape[-1] < kv_len:
            pad = [(0, 0)] * (alibi_bias.ndim - 1) + [(0, kv_len - alibi_bias.shape[-1])]
            alibi_bias = jnp.pad(alibi_bias, pad)
        if alibi_bias.shape[-2] > q_len:
            alibi_bias = alibi_bias[..., alibi_bias.shape[-2] - q_len :, :]
        target_q = q_len if (broadcast_q or alibi_bias.shape[-2] != 1) else 1
        return jnp.broadcast_to(alibi_bias, (batch_size, alibi_bias.shape[1], target_q, kv_len))

    def _create_attention_performer(self, config: Cfg, rngs: spx.Rngs) -> FlexibleAttentionModule:
        """Build the :class:`FlexibleAttentionModule` that runs the kernel.

        Resolves per-layer attention routing:

        * For ``attention_type == "mla"`` and when the config defines a
          non-``"auto"`` ``mla_attn_mechanism``, the performer is created
          with that explicit mechanism, enabling mixed MLA / non-MLA
          stacks (e.g. dense layers run flash attention while MLA layers
          run a paged kernel).
        * MLA performers are always built from a shallow copy of the config.
          ``mla_attn_dtype`` / ``mla_attn_softmax_dtype`` (when set) are
          applied to the copy, and the performer's own dtype resolution
          (``attn_mechanism="auto"``) stays off the shared config.

        Override to customize attention dropout or softmax scale (e.g.
        muP / DeepSeek mscale).

        Args:
            config: Owning model config.
            rngs: SpecTrax RNGs passed to the performer constructor.

        Returns:
            :class:`FlexibleAttentionModule` bound to the resolved
            performer config and mechanism.
        """
        attn_mechanism = None
        performer_config = config
        if self.attention_type == "mla":
            mla_mech = config.mla_attn_mechanism
            if mla_mech is not None:
                mla_mech_val = getattr(mla_mech, "value", mla_mech)
                if str(mla_mech_val).lower() != "auto":
                    attn_mechanism = mla_mech
            # The performer resolves dtypes on its config in place; a copy keeps that, and the MLA overrides below,
            # out of the model-wide config. ``None`` overrides follow ``attn_dtype`` / ``attn_softmax_dtype``.
            performer_config = copy.copy(config)
            mla_attn_dtype = getattr(config, "mla_attn_dtype", None)
            mla_attn_softmax_dtype = getattr(config, "mla_attn_softmax_dtype", None)
            if mla_attn_dtype is not None:
                performer_config.attn_dtype = mla_attn_dtype
            if mla_attn_softmax_dtype is not None:
                performer_config.attn_softmax_dtype = mla_attn_softmax_dtype
        # MLA sets ``head_dim`` to the value width (0 is legal for NoPE models), so only MLA's own scale applies there.
        softmax_scale = self._mla_softmax_scale(config) if self.attention_type == "mla" else self.head_dim**-0.5
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=performer_config,
            softmax_scale=float(softmax_scale),
            dropout_prob=float(getattr(config, "attention_dropout", 0.0) or 0.0),
            attn_mechanism=attn_mechanism,
        )

    def _mla_norm_eps(self, config: Cfg) -> float:
        """Epsilon of the MLA ``q_a_layernorm`` / ``kv_a_layernorm`` built by :meth:`_build_mla_projections`.

        Defaults to ``config.rms_norm_eps``; families whose reference builds these norms with another epsilon
        override it.
        """
        return config.rms_norm_eps

    def _mla_softmax_scale(self, config: Cfg) -> float:
        """MLA score scale: the full ``qk_nope + qk_rope`` query width, with YaRN ``mscale**2``.

        MLA sets ``head_dim`` to the value width for output merging, so the
        generic ``head_dim**-0.5`` would scale scores by the wrong width.
        """
        q_head_dim = getattr(self, "q_head_dim", None) or (config.qk_nope_head_dim + config.qk_rope_head_dim)
        scale = q_head_dim**-0.5
        rope_scaling = getattr(config, "rope_scaling", None)
        if isinstance(rope_scaling, dict) and rope_scaling.get("mscale_all_dim"):
            mscale = yarn_get_mscale(rope_scaling["factor"], rope_scaling["mscale_all_dim"])
            scale = scale * mscale * mscale
        return scale

    def _create_q_norm(self, config: Cfg, dtype: DTypeLike, param_dtype: DTypeLike, rngs: spx.Rngs) -> RMSNorm:
        """Build the per-head query RMSNorm (Gemma3, Olmoe-style QK norm).

        Override to swap RMSNorm for LayerNorm, change the epsilon, or
        change the normalised feature axis.

        Args:
            config: Owning model config; ``rms_norm_eps`` is consulted
                (defaulting to ``1e-6``).
            dtype: Compute dtype for the norm.
            param_dtype: Storage dtype for the norm scale.
            rngs: SpecTrax RNGs supplying the parameter initializer key.

        Returns:
            :class:`RMSNorm` normalising the last axis of size ``head_dim``.
        """
        return RMSNorm(
            self.head_dim,
            eps=getattr(config, "rms_norm_eps", 1e-6),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _create_k_norm(self, config: Cfg, dtype: DTypeLike, param_dtype: DTypeLike, rngs: spx.Rngs) -> RMSNorm:
        """Build the per-head key RMSNorm (QK-norm models).

        Override for custom K normalization (LayerNorm vs RMSNorm, custom eps).

        Args:
            config: Owning model config; ``rms_norm_eps`` is consulted.
            dtype: Compute dtype for the norm.
            param_dtype: Storage dtype for the norm scale.
            rngs: SpecTrax RNGs supplying the parameter initializer key.

        Returns:
            :class:`RMSNorm` normalising the last axis of size ``head_dim``.
        """
        return RMSNorm(
            self.head_dim,
            eps=getattr(config, "rms_norm_eps", 1e-6),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    @property
    def query_projection(self) -> ColumnParallelLinear:
        """Get query projection layer.

        Returns:
            The query projection layer, accessed via projection_mapping
            to support custom attribute names.
        """
        return getattr(self, self.projection_mapping["query_projection"])

    @property
    def key_projection(self) -> ColumnParallelLinear:
        """Get key projection layer.

        Returns:
            The key projection layer, accessed via projection_mapping
            to support custom attribute names.
        """
        return getattr(self, self.projection_mapping["key_projection"])

    @property
    def value_projection(self) -> ColumnParallelLinear:
        """Get value projection layer.

        Returns:
            The value projection layer, accessed via projection_mapping
            to support custom attribute names.
        """
        return getattr(self, self.projection_mapping["value_projection"])

    @property
    def output_projection(self) -> RowParallelLinear:
        """Get output projection layer.

        Returns:
            The output projection layer that maps attention output
            back to hidden dimension.
        """
        return getattr(self, self.projection_mapping["output_projection"])

    @property
    def query_key_value_projection(self) -> ColumnParallelLinear:
        """Get fused QKV projection layer.

        Returns:
            The fused query-key-value projection layer.
        """
        return getattr(self, self._projection_attr("query_key_value_projection"))

    @property
    def query_normalization(self) -> RMSNorm:
        """Get query normalization layer.

        Returns:
            The RMSNorm layer for normalizing query representations.

        Raises:
            AttributeError: If use_qk_norm was False during initialization.
        """
        return getattr(self, self.norms_mapping["query_normalization"])

    @property
    def key_normalization(self) -> RMSNorm:
        """Get key normalization layer.

        Returns:
            The RMSNorm layer for normalizing key representations.

        Raises:
            AttributeError: If use_qk_norm was False during initialization.
        """
        return getattr(self, self.norms_mapping["key_normalization"])

    @property
    def value_normalization(self) -> RMSNorm:
        """Get value normalization layer.

        Returns:
            The RMSNorm layer for normalizing value representations.

        Raises:
            AttributeError: If value normalization was not configured.
        """
        return getattr(self, self.norms_mapping["value_normalization"])

    @property
    def output_normalization(self) -> RMSNorm:
        """Get output normalization layer.

        Returns:
            The RMSNorm layer for normalizing output representations.

        Raises:
            AttributeError: If output normalization was not configured.
        """
        return getattr(self, self.norms_mapping["output_normalization"])

    @property
    def mla_q_proj(self) -> ColumnParallelLinear:
        """Get MLA query projection (non-LoRA variant).

        Returns:
            Direct query projection used when use_mla_lora=False.

        Raises:
            AttributeError: If MLA projections were not configured.
        """
        return getattr(self, self.projection_mapping["mla_q_proj"])

    @property
    def mla_q_a_proj(self) -> ColumnParallelLinear:
        """Get MLA query A projection (LoRA down-projection).

        Returns:
            First projection in the LoRA-style query compression
            (hidden_size -> lora_rank).

        Raises:
            AttributeError: If use_mla_lora was False during initialization.
        """
        return getattr(self, self.projection_mapping["mla_q_a_proj"])

    @property
    def mla_q_a_layernorm(self) -> RMSNorm:
        """Get MLA query A layer normalization.

        Returns:
            Normalization layer applied after q_a_proj and before q_b_proj.

        Raises:
            AttributeError: If use_mla_lora was False during initialization.
        """
        return getattr(self, self.projection_mapping["mla_q_a_layernorm"])

    @property
    def mla_q_b_proj(self) -> ColumnParallelLinear:
        """Get MLA query B projection (LoRA up-projection).

        Returns:
            Second projection in the LoRA-style query compression
            (lora_rank -> num_heads * q_head_dim).

        Raises:
            AttributeError: If use_mla_lora was False during initialization.
        """
        return getattr(self, self.projection_mapping["mla_q_b_proj"])

    @property
    def mla_kv_a_proj_with_mqa(self) -> ColumnParallelLinear:
        """Get MLA KV A projection with multi-query attention.

        Returns:
            Compressed KV projection that outputs both latent KV
            and positional key component (kv_lora_rank + qk_rope_head_dim).

        Raises:
            AttributeError: If MLA projections were not configured.
        """
        return getattr(self, self.projection_mapping["mla_kv_a_proj_with_mqa"])

    @property
    def mla_kv_a_layernorm(self) -> RMSNorm:
        """Get MLA KV A layer normalization.

        Returns:
            Normalization layer applied to compressed KV before kv_b_proj.

        Raises:
            AttributeError: If MLA projections were not configured.
        """
        return getattr(self, self.projection_mapping["mla_kv_a_layernorm"])

    @property
    def mla_kv_b_proj(self) -> ColumnParallelLinear:
        """Get MLA KV B projection.

        Returns:
            Decompression projection for KV (kv_lora_rank ->
            num_heads * (qk_nope_head_dim + v_head_dim)).

        Raises:
            AttributeError: If MLA projections were not configured.
        """
        return getattr(self, self.projection_mapping["mla_kv_b_proj"])

    def _preprocess_qkv(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads_times_head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads_times_head_dim"],
        value_states: Float[Array, "batch_size seq_len num_kv_heads_times_head_dim"],
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads_times_head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads_times_head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads_times_head_dim"],
    ]:
        """Pre-process Q/K/V after projection before reshape/RoPE/sharding.

        **KEY METHOD**: Override this to apply Q/K normalization or other transformations.
        By default, applies Q/K norm if configured, otherwise returns unchanged.

        Pattern for Q/K normalization:
            >>> def _preprocess_qkv(self, q, k, v):
            ...     if hasattr(self, 'q_norm'):
            ...         q = self.q_norm(q)
            ...         k = self.k_norm(k)
            ...     return q, k, v

        Args:
            query_states: Query tensor [batch_size, seq_len, num_heads * head_dim]
            key_states: Key tensor [batch_size, seq_len, num_kv_heads * head_dim]
            value_states: Value tensor [batch_size, seq_len, num_kv_heads * head_dim]

        Returns:
            Tuple of (processed_query, processed_key, processed_value)
        """
        return query_states, key_states, value_states

    def _postprocess_qkv(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ]:
        """Post-process Q/K/V after projection and reshape, before RoPE/sharding.

        **KEY METHOD**: Override this to apply Q/K normalization or other transformations.
        By default, applies Q/K norm if configured, otherwise returns unchanged.

        Pattern for Q/K normalization:
            >>> def _postprocess_qkv(self, q, k, v):
            ...     if hasattr(self, 'q_norm'):
            ...         q = self.q_norm(q)
            ...         k = self.k_norm(k)
            ...     return q, k, v

        Args:
            query_states: Query tensor [batch_size, seq_len, num_heads, head_dim]
            key_states: Key tensor [batch_size, seq_len, num_kv_heads, head_dim]
            value_states: Value tensor [batch_size, seq_len, num_kv_heads, head_dim]

        Returns:
            Tuple of (processed_query, processed_key, processed_value)
        """
        return query_states, key_states, value_states

    def _merge_heads(
        self, hidden_states: Float[Array, "batch_size seq_len num_heads head_dim"]
    ) -> Float[Array, "batch_size seq_len hidden_dim"]:
        """Merge attention heads back to hidden dimension.

        Args:
            hidden_states: Attention output tensor [batch_size, seq_len, num_heads, head_dim]

        Returns:
            Merged tensor [batch_size, seq_len, hidden_dim] where hidden_dim = num_heads * head_dim
        """
        batch_size: int = hidden_states.shape[0]
        seq_len: int = hidden_states.shape[1]
        merged = hidden_states.reshape(batch_size, seq_len, self.num_heads * self.head_dim)
        return merged

    def _run_attention_with_shared_kv(
        self,
        *,
        query_states: Float[Array, "batch seq_len num_heads head_dim"],
        key_states: Float[Array, "batch kvseq_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch kvseq_len num_kv_heads vhead_dim"],
        mask_info: MaskInfo | None,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView
        | RaggedPagesCacheView
        | UnifiedAttentionCacheView
        | ParallelHybridCacheView
        | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        causal: bool | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        respect_baked_mask: bool = True,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> tuple[
        Float[Array, "batch seq_len num_heads vhead_dim"],
        Float[Array, "..."] | None,
        TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | ParallelHybridCacheView | None,
        tuple | None,
    ]:
        """Run KV-cache concatenation plus standard or dual-stream shared-KV attention.

        Shared by :meth:`forward_standard` and custom attention subclasses (such as
        ``Qwen3NextFullAttention``) so GLM-5.4 hybrid sliding-window looping works
        identically across cacheless training, ``TransformerCache``/``HybridCache``,
        and eSurge ``RaggedPagesCache``.

        When ``shared_global_kv`` is ``None`` and ``return_shared_kv`` is ``False``,
        this executes the exact standard single-stream ``attention_performer.forward``
        path with zero overhead.
        """
        effective_causal = self.causal if causal is None else causal
        base_sw = self.sliding_window if sliding_window is None else sliding_window
        effective_sliding_window = (
            int(self.config.loop_kv_sliding_window)
            if (shared_global_kv is not None and cache_view is not None)
            else base_sw
        )

        causal_for_kernel = effective_causal
        if respect_baked_mask and mask_info is not None and getattr(mask_info, "_causal_baked", False):
            causal_for_kernel = False

        (
            key_states,
            value_states,
            mask_info,
            init_attention_bias,
            cache_view,
            cache_metadata,
        ) = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
            sliding_window=effective_sliding_window,
            causal=effective_causal,
        )

        is_ragged_pages = isinstance(cache_view, RaggedPagesCacheView) or (
            isinstance(cache_view, ParallelHybridCacheView) and isinstance(cache_view.transformer, RaggedPagesCacheView)
        )
        is_unified_pages = isinstance(cache_view, UnifiedAttentionCacheView) or (
            isinstance(cache_view, ParallelHybridCacheView)
            and isinstance(cache_view.transformer, UnifiedAttentionCacheView)
        )

        captured_kv = None
        if return_shared_kv and not is_ragged_pages:
            cache_end_pos = getattr(cache_view, "indexes", None) if cache_view is not None else None
            captured_kv = (key_states, value_states, mask_info, cache_end_pos)

        softmax_aux = self._softmax_aux()
        softmax_scale = float(getattr(self.attention_performer, "softmax_scale", self.head_dim**-0.5))
        logits_soft_cap = getattr(self.attention_performer, "logits_soft_cap", None)

        if shared_global_kv is not None:
            if logits_soft_cap:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' does not support logits_soft_cap; "
                    "use loop_kv_cache_mode='separate'."
                )
            if is_unified_pages:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' supports RaggedPagesCacheView, "
                    "TransformerCacheView / HybridCache, and cacheless training; "
                    "UnifiedAttentionCacheView is not yet supported."
                )
            if is_ragged_pages:
                global_cache_view, global_cache_metadata = shared_global_kv
                dual_stream_rpa = OperationRegistry.create(
                    "dual_stream_ragged_page_attention",
                    self.attention_performer.metadata,
                )
                attentions = dual_stream_rpa(
                    query=query_states,
                    key=key_states,
                    value=value_states,
                    global_cache_view=global_cache_view,
                    local_cache_view=cache_view,
                    global_cache_metadata=global_cache_metadata,
                    local_cache_metadata=cache_metadata,
                    softmax_scale=softmax_scale,
                    sliding_window=int(self.config.loop_kv_sliding_window),
                    overlap=bool(self.config.loop_kv_overlap),
                    softmax_aux=softmax_aux,
                )
                if attentions.cache_view is not None:
                    cache_view = attentions.cache_view
                attn_output = attentions.attention_outputs
                attn_weights_out = None
            else:
                if softmax_aux is not None:
                    raise NotImplementedError(
                        "loop_kv_cache_mode='hybrid_sliding_window' with non-paged attention sinks (softmax_aux) "
                        "is not yet supported; use loop_kv_cache_mode='separate'."
                    )
                k_global, v_global, global_mask_info, global_end_pos = shared_global_kv
                dual_stream_attn = OperationRegistry.create(
                    "dual_stream_attention",
                    self.attention_performer.metadata,
                )
                attn_output = dual_stream_attn(
                    query=query_states,
                    k_global=k_global,
                    v_global=v_global,
                    k_local=key_states,
                    v_local=value_states,
                    global_mask_info=global_mask_info,
                    local_mask_info=mask_info,
                    cache_end_pos=global_end_pos,
                    softmax_scale=softmax_scale,
                    sliding_window=int(self.config.loop_kv_sliding_window),
                    overlap=bool(self.config.loop_kv_overlap),
                ).attention_outputs
                attn_weights_out = None
            return attn_output, attn_weights_out, cache_view, captured_kv

        # A caller-baked mask may contain a different window. Concatenate must
        # intersect it with the configured window before redundant kernel-side
        # masking can be suppressed, using the final mask's baked-in flag.
        sliding_window_for_kernel = base_sw
        if respect_baked_mask and mask_info is not None and getattr(mask_info, "sliding_window_baked_in", False):
            sliding_window_for_kernel = None

        attentions: AttentionLayerOutput = self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            bias=None,
            cache_metadata=cache_metadata,
            cache_view=cache_view,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            causal=causal_for_kernel,
            sliding_window=sliding_window_for_kernel,
            softmax_aux=softmax_aux,
            output_attentions=output_attentions,
            precision=self.precision,
        )

        if attentions.cache_view is not None:
            cache_view = attentions.cache_view
        if return_shared_kv and is_ragged_pages:
            captured_kv = (cache_view, cache_metadata)

        attn_output = attentions.attention_outputs
        attn_weights_out = attentions.attention_weights if output_attentions else None
        return attn_output, attn_weights_out, cache_view, captured_kv

    def forward_standard(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Standard RoPE-based attention forward path (Llama / Mistral / Gemma / Qwen).

        The default path for almost every modern decoder model. Honours
        the ``_causal_baked`` and ``sliding_window_baked_in`` flags on
        ``mask_info`` so masks that the cache has already applied are not
        re-applied by the kernel.

        Flow:
            1. ``_project_qkv`` -> fused QKV matmul + layout-aware split.
            2. ``_preprocess_qkv`` hook (pre-reshape transformations).
            3. Reshape into ``[batch, seq, heads, dim]``.
            4. ``_postprocess_qkv`` hook (Q/K norm in QK-norm models).
            5. Apply Q/K/V sharding constraints.
            6. Apply RoPE via the rotary module.
            7. ``concatenate`` — KV cache write + mask preparation +
               optional sliding-window slicing.
            8. Run the attention performer (kernel-specific).
            9. Merge heads, output projection, hidden-state re-sharding,
               optional residual dropout.

        Args:
            hidden_states: Input residual stream
                ``[batch, seq_len, hidden_dim]``.
            mask_info: Mask container (mask, segment IDs, positions).
            position_ids: Per-token absolute positions ``[batch, seq_len]``
                used for RoPE.
            mode: Runtime mode (train / prefill / decode).
            cache_view: Optional KV cache view; mutated in place by the
                cache concat step in inference modes.
            cache_metadata: Optional companion cache metadata.
            output_attentions: When ``True`` instructs the kernel to
                materialize softmax weights.
            frequencies: Optional precomputed RoPE cos/sin cache.
            alibi: Accepted for signature parity with the other forward
                paths; unused by standard RoPE attention.

        Returns:
            :class:`AttentionLayerOutput` containing the attention output,
            optional attention weights, and the updated cache view.
        """
        batch_size: int = hidden_states.shape[0]
        sequence_length: int = hidden_states.shape[1]

        query_states, key_states, value_states = self._project_qkv(hidden_states)

        query_states, key_states, value_states = self._preprocess_qkv(query_states, key_states, value_states)

        query_states: Float[Array, "batch_size seq_len num_heads head_dim"] = query_states.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        )
        key_states: Float[Array, "batch_size kvseq_len num_kv_heads head_dim"] = key_states.reshape(
            batch_size,
            sequence_length,
            self.num_key_value_heads,
            self.head_dim,
        )
        value_states: Float[Array, "batch_size kvseq_len num_kv_heads vhead_dim"] = value_states.reshape(
            batch_size,
            sequence_length,
            self.num_key_value_heads,
            self.head_dim,
        )
        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)
        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, frequencies)

        attn_raw, attn_weights_out, cache_view, captured_kv = self._run_attention_with_shared_kv(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )

        attention_out = self._merge_heads(attn_raw)
        attn_output = self.shard_attention_prod(attention_out, pre_projection=True)
        attn_output = checkpoint_name(self.output_projection(attn_output), "attn_output")
        attn_output = self.shard_attention_prod(attn_output)

        if hasattr(self, "resid_dropout"):
            attn_output = self.resid_dropout(attn_output)

        layer_out = AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_weights_out,
            cache_view=cache_view,
        )
        if return_shared_kv:
            return layer_out, captured_kv
        return layer_out

    def _postprocess_mla_queries(
        self,
        q_nope: Float[Array, "batch heads seq_len nope_dim"],
        q_pe: Float[Array, "batch heads seq_len rope_dim"],
        position_ids: Int[Array, "batch seq_len"],
    ) -> tuple[Array, Array]:
        """Transform both MLA query components after RoPE and before weight absorption.

        Subclasses can apply position-dependent query temperatures here without
        duplicating either the standard or the weight-absorbed attention path.
        The default leaves both query components unchanged.

        Args:
            q_nope: Non-positional query components in compute dtype.
            q_pe: Rotary-transformed positional query components in compute dtype.
            position_ids: Query positions, including any cache offset.

        Returns:
            Transformed ``(q_nope, q_pe)`` with the input shapes and dtypes.
        """
        return q_nope, q_pe

    def forward_mla(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
    ) -> AttentionLayerOutput:
        """Multi-head Latent Attention forward path (DeepSeek V2/V3).

        Compresses queries via either a direct projection or a LoRA
        decomposition (``mla_q_a_proj`` -> ``mla_q_a_layernorm`` ->
        ``mla_q_b_proj``) and decomposes keys into a "no-position" (nope)
        and a positional (pe) component. Two cache paths are supported:

        * **Standard MLA path** — decompresses KV through ``mla_kv_b_proj``
          and runs attention with full-head Q/K/V tensors.
        * **Weight-absorbed ragged path** (when ``cache_view`` is an
          :class:`MLARaggedPagesCacheView`) — absorbs ``W_k`` into the
          query (``q_absorbed = q_nope @ W_k^T``), keeps the cache as
          compressed latents + positional keys, and applies ``W_v`` after
          attention. This is the inference-optimised path that exploits
          MLA's KV compression at runtime.

        Args:
            hidden_states: Residual stream ``[batch, seq_len, hidden_dim]``.
            mask_info: Mask information for attention.
            position_ids: Position indices used for RoPE on the positional
                query/key components.
            mode: Runtime mode (train / prefill / decode).
            cache_view: Optional KV cache view; an
                :class:`MLARaggedPagesCacheView` triggers the weight-absorbed
                path.
            cache_metadata: Optional cache metadata companion.
            output_attentions: Whether to return materialized attention
                weights (expensive for paged kernels).
            frequencies: Optional precomputed RoPE cos/sin cache.
            alibi: Accepted for signature parity with the other forward
                paths; unused by MLA.

        Returns:
            :class:`AttentionLayerOutput` containing the attention output,
            optional attention weights, and the updated cache view.
        """
        bsz, q_len, _ = hidden_states.shape

        if not self.use_mla_lora:
            q = checkpoint_name(self.mla_q_proj(hidden_states), name="attn_query")
        else:
            q = checkpoint_name(
                self.mla_q_b_proj(
                    self.mla_q_a_layernorm(checkpoint_name(self.mla_q_a_proj(hidden_states), name="attn_query_a"))
                ),
                name="attn_query",
            )

        # Reshape and transpose: [batch, heads, seq, dim]
        q = q.reshape(bsz, q_len, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)

        # Split query into nope (non-positional) and pe (positional) parts
        q_nope, q_pe = q[..., : self.qk_nope_head_dim], q[..., self.qk_nope_head_dim :]

        compressed_kv = self.mla_kv_a_proj_with_mqa(hidden_states)
        k_pe = compressed_kv[..., self.kv_lora_rank :]
        compressed_kv = compressed_kv[..., : self.kv_lora_rank]

        k_pe = k_pe.reshape(bsz, q_len, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)

        _use_mla_ragged = isinstance(cache_view, MLARaggedPagesCacheView)

        if not _use_mla_ragged:
            # Standard path: decompress KV through kv_b_proj
            kv = (
                self.mla_kv_b_proj(self.mla_kv_a_layernorm(compressed_kv))
                .reshape(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
                .transpose(0, 2, 1, 3)
            )
            k_nope = kv[..., : self.qk_nope_head_dim]
            value_states = kv[..., self.qk_nope_head_dim : self.qk_nope_head_dim + self.v_head_dim]
        else:
            # MLA ragged path: apply layernorm to compressed_kv but skip kv_b_proj.
            # Weight absorption: absorb W_k into query, apply W_v after attention.
            compressed_kv = self.mla_kv_a_layernorm(compressed_kv)
            # Placeholders for concatenate (not used by the MLA kernel path)
            k_nope = None
            value_states = None

        # RoPE on the positional components, in the MLA [batch, heads, seq, rope_dim] layout.
        if frequencies is not None:
            q_pe, k_pe = apply_mla_rope(
                q_pe, k_pe, frequencies, position_ids, interleave=bool(getattr(self.config, "rope_interleave", False))
            )

        q_nope, q_pe = self._postprocess_mla_queries(q_nope, q_pe, position_ids)

        causal_for_kernel = self.causal
        if mask_info is not None and getattr(mask_info, "_causal_baked", False):
            causal_for_kernel = False

        sliding_window_for_kernel = self.sliding_window
        if mask_info is not None and getattr(mask_info, "sliding_window_baked_in", False):
            sliding_window_for_kernel = None

        if _use_mla_ragged:
            # Weight absorption: split kv_b_proj weight into W_k and W_v
            # kv_b_weight: [kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim)]
            kv_b_weight = self.mla_kv_b_proj.weight.value
            kv_b_weight = kv_b_weight.reshape(self.kv_lora_rank, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            w_k = kv_b_weight[:, :, : self.qk_nope_head_dim]  # [kv_lora_rank, N, qk_nope_dim]
            w_v = kv_b_weight[:, :, self.qk_nope_head_dim :]  # [kv_lora_rank, N, v_head_dim]

            # Absorb W_k into query: q_absorbed = q_nope @ W_k^T
            # q_nope: [B, N, S, qk_nope_dim], w_k: [kv_lora_rank, N, qk_nope_dim]
            # q_absorbed: [B, N, S, kv_lora_rank]
            q_absorbed = jnp.einsum(
                "bnsd,and->bnsa",
                q_nope.astype(jnp.float32),
                w_k.astype(jnp.float32),
            ).astype(q_nope.dtype)

            # Flatten for kernel: [B, S, N, kv_lora_rank] -> [total_tokens, N, kv_lora_rank]
            mla_queries_nope = q_absorbed.transpose(0, 2, 1, 3)
            # q_pe: [B, N, S, rope_dim] -> [B, S, N, rope_dim]
            mla_queries_pe = q_pe.transpose(0, 2, 1, 3)
            # compressed_kv: [B, S, kv_lora_rank] (already normed)
            mla_keys_values = compressed_kv
            # k_pe: [B, 1, S, rope_dim] -> [B, S, rope_dim]
            mla_keys_pe = k_pe[:, 0, :, :]

            # Use correct softmax_scale based on original qk dimensions, not latent dims
            # Same scale as the dense path (includes any YaRN mscale**2).
            mla_softmax_scale = self.attention_performer.softmax_scale

            # Build dummy query/key/value for concatenate (cache update)
            # The MLA cache concatenate needs compressed_kv and k_pe
            # Build a combined key for cache: [B, S, 1, kv_lora_rank + rope_dim]
            key_for_cache = jnp.concatenate(
                [compressed_kv[:, :, None, :], k_pe.transpose(0, 2, 1, 3)],
                axis=-1,
            )  # [B, S, 1, kv_lora_rank + rope_dim]
            # Dummy query/value for concatenate signature
            query_for_concat = mla_queries_nope
            value_for_cache = key_for_cache  # MLA: value pages = key pages

            (
                _,
                _,
                mask_info,
                init_attention_bias,
                cache_view,
                cache_metadata,
            ) = self.concatenate(
                query=query_for_concat,
                key=key_for_cache,
                value=value_for_cache,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                mask_info=mask_info,
                causal=self.causal,
            )

            softmax_aux = self._softmax_aux()

            attentions = self.attention_performer.forward(
                query_states=query_for_concat,
                key_states=key_for_cache,
                value_states=value_for_cache,
                mode=mode,
                bias=None,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_aux=softmax_aux,
                queries_nope=mla_queries_nope,
                queries_pe=mla_queries_pe,
                keys_values=mla_keys_values,
                keys_pe=mla_keys_pe,
                softmax_scale=mla_softmax_scale,
                output_attentions=output_attentions,
            )

            # Native MLA kernels return [total_tokens, N, kv_lora_rank],
            # while the stochastic paged adapter preserves [B, S, N, kv_lora_rank].
            # Normalize both layouts before applying the absorbed V projection.
            attn_out = attentions.attention_outputs.reshape(bsz * q_len, self.num_heads, self.kv_lora_rank)
            # Project through W_v to get [total_tokens, N, v_head_dim].
            attn_out = jnp.einsum(
                "tna,anh->tnh",
                attn_out.astype(jnp.float32),
                w_v.astype(jnp.float32),
            ).astype(attn_out.dtype)

            # Reshape to [batch, seq, num_heads * v_head_dim] for output projection
            batch_size = hidden_states.shape[0]
            seq_len = hidden_states.shape[1]
            attn_output = attn_out.reshape(batch_size, seq_len, -1)
        else:
            # Recombine nope and pe parts for query
            query_states = jnp.zeros((bsz, self.num_heads, q_len, self.q_head_dim), q_pe.dtype)
            query_states = query_states.at[..., : self.qk_nope_head_dim].set(q_nope)
            query_states = query_states.at[..., self.qk_nope_head_dim :].set(q_pe)

            # Recombine nope and pe parts for key
            key_states = jnp.zeros((bsz, self.num_heads, q_len, self.q_head_dim), k_pe.dtype)
            key_states = key_states.at[..., : self.qk_nope_head_dim].set(k_nope)
            key_states = key_states.at[..., self.qk_nope_head_dim :].set(k_pe)

            # Transpose back to [batch, seq, heads, dim]
            query_states = query_states.transpose(0, 2, 1, 3)
            key_states = key_states.transpose(0, 2, 1, 3)
            value_states = value_states.transpose(0, 2, 1, 3)

            (
                key_states,
                value_states,
                mask_info,
                init_attention_bias,
                cache_view,
                cache_metadata,
            ) = self.concatenate(
                query=query_states,
                key=key_states,
                value=value_states,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                mask_info=mask_info,
                causal=self.causal,
            )

            softmax_aux = self._softmax_aux()

            attentions = self.attention_performer.forward(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mode=mode,
                bias=None,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_aux=softmax_aux,
                output_attentions=output_attentions,
            )

            attn_out = attentions.attention_outputs
            attn_output = self._merge_heads(attn_out)

        if attentions.cache_view is not None:
            cache_view = attentions.cache_view

        attn_output = self.shard_attention_prod(attn_output, pre_projection=True)
        attn_output = checkpoint_name(self.output_projection(attn_output), name="attn_output")
        attn_output = self.shard_attention_prod(attn_output)

        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )

    def _run_alibi_attention(
        self,
        *,
        query_states: Float[Array, "batch q_len num_heads head_dim"],
        key_states: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch q_len"] | None,
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None,
        init_attention_bias,
        causal_for_kernel: bool,
        sliding_window_for_kernel: int | tuple[int, int] | None,
        softmax_aux: Array | None,
        output_attentions: bool,
        alibi: Array | None,
        deterministic: bool | None = None,
        dropout_rng: PRNGKeyArray | None = None,
    ) -> AttentionOutput:
        """Dispatch ALiBi attention across native-slope, blockwise-tiled, and bias-capable ops.

        1. Native ``alibi_slopes`` ops (e.g. ``ragged_page_attention_v3``) receive
           ``alibi_slopes=self._get_alibi_slopes()`` with ``bias=None`` (O(H)).
        2. Non-bias dense ops (e.g. TPU ``blocksparse``) and long-context per-key
           ALiBi passes (``q_len * kv_len > 4096^2`` on non-vanilla ops) execute
           through :func:`_alibi_blockwise_attention` in O(block_q * block_k)
           memory without materializing ``[batch, heads, q_len, kv_len]``.
        3. Bias-capable ops (``vanilla``, ``sdpa``, ``flash_attn2``, ``ring``)
           receive packed-aware ALiBi bias, keeping ``shape[-2] == 1`` whenever
           the kernel supports broadcastable per-key bias.
        """
        batch_size, q_len = query_states.shape[:2]
        kv_len = key_states.shape[1]
        active_impl = (
            self.attention_performer.impl_decode
            if (
                mode == common_types.MODE_DECODE
                and cache_view is not None
                and self.attention_performer.impl_decode is not None
            )
            else self.attention_performer.impl
        )

        forward_kwargs: dict[str, object] = {}
        if deterministic is not None:
            forward_kwargs["deterministic"] = deterministic
        if dropout_rng is not None:
            forward_kwargs["dropout_rng"] = dropout_rng

        if _op_supports_alibi_slopes(active_impl) and alibi is None:
            return self.attention_performer.forward(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mode=mode,
                bias=None,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_aux=softmax_aux,
                output_attentions=output_attentions,
                alibi_slopes=self._get_alibi_slopes(),
                **forward_kwargs,
            )

        dropout_prob = float(getattr(self.attention_performer, "dropout_prob", 0.0) or 0.0)
        deterministic_eff = (not self.training) if deterministic is None else bool(deterministic)
        has_active_dropout = dropout_prob > 0.0 and not deterministic_eff
        supports_bias = _op_supports_bias(active_impl)
        is_vanilla = AttentionMechanisms.VANILLA.value in _impl_names(active_impl)
        is_prefix_fork = getattr(cache_view, "grouped_fork_attention", None) is not None
        is_per_key_input = alibi is None or alibi.ndim <= 2 or (alibi.ndim == 4 and alibi.shape[-2] == 1)

        soft_cap = getattr(self, "logits_soft_cap", None)
        if soft_cap is None:
            soft_cap = getattr(self.config, "attn_logit_softcapping", None)
        if soft_cap == 0.0:
            soft_cap = None

        q_pos, kv_pos = self._resolve_alibi_positions(
            batch_size=batch_size,
            q_len=q_len,
            kv_len=kv_len,
            position_ids=position_ids,
            mask_info=mask_info,
        )

        use_blockwise = (
            not is_prefix_fork
            and not output_attentions
            and not has_active_dropout
            and (
                (not supports_bias)
                or (not is_vanilla and q_len > 1 and q_len * kv_len > 16_777_216 and is_per_key_input)
            )
        )
        if use_blockwise:
            if alibi is not None:
                block_bias = self._fit_alibi_bias(
                    alibi,
                    batch_size=batch_size,
                    q_len=q_len,
                    kv_len=kv_len,
                    broadcast_q=False,
                )
                block_slopes = None
            else:
                block_bias = None
                block_slopes = self._get_alibi_slopes()

            softmax_scale = self.attention_performer.softmax_scale
            if softmax_scale is None:
                softmax_scale = 1.0 / math.sqrt(self.head_dim)
            meta = self.attention_performer.impl.metadata
            mesh = meta.mesh
            output_sharding = meta.get_shardings(mode, layout="bthd").output if mesh is not None else None
            attn_out = _alibi_blockwise_attention(
                query=query_states,
                key=key_states,
                value=value_states,
                alibi_bias=block_bias,
                alibi_slopes=block_slopes,
                mask_info=mask_info,
                q_positions=q_pos,
                kv_positions=kv_pos,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_scale=float(softmax_scale),
                logits_soft_cap=soft_cap,
                softmax_aux=softmax_aux,
                precision=self.precision,
                out_dtype=meta.runtime_dtype,
                mesh=mesh,
                output_sharding=output_sharding,
            )
            return AttentionOutput(attention_outputs=attn_out, attention_weights=None, cache_view=cache_view)

        if alibi is not None:
            alibi_bias = alibi
        else:
            can_per_key = bool(causal_for_kernel and not soft_cap and softmax_aux is None)
            compute_params = inspect.signature(self._compute_alibi_bias).parameters
            if "mask_info" in compute_params:
                alibi_bias = self._compute_alibi_bias(
                    kv_len,
                    q_positions=q_pos,
                    kv_positions=kv_pos,
                    mask_info=mask_info,
                    per_key=can_per_key,
                )
            else:
                alibi_bias = self._compute_alibi_bias(kv_len)

        if not supports_bias:
            vanilla_op = OperationRegistry.create(
                AttentionMechanisms.VANILLA.value,
                self.attention_performer.metadata,
                requires_cache=False,
            )
            broadcast_q = not _op_supports_broadcast_q_bias(
                vanilla_op,
                mask_info,
                dropout_prob=dropout_prob,
                deterministic=deterministic_eff,
                softmax_aux=softmax_aux,
            )
            fitted = self._fit_alibi_bias(
                alibi_bias,
                batch_size=batch_size,
                q_len=q_len,
                kv_len=kv_len,
                broadcast_q=broadcast_q,
            )
            out = vanilla_op(
                query=query_states,
                key=key_states,
                value=value_states,
                mask_info=mask_info,
                bias=fitted,
                init_bias=init_attention_bias,
                causal=causal_for_kernel,
                sliding_window=sliding_window_for_kernel,
                softmax_scale=self.attention_performer.softmax_scale,
                logits_soft_cap=soft_cap,
                softmax_aux=softmax_aux,
                deterministic=deterministic_eff,
                dropout_prob=dropout_prob if has_active_dropout else 0.0,
                dropout_rng=dropout_rng,
                precision=self.precision,
            )
            target_dtype = self.attention_performer.impl.metadata.runtime_dtype
            return AttentionOutput(
                attention_outputs=out.attention_outputs.astype(target_dtype),
                attention_weights=(
                    out.attention_weights.astype(target_dtype)
                    if output_attentions and out.attention_weights is not None
                    else None
                ),
                cache_view=cache_view,
            )

        broadcast_q = not _op_supports_broadcast_q_bias(
            active_impl,
            mask_info,
            dropout_prob=dropout_prob,
            deterministic=deterministic_eff,
            softmax_aux=softmax_aux,
        )
        alibi_bias = self._fit_alibi_bias(
            alibi_bias,
            batch_size=batch_size,
            q_len=q_len,
            kv_len=kv_len,
            broadcast_q=broadcast_q,
        )
        return self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            bias=alibi_bias,
            cache_metadata=cache_metadata,
            cache_view=cache_view,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            causal=causal_for_kernel,
            sliding_window=sliding_window_for_kernel,
            softmax_aux=softmax_aux,
            output_attentions=output_attentions,
            **forward_kwargs,
        )

    def forward_alibi(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
    ) -> AttentionLayerOutput:
        """ALiBi positional bias attention forward path (Falcon, MPT).

        Replaces RoPE with Attention with Linear Biases (Press et al., 2022):
        an additive per-head bias proportional to the query/key distance.
        Native slope-aware paged kernels receive 1-D ``alibi_slopes`` directly;
        non-bias dense backends (such as TPU ``blocksparse``) execute via
        O(block_q * block_k) tiled ALiBi attention without materializing
        ``[batch, heads, q_len, kv_len]``.

        Args:
            hidden_states: Residual stream ``[batch, seq_len, hidden_dim]``.
            mask_info: Mask information for attention.
            position_ids: Position indices used for packed-aware ALiBi.
            mode: Runtime mode (train / prefill / decode).
            cache_view: Optional KV cache view.
            cache_metadata: Optional cache metadata companion.
            output_attentions: Whether to return materialized attention
                weights.
            alibi: Optional precomputed ALiBi bias broadcastable over
                ``[batch_or_1, heads, qseq_or_1, kvseq_or_1]``. When ``None``,
                computed internally with packed-aware positions.

        Returns:
            :class:`AttentionLayerOutput` containing the attention output,
            optional attention weights, and the updated cache view.
        """
        batch_size, sequence_length = hidden_states.shape[:2]

        query_states, key_states, value_states = self._project_qkv(hidden_states)

        query_states = query_states.reshape(batch_size, sequence_length, self.num_heads, self.head_dim)
        key_states = key_states.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
        value_states = value_states.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)

        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)

        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

        (
            key_states,
            value_states,
            mask_info,
            init_attention_bias,
            cache_view,
            cache_metadata,
        ) = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
            causal=self.causal,
        )

        causal_for_kernel = self.causal
        if mask_info is not None and (
            getattr(mask_info, "_causal_baked", False) or getattr(mask_info, "causal_mask_baked_in", False)
        ):
            causal_for_kernel = False

        sliding_window_for_kernel = self.sliding_window
        if mask_info is not None and getattr(mask_info, "sliding_window_baked_in", False):
            sliding_window_for_kernel = None

        attentions = self._run_alibi_attention(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            mask_info=mask_info,
            position_ids=position_ids,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            init_attention_bias=init_attention_bias,
            causal_for_kernel=causal_for_kernel,
            sliding_window_for_kernel=sliding_window_for_kernel,
            softmax_aux=self._softmax_aux(),
            output_attentions=output_attentions,
            alibi=alibi,
        )
        if attentions.cache_view is not None:
            cache_view = attentions.cache_view

        attn_output = self.shard_attention_prod(self._merge_heads(attentions.attention_outputs), pre_projection=True)
        attn_output = checkpoint_name(self.output_projection(attn_output), "attn_output")
        attn_output = self.shard_attention_prod(attn_output)

        if hasattr(self, "resid_dropout"):
            attn_output = self.resid_dropout(attn_output)

        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Main entry point that routes to the appropriate forward method.

        Automatically selects the correct attention mechanism based on the
        attention_type set during initialization. Routes to:
        - forward_standard(): Standard RoPE-based attention
        - forward_mla(): Multi-head Latent Attention
        - forward_alibi(): ALiBi positional bias attention

        Args:
            hidden_states: Input tensor with shape [batch, seq_len, hidden_dim].
            mask_info: Container for attention masks and segment information.
                May include attention_mask, segment_ids, and position information.
            position_ids: Position indices with shape [batch, seq_len].
            mode: Runtime mode (MODE_TRAIN, MODE_PREFILL, or MODE_DECODE).
            cache_view: Optional view into the KV cache for autoregressive
                generation. Can be TransformerCacheView, RaggedPagesCacheView,
                or UnifiedAttentionCacheView.
            cache_metadata: Optional metadata about cache state including
                start indices and current positions.
            output_attentions: If True, include attention weights in output.
                May increase memory usage significantly.
            frequencies: Optional precomputed RoPE frequencies. If None, uses
                the module's internal rotary embedding computation.
            alibi: Optional precomputed ALiBi positional bias. If None and
                attention_type='alibi', computed internally.

        Returns:
            AttentionLayerOutput containing:
                - attention_output: Output tensor [batch, seq_len, hidden_dim]
                - attention_weight: Attention weights if output_attentions=True
                - cache_view: Updated cache view for next generation step

        Note:
            Models usually don't need to override this method unless they have
            special routing logic. Instead, override the specific forward_*
            methods or the helper methods like _postprocess_qkv().

        Example:
            >>> # Standard usage
            >>> output = attention(
            ...     hidden_states,
            ...     mask_info=mask_info,
            ...     position_ids=position_ids,
            ...     mode=common_types.MODE_PREFILL
            ... )
            >>> next_hidden = output.attention_output
        """
        if self.attention_type == "mla":
            if shared_global_kv is not None or return_shared_kv:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' is not yet supported for MLA attention; "
                    "use loop_kv_cache_mode='separate'."
                )
            return self.forward_mla(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
                alibi,
            )
        elif self.attention_type == "alibi":
            if shared_global_kv is not None or return_shared_kv:
                raise NotImplementedError(
                    "loop_kv_cache_mode='hybrid_sliding_window' is not yet supported for ALiBi attention; "
                    "use loop_kv_cache_mode='separate'."
                )
            return self.forward_alibi(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                alibi,
            )
        else:
            return self.forward_standard(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
                alibi,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )

    # Operation access properties for dynamic discovery
    @property
    def operation_executor(self):
        """Get the OperationExecutor from the underlying attention performer.

        Provides access to the operation executor for dynamic operation
        discovery and mode-specific execution.

        Returns:
            OperationExecutor wrapping prefill and decode operations if
            attention_performer exists, None otherwise.
        """
        if hasattr(self, "attention_performer") and self.attention_performer is not None:
            return self.attention_performer.operation_executor
        return None

    @property
    def operation(self):
        """Get the primary operation from the attention performer.

        Returns:
            The prefill operation instance if attention_performer exists,
            None otherwise.
        """
        if hasattr(self, "attention_performer") and self.attention_performer is not None:
            return self.attention_performer.operation
        return None

    @property
    def operation_requirements(self):
        """Get combined requirements from the attention performer.

        Retrieves metadata and cache requirements from both prefill and
        decode operations.

        Returns:
            OperationRequirements with combined metadata/cache requirements
            if attention_performer exists, default requirements otherwise.
        """
        from easydel.operations.requirements import OperationRequirements

        if hasattr(self, "attention_performer") and self.attention_performer is not None:
            return self.attention_performer.operation_requirements
        return OperationRequirements.default()

    @property
    def requires_cache(self) -> bool:
        """Check whether this attention layer requires a KV cache.

        Returns:
            True if the attention mechanism requires cache for proper
            operation, False otherwise. Defaults to True if attention_performer
            is not available.
        """
        if hasattr(self, "attention_performer") and self.attention_performer is not None:
            return self.attention_performer.requires_cache
        return True
