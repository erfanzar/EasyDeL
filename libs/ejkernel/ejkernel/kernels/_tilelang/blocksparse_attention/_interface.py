# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""TileLang Splash / block-sparse attention public interface (native BHTD).

Registers ``blocksparse_attention`` at ``Platform.TILELANG / Backend.GPU``
(``priority=200``) directly on native ``(B, H, S, D)`` tensors with zero
layout transposes, Blackwell SM100 TMEM ``tcgen05`` + WS + TMA acceleration,
true block-level sparsity skipping for packed documents / custom positions /
sliding windows / explicit masks, independent ``head_dim != vhead_dim``, and
full ``custom_vjp`` backward pass.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ejkernel.ops import BwdParams, FwdParams

from ..._registry import Backend, Platform, kernel_registry
from ._impl import blocksparse_attention_tilelang

Mask = Any
SparseMask = Any


@kernel_registry.register("blocksparse_attention", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def blocksparse_attention(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch kv_num_heads kv_len head_dim"],
    value: Float[Array, "batch kv_num_heads kv_len vhead_dim"],
    q_segment_ids: Int[Array, "batch seq_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    q_positions: Int[Array, "batch seq_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    softmax_aux: Float[Array, "..."] | None = None,
    bias: Float[Array, "batch num_heads seq_len kv_len"] | None = None,
    attention_mask: (
        Bool[Array, "batch num_heads_or_1 seq_len kv_len"] | Int[Array, "batch num_heads_or_1 seq_len kv_len"] | None
    ) = None,
    sequence_parallelism_mesh_axis_name: str | None = None,
    logits_soft_cap: float | None = None,
    qkv_layouts: tuple["SparseMask"] | None = None,
    softmax_scale: float | None = None,
    fwd_params: FwdParams | None = None,
    bwd_params: BwdParams | None = None,
    mask_builder: Callable[[int, int, int, int, int], "Mask"] | Callable[[], "SparseMask"] | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    chunk_size: int | None = None,
    causal: bool = True,
    fused_backward: bool = False,
) -> Float[Array, "batch num_heads seq_len vhead_dim"]:
    """Native BHTD TileLang Splash / block-sparse attention (forward + backward).

    Operates directly on ``(B, H, S, D)`` tensors with zero transposes and
    true tile-level block skipping in both forward and backward passes:

    - On Blackwell SM100/SM103 GPUs (``bf16``/``fp16``, ``D_qk, D_v in {64, 128}``,
      no dense 4D ``bias`` or ``attention_mask``): executes TMEM ``tcgen05.mma``
      + Warp-Specialized TMA + ``T.use_swizzle(16)`` with analytical or
      packed-document/position block bounds and interior unmasked fast paths.
    - On SM80/SM90 GPUs, ``float32``, arbitrary ``head_dim != vhead_dim``, or
      dense ``attention_mask``/``bias``: executes the general CSR block-sparse
      TileLang kernels skipping 100% of empty blocks and holes.

    Args:
        query: Query tensor ``(batch, num_heads, seq_len, head_dim)``.
        key: Key tensor ``(batch, kv_num_heads, kv_len, head_dim)``.
        value: Value tensor ``(batch, kv_num_heads, kv_len, vhead_dim)``.
        q_segment_ids: Optional query segment IDs ``(batch, seq_len)``;
            negative IDs denote masked padding tokens.
        kv_segment_ids: Optional KV segment IDs ``(batch, kv_len)``.
        q_positions: Optional query token positions ``(batch, seq_len)`` used
            for exact position-aware causal and sliding-window masking.
        kv_positions: Optional KV token positions ``(batch, kv_len)``.
        softmax_aux: Optional attention-sink logits (any layout supported by
            :func:`ejkernel.kernels._sinks.reduce_sinks_to_per_head`),
            differentiable in backward.
        bias: Optional additive logit bias ``(batch, num_heads, seq_len, kv_len)``.
        attention_mask: Optional boolean/integer mask broadcastable to
            ``(batch, num_heads_or_1, seq_len, kv_len)``.
        sequence_parallelism_mesh_axis_name: Native Triton-only SP axis;
            raises :class:`EjkernelRuntimeError` if set (Ulysses SP is handled
            at the operation-module level).
        logits_soft_cap: Optional Gemma-2 style tanh logit soft cap.
        qkv_layouts: Optional precomputed ``SparseMask`` layout tuple.
        softmax_scale: Logit scale factor (defaults to ``head_dim ** -0.5``).
        fwd_params: Optional forward tiling parameters.
        bwd_params: Optional backward tiling parameters.
        mask_builder: Optional 0-arg ``SparseMask`` or 5-arg Pallas ``Mask``
            builder callback.
        sliding_window: Symmetric window size ``int`` (HF convention) or
            asymmetric ``(left, right)`` tuple.
        chunk_size: Scheduling hint accepted for API parity.
        causal: Apply top-left (or position-aware) causal masking.
        fused_backward: Scheduling hint accepted for API parity.

    Returns:
        Attention output ``(batch, num_heads, seq_len, vhead_dim)``.
    """
    return blocksparse_attention_tilelang(
        query=query,
        key=key,
        value=value,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        q_positions=q_positions,
        kv_positions=kv_positions,
        softmax_aux=softmax_aux,
        bias=bias,
        attention_mask=attention_mask,
        sequence_parallelism_mesh_axis_name=sequence_parallelism_mesh_axis_name,
        logits_soft_cap=logits_soft_cap,
        qkv_layouts=qkv_layouts,
        softmax_scale=softmax_scale,
        fwd_params=fwd_params,
        bwd_params=bwd_params,
        mask_builder=mask_builder,
        sliding_window=sliding_window,
        chunk_size=chunk_size,
        causal=causal,
        fused_backward=fused_backward,
    )


__all__ = ["blocksparse_attention"]
