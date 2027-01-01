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

"""CuTe DSL Blackwell SM100 2-CTA ``tcgen05`` native-BHTD blocksparse attention interface.

Registers ``blocksparse_attention`` at ``Platform.CUTE / Backend.GPU``
(``priority=-1``, opt-in so ``detect_platform("blocksparse_attention", "auto")``
never silently shifts packed-mask, non-Blackwell, or ``D <= 128`` workloads
away from Triton/TileLang/XLA; :class:`BlockSparseAttention` explicitly selects
``platform="cute"`` only when Blackwell SM100 CuTe FA4 eligibility checks pass).
For dense / causal BF16 workloads on Blackwell SM100/SM103 (including asymmetric
MLA ``DK=192, DV=128`` and ``D=256``), executes :func:`sm100_fa4_attention`
directly on native ``(B, H, S, D)`` tensors with zero layout transposes and full
``custom_vjp`` backward pass.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ejkernel.errors import EjkernelRuntimeError
from ejkernel.ops import BwdParams, FwdParams

from ..._registry import Backend, Platform, kernel_registry
from ..flash_attention._sm100_fa4 import is_cute_fa4_eligible, sm100_fa4_attention

Mask = Any
SparseMask = Any


@kernel_registry.register("blocksparse_attention", Platform.CUTE, Backend.GPU, priority=-1)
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
    """Native BHTD Blackwell SM100 2-CTA ``tcgen05`` FA4 blocksparse attention.

    Supports dense and causal ``bfloat16`` workloads (including asymmetric MLA
    ``(DK=192, DV=128)`` and ``D=256``) directly in ``(B, H, S, D)`` layout
    with full ``custom_vjp`` backward pass. Raises :class:`EjkernelRuntimeError`
    when unsupported sparse/mask/segment/window/bias features or non-SM100
    hardware are supplied so callers fall back cleanly to Triton/TileLang/XLA.
    """
    _ = fwd_params, bwd_params, chunk_size, fused_backward
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise EjkernelRuntimeError(
            f"CuTe FA4 blocksparse_attention requires rank-4 BHTD tensors, "
            f"got query={query.shape}, key={key.shape}, value={value.shape}."
        )
    if (
        q_segment_ids is not None
        or kv_segment_ids is not None
        or q_positions is not None
        or kv_positions is not None
        or sequence_parallelism_mesh_axis_name is not None
        or qkv_layouts is not None
        or mask_builder is not None
    ):
        raise EjkernelRuntimeError(
            "CuTe FA4 blocksparse_attention only supports unsegmented dense/causal attention "
            "(segment IDs, explicit positions, sparse layouts, mask_builder, and native SP "
            "require Triton/TileLang/XLA)."
        )
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise EjkernelRuntimeError(
            f"CuTe FA4 blocksparse_attention requires matching dtypes, "
            f"got query={query.dtype}, key={key.dtype}, value={value.dtype}."
        )
    batch, num_heads, seq_q, dk = map(int, query.shape)
    kb, num_kv_heads, seq_k, k_dk = map(int, key.shape)
    vb, v_hkv, v_sk, dv = map(int, value.shape)
    if batch <= 0 or seq_q <= 0 or seq_k <= 0 or kb != batch or vb != batch or v_sk != seq_k:
        raise EjkernelRuntimeError(
            f"CuTe FA4 blocksparse_attention invalid shapes: query={query.shape}, key={key.shape}, value={value.shape}."
        )
    if k_dk != dk or v_hkv != num_kv_heads:
        raise EjkernelRuntimeError(
            f"CuTe FA4 blocksparse_attention head/dim mismatch: "
            f"query={query.shape}, key={key.shape}, value={value.shape}."
        )
    if not is_cute_fa4_eligible(
        dtype=query.dtype,
        head_dim_qk=dk,
        head_dim_v=dv,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        attention_mask=attention_mask,
        bias=bias,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        softmax_aux=softmax_aux,
    ):
        raise EjkernelRuntimeError(
            "CuTe FA4 blocksparse_attention requires Blackwell SM100/SM103 GPU, bfloat16, "
            f"supported head dims (got DK={dk}, DV={dv}), and no mask/bias/window/softcap/sinks."
        )
    return sm100_fa4_attention(
        query=query,
        key=key,
        value=value,
        softmax_scale=softmax_scale,
        causal=bool(causal),
        layout="bhtd",
    )


__all__ = ["blocksparse_attention"]
