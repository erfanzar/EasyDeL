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


"""Block-sparse attention module with automatic optimization.

This module implements block-sparse attention, which applies attention only to
predefined blocks of the attention matrix, significantly reducing computational
cost for long sequences while maintaining important attention patterns.

The block-sparse pattern is defined by a mask builder function that determines
which blocks should be computed. This is particularly useful for document-level
attention, local attention patterns, and sparse attention architectures.

Key Features:
    - Sparse block patterns via customizable mask builders
    - Computational complexity reduction from O(N^2) to O(N * B)
    - Support for causal masking and sliding windows
    - Automatic platform selection (Triton/Pallas/XLA)
    - Gradient support with custom VJP for efficient training
    - Logit soft capping for numerical stability (Gemma-2 style)

Use Cases:
    - Long document processing where full attention is prohibitive
    - Architectures with specific attention patterns (e.g., Longformer, BigBird)
    - Custom sparsity patterns based on document structure
    - Efficient attention for sequences with known locality properties

Mathematical Foundation:
    Standard attention computes the full N x N attention matrix:
        A_ij = softmax(Q_i @ K_j^T / sqrt(d)) @ V_j for all i, j

    Block-sparse attention only computes blocks where mask_builder returns True:
        A_ij = softmax(Q_i @ K_j^T / sqrt(d)) @ V_j for (i,j) in sparse_pattern

    This reduces computation from O(N^2 * d) to O(B * block_size^2 * d)
    where B is the number of active blocks.

Sparse Patterns Supported:
    - Local attention: each token attends to nearby tokens
    - Global + local: special tokens attend globally, others locally
    - Strided patterns: attend to every nth position
    - Document structure: based on paragraph/section boundaries

References:
    - Longformer: https://arxiv.org/abs/2004.05150
    - BigBird: https://arxiv.org/abs/2007.14062
    - Splash Attention (TPU): https://arxiv.org/abs/2309.08630
"""

from __future__ import annotations

import functools
import math
import os
import typing
from importlib import import_module
from importlib.util import find_spec

import jax
from jax import numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import (
    AutotunePolicy,
    BwdParams,
    ConfigCache,
    ConfigSelectorChain,
    Executor,
    FwdParams,
    Invocation,
    Kernel,
    Tuner,
)
from ejkernel.ops.config.persistent import PersistentCache
from ejkernel.types.mask import MaskInfo

from ..base import detect_platform
from ._sequence_parallel import (
    gather_sequence_metadata,
    hybrid_kv_to_full_seq,
    hybrid_out_to_sharded,
    hybrid_q_group_index,
    hybrid_q_metadata_to_sub,
    hybrid_q_to_sub,
    hybrid_slice_softmax_aux,
    is_sequence_sharded,
    local_head_count,
    plan_ulysses_heads,
    resolve_pallas_hybrid_plan,
    slice_softmax_aux_for_rank,
    spec_uses_axis,
    ulysses_4d_pairwise_to_full_seq,
    ulysses_secondary_tuple_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import BlockSparseAttentionConfig

if typing.TYPE_CHECKING:
    from ejkernel.kernels._pallas.tpu.blocksparse_attention._masks import Mask
    from ejkernel.kernels._triton.blocksparse_attention._mask import SparseMask

_TL_MODULE = "ejkernel.kernels._tilelang.blocksparse_attention"
_CUTE_MODULE = "ejkernel.kernels._cute.blocksparse_attention"


def _cute_fa4_blocksparse_args_eligible(
    *,
    query: Array | None,
    key: Array | None,
    value: Array | None,
    q_segment_ids: Array | None = None,
    kv_segment_ids: Array | None = None,
    q_positions: Array | None = None,
    kv_positions: Array | None = None,
    softmax_aux: Array | None = None,
    bias: Array | None = None,
    attention_mask: Array | None = None,
    logits_soft_cap: float | None = None,
    qkv_layouts: typing.Any = None,
    mask_builder: typing.Any = None,
    sliding_window: int | tuple[int, int] | None = None,
    sequence_parallelism_mesh_axis_name: str | None = None,
    require_large_dim: bool = True,
    ignore_segments: bool = False,
) -> bool:
    """Return True iff explicit arguments qualify for Blackwell SM100 2-CTA CuTe FA4."""
    if query is None or key is None or value is None:
        return False
    if getattr(query, "ndim", 0) != 4 or getattr(key, "ndim", 0) != 4 or getattr(value, "ndim", 0) != 4:
        return False
    if query.dtype != key.dtype or query.dtype != value.dtype:
        return False
    batch, num_heads, seq_q, dk = map(int, query.shape)
    _, num_kv_heads, seq_k, k_dk = map(int, key.shape)
    dv = int(value.shape[-1])
    if batch <= 0 or seq_q <= 0 or seq_k <= 0 or k_dk != dk:
        return False
    if require_large_dim and max(dk, dv) <= 128:
        return False
    if not ignore_segments and (
        q_segment_ids is not None or kv_segment_ids is not None or q_positions is not None or kv_positions is not None
    ):
        return False
    if (
        softmax_aux is not None
        or bias is not None
        or attention_mask is not None
        or logits_soft_cap is not None
        or qkv_layouts is not None
        or mask_builder is not None
        or sliding_window is not None
        or sequence_parallelism_mesh_axis_name is not None
    ):
        return False
    try:
        from ejkernel.kernels._cute.flash_attention._sm100_fa4 import is_cute_fa4_eligible
    except Exception:
        return False
    return is_cute_fa4_eligible(
        dtype=query.dtype,
        head_dim_qk=dk,
        head_dim_v=dv,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
    )


def _cute_fa4_blocksparse_eligible(
    inv: Invocation[BlockSparseAttentionConfig, Array] | None,
    *,
    require_large_dim: bool = True,
    ignore_segments: bool = False,
) -> bool:
    """Return True iff *inv* qualifies for Blackwell SM100 2-CTA CuTe FA4 blocksparse attention."""
    if inv is None or not isinstance(inv.kwargs, dict):
        return False
    kw = inv.kwargs
    return _cute_fa4_blocksparse_args_eligible(
        query=kw.get("query"),
        key=kw.get("key"),
        value=kw.get("value"),
        q_segment_ids=kw.get("q_segment_ids"),
        kv_segment_ids=kw.get("kv_segment_ids"),
        q_positions=kw.get("q_positions"),
        kv_positions=kw.get("kv_positions"),
        softmax_aux=kw.get("softmax_aux"),
        bias=kw.get("bias"),
        attention_mask=kw.get("attention_mask"),
        logits_soft_cap=kw.get("logits_soft_cap"),
        qkv_layouts=kw.get("qkv_layouts"),
        mask_builder=kw.get("mask_builder"),
        sliding_window=kw.get("sliding_window"),
        require_large_dim=require_large_dim,
        ignore_segments=ignore_segments,
    )


def _is_nvidia_gpu() -> bool:
    """Return True iff the active JAX backend is an NVIDIA CUDA GPU."""
    try:
        if jax.default_backend() not in ("gpu", "cuda"):
            return False
        for dev in jax.local_devices():
            kind = getattr(dev, "device_kind", "") or ""
            if isinstance(kind, str) and "NVIDIA" in kind.upper():
                return True
    except Exception:
        return False
    return False


def _sp_blocks_native_gpu(inv: Invocation[BlockSparseAttentionConfig, Array] | None) -> bool:
    """Return True iff *inv* requires native Triton sequence parallelism (non-Ulysses)."""
    if inv is None or not isinstance(inv.kwargs, dict):
        return False
    sp_axis = inv.kwargs.get("sequence_parallelism_mesh_axis_name", None)
    if sp_axis is None:
        return False
    mesh = getattr(inv, "mesh", None)
    if mesh is None:
        return True
    mesh_shape = getattr(mesh, "shape", {}) or {}
    sp_size = int(mesh_shape.get(sp_axis, 1)) if isinstance(sp_axis, str) else 1
    if sp_size <= 1:
        return False
    override_cfg = getattr(inv, "override_cfg", None)
    sp_mode = str(getattr(override_cfg, "sequence_parallel_mode", "auto"))
    return sp_mode == "native"


def _tilelang_gpu_available() -> bool:
    """Return True iff TileLang TVM-FFI support is available on an NVIDIA GPU."""
    return has_tilelang_ffi_support() and _is_nvidia_gpu() and find_spec(_TL_MODULE) is not None


class BlockSparseAttention(Kernel[BlockSparseAttentionConfig, Array]):
    """Block-sparse attention kernel with custom optimization logic.

    Implements attention computation over sparse block patterns, computing attention
    only for specified blocks rather than the full attention matrix. This reduces
    computational complexity from O(N^2) to O(N * B) where B is the average number
    of blocks per row.

    Features:
        - Configurable sparse block patterns via mask builder
        - Support for causal masking and sliding windows
        - Automatic platform/backend selection (TileLang on NVIDIA GPU, Pallas on TPU)
        - Optional autotuning for optimal block sizes
        - Gradient support for training with custom VJP
        - Logit soft capping with tanh activation for numerical stability (Gemma-2 style)
        - Separate forward/backward block sizes for performance tuning

    The mask builder function defines which blocks to compute, enabling patterns like:
        - Local attention (nearby tokens only)
        - Global + local (attending to special tokens + local context)
        - Strided patterns (every nth block)
        - Custom patterns based on document structure

    Example:
        >>> from ejkernel.modules.operations import BlockSparseAttention
        >>> from ejkernel.modules import create_default_executor
        >>>
        >>> executor = create_default_executor()
        >>> attn = BlockSparseAttention()
        >>>
        >>>
        >>> def local_mask(q_idx, k_idx, q_size, k_size, window):
        ...
        ...     pass
        >>>
        >>> output = executor(
        ...     attn,
        ...     query, key, value,
        ...     mask_builder=local_mask,
        ...     chunk_size=128
        ... )
    """

    prefer_cuda_override: bool = False
    version: str = "1"

    def __init__(self):
        """Initialize BlockSparseAttention module."""
        super().__init__(op_id="blocksparse_attention")

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch num_heads seq_len head_dim"],
        key: Float[Array, "batch kv_num_heads kv_len head_dim"],
        value: Float[Array, "batch kv_num_heads kv_len vhead_dim"],
        softmax_aux: Float[Array, "..."] | None = None,
        bias: Float[Array, "batch num_heads seq_len kv_len"] | None = None,
        q_segment_ids: Int[Array, "batch seq_len"] | None = None,
        kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
        q_positions: Int[Array, "batch seq_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        sequence_parallelism_mesh_axis_name: str | None = None,
        logits_soft_cap: float | None = None,
        qkv_layouts: tuple["SparseMask"] | None = None,
        softmax_scale: float | None = None,
        mask_builder: (
            typing.Callable[[int, int, int, int, int], "Mask"] | typing.Callable[[], "SparseMask"] | None
        ) = None,
        sliding_window: int | tuple[int, int] | None = None,
        chunk_size: int | None = None,
        causal: bool = True,
        fused_backward: bool = False,
        platform: typing.Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: BlockSparseAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
        sequence_axis_name: str | None = None,
        padding_only: bool = False,
    ):
        """Create a shard_map wrapper specifically for blocksparse attention.

        Args:
            mesh: JAX device mesh
            in_specs: Input partition specs (must match length of tensor args)
            out_specs: Output partition spec
            query, key, value: Input tensors to be sharded
            sequence_axis_name: Optional alias for ``sequence_parallelism_mesh_axis_name``
                used to enable single-pass Ulysses ``all_to_all`` sequence parallelism.
            All other args: Blocksparse attention parameters

        Returns:
            Tuple of (shard_map_fn, call_args)
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        if (
            sequence_axis_name is not None
            and sequence_parallelism_mesh_axis_name is not None
            and sequence_axis_name != sequence_parallelism_mesh_axis_name
        ):
            raise ValueError(
                f"Conflicting sequence axis names: sequence_axis_name={sequence_axis_name!r} vs "
                f"sequence_parallelism_mesh_axis_name={sequence_parallelism_mesh_axis_name!r}."
            )
        sp_axis = sequence_axis_name or sequence_parallelism_mesh_axis_name

        call_args = (
            query,
            key,
            value,
            softmax_aux,
            bias,
            q_segment_ids,
            kv_segment_ids,
            q_positions,
            kv_positions,
        )
        assert len(in_specs) == len(call_args), f"in_specs length {len(in_specs)} != call_args length {len(call_args)}"

        def _head_axis_shard_factor(spec) -> int:
            """Number of shards the head axis (dim 1) of a QKV spec induces."""
            if spec is None or len(spec) < 2 or spec[1] is None:
                return 1
            axis_names = spec[1] if isinstance(spec[1], tuple) else (spec[1],)
            factor = 1
            for name in axis_names:
                factor *= int(mesh.shape[name])
            return factor

        num_kv_heads = key.shape[1]
        if num_kv_heads > 1:
            q_head_shards = _head_axis_shard_factor(in_specs[0])
            k_head_shards = _head_axis_shard_factor(in_specs[1])
            v_head_shards = _head_axis_shard_factor(in_specs[2])
            if q_head_shards != k_head_shards or q_head_shards != v_head_shards:
                raise ValueError(
                    "blocksparse_attention shard_map specs shard the query-head axis "
                    f"{q_head_shards}-way but the key/value-head axes {k_head_shards}/"
                    f"{v_head_shards}-way (num_kv_heads={num_kv_heads}). The kernel "
                    "regroups query heads onto KV heads inside each shard "
                    "(local_h // (local_q_heads / local_kv_heads)), which is globally "
                    "incorrect under mismatched head shardings: shards attend query "
                    "heads to the wrong KV heads and silently produce garbage. "
                    "Shard the KV-head axis by the same factor as the query-head axis "
                    "(block-repeat KV heads first if the count does not divide), or "
                    "replicate the query-head axis."
                )

        active_cfg = cfg or self.heuristic_cfg(None)
        if isinstance(active_cfg, dict):
            active_cfg = BlockSparseAttentionConfig.from_dict(active_cfg)
        sp_mode = str(getattr(active_cfg, "sequence_parallel_mode", "auto"))
        if sp_mode not in ("auto", "ulysses", "native"):
            raise ValueError(
                f"Invalid BlockSparseAttentionConfig.sequence_parallel_mode={sp_mode!r}; "
                "expected 'auto', 'ulysses', or 'native'."
            )

        use_sp, sp_size = validate_sequence_sharding(
            "blocksparse_attention",
            mesh,
            in_specs[0],
            seq_axis=2,
            sequence_axis_name=sp_axis,
        )
        plan = None
        hybrid_plan = None
        hybrid_q_sequences = None
        hybrid_chunk_len = 0
        local_q_heads = local_head_count(int(query.shape[1]), mesh, in_specs[0], head_axis=1) if use_sp else 0
        resolved_plat = detect_platform(
            "blocksparse_attention",
            platform or active_cfg.platform,
            prefer_pallas=True,
            prefer_tilelang=_tilelang_gpu_available(),
        )
        if use_sp and sp_mode != "native":
            assert sp_axis is not None
            local_kv_heads = local_head_count(int(key.shape[1]), mesh, in_specs[1], head_axis=1)
            if qkv_layouts is None and spec_uses_axis(out_specs, 2, sp_axis):
                plan = plan_ulysses_heads(local_q_heads, local_kv_heads, sp_size, sp_axis)
                if (
                    plan is None
                    and bias is None
                    and mask_builder is None
                    and (q_positions is None or q_segment_ids is not None)
                    and (kv_positions is None or kv_segment_ids is not None)
                ):
                    if resolved_plat == Platform.PALLAS:
                        resolved_hybrid = resolve_pallas_hybrid_plan(
                            local_q_heads,
                            local_kv_heads,
                            sp_size,
                            sp_axis,
                            total_q_len=int(query.shape[2]),
                            total_kv_len=int(key.shape[2]),
                            head_dim_qk=int(query.shape[3]),
                            head_dim_v=int(value.shape[3]),
                        )
                        if resolved_hybrid is not None:
                            hybrid_plan, hybrid_q_sequences, hybrid_chunk_len = resolved_hybrid
            if sp_mode == "ulysses" and plan is None and hybrid_plan is None:
                raise ValueError(
                    "blocksparse_attention sequence_parallel_mode='ulysses' requires local query heads "
                    f"({local_q_heads}) to be divisible by {sp_axis!r} size ({sp_size}) and by local KV heads "
                    f"({local_kv_heads}), with qkv_layouts=None and sequence-sharded out_specs, or TPU Pallas "
                    "Hybrid Ulysses x Zigzag Q-Shard alignment."
                )
        use_ulysses = use_sp and sp_mode != "native" and plan is not None
        use_hybrid = use_sp and sp_mode != "native" and hybrid_plan is not None
        if use_sp and not (use_ulysses or use_hybrid):
            kv_seq_sharded_native = spec_uses_axis(in_specs[1], 2, sp_axis) or spec_uses_axis(in_specs[2], 2, sp_axis)
            if resolved_plat != Platform.TRITON or kv_seq_sharded_native:
                raise ValueError(
                    "blocksparse_attention sequence parallelism cannot fall through to native execution "
                    f"(platform={resolved_plat.value!r}, sp_mode={sp_mode!r}, local_q_heads={local_q_heads}, "
                    f"sp_size={sp_size}, kv_seq_sharded={kv_seq_sharded_native}). Native "
                    "sequence_parallelism_mesh_axis_name is only supported on Triton with replicated KV; "
                    "XLA/CUDA/Pallas require Ulysses or TPU Pallas Hybrid Ulysses x Zigzag eligibility."
                )
        sp_comm_active = use_ulysses or use_hybrid

        k_seq_sharded = sp_comm_active and spec_uses_axis(in_specs[1], 2, sp_axis)
        v_seq_sharded = sp_comm_active and spec_uses_axis(in_specs[2], 2, sp_axis)
        q_seg_sharded = sp_comm_active and spec_uses_axis(in_specs[5], 1, sp_axis)
        kv_seg_sharded = sp_comm_active and spec_uses_axis(in_specs[6], 1, sp_axis)
        q_pos_sharded = sp_comm_active and spec_uses_axis(in_specs[7], 1, sp_axis)
        kv_pos_sharded = sp_comm_active and spec_uses_axis(in_specs[8], 1, sp_axis)

        def _wrapped_blocksparse_attn(
            query: Float[Array, "batch num_heads seq_len head_dim"],
            key: Float[Array, "batch kv_num_heads kv_len head_dim"],
            value: Float[Array, "batch kv_num_heads kv_len vhead_dim"],
            softmax_aux: Float[Array, "..."] | None,
            bias: Float[Array, "batch num_heads seq_len kv_len"] | None,
            q_segment_ids: Int[Array, "batch seq_len"] | None,
            kv_segment_ids: Int[Array, "batch kv_len"] | None,
            q_positions: Int[Array, "batch seq_len"] | None,
            kv_positions: Int[Array, "batch kv_len"] | None,
        ) -> Float[Array, "batch num_heads seq_len vhead_dim"]:
            """Shard-local blocksparse attention forwarding to self.run (with Ulysses / Hybrid SP when active)."""
            if use_hybrid:
                assert sp_axis is not None and hybrid_plan is not None and hybrid_q_sequences is not None
                from ejkernel.kernels._pallas.tpu.blocksparse_attention._kernel import (
                    splash_attention_with_q_sequences,
                )

                q_sub = hybrid_q_to_sub(query, hybrid_plan, seq_axis=2, head_axis=1)
                k_u, v_u = hybrid_kv_to_full_seq(
                    (key, value),
                    hybrid_plan,
                    seq_axis=2,
                    head_axis=1,
                    is_seq_sharded=(k_seq_sharded, v_seq_sharded),
                )
                aux_u = hybrid_slice_softmax_aux(softmax_aux, hybrid_plan, allow_1d_kv_head=False)
                q_seg_sub = hybrid_q_metadata_to_sub(q_segment_ids, hybrid_plan, seq_axis=1, is_sharded=q_seg_sharded)
                kv_seg_u = gather_sequence_metadata(kv_segment_ids, sp_axis, seq_axis=1, is_sharded=kv_seg_sharded)
                if q_seg_sub is not None and kv_seg_u is None:
                    kv_seg_u = gather_sequence_metadata(q_segment_ids, sp_axis, seq_axis=1, is_sharded=q_seg_sharded)
                if kv_seg_u is not None and q_seg_sub is None:
                    q_seg_sub = hybrid_q_metadata_to_sub(
                        kv_segment_ids, hybrid_plan, seq_axis=1, is_sharded=kv_seg_sharded
                    )
                out_sub = splash_attention_with_q_sequences(
                    query=q_sub,
                    key=k_u,
                    value=v_u,
                    q_sequences=hybrid_q_sequences,
                    q_shard_idx=hybrid_q_group_index(hybrid_plan),
                    num_q_shards=hybrid_plan.sp_q,
                    chunk_len=hybrid_chunk_len,
                    q_segment_ids=q_seg_sub,
                    kv_segment_ids=kv_seg_u,
                    softmax_aux=aux_u,
                    logits_soft_cap=logits_soft_cap,
                    softmax_scale=softmax_scale,
                    fwd_params=active_cfg.fwd_params,
                    bwd_params=active_cfg.bwd_params,
                    sliding_window=sliding_window,
                    chunk_size=chunk_size,
                    causal=causal,
                    fused_backward=fused_backward,
                )
                return hybrid_out_to_sharded(out_sub, hybrid_plan, seq_axis=2, head_axis=1)
            if use_ulysses:
                assert sp_axis is not None and plan is not None
                q_u = ulysses_to_full_seq(query, sp_axis, seq_axis=2, head_axis=1)
                k_u, v_u = ulysses_secondary_tuple_to_full_seq(
                    (key, value), plan, seq_axis=2, head_axis=1, is_seq_sharded=(k_seq_sharded, v_seq_sharded)
                )
                aux_u = slice_softmax_aux_for_rank(softmax_aux, plan, allow_1d_kv_head=False)
                bias_u = ulysses_4d_pairwise_to_full_seq(
                    bias, in_specs[4], sp_axis, sp_size=sp_size, local_q_heads=local_q_heads
                )
                q_seg_u = gather_sequence_metadata(q_segment_ids, sp_axis, seq_axis=1, is_sharded=q_seg_sharded)
                kv_seg_u = gather_sequence_metadata(kv_segment_ids, sp_axis, seq_axis=1, is_sharded=kv_seg_sharded)
                q_pos_u = gather_sequence_metadata(q_positions, sp_axis, seq_axis=1, is_sharded=q_pos_sharded)
                kv_pos_u = gather_sequence_metadata(kv_positions, sp_axis, seq_axis=1, is_sharded=kv_pos_sharded)
                out_u = self.run(
                    query=q_u,
                    key=k_u,
                    value=v_u,
                    q_segment_ids=q_seg_u,
                    kv_segment_ids=kv_seg_u,
                    q_positions=q_pos_u,
                    kv_positions=kv_pos_u,
                    softmax_aux=aux_u,
                    bias=bias_u,
                    sequence_parallelism_mesh_axis_name=None,
                    logits_soft_cap=logits_soft_cap,
                    qkv_layouts=qkv_layouts,
                    softmax_scale=softmax_scale,
                    mask_builder=mask_builder,
                    sliding_window=sliding_window,
                    chunk_size=chunk_size,
                    causal=causal,
                    fused_backward=fused_backward,
                    padding_only=padding_only,
                    platform=platform,
                    cfg=active_cfg,
                )
                return ulysses_to_sharded_seq(out_u, sp_axis, seq_axis=2, head_axis=1)
            return self.run(
                query=query,
                key=key,
                value=value,
                q_segment_ids=q_segment_ids,
                kv_segment_ids=kv_segment_ids,
                q_positions=q_positions,
                kv_positions=kv_positions,
                softmax_aux=softmax_aux,
                bias=bias,
                sequence_parallelism_mesh_axis_name=sp_axis if use_sp else None,
                logits_soft_cap=logits_soft_cap,
                qkv_layouts=qkv_layouts,
                softmax_scale=softmax_scale,
                mask_builder=mask_builder,
                sliding_window=sliding_window,
                chunk_size=chunk_size,
                causal=causal,
                fused_backward=fused_backward,
                padding_only=padding_only,
                platform=platform,
                cfg=active_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped_blocksparse_attn,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )

        return shard_map_fn, call_args

    def get_impl(self, cfg: BlockSparseAttentionConfig):
        """Get kernel implementation from registry based on configuration.

        Prefers Pallas on TPU and native BHTD TileLang on NVIDIA GPUs when
        TileLang TVM-FFI support is available, while preserving explicit
        platform overrides (Triton/CUDA/XLA/Pallas/TileLang).

        Args:
            cfg: Configuration specifying platform and backend preferences

        Returns:
            Callable kernel implementation for block-sparse attention

        Raises:
            ValueError: If no matching implementation is found for the configuration
        """
        requested = cfg.platform
        if requested in (Platform.CUTE, "cute") and cfg.backend in (Backend.ANY, Backend.GPU):
            try:
                from ejkernel.kernels._cute.flash_attention._sm100_fa4 import has_blackwell_cute_fa4_support

                cute_fa4_ok = has_blackwell_cute_fa4_support()
            except Exception:
                cute_fa4_ok = False

            if cute_fa4_ok and find_spec(_CUTE_MODULE) is not None:
                if not any(
                    s.platform == Platform.CUTE for s in kernel_registry.list_implementations("blocksparse_attention")
                ):
                    import_module(_CUTE_MODULE)
                return kernel_registry.get(
                    algorithm="blocksparse_attention",
                    platform=Platform.CUTE,
                    backend=Backend.GPU,
                )
            requested = "auto"

        tilelang_ok = cfg.backend in (Backend.ANY, Backend.GPU) and _tilelang_gpu_available()

        if requested in (None, "auto", Platform.TILELANG, "tilelang") and tilelang_ok:
            if not any(
                s.platform == Platform.TILELANG for s in kernel_registry.list_implementations("blocksparse_attention")
            ):
                import_module(_TL_MODULE)

        if requested in (Platform.TILELANG, "tilelang") and not tilelang_ok:
            resolved = detect_platform("blocksparse_attention", "auto", prefer_pallas=True)
        else:
            resolved = detect_platform(
                "blocksparse_attention",
                requested,
                prefer_pallas=True,
                prefer_tilelang=tilelang_ok,
            )
        backend = (
            Backend.ANY if resolved == Platform.XLA else (Backend.GPU if resolved == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(
            algorithm="blocksparse_attention",
            platform=resolved,
            backend=backend,
        )

    def run(
        self,
        query: Float[Array, "batch num_heads seq_len head_dim"],
        key: Float[Array, "batch kv_num_heads kv_len head_dim"],
        value: Float[Array, "batch kv_num_heads kv_len vhead_dim"],
        softmax_aux: Float[Array, "..."] | None = None,
        bias: Float[Array, "batch num_heads seq_len kv_len"] | None = None,
        q_segment_ids: Int[Array, "batch seq_len"] | None = None,
        kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
        q_positions: Int[Array, "batch seq_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        sequence_parallelism_mesh_axis_name: str | None = None,
        logits_soft_cap: float | None = None,
        qkv_layouts: tuple["SparseMask"] | None = None,
        softmax_scale: float | None = None,
        mask_builder: (
            typing.Callable[[int, int, int, int, int], "Mask"] | typing.Callable[[], "SparseMask"] | None
        ) = None,
        sliding_window: int | tuple[int, int] | None = None,
        chunk_size: int | None = None,
        causal: bool = True,
        fused_backward: bool = False,
        platform: typing.Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        attention_mask: (
            Bool[Array, "batch num_heads_or_1 seq_len kv_len"] | Int[Array, "batch num_heads_or_1 seq_len kv_len"] | None
        ) = None,
        padding_only: bool = False,
        cfg: BlockSparseAttentionConfig,
    ) -> Float[Array, "batch num_heads seq_len vhead_dim"]:
        """Execute block-sparse attention with the given configuration.

        Args:
            query: Query tensor [batch, num_heads, seq_len, head_dim]
            key: Key tensor [batch, kv_num_heads, kv_len, head_dim]
            value: Value tensor [batch, kv_num_heads, kv_len, vhead_dim]
            q_segment_ids: Segment IDs for queries to handle multiple sequences [batch, seq_len]
            kv_segment_ids: Segment IDs for keys/values [batch, kv_len]
            softmax_aux: Auxiliary values added to attention scores (e.g., for attention sinks)
            logits_soft_cap: Optional soft cap value to bound attention logits
            softmax_scale: Scaling factor for attention scores (default: 1/sqrt(head_dim))
            mask_builder: Function that builds the sparse mask pattern. Takes (q_idx, k_idx,
                q_size, k_size, window_size) and returns a Mask object
            sliding_window: Window size for local attention, int for symmetric or (left, right) tuple
            chunk_size: Overall chunk size (alternative to separate query/key chunk sizes)
            causal: Whether to apply causal masking (default: True)
            fused_backward: Use fused backward pass for improved gradient computation
            platform: Specific platform to use ("triton", "pallas", "cuda", or "xla")
            cfg: Configuration object specifying platform/backend and kernel parameters

        Returns:
            Attention output tensor [batch, seq_len_q, num_heads, head_dim]

        Note:
            The mask_builder function is critical for defining sparsity patterns.
            It should return a mask indicating which blocks to compute.
        """
        if platform is not None:
            cfg = BlockSparseAttentionConfig(
                fwd_params=cfg.fwd_params,
                bwd_params=cfg.bwd_params,
                sequence_parallel_mode=getattr(cfg, "sequence_parallel_mode", "auto"),
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )

        # Auto-upgrade Blackwell SM100 dense/causal MLA & D>128 calls even when an
        # explicit BlockSparseAttentionConfig(platform="auto") bypassed heuristic_cfg_gpu.
        if (
            cfg.platform in (None, "auto")
            and cfg.backend in (Backend.ANY, Backend.GPU)
            and _cute_fa4_blocksparse_args_eligible(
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
                logits_soft_cap=logits_soft_cap,
                qkv_layouts=qkv_layouts,
                mask_builder=mask_builder,
                sliding_window=sliding_window,
                sequence_parallelism_mesh_axis_name=sequence_parallelism_mesh_axis_name,
                require_large_dim=True,
            )
        ):
            cfg = BlockSparseAttentionConfig(
                fwd_params=cfg.fwd_params,
                bwd_params=cfg.bwd_params,
                sequence_parallel_mode=getattr(cfg, "sequence_parallel_mode", "auto"),
                platform="cute",
                backend="gpu",
            )

        # Runtime all-valid fast path for padding-only 2-D attention masks (e.g. trainers
        # passing traced all-ones attention_mask): routes unpadded batches to SM100 CuTe-FA4
        # while preserving exact TileLang/fallback segment masking when any token is padded.
        if (
            padding_only
            and q_segment_ids is not None
            and kv_segment_ids is not None
            and getattr(q_segment_ids, "ndim", 0) == 2
            and getattr(kv_segment_ids, "ndim", 0) == 2
            and int(query.shape[2]) == int(key.shape[2])
            and cfg.platform in (None, "auto", Platform.CUTE, "cute")
            and cfg.backend in (Backend.ANY, Backend.GPU)
            and _cute_fa4_blocksparse_args_eligible(
                query=query,
                key=key,
                value=value,
                softmax_aux=softmax_aux,
                bias=bias,
                attention_mask=attention_mask,
                logits_soft_cap=logits_soft_cap,
                qkv_layouts=qkv_layouts,
                mask_builder=mask_builder,
                sliding_window=sliding_window,
                sequence_parallelism_mesh_axis_name=sequence_parallelism_mesh_axis_name,
                require_large_dim=(cfg.platform not in (Platform.CUTE, "cute")),
                ignore_segments=True,
            )
        ):
            cute_cfg = BlockSparseAttentionConfig(
                fwd_params=cfg.fwd_params,
                bwd_params=cfg.bwd_params,
                sequence_parallel_mode=getattr(cfg, "sequence_parallel_mode", "auto"),
                platform="cute",
                backend="gpu",
            )
            fallback_cfg = BlockSparseAttentionConfig(
                fwd_params=cfg.fwd_params,
                bwd_params=cfg.bwd_params,
                sequence_parallel_mode=getattr(cfg, "sequence_parallel_mode", "auto"),
                platform="auto",
                backend=cfg.backend,
            )
            cute_impl = self.get_impl(cute_cfg)
            fallback_impl = self.get_impl(fallback_cfg)
            is_all_valid_dyn = (
                jnp.all(q_segment_ids >= 0)
                & jnp.all(q_segment_ids == q_segment_ids[:, :1])
                & jnp.all(q_segment_ids == kv_segment_ids)
            )

            def _dense_cute_branch(operands):
                q_, k_, v_, _qs, _kvs, _qp, _kvp = operands
                return cute_impl(
                    query=q_,
                    key=k_,
                    value=v_,
                    q_segment_ids=None,
                    kv_segment_ids=None,
                    q_positions=None,
                    kv_positions=None,
                    softmax_aux=None,
                    logits_soft_cap=None,
                    bias=None,
                    attention_mask=None,
                    sequence_parallelism_mesh_axis_name=None,
                    qkv_layouts=None,
                    softmax_scale=softmax_scale,
                    fwd_params=cfg.fwd_params,
                    bwd_params=cfg.bwd_params,
                    mask_builder=None,
                    sliding_window=None,
                    chunk_size=chunk_size,
                    causal=causal,
                    fused_backward=fused_backward,
                )

            def _segmented_fallback_branch(operands):
                q_, k_, v_, qs_, kvs_, qp_, kvp_ = operands
                return fallback_impl(
                    query=q_,
                    key=k_,
                    value=v_,
                    q_segment_ids=qs_,
                    kv_segment_ids=kvs_,
                    q_positions=qp_,
                    kv_positions=kvp_,
                    softmax_aux=softmax_aux,
                    logits_soft_cap=logits_soft_cap,
                    bias=bias,
                    attention_mask=attention_mask,
                    sequence_parallelism_mesh_axis_name=sequence_parallelism_mesh_axis_name,
                    qkv_layouts=qkv_layouts,
                    softmax_scale=softmax_scale,
                    fwd_params=cfg.fwd_params,
                    bwd_params=cfg.bwd_params,
                    mask_builder=mask_builder,
                    sliding_window=sliding_window,
                    chunk_size=chunk_size,
                    causal=causal,
                    fused_backward=fused_backward,
                )

            return jax.lax.cond(
                is_all_valid_dyn,
                _dense_cute_branch,
                _segmented_fallback_branch,
                (query, key, value, q_segment_ids, kv_segment_ids, q_positions, kv_positions),
            )

        impl = self.get_impl(cfg)
        return impl(
            query=query,
            key=key,
            value=value,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            q_positions=q_positions,
            kv_positions=kv_positions,
            softmax_aux=softmax_aux,
            logits_soft_cap=logits_soft_cap,
            bias=bias,
            attention_mask=attention_mask,
            sequence_parallelism_mesh_axis_name=sequence_parallelism_mesh_axis_name,
            qkv_layouts=qkv_layouts,
            softmax_scale=softmax_scale,
            fwd_params=cfg.fwd_params,
            bwd_params=cfg.bwd_params,
            mask_builder=mask_builder,
            sliding_window=sliding_window,
            chunk_size=chunk_size,
            causal=causal,
            fused_backward=fused_backward,
        )

    def heuristic_cfg_gpu(self, inv: Invocation[BlockSparseAttentionConfig, Array]) -> BlockSparseAttentionConfig:
        """Provide default GPU configuration based on invocation context.

        Defaults to native BHTD TileLang on NVIDIA GPUs when TileLang TVM-FFI
        is available (using Blackwell SM100-tuned tile sizes), falling back to
        Triton otherwise or when native Triton sequence parallelism is requested.

        Args:
            inv: Invocation object with arguments and metadata

        Returns:
            Default GPU configuration with block sizes
        """
        requested = inv.kwargs.get("platform", None) if inv is not None else None
        if requested == "xla":
            return BlockSparseAttentionConfig(
                fwd_params=FwdParams(q_blocksize=128, kv_blocksize=128, num_warps=None, num_stages=None),
                bwd_params=BwdParams(q_blocksize=128, kv_blocksize=128, num_warps=None, num_stages=None),
                platform="xla",
                backend="any",
            )

        # Native Triton SP only applies when sequence_parallelism_mesh_axis_name
        # actually shards a >1 mesh axis in non-Ulysses mode; a size-1 axis
        # (such as EasyDeL's default 6-axis mesh with sp=1) must not block CuTe/TileLang.
        sp_blocks_tilelang = _sp_blocks_native_gpu(inv)

        if not sp_blocks_tilelang and (
            (requested in (None, "auto") and _cute_fa4_blocksparse_eligible(inv, require_large_dim=True))
            or (requested == "cute" and _cute_fa4_blocksparse_eligible(inv, require_large_dim=False))
        ):
            return BlockSparseAttentionConfig(
                fwd_params=FwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2),
                bwd_params=BwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2),
                platform="cute",
                backend="gpu",
            )

        padding_only_fastpath = (
            not sp_blocks_tilelang
            and inv is not None
            and bool(inv.kwargs.get("padding_only", False))
            and inv.kwargs.get("q_segment_ids") is not None
            and inv.kwargs.get("kv_segment_ids") is not None
            and requested in (None, "auto", "cute")
            and _cute_fa4_blocksparse_eligible(inv, require_large_dim=(requested != "cute"), ignore_segments=True)
        )
        if padding_only_fastpath:
            q = inv.kwargs.get("query")
            v = inv.kwargs.get("value")
            head_dim_qk = int(q.shape[-1]) if (q is not None and getattr(q, "shape", None)) else 128
            head_dim_v = int(v.shape[-1]) if (v is not None and getattr(v, "shape", None)) else head_dim_qk
            if (head_dim_qk, head_dim_v) in ((192, 64), (192, 128), (256, 256)):
                fwd = FwdParams(q_blocksize=128, kv_blocksize=64, num_warps=8, num_stages=2)
                bwd = BwdParams(q_blocksize=64, kv_blocksize=128, num_warps=8, num_stages=2)
            else:
                fwd = FwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2)
                bwd = BwdParams(q_blocksize=64, kv_blocksize=128, num_warps=8, num_stages=2)
            return BlockSparseAttentionConfig(
                fwd_params=fwd,
                bwd_params=bwd,
                platform="auto" if requested in (None, "auto") else "cute",
                backend="gpu",
            )

        use_tilelang = requested in (None, "auto", "tilelang") and _tilelang_gpu_available() and not sp_blocks_tilelang
        if use_tilelang:
            q = inv.kwargs.get("query") if inv is not None else None
            v = inv.kwargs.get("value") if inv is not None else None
            head_dim_qk = int(q.shape[-1]) if (q is not None and getattr(q, "shape", None)) else 128
            head_dim_v = int(v.shape[-1]) if (v is not None and getattr(v, "shape", None)) else head_dim_qk
            dtype_name = str(getattr(q, "dtype", "bfloat16")) if q is not None else "bfloat16"
            is_low_prec = ("float16" in dtype_name) or ("bfloat16" in dtype_name)
            max_d = max(head_dim_qk, head_dim_v)
            if is_low_prec and head_dim_qk in (64, 128) and head_dim_v in (64, 128):
                fwd = FwdParams(
                    q_blocksize=128,
                    kv_blocksize=128,
                    num_warps=4 if head_dim_v == 64 else 8,
                    num_stages=2,
                )
                bwd = BwdParams(
                    q_blocksize=128 if max_d == 64 else 64,
                    kv_blocksize=128,
                    num_warps=8,
                    num_stages=2,
                )
            elif is_low_prec and (head_dim_qk, head_dim_v) in ((192, 64), (192, 128), (256, 256)):
                fwd = FwdParams(q_blocksize=128, kv_blocksize=64, num_warps=8, num_stages=2)
                bwd = BwdParams(q_blocksize=64, kv_blocksize=128, num_warps=8, num_stages=2)
            elif is_low_prec:
                fwd = FwdParams(q_blocksize=64, kv_blocksize=64, num_warps=4, num_stages=2)
                bwd = BwdParams(q_blocksize=32 if max_d > 128 else 64, kv_blocksize=64, num_warps=4, num_stages=2)
            else:
                fwd = FwdParams(q_blocksize=64, kv_blocksize=32, num_warps=4, num_stages=2)
                bwd = BwdParams(q_blocksize=32, kv_blocksize=32, num_warps=4, num_stages=2)
            return BlockSparseAttentionConfig(
                fwd_params=fwd,
                bwd_params=bwd,
                platform="tilelang",
                backend="gpu",
            )

        return BlockSparseAttentionConfig(
            fwd_params=FwdParams(
                q_blocksize=64,
                kv_blocksize=64,
                num_warps=4,
                num_stages=2,
            ),
            bwd_params=BwdParams(
                q_blocksize=32,
                kv_blocksize=32,
                num_warps=4,
                num_stages=2,
            ),
            platform="triton" if requested in (None, "auto") else str(requested),
            backend="gpu",
        )

    def heuristic_cfg_tpu(self, inv: Invocation[BlockSparseAttentionConfig, Array]) -> BlockSparseAttentionConfig:
        """Provide default configuration based on invocation context.

        Selects optimal block sizes based on sequence length and head dimension.

        Args:
            inv: Invocation object with arguments and metadata

        Returns:
            Default configuration with block sizes
        """

        return BlockSparseAttentionConfig(
            fwd_params=FwdParams(
                q_blocksize=128,
                kv_blocksize=128,
                num_warps=None,
                num_stages=None,
            ),
            bwd_params=BwdParams(
                q_blocksize=128,
                kv_blocksize=128,
                num_warps=None,
                num_stages=None,
            ),
            platform="pallas",
            backend="tpu",
        )

    def heuristic_cfg(self, inv: Invocation[BlockSparseAttentionConfig, Array]) -> BlockSparseAttentionConfig:
        """Provide default configuration based on invocation context.

        Selects optimal block sizes based on sequence length and head dimension.

        Args:
            inv: Invocation object with arguments and metadata

        Returns:
            Default configuration with block sizes
        """

        return BlockSparseAttentionConfig(
            fwd_params=FwdParams(
                q_blocksize=128,
                kv_blocksize=128,
                num_warps=None,
                num_stages=None,
            ),
            bwd_params=BwdParams(
                q_blocksize=128,
                kv_blocksize=128,
                num_warps=None,
                num_stages=None,
            ),
            platform="auto",
            backend="any",
        )

    def candidate_cfgs(self, inv: Invocation[BlockSparseAttentionConfig, Array]):
        """Generate candidate configurations for autotuning.

        Creates multiple block size configurations for benchmarking to find
        the optimal tiling parameters for the given input shapes.

        Args:
            inv: Invocation object with arguments and metadata

        Returns:
            Iterable of candidate configurations to test during autotuning

        Note:
            The autotuning system will benchmark each candidate and select
            the fastest one for the given input configuration.
        """

        block_configs = [(256, 256), (512, 512)]

        candidates = []
        for q_block, kv_block in block_configs:
            candidates.append(
                BlockSparseAttentionConfig(
                    fwd_params=FwdParams(
                        q_blocksize=q_block,
                        kv_blocksize=kv_block,
                        num_warps=4,
                        num_stages=2,
                    ),
                    bwd_params=BwdParams(
                        q_blocksize=q_block * 2,
                        kv_blocksize=kv_block * 2,
                        num_warps=4,
                        num_stages=2,
                    ),
                    platform="auto",
                    backend="any",
                )
            )

        return candidates

    def candidate_cfgs_gpu(self, inv: Invocation[BlockSparseAttentionConfig, Array]):
        """Generate GPU-optimized candidate configurations for autotuning (Triton).

        Heuristics:
        - q/kv blocks in {32, 64, 128, 256} depending on head_dim
        - If sliding_window is set, favor kv blocks ≲ window size (rounded)
        - num_warps: 2-8 based on head_dim and block sizes
        - num_stages: 2-4 (bigger when kv block is large)
        - Backward block sizes smaller to reduce register pressure
        """
        q = inv.kwargs["query"]
        k = inv.kwargs["key"]
        head_dim = int(q.shape[-1])
        q_len = int(q.shape[-2])
        k_len = int(k.shape[-2])
        dtype = q.dtype

        sliding_window = inv.kwargs.get("sliding_window", None)
        causal = bool(inv.kwargs.get("causal", True))
        requested = inv.kwargs.get("platform", None)

        # Inside an active JAX trace (jit/shard_map), Tuner.measure concretizes
        # tracers as tracers and falls back to non-jitted Python tracing without
        # GPU execution, picking whichever backend has the lowest Python trace
        # overhead (e.g. Triton) over Blackwell CuTe-FA4 / TileLang. Return the
        # heuristic directly when inputs are traced.
        if isinstance(q, jax.core.Tracer) and requested in (None, "auto", "cute", "tilelang", "triton"):
            return [self.heuristic_cfg_gpu(inv)]

        sp_blocks_native = _sp_blocks_native_gpu(inv)
        cute_ok = (not sp_blocks_native) and _cute_fa4_blocksparse_eligible(
            inv, require_large_dim=(requested in (None, "auto"))
        )
        cute_padding_ok = (
            (not sp_blocks_native)
            and (not cute_ok)
            and bool(inv.kwargs.get("padding_only", False))
            and inv.kwargs.get("q_segment_ids") is not None
            and inv.kwargs.get("kv_segment_ids") is not None
            and requested in (None, "auto", "cute")
            and _cute_fa4_blocksparse_eligible(
                inv,
                require_large_dim=(requested in (None, "auto")),
                ignore_segments=True,
            )
        )
        if requested in (None, "auto"):
            base_plats = (
                ("tilelang", "triton", "cuda", "xla")
                if (_tilelang_gpu_available() and not sp_blocks_native)
                else ("triton", "cuda", "xla")
            )
            platforms = ("cute", *base_plats) if cute_ok else base_plats
        else:
            platforms = (str(requested),)

        def window_total(sw):
            """Compute total window span from a sliding window specification."""
            if sw is None:
                return None
            if isinstance(sw, int):
                right = 0 if causal else sw
                return sw + right + 1
            wl, wr = sw
            return wl + wr + 1

        win = window_total(sliding_window)

        smem_limit = int(os.getenv("EJKERNEL_TRITON_SMEM_LIMIT", str(99 * 1024)))

        block_headdim = max(1 << max(4, math.ceil(math.log2(max(1, head_dim)))), 16)
        elem_bytes = 2 if dtype in (jnp.float16, jnp.bfloat16) else 4

        def smem_est_bytes(qb: int, kb: int, num_stages: int) -> int:
            """Estimate shared memory usage in bytes for given block sizes and stages."""
            kv_bytes = 2 * kb * block_headdim * elem_bytes

            q_bytes = int(0.5 * qb * block_headdim * elem_bytes)
            base = kv_bytes + q_bytes

            stage_factor = 1.0 + 0.5 * max(0, num_stages - 2)

            fudge = 3.0
            return int(base * stage_factor * fudge)

        if head_dim <= 64:
            q_opts = [32, 64, 128]
        elif head_dim <= 128:
            q_opts = [32, 64, 128]
        elif head_dim <= 192:
            q_opts = [32, 64, 128]
        else:
            q_opts = [32, 64, 128]

        base_kv = [32, 64, 128, 256]
        if win is not None:
            target = max(32, min(256, 1 << (int(math.log2(max(32, win))) if win > 0 else 5)))
            kv_opts = sorted(set([32, 64, min(128, target), min(256, target)]))
        else:
            kv_opts = base_kv

        if k_len < 128:
            kv_opts = [x for x in kv_opts if x <= 128] or [64, 128]
        if q_len < 128:
            q_opts = [x for x in q_opts if x <= 128] or [64, 128]

        def pick_warps_stages(qb: int, kb: int, dh: int) -> tuple[int, int]:
            """Select num_warps and num_stages based on block sizes and head dim."""
            if dh <= 64:
                warps = 2 if max(qb, kb) <= 64 else 4
            elif dh <= 128:
                warps = 4 if max(qb, kb) <= 128 else 8
            else:
                warps = 8 if max(qb, kb) >= 128 else 4

            if kb >= 256:
                stages = 3
            elif kb >= 128:
                stages = 2
            else:
                stages = 2
            return warps, stages

        def bwd_block(x: int, cap: int = 128) -> int:
            """Compute backward block size from a forward block size."""
            return max(32, min(cap, x // 2 if x >= 64 else x))

        hv_pairs = []
        preferred = [(32, 64), (64, 64), (64, 128), (128, 64)]
        if win is not None:
            preferred.insert(0, (32, min(128, max(64, win))))
        for qb, kb in preferred:
            if qb in q_opts and kb in kv_opts:
                hv_pairs.append((qb, kb))

        grid_pairs = []
        for qb in q_opts:
            for kb in kv_opts:
                if (qb, kb) not in hv_pairs:
                    grid_pairs.append((qb, kb))

        max_candidates = 18
        pairs = []
        seen = set()
        for qb, kb in hv_pairs + grid_pairs:
            if (qb, kb) in seen:
                continue
            w, s = pick_warps_stages(qb, kb, head_dim)
            if smem_est_bytes(qb, kb, s) <= smem_limit:
                seen.add((qb, kb))
                pairs.append((qb, kb, w, s))
                if len(pairs) >= max_candidates:
                    break

        if not pairs:
            qb, kb = 32, 64
            w, s = pick_warps_stages(qb, kb, head_dim)
            pairs = [(qb, kb, w, s)]

        configs: list[BlockSparseAttentionConfig] = []
        if "cute" in platforms and cute_ok:
            configs.append(
                BlockSparseAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2),
                    bwd_params=BwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2),
                    platform="cute",
                    backend="gpu",
                )
            )
        elif cute_padding_ok:
            configs.append(
                BlockSparseAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=128, kv_blocksize=64, num_warps=8, num_stages=2),
                    bwd_params=BwdParams(q_blocksize=64, kv_blocksize=128, num_warps=8, num_stages=2),
                    platform="auto" if requested in (None, "auto") else "cute",
                    backend="gpu",
                )
            )
        if "tilelang" in platforms and (has_tilelang_ffi_support() or requested == "tilelang"):
            v = inv.kwargs.get("value")
            head_dim_v = int(v.shape[-1]) if (v is not None and getattr(v, "shape", None)) else head_dim
            is_low_prec = dtype in (jnp.float16, jnp.bfloat16)
            if is_low_prec and head_dim in (64, 128) and head_dim_v in (64, 128):
                tl_specs = (
                    (
                        128,
                        128,
                        4 if head_dim_v == 64 else 8,
                        2,
                        128 if max(head_dim, head_dim_v) == 64 else 64,
                        128,
                        8,
                        2,
                    ),
                    (
                        128,
                        64,
                        4 if head_dim_v == 64 else 8,
                        2,
                        128 if max(head_dim, head_dim_v) == 64 else 64,
                        128,
                        8,
                        2,
                    ),
                )
            elif is_low_prec:
                tl_specs = (
                    (64, 64, 4, 2, 64 if max(head_dim, head_dim_v) <= 128 else 32, 64, 4, 2),
                    (64, 128, 4, 2, 32, 64, 4, 2),
                )
            else:
                tl_specs = ((64, 32, 4, 2, 32, 32, 4, 2), (32, 32, 4, 2, 32, 32, 4, 2))
            for fqb, fkb, fw, fs, bqb, bkb, bw, bs in tl_specs:
                configs.append(
                    BlockSparseAttentionConfig(
                        fwd_params=FwdParams(q_blocksize=fqb, kv_blocksize=fkb, num_warps=fw, num_stages=fs),
                        bwd_params=BwdParams(q_blocksize=bqb, kv_blocksize=bkb, num_warps=bw, num_stages=bs),
                        platform="tilelang",
                        backend="gpu",
                    )
                )
        if "triton" in platforms:
            for qb, kb, w, s in pairs:
                configs.append(
                    BlockSparseAttentionConfig(
                        fwd_params=FwdParams(
                            q_blocksize=qb,
                            kv_blocksize=kb,
                            num_warps=w,
                            num_stages=s,
                        ),
                        bwd_params=BwdParams(
                            q_blocksize=bwd_block(qb),
                            kv_blocksize=bwd_block(kb),
                            num_warps=w,
                            num_stages=max(2, s - 0),
                        ),
                        platform="triton",
                        backend="gpu",
                    )
                )
        for platform, backend, max_platform_candidates in (
            ("cuda", "gpu", 4),
            ("xla", "any", 4),
        ):
            if platform not in platforms:
                continue
            for qb, kb, w, s in pairs[:max_platform_candidates]:
                configs.append(
                    BlockSparseAttentionConfig(
                        fwd_params=FwdParams(
                            q_blocksize=qb,
                            kv_blocksize=kb,
                            num_warps=w,
                            num_stages=s,
                        ),
                        bwd_params=BwdParams(
                            q_blocksize=bwd_block(qb),
                            kv_blocksize=bwd_block(kb),
                            num_warps=w,
                            num_stages=max(2, s),
                        ),
                        platform=platform,
                        backend=backend,
                    )
                )
        return configs

    def candidate_cfgs_tpu(self, inv: Invocation[BlockSparseAttentionConfig, Array]):
        """Generate TPU-optimized candidate configurations for autotuning (Pallas)."""
        q = inv.kwargs["query"]
        k = inv.kwargs["key"]
        q_len = int(q.shape[-2])
        k_len = int(k.shape[-2])

        sliding_window = inv.kwargs.get("sliding_window", None)
        causal = bool(inv.kwargs.get("causal", True))

        def win_span(sw):
            """Compute total window span from a sliding window specification."""
            if sw is None:
                return None
            if isinstance(sw, int):
                right = 0 if causal else sw
                return sw + right + 1
            wl, wr = sw
            return wl + wr + 1

        def nearest_128_from_set(x: int, allowed=(128, 256, 512, 1024)) -> int:
            """Return the allowed value nearest to x, breaking ties by smallest."""
            return min(allowed, key=lambda v: (abs(v - x), v))

        allowed = (128, 256, 512, 1024)
        win = win_span(sliding_window)

        q_opts = [b for b in allowed if b <= max(128, q_len)] or [128]
        kv_opts = [b for b in allowed if b <= max(128, k_len)] or [128]

        if win is not None:
            t = nearest_128_from_set(max(128, min(1024, win)), allowed)
            kv_opts = sorted(set([*kv_opts, t, min(1024, 2 * t)]))

        q_opts = sorted(set(q_opts))
        kv_opts = sorted(set(kv_opts))

        def bwd_tile(x: int) -> int:
            """Compute backward tile size from a forward tile size."""
            return 128 if x <= 256 else 256

        hv_pairs: list[tuple[int, int]] = []
        if win is not None:
            t = nearest_128_from_set(max(128, min(1024, win)), allowed)
            for qb in (128, 256):
                if qb in q_opts and t in kv_opts:
                    hv_pairs.append((qb, t))
            if 2 * t <= 1024 and (128 in q_opts) and (2 * t in kv_opts):
                hv_pairs.append((128, 2 * t))
        hv_pairs += [(128, 128), (128, 256), (256, 256), (256, 512)]

        hv_pairs = [(qb, kb) for (qb, kb) in hv_pairs if qb in q_opts and kb in kv_opts]

        grid_pairs = []
        for qb in q_opts:
            for kb in kv_opts:
                if (qb, kb) not in hv_pairs:
                    grid_pairs.append((qb, kb))

        max_candidates = 16
        pairs: list[tuple[int, int]] = []
        seen = set()
        for qb, kb in hv_pairs + grid_pairs:
            if (qb, kb) in seen:
                continue
            seen.add((qb, kb))
            pairs.append((qb, kb))
            if len(pairs) >= max_candidates:
                break

        configs: list[BlockSparseAttentionConfig] = []
        for qb, kb in pairs:
            configs.append(
                BlockSparseAttentionConfig(
                    fwd_params=FwdParams(
                        q_blocksize=qb,
                        kv_blocksize=kb,
                        num_warps=None,
                        num_stages=None,
                    ),
                    bwd_params=BwdParams(
                        q_blocksize=bwd_tile(qb),
                        kv_blocksize=bwd_tile(kb),
                        num_warps=None,
                        num_stages=None,
                    ),
                    platform="pallas",
                    backend="tpu",
                )
            )
        configs.extend(self.candidate_cfgs_xla(inv)[:4])
        return configs

    def candidate_cfgs_xla(self, inv: Invocation[BlockSparseAttentionConfig, Array]):
        """Generate XLA-optimized candidate configurations for autotuning.

        Produces block-size combinations in the range 128-1024 suitable for XLA
        compilation. Sliding window, sequence lengths, and causal mode are used
        to narrow the search space.

        Args:
            inv: Invocation object with arguments and metadata.

        Returns:
            List of BlockSparseAttentionConfig candidates for autotuning.
        """
        q = inv.kwargs["query"]
        k = inv.kwargs["key"]
        q_len = int(q.shape[-2])
        k_len = int(k.shape[-2])

        sliding_window = inv.kwargs.get("sliding_window", None)
        causal = bool(inv.kwargs.get("causal", True))

        def win_span(sw):
            """Compute total window span from a sliding window specification."""
            if sw is None:
                return None
            if isinstance(sw, int):
                right = 0 if causal else sw
                return sw + right + 1
            wl, wr = sw
            return wl + wr + 1

        def nearest_128_from_set(x: int, allowed=(128, 256, 512, 1024)) -> int:
            """Return the allowed value nearest to x, breaking ties by smallest."""
            return min(allowed, key=lambda v: (abs(v - x), v))

        allowed = (128, 256, 512, 1024)
        win = win_span(sliding_window)

        q_opts = [b for b in allowed if b <= max(128, q_len)] or [128]
        kv_opts = [b for b in allowed if b <= max(128, k_len)] or [128]

        if win is not None:
            t = nearest_128_from_set(max(128, min(1024, win)), allowed)
            kv_opts = sorted(set([*kv_opts, t, min(1024, 2 * t)]))

        q_opts = sorted(set(q_opts))
        kv_opts = sorted(set(kv_opts))

        def bwd_tile(x: int) -> int:
            """Compute backward tile size from a forward tile size."""
            return 128 if x <= 256 else 256

        hv_pairs: list[tuple[int, int]] = []
        if win is not None:
            t = nearest_128_from_set(max(128, min(1024, win)), allowed)
            for qb in (128, 256):
                if qb in q_opts and t in kv_opts:
                    hv_pairs.append((qb, t))
        hv_pairs += [(128, 128), (128, 256), (256, 256), (256, 128)]
        hv_pairs = [(qb, kb) for (qb, kb) in hv_pairs if qb in q_opts and kb in kv_opts]

        grid_pairs = []
        for qb in q_opts:
            for kb in kv_opts:
                if (qb, kb) not in hv_pairs:
                    grid_pairs.append((qb, kb))

        max_candidates = 12
        pairs: list[tuple[int, int]] = []
        seen = set()
        for qb, kb in hv_pairs + grid_pairs:
            if (qb, kb) in seen:
                continue
            seen.add((qb, kb))
            pairs.append((qb, kb))
            if len(pairs) >= max_candidates:
                break

        configs: list[BlockSparseAttentionConfig] = []
        for qb, kb in pairs:
            configs.append(
                BlockSparseAttentionConfig(
                    fwd_params=FwdParams(
                        q_blocksize=qb,
                        kv_blocksize=kb,
                        num_warps=None,
                        num_stages=None,
                    ),
                    bwd_params=BwdParams(
                        q_blocksize=bwd_tile(qb),
                        kv_blocksize=bwd_tile(kb),
                        num_warps=None,
                        num_stages=None,
                    ),
                    platform="xla",
                    backend="any",
                )
            )
        return configs

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_shard_map_tpu = candidate_cfgs_tpu
    candidate_cfgs_shard_map_xla = candidate_cfgs_xla


def _position_offset_mask_builder(
    q_len: int,
    kv_len: int,
    num_heads: int,
    head_idx: int,
    num_reps: int,
    *,
    causal: bool,
    sliding_window: int | tuple[int, int] | None,
) -> "Mask":
    """Pallas TPU block mask for queries that continue a key/value prefix (``q_len != kv_len``).

    The kernel's default causal triangle and window are top-left aligned (query row ``i`` sees key
    column ``j <= i``). Queries that continue a prefix sit at absolute positions offset by
    ``kv_len - q_len``, so the triangle and window are shifted by that offset (bottom-right
    alignment); :func:`_position_offset_consistent` checks the positions actually follow it.
    """
    from ejkernel.kernels._pallas.tpu.blocksparse_attention._masks import CausalMask, LocalMask

    offset = kv_len - q_len
    if sliding_window is not None:
        if isinstance(sliding_window, int):
            # An int is a window *size* (HF convention): the query plus its ``W - 1`` neighbours.
            left_window = right_window = max(sliding_window - 1, 0)
        else:
            left_window, right_window = sliding_window
        if causal:
            right_window = 0 if right_window is None else min(right_window, 0)
        return LocalMask(shape=(q_len, kv_len), window_size=(left_window, right_window), offset=offset)
    if causal:
        return CausalMask((q_len, kv_len), offset=offset)
    return None


@functools.lru_cache(maxsize=64)
def _cached_position_offset_mask_builder(causal: bool, sliding_window: int | tuple[int, int] | None):
    """One stable builder object per (causal, window), so the jitted kernel's static-arg cache hits."""
    return functools.partial(_position_offset_mask_builder, causal=causal, sliding_window=sliding_window)


def _position_offset_consistent(
    q_segment_ids: Int[Array, "..."],
    kv_segment_ids: Int[Array, "..."],
    q_positions: Int[Array, "batch seq_len"],
    kv_positions: Int[Array, "batch kv_len"],
) -> Bool[Array, "batch"]:
    """Per batch row: do the valid tokens' positions follow the bottom-right index alignment?

    True when ``q_pos[i] - i - (kv_len - q_len)`` and ``kv_pos[j] - j`` take one common value over
    every valid (segment id >= 0) query and key/value token of the row, in which case
    ``kv_pos <= q_pos`` is exactly ``j <= i + (kv_len - q_len)``.
    """
    if q_segment_ids.ndim == 3:
        q_segment_ids = q_segment_ids[:, 0, :]
    if kv_segment_ids.ndim == 3:
        kv_segment_ids = kv_segment_ids[:, 0, :]
    q_len = q_positions.shape[-1]
    kv_len = kv_positions.shape[-1]
    q_base = q_positions.astype(jnp.int32) - jnp.arange(q_len, dtype=jnp.int32) - (kv_len - q_len)
    kv_base = kv_positions.astype(jnp.int32) - jnp.arange(kv_len, dtype=jnp.int32)
    big = jnp.iinfo(jnp.int32).max
    q_valid = q_segment_ids >= 0
    kv_valid = kv_segment_ids >= 0
    lo = jnp.minimum(
        jnp.min(jnp.where(q_valid, q_base, big), axis=-1), jnp.min(jnp.where(kv_valid, kv_base, big), axis=-1)
    )
    hi = jnp.maximum(
        jnp.max(jnp.where(q_valid, q_base, -big), axis=-1), jnp.max(jnp.where(kv_valid, kv_base, -big), axis=-1)
    )
    return hi <= lo


def _resolves_to_pallas_tpu(platform, cfg: BlockSparseAttentionConfig | None) -> bool:
    """Whether the call is routed to the Pallas TPU backend (whose mask builders take five ints)."""
    requested = platform if platform is not None else (cfg.platform if cfg is not None else "auto")
    try:
        return detect_platform("blocksparse_attention", requested) == Platform.PALLAS
    except Exception:
        return False


_executor: Executor[BlockSparseAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=True,
        ),
        tuner=Tuner(warmup=5, iters=100),
        persistent=PersistentCache("blocksparse", cfg_type=BlockSparseAttentionConfig),
    ),
)


def blocksparse_attention(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch kv_num_heads kv_len head_dim"],
    value: Float[Array, "batch kv_num_heads kv_len vhead_dim"],
    softmax_aux: Float[Array, "..."] | None = None,
    bias: Float[Array, "batch num_heads seq_len kv_len"] | None = None,
    *,
    mask_info: MaskInfo | None = None,
    attention_mask: (
        Bool[Array, "batch num_heads_or_1 seq_len kv_len"] | Int[Array, "batch num_heads_or_1 seq_len kv_len"] | None
    ) = None,
    sequence_parallelism_mesh_axis_name: str | None = None,
    logits_soft_cap: float | None = None,
    qkv_layouts: tuple["SparseMask"] | None = None,
    softmax_scale: float | None = None,
    mask_builder: typing.Callable[[int, int, int, int, int], "Mask"] | typing.Callable[[], "SparseMask"] | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    chunk_size: int | None = None,
    causal: bool = True,
    fused_backward: bool = False,
    purify: bool = False,
    platform: typing.Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: BlockSparseAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
    sequence_axis_name: str | None = None,
) -> Float[Array, "batch num_heads seq_len vhead_dim"]:
    """Execute block-sparse attention with automatic optimization.

    Performs efficient attention computation over sparse block patterns,
    significantly reducing memory and computation compared to dense attention
    while maintaining flexibility through custom mask builders.

    Args:
        query: Query tensor [batch, num_heads, seq_len, head_dim].
        key: Key tensor [batch, kv_num_heads, kv_len, head_dim].
        value: Value tensor [batch, kv_num_heads, kv_len, vhead_dim].
        softmax_aux: Optional attention-sink logits
            [num_sinks] added before softmax.
        bias: Optional additive bias [batch, num_heads, seq_len, kv_len].
        mask_info: Optional ``MaskInfo`` container; segment IDs and position
            arrays are extracted from it.  When ``mesh``/``in_specs``/
            ``out_specs`` are all provided, ``attention_mask`` is ignored
            (not supported in shard_map mode).
        attention_mask: Optional dense boolean/integer attention mask
            [batch, num_heads_or_1, seq_len, kv_len]. Not supported in
            shard_map mode; pass ``bias``/``mask_builder`` instead.
        sequence_parallelism_mesh_axis_name: Name of the sequence-parallel
            mesh axis for Splash (Pallas TPU) inter-device attention.
        logits_soft_cap: Soft cap applied to logits as
            ``cap * tanh(logits / cap)`` (Gemma-2 style).
        qkv_layouts: Pre-computed ``SparseMask`` layouts for the Triton
            backend.  When None the mask is built on-the-fly from
            ``mask_builder``.
        softmax_scale: Scale factor for attention logits
            (default: 1/sqrt(head_dim)).
        mask_builder: Callable that defines the sparse block pattern.
            On Triton: ``() -> SparseMask``.
            On Pallas TPU: ``(q_idx, k_idx, q_size, k_size, window) -> Mask``.
        sliding_window: Symmetric window (int) or asymmetric ``(left, right)``
            tuple for local attention.
        chunk_size: Unified query/key chunk size passed directly to the
            backend; overrides block sizes from ``cfg.fwd_params``.
        causal: Apply causal masking (default: True).
        fused_backward: Use fused VJP kernel (default: False).
        purify: Zero out output positions where ``q_segment_ids < 0``
            (i.e. padding positions).  Applied after the kernel returns.
        platform: Force a specific platform (``"triton"``, ``"pallas"``,
            ``"cuda"``, ``"xla"``, or ``"auto"``).
        cfg: Optional ``BlockSparseAttentionConfig`` override.
        mesh: JAX device mesh for ``shard_map`` distributed execution.
        in_specs: Input partition specs for ``shard_map``; must have the
            same length as the positional call arguments (see source for
            the exact order).
        out_specs: Output partition spec for ``shard_map``.

    Returns:
        Attention output [batch, num_heads, seq_len, vhead_dim].

    Example:
        >>> from ejkernel.modules.operations import blocksparse_attention
        >>>
        >>> # Causal attention with default dense fallback
        >>> output = blocksparse_attention(query, key, value, causal=True)
        >>>
        >>> # Sparse local + global pattern (Triton)
        >>> from ejkernel.kernels._triton.blocksparse_attention._mask import SparseMask
        >>> def build_mask():
        ...     return SparseMask(...)  # your pattern here
        >>> output = blocksparse_attention(
        ...     query, key, value,
        ...     mask_builder=build_mask,
        ...     sliding_window=256,
        ...     platform="triton",
        ... )

    Note:
        Block-sparse attention is particularly effective for long document
        processing where full attention is prohibitive and attention patterns
        have known locality structure (e.g., Longformer, BigBird).
    """

    if (
        sequence_axis_name is not None
        and sequence_parallelism_mesh_axis_name is not None
        and sequence_axis_name != sequence_parallelism_mesh_axis_name
    ):
        raise ValueError(
            f"Conflicting sequence axis names: sequence_axis_name={sequence_axis_name!r} vs "
            f"sequence_parallelism_mesh_axis_name={sequence_parallelism_mesh_axis_name!r}."
        )
    effective_sp_axis = sequence_axis_name or sequence_parallelism_mesh_axis_name

    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"

    q_segment_ids = None
    kv_segment_ids = None
    q_positions = None
    kv_positions = None
    q_mask = None
    position_offset_check = None

    if (
        mask_info is not None
        and mask_builder is None
        and qkv_layouts is None
        and chunk_size is None
        and (causal or sliding_window is not None)
        and query.shape[2] != key.shape[2]
        and mask_info.uses_position_causality()
        and _resolves_to_pallas_tpu(platform, cfg)
    ):
        # Queries continuing a key/value prefix (q_len != kv_len) with explicit positions: the
        # Pallas TPU kernel's default triangle/window are top-left aligned by index. Shift them by
        # ``kv_len - q_len`` (bottom-right), and poison rows whose positions do not follow that
        # alignment instead of silently attending to the wrong keys. Execution is pinned to the
        # Pallas backend so the selector cannot run an XLA config (which masks by positions and
        # would be correct) and still have its rows poisoned.
        if isinstance(sliding_window, list):
            sliding_window = tuple(sliding_window)
        if method == "shard_map":
            # The offset is derived from the shard-local lengths, so the sequence axes must not be split.
            for name, spec in (("query", in_specs[0]), ("key", in_specs[1])):
                axes = spec[2] if spec is not None and len(spec) > 2 else None
                axes = () if axes is None else (axes if isinstance(axes, tuple) else (axes,))
                if math.prod(int(mesh.shape[a]) for a in axes) != 1:
                    raise NotImplementedError(
                        "Pallas TPU blocksparse_attention with explicit q/kv positions and q_len != kv_len "
                        f"does not support a sharded {name} sequence axis ({spec})."
                    )
        platform = "pallas"
        mask_builder = _cached_position_offset_mask_builder(bool(causal), sliding_window)
        position_offset_check = _position_offset_consistent(
            mask_info._q_segment_ids,
            mask_info._kv_segment_ids,
            mask_info.q_positions,
            mask_info.kv_positions,
        )

    local_mask_info = None
    is_padding_only_dense_candidate = False
    is_trivial_all_valid = (
        mask_info is not None
        and mask_info._attention_mask is None
        and getattr(mask_info, "all_valid", False)
        and not mask_info.causal_mask_baked_in
        and not mask_info.sliding_window_baked_in
        and not mask_info.chunked_mask_baked_in
        and not mask_info.token_type_ids_baked_in
        and mask_info.q_positions is None
        and mask_info.kv_positions is None
        and query.shape[2] == key.shape[2]
    )
    if mask_info is not None and not is_trivial_all_valid:
        # Operate on a shallow copy so lazy derivation of segment IDs, positions, or
        # masks never mutates the caller's MaskInfo in place (mutating ``_attention_mask``
        # or positions would flip ``uses_position_causality()`` on subsequent reuse).
        local_mask_info = mask_info.replace()
        q_segment_ids, kv_segment_ids = local_mask_info.get_or_compute_segment_ids()
        q_ids_for_mask = q_segment_ids
        if q_ids_for_mask is not None and q_ids_for_mask.ndim == 3:
            q_ids_for_mask = q_ids_for_mask[:, 0, :]
        if q_ids_for_mask is not None:
            q_mask = q_ids_for_mask >= 0

        is_padding_only_dense_candidate = bool(
            getattr(mask_info, "padding_only", False)
            and mask_info._attention_mask is None
            and not mask_info.causal_mask_baked_in
            and not mask_info.sliding_window_baked_in
            and not mask_info.chunked_mask_baked_in
            and not mask_info.token_type_ids_baked_in
            and mask_info.q_positions is None
            and mask_info.kv_positions is None
            and q_segment_ids is not None
            and kv_segment_ids is not None
            and getattr(q_segment_ids, "ndim", 0) == 2
            and getattr(kv_segment_ids, "ndim", 0) == 2
            and query.shape[2] == key.shape[2]
        )

        if q_positions is None or kv_positions is None:
            mask_q_pos, mask_kv_pos = local_mask_info.get_or_compute_positions()
            if q_positions is None:
                q_positions = mask_q_pos
            if kv_positions is None:
                kv_positions = mask_kv_pos

        if method is None and attention_mask is None:
            if local_mask_info._attention_mask is not None:
                attention_mask = local_mask_info._attention_mask
            elif q_segment_ids is None or kv_segment_ids is None:
                attention_mask = local_mask_info.get_or_compute_attention_mask()

    if method == "shard_map":
        if attention_mask is not None:
            raise NotImplementedError(
                "`attention_mask` is not supported for shard_map blocksparse_attention; "
                "pass `bias`/`mask_builder` instead."
            )
        if local_mask_info is None:
            in_specs = (*in_specs, None, None, None, None)
        else:
            sp_active, _ = is_sequence_sharded(mesh, in_specs[0], seq_axis=2, sequence_axis_name=effective_sp_axis)
            mask_sp = bool(sp_active and local_mask_info.sequence_axis_name == effective_sp_axis)
            shardings = local_mask_info.get_shardings(mask_sp, mesh=mesh)
            in_specs = (
                *in_specs,
                shardings.q_segment_ids,
                shardings.kv_segment_ids,
                shardings.q_positions,
                shardings.kv_positions,
            )

    run_kwargs = dict(
        query=query,
        key=key,
        value=value,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        q_positions=q_positions,
        kv_positions=kv_positions,
        softmax_aux=softmax_aux,
        logits_soft_cap=logits_soft_cap,
        bias=bias,
        sequence_parallelism_mesh_axis_name=effective_sp_axis,
        qkv_layouts=qkv_layouts,
        softmax_scale=softmax_scale,
        mask_builder=mask_builder,
        sliding_window=sliding_window,
        chunk_size=chunk_size,
        causal=causal,
        fused_backward=fused_backward,
        platform=platform,
    )
    if method is None:
        run_kwargs["attention_mask"] = attention_mask
    if is_padding_only_dense_candidate:
        run_kwargs["padding_only"] = True

    out = _executor(
        BlockSparseAttention(),
        **run_kwargs,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )

    if position_offset_check is not None:
        out = jnp.where(position_offset_check[:, None, None, None], out, jnp.asarray(jnp.nan, out.dtype))

    if q_mask is not None and purify:
        out = out * q_mask[:, None, :, None].astype(out.dtype)

    return out
