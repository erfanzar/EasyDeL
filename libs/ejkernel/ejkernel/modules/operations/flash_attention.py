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


"""Flash Attention module with automatic optimization.

This module implements Flash Attention, a memory-efficient attention mechanism
that uses tiling and recomputation to achieve O(N) memory complexity instead
of the standard O(N²) for sequence length N.

Key features of Flash Attention:
    - Memory-efficient: Uses tiling to process attention in blocks
    - IO-aware: Minimizes HBM (high bandwidth memory) accesses
    - Exact: Produces numerically identical results to standard attention
    - Fast: Often faster than standard attention despite recomputation

The algorithm works by:
    1. Splitting Q, K, V into blocks along sequence dimension
    2. Computing attention block-by-block with on-the-fly softmax
    3. Using online softmax correction for numerical stability
    4. Fusing operations to minimize memory transfers

Supports:
    - Causal and non-causal masking
    - Variable sequence lengths via cumulative sequence lengths
    - Dropout (during training)
    - Sliding window attention
    - Multi-query and grouped-query attention patterns
    - Attention biasing and soft capping

Mathematical formulation:
    Standard: Attention(Q,K,V) = softmax(QK^T/√d)V
    Flash: Same output, but computed in O(N) memory via tiling

Reference:
    FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
    (Dao et al., 2022) https://arxiv.org/abs/2205.14135
"""

from __future__ import annotations

import math
import os
from typing import Literal

from jax import lax, shard_map
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, DTypeLike, Float, Int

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
    resolve_splash_block_size,
    slice_softmax_aux_for_rank,
    spec_uses_axis,
    ulysses_4d_pairwise_to_full_seq,
    ulysses_secondary_tuple_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import FlashAttentionConfig

PagedKV = Float[Array, "num_blocks block_size num_kv_heads head_dim"]
DenseKV = Float[Array, "batch seq_len_k num_kv_heads head_dim"]
BlockTables = Int[Array, "batch max_blocks"]

# Additive logit for keys hidden by a position-aware mask folded into the bias. Finite (so a fully
# masked padding row stays finite) and far below any real logit even after softmax scaling.
_POSITION_MASK_VALUE = -1e30


class FlashAttention(Kernel[FlashAttentionConfig, Array]):
    """Flash Attention with custom optimization logic.

    Memory-efficient exact attention with O(N) memory complexity.
    Supports causal masking, dropout, sliding windows, and variable-length sequences.

    Features:
        - Automatic platform/backend selection (Triton/Pallas/XLA)
        - Configuration caching for consistent performance
        - Optional autotuning to find optimal implementation
        - Custom gradient support for efficient backpropagation
        - Support for variable-length sequences via cumulative sequence lengths
        - Sliding window attention for local attention patterns
        - Logits soft capping for numerical stability

    Example:
        >>> from ejkernel.modules import FlashAttention, create_default_executor
        >>>
        >>>
        >>> executor = create_default_executor()
        >>> attn = FlashAttention()
        >>>
        >>>
        >>> output = executor(attn, query, key, value, causal=True, softmax_scale=0.125)
        >>>
        >>>
        >>> output = executor(
        ...     attn, query, key, value,
        ...     cum_seqlens_q=cu_seqlens_q,
        ...     cum_seqlens_k=cu_seqlens_k
        ... )
        >>>
        >>>
        >>> output = executor(attn, query, key, value, sliding_window=(256, 256))
    """

    version = "2"
    prefer_cute_override: bool = False

    def __init__(self):
        """Initialize Flash Attention module."""
        super().__init__(op_id="flash_attention")

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch seq_len_q num_heads head_dim"],
        key: DenseKV | PagedKV,
        value: DenseKV | PagedKV,
        attention_mask: (
            Bool[Array, "batch num_heads_or_1 seq_len_q seq_len_k"]
            | Int[Array, "batch num_heads_or_1 seq_len_q seq_len_k"]
            | None
        ) = None,
        bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
        softmax_scale: float | None = None,
        dropout_prob: float = 0.0,
        causal: bool = False,
        dropout_seed: int | None = None,
        cum_seqlens_q: Int[Array, "batch_plus_one"] | None = None,
        cum_seqlens_k: Int[Array, "batch_plus_one"] | None = None,
        block_tables: BlockTables | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "num_sinks"] | None = None,
        normalize_output: bool = True,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        logits_dtype: DTypeLike = jnp.float32,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        q_segment_ids: Int[Array, "batch seq_len_q"] | None = None,
        kv_segment_ids: Int[Array, "batch seq_len_k"] | None = None,
        cfg: FlashAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
        sequence_axis_name: str | None = None,
    ):
        """Create a shard_map wrapper specifically for flash attention.

        Args:
            query, key, value: Input tensors to be sharded
            mesh: JAX device mesh
            in_specs: Input partition specs (for q, k, v, and optionally mask/bias)
            out_specs: Output partition spec
            sequence_axis_name: Optional mesh axis name for Ulysses ``all_to_all``
                sequence parallelism when inputs are sharded along sequence dim 1.
            All other args: Flash attention parameters to be fixed via partial

        Returns:
            Tuple of (shard_map_fn, call_args)
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        call_args = (
            query,
            key,
            value,
            bias,
            softmax_aux,
            cum_seqlens_q,
            cum_seqlens_k,
            attention_mask,
            block_tables,
            q_segment_ids,
            kv_segment_ids,
        )
        assert len(in_specs) == len(call_args), f"in_specs length {len(in_specs)} != call_args length {len(call_args)}"

        active_cfg = cfg or self.heuristic_cfg(None)
        if isinstance(active_cfg, dict):
            active_cfg = FlashAttentionConfig.from_dict(active_cfg)

        use_sp, sp_size = validate_sequence_sharding(
            "flash_attention",
            mesh,
            in_specs[0],
            seq_axis=1,
            sequence_axis_name=sequence_axis_name,
        )
        plan = None
        hybrid_plan = None
        hybrid_q_sequences = None
        hybrid_chunk_len = 0
        local_q_heads = 0
        req_plat = platform or active_cfg.platform
        resolved_platform = detect_platform("flash_attention", req_plat)
        splash_feature_ok = (
            resolved_platform == Platform.PALLAS
            and bias is None
            and attention_mask is None
            and block_tables is None
            and cum_seqlens_q is None
            and cum_seqlens_k is None
            and dropout_prob == 0.0
            and normalize_output
            and (precision in (lax.Precision.DEFAULT, "default") or (isinstance(precision, int) and int(precision) == 0))
            and jnp.dtype(logits_dtype) == jnp.float32
        )
        if use_sp:
            assert sequence_axis_name is not None
            if block_tables is not None:
                raise ValueError("flash_attention Ulysses sequence parallelism does not support paged block_tables.")
            if cum_seqlens_q is not None or cum_seqlens_k is not None:
                raise NotImplementedError(
                    "flash_attention Ulysses sequence parallelism does not support packed cum_seqlens."
                )
            if not spec_uses_axis(out_specs, 1, sequence_axis_name):
                raise ValueError(
                    f"flash_attention sequence-parallel execution requires out_specs[1] to shard on "
                    f"{sequence_axis_name!r}, got {out_specs}."
                )
            local_q_heads = local_head_count(int(query.shape[2]), mesh, in_specs[0], head_axis=2)
            local_kv_heads = local_head_count(int(key.shape[2]), mesh, in_specs[1], head_axis=2)
            plan = plan_ulysses_heads(local_q_heads, local_kv_heads, sp_size, sequence_axis_name)
            if plan is None and splash_feature_ok:
                resolved_hybrid = resolve_pallas_hybrid_plan(
                    local_q_heads,
                    local_kv_heads,
                    sp_size,
                    sequence_axis_name,
                    total_q_len=int(query.shape[1]),
                    total_kv_len=int(key.shape[1]),
                    head_dim_qk=int(query.shape[3]),
                    head_dim_v=int(value.shape[3]),
                )
                if resolved_hybrid is not None:
                    hybrid_plan, hybrid_q_sequences, hybrid_chunk_len = resolved_hybrid
            if plan is None and hybrid_plan is None:
                raise ValueError(
                    "flash_attention Ulysses sequence parallelism requires local query heads "
                    f"({local_q_heads}) to be divisible by {sequence_axis_name!r} size ({sp_size}) "
                    f"and by local KV heads ({local_kv_heads}), or TPU Pallas Hybrid Ulysses x Zigzag alignment."
                )

        use_hybrid = use_sp and hybrid_plan is not None
        k_seq_sharded = use_sp and spec_uses_axis(in_specs[1], 1, sequence_axis_name)
        v_seq_sharded = use_sp and spec_uses_axis(in_specs[2], 1, sequence_axis_name)
        q_seg_sharded = use_sp and spec_uses_axis(in_specs[9], 1, sequence_axis_name)
        kv_seg_sharded = use_sp and spec_uses_axis(in_specs[10], 1, sequence_axis_name)

        def _wraped_flash_attn(
            query: Float[Array, "batch seq_len num_heads head_dim"],
            key: Float[Array, "batch kv_len kv_num_heads head_dim"],
            value: Float[Array, "batch kv_len kv_num_heads vhead_dim"],
            bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
            softmax_aux: Float[Array, "num_sinks"] | None = None,
            cum_seqlens_q: Int[Array, "batch_plus_one"] | None = None,
            cum_seqlens_k: Int[Array, "batch_plus_one"] | None = None,
            attention_mask: Int[Array, "batch num_heads seq_len kv_len"] | None = None,
            block_tables: BlockTables | None = None,
            q_segment_ids: Int[Array, "batch seq_len_q"] | None = None,
            kv_segment_ids: Int[Array, "batch seq_len_k"] | None = None,
        ) -> Float[Array, "batch seq_len num_heads head_dim"]:
            """Shard-local flash attention forwarding to self.run (with Ulysses / Hybrid Splash SP when active)."""
            if use_hybrid:
                assert sequence_axis_name is not None and hybrid_plan is not None and hybrid_q_sequences is not None
                from ejkernel.kernels._pallas.tpu.blocksparse_attention._kernel import (
                    splash_attention_with_q_sequences,
                )

                q_sub = hybrid_q_to_sub(query, hybrid_plan, seq_axis=1, head_axis=2)
                k_u, v_u = hybrid_kv_to_full_seq(
                    (key, value),
                    hybrid_plan,
                    seq_axis=1,
                    head_axis=2,
                    is_seq_sharded=(k_seq_sharded, v_seq_sharded),
                )
                aux_u = hybrid_slice_softmax_aux(softmax_aux, hybrid_plan, allow_1d_kv_head=False)
                q_seg_sub = hybrid_q_metadata_to_sub(q_segment_ids, hybrid_plan, seq_axis=1, is_sharded=q_seg_sharded)
                kv_seg_u = gather_sequence_metadata(
                    kv_segment_ids, sequence_axis_name, seq_axis=1, is_sharded=kv_seg_sharded
                )
                if q_seg_sub is not None and kv_seg_u is None:
                    kv_seg_u = gather_sequence_metadata(
                        q_segment_ids, sequence_axis_name, seq_axis=1, is_sharded=q_seg_sharded
                    )
                if kv_seg_u is not None and q_seg_sub is None:
                    q_seg_sub = hybrid_q_metadata_to_sub(
                        kv_segment_ids, hybrid_plan, seq_axis=1, is_sharded=kv_seg_sharded
                    )
                q_seg_splash = (
                    None if q_seg_sub is None else jnp.where(q_seg_sub < 0, jnp.int32(-1), q_seg_sub.astype(jnp.int32))
                )
                kv_seg_splash = (
                    None if kv_seg_u is None else jnp.where(kv_seg_u < 0, jnp.int32(-2), kv_seg_u.astype(jnp.int32))
                )
                out_bhtd = splash_attention_with_q_sequences(
                    query=q_sub.transpose(0, 2, 1, 3),
                    key=k_u.transpose(0, 2, 1, 3),
                    value=v_u.transpose(0, 2, 1, 3),
                    q_sequences=hybrid_q_sequences,
                    q_shard_idx=hybrid_q_group_index(hybrid_plan),
                    num_q_shards=hybrid_plan.sp_q,
                    chunk_len=hybrid_chunk_len,
                    q_segment_ids=q_seg_splash,
                    kv_segment_ids=kv_seg_splash,
                    softmax_aux=aux_u,
                    logits_soft_cap=logits_soft_cap,
                    softmax_scale=softmax_scale,
                    fwd_params=None,
                    bwd_params=None,
                    sliding_window=sliding_window,
                    causal=causal,
                    fused_backward=False,
                )
                out_sub = out_bhtd.transpose(0, 2, 1, 3)
                if q_seg_sub is not None:
                    out_sub = jnp.where(q_seg_sub[:, :, None, None] < 0, jnp.zeros((), dtype=out_sub.dtype), out_sub)
                return hybrid_out_to_sharded(out_sub, hybrid_plan, seq_axis=1, head_axis=2)

            if use_sp:
                assert sequence_axis_name is not None and plan is not None
                q_u = ulysses_to_full_seq(query, sequence_axis_name, seq_axis=1, head_axis=2)
                k_u, v_u = ulysses_secondary_tuple_to_full_seq(
                    (key, value), plan, seq_axis=1, head_axis=2, is_seq_sharded=(k_seq_sharded, v_seq_sharded)
                )
                bias_u = ulysses_4d_pairwise_to_full_seq(
                    bias, in_specs[3], sequence_axis_name, sp_size=sp_size, local_q_heads=local_q_heads
                )
                aux_u = slice_softmax_aux_for_rank(softmax_aux, plan, allow_1d_kv_head=False)
                mask_u = ulysses_4d_pairwise_to_full_seq(
                    attention_mask, in_specs[7], sequence_axis_name, sp_size=sp_size, local_q_heads=local_q_heads
                )
                q_seg_u = gather_sequence_metadata(
                    q_segment_ids, sequence_axis_name, seq_axis=1, is_sharded=q_seg_sharded
                )
                kv_seg_u = gather_sequence_metadata(
                    kv_segment_ids, sequence_axis_name, seq_axis=1, is_sharded=kv_seg_sharded
                )
                # On TPU Pallas, route Splash-aligned Ulysses SP directly through native-GQA
                # Megacore-balanced SplashAttention (avoids Pallas Flash's KV repeat & core imbalance).
                q_len_u = int(q_u.shape[1])
                kv_len_u = int(k_u.shape[1])
                d_qk_u = int(q_u.shape[3])
                d_v_u = int(v_u.shape[3])
                bq_fwd = resolve_splash_block_size(q_len_u, default_cap=1024)
                bkv_fwd = resolve_splash_block_size(kv_len_u, default_cap=1024)
                bkv_bwd = resolve_splash_block_size(kv_len_u, default_cap=512 if d_qk_u >= 256 else 1024)
                if (
                    splash_feature_ok
                    and bq_fwd is not None
                    and bkv_fwd is not None
                    and bkv_bwd is not None
                    and d_qk_u >= 128
                    and d_qk_u % 128 == 0
                    and d_v_u >= 128
                    and d_v_u % 128 == 0
                    and (q_len_u == kv_len_u or (not causal and sliding_window is None))
                ):
                    q_seg_raw = q_seg_u if q_seg_u is not None else kv_seg_u
                    kv_seg_raw = kv_seg_u if kv_seg_u is not None else q_seg_u
                    q_seg_splash = (
                        None
                        if q_seg_raw is None
                        else jnp.where(q_seg_raw < 0, jnp.int32(-1), q_seg_raw.astype(jnp.int32))
                    )
                    kv_seg_splash = (
                        None
                        if kv_seg_raw is None
                        else jnp.where(kv_seg_raw < 0, jnp.int32(-2), kv_seg_raw.astype(jnp.int32))
                    )
                    splash_impl = kernel_registry.get(
                        "blocksparse_attention", platform=Platform.PALLAS, backend=Backend.TPU
                    )
                    out_bhtd = splash_impl(
                        query=q_u.transpose(0, 2, 1, 3),
                        key=k_u.transpose(0, 2, 1, 3),
                        value=v_u.transpose(0, 2, 1, 3),
                        q_segment_ids=q_seg_splash,
                        kv_segment_ids=kv_seg_splash,
                        q_positions=None,
                        kv_positions=None,
                        softmax_aux=aux_u,
                        bias=None,
                        attention_mask=None,
                        sequence_parallelism_mesh_axis_name=None,
                        logits_soft_cap=logits_soft_cap,
                        qkv_layouts=None,
                        softmax_scale=softmax_scale,
                        fwd_params=FwdParams(q_blocksize=bq_fwd, kv_blocksize=bkv_fwd, num_stages=2, num_warps=4),
                        bwd_params=BwdParams(q_blocksize=bq_fwd, kv_blocksize=bkv_bwd, num_stages=2, num_warps=4),
                        mask_builder=None,
                        sliding_window=sliding_window,
                        chunk_size=None,
                        causal=causal,
                        fused_backward=False,
                    )
                    out_u = out_bhtd.transpose(0, 2, 1, 3)
                    if q_seg_raw is not None:
                        out_u = jnp.where(q_seg_raw[:, :, None, None] < 0, jnp.zeros((), dtype=out_u.dtype), out_u)
                else:
                    out_u = self.run(
                        query=q_u,
                        key=k_u,
                        value=v_u,
                        bias=bias_u,
                        softmax_aux=aux_u,
                        cum_seqlens_k=cum_seqlens_k,
                        cum_seqlens_q=cum_seqlens_q,
                        block_tables=block_tables,
                        attention_mask=mask_u,
                        softmax_scale=softmax_scale,
                        dropout_prob=dropout_prob,
                        causal=causal,
                        dropout_seed=dropout_seed,
                        sliding_window=sliding_window,
                        logits_soft_cap=logits_soft_cap,
                        normalize_output=normalize_output,
                        precision=precision,
                        logits_dtype=logits_dtype,
                        kv_segment_ids=kv_seg_u,
                        q_segment_ids=q_seg_u,
                        platform=platform,
                        cfg=active_cfg,
                    )
                return ulysses_to_sharded_seq(out_u, sequence_axis_name, seq_axis=1, head_axis=2)
            return self.run(
                query=query,
                key=key,
                value=value,
                bias=bias,
                softmax_aux=softmax_aux,
                cum_seqlens_k=cum_seqlens_k,
                cum_seqlens_q=cum_seqlens_q,
                block_tables=block_tables,
                attention_mask=attention_mask,
                softmax_scale=softmax_scale,
                dropout_prob=dropout_prob,
                causal=causal,
                dropout_seed=dropout_seed,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                normalize_output=normalize_output,
                precision=precision,
                logits_dtype=logits_dtype,
                kv_segment_ids=kv_segment_ids,
                q_segment_ids=q_segment_ids,
                platform=platform,
                cfg=active_cfg,
            )

        shard_map_fn = shard_map(
            _wraped_flash_attn,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )

        return shard_map_fn, call_args

    def get_impl(self, cfg: FlashAttentionConfig, *, prefer_cuda: bool = True, prefer_cute: bool = True):
        """Get kernel implementation from registry based on configuration.

        Args:
            cfg: Configuration specifying platform and backend
            prefer_cuda: Prefer the CUDA backend when auto-detecting on NVIDIA
                GPUs. Set ``False`` when an additive 4-D bias is supplied, since
                the native CUDA kernel only supports ALiBi slopes.
            prefer_cute: Allow auto-selecting the CuTe backend on NVIDIA GPUs.
                Set ``False`` when an unsupported broadcast or boolean 4-D bias
                is supplied.

        Returns:
            Callable kernel implementation

        Raises:
            ValueError: If no matching implementation is found
        """
        resolved_platform = detect_platform(
            "flash_attention",
            cfg.platform,
            prefer_cuda=prefer_cuda,
            prefer_triton=not prefer_cuda or not prefer_cute,
        )
        backend = cfg.backend
        if cfg.platform in ("auto", None) and (
            (not prefer_cuda and resolved_platform == Platform.CUDA)
            or (not prefer_cute and resolved_platform == Platform.CUTE)
        ):
            resolved_platform = Platform.XLA
        if resolved_platform == Platform.XLA:
            backend = Backend.ANY
        return kernel_registry.get(
            algorithm="flash_attention",
            platform=resolved_platform,
            backend=backend,
        )

    def run(
        self,
        query: Float[Array, "batch seq_len_q num_heads head_dim"],
        key: DenseKV | PagedKV,
        value: DenseKV | PagedKV,
        attention_mask: (
            Bool[Array, "batch num_heads_or_1 seq_len_q seq_len_k"]
            | Int[Array, "batch num_heads_or_1 seq_len_q seq_len_k"]
            | None
        ) = None,
        bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
        softmax_scale: float | None = None,
        dropout_prob: float = 0.0,
        causal: bool = False,
        dropout_seed: int | None = None,
        cum_seqlens_q: Int[Array, "batch_plus_one"] | None = None,
        cum_seqlens_k: Int[Array, "batch_plus_one"] | None = None,
        block_tables: BlockTables | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "num_sinks"] | None = None,
        normalize_output: bool = True,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        logits_dtype: DTypeLike = jnp.float32,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        q_segment_ids: Int[Array, "batch seq_len_q"] | None = None,
        kv_segment_ids: Int[Array, "batch seq_len_k"] | None = None,
        cfg: FlashAttentionConfig,
    ) -> Float[Array, "batch seq_len_q num_heads head_dim"]:
        """Execute flash attention with the given configuration.

        Args:
            query: Query tensor [batch, seq_len_q, num_heads, head_dim]
            key: Key tensor [batch, seq_len_k, num_heads, head_dim]
            value: Value tensor [batch, seq_len_k, num_heads, head_dim]
            attention_mask: Optional attention mask (legacy, prefer bias)
            bias: Optional attention bias tensor
            softmax_scale: Scaling factor for attention scores
            dropout_prob: Dropout probability for attention weights
            causal: Whether to apply causal masking
            dropout_seed: Random seed for dropout
            cum_seqlens_q: Cumulative sequence lengths for variable-length queries
            cum_seqlens_k: Cumulative sequence lengths for variable-length keys
            block_tables: Optional paged-KV block table of shape
                ``(batch, max_blocks)``.
            sliding_window: Window size for local attention
            logits_soft_cap: Optional soft cap value for logits
            softmax_aux: Optional attention sink logits
            platform: Specific platform to use ("triton", "pallas", "cuda", or "xla")
            cfg: Configuration object specifying platform/backend
            segment_ids: Segment IDs for grouped sequences (TPU-specific)
            block_sizes: Block sizes for kernel execution (TPU-specific)

        Returns:
            Attention output [batch, seq_len_q, num_heads, head_dim]
        """

        has_additive_bias = bias is not None and getattr(bias, "ndim", 0) > 2
        cute_bias_unsupported = has_additive_bias and (
            tuple(getattr(bias, "shape", ()))
            != (int(query.shape[0]), int(query.shape[2]), int(query.shape[1]), int(key.shape[1]))
            or getattr(bias, "dtype", None) == jnp.bool_
        )
        cfg_platform_val = getattr(cfg.platform, "value", str(cfg.platform))
        if platform is not None:
            cfg = FlashAttentionConfig(
                fwd_params=cfg.fwd_params,
                bwd_params=cfg.bwd_params,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        elif (has_additive_bias and cfg_platform_val == "cuda") or (
            cute_bias_unsupported and cfg_platform_val == "cute"
        ):
            # Executor._prefer_cuda_cfg upgrades heuristic/autotuned "auto"/"triton" configs
            # to platform="cute"/"cuda" on NVIDIA GPUs when platform is None/"auto". The native
            # CUDA flash kernel only accepts ALiBi slopes (never 4-D additive bias), and CuTe
            # requires exact (batch, num_heads, q_len, k_len) float bias (no broadcasting/bool).
            cfg = FlashAttentionConfig(
                fwd_params=cfg.fwd_params,
                bwd_params=cfg.bwd_params,
                platform="auto",
                backend=cfg.backend,
            )
        impl = self.get_impl(cfg, prefer_cuda=not has_additive_bias, prefer_cute=not cute_bias_unsupported)
        out = impl(
            query=query,
            key=key,
            value=value,
            attention_mask=attention_mask,
            bias=bias,
            softmax_scale=softmax_scale,
            dropout_prob=dropout_prob,
            causal=causal,
            dropout_seed=dropout_seed,
            cum_seqlens_q=cum_seqlens_q,
            cum_seqlens_k=cum_seqlens_k,
            block_tables=block_tables,
            sliding_window=sliding_window,
            fwd_params=cfg.fwd_params,
            bwd_params=cfg.bwd_params,
            logits_soft_cap=logits_soft_cap,
            softmax_aux=softmax_aux,
            normalize_output=normalize_output,
            precision=precision,
            logits_dtype=logits_dtype,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
        )
        if q_segment_ids is not None:
            q_valid = q_segment_ids >= 0
            out = jnp.where(q_valid[:, :, None, None], out, 0)
        return out

    @staticmethod
    def _cute_fa4_flash_eligible(inv: Invocation[FlashAttentionConfig, Array]) -> bool:
        """Return True iff *inv* qualifies for Blackwell SM100 2-CTA CuTe FA4 with head_dim > 128."""
        q = inv.kwargs.get("query")
        k = inv.kwargs.get("key")
        v = inv.kwargs.get("value")
        if q is None or k is None or v is None:
            return False
        if getattr(q, "ndim", 0) != 4 or getattr(k, "ndim", 0) != 4 or getattr(v, "ndim", 0) != 4:
            return False
        if q.dtype != k.dtype or q.dtype != v.dtype:
            return False
        batch, seq_q, num_heads, dk = map(int, q.shape)
        _, seq_k, num_kv_heads, k_dk = map(int, k.shape)
        dv = int(v.shape[-1])
        if batch <= 0 or seq_q <= 0 or seq_k <= 0 or k_dk != dk or dv != dk or dk <= 128:
            return False
        if (
            inv.kwargs.get("attention_mask") is not None
            or inv.kwargs.get("bias") is not None
            or inv.kwargs.get("sliding_window") is not None
            or inv.kwargs.get("logits_soft_cap") is not None
            or inv.kwargs.get("softmax_aux") is not None
            or inv.kwargs.get("block_tables") is not None
            or inv.kwargs.get("q_segment_ids") is not None
            or inv.kwargs.get("kv_segment_ids") is not None
            or inv.kwargs.get("cum_seqlens_q") is not None
            or inv.kwargs.get("cum_seqlens_k") is not None
            or float(inv.kwargs.get("dropout_prob", 0.0)) != 0.0
            or not bool(inv.kwargs.get("normalize_output", True))
        ):
            return False
        precision = inv.kwargs.get("precision", lax.Precision.DEFAULT)
        if not ((isinstance(precision, int) and int(precision) == 0) or precision == lax.Precision.DEFAULT):
            return False
        logits_dtype = inv.kwargs.get("logits_dtype", jnp.float32)
        if jnp.dtype(logits_dtype) != jnp.float32:
            return False
        try:
            from ejkernel.kernels._cute.flash_attention._sm100_fa4 import is_cute_fa4_eligible
        except Exception:
            return False
        return is_cute_fa4_eligible(
            dtype=q.dtype,
            head_dim_qk=dk,
            head_dim_v=dv,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
        )

    def heuristic_cfg_gpu(self, inv: Invocation[FlashAttentionConfig, Array]) -> FlashAttentionConfig:
        """Provide default configuration based on invocation context.

        Selects optimal block sizes based on sequence length and head dimension.

        Args:
            inv: Invocation object with arguments and metadata

        Returns:
            Default configuration with block sizes
        """

        q = inv.kwargs["query"]
        head_dim = int(q.shape[-1])
        use_segments = (inv.kwargs.get("q_segment_ids") is not None) or (inv.kwargs.get("kv_segment_ids") is not None)
        requested = inv.kwargs.get("platform", None)
        dtype_name = str(getattr(q, "dtype", ""))
        is_low_prec = ("float16" in dtype_name) or ("bfloat16" in dtype_name)

        if requested in (None, "auto") and self._cute_fa4_flash_eligible(inv):
            return FlashAttentionConfig(
                fwd_params=FwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2),
                bwd_params=BwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2),
                platform="cute",
                backend="gpu",
            )

        if requested in (None, "auto", "tilelang") and is_low_prec and head_dim > 128:
            from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

            if has_tilelang_ffi_support():
                return FlashAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=128, kv_blocksize=64, num_warps=8, num_stages=2),
                    bwd_params=BwdParams(q_blocksize=64, kv_blocksize=128, num_warps=8, num_stages=2),
                    platform="tilelang",
                    backend="gpu",
                )

        kv_block = 32 if (use_segments or head_dim >= 128) else 128

        return FlashAttentionConfig(
            fwd_params=FwdParams(q_blocksize=64, kv_blocksize=kv_block, num_warps=4, num_stages=2),
            bwd_params=BwdParams(
                q_blocksize=32,
                kv_blocksize=32,
                num_warps=4,
                num_stages=2,
            ),
            platform="triton",
            backend="gpu",
        )

    def heuristic_cfg_tpu(self, inv: Invocation[FlashAttentionConfig, Array]) -> FlashAttentionConfig:
        """Provide default configuration based on invocation context.

        Selects optimal block sizes based on sequence length and head dimension.

        Args:
            inv: Invocation object with arguments and metadata

        Returns:
            Default configuration with block sizes
        """

        return FlashAttentionConfig(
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

    def heuristic_cfg(self, inv: Invocation[FlashAttentionConfig, Array]) -> FlashAttentionConfig:
        """Provide default configuration based on invocation context.

        Selects optimal block sizes based on sequence length and head dimension.

        Args:
            inv: Invocation object with arguments and metadata

        Returns:
            Default configuration with block sizes
        """

        return FlashAttentionConfig(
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

    def candidate_cfgs(self, inv: Invocation[FlashAttentionConfig, Array]):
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

        block_configs = [
            (128, 128),
            (128, 256),
            (256, 128),
            (256, 256),
        ]

        candidates = []
        for chunk_q, chunk_k in block_configs:
            candidates.append(
                FlashAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=chunk_q, kv_blocksize=chunk_k, num_warps=4, num_stages=2),
                    bwd_params=BwdParams(q_blocksize=chunk_q // 2, kv_blocksize=chunk_k // 2, num_warps=4, num_stages=2),
                    platform="auto",
                    backend="any",
                )
            )

        return candidates

    def candidate_cfgs_gpu(self, inv: Invocation[FlashAttentionConfig, Array]):
        """Generate GPU-optimized candidate configurations for autotuning (Triton).

        Heuristics:
        - q/kv blocks adapt to head_dim and sequence lengths.
        - If sliding_window is set, kv blocks are capped near the window span.
        - num_warps: 2-8 based on head_dim and block sizes.
        - num_stages: 2-3 (kept low to reduce SMEM pressure).
        - Conservative shared-memory guard to avoid CUDA errors.
        - Backward blocks smaller to reduce register pressure.
        """

        q = inv.kwargs["query"]
        k = inv.kwargs["key"]
        head_dim = int(q.shape[-1])
        q_len = int(q.shape[1])
        k_len = int(k.shape[1])
        dtype = q.dtype

        sliding_window = inv.kwargs.get("sliding_window", None)
        causal = bool(inv.kwargs.get("causal", True))
        requested = inv.kwargs.get("platform", None)
        bias = inv.kwargs.get("bias", None)
        has_additive_bias = bias is not None and getattr(bias, "ndim", 0) > 2
        cute_bias_unsupported = has_additive_bias and (
            tuple(getattr(bias, "shape", ())) != (int(q.shape[0]), int(q.shape[2]), q_len, k_len)
            or getattr(bias, "dtype", None) == jnp.bool_
        )
        cute_fa4_large = self._cute_fa4_flash_eligible(inv)
        if requested in (None, "auto"):
            if cute_bias_unsupported:
                platforms = ("triton", "tilelang", "xla")
            elif has_additive_bias:
                platforms = ("triton", "cute", "tilelang", "xla")
            elif cute_fa4_large:
                platforms = (
                    "cute",
                    "tilelang",
                    "triton",
                    "cuda",
                    "xla",
                )
            else:
                platforms = (
                    "triton",
                    "cuda",
                    "cute",
                    "tilelang",
                    "xla",
                )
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

        def next_pow2_ge(x: int, min_val: int = 16) -> int:
            """Return the smallest power of two >= x, with a minimum of min_val."""
            return max(min_val, 1 << math.ceil(math.log2(max(1, x))))

        block_headdim = next_pow2_ge(head_dim, 16)
        elem_bytes = 2 if dtype in (jnp.float16, jnp.bfloat16) else 4

        def smem_est_bytes(qb: int, kb: int, num_stages: int) -> int:
            """Estimate shared memory usage in bytes for given block sizes and stages."""
            kv_bytes = 2 * kb * block_headdim * elem_bytes
            q_bytes = int(0.25 * qb * block_headdim * elem_bytes)
            base = kv_bytes + q_bytes
            stage_factor = 1.0 + 0.5 * max(0, num_stages - 2)
            fudge = 2.5
            return int(base * stage_factor * fudge)

        if head_dim <= 64:
            q_opts = [32, 64, 128]
        elif head_dim <= 128:
            q_opts = [32, 64, 128]
        elif head_dim <= 192:
            q_opts = [32, 64, 128]
        else:
            q_opts = [32, 64]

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

            stages = 3 if kb >= 128 else 2
            return warps, stages

        def bwd_block(x: int, cap: int = 128) -> int:
            """Compute backward block size from a forward block size."""
            return max(32, min(cap, x // 2 if x >= 64 else x))

        hv_pairs = []
        preferred = [(64, 64), (128, 64), (64, 128), (128, 128)]
        if win is not None:
            preferred.insert(0, (64, min(128, max(64, win))))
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
            qb, kb = 64, 64
            w, s = pick_warps_stages(qb, kb, head_dim)
            pairs = [(qb, kb, w, s)]

        configs: list[FlashAttentionConfig] = []
        if "cute" in platforms and cute_fa4_large:
            configs.append(
                FlashAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2),
                    bwd_params=BwdParams(q_blocksize=128, kv_blocksize=128, num_warps=8, num_stages=2),
                    platform="cute",
                    backend="gpu",
                )
            )
        if "triton" in platforms:
            for qb, kb, w, s in pairs:
                configs.append(
                    FlashAttentionConfig(
                        fwd_params=FwdParams(q_blocksize=qb, kv_blocksize=kb, num_warps=w, num_stages=s),
                        bwd_params=BwdParams(q_blocksize=bwd_block(qb), kv_blocksize=bwd_block(kb)),
                        platform="triton",
                        backend="gpu",
                    )
                )
        if "tilelang" in platforms:
            # Dedicated Blackwell B300 high-throughput TileLang tile configs (228 KB SMEM/CTA
            # with swizzled Q/K/V SMEM and native GQA; _impl clamps num_stages if SMEM > 224 KB).
            tl_candidates: list[tuple[int, int, int, int]] = []
            if win is not None:
                win_kb = max(32, min(128, next_pow2_ge(win, 32)))
                tl_candidates.append((64, win_kb, 4, 2))
            if elem_bytes <= 2 and head_dim <= 128 and q_len >= 128 and k_len >= 128:
                tl_candidates.extend(
                    [
                        (128, 128, 8, 3),
                        (128, 64, 8, 3),
                        (128, 128, 8, 2),
                        (64, 64, 4, 3),
                    ]
                )
            elif elem_bytes <= 2 and head_dim <= 256:
                tl_candidates.extend(
                    [
                        (128, 64, 8, 2),
                        (64, 64, 4, 3),
                        (64, 64, 4, 2),
                        (64, 32, 4, 2),
                    ]
                )
            else:
                tl_candidates.extend(
                    [
                        (64, 64, 4, 2),
                        (64, 32, 4, 2),
                        (32, 32, 4, 2),
                    ]
                )
            tl_seen: set[tuple[int, int, int, int]] = set()
            for qb, kb, w, s in tl_candidates:
                if (qb, kb, w, s) in tl_seen:
                    continue
                tl_seen.add((qb, kb, w, s))
                configs.append(
                    FlashAttentionConfig(
                        fwd_params=FwdParams(q_blocksize=qb, kv_blocksize=kb, num_warps=w, num_stages=s),
                        bwd_params=BwdParams(
                            q_blocksize=min(64, bwd_block(qb)),
                            kv_blocksize=min(64, bwd_block(kb)),
                            num_warps=4,
                            num_stages=2,
                        ),
                        platform="tilelang",
                        backend="gpu",
                    )
                )
                if len(tl_seen) >= 4:
                    break
        for platform, backend, max_platform_candidates in (
            ("cuda", "gpu", 4),
            ("cute", "gpu", 2),
            ("xla", "any", 4),
        ):
            if platform not in platforms:
                continue
            for qb, kb, w, s in pairs[:max_platform_candidates]:
                configs.append(
                    FlashAttentionConfig(
                        fwd_params=FwdParams(q_blocksize=qb, kv_blocksize=kb, num_warps=w, num_stages=s),
                        bwd_params=BwdParams(q_blocksize=bwd_block(qb), kv_blocksize=bwd_block(kb)),
                        platform=platform,
                        backend=backend,
                    )
                )
        return configs

    def candidate_cfgs_tpu(self, inv: Invocation[FlashAttentionConfig, Array]):
        """Generate TPU-optimized candidate configurations for autotuning (Pallas).

        Heuristics:
        - Favor moderate Q blocks (32-128) and KV blocks (64-256/512).
        - If sliding_window is set, prefer kv blocks ≲ window span.
        - Slightly smaller backward blocks to reduce VMEM/regs.
        - Keep the candidate list compact and ordered for fast convergence.
        """

        q = inv.kwargs["query"]
        k = inv.kwargs["key"]
        q_len = int(q.shape[1])
        k_len = int(k.shape[1])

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

        def round128(x: int | float) -> int:
            """Round x up to the nearest multiple of 128."""
            return 128 * max(1, round(float(x) / 128.0))

        win = win_span(sliding_window)

        q_opts = [128, 256]
        kv_opts = [128, 256, 512]

        if win is not None:
            target = max(128, min(512, round128(win)))
            kv_opts = sorted(set([*kv_opts, target, min(512, 2 * target)]))

        if q_len < 256:
            q_opts = [x for x in q_opts if x <= 256] or [128]
        if k_len < 256:
            kv_opts = [x for x in kv_opts if x <= 256] or [128, 256]

        def bwd_tile(_x: int) -> int:
            """Return a fixed backward tile size of 128."""
            return 128

        hv_pairs: list[tuple[int, int]] = []
        if win is not None:
            t1 = max(128, min(512, round128(win)))
            hv_pairs += [(128, t1), (256, t1), (128, min(512, 2 * t1))]
        hv_pairs += [(128, 128), (128, 256), (256, 256), (256, 512)]

        selected: list[tuple[int, int]] = []
        seen = set()
        for qb, kb in hv_pairs:
            if qb in q_opts and kb in kv_opts and (qb, kb) not in seen:
                selected.append((qb, kb))
                seen.add((qb, kb))

        for qb in q_opts:
            for kb in kv_opts:
                if (qb, kb) not in seen:
                    selected.append((qb, kb))
                    seen.add((qb, kb))
                if len(selected) >= 16:
                    break
            if len(selected) >= 16:
                break

        configs: list[FlashAttentionConfig] = []
        for qb, kb in selected:
            configs.append(
                FlashAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=qb, kv_blocksize=kb, num_warps=None, num_stages=None),
                    bwd_params=BwdParams(
                        q_blocksize=bwd_tile(qb), kv_blocksize=bwd_tile(kb), num_warps=None, num_stages=None
                    ),
                    platform="pallas",
                    backend="tpu",
                )
            )
        configs.extend(self.candidate_cfgs_xla(inv)[:4])
        return configs

    def candidate_cfgs_xla(self, inv: Invocation[FlashAttentionConfig, Array]):
        """Generate XLA-optimized candidate configurations for autotuning.

        Heuristics:
        - Medium blocks (128-256) tend to be robust.
        - If sliding_window is set, keep kv blocks near window span.
        - Backward tiles are smaller.
        - Keep list small and ordered by likely winners.
        """

        q = inv.kwargs["query"]
        k = inv.kwargs["key"]
        q_len = int(q.shape[1])
        k_len = int(k.shape[1])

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

        def round128(x: int | float) -> int:
            """Round x up to the nearest multiple of 128."""
            return 128 * max(1, round(float(x) / 128.0))

        win = win_span(sliding_window)

        q_opts = [128, 256]
        kv_opts = [128, 256, 512]

        if win is not None:
            target = max(128, min(512, round128(win)))
            kv_opts = sorted(set([*kv_opts, target, min(512, 2 * target)]))

        if q_len < 256:
            q_opts = [x for x in q_opts if x <= 256] or [128]
        if k_len < 256:
            kv_opts = [x for x in kv_opts if x <= 256] or [128, 256]

        def bwd_tile(_x: int) -> int:
            """Return a fixed backward tile size of 128."""
            return 128

        hv_pairs: list[tuple[int, int]] = []
        if win is not None:
            t1 = max(128, min(512, round128(win)))
            hv_pairs += [(128, t1), (256, t1)]
        hv_pairs += [(128, 128), (128, 256), (256, 256), (256, 128)]

        selected: list[tuple[int, int]] = []
        seen = set()
        for qb, kb in hv_pairs:
            if qb in q_opts and kb in kv_opts and (qb, kb) not in seen:
                selected.append((qb, kb))
                seen.add((qb, kb))

        for qb in q_opts:
            for kb in kv_opts:
                if (qb, kb) not in seen:
                    selected.append((qb, kb))
                    seen.add((qb, kb))
                if len(selected) >= 12:
                    break
            if len(selected) >= 12:
                break

        configs: list[FlashAttentionConfig] = []
        for qb, kb in selected:
            configs.append(
                FlashAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=qb, kv_blocksize=kb, num_warps=None, num_stages=None),
                    bwd_params=BwdParams(
                        q_blocksize=bwd_tile(qb), kv_blocksize=bwd_tile(kb), num_warps=None, num_stages=None
                    ),
                    platform="xla",
                    backend="any",
                )
            )
        return configs

    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_shard_map_tpu = candidate_cfgs_tpu
    candidate_cfgs_shard_map_xla = candidate_cfgs_xla


_flash_executor: Executor[FlashAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "autotune"),
            validate_backward=True,
        ),
        tuner=Tuner(warmup=5, iters=100),
        persistent=PersistentCache("flash-attn", cfg_type=FlashAttentionConfig),
    )
)


def flash_attention(
    query: Float[Array, "batch seq_len_q num_heads head_dim"],
    key: DenseKV | PagedKV,
    value: DenseKV | PagedKV,
    bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
    cum_seqlens_q: Int[Array, "batch_plus_one"] | None = None,
    cum_seqlens_k: Int[Array, "batch_plus_one"] | None = None,
    softmax_aux: Float[Array, "num_sinks"] | None = None,
    block_tables: BlockTables | None = None,
    /,
    *,
    mask_info: MaskInfo | None = None,
    softmax_scale: float | None = None,
    dropout_prob: float = 0.0,
    causal: bool = False,
    dropout_seed: int | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    logits_soft_cap: float | None = None,
    normalize_output: bool = True,
    precision: lax.PrecisionLike = lax.Precision.DEFAULT,
    logits_dtype: DTypeLike = jnp.float32,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: FlashAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
    sequence_axis_name: str | None = None,
) -> Float[Array, "batch seq_len_q num_heads head_dim"]:
    """Execute flash attention with automatic optimization.

    Convenience function that uses a default executor and flash attention module.

    Args:
        query: Query tensor [batch, seq_len, num_heads, head_dim]
        key: Key tensor [batch, seq_len_k, num_heads, head_dim]
        value: Value tensor [batch, seq_len_k, num_heads, head_dim]
        mask_info: Optional MaskInfo containing attention mask and/or segment IDs
        bias: Optional attention bias tensor
        softmax_scale: Scaling factor for attention scores (default: 1/sqrt(head_dim))
        dropout_prob: Dropout probability for attention weights
        causal: Whether to apply causal masking
        dropout_seed: Random seed for dropout
        cum_seqlens_q: Cumulative sequence lengths for variable-length queries
        cum_seqlens_k: Cumulative sequence lengths for variable-length keys
        sliding_window: Window size for local attention (int or (left, right) tuple)
        logits_soft_cap: Optional soft cap value for logits
        block_tables: Optional paged-KV block table of shape
            ``(batch, max_blocks)``. When provided, *key* and *value* are
            interpreted as paged KV caches with shape
            ``(num_blocks, block_size, num_kv_heads, head_dim)``.
        platform: Specific platform to use ("triton", "pallas", "cuda", or "xla")
        cfg: Optional configuration override
        mesh: JAX device mesh for shard_map execution (optional)
        in_specs: Input partition specs for shard_map (optional)
        out_specs: Output partition spec for shard_map (optional)

    Returns:
        Attention output with same shape as query

    Example:
        >>>
        >>> out = flash_attention(query, key, value, causal=True)
        >>>
        >>>
        >>> out = flash_attention(query, key, value, dropout_prob=0.1, softmax_scale=0.125)
        >>>
        >>>
        >>> out = flash_attention(query, key, value, cum_seqlens_q=cu_q, cum_seqlens_k=cu_k)
        >>>
        >>>
        >>> out = flash_attention(query, key, value, platform="triton")
    """

    attention_mask = None
    q_segment_ids = None
    kv_segment_ids = None
    position_bias = None
    padded_query_rows = None

    if (
        mask_info is not None
        and block_tables is None
        and mask_info.uses_position_causality()
        and query.shape[1] != key.shape[1]
        and (causal or sliding_window is not None)
    ):
        # Queries that continue a key/value prefix (q_len != kv_len): the kernels' causal triangle
        # and window are index based (aligned to the wrong columns), and a dense mask is reduced to
        # segment ids, which cannot carry ``kv_pos <= q_pos``. Fold the position-aware visibility
        # into an additive bias that every backend accepts and disable the index-based terms.
        if logits_soft_cap is not None:
            raise NotImplementedError(
                "flash_attention with explicit q/kv positions and q_len != kv_len folds the mask into an additive "
                "bias, which logits_soft_cap would squash; use scaled_dot_product_attention or drop the soft cap."
            )
        visible = mask_info.get_position_aware_attention_mask(causal=causal, sliding_window=sliding_window)
        num_heads = query.shape[2]
        position_bias = jnp.where(visible, jnp.float32(0.0), jnp.float32(_POSITION_MASK_VALUE))
        position_bias = jnp.broadcast_to(
            position_bias, (query.shape[0], num_heads, query.shape[1], key.shape[1])
        ).astype(jnp.float32)
        bias = position_bias if bias is None else (bias.astype(jnp.float32) + position_bias)
        causal = False
        sliding_window = None
        if mask_info._q_segment_ids is not None:
            # The bias already encodes segment visibility; segment ids are not passed to the kernel
            # (the Pallas TPU kernel with segment ids and q_len != kv_len did not finish on TPU), but
            # padded query rows are still zeroed as the segment-id path does.
            q_ids = jnp.asarray(mask_info._q_segment_ids, jnp.int32)
            if q_ids.ndim == 2:
                padded_query_rows = q_ids < 0
    elif mask_info is not None:
        attention_mask = mask_info._attention_mask
        if (
            attention_mask is None
            and getattr(mask_info, "all_valid", False)
            and not mask_info.causal_mask_baked_in
            and not mask_info.sliding_window_baked_in
            and not mask_info.chunked_mask_baked_in
            and not mask_info.token_type_ids_baked_in
        ):
            pass
        elif mask_info._q_segment_ids is not None or mask_info._kv_segment_ids is not None:
            q_segment_ids, kv_segment_ids = mask_info.get_or_compute_segment_ids(per_head=False)
        elif attention_mask is None:
            attention_mask = mask_info.get_or_compute_attention_mask()

    if block_tables is not None and platform in (None, "auto"):
        platform = "cute"
    elif position_bias is not None and (
        platform == "cuda"
        or (
            platform in (None, "auto")
            and cfg is not None
            and getattr(cfg.platform, "value", str(cfg.platform)) == "cuda"
        )
    ):
        # The position-aware path folds visibility into an additive 4-D bias, which
        # the native CUDA flash kernel rejects (it only supports 1-D/2-D ALiBi slopes).
        platform = "xla"

    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"
        # ``in_specs`` follows this function's positional order
        # (query, key, value, bias, cum_seqlens_q, cum_seqlens_k, softmax_aux[, block_tables]);
        # the shard_map body takes (query, key, value, bias, softmax_aux, cum_seqlens_q,
        # cum_seqlens_k, attention_mask, block_tables, q_segment_ids, kv_segment_ids).
        # Reorder here so sinks get their own spec instead of cum_seqlens_q's.
        if len(in_specs) not in (7, 8):
            raise ValueError(
                "flash_attention in_specs must cover (query, key, value, bias, cum_seqlens_q, "
                f"cum_seqlens_k, softmax_aux[, block_tables]); got {len(in_specs)} entries."
            )
        q_spec, k_spec, v_spec, bias_spec, cu_q_spec, cu_k_spec, aux_spec = in_specs[:7]
        block_tables_spec = in_specs[7] if len(in_specs) == 8 else None
        if position_bias is not None:
            # ``bias`` was broadcast/expanded to ``(batch, num_heads, q_len, kv_len)`` above,
            # even when the caller supplied a broadcastable bias like ``(batch, 1, q_len, kv_len)``
            # or ``bias=None``. Always align ``bias_spec`` with ``query``'s batch and head axes,
            # reject active sequence-axis sharding, and keep bias sequence dims unsharded so
            # ``q_spec``/``k_spec`` never duplicate a sequence mesh axis across dims 2 and 3.
            q_axes = (*tuple(q_spec), None, None, None, None)[:4] if q_spec is not None else (None,) * 4
            k_axes = (*tuple(k_spec), None, None, None, None)[:4] if k_spec is not None else (None,) * 4
            for name, spec, seq_axis in (("query", q_spec, q_axes[1]), ("key", k_spec, k_axes[1])):
                axes = () if seq_axis is None else (seq_axis if isinstance(seq_axis, tuple) else (seq_axis,))
                if math.prod(int(mesh.shape[a]) for a in axes) != 1:
                    raise NotImplementedError(
                        "flash_attention with explicit q/kv positions and q_len != kv_len "
                        f"does not support a sharded {name} sequence axis ({spec})."
                    )
            bias_spec = PartitionSpec(q_axes[0], q_axes[2], None, None)
        if mask_info is None or (attention_mask is None and q_segment_ids is None and kv_segment_ids is None):
            mask_spec = q_seg_spec = kv_seg_spec = None
        else:
            sp_active, _ = is_sequence_sharded(mesh, q_spec, seq_axis=1, sequence_axis_name=sequence_axis_name)
            mask_sp = bool(sp_active and mask_info.sequence_axis_name == sequence_axis_name)
            shardings = mask_info.get_shardings(mask_sp, mesh=mesh)
            mask_spec = shardings.attention_mask if attention_mask is not None else None
            q_seg_spec = shardings.q_segment_ids if q_segment_ids is not None else None
            kv_seg_spec = shardings.kv_segment_ids if kv_segment_ids is not None else None
        in_specs = (
            q_spec,
            k_spec,
            v_spec,
            bias_spec,
            aux_spec,
            cu_q_spec,
            cu_k_spec,
            mask_spec,
            block_tables_spec,
            q_seg_spec,
            kv_seg_spec,
        )

    sp_kwargs = {"sequence_axis_name": sequence_axis_name} if (method == "shard_map" and sequence_axis_name) else {}
    out = _flash_executor(
        FlashAttention(),
        query=query,
        key=key,
        value=value,
        attention_mask=attention_mask,
        bias=bias,
        softmax_scale=softmax_scale,
        dropout_prob=dropout_prob,
        causal=causal,
        dropout_seed=dropout_seed,
        cum_seqlens_q=cum_seqlens_q,
        cum_seqlens_k=cum_seqlens_k,
        block_tables=block_tables,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        softmax_aux=softmax_aux,
        normalize_output=normalize_output,
        precision=precision,
        logits_dtype=logits_dtype,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
        **sp_kwargs,
    )
    if padded_query_rows is not None:
        out = jnp.where(padded_query_rows[:, :, None, None], jnp.zeros((), out.dtype), out)
    return out
