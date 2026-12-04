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


"""Lightning Attention module with automatic optimization.

This module implements Lightning Attention, a linear attention mechanism that
combines intra-block and inter-block attention computations. It adapts behavior
based on layer position in deep transformer networks.

Key features of Lightning Attention:
    - Linear complexity: O(T) time through chunk-based processing
    - Layer-aware optimization: Adapts computation based on layer position
    - Hybrid attention: Combines causal intra-chunk with cross-chunk attention
    - Recurrent state: Maintains cumulative KV states across chunks
    - Variable-length sequence support via cumulative sequence lengths

The algorithm combines two attention components:
    1. Intra-block attention (causal within each chunk):
        - Standard attention within fixed-size blocks
        - Computes local dependencies efficiently
        - Uses causal masking for autoregressive generation

    2. Inter-block attention (linear attention across chunks):
        - Maintains cumulative state: S_t = Σ_{i<t} k_i @ v_i^T
        - Output from accumulated state: o_inter = q @ S
        - Enables long-range dependencies with O(1) memory per position

    The final output combines both components:
        o_t = o_intra_t + o_inter_t

Mathematical formulation:
    For a sequence divided into chunks of size C:
        Intra-chunk: o_intra = softmax(Q_c @ K_c^T / √d) @ V_c  (causal)
        Inter-chunk: o_inter = Q_c @ S_{c-1}  where S_c = S_{c-1} + K_c^T @ V_c
        Output: o = o_intra + o_inter

    This achieves O(T·C + T/C·K·V) = O(T) complexity for appropriate chunk sizes.

Layer-aware optimization:
    The layer_idx and num_layers parameters enable:
    - Different attention patterns for early vs. late layers
    - Optimized computation based on layer characteristics
    - Potential for mixed precision across depths

Supports:
    - Variable sequence lengths via cu_seqlens (cumulative sequence lengths)
    - Reverse processing for bidirectional models
    - Initial state for continuation across chunks
    - Multi-head and grouped-query attention patterns
    - Custom softmax scaling

References:
    - Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths
      in Large Language Models (Qin et al., 2024) https://arxiv.org/abs/2401.04658
    - TransNormerLLM: https://github.com/OpenNLPLab/TransnormerLLM
"""

from __future__ import annotations

import os
from typing import Literal

from jax import numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import (
    AutotunePolicy,
    ConfigCache,
    ConfigSelectorChain,
    Executor,
    Invocation,
    Kernel,
    Tuner,
)
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from ._sequence_parallel import (
    gather_heads_across_sp,
    global_head_offset,
    local_head_count,
    plan_ulysses_heads,
    slice_heads_for_rank,
    spec_axis_shard_factor,
    spec_uses_axis,
    ulysses_secondary_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import LightningAttentionConfig


class LightningAttention(Kernel[LightningAttentionConfig, Array]):
    """Lightning Attention with custom optimization logic.

    Implements a layer-aware linear attention mechanism optimized for deep transformer
    architectures. The attention computation combines intra-block causal attention
    with inter-block linear attention, achieving O(N) complexity with O(KxV) memory
    per head.

    Features:
        - Hybrid attention: Causal intra-chunk + linear inter-chunk computation
        - Layer-specific optimization strategies based on layer position
        - Support for stateful computation with initial states
        - Bidirectional and reverse sequence processing
        - Variable-length sequence handling via cumulative lengths
        - Automatic platform selection (Triton/Pallas/XLA/CUDA)
        - Automatic configuration caching for consistent performance
        - Optional autotuning to find optimal implementation

    This is particularly useful for:
        - Very deep transformers where layer position matters
        - Models with recurrent-style attention patterns
        - Long-context processing with bounded memory
        - Streaming inference with state continuation

    Example:
        >>> from ejkernel.modules import LightningAttention, create_default_executor
        >>>
        >>> # Basic usage with layer information
        >>> executor = create_default_executor()
        >>> attn = LightningAttention()
        >>> output = executor(attn, query, key, value, layer_idx=5, num_layers=32)
        >>>
        >>> # Streaming inference with state
        >>> output, state = executor(
        ...     attn, query, key, value,
        ...     layer_idx=0, num_layers=24,
        ...     initial_state=prev_state,
        ...     return_state=True
        ... )
        >>>
        >>> # Variable-length sequences
        >>> output = executor(
        ...     attn, query, key, value,
        ...     layer_idx=10, num_layers=32,
        ...     cu_seqlens=cu_seqs
        ... )
    """

    def __init__(self):
        """Initialize Lightning Attention module.

        Sets up the kernel with the operation identifier for registry lookup
        and configuration management.
        """
        super().__init__(op_id="lightning_attn")

    def get_impl(self, cfg: LightningAttentionConfig):
        """Get kernel implementation from registry.

        Args:
            cfg: Configuration specifying platform and backend

        Returns:
            Callable kernel implementation for lightning attention

        Raises:
            ValueError: If no matching implementation is found
        """
        platform = detect_platform("lightning_attn", cfg.platform)
        return kernel_registry.get("lightning_attn", platform=platform, backend=cfg.backend)

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch seq_len num_heads qk_head_dim"],
        key: Float[Array, "batch seq_len num_kv_heads qk_head_dim"],
        value: Float[Array, "batch seq_len num_kv_heads v_head_dim"],
        initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
        cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,
        *,
        layer_idx: int,
        num_layers: int,
        softmax_scale: float | None = None,
        reverse: bool = False,
        return_state: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: LightningAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | tuple[PartitionSpec | None, ...] | None = None,
        check_vma: bool = False,
        sequence_axis_name: str | None = None,
    ):
        """Build a differentiable ``shard_map`` wrapper for Lightning Attention with Ulysses SP.

        Preserves exact global head-index decay slopes
        ``g_gamma[h] = -(8 / H_global) * (1 - layer_idx / num_layers) * h``
        under both head-axis sharding and Ulysses ``sp <-> heads`` splitting.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        call_args = (query, key, value, initial_state, cu_seqlens)
        assert len(in_specs) == len(call_args), f"in_specs length {len(in_specs)} != call_args length {len(call_args)}"

        active_cfg = cfg if cfg is not None else self.heuristic_cfg(None)
        if isinstance(active_cfg, dict):
            active_cfg = LightningAttentionConfig.from_dict(active_cfg)

        use_sp, sp_size = validate_sequence_sharding(
            "lightning_attention",
            mesh,
            in_specs[0],
            seq_axis=1,
            sequence_axis_name=sequence_axis_name,
        )
        global_q_heads = int(query.shape[2])
        head_shard_factor = spec_axis_shard_factor(mesh, in_specs[0], 2)
        local_q_heads = local_head_count(global_q_heads, mesh, in_specs[0], head_axis=2)
        local_kv_heads = local_head_count(int(key.shape[2]), mesh, in_specs[1], head_axis=2)

        plan = None
        if use_sp:
            assert sequence_axis_name is not None
            if cu_seqlens is not None:
                raise NotImplementedError(
                    "lightning_attention Ulysses sequence parallelism does not support cu_seqlens."
                )
            plan = plan_ulysses_heads(local_q_heads, local_kv_heads, sp_size, sequence_axis_name)
            if plan is None:
                raise ValueError(
                    f"lightning_attention Ulysses sequence parallelism requires local query heads ({local_q_heads}) "
                    f"to be divisible by {sequence_axis_name!r} size ({sp_size}) and by local KV heads "
                    f"({local_kv_heads})."
                )
            out_spec_main = out_specs[0] if return_state and isinstance(out_specs, tuple) else out_specs
            if not spec_uses_axis(out_spec_main, 1, sequence_axis_name):
                raise ValueError(
                    f"lightning_attention Ulysses SP requires output dim 1 to shard on {sequence_axis_name!r}, "
                    f"got {out_spec_main}."
                )

        k_seq_sharded = use_sp and spec_uses_axis(in_specs[1], 1, sequence_axis_name)
        v_seq_sharded = use_sp and spec_uses_axis(in_specs[2], 1, sequence_axis_name)
        q_head_spec_part = in_specs[0][2] if in_specs[0] is not None and len(in_specs[0]) > 2 else None
        needs_global_gamma = use_sp or head_shard_factor > 1

        def _run_with_global_gamma(q_in, k_in, v_in, s0_in, cu_s, *, sp_sub_heads: int | None):
            eff_cfg = active_cfg
            if platform is not None:
                eff_cfg = LightningAttentionConfig(
                    block_q=active_cfg.block_q,
                    block_k=active_cfg.block_k,
                    block_d=active_cfg.block_d,
                    num_warps=active_cfg.num_warps,
                    num_stages=active_cfg.num_stages,
                    platform=platform,
                    backend=Backend.ANY if platform == "xla" else active_cfg.backend,
                )
            resolved_platform = detect_platform("recurrent", eff_cfg.platform)
            impl = kernel_registry.get(
                "recurrent",
                platform=resolved_platform,
                backend=Backend.ANY if resolved_platform == Platform.XLA else eff_cfg.backend,
            )
            h_offset = global_head_offset(
                mesh,
                q_head_spec_part,
                local_q_heads,
                sp_axis_name=sequence_axis_name if sp_sub_heads is not None else None,
                sp_sub_heads=sp_sub_heads,
            )
            num_h = sp_sub_heads if sp_sub_heads is not None else local_q_heads
            slope = -(8.0 / global_q_heads) * (1.0 - float(layer_idx) / float(num_layers))
            g_gamma_local = slope * (h_offset + jnp.arange(num_h, dtype=jnp.float32))
            impl_kwargs = {}
            if resolved_platform == Platform.TRITON:
                impl_kwargs = {
                    "block_k": eff_cfg.block_k,
                    "block_v": eff_cfg.block_d,
                    "num_warps": eff_cfg.num_warps,
                    "num_stages": eff_cfg.num_stages,
                }
            res = impl(
                query=q_in,
                key=k_in,
                value=v_in,
                g_gamma=g_gamma_local,
                softmax_scale=softmax_scale,
                initial_state=s0_in,
                reverse=reverse,
                cu_seqlens=cu_s,
                **impl_kwargs,
            )
            if isinstance(res, tuple):
                return res if return_state else res[0]
            return res

        def _wrapped(q, k, v, s0, cu_s):
            if use_sp:
                assert sequence_axis_name is not None and plan is not None
                q_u = ulysses_to_full_seq(q, sequence_axis_name, seq_axis=1, head_axis=2)
                k_u = ulysses_secondary_to_full_seq(k, plan, seq_axis=1, head_axis=2, is_seq_sharded=k_seq_sharded)
                v_u = ulysses_secondary_to_full_seq(v, plan, seq_axis=1, head_axis=2, is_seq_sharded=v_seq_sharded)
                s0_u = slice_heads_for_rank(s0, sequence_axis_name, head_axis=-3, sp_size=sp_size)
                res = _run_with_global_gamma(q_u, k_u, v_u, s0_u, cu_s, sp_sub_heads=plan.primary_heads_sub)
                if return_state:
                    out_u, state_u = res
                    return (
                        ulysses_to_sharded_seq(out_u, sequence_axis_name, seq_axis=1, head_axis=2),
                        gather_heads_across_sp(state_u, sequence_axis_name, head_axis=-3),
                    )
                return ulysses_to_sharded_seq(res, sequence_axis_name, seq_axis=1, head_axis=2)
            if needs_global_gamma:
                return _run_with_global_gamma(q, k, v, s0, cu_s, sp_sub_heads=None)
            return self.run(
                query=q,
                key=k,
                value=v,
                layer_idx=layer_idx,
                num_layers=num_layers,
                softmax_scale=softmax_scale,
                initial_state=s0,
                reverse=reverse,
                cu_seqlens=cu_s,
                return_state=return_state,
                platform=platform,
                cfg=active_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, call_args

    def run(
        self,
        query: Float[Array, "batch seq_len num_heads qk_head_dim"],
        key: Float[Array, "batch seq_len num_kv_heads qk_head_dim"],
        value: Float[Array, "batch seq_len num_kv_heads v_head_dim"],
        layer_idx: int,
        num_layers: int,
        softmax_scale: float | None = None,
        initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
        reverse: bool = False,
        cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,
        return_state: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: LightningAttentionConfig,
    ) -> (
        Float[Array, "batch seq_len num_heads v_head_dim"]
        | tuple[
            Float[Array, "batch seq_len num_heads v_head_dim"],
            Float[Array, "... num_heads qk_head_dim v_head_dim"],
        ]
    ):
        """Execute lightning attention with layer-specific optimization.

        Args:
            query: Query tensor [batch, seq_len, num_heads, head_dim]
            key: Key tensor [batch, seq_len, num_kv_heads, head_dim]
            value: Value tensor [batch, seq_len, num_kv_heads, head_dim]
            layer_idx: Index of current layer in the model (0-indexed)
            num_layers: Total number of layers in the model
            softmax_scale: Optional scaling factor for attention scores
            initial_state: Optional initial hidden state [batch, num_heads, head_dim, head_dim]
            reverse: If True, process sequence in reverse order
            cu_seqlens: Cumulative sequence lengths for variable-length sequences
            return_state: If True, return tuple (output, final_state) instead of just output
            platform: Optional platform override ("triton", "pallas", "cuda", "xla")
            cfg: Kernel configuration object

        Returns:
            If return_state=False: Attention output [batch, seq_len, num_heads, head_dim]
            If return_state=True: Tuple of (output, final_state) where final_state
                is [batch, num_heads, head_dim, head_dim]

        Note:
            The layer_idx and num_layers parameters enable layer-specific
            optimizations that can improve performance in deep networks.
        """

        if platform is not None:
            cfg = LightningAttentionConfig(
                block_q=cfg.block_q,
                block_k=cfg.block_k,
                block_d=cfg.block_d,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        resolved_platform = detect_platform("lightning_attn", cfg.platform)
        impl = kernel_registry.get("lightning_attn", platform=resolved_platform, backend=cfg.backend)
        impl_kwargs = {}
        if resolved_platform == Platform.TRITON:
            impl_kwargs = {
                "block_k": cfg.block_k,
                "block_v": cfg.block_d,
                "num_warps": cfg.num_warps,
                "num_stages": cfg.num_stages,
            }
        result = impl(
            query=query,
            key=key,
            value=value,
            layer_idx=layer_idx,
            num_layers=num_layers,
            softmax_scale=softmax_scale,
            initial_state=initial_state,
            reverse=reverse,
            cu_seqlens=cu_seqlens,
            **impl_kwargs,
        )

        if isinstance(result, tuple):
            if return_state:
                return result
            else:
                return result[0]
        return result

    def heuristic_cfg(self, inv: Invocation[LightningAttentionConfig, Array]) -> LightningAttentionConfig:
        """Provide default configuration with block sizes.

        Args:
            inv: Invocation object containing arguments and metadata

        Returns:
            Default configuration with conservative block sizes suitable for
            typical lightning attention workloads across various layer depths
        """
        return LightningAttentionConfig(
            block_q=64,
            block_k=64,
            block_d=64,
            num_warps=4,
            num_stages=1,
            platform="auto",
            backend="any",
        )

    def heuristic_cfg_gpu(self, inv: Invocation[LightningAttentionConfig, Array]) -> LightningAttentionConfig:
        """Provide GPU-optimized default configuration for Lightning Attention."""
        q = inv.kwargs.get("query")
        if q is None and len(inv.args) >= 1:
            q = inv.args[0]
        v = inv.kwargs.get("value")
        if v is None and len(inv.args) >= 3:
            v = inv.args[2]
        head_k = int(q.shape[-1]) if getattr(q, "shape", None) else 64
        head_v = int(v.shape[-1]) if getattr(v, "shape", None) else head_k
        block_k = 128 if head_k >= 128 else 64
        block_d = 128 if head_v >= 128 else 64
        num_warps = 8 if (block_k >= 128 and block_d >= 128) else 4
        return LightningAttentionConfig(
            block_q=64,
            block_k=block_k,
            block_d=block_d,
            num_warps=num_warps,
            num_stages=2 if (block_k >= 128 or block_d >= 128) else 1,
            platform="triton",
            backend="gpu",
        )

    def candidate_cfgs(self, inv: Invocation[LightningAttentionConfig, Array]):
        """Generate candidate configurations for autotuning.

        Args:
            inv: Invocation object containing arguments and metadata

        Returns:
            List of candidate configurations to benchmark during autotuning

        Note:
            Lightning attention's layer-aware design means performance may vary
            across layer depths. Candidates cover a range of block sizes.
        """
        block_configs = [
            (64, 64, 64, 4, 1),
            (128, 64, 64, 4, 2),
            (128, 128, 64, 8, 2),
        ]

        candidates = []
        for block_q, block_k, block_d, num_warps, num_stages in block_configs:
            candidates.append(
                LightningAttentionConfig(
                    block_q=block_q,
                    block_k=block_k,
                    block_d=block_d,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    platform="auto",
                    backend="any",
                )
            )

        return candidates

    def candidate_cfgs_gpu(self, inv: Invocation[LightningAttentionConfig, Array]):
        """Generate GPU candidates for Lightning Attention.

        The sequential Triton recurrent kernel tiles ``(block_k, block_v)``
        (``block_q`` is unused on Triton), so Triton candidates sweep distinct
        ``(block_k, block_d, num_warps, num_stages)`` combinations.
        """
        requested = inv.kwargs.get("platform", None)
        platforms = ("triton", "tilelang", "xla") if requested in (None, "auto") else (str(requested),)
        triton_configs = [
            (64, 32, 4, 1),
            (64, 64, 4, 1),
            (64, 64, 4, 2),
            (128, 64, 4, 2),
            (64, 128, 4, 2),
            (128, 128, 8, 2),
        ]
        tilelang_configs = [
            (64, 64, 64, 4, 1),
            (128, 128, 64, 4, 2),
            (128, 128, 128, 8, 2),
        ]
        candidates: list[LightningAttentionConfig] = []
        if "triton" in platforms:
            for block_k, block_d, num_warps, num_stages in triton_configs:
                candidates.append(
                    LightningAttentionConfig(
                        block_q=64,
                        block_k=block_k,
                        block_d=block_d,
                        num_warps=num_warps,
                        num_stages=num_stages,
                        platform="triton",
                        backend="gpu",
                    )
                )
        if "tilelang" in platforms:
            for block_q, block_k, block_d, num_warps, num_stages in tilelang_configs:
                candidates.append(
                    LightningAttentionConfig(
                        block_q=block_q,
                        block_k=block_k,
                        block_d=block_d,
                        num_warps=num_warps,
                        num_stages=num_stages,
                        platform="tilelang",
                        backend="gpu",
                    )
                )
        if "xla" in platforms:
            candidates.append(
                LightningAttentionConfig(
                    block_q=64,
                    block_k=64,
                    block_d=64,
                    num_warps=4,
                    num_stages=1,
                    platform="xla",
                    backend="any",
                )
            )
        return candidates or self.candidate_cfgs(inv)

    def candidate_cfgs_tpu(self, inv: Invocation[LightningAttentionConfig, Array]):
        """Generate TPU candidates for the XLA Lightning Attention path."""
        return [
            LightningAttentionConfig(
                block_q=64,
                block_k=64,
                block_d=64,
                num_warps=4,
                num_stages=1,
                platform="xla",
                backend="any",
            )
        ]

    heuristic_cfg_shard_map = heuristic_cfg
    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map = candidate_cfgs
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_shard_map_tpu = candidate_cfgs_tpu


_lightning_executor: Executor[LightningAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "autotune"),
            validate_backward=True,
        ),
        tuner=Tuner(warmup=5, iters=100),
        persistent=PersistentCache("lightning-attention"),
    )
)


def lightning_attention(
    query: Float[Array, "batch seq_len num_heads qk_head_dim"],
    key: Float[Array, "batch seq_len num_kv_heads qk_head_dim"],
    value: Float[Array, "batch seq_len num_kv_heads v_head_dim"],
    initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
    cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,
    /,
    *,
    layer_idx: int,
    num_layers: int,
    softmax_scale: float | None = None,
    reverse: bool = False,
    return_state: bool = False,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: LightningAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | tuple[PartitionSpec | None, ...] | None = None,
    sequence_axis_name: str | None = None,
) -> (
    Float[Array, "batch seq_len num_heads v_head_dim"]
    | tuple[
        Float[Array, "batch seq_len num_heads v_head_dim"],
        Float[Array, "... num_heads qk_head_dim v_head_dim"],
    ]
):
    """Execute lightning attention with automatic optimization.

    Lightning attention is an efficient attention mechanism that uses
    layer-specific optimizations for improved performance.

    Args:
        query: Query tensor ``[batch, seq_len, num_heads, qk_head_dim]``.
        key: Key tensor ``[batch, seq_len, num_kv_heads, qk_head_dim]``.
        value: Value tensor ``[batch, seq_len, num_kv_heads, v_head_dim]``.
        initial_state: Optional initial recurrent state
            ``[..., num_heads, qk_head_dim, v_head_dim]``. Used for streaming
            inference or continuation across document boundaries.
        cu_seqlens: Cumulative sequence lengths for variable-length batches
            ``[num_seqs + 1]``. When ``None``, the full batch dimension is
            treated as a single sequence.
        layer_idx: Zero-indexed layer position in the model. Passed through to
            the backend for layer-specific optimisation strategies.
        num_layers: Total number of layers in the model. Together with
            ``layer_idx``, enables depth-aware tuning.
        softmax_scale: Scaling factor applied to intra-chunk attention scores.
            Defaults to ``1 / sqrt(qk_head_dim)`` inside the kernel.
        reverse: If ``True``, process the sequence in reverse order (for
            bidirectional models).
        return_state: If ``True``, return a ``(output, final_state)`` tuple
            instead of just the output tensor.
        platform: Override platform selection (``"triton"``, ``"pallas"``,
            ``"cuda"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`~.configs.LightningAttentionConfig` override
            (block sizes, warp count, pipeline stages).

    Returns:
        If ``return_state=False``: Attention output
            ``[batch, seq_len, num_heads, v_head_dim]``.
        If ``return_state=True``: Tuple of
            ``(output, final_state)`` where ``final_state`` has shape
            ``[..., num_heads, qk_head_dim, v_head_dim]``.

    Example:
        >>> out = lightning_attention(query, key, value, layer_idx=5, num_layers=32)

        >>> out = lightning_attention(
        ...     query, key, value, layer_idx=0, num_layers=24, softmax_scale=0.125
        ... )

        >>> out = lightning_attention(
        ...     query, key, value, layer_idx=10, num_layers=32, cu_seqlens=cu_seqs
        ... )

        >>> out = lightning_attention(
        ...     query, key, value, layer_idx=0, num_layers=24, platform="pallas"
        ... )
    """
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    sp_kwargs = {"sequence_axis_name": sequence_axis_name} if (method == "shard_map" and sequence_axis_name) else {}
    return _lightning_executor(
        LightningAttention(),
        query=query,
        key=key,
        value=value,
        layer_idx=layer_idx,
        num_layers=num_layers,
        softmax_scale=softmax_scale,
        initial_state=initial_state,
        reverse=reverse,
        cu_seqlens=cu_seqlens,
        return_state=return_state,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
        **sp_kwargs,
    )
