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


"""GLA (Gated Linear Attention) module with automatic optimization.

This module implements Gated Linear Attention (GLA), an efficient attention mechanism
that uses gating to control information flow. GLA combines linear attention
properties with learned gates to achieve both efficiency and expressiveness.

Key features of Gated Linear Attention:
    - Linear complexity: O(T) time and O(KxV) memory per head
    - Dual gating mechanism: Token-level (g) and layer-level (g_gamma) gates
    - Recurrent formulation with explicit state management
    - Support for variable-length sequences and bidirectional processing
    - Seamless integration with transformer architectures

The algorithm implements a gated recurrent attention mechanism:
    At each timestep t:
        kv_t = k_t^T @ v_t                    (outer product)
        g_t = sigmoid(g) * g_gamma            (combined gating)
        h_t = g_t * h_{t-1} + (1 - g_t) * kv_t  (gated state update)
        o_t = q_t^T @ h_t                     (output computation)

    where:
        - h is the state matrix [num_heads, K, V] per batch
        - g controls how much of the previous state to retain
        - The gating allows selective memory of past information

The gating mechanism provides fine-grained control:
    - g (token-level gates): Applied to query representations, controlling
      information flow at each position [batch, seq_len, num_heads, head_dim]
    - g_gamma (layer-level gates): Scalar gates controlling overall attention
      strength per head [batch, num_heads]

Mathematical formulation:
    GLA can be viewed as a gated variant of linear attention:
        o_t = Σ_{i≤t} α_i(t) · (k_i^T · v_i) · q_t

    where α_i(t) are data-dependent decay factors computed from the gates,
    enabling the model to learn optimal retention patterns.

Supports:
    - Variable sequence lengths via cu_seqlens (cumulative sequence lengths)
    - Reverse processing for bidirectional models
    - Initial state for continuation across chunks
    - Multi-head and grouped-query attention patterns
    - Custom softmax scaling

References:
    - Gated Linear Attention Transformers with Hardware-Efficient Training
      (Yang et al., 2023) https://arxiv.org/abs/2312.06635
    - Flash-Linear-Attention: https://github.com/sustcsonglin/flash-linear-attention
"""

from __future__ import annotations

import os
from typing import Literal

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
    local_head_count,
    plan_ulysses_heads,
    slice_head_param_for_rank,
    slice_heads_for_rank,
    spec_uses_axis,
    ulysses_secondary_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import GLAttentionConfig


class GLAttention(Kernel[GLAttentionConfig, Array]):
    """Gated Linear Attention with custom optimization logic.

    Implements gated linear attention combining the efficiency of linear attention
    with learnable gating mechanisms for better expressiveness. The gating controls
    information flow at both the query-key interaction and the state update levels,
    achieving O(N) complexity with O(KxV) memory per head.

    Features:
        - Gated attention computation with g (query gates) and g_gamma (layer-wise gates)
        - Support for initial hidden states for chunked/streaming processing
        - Bidirectional and reverse sequence processing
        - Variable-length sequence handling via cumulative lengths
        - Multiple platform support (Triton/Pallas/CUDA/XLA)
        - Automatic configuration caching for consistent performance
        - Optional autotuning to find optimal implementation

    The dual gating mechanism (g and g_gamma) allows fine-grained control:
        - g: Token-level gates applied to query representations
        - g_gamma: Layer-level gates controlling overall attention strength

    Example:
        >>> from ejkernel.modules import GLAttention, create_default_executor
        >>>
        >>> # Basic usage
        >>> executor = create_default_executor()
        >>> gla = GLAttention()
        >>> output = executor(gla, query, key, value)
        >>>
        >>> # With gating for selective memory
        >>> output = executor(gla, query, key, value, g=gates, g_gamma=decay)
        >>>
        >>> # Streaming inference with state
        >>> output, state = executor(
        ...     gla, query, key, value,
        ...     initial_state=prev_state,
        ...     return_state=True
        ... )
    """

    def __init__(self):
        """Initialize GLA module.

        Sets up the kernel with the operation identifier for registry lookup
        and configuration management.
        """
        super().__init__(op_id="gla")

    def get_impl(self, cfg: GLAttentionConfig):
        """Get kernel implementation from registry.

        Args:
            cfg: Configuration specifying platform and backend

        Returns:
            Callable kernel implementation for gated linear attention

        Raises:
            ValueError: If no matching implementation is found
        """
        platform = detect_platform("gla", cfg.platform)
        return kernel_registry.get("gla", platform=platform, backend=cfg.backend)

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch seq_len num_heads qk_head_dim"],
        key: Float[Array, "batch seq_len num_kv_heads qk_head_dim"],
        value: Float[Array, "batch seq_len num_kv_heads v_head_dim"],
        g: Float[Array, "batch seq_len num_heads qk_head_dim"] | None = None,
        g_gamma: Float[Array, "... num_heads"] | None = None,
        initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
        cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,
        *,
        softmax_scale: float | None = None,
        reverse: bool = False,
        return_state: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: GLAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | tuple[PartitionSpec | None, ...] | None = None,
        check_vma: bool = False,
        sequence_axis_name: str | None = None,
    ):
        """Build a differentiable ``shard_map`` wrapper for GLA with Ulysses SP support."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        call_args = (query, key, value, g, g_gamma, initial_state, cu_seqlens)
        assert len(in_specs) == len(call_args), f"in_specs length {len(in_specs)} != call_args length {len(call_args)}"

        active_cfg = cfg if cfg is not None else self.heuristic_cfg(None)
        if isinstance(active_cfg, dict):
            active_cfg = GLAttentionConfig.from_dict(active_cfg)

        use_sp, sp_size = validate_sequence_sharding(
            "gla_attention",
            mesh,
            in_specs[0],
            seq_axis=1,
            sequence_axis_name=sequence_axis_name,
        )
        plan = None
        local_q_heads = 0
        if use_sp:
            assert sequence_axis_name is not None
            if cu_seqlens is not None:
                raise NotImplementedError("gla_attention Ulysses sequence parallelism does not support cu_seqlens.")
            local_q_heads = local_head_count(int(query.shape[2]), mesh, in_specs[0], head_axis=2)
            local_kv_heads = local_head_count(int(key.shape[2]), mesh, in_specs[1], head_axis=2)
            plan = plan_ulysses_heads(local_q_heads, local_kv_heads, sp_size, sequence_axis_name)
            if plan is None:
                raise ValueError(
                    f"gla_attention Ulysses sequence parallelism requires local query heads ({local_q_heads}) "
                    f"to be divisible by {sequence_axis_name!r} size ({sp_size}) and by local KV heads "
                    f"({local_kv_heads})."
                )
            if g is not None and not spec_uses_axis(in_specs[3], 1, sequence_axis_name):
                raise ValueError(
                    f"gla_attention Ulysses SP requires g dim 1 to shard on {sequence_axis_name!r}, got {in_specs[3]}."
                )
            out_spec_main = out_specs[0] if return_state and isinstance(out_specs, tuple) else out_specs
            if not spec_uses_axis(out_spec_main, 1, sequence_axis_name):
                raise ValueError(
                    f"gla_attention Ulysses SP requires output dim 1 to shard on {sequence_axis_name!r}, "
                    f"got {out_spec_main}."
                )

        k_seq_sharded = use_sp and spec_uses_axis(in_specs[1], 1, sequence_axis_name)
        v_seq_sharded = use_sp and spec_uses_axis(in_specs[2], 1, sequence_axis_name)

        def _wrapped(q, k, v, g_in, gamma_in, s0, cu_s):
            if use_sp:
                assert sequence_axis_name is not None and plan is not None
                q_u = ulysses_to_full_seq(q, sequence_axis_name, seq_axis=1, head_axis=2)
                k_u = ulysses_secondary_to_full_seq(k, plan, seq_axis=1, head_axis=2, is_seq_sharded=k_seq_sharded)
                v_u = ulysses_secondary_to_full_seq(v, plan, seq_axis=1, head_axis=2, is_seq_sharded=v_seq_sharded)
                g_u = None if g_in is None else ulysses_to_full_seq(g_in, sequence_axis_name, seq_axis=1, head_axis=2)
                gamma_u = slice_head_param_for_rank(
                    gamma_in, sequence_axis_name, head_axis=-1, sp_size=sp_size, local_heads=local_q_heads
                )
                s0_u = slice_heads_for_rank(s0, sequence_axis_name, head_axis=-3, sp_size=sp_size)
                res = self.run(
                    query=q_u,
                    key=k_u,
                    value=v_u,
                    g=g_u,
                    g_gamma=gamma_u,
                    softmax_scale=softmax_scale,
                    initial_state=s0_u,
                    reverse=reverse,
                    cu_seqlens=cu_s,
                    return_state=return_state,
                    platform=platform,
                    cfg=active_cfg,
                )
                if return_state:
                    out_u, state_u = res
                    return (
                        ulysses_to_sharded_seq(out_u, sequence_axis_name, seq_axis=1, head_axis=2),
                        gather_heads_across_sp(state_u, sequence_axis_name, head_axis=-3),
                    )
                return ulysses_to_sharded_seq(res, sequence_axis_name, seq_axis=1, head_axis=2)
            return self.run(
                query=q,
                key=k,
                value=v,
                g=g_in,
                g_gamma=gamma_in,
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
        g: Float[Array, "batch seq_len num_heads qk_head_dim"] | None = None,
        g_gamma: Float[Array, "... num_heads"] | None = None,
        softmax_scale: float | None = None,
        initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
        reverse: bool = False,
        cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,
        return_state: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: GLAttentionConfig,
    ) -> (
        Float[Array, "batch seq_len num_heads v_head_dim"]
        | tuple[
            Float[Array, "batch seq_len num_heads v_head_dim"],
            Float[Array, "... num_heads qk_head_dim v_head_dim"],
        ]
    ):
        """Execute gated linear attention computation.

        Args:
            query: Query tensor [batch, seq_len, num_heads, head_dim]
            key: Key tensor [batch, seq_len, num_kv_heads, head_dim]
            value: Value tensor [batch, seq_len, num_kv_heads, head_dim]
            g: Token-level gating tensor [batch, seq_len, num_heads, head_dim]
            g_gamma: Layer-level gating parameter [batch, num_heads]
            softmax_scale: Optional scaling factor for attention scores
            initial_state: Initial hidden state [batch, num_heads, head_dim, head_dim]
            reverse: If True, process sequence in reverse order
            cu_seqlens: Cumulative sequence lengths for variable-length sequences
            return_state: If True, return tuple (output, final_state) instead of just output
            platform: Optional platform override ("triton", "pallas", "cuda", "xla")
            cfg: Kernel configuration object

        Returns:
            If return_state=False: Gated attention output [batch, seq_len, num_heads, head_dim]
            If return_state=True: Tuple of (output, final_state) where final_state
                is [batch, num_heads, head_dim, head_dim]

        Note:
            Both g and g_gamma are optional. When provided, they enable more
            expressive attention patterns through learned gating.
        """

        if platform is not None:
            cfg = GLAttentionConfig(
                block_q=cfg.block_q,
                block_k=cfg.block_k,
                block_d=cfg.block_d,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        resolved_platform = detect_platform("gla", cfg.platform)
        impl = kernel_registry.get("gla", platform=resolved_platform, backend=cfg.backend)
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
            g=g,
            g_gamma=g_gamma,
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

    def heuristic_cfg(self, inv: Invocation[GLAttentionConfig, Array]) -> GLAttentionConfig:
        """Provide default configuration with block sizes.

        Args:
            inv: Invocation object containing arguments and metadata

        Returns:
            Default configuration with conservative block sizes suitable for
            typical gated linear attention workloads
        """
        return GLAttentionConfig(
            block_q=64,
            block_k=64,
            block_d=64,
            num_warps=4,
            num_stages=1,
            platform="auto",
            backend="any",
        )

    def heuristic_cfg_gpu(self, inv: Invocation[GLAttentionConfig, Array]) -> GLAttentionConfig:
        """Provide GPU-optimized default configuration for GLA."""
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
        return GLAttentionConfig(
            block_q=64,
            block_k=block_k,
            block_d=block_d,
            num_warps=num_warps,
            num_stages=2 if (block_k >= 128 or block_d >= 128) else 1,
            platform="triton",
            backend="gpu",
        )

    def candidate_cfgs(self, inv: Invocation[GLAttentionConfig, Array]):
        """Generate candidate configurations for autotuning.

        Args:
            inv: Invocation object containing arguments and metadata

        Returns:
            List of candidate configurations to benchmark during autotuning

        Note:
            GLA performance depends on the gating mechanism effectiveness and
            sequence length. Candidates are chosen for typical configurations.
        """
        block_configs = [(64, 64, 64, 4, 1)]

        candidates = []
        for block_q, block_k, block_d, num_warps, num_stages in block_configs:
            candidates.append(
                GLAttentionConfig(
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

    def candidate_cfgs_gpu(self, inv: Invocation[GLAttentionConfig, Array]):
        """Generate GPU candidates for GLA.

        The sequential Triton recurrent GLA kernel tiles only ``(block_k, block_v)``
        (``block_q`` is unused on Triton), so Triton candidates sweep distinct
        ``(block_k, block_d, num_warps, num_stages)`` combinations without
        duplicate ``block_q`` entries.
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
        candidates: list[GLAttentionConfig] = []
        if "triton" in platforms:
            for block_k, block_d, num_warps, num_stages in triton_configs:
                candidates.append(
                    GLAttentionConfig(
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
                    GLAttentionConfig(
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
                GLAttentionConfig(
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

    def candidate_cfgs_tpu(self, inv: Invocation[GLAttentionConfig, Array]):
        """Generate TPU candidates for the XLA GLA path."""
        return [
            GLAttentionConfig(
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


_gla_executor: Executor[GLAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "autotune"),
            validate_backward=True,
        ),
        tuner=Tuner(warmup=5, iters=100),
        persistent=PersistentCache("gla"),
    )
)


def gla_attention(
    query: Float[Array, "batch seq_len num_heads qk_head_dim"],
    key: Float[Array, "batch seq_len num_kv_heads qk_head_dim"],
    value: Float[Array, "batch seq_len num_kv_heads v_head_dim"],
    g: Float[Array, "batch seq_len num_heads qk_head_dim"] | None = None,
    g_gamma: Float[Array, "... num_heads"] | None = None,
    initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
    cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,
    /,
    *,
    softmax_scale: float | None = None,
    reverse: bool = False,
    return_state: bool = False,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: GLAttentionConfig | None = None,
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
    """Execute gated linear attention with automatic optimization.

    Convenience function that uses a default executor and GLA module.

    Args:
        query: Query tensor [batch, seq_len, num_heads, head_dim]
        key: Key tensor [batch, seq_len, num_kv_heads, head_dim]
        value: Value tensor [batch, seq_len, num_kv_heads, head_dim]
        g: Gating tensor [batch, seq_len, num_heads, head_dim]
        g_gamma: Gating gamma [batch, num_heads]
        softmax_scale: Scaling factor for attention
        initial_state: Initial state for recurrent computation
        reverse: Whether to process sequence in reverse
        cu_seqlens: Cumulative sequence lengths for variable-length sequences
        return_state: If True, return tuple (output, final_state) instead of just output
        platform: Specific platform to use ("triton", "pallas", "cuda", or "xla")

    Returns:
        If return_state=False: Attention output with same shape as query
        If return_state=True: Tuple of (output, final_state)

    Example:
        >>>
        >>> out = gla_attention(query, key, value)
        >>>
        >>>
        >>> out = gla_attention(query, key, value, g=gates, g_gamma=gamma)
        >>>
        >>>
        >>> out = gla_attention(query, key, value, cu_seqlens=cu_seqs)
        >>>
        >>>
        >>> out = gla_attention(..., platform="triton")
    """
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    sp_kwargs = {"sequence_axis_name": sequence_axis_name} if (method == "shard_map" and sequence_axis_name) else {}
    return _gla_executor(
        GLAttention(),
        query=query,
        key=key,
        value=value,
        g=g,
        g_gamma=g_gamma,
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
