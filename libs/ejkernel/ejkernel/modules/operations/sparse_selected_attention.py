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

"""Public operation wrapper for block-sparse selected (top-k mask) attention."""

from __future__ import annotations

import os
from typing import Literal

from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float

from ejkernel.kernels._registry import Backend, kernel_registry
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
from .configs import SparseSelectedAttentionConfig

_CFG_FIELDS = frozenset(getattr(SparseSelectedAttentionConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: SparseSelectedAttentionConfig | dict | None) -> SparseSelectedAttentionConfig:
    if cfg is None:
        return SparseSelectedAttentionConfig()
    if isinstance(cfg, dict):
        return SparseSelectedAttentionConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


class SparseSelectedAttention(Kernel[SparseSelectedAttentionConfig, Array]):
    """Block-sparse attention restricted to a boolean selection mask (Pallas TPU + XLA fallback)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize the operation under ``op_id="sparse_selected_attention"``."""
        super().__init__(op_id="sparse_selected_attention")

    def get_impl(self, cfg: SparseSelectedAttentionConfig):
        """Resolve the registry implementation for the configured platform/backend.

        Args:
            cfg: Operation configuration selecting platform and backend.

        Returns:
            The registered ``sparse_selected_attention`` callable.
        """
        platform = detect_platform(self.op_id, cfg.platform)
        return kernel_registry.get(self.op_id, platform=platform, backend=cfg.backend)

    def run(
        self,
        query: Float[Array, "batch seq_len num_heads qk_dim"],
        key: Float[Array, "batch seq_len num_kv_heads qk_dim"],
        value: Float[Array, "batch seq_len num_kv_heads v_dim"],
        mask: Bool[Array, "batch seq_len seq_len"],
        softmax_scale: float | None = None,
        causal: bool = True,
        block_q: int | None = None,
        block_k: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: SparseSelectedAttentionConfig,
    ) -> Float[Array, "batch seq_len num_heads v_dim"]:
        """Execute block-sparse selected attention on the selected backend.

        Args:
            query: Queries ``[B, S, H, Dk]``.
            key: Keys ``[B, S, H_kv, Dk]``.
            value: Values ``[B, S, H_kv, Dv]``.
            mask: Boolean selection mask ``[B, S, S]``.
            softmax_scale: Logit scale; defaults to ``Dk ** -0.5``.
            causal: Whether to enforce ``j <= i``.
            block_q: Optional query tile override.
            block_k: Optional key tile override.
            platform: Optional platform override.
            cfg: Kernel configuration.

        Returns:
            Attention output ``[B, S, H, Dv]`` in ``query.dtype``.
        """
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = SparseSelectedAttentionConfig(
                block_q=cfg.block_q,
                block_k=cfg.block_k,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query,
            key,
            value,
            mask,
            softmax_scale=softmax_scale,
            causal=causal,
            block_q=int(cfg.block_q if block_q is None else block_q),
            block_k=int(cfg.block_k if block_k is None else block_k),
        )

    def heuristic_cfg(self, inv: Invocation[SparseSelectedAttentionConfig, Array]) -> SparseSelectedAttentionConfig:
        """Return default heuristic configuration (512x512 tiles)."""
        return SparseSelectedAttentionConfig(block_q=512, block_k=512, platform="auto", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[SparseSelectedAttentionConfig, Array]
    ) -> list[SparseSelectedAttentionConfig]:
        """Return candidate configurations for tuning."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch seq_len num_heads qk_dim"],
        key: Float[Array, "batch seq_len num_kv_heads qk_dim"],
        value: Float[Array, "batch seq_len num_kv_heads v_dim"],
        mask: Bool[Array, "batch seq_len seq_len"],
        softmax_scale: float | None = None,
        causal: bool = True,
        block_q: int | None = None,
        block_k: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: SparseSelectedAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper over batch/head axes.

        Args:
            query: Queries ``[B, S, H, Dk]``.
            key: Keys ``[B, S, H_kv, Dk]``.
            value: Values ``[B, S, H_kv, Dv]``.
            mask: Boolean selection mask ``[B, S, S]``.
            softmax_scale: Logit scale.
            causal: Causal masking flag.
            block_q: Optional query tile override.
            block_k: Optional key tile override.
            platform: Optional platform override.
            cfg: Kernel configuration.
            mesh: Device mesh.
            in_specs: Partition specs for ``(query, key, value, mask)``.
            out_specs: Output partition spec.
            check_vma: Forwarded to ``jax.shard_map``.

        Returns:
            Tuple ``(shard_map_fn, call_args)``.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 4:
            raise ValueError(f"in_specs must have 4 entries for (query, key, value, mask), got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(q_local, k_local, v_local, m_local):
            return self.run(
                q_local,
                k_local,
                v_local,
                m_local,
                softmax_scale=softmax_scale,
                causal=causal,
                block_q=block_q,
                block_k=block_k,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, (query, key, value, mask)


_sparse_selected_attention_executor: Executor[SparseSelectedAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("sparse-selected-attention", cfg_type=SparseSelectedAttentionConfig),
    )
)


def sparse_selected_attention(
    query: Float[Array, "batch seq_len num_heads qk_dim"],
    key: Float[Array, "batch seq_len num_kv_heads qk_dim"],
    value: Float[Array, "batch seq_len num_kv_heads v_dim"],
    mask: Bool[Array, "batch seq_len seq_len"],
    /,
    softmax_scale: float | None = None,
    causal: bool = True,
    *,
    block_q: int | None = None,
    block_k: int | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: SparseSelectedAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "batch seq_len num_heads v_dim"]:
    """Attention restricted to a boolean selection mask, tiled and skipping empty tiles.

    Args:
        query: Queries ``[B, S, H, Dk]``.
        key: Keys ``[B, S, H_kv, Dk]``.
        value: Values ``[B, S, H_kv, Dv]``.
        mask: Boolean selection mask ``[B, S, S]``.
        softmax_scale: Logit scale; defaults to ``Dk ** -0.5``.
        causal: Also apply causal masking ``j <= i``.
        block_q: Optional query tile size override.
        block_k: Optional key tile size override.
        platform: Optional platform override (``"pallas"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`SparseSelectedAttentionConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(query, key, value, mask)``.
        out_specs: Partition spec for the output.

    Returns:
        Attention output ``[B, S, H, Dv]`` in ``query.dtype``.
    """
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _sparse_selected_attention_executor(
        SparseSelectedAttention(),
        query,
        key,
        value,
        mask,
        softmax_scale=softmax_scale,
        causal=causal,
        block_q=block_q,
        block_k=block_k,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "SparseSelectedAttention",
    "SparseSelectedAttentionConfig",
    "sparse_selected_attention",
)
