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

"""Public operation wrapper for packed/STE compressed-window attention."""

from __future__ import annotations

import os
from typing import Literal

import jax
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

from ejkernel.kernels._registry import Backend, kernel_registry
from ejkernel.kernels._xla.packed_compressed_window_attention import attach_selected_entry_ste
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
from .configs import PackedCompressedWindowAttentionConfig

_CFG_FIELDS = frozenset(getattr(PackedCompressedWindowAttentionConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: PackedCompressedWindowAttentionConfig | dict | None) -> PackedCompressedWindowAttentionConfig:
    if cfg is None:
        return PackedCompressedWindowAttentionConfig()
    if isinstance(cfg, dict):
        return PackedCompressedWindowAttentionConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


class PackedCompressedWindowAttention(Kernel[PackedCompressedWindowAttentionConfig, Array]):
    """Q-tiled packed-document compressed-window attention with optional selected-entry STE."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="packed_compressed_window_attention"``."""
        super().__init__(op_id="packed_compressed_window_attention")

    def get_impl(self, cfg: PackedCompressedWindowAttentionConfig):
        """Resolve the registry implementation for ``cfg``."""
        platform = detect_platform(self.op_id, cfg.platform)
        return kernel_registry.get(self.op_id, platform=platform, backend=cfg.backend)

    def run(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        kv: Float[Array, "batch kv_len head_dim"],
        softmax_aux: Float[Array, "num_heads"],
        token_valid: Array,
        q_segment_ids: Int[Array, "batch q_len"] | None = None,
        entry_topk: Int[Array, "batch q_len k"] | None = None,
        entry_bias: Float[Array, "..."] | None = None,
        selected_scores: Float[Array, "batch q_len k"] | None = None,
        *,
        softmax_scale: float | None = None,
        window: int | None = None,
        block_q: int | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: PackedCompressedWindowAttentionConfig,
    ) -> Float[Array, "batch num_heads q_len head_dim"]:
        """Execute packed/STE compressed-window attention on the selected backend."""
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = PackedCompressedWindowAttentionConfig(
                window=cfg.window,
                block_q=cfg.block_q,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query,
            kv,
            softmax_aux,
            token_valid,
            q_segment_ids=q_segment_ids,
            entry_topk=entry_topk,
            entry_bias=entry_bias,
            selected_scores=selected_scores,
            softmax_scale=softmax_scale,
            window=int(cfg.window if window is None else window),
            block_q=int(cfg.block_q if block_q is None else block_q),
            precision=precision,
        )

    def heuristic_cfg(
        self, inv: Invocation[PackedCompressedWindowAttentionConfig, Array]
    ) -> PackedCompressedWindowAttentionConfig:
        """Return default heuristic configuration."""
        return PackedCompressedWindowAttentionConfig(window=128, block_q=64, platform="auto", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[PackedCompressedWindowAttentionConfig, Array]
    ) -> list[PackedCompressedWindowAttentionConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        kv: Float[Array, "batch kv_len head_dim"],
        softmax_aux: Float[Array, "num_heads"],
        token_valid: Array,
        q_segment_ids: Int[Array, "batch q_len"] | None = None,
        entry_topk: Int[Array, "batch q_len k"] | None = None,
        entry_bias: Float[Array, "..."] | None = None,
        selected_scores: Float[Array, "batch q_len k"] | None = None,
        *,
        softmax_scale: float | None = None,
        window: int | None = None,
        block_q: int | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: PackedCompressedWindowAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper over batch/head axes."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        arrays = (query, kv, softmax_aux, token_valid, q_segment_ids, entry_topk, entry_bias, selected_scores)
        present = tuple(i for i, arr in enumerate(arrays) if arr is not None)
        if len(in_specs) == len(arrays):
            mapped_in_specs = tuple(in_specs[i] for i in present)
        elif len(in_specs) == len(present):
            mapped_in_specs = tuple(in_specs)
        else:
            raise ValueError(f"in_specs must have {len(arrays)} or {len(present)} entries, got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(*local):
            full: list[Array | None] = [None] * len(arrays)
            for i, arr in zip(present, local, strict=True):
                full[i] = arr
            return self.run(
                full[0],  # type: ignore[arg-type]
                full[1],  # type: ignore[arg-type]
                full[2],  # type: ignore[arg-type]
                full[3],  # type: ignore[arg-type]
                q_segment_ids=full[4],
                entry_topk=full[5],
                entry_bias=full[6],
                selected_scores=full[7],
                softmax_scale=softmax_scale,
                window=window,
                block_q=block_q,
                precision=precision,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=mapped_in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, tuple(arrays[i] for i in present)


_packed_compressed_window_attention_executor: Executor[PackedCompressedWindowAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache(
            "packed-compressed-window-attention",
            cfg_type=PackedCompressedWindowAttentionConfig,
        ),
    )
)


def packed_compressed_window_attention(
    query: Float[Array, "batch num_heads q_len head_dim"],
    kv: Float[Array, "batch kv_len head_dim"],
    softmax_aux: Float[Array, "num_heads"],
    token_valid: Array,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    entry_topk: Int[Array, "batch q_len k"] | None = None,
    entry_bias: Float[Array, "..."] | None = None,
    selected_scores: Float[Array, "batch q_len k"] | None = None,
    *,
    softmax_scale: float | None = None,
    window: int | None = None,
    block_q: int | None = None,
    precision: jax.lax.PrecisionLike = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: PackedCompressedWindowAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Q-tiled packed compressed-window attention with optional selected-entry STE.

    Args:
        query: Rotated queries ``[B, H, S, D]``.
        kv: Shared token + compressed-entry KV axis ``[B, S + T, D]``.
        softmax_aux: Per-head attention sink logits ``[H]``.
        token_valid: Per-key token validity ``[B, S]``.
        q_segment_ids: Optional packed-document segment ids ``[B, S]``
            (negative ids denote padding).
        entry_topk: Optional top-k selected compressed-entry indices ``[B, S, k]``.
        entry_bias: Optional dense compressed-entry bias ``[B, S, T]`` or ``[B, 1, S, T]``.
        selected_scores: Optional differentiable indexer scores ``[B, S, k]``
            attached via straight-through estimation.
        softmax_scale: Logit scale; defaults to ``D ** -0.5``.
        window: Sliding-window token span (default: 128).
        block_q: Query tile size (default: 64).
        precision: Optional JAX matmul precision.
        platform: Optional platform override (``"xla"``, ``"auto"``).
        cfg: Optional :class:`PackedCompressedWindowAttentionConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for input arrays.
        out_specs: Output partition spec.

    Returns:
        Attention output ``[B, H, S, D]`` in ``query.dtype``.
    """
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _packed_compressed_window_attention_executor(
        PackedCompressedWindowAttention(),
        query,
        kv,
        softmax_aux,
        token_valid,
        q_segment_ids=q_segment_ids,
        entry_topk=entry_topk,
        entry_bias=entry_bias,
        selected_scores=selected_scores,
        softmax_scale=softmax_scale,
        window=window,
        block_q=block_q,
        precision=precision,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "PackedCompressedWindowAttention",
    "PackedCompressedWindowAttentionConfig",
    "attach_selected_entry_ste",
    "packed_compressed_window_attention",
)
