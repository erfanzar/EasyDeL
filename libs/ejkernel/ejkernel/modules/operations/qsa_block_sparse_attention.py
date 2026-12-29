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

"""Public operation wrapper for differentiable QSA block-gathered sparse attention."""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Literal

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib import hash_fn
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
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
from .configs import BaseOperationConfig

_PlatformName = Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"]


@dataclass
class QSABlockSparseAttentionConfig(BaseOperationConfig):
    """Configuration for :class:`QSABlockSparseAttention`.

    Args:
        q_chunk_size: Query tile size for the XLA fallback scan.
        kv_token_chunk_size: KV token tile size for the XLA fallback scan.
        platform: Target implementation family (``"tilelang"``, ``"xla"``, ``"auto"``).
        backend: Hardware backend target (``"gpu"``, ``"tpu"``, ``"any"``).
    """

    q_chunk_size: int = 64
    kv_token_chunk_size: int = 256

    __hash__ = hash_fn


_CFG_FIELDS = frozenset(getattr(QSABlockSparseAttentionConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: QSABlockSparseAttentionConfig | dict | None) -> QSABlockSparseAttentionConfig:
    if cfg is None:
        return QSABlockSparseAttentionConfig()
    if isinstance(cfg, dict):
        return QSABlockSparseAttentionConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


def _ensure_xla_registered(op_id: str) -> None:
    if not any(s.platform == Platform.XLA for s in kernel_registry.list_implementations(op_id)):
        import_module("ejkernel.kernels._xla.qsa_block_sparse_attention")


def _ensure_tilelang_registered(op_id: str) -> None:
    if not any(s.platform == Platform.TILELANG for s in kernel_registry.list_implementations(op_id)):
        import_module("ejkernel.kernels._tilelang.qsa_block_sparse_attention")


class QSABlockSparseAttention(Kernel[QSABlockSparseAttentionConfig, Array]):
    """Differentiable QSA block-gathered sparse attention (TileLang GPU + XLA fallback).

    Prefers the native Blackwell/Hopper TileLang GPU kernel when running on
    NVIDIA GPUs with ``tilelang`` + ``jax_tvm_ffi`` available, and falls back
    to the exact XLA implementation everywhere else.
    """

    version = "1"

    def __init__(self) -> None:
        """Initialize the operation under ``op_id="qsa_block_sparse_attention"``."""
        super().__init__(op_id="qsa_block_sparse_attention")

    def get_impl(self, cfg: QSABlockSparseAttentionConfig):
        """Resolve the registry implementation for ``cfg``."""
        _ensure_xla_registered(self.op_id)
        requested = cfg.platform
        try:
            is_gpu = jax.default_backend() in ("gpu", "cuda")
        except Exception:
            is_gpu = False
        tl_module = "ejkernel.kernels._tilelang.qsa_block_sparse_attention"
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and is_gpu
            and has_tilelang_ffi_support()
            and find_spec(tl_module) is not None
        )
        if requested in (Platform.TILELANG, "tilelang"):
            platform = Platform.XLA
            if tilelang_ok:
                _ensure_tilelang_registered(self.op_id)
                platform = Platform.TILELANG
        else:
            if requested in (None, "auto") and tilelang_ok:
                _ensure_tilelang_registered(self.op_id)
            platform = detect_platform(self.op_id, requested, prefer_pallas=False, prefer_tilelang=tilelang_ok)
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        query: Float[Array, "batch q_len num_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads value_dim"],
        block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
        selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
        tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        q_phys_indices: Int[Array, "batch q_len"] | None = None,
        key_valid: Bool[Array, "batch kv_len"] | None = None,
        q_segment_ids: Int[Array, "batch q_len"] | None = None,
        kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
        *,
        block_size: int,
        softmax_scale: float | None = None,
        causal: bool = True,
        softmax_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.PrecisionLike = None,
        q_chunk_size: int | None = None,
        kv_token_chunk_size: int | None = None,
        platform: _PlatformName | None = None,
        cfg: QSABlockSparseAttentionConfig,
    ) -> Array:
        """Execute QSA block-gathered sparse attention on the selected backend."""
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = QSABlockSparseAttentionConfig(
                q_chunk_size=cfg.q_chunk_size,
                kv_token_chunk_size=cfg.kv_token_chunk_size,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query,
            key,
            value,
            block_starts,
            selected_block_scores,
            tail_indices,
            q_positions,
            kv_positions,
            q_phys_indices,
            key_valid,
            q_segment_ids,
            kv_segment_ids,
            block_size=int(block_size),
            softmax_scale=softmax_scale,
            causal=bool(causal),
            softmax_dtype=softmax_dtype,
            precision=precision,
            q_chunk_size=int(cfg.q_chunk_size if q_chunk_size is None else q_chunk_size),
            kv_token_chunk_size=int(cfg.kv_token_chunk_size if kv_token_chunk_size is None else kv_token_chunk_size),
        )

    def heuristic_cfg(self, inv: Invocation[QSABlockSparseAttentionConfig, Array]) -> QSABlockSparseAttentionConfig:
        """Return default heuristic configuration."""
        _ = inv
        return QSABlockSparseAttentionConfig(q_chunk_size=64, kv_token_chunk_size=256, platform="auto", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[QSABlockSparseAttentionConfig, Array]
    ) -> list[QSABlockSparseAttentionConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch q_len num_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads value_dim"],
        block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
        selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
        tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        q_phys_indices: Int[Array, "batch q_len"] | None = None,
        key_valid: Bool[Array, "batch kv_len"] | None = None,
        q_segment_ids: Int[Array, "batch q_len"] | None = None,
        kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
        *,
        block_size: int,
        softmax_scale: float | None = None,
        causal: bool = True,
        softmax_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.PrecisionLike = None,
        q_chunk_size: int | None = None,
        kv_token_chunk_size: int | None = None,
        platform: _PlatformName | None = None,
        cfg: QSABlockSparseAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper over the given (non-None) array operands.

        ``in_specs`` may have one spec per non-``None`` operand in canonical order
        ``(query, key, value, block_starts, selected_block_scores, tail_indices,
        q_positions, kv_positions, q_phys_indices, key_valid, q_segment_ids,
        kv_segment_ids)`` OR 12 specs covering all slots.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        all_ops = (
            query,
            key,
            value,
            block_starts,
            selected_block_scores,
            tail_indices,
            q_positions,
            kv_positions,
            q_phys_indices,
            key_valid,
            q_segment_ids,
            kv_segment_ids,
        )
        present_indices = tuple(i for i, op in enumerate(all_ops) if op is not None)
        if len(in_specs) == len(all_ops):
            packed_specs = tuple(in_specs[i] for i in present_indices)
        elif len(in_specs) == len(present_indices):
            packed_specs = tuple(in_specs)
        else:
            raise ValueError(
                f"in_specs must have {len(present_indices)} (present operands) or {len(all_ops)} entries, "
                f"got {len(in_specs)}."
            )
        packed_args = tuple(all_ops[i] for i in present_indices)
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(*present_args):
            slots: list[Array | None] = [None] * len(all_ops)
            for idx, val in zip(present_indices, present_args, strict=True):
                slots[idx] = val
            return self.run(
                *slots,
                block_size=block_size,
                softmax_scale=softmax_scale,
                causal=causal,
                softmax_dtype=softmax_dtype,
                precision=precision,
                q_chunk_size=q_chunk_size,
                kv_token_chunk_size=kv_token_chunk_size,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=packed_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, packed_args


_qsa_block_sparse_attention_executor: Executor[QSABlockSparseAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("qsa-block-sparse-attention", cfg_type=QSABlockSparseAttentionConfig),
    )
)


def qsa_block_sparse_attention(
    query: Float[Array, "batch q_len num_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads value_dim"],
    block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
    selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
    tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    q_phys_indices: Int[Array, "batch q_len"] | None = None,
    key_valid: Bool[Array, "batch kv_len"] | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    *,
    block_size: int,
    softmax_scale: float | None = None,
    causal: bool = True,
    softmax_dtype: jnp.dtype = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int | None = None,
    kv_token_chunk_size: int | None = None,
    platform: _PlatformName | None = None,
    cfg: QSABlockSparseAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Array:
    """Differentiable QSA block-gathered sparse attention with online float32 softmax.

    Args:
        query: Queries ``[batch, q_len, num_heads, head_dim]``.
        key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Values ``[batch, kv_len, num_kv_heads, value_dim]``.
        block_starts: Starting KV token indices of selected blocks
            ``[batch, idx_heads, q_len, k_blocks]``, ``-1`` for empty slots.
        selected_block_scores: Optional float32 block scores
            ``[batch, idx_heads, q_len, k_blocks]`` attached as a zero-primal
            straight-through additive logit bias.
        tail_indices: Optional trailing token indices
            ``[batch, idx_heads, q_len, tail_width]`` (``-1``-padded) attended
            with zero STE bias.
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional key positions ``[batch, kv_len]``.
        q_phys_indices: Optional physical KV-aligned query offsets ``[batch, q_len]``.
        key_valid: Optional boolean padding mask ``[batch, kv_len]``.
        q_segment_ids: Optional packed query segment IDs ``[batch, q_len]``.
        kv_segment_ids: Optional packed key segment IDs ``[batch, kv_len]``.
        block_size: Consecutive tokens in each selected block.
        softmax_scale: Multiplicative logit scale; defaults to ``head_dim ** -0.5``.
        causal: Whether to enforce causal visibility.
        softmax_dtype: Accumulation dtype for softmax (always promoted to float32).
        precision: Optional JAX matmul precision hint.
        q_chunk_size: Optional XLA query chunk size override.
        kv_token_chunk_size: Optional XLA KV token chunk size override.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`QSABlockSparseAttentionConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for the given (non-None) array operands.
        out_specs: Partition spec for the output.

    Returns:
        Attention outputs ``[batch, q_len, num_heads, value_dim]`` in ``query.dtype``.
    """
    if cfg is not None:
        cfg_platform = cfg.get("platform") if isinstance(cfg, dict) else cfg.platform
        if platform is None and cfg_platform == Platform.TILELANG:
            platform = str(cfg_platform)
        if platform == Platform.TILELANG:
            backend = cfg.get("backend", Backend.ANY) if isinstance(cfg, dict) else cfg.backend
            if backend not in (Backend.ANY, Backend.GPU):
                platform = "xla"
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _qsa_block_sparse_attention_executor(
        QSABlockSparseAttention(),
        query,
        key,
        value,
        block_starts,
        selected_block_scores,
        tail_indices,
        q_positions,
        kv_positions,
        q_phys_indices,
        key_valid,
        q_segment_ids,
        kv_segment_ids,
        block_size=block_size,
        softmax_scale=softmax_scale,
        causal=causal,
        softmax_dtype=softmax_dtype,
        precision=precision,
        q_chunk_size=q_chunk_size,
        kv_token_chunk_size=kv_token_chunk_size,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "QSABlockSparseAttention",
    "QSABlockSparseAttentionConfig",
    "qsa_block_sparse_attention",
)
