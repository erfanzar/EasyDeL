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

"""Public operation wrapper for QSA block-aligned paged sparse gather attention."""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Literal

import jax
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


@dataclass
class QSAPagedAttentionConfig(BaseOperationConfig):
    """Configuration for :class:`QSAPagedAttention`.

    Args:
        chunk_size: Query-token chunk size for the XLA fallback loop.
        platform: Target implementation family (``"tilelang"``, ``"xla"``, ``"auto"``).
        backend: Hardware backend target (``"gpu"``, ``"tpu"``, ``"any"``).
    """

    chunk_size: int = 64

    __hash__ = hash_fn


_CFG_FIELDS = frozenset(getattr(QSAPagedAttentionConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: QSAPagedAttentionConfig | dict | None) -> QSAPagedAttentionConfig:
    if cfg is None:
        return QSAPagedAttentionConfig()
    if isinstance(cfg, dict):
        return QSAPagedAttentionConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


def _ensure_xla_registered(op_id: str) -> None:
    if not any(s.platform == Platform.XLA for s in kernel_registry.list_implementations(op_id)):
        import_module("ejkernel.kernels._xla.qsa_paged_attention")


def _ensure_tilelang_registered(op_id: str) -> None:
    if not any(s.platform == Platform.TILELANG for s in kernel_registry.list_implementations(op_id)):
        import_module("ejkernel.kernels._tilelang.qsa_paged_attention")


class QSAPagedAttention(Kernel[QSAPagedAttentionConfig, Array]):
    """Block-aligned paged sparse gather attention for QSA (Qwen4-MoE / Qwen4-Exp).

    Prefers the native Blackwell/Hopper TileLang GPU kernel when running on
    NVIDIA GPUs with ``tilelang`` + ``jax_tvm_ffi`` available, and falls back
    to the exact XLA implementation everywhere else.
    """

    version = "1"

    def __init__(self) -> None:
        """Initialize the operation under ``op_id="qsa_paged_attention"``."""
        super().__init__(op_id="qsa_paged_attention")

    def get_impl(self, cfg: QSAPagedAttentionConfig):
        """Resolve the registry implementation for ``cfg``.

        Args:
            cfg: Operation configuration selecting platform and backend.

        Returns:
            The registered ``qsa_paged_attention`` callable.
        """
        _ensure_xla_registered(self.op_id)
        requested = cfg.platform
        try:
            is_gpu = jax.default_backend() in ("gpu", "cuda")
        except Exception:
            is_gpu = False
        tl_module = "ejkernel.kernels._tilelang.qsa_paged_attention"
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
        queries: Float[Array, "total_tokens num_q_heads head_dim"],
        kv_pages: Float[Array, "num_pages page_size ... head_dim_padded"],
        block_tables: Int[Array, "num_seqs pages_per_seq"],
        block_ids: Int[Array, "total_tokens num_sel_blocks"],
        req_ids: Int[Array, "total_tokens"],
        logical_positions: Int[Array, "total_tokens"],
        valid: Bool[Array, "total_tokens"],
        *,
        compress_ratio: int,
        softmax_scale: float | None = None,
        pair_in_head_dim: bool = False,
        k_headdim: int | None = None,
        precision: jax.lax.PrecisionLike = None,
        chunk_size: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: QSAPagedAttentionConfig,
    ) -> Array:
        """Execute QSA paged sparse attention on the selected backend.

        Args:
            queries: Packed post-RoPE queries ``[total_tokens, num_q_heads, head_dim]``.
            kv_pages: Paged v3 KV storage (4D or 5D).
            block_tables: Request page table ``[num_seqs, pages_per_seq]``.
            block_ids: Selected complete logical block IDs ``[total_tokens, num_sel_blocks]``.
            req_ids: Request index per packed token ``[total_tokens]``.
            logical_positions: Zero-indexed logical token offset ``[total_tokens]``.
            valid: Live-token mask ``[total_tokens]``.
            compress_ratio: Consecutive tokens per QSA block.
            softmax_scale: Optional attention scale.
            pair_in_head_dim: Whether K and V share the trailing head-dim axis.
            k_headdim: Stored key width when ``pair_in_head_dim`` is ``True``.
            precision: Optional JAX matmul precision hint.
            chunk_size: Optional XLA chunk size override.
            platform: Optional platform override.
            cfg: Kernel configuration.

        Returns:
            Attention outputs ``[total_tokens, num_q_heads, head_dim]``.
        """
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = QSAPagedAttentionConfig(
                chunk_size=cfg.chunk_size,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            queries,
            kv_pages,
            block_tables,
            block_ids,
            req_ids,
            logical_positions,
            valid,
            compress_ratio=int(compress_ratio),
            softmax_scale=softmax_scale,
            pair_in_head_dim=bool(pair_in_head_dim),
            k_headdim=k_headdim,
            precision=precision,
            chunk_size=int(cfg.chunk_size if chunk_size is None else chunk_size),
        )

    def heuristic_cfg(self, inv: Invocation[QSAPagedAttentionConfig, Array]) -> QSAPagedAttentionConfig:
        """Return default heuristic configuration."""
        _ = inv
        return QSAPagedAttentionConfig(chunk_size=64, platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation[QSAPagedAttentionConfig, Array]) -> list[QSAPagedAttentionConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        queries: Float[Array, "total_tokens num_q_heads head_dim"],
        kv_pages: Float[Array, "num_pages page_size ... head_dim_padded"],
        block_tables: Int[Array, "num_seqs pages_per_seq"],
        block_ids: Int[Array, "total_tokens num_sel_blocks"],
        req_ids: Int[Array, "total_tokens"],
        logical_positions: Int[Array, "total_tokens"],
        valid: Bool[Array, "total_tokens"],
        *,
        compress_ratio: int,
        softmax_scale: float | None = None,
        pair_in_head_dim: bool = False,
        k_headdim: int | None = None,
        precision: jax.lax.PrecisionLike = None,
        chunk_size: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: QSAPagedAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for head-sharded or token-sharded execution.

        Args:
            queries: Packed post-RoPE queries ``[total_tokens, num_q_heads, head_dim]``.
            kv_pages: Paged v3 KV storage (4D or 5D).
            block_tables: Request page table ``[num_seqs, pages_per_seq]``.
            block_ids: Selected complete logical block IDs ``[total_tokens, num_sel_blocks]``.
            req_ids: Request index per packed token ``[total_tokens]``.
            logical_positions: Zero-indexed logical token offset ``[total_tokens]``.
            valid: Live-token mask ``[total_tokens]``.
            compress_ratio: Consecutive tokens per QSA block.
            softmax_scale: Optional attention scale.
            pair_in_head_dim: Whether K and V share the trailing head-dim axis.
            k_headdim: Stored key width when ``pair_in_head_dim`` is ``True``.
            precision: Optional JAX matmul precision hint.
            chunk_size: Optional XLA chunk size override.
            platform: Optional platform override.
            cfg: Optional kernel configuration.
            mesh: Device mesh.
            in_specs: Seven partition specs for ``(queries, kv_pages, block_tables, block_ids, req_ids,
                logical_positions, valid)``.
            out_specs: Output partition spec.
            check_vma: Forwarded to ``jax.shard_map``.

        Returns:
            Tuple ``(shard_map_fn, call_args)``.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 7:
            raise ValueError(f"in_specs must have 7 entries, got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(q_l, kv_l, bt_l, blk_l, req_l, log_l, val_l):
            return self.run(
                q_l,
                kv_l,
                bt_l,
                blk_l,
                req_l,
                log_l,
                val_l,
                compress_ratio=compress_ratio,
                softmax_scale=softmax_scale,
                pair_in_head_dim=pair_in_head_dim,
                k_headdim=k_headdim,
                precision=precision,
                chunk_size=chunk_size,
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
        return shard_map_fn, (queries, kv_pages, block_tables, block_ids, req_ids, logical_positions, valid)


_qsa_paged_attention_executor: Executor[QSAPagedAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("qsa-paged-attention", cfg_type=QSAPagedAttentionConfig),
    )
)


def qsa_paged_attention(
    queries: Float[Array, "total_tokens num_q_heads head_dim"],
    kv_pages: Float[Array, "num_pages page_size ... head_dim_padded"],
    block_tables: Int[Array, "num_seqs pages_per_seq"],
    block_ids: Int[Array, "total_tokens num_sel_blocks"],
    req_ids: Int[Array, "total_tokens"],
    logical_positions: Int[Array, "total_tokens"],
    valid: Bool[Array, "total_tokens"],
    /,
    *,
    compress_ratio: int,
    softmax_scale: float | None = None,
    pair_in_head_dim: bool = False,
    k_headdim: int | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: QSAPagedAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Array:
    """Attend QSA-selected contiguous KV blocks plus each token's incomplete tail block.

    Args:
        queries: Packed post-RoPE queries ``[total_tokens, num_q_heads, head_dim]``.
        kv_pages: Paged v3 KV storage (4D or 5D).
        block_tables: Request page table ``[num_seqs, pages_per_seq]``.
        block_ids: Selected complete logical block IDs ``[total_tokens, num_sel_blocks]``,
            ``-1``-padded.
        req_ids: Request index per packed token ``[total_tokens]``.
        logical_positions: Zero-indexed logical token offset ``[total_tokens]``.
        valid: Live-token mask ``[total_tokens]``.
        compress_ratio: Consecutive tokens per QSA block.
        softmax_scale: Optional attention scale; defaults to ``head_dim ** -0.5``.
        pair_in_head_dim: Whether K and V share the trailing head-dim axis.
        k_headdim: Stored key width when ``pair_in_head_dim`` is ``True``.
        precision: Optional JAX matmul precision hint.
        chunk_size: Optional XLA chunk size override.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`QSAPagedAttentionConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for the seven input arrays.
        out_specs: Partition spec for the output.

    Returns:
        Attention outputs ``[total_tokens, num_q_heads, head_dim]``.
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
    return _qsa_paged_attention_executor(
        QSAPagedAttention(),
        queries,
        kv_pages,
        block_tables,
        block_ids,
        req_ids,
        logical_positions,
        valid,
        compress_ratio=compress_ratio,
        softmax_scale=softmax_scale,
        pair_in_head_dim=pair_in_head_dim,
        k_headdim=k_headdim,
        precision=precision,
        chunk_size=chunk_size,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "QSAPagedAttention",
    "QSAPagedAttentionConfig",
    "qsa_paged_attention",
)
