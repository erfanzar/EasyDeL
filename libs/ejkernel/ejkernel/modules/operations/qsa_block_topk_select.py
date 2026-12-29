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

"""Public operation wrapper for differentiable QSA block top-k selection."""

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

_PlatformName = Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"]


@dataclass
class QSABlockTopKSelectConfig(BaseOperationConfig):
    """Configuration for :class:`QSABlockTopKSelect`.

    Args:
        q_chunk_size: Query tile size for the XLA fallback scan.
        platform: Target implementation family (``"tilelang"``, ``"xla"``, ``"auto"``).
        backend: Hardware backend target (``"gpu"``, ``"tpu"``, ``"any"``).
    """

    q_chunk_size: int = 64

    __hash__ = hash_fn


_CFG_FIELDS = frozenset(getattr(QSABlockTopKSelectConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: QSABlockTopKSelectConfig | dict | None) -> QSABlockTopKSelectConfig:
    if cfg is None:
        return QSABlockTopKSelectConfig()
    if isinstance(cfg, dict):
        return QSABlockTopKSelectConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


def _ensure_xla_registered(op_id: str) -> None:
    if not any(s.platform == Platform.XLA for s in kernel_registry.list_implementations(op_id)):
        import_module("ejkernel.kernels._xla.qsa_block_topk_select")


def _ensure_tilelang_registered(op_id: str) -> None:
    if not any(s.platform == Platform.TILELANG for s in kernel_registry.list_implementations(op_id)):
        import_module("ejkernel.kernels._tilelang.qsa_block_topk_select")


class QSABlockTopKSelect(Kernel[QSABlockTopKSelectConfig, tuple[Array, Array]]):
    """Differentiable QSA block top-k selection (TileLang GPU + XLA fallback)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize the operation under ``op_id="qsa_block_topk_select"``."""
        super().__init__(op_id="qsa_block_topk_select")

    def get_impl(self, cfg: QSABlockTopKSelectConfig):
        """Resolve the registry implementation for ``cfg``."""
        _ensure_xla_registered(self.op_id)
        requested = cfg.platform
        try:
            is_gpu = jax.default_backend() in ("gpu", "cuda")
        except Exception:
            is_gpu = False
        tl_module = "ejkernel.kernels._tilelang.qsa_block_topk_select"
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
        q_roped: Float[Array, "batch q_len num_heads head_dim"],
        block_keys: Float[Array, "batch num_blocks head_dim"],
        complete: Bool[Array, "batch num_blocks"],
        block_end: Int[Array, "batch num_blocks"],
        q_idx: Int[Array, "batch q_len"],
        q_valid: Bool[Array, "batch q_len"],
        block_seg: Int[Array, "batch num_blocks"] | None = None,
        q_seg: Int[Array, "batch q_len"] | None = None,
        *,
        k_pick: int,
        sm_scale: float | None = None,
        precision: jax.lax.PrecisionLike = None,
        q_chunk_size: int | None = None,
        platform: _PlatformName | None = None,
        cfg: QSABlockTopKSelectConfig,
    ) -> tuple[Array, Array]:
        """Execute QSA block top-k selection on the selected backend."""
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = QSABlockTopKSelectConfig(
                q_chunk_size=cfg.q_chunk_size,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            q_roped,
            block_keys,
            complete,
            block_end,
            q_idx,
            q_valid,
            block_seg,
            q_seg,
            k_pick=int(k_pick),
            sm_scale=sm_scale,
            precision=precision,
            q_chunk_size=int(cfg.q_chunk_size if q_chunk_size is None else q_chunk_size),
        )

    def heuristic_cfg(self, inv: Invocation[QSABlockTopKSelectConfig, tuple[Array, Array]]) -> QSABlockTopKSelectConfig:
        """Return default heuristic configuration."""
        _ = inv
        return QSABlockTopKSelectConfig(q_chunk_size=64, platform="auto", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[QSABlockTopKSelectConfig, tuple[Array, Array]]
    ) -> list[QSABlockTopKSelectConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        q_roped: Float[Array, "batch q_len num_heads head_dim"],
        block_keys: Float[Array, "batch num_blocks head_dim"],
        complete: Bool[Array, "batch num_blocks"],
        block_end: Int[Array, "batch num_blocks"],
        q_idx: Int[Array, "batch q_len"],
        q_valid: Bool[Array, "batch q_len"],
        block_seg: Int[Array, "batch num_blocks"] | None = None,
        q_seg: Int[Array, "batch q_len"] | None = None,
        *,
        k_pick: int,
        sm_scale: float | None = None,
        precision: jax.lax.PrecisionLike = None,
        q_chunk_size: int | None = None,
        platform: _PlatformName | None = None,
        cfg: QSABlockTopKSelectConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec] | PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper over the given (non-None) array operands."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        all_ops = (q_roped, block_keys, complete, block_end, q_idx, q_valid, block_seg, q_seg)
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
        resolved_out_specs = (out_specs, out_specs) if isinstance(out_specs, PartitionSpec) else out_specs
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(*present_args):
            slots: list[Array | None] = [None] * len(all_ops)
            for idx, val in zip(present_indices, present_args, strict=True):
                slots[idx] = val
            return self.run(
                *slots,
                k_pick=k_pick,
                sm_scale=sm_scale,
                precision=precision,
                q_chunk_size=q_chunk_size,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=packed_specs,
            out_specs=resolved_out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, packed_args


_qsa_block_topk_select_executor: Executor[QSABlockTopKSelectConfig, tuple[Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("qsa-block-topk-select", cfg_type=QSABlockTopKSelectConfig),
    )
)


def qsa_block_topk_select(
    q_roped: Float[Array, "batch q_len num_heads head_dim"],
    block_keys: Float[Array, "batch num_blocks head_dim"],
    complete: Bool[Array, "batch num_blocks"],
    block_end: Int[Array, "batch num_blocks"],
    q_idx: Int[Array, "batch q_len"],
    q_valid: Bool[Array, "batch q_len"],
    block_seg: Int[Array, "batch num_blocks"] | None = None,
    q_seg: Int[Array, "batch q_len"] | None = None,
    *,
    k_pick: int,
    sm_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int | None = None,
    platform: _PlatformName | None = None,
    cfg: QSABlockTopKSelectConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec] | PartitionSpec | None = None,
) -> tuple[Array, Array]:
    """Select top-``k_pick`` QSA blocks and return differentiable float32 selected scores.

    Args:
        q_roped: Roped indexer queries ``[batch, q_len, num_heads, head_dim]``.
        block_keys: Normed, roped pooled block keys ``[batch, num_blocks, head_dim]``.
        complete: Boolean mask of complete blocks ``[batch, num_blocks]``.
        block_end: Inclusive end token position of each block ``[batch, num_blocks]``.
        q_idx: Physical KV-aligned query position ``[batch, q_len]``.
        q_valid: Live query flag ``[batch, q_len]``.
        block_seg: Optional packed segment ID per block ``[batch, num_blocks]``.
        q_seg: Optional packed segment ID per query ``[batch, q_len]``.
        k_pick: Number of blocks selected per query (static).
        sm_scale: Score scale; defaults to ``head_dim ** -0.5``.
        precision: Optional JAX matmul precision hint.
        q_chunk_size: Optional XLA query chunk size override.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`QSABlockTopKSelectConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for the given (non-None) array operands.
        out_specs: Partition spec (or 2-tuple of specs) for ``(picked_idx, selected_scores)``.

    Returns:
        Tuple ``(picked_idx, selected_scores)`` of shapes ``[batch, q_len, k_pick]``
        with dtypes ``(int32, float32)``.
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
    return _qsa_block_topk_select_executor(
        QSABlockTopKSelect(),
        q_roped,
        block_keys,
        complete,
        block_end,
        q_idx,
        q_valid,
        block_seg,
        q_seg,
        k_pick=k_pick,
        sm_scale=sm_scale,
        precision=precision,
        q_chunk_size=q_chunk_size,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "QSABlockTopKSelect",
    "QSABlockTopKSelectConfig",
    "qsa_block_topk_select",
)
