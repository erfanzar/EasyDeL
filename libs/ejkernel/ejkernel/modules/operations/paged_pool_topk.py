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

"""Public operation wrapper for paged pool top-k selection."""

from __future__ import annotations

import os
from importlib import import_module
from importlib.util import find_spec
from typing import Literal

import jax
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array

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
from .configs import PagedPoolTopKConfig

_CFG_FIELDS = frozenset(getattr(PagedPoolTopKConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: PagedPoolTopKConfig | dict | None) -> PagedPoolTopKConfig:
    if cfg is None:
        return PagedPoolTopKConfig()
    if isinstance(cfg, dict):
        return PagedPoolTopKConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


class PagedPoolTopK(Kernel[PagedPoolTopKConfig, Array]):
    """Fused scoring and exact top-k over paged pool summaries.

    Defaults to Pallas on TPU when available and XLA elsewhere. Triton and
    TileLang GPU backends are explicit opt-ins (``platform="triton"`` or
    ``platform="tilelang"``); all backends share the exact XLA numerical and
    ordering contract.
    """

    version = "1"

    def __init__(self) -> None:
        """Initialize the operation under ``op_id="paged_pool_topk"``."""
        super().__init__(op_id="paged_pool_topk")

    def get_impl(self, cfg: PagedPoolTopKConfig):
        """Resolve the registry implementation for ``cfg``.

        Prefers Pallas on TPU, TileLang on NVIDIA GPU (lazily importing the
        TileLang registration when ``tilelang`` + ``jax_tvm_ffi`` are available),
        Triton when explicitly requested or when TileLang is unavailable, and
        XLA fallback everywhere else.

        Args:
            cfg: Operation configuration selecting platform and backend.

        Returns:
            The registered ``paged_pool_topk`` callable.
        """
        requested = cfg.platform
        try:
            is_gpu = jax.default_backend() in ("gpu", "cuda")
        except Exception:
            is_gpu = False
        tl_module = "ejkernel.kernels._tilelang.paged_pool_topk"
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and is_gpu
            and has_tilelang_ffi_support()
            and find_spec(tl_module) is not None
        )
        if requested in (Platform.TRITON, "triton"):
            from ejkernel.kernels import triton

            platform = Platform.XLA
            if cfg.backend in (Backend.ANY, Backend.GPU) and triton is not None and is_gpu:
                import_module("ejkernel.kernels._triton.paged_pool_topk")
                platform = Platform.TRITON
        elif requested in (Platform.TILELANG, "tilelang"):
            platform = Platform.XLA
            if tilelang_ok:
                if not any(s.platform == Platform.TILELANG for s in kernel_registry.list_implementations(self.op_id)):
                    import_module(tl_module)
                platform = Platform.TILELANG
        else:
            if requested in (None, "auto") and tilelang_ok:
                if not any(s.platform == Platform.TILELANG for s in kernel_registry.list_implementations(self.op_id)):
                    import_module(tl_module)
            platform = detect_platform(self.op_id, requested, prefer_pallas=True, prefer_tilelang=True)
        backend = (
            Backend.ANY
            if platform == Platform.XLA
            else (Backend.GPU if platform in (Platform.TILELANG, Platform.TRITON) else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        query: Array,
        head_weights: Array,
        pool_pages: Array,
        block_tables: Array,
        seq_ids: Array,
        num_pools: Array,
        *,
        k: int,
        sm_scale: float,
        relu: bool = True,
        precision: jax.lax.PrecisionLike = None,
        pool_chunk: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: PagedPoolTopKConfig,
    ) -> Array:
        """Execute paged pool top-k on the selected backend.

        Args:
            query: Indexer queries ``[T, H, D]``.
            head_weights: Per-head weights ``[T, H]``.
            pool_pages: Paged pool summaries ``[P, pools_per_page, D]``.
            block_tables: Page table ``[S, pages_per_seq]``.
            seq_ids: Sequence index per row ``[T]``.
            num_pools: Scorable pools per row ``[T]``.
            k: Number of pools kept per row (static).
            sm_scale: Score scale before activation.
            relu: Apply per-head ReLU before weighting.
            precision: Optional matmul precision.
            pool_chunk: Optional XLA running-top-k chunk size override.
            platform: Optional platform override.
            cfg: Kernel configuration.

        Returns:
            ``[T, k]`` int32 pool ids (ascending, ``-1``-padded).
        """
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = PagedPoolTopKConfig(
                pool_chunk=cfg.pool_chunk,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query,
            head_weights,
            pool_pages,
            block_tables,
            seq_ids,
            num_pools,
            k=int(k),
            sm_scale=float(sm_scale),
            relu=bool(relu),
            precision=precision,
            pool_chunk=int(cfg.pool_chunk if pool_chunk is None else pool_chunk),
        )

    def heuristic_cfg(self, inv: Invocation[PagedPoolTopKConfig, Array]) -> PagedPoolTopKConfig:
        """Return default heuristic configuration."""
        return PagedPoolTopKConfig(pool_chunk=1024, platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation[PagedPoolTopKConfig, Array]) -> list[PagedPoolTopKConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        query: Array,
        head_weights: Array,
        pool_pages: Array,
        block_tables: Array,
        seq_ids: Array,
        num_pools: Array,
        *,
        k: int,
        sm_scale: float,
        relu: bool = True,
        precision: jax.lax.PrecisionLike = None,
        pool_chunk: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: PagedPoolTopKConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for row-sharded or replicated execution.

        Args:
            query: Indexer queries ``[T, H, D]``.
            head_weights: Per-head weights ``[T, H]``.
            pool_pages: Paged pool summaries ``[P, pools_per_page, D]``.
            block_tables: Page table ``[S, pages_per_seq]``.
            seq_ids: Sequence index per row ``[T]``.
            num_pools: Scorable pools per row ``[T]``.
            k: Pools kept per row (static).
            sm_scale: Score scale before activation.
            relu: Apply per-head ReLU before weighting.
            precision: Optional matmul precision.
            pool_chunk: Optional XLA chunk size override.
            platform: Optional platform override.
            cfg: Kernel configuration.
            mesh: Device mesh.
            in_specs: Six partition specs for ``(query, head_weights, pool_pages, block_tables, seq_ids, num_pools)``.
            out_specs: Output partition spec.
            check_vma: Forwarded to ``jax.shard_map``.

        Returns:
            Tuple ``(shard_map_fn, call_args)``.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 6:
            raise ValueError(f"in_specs must have 6 entries, got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(q_l, hw_l, pages_l, bt_l, seq_l, np_l):
            return self.run(
                q_l,
                hw_l,
                pages_l,
                bt_l,
                seq_l,
                np_l,
                k=k,
                sm_scale=sm_scale,
                relu=relu,
                precision=precision,
                pool_chunk=pool_chunk,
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
        return shard_map_fn, (query, head_weights, pool_pages, block_tables, seq_ids, num_pools)


_paged_pool_topk_executor: Executor[PagedPoolTopKConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("paged-pool-topk", cfg_type=PagedPoolTopKConfig),
    )
)


def paged_pool_topk(
    query: Array,
    head_weights: Array,
    pool_pages: Array,
    block_tables: Array,
    seq_ids: Array,
    num_pools: Array,
    /,
    *,
    k: int,
    sm_scale: float,
    relu: bool = True,
    precision: jax.lax.PrecisionLike = None,
    pool_chunk: int | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: PagedPoolTopKConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Array:
    """Keep each row's ``k`` highest-scoring pools from paged pool summaries.

    Args:
        query: Indexer queries ``[T, H, D]``.
        head_weights: Per-head weights ``[T, H]``.
        pool_pages: Paged pool summaries ``[P, pools_per_page, D]``.
        block_tables: Page table ``[S, pages_per_seq]``.
        seq_ids: Sequence id of each row ``[T]``.
        num_pools: Number of scorable pools per row ``[T]``.
        k: Pools kept per row (static).
        sm_scale: Score scale before activation.
        relu: Apply per-head ReLU before weighting.
        precision: Optional matmul precision.
        pool_chunk: Pools scored per running-top-k step on XLA.
        platform: Optional platform override (``"triton"``, ``"tilelang"``, ``"pallas"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`PagedPoolTopKConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for the six input arrays.
        out_specs: Partition spec for the output.

    Returns:
        ``[T, k]`` int32 pool ids, ascending, ``-1``-padded.
    """
    # The executor caches overrides but excludes _cfg from the invocation key.
    # Put opt-in on the keyed platform argument; even explicit "auto" takes precedence.
    if cfg is not None:
        cfg_platform = cfg.get("platform") if isinstance(cfg, dict) else cfg.platform
        if platform is None and cfg_platform in (Platform.TRITON, Platform.TILELANG):
            platform = str(cfg_platform)
        if platform in (Platform.TRITON, Platform.TILELANG):
            backend = cfg.get("backend", Backend.ANY) if isinstance(cfg, dict) else cfg.backend
            if backend not in (Backend.ANY, Backend.GPU):
                platform = "xla"
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _paged_pool_topk_executor(
        PagedPoolTopK(),
        query,
        head_weights,
        pool_pages,
        block_tables,
        seq_ids,
        num_pools,
        k=k,
        sm_scale=sm_scale,
        relu=relu,
        precision=precision,
        pool_chunk=pool_chunk,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "PagedPoolTopK",
    "PagedPoolTopKConfig",
    "paged_pool_topk",
)
