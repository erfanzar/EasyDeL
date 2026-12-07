# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Paged pool top-k selection adapter over eJKernel ``paged_pool_topk``."""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules import paged_pool_topk as ejkernel_paged_pool_topk  # pyright: ignore[reportMissingTypeStubs]
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import get_operation_config

__all__ = ("PagedPoolTopKOp",)


@OperationRegistry.register
class PagedPoolTopKOp(OperationImpl):
    """Stateless paged pool top-k adapter over eJKernel ``paged_pool_topk``.

    Registered under ``"paged_pool_topk"``. Scores and selects the top-``k``
    pools per row directly over paged pool summaries (Pallas TPU + XLA fallback).
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"paged_pool_topk"``."""
        return "paged_pool_topk"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for paged pool top-k."""
        del mode
        return (
            RequirementsBuilder("paged_pool_topk")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-paged-pool-topk-native")
    def forward_native(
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
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **kwargs,
    ) -> Array:
        """Execute fused paged pool scoring and exact top-k via eJKernel.

        Args:
            query: Indexer queries ``[T, H, D]``.
            head_weights: Per-head weights ``[T, H]``.
            pool_pages: Paged pool summaries ``[P, pools_per_page, D]``.
            block_tables: Page table ``[S, pages_per_seq]``.
            seq_ids: Sequence ID per row ``[T]``.
            num_pools: Scorable pools per row ``[T]``.
            k: Number of pools kept per row (static).
            sm_scale: Score scale before activation.
            relu: Apply per-head ReLU before weighting.
            precision: Optional matmul precision.
            pool_chunk: Optional XLA running-top-k chunk size override.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``PagedPoolTopKConfig`` override.
            mesh: Optional device mesh for ``shard_map`` execution.
            in_specs: Six partition specs when using ``shard_map``.
            out_specs: Output partition spec when using ``shard_map``.
            **kwargs: Ignored extra keyword arguments.

        Returns:
            ``[T, k]`` int32 pool IDs (ascending, ``-1``-padded).
        """
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg,
            explicit_platform=platform,
            use_metadata_platform=False,
        )
        resolved_mesh = mesh
        if resolved_mesh is None and in_specs is not None and out_specs is not None and self.metadata is not None:
            resolved_mesh = getattr(self.metadata, "mesh", None)
        return ejkernel_paged_pool_topk(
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
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=resolved_mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )
