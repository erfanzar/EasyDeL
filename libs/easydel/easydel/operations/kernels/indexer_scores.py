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

"""Fused Lightning-indexer scoring operation adapter over eJKernel ``indexer_scores``."""

from __future__ import annotations

import typing as tp

import jax
from eformer.pytree import auto_pytree
from ejkernel.modules import indexer_scores as ejk_indexer_scores  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float

from .._operation_impl import OperationImpl, OperationOutput, OperationRegistry
from ..requirements import MetadataField

__all__ = ("IndexerScoresOp", "IndexerScoresOutput", "indexer_scores_op")


@auto_pytree
class IndexerScoresOutput(OperationOutput):
    """Result of one :class:`IndexerScoresOp` call."""

    scores: Array | None = None


@OperationRegistry.register
class IndexerScoresOp(OperationImpl):
    """Head-summed weighted-relu indexer scoring (Pallas TPU / XLA fallback)."""

    impl_name = "indexer_scores"
    required_metadata = MetadataField.NONE
    requires_cache_default = False

    @jax.named_scope("easydel-indexer_scores")
    def forward_native(
        self,
        query: Float[Array, "batch heads seq dim"],
        index_k: Float[Array, "batch entries dim"],
        weights: Float[Array, "batch heads seq 1"],
        *,
        precision: jax.lax.PrecisionLike = None,
        cfg: tp.Any = None,
        **ignores,
    ) -> IndexerScoresOutput:
        """XLA reference path (GSPMD-partitioned)."""
        del ignores
        return IndexerScoresOutput(
            scores=ejk_indexer_scores(query, index_k, weights, precision=precision, platform="xla", cfg=cfg)
        )

    @jax.named_scope("easydel-indexer_scores")
    def forward_tpu(
        self,
        query: Float[Array, "batch heads seq dim"],
        index_k: Float[Array, "batch entries dim"],
        weights: Float[Array, "batch heads seq 1"],
        *,
        precision: jax.lax.PrecisionLike = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, PartitionSpec, PartitionSpec] | None = None,
        out_specs: PartitionSpec | None = None,
        **ignores,
    ) -> IndexerScoresOutput:
        """Pallas TPU kernel path with optional ``shard_map`` specs."""
        del ignores
        return IndexerScoresOutput(
            scores=ejk_indexer_scores(
                query,
                index_k,
                weights,
                precision=precision,
                platform="pallas",
                cfg=cfg,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
            )
        )


def indexer_scores_op() -> IndexerScoresOp:
    """Resolve the stateless :class:`IndexerScoresOp` via :func:`resolve_operation`."""
    from ..runtime import resolve_operation

    return resolve_operation("indexer_scores", runtime_dtype=jnp.float32, runtime_softmax_dtype=jnp.float32)
