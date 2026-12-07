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

"""Packed compressed-window attention adapter over eJKernel."""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    packed_compressed_window_attention as ejkernel_packed_compressed_window_attention,
)
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import get_operation_config

__all__ = ("PackedCompressedWindowAttn",)


@OperationRegistry.register
class PackedCompressedWindowAttn(OperationImpl):
    """Cache-free packed/STE compressed-window attention adapter.

    Registered under ``"packed_compressed_window_attention"``. Wraps
    ``ejkernel.modules.packed_compressed_window_attention`` for Q-tiled
    packed-document compressed-window attention with optional straight-through
    selected-entry indexer score gradients.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"packed_compressed_window_attention"``."""
        return "packed_compressed_window_attention"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for packed compressed-window attention."""
        del mode
        return (
            RequirementsBuilder("packed_compressed_window_attention")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-packed-compressed-window-attention-native")
    def forward_native(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        kv: Float[Array, "batch kv_len head_dim"],
        softmax_aux: Float[Array, "num_heads"],  # noqa: F821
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
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **kwargs,
    ) -> Float[Array, "batch num_heads q_len head_dim"]:
        """Execute packed compressed-window attention via eJKernel.

        Args:
            query: Rotated queries ``[batch, num_heads, q_len, head_dim]``.
            kv: Shared token + compressed-entry KV axis ``[batch, kv_len, head_dim]``.
            softmax_aux: Per-head attention sink logits ``[num_heads]``.
            token_valid: Per-key token validity ``[batch, q_len]``.
            q_segment_ids: Optional packed-document segment IDs ``[batch, q_len]``.
            entry_topk: Optional top-k selected compressed-entry IDs ``[batch, q_len, k]``.
            entry_bias: Optional dense compressed-entry bias ``[batch, q_len, T]`` or
                ``[batch, 1, q_len, T]``.
            selected_scores: Optional differentiable indexer scores ``[batch, q_len, k]``
                attached via straight-through estimation.
            softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
            window: Sliding-window token span.
            block_q: Query tile size.
            precision: Optional JAX matmul precision.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``PackedCompressedWindowAttentionConfig`` override.
            mesh: Optional device mesh for ``shard_map`` execution.
            in_specs: Partition specs for inputs when using ``shard_map``.
            out_specs: Output partition spec when using ``shard_map``.
            **kwargs: Ignored extra keyword arguments.

        Returns:
            Attention output ``[batch, num_heads, q_len, head_dim]``.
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
        return ejkernel_packed_compressed_window_attention(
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
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=resolved_mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )
