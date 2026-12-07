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

"""Q/K-tiled online-softmax ALiBi attention adapter over eJKernel."""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    alibi_blockwise_attention as ejkernel_alibi_blockwise_attention,
)
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int
from spectrax import with_sharding_constraint

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import get_operation_config

__all__ = ("AlibiBlockwiseAttn",)


@OperationRegistry.register
class AlibiBlockwiseAttn(OperationImpl):
    """Cache-free Q/K-tiled online-softmax ALiBi attention adapter.

    Registered under ``"alibi_blockwise_attention"``. Wraps
    ``ejkernel.modules.alibi_blockwise_attention`` for memory-bounded ALiBi
    attention when the active attention backend does not accept native
    ``alibi_slopes`` or additive ``bias`` tensors.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"alibi_blockwise_attention"``."""
        return "alibi_blockwise_attention"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for ALiBi blockwise attention."""
        del mode
        return (
            RequirementsBuilder("alibi_blockwise_attention")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-alibi-blockwise-attention-native")
    def forward_native(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        alibi_slopes: Float[Array, "..."] | None = None,
        alibi_bias: Float[Array, "..."] | None = None,
        attention_mask: Bool[Array, "..."] | None = None,
        q_segment_ids: Int[Array, "..."] | None = None,
        kv_segment_ids: Int[Array, "..."] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        mask_info: MaskInfo | None = None,
        *,
        softmax_scale: float | None = None,
        causal: bool = False,
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        query_chunk_size: int | None = None,
        key_chunk_size: int | None = None,
        softmax_dtype: jax.typing.DTypeLike | None = None,
        out_dtype: jax.typing.DTypeLike | None = None,
        precision: jax.lax.PrecisionLike = None,
        output_sharding: PartitionSpec | None = None,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **kwargs,
    ) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
        """Execute Q/K-tiled online-softmax ALiBi attention via eJKernel.

        Args:
            query: Queries ``[batch, q_len, num_q_heads, head_dim]``.
            key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
            value: Values ``[batch, kv_len, num_kv_heads, vhead_dim]``.
            alibi_slopes: Optional per-head ALiBi slopes.
            alibi_bias: Optional additive ALiBi bias tensor.
            attention_mask: Optional boolean attention mask.
            q_segment_ids: Optional query packed-document segment IDs.
            kv_segment_ids: Optional key/value packed-document segment IDs.
            q_positions: Optional query token positions ``[batch, q_len]``.
            kv_positions: Optional key token positions ``[batch, kv_len]``.
            softmax_aux: Optional attention sink logits.
            mask_info: Optional :class:`~ejkernel.types.MaskInfo`.
            softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
            causal: Whether to apply causal masking.
            sliding_window: Optional sliding window size or ``(left, right)`` pair.
            logits_soft_cap: Optional tanh logit soft-cap.
            query_chunk_size: Query tile size override.
            key_chunk_size: Key/value tile size override.
            softmax_dtype: Softmax accumulation dtype (defaults to metadata's
                ``runtime_softmax_dtype`` or ``jnp.float32``).
            out_dtype: Output dtype override (defaults to ``query.dtype``).
            precision: Optional JAX matmul precision.
            output_sharding: Optional output :class:`PartitionSpec` applied via
                :func:`spectrax.with_sharding_constraint` when a mesh is available.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``AlibiBlockwiseAttentionConfig`` override.
            mesh: Optional device mesh for ``shard_map`` or output sharding constraint.
            in_specs: Optional ``shard_map`` input partition specs.
            out_specs: Optional ``shard_map`` output partition spec.
            **kwargs: Ignored extra keyword arguments.

        Returns:
            Attention output ``[batch, q_len, num_q_heads, vhead_dim]``.
        """
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg,
            explicit_platform=platform,
            use_metadata_platform=False,
        )
        eff_softmax_dtype = (
            softmax_dtype
            if softmax_dtype is not None
            else (getattr(self.metadata, "runtime_softmax_dtype", None) or jnp.float32)
        )
        shard_mesh = None
        if in_specs is not None and out_specs is not None:
            shard_mesh = mesh if mesh is not None else getattr(self.metadata, "mesh", None)
        out = ejkernel_alibi_blockwise_attention(
            query,
            key,
            value,
            alibi_slopes=alibi_slopes,
            alibi_bias=alibi_bias,
            attention_mask=attention_mask,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            q_positions=q_positions,
            kv_positions=kv_positions,
            softmax_aux=softmax_aux,
            mask_info=mask_info,
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            query_chunk_size=query_chunk_size,
            key_chunk_size=key_chunk_size,
            softmax_dtype=eff_softmax_dtype,
            out_dtype=out_dtype,
            precision=precision,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=shard_mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )
        constraint_mesh = mesh if mesh is not None else getattr(self.metadata, "mesh", None)
        if constraint_mesh is not None and output_sharding is not None:
            out = with_sharding_constraint(arr=out, sharding=output_sharding, mesh=constraint_mesh)
        return out
