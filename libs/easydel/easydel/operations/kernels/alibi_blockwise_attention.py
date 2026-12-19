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
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array
from spectrax import with_sharding_constraint

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._common import get_operation_config

__all__ = ("AlibiBlockwiseAttn",)


@OperationRegistry.register
class AlibiBlockwiseAttn(OperationImpl):
    """Cache-free Q/K-tiled online-softmax ALiBi attention adapter over eJKernel."""

    impl_name = "alibi_blockwise_attention"
    required_metadata = MetadataField.NONE
    supported_cache = CacheType.any()
    requires_cache_default = False

    @jax.named_scope("easydel-alibi-blockwise-attention-native")
    def forward_native(
        self,
        query: Array,
        key: Array,
        value: Array,
        alibi_slopes: Array | None = None,
        alibi_bias: Array | None = None,
        attention_mask: Array | None = None,
        q_segment_ids: Array | None = None,
        kv_segment_ids: Array | None = None,
        q_positions: Array | None = None,
        kv_positions: Array | None = None,
        softmax_aux: Array | None = None,
        mask_info: tp.Any = None,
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
    ) -> Array:
        """Execute Q/K-tiled online-softmax ALiBi attention via eJKernel."""
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg, explicit_platform=platform, use_metadata_platform=False
        )
        eff_softmax_dtype = (
            softmax_dtype
            if softmax_dtype is not None
            else (getattr(self.metadata, "runtime_softmax_dtype", None) or jnp.float32)
        )
        shard_mesh = (
            (mesh if mesh is not None else getattr(self.metadata, "mesh", None))
            if (in_specs is not None and out_specs is not None)
            else None
        )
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
