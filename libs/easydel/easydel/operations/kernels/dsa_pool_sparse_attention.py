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

"""EasyDeL adapter for pool-bitmap block-sparse DSA attention."""

from __future__ import annotations

import jax
from ejkernel.modules import DsaSparseAttentionConfig
from ejkernel.modules import dsa_sparse_attention as _ejkernel_dsa_sparse_attention
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import MetadataField
from ._common import coerce_op_config
from ._compressed_window_common import configured_platform, head_parallel_shard_map, resolve_platform


@OperationRegistry.register
class DsaPoolSparseAttn(OperationImpl):
    """Pool-bitmap block-sparse DSA attention (Pallas TPU, TileLang GPU, XLA fallback)."""

    impl_name = "dsa_pool_sparse_attention"
    required_metadata = MetadataField.NONE
    requires_cache_default = False

    @jax.named_scope("easydel-dsa_pool_sparse_attention")
    def forward_native(
        self,
        query: Float[Array, "batch num_heads seq head_dim"],
        latent: Float[Array, "batch seq head_dim"],
        pool_mask: Bool[Array, "batch seq num_pools"],
        tails: Int[Array, "batch seq num_tails"] | None = None,
        ste_pool: Float[Array, "batch seq num_pools"] | None = None,
        *,
        kpool: int,
        softmax_scale: float | None = None,
        mode: str = "sparse",
        platform: str | None = None,
        cfg: DsaSparseAttentionConfig | dict | None = None,
        **ignores,
    ) -> AttentionOutput:
        """Run pool-bitmap block-sparse DSA attention via eJKernel."""
        del ignores
        runtime_dtype = self.metadata.runtime_dtype
        resolved = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))
        sharding = head_parallel_shard_map(
            self.metadata,
            mode=common_types.MODE_TRAIN,
            platform=resolved,
            batch=int(query.shape[0]),
            num_heads=int(query.shape[1]),
        )
        if sharding:
            q_spec, lat_spec = sharding["in_specs"][0], sharding["in_specs"][1]
            rows = Ps(lat_spec[0], None, None)
            extra = tuple(rows for value in (tails, ste_pool) if value is not None)
            sharding = dict(mesh=sharding["mesh"], in_specs=(q_spec, lat_spec, rows, *extra), out_specs=q_spec)
        out = _ejkernel_dsa_sparse_attention(
            query.astype(runtime_dtype),
            latent.astype(runtime_dtype),
            pool_mask if pool_mask.dtype == jnp.bool_ else pool_mask.astype(jnp.int32),
            None if tails is None else tails.astype(jnp.int32),
            None if ste_pool is None else ste_pool.astype(jnp.float32),
            kpool=int(kpool),
            softmax_scale=softmax_scale,
            mode=mode,
            platform=resolved,
            cfg=coerce_op_config(self.metadata, self.get_impl_name(), cfg, DsaSparseAttentionConfig),
            **sharding,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=out)


__all__ = ("DsaPoolSparseAttn",)
