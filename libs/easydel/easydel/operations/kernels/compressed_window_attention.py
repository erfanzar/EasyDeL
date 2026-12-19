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

"""EasyDeL adapter for DeepSeek-V4 compressed-window full-sequence attention."""

from __future__ import annotations

import jax
from ejkernel.modules import compressed_window_attention as _ejkernel_compressed_window_attention
from jax import numpy as jnp
from jaxtyping import Array, Float
from spectrax import common_types

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import MetadataField
from ._compressed_window_common import configured_platform, head_parallel_shard_map, resolve_platform


@OperationRegistry.register
class CompressedWindowAttn(OperationImpl):
    """Shared-KV sink-augmented full-sequence attention (DeepSeek-V4 training)."""

    impl_name = "compressed_window_attention"
    required_metadata = MetadataField.NONE
    requires_cache_default = False

    @jax.named_scope("easydel-compressed_window_attention")
    def forward_native(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        kv: Float[Array, "batch kv_len head_dim"],
        bias: Float[Array, "batch q_len kv_len"],
        softmax_aux: Float[Array, "num_heads"] | None = None,  # noqa: F821
        softmax_scale: float | None = None,
        window: int = 0,
        token_kv_len: int = 0,
        platform: str | None = None,
        token_valid: Array | None = None,
        entry_topk: Array | None = None,
        causal: bool = False,
        backward: str | None = None,
        selected_scores: Float[Array, "batch q_len k"] | None = None,
        precision: jax.lax.PrecisionLike = None,
        **ignores,
    ) -> AttentionOutput:
        """Run compressed-window full-sequence attention via ``ejkernel.modules.compressed_window_attention``."""
        del ignores
        runtime_dtype = self.metadata.runtime_dtype
        resolved = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))
        sharding = head_parallel_shard_map(
            self.metadata,
            mode=common_types.MODE_TRAIN,
            platform=resolved,
            batch=int(query.shape[0]),
            num_heads=int(query.shape[1]),
            token_valid=token_valid is not None,
            entry_topk=entry_topk is not None,
        )
        if token_valid is not None:
            sharding["token_valid"] = token_valid.astype(jnp.float32)
        if entry_topk is not None:
            sharding["entry_topk"] = entry_topk.astype(jnp.int32)
        if selected_scores is not None:
            sharding["selected_scores"] = selected_scores.astype(jnp.float32)
            if precision is not None:
                sharding["precision"] = precision
        out = _ejkernel_compressed_window_attention(
            query.astype(runtime_dtype),
            kv.astype(runtime_dtype),
            bias.astype(jnp.float32),
            None if softmax_aux is None else softmax_aux.astype(jnp.float32),
            softmax_scale=softmax_scale,
            platform=resolved,
            window=int(window),
            token_kv_len=int(token_kv_len),
            causal=bool(causal),
            backward=backward,
            **sharding,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=out)
