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

"""EasyDeL adapter for DeepSeek-V4 compressed-window decode attention."""

from __future__ import annotations

import jax
from ejkernel.modules import compressed_window_decode as _ejkernel_compressed_window_decode
from jax import numpy as jnp
from jaxtyping import Array, Float
from spectrax import common_types

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import MetadataField
from ._compressed_window_common import configured_platform, head_parallel_shard_map, resolve_platform


@OperationRegistry.register
class CompressedWindowDecodeAttn(OperationImpl):
    """Shared-KV sink-augmented decode attention (DeepSeek-V4 compressed window)."""

    impl_name = "compressed_window_decode"
    required_metadata = MetadataField.NONE
    requires_cache_default = False

    @jax.named_scope("easydel-compressed_window_decode")
    def forward_native(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        kv: Float[Array, "batch kv_len head_dim"],
        bias: Float[Array, "batch q_len kv_len"],
        softmax_aux: Float[Array, "num_heads"] | None = None,  # noqa: F821
        softmax_scale: float | None = None,
        platform: str | None = None,
        **ignores,
    ) -> AttentionOutput:
        """Run compressed-window decode attention via ``ejkernel.modules.compressed_window_decode``."""
        del ignores
        runtime_dtype = self.metadata.runtime_dtype
        resolved = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))
        sharding = head_parallel_shard_map(
            self.metadata,
            mode=common_types.MODE_DECODE,
            platform=resolved,
            batch=int(query.shape[0]),
            num_heads=int(query.shape[1]),
        )
        out = _ejkernel_compressed_window_decode(
            query.astype(runtime_dtype),
            kv.astype(runtime_dtype),
            bias.astype(jnp.float32),
            None if softmax_aux is None else softmax_aux.astype(jnp.float32),
            softmax_scale=softmax_scale,
            platform=resolved,
            **sharding,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=out)
