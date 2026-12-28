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

"""EasyDeL adapter for DeepSeek-V4 / V4.1 compressed-window block-extend attention."""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules import compressed_window_extend as _ejkernel_compressed_window_extend
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import MetadataField
from ._compressed_window_common import configured_platform, head_parallel_shard_map, resolve_platform


@OperationRegistry.register
class CompressedWindowExtendAttn(OperationImpl):
    """Zero-gather, slot-skipping shared-KV block-extend attention (DeepSeek-V4 / V4.1)."""

    impl_name = "compressed_window_extend"
    required_metadata = MetadataField.NONE
    requires_cache_default = False

    @jax.named_scope("easydel-compressed_window_extend")
    def forward_native(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        token_keys: Float[Array, "batch token_kv_len head_dim"],
        token_bias: Float[Array, "batch q_len token_kv_len"],
        softmax_aux: Float[Array, "num_heads"] | None = None,  # noqa: F821
        entries: Float[Array, "batch max_entries head_dim"] | None = None,
        top_k: Int[Array, "batch q_len k_sel"] | None = None,
        valid: Bool[Array, "batch q_len"] | Int[Array, "batch q_len"] | None = None,
        softmax_scale: float | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: str | None = None,
        slot_axes: tp.Sequence[str] = (),
        **ignores,
    ) -> AttentionOutput:
        """Run compressed-window block-extend attention via ``ejkernel.modules.compressed_window_extend``."""
        del ignores
        runtime_dtype = self.metadata.runtime_dtype
        resolved = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))

        extra_ranks: list[int] = []
        call_kwargs: dict[str, tp.Any] = {}
        if entries is not None:
            extra_ranks.append(3)
            call_kwargs["entries"] = entries.astype(runtime_dtype)
        if top_k is not None:
            extra_ranks.append(3)
            call_kwargs["top_k"] = top_k.astype(jnp.int32)
        if valid is not None:
            extra_ranks.append(2)
            call_kwargs["valid"] = valid

        sharding = head_parallel_shard_map(
            self.metadata,
            mode=common_types.MODE_DECODE,
            platform=resolved,
            batch=int(query.shape[0]),
            num_heads=int(query.shape[1]),
            extra_ranks=tuple(extra_ranks),
            slot_axes=tuple(slot_axes) if entries is not None else (),
        )
        out = _ejkernel_compressed_window_extend(
            query.astype(runtime_dtype),
            token_keys.astype(runtime_dtype),
            token_bias.astype(jnp.float32),
            None if softmax_aux is None else softmax_aux.astype(jnp.float32),
            softmax_scale=softmax_scale,
            precision=precision,
            platform=resolved,
            **call_kwargs,
            **sharding,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=out)
