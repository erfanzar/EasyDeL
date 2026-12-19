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
"""Ragged causal depthwise 1-D convolution adapters for packed batches."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from ejkernel.modules.operations import (
    ragged_causal_conv1d,
    ragged_causal_conv1d_head_sharded,
    ragged_causal_conv1d_op,
    ragged_short_conv_decode,
)
from ejkernel.modules.operations import (
    reorder_conv_features_for_sharding as _ejkernel_reorder_conv_features_for_sharding,
)

from easydel.caching import RecurrentCacheView
from easydel.utils.helpers import check_bool_flag

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._common import make_ejkernel_op


def reorder_conv_features_for_sharding(
    x: jax.Array,
    split_sizes: tuple[int, ...],
    n_shards: int,
    dim: int = -1,
) -> jax.Array:
    """Arrange a fused feature axis into the head-sharded conv-state layout."""
    return _ejkernel_reorder_conv_features_for_sharding(x, tuple(split_sizes), int(n_shards), dim)


@OperationRegistry.register
class RaggedCausalConv1D(OperationImpl):
    """Ragged causal depthwise conv1d operation for packed inference batches."""

    impl_name = "ragged_causal_conv1d"
    required_metadata = MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.STATE_INDICES
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = RecurrentCacheView

    @jax.named_scope("easydel-ragged-causal-conv1d-native")
    def forward_native(
        self,
        x: jnp.ndarray,
        conv_state: jnp.ndarray,
        kernel: jnp.ndarray,
        query_start_loc: jnp.ndarray,
        state_indices: jnp.ndarray,
        distribution: jnp.ndarray,
        *,
        d_conv: int,
        apply_silu: bool = True,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Run ragged causal conv1d through eJKernel."""
        cfg = self.metadata.get_operation_config("ragged_causal_conv1d") if self.metadata is not None else None
        platform = "xla" if check_bool_flag("FORCE_NATIVE_RUNTIME", False) else None
        return ragged_causal_conv1d(
            x,
            conv_state,
            kernel,
            query_start_loc,
            state_indices,
            distribution,
            d_conv=d_conv,
            apply_silu=apply_silu,
            platform=platform,
            cfg=cfg,
        )


RaggedShortConvDecodeOp = make_ejkernel_op(
    "RaggedShortConvDecodeOp",
    "ragged_short_conv_decode",
    "ragged_short_conv_decode",
    named_scope="easydel-ragged-short-conv-decode-native",
    module=__name__,
    doc="Stateless single-token ragged short causal conv decode adapter.",
)


__all__ = (
    "RaggedCausalConv1D",
    "RaggedShortConvDecodeOp",
    "ragged_causal_conv1d",
    "ragged_causal_conv1d_head_sharded",
    "ragged_causal_conv1d_op",
    "ragged_short_conv_decode",
    "reorder_conv_features_for_sharding",
)
