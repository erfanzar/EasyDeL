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
"""Ragged causal depthwise 1-D convolution adapter for packed batches.

This module exposes EasyDeL's operation-registry adapter for the short causal
depthwise convolution that precedes the gated-delta-rule recurrence in models
such as Qwen3 Next, Qwen3.5, and other linear-attention / state-space hybrids.

The implementation lives in eJKernel. EasyDeL keeps this file as the public
operation layer: it declares requirements, participates in
``OperationRegistry``, and delegates execution to
``ejkernel.modules.operations.ragged_causal_conv1d``. The operation targets
packed / continuous-batching inference where single-token decode requests and
multi-token prefill requests share one contiguous token buffer.

Exports:
    ``ragged_causal_conv1d``:
        Public eJKernel functional entry point re-exported for compatibility.
    ``ragged_causal_conv1d_head_sharded``:
        eJKernel helper for feature/head-axis sharded packed conv execution.
    ``reorder_conv_features_for_sharding``:
        Rearranges a fused ``[A|B|C]`` feature axis into the per-shard
        interleaved layout that ``ragged_causal_conv1d_head_sharded`` stores in
        its conv-state pool.
    ``RaggedCausalConv1D``:
        Registered EasyDeL ``OperationImpl`` wrapper resolved by the operation
        registry under ``"ragged_causal_conv1d"``.
"""

from __future__ import annotations

import typing as tp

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
from jaxtyping import Array, Bool, Float, Int

from easydel.caching import RecurrentCacheView
from easydel.utils.helpers import check_bool_flag

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import get_operation_config, resolve_platform


def reorder_conv_features_for_sharding(
    x: jax.Array,
    split_sizes: tuple[int, ...],
    n_shards: int,
    dim: int = -1,
) -> jax.Array:
    """Arrange a fused feature axis into the head-sharded conv-state layout.

    ``ragged_causal_conv1d_head_sharded`` keeps its persistent conv-state pool in
    a per-shard interleaved feature order. Callers that build conv windows
    outside the op (for example speculative-decode candidate windows) must bring
    their token columns into the same order. This delegates to the eJKernel
    helper that defines that layout, so both sides stay in lockstep.

    Args:
        x: Tensor whose ``dim`` axis is the concatenation ``[A | B | C | ...]``.
        split_sizes: Sizes of the concatenated feature groups along ``dim``.
        n_shards: Number of shards on the head/feature mesh axis.
        dim: Axis holding the fused features.

    Returns:
        ``x`` with ``dim`` reordered to ``[A0 | B0 | C0 | A1 | B1 | C1 | ...]``.
    """
    return _ejkernel_reorder_conv_features_for_sharding(x, tuple(split_sizes), int(n_shards), dim)


@OperationRegistry.register
class RaggedCausalConv1D(OperationImpl):
    """Ragged causal depthwise conv1d operation for packed inference batches.

    The adapter consumes the packed token stream, rolling convolution state
    pool, depthwise kernel, and ragged request metadata produced by EasyDeL's
    inference runtime. It forwards those values to eJKernel, which owns the
    backend implementation and optional sharded execution paths.

    This class is intentionally thin: EasyDeL handles metadata and operation
    dispatch, while eJKernel handles the algorithm and backend selection.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the operation-registry key for ragged causal conv1d."""
        return "ragged_causal_conv1d"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Describe metadata and cache requirements for packed conv1d.

        The operation needs ragged sequence metadata and state-slot mappings to
        interpret the packed token buffer. It supports recurrent and hybrid
        cache layouts because the convolution state is maintained alongside
        recurrent linear-attention state.

        Args:
            mode: Execution mode. Requirements are currently identical across
                modes and the parameter is kept for the ``OperationImpl``
                protocol.

        Returns:
            Operation requirements for ``SEQ_LENS``, ``POSITIONS`` and
            ``STATE_INDICES`` metadata with recurrent/hybrid cache support.
        """
        return (
            RequirementsBuilder("ragged_causal_conv1d")
            .require_metadata(MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.STATE_INDICES)
            .support_cache(CacheType.RECURRENT | CacheType.HYBRID)
            .use_cache_view(RecurrentCacheView)
            .build()
        )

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
        """Run ragged causal conv1d through eJKernel.

        Args:
            x: Packed input stream, shape ``[num_tokens, conv_dim]``.
            conv_state: Per-slot rolling state pool, shape
                ``[num_slots, conv_dim, d_conv]``. Position
                ``d_conv - 1`` stores the most recent historical token.
            kernel: Depthwise convolution kernel, shape
                ``[conv_dim, d_conv]``. The last tap is the current-token tap.
            query_start_loc: CSR-style cumulative token offsets per request,
                shape ``[num_slots + 1]``.
            state_indices: Mapping from request index to state-pool slot,
                shape ``[num_slots]``.
            distribution: Runtime distribution vector. For this operation,
                ``distribution[2]`` is the number of valid request rows.
            d_conv: Convolution window size. Must match the trailing dimension
                of ``conv_state`` and ``kernel``.
            apply_silu: Whether eJKernel should apply SiLU to the convolution
                output, matching Qwen3 Next / GatedDeltaNet conventions.

        Returns:
            ``(output, updated_conv_state)`` where ``output`` has shape
            ``[num_tokens, conv_dim]`` and ``updated_conv_state`` has the same
            shape and dtype as ``conv_state``.
        """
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

    def forward_tpu(self, *args, **kwargs):
        """TPU forward pass. Delegates to the public eJKernel operation."""
        return self.forward_native(*args, **kwargs)

    def forward_gpu(self, *args, **kwargs):
        """GPU forward pass. Delegates to the public eJKernel operation."""
        return self.forward_native(*args, **kwargs)


@OperationRegistry.register
class RaggedShortConvDecodeOp(OperationImpl):
    """Stateless single-token ragged short causal conv decode adapter.

    Registered under ``"ragged_short_conv_decode"``. Wraps
    ``ejkernel.modules.operations.ragged_short_conv_decode`` for continuous-batching
    decode steps with static per-channel taps, dynamic per-head taps, or both,
    aliasing the rolling ``conv_state`` pool in place on TPU with XLA fallback.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"ragged_short_conv_decode"``."""
        return "ragged_short_conv_decode"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for ragged short conv decode."""
        del mode
        return (
            RequirementsBuilder("ragged_short_conv_decode")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-ragged-short-conv-decode-native")
    def forward_native(
        self,
        x: Float[Array, "num_tokens channels"],
        conv_state: Float[Array, "max_slots channels d_conv"],
        token_slots: Int[Array, "num_tokens"],  # noqa: F821
        weight: Float[Array, "channels d_conv"] | None = None,
        *,
        dynamic_weight: Float[Array, "num_tokens num_heads d_conv"] | None = None,
        bias: Float[Array, "channels"] | None = None,  # noqa: F821
        residual_scale: Float[Array, "channels"] | Float[Array, ""] | float | None = None,  # noqa: F821
        output_scale: float | None = None,
        valid_mask: Bool[Array, "num_tokens"] | None = None,  # noqa: F821
        activation: tp.Literal["silu", "swish"] | None = None,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> tuple[Float[Array, "num_tokens channels"], Float[Array, "max_slots channels d_conv"]]:
        """Execute single-token ragged short conv decode through eJKernel."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ragged_short_conv_decode(
            x,
            conv_state,
            token_slots,
            weight,
            dynamic_weight=dynamic_weight,
            bias=bias,
            residual_scale=residual_scale,
            output_scale=output_scale,
            valid_mask=valid_mask,
            activation=activation,
            platform=resolved_platform,
            cfg=resolved_cfg,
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
