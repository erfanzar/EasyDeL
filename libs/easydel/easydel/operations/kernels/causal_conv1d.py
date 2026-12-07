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

"""Dense causal depthwise 1D convolution adapter over eJKernel ``causal_conv1d``."""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules import causal_conv1d as ejkernel_causal_conv1d  # pyright: ignore[reportMissingTypeStubs]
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

__all__ = ("CausalConv1DOp",)


@OperationRegistry.register
class CausalConv1DOp(OperationImpl):
    """Stateless dense causal depthwise 1D convolution adapter.

    Registered under ``"causal_conv1d"``. Wraps ``ejkernel.modules.causal_conv1d``
    for dense, dilated, segment-isolated, and state-carrying causal depthwise 1D
    convolutions across accelerators with automatic XLA fallback.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"causal_conv1d"``."""
        return "causal_conv1d"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for causal depthwise conv1d."""
        del mode
        return (
            RequirementsBuilder("causal_conv1d")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-causal-conv1d-native")
    def forward_native(
        self,
        x: Float[Array, "batch seq dim"],
        weight: Float[Array, "dim width"],
        bias: Float[Array, "dim"] | None = None,  # noqa: F821
        conv_state: Float[Array, "batch dim state_len"] | None = None,
        segment_ids: Int[Array, "batch seq"] | None = None,
        *,
        dilation: int = 1,
        activation: str | None = None,
        return_conv_state: bool = False,
        precision: jax.lax.PrecisionLike = None,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | tuple[PartitionSpec, PartitionSpec] | None = None,
        **kwargs,
    ) -> Float[Array, "batch seq dim"] | tuple[Float[Array, "batch seq dim"], Float[Array, "batch dim state_len"]]:
        """Execute causal depthwise 1D convolution via ``ejkernel.modules.causal_conv1d``.

        Args:
            x: Input sequence ``[batch, seq, dim]``.
            weight: Depthwise convolution kernel ``[dim, width]`` (oldest-to-newest).
            bias: Optional per-channel bias ``[dim]``.
            conv_state: Optional rolling state ``[batch, dim, state_len]``.
            segment_ids: Optional packed-document segment IDs ``[batch, seq]``.
            dilation: Kernel dilation factor (default: ``1``).
            activation: Optional activation: ``None``, ``"silu"``, or ``"swish"``.
            return_conv_state: When ``True``, return ``(out, updated_conv_state)``.
            precision: Optional JAX convolution precision.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``CausalConv1DConfig`` override.
            mesh: Optional device mesh for ``shard_map`` execution.
            in_specs: Partition specs for inputs when using ``shard_map``.
            out_specs: Partition spec(s) for output(s) when using ``shard_map``.
            **kwargs: Ignored extra keyword arguments.

        Returns:
            Convolved sequence ``[batch, seq, dim]``, or ``(out, updated_conv_state)``
            when ``return_conv_state=True``.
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
        return ejkernel_causal_conv1d(
            x,
            weight,
            bias=bias,
            conv_state=conv_state,
            segment_ids=segment_ids,
            dilation=dilation,
            activation=activation,
            return_conv_state=return_conv_state,
            precision=precision,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=resolved_mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )
