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

"""Lightning Attention operation adapter over eJKernel ``lightning_attention``.

Wires eJKernel's layer-aware linear Lightning Attention kernel into EasyDeL's
``OperationRegistry`` under ``("lightning_attention", "lightning_attn")``.
"""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules import (
    lightning_attention as ejkernel_lightning_attention,  # pyright: ignore[reportMissingTypeStubs]
)
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

from easydel.caching import RecurrentCacheView

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import get_operation_config, resolve_platform

__all__ = ("LightningAttnOp",)


@OperationRegistry.register
class LightningAttnOp(OperationImpl):
    """Layer-aware Lightning linear attention adapter over eJKernel ``lightning_attention``.

    Registered under ``("lightning_attention", "lightning_attn")``. Supports
    optional recurrent state carry across chunks/decoding steps and optional
    ``shard_map`` sharding specs.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered names for Lightning Attention."""
        return ("lightning_attention", "lightning_attn")

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare recurrent/hybrid cache requirements for Lightning Attention."""
        del mode
        return (
            RequirementsBuilder("lightning_attention")
            .require_metadata(
                MetadataField.SEQ_LENS
                | MetadataField.POSITIONS
                | MetadataField.HAS_INITIAL_STATE
                | MetadataField.STATE_INDICES
            )
            .optional_metadata(MetadataField.LOGITS_INDICES)
            .support_cache(CacheType.RECURRENT | CacheType.HYBRID)
            .use_cache_view(RecurrentCacheView)
            .build()
        )

    @jax.named_scope("easydel-lightning-attention-native")
    def forward_native(
        self,
        query: Float[Array, "batch seq_len num_heads qk_head_dim"],
        key: Float[Array, "batch seq_len num_kv_heads qk_head_dim"],
        value: Float[Array, "batch seq_len num_kv_heads v_head_dim"],
        initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
        cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,  # noqa: F821
        *,
        layer_idx: int,
        num_layers: int,
        softmax_scale: float | None = None,
        reverse: bool = False,
        return_state: bool = False,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | tuple[PartitionSpec | None, ...] | None = None,
        sequence_axis_name: str | None = None,
        **ignore,
    ) -> (
        Float[Array, "batch seq_len num_heads v_head_dim"]
        | tuple[
            Float[Array, "batch seq_len num_heads v_head_dim"],
            Float[Array, "... num_heads qk_head_dim v_head_dim"],
        ]
    ):
        """Execute Lightning Attention via eJKernel ``lightning_attention``.

        Args:
            query: Query tensor ``[batch, seq_len, num_heads, qk_head_dim]``.
            key: Key tensor ``[batch, seq_len, num_kv_heads, qk_head_dim]``.
            value: Value tensor ``[batch, seq_len, num_kv_heads, v_head_dim]``.
            initial_state: Optional initial recurrent state.
            cu_seqlens: Optional cumulative sequence lengths for packed inputs.
            layer_idx: Zero-based layer index for decay slope computation.
            num_layers: Total number of layers in the model.
            softmax_scale: Optional query scaling factor.
            reverse: Process sequence in reverse order if ``True``.
            return_state: If ``True``, return ``(output, final_state)``.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``LightningAttentionConfig`` override.
            mesh: Optional JAX mesh (used with ``in_specs`` and ``out_specs``).
            in_specs: Optional input ``PartitionSpec`` tuple for ``shard_map``.
            out_specs: Optional output ``PartitionSpec`` (or tuple) for ``shard_map``.
            sequence_axis_name: Optional sequence-parallel mesh axis name.
            **ignore: Additional ignored keyword arguments.

        Returns:
            Output tensor, or ``(output, final_state)`` when ``return_state=True``.
        """
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        resolved_mesh = mesh
        if resolved_mesh is None and in_specs is not None and out_specs is not None and self.metadata is not None:
            resolved_mesh = getattr(self.metadata, "mesh", None)
        return ejkernel_lightning_attention(
            query,
            key,
            value,
            initial_state,
            cu_seqlens,
            layer_idx=layer_idx,
            num_layers=num_layers,
            softmax_scale=softmax_scale,
            reverse=reverse,
            return_state=return_state,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=resolved_mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            sequence_axis_name=sequence_axis_name,
        )
