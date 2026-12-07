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

"""Mean-pooling operation adapter over eJKernel ``mean_pooling``.

Wires eJKernel's stateless sequence mean-pooling operation into EasyDeL's
``OperationRegistry`` under ``"mean_pooling"``.
"""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules import mean_pooling as ejkernel_mean_pooling  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Float, Int

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import get_operation_config, resolve_platform

__all__ = ("MeanPoolingOp",)


@OperationRegistry.register
class MeanPoolingOp(OperationImpl):
    """Stateless sequence mean-pooling adapter over eJKernel ``mean_pooling``.

    Registered under ``"mean_pooling"``. Supports fixed-length sequences and
    packed variable-length sequences via ``cu_seqlens``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mean_pooling"``."""
        return "mean_pooling"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mean pooling."""
        del mode
        return (
            RequirementsBuilder("mean_pooling")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-mean-pooling-native")
    def forward_native(
        self,
        x: Float[Array, "... hidden_dim"],
        cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,  # noqa: F821
        *,
        chunk_size: int = 32,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Float[Array, "batch hidden_dim"]:
        """Execute mean pooling through eJKernel ``mean_pooling``.

        Args:
            x: Input hidden states ``[..., hidden_dim]``.
            cu_seqlens: Optional cumulative sequence lengths ``[num_seqs + 1]``
                for packed inputs.
            chunk_size: Chunk size for block pooling on 4-D inputs.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``MeanPoolingConfig`` override.
            **ignore: Additional ignored keyword arguments.

        Returns:
            Mean-pooled hidden states ``[batch, hidden_dim]``.
        """
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mean_pooling(
            x,
            cu_seqlens,
            chunk_size=chunk_size,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )
