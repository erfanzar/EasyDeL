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

"""Exact top-k operation adapter over eJKernel ``topk``.

Wires eJKernel's mode-aware exact top-k operation (``values``, ``mask``,
``exact_mask``, ``kth``, ``filter``) into EasyDeL's ``OperationRegistry``
under ``"topk"``.
"""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules.operations import topk as ejkernel_topk  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations.configs import TopKConfig  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import force_native_runtime, get_operation_config

__all__ = ("TopKOp",)


@OperationRegistry.register
class TopKOp(OperationImpl):
    """Stateless exact top-k adapter over eJKernel ``topk``.

    Registered under ``"topk"``. Supports all eJKernel top-k modes
    (``"values"``, ``"mask"``, ``"exact_mask"``, ``"kth"``, ``"filter"``).
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"topk"``."""
        return "topk"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for top-k."""
        del mode
        return (
            RequirementsBuilder("topk")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-topk-native")
    def forward_native(
        self,
        operand: Array,
        k: int | Array,
        axis: int = -1,
        mode: str = "values",
        mask_fill: float | None = None,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> tuple[Array, Array] | Array:
        """Execute exact top-k through eJKernel ``topk``.

        Args:
            operand: Input array to select top-k entries from.
            k: Number of items to keep (static ``int`` for ``mode="values"``,
                or per-row array for sort-free modes).
            axis: Reduction axis (defaults to ``-1``).
            mode: One of ``"values"``, ``"mask"``, ``"exact_mask"``, ``"kth"``,
                or ``"filter"``.
            mask_fill: Replacement value when ``mode="filter"``.
            platform: Optional eJKernel platform override (``"xla"``, ``"pallas"``,
                or ``"auto"``).
            cfg: Optional eJKernel ``TopKConfig`` override.
            **ignore: Additional ignored keyword arguments.

        Returns:
            Mode-dependent result from eJKernel ``topk``.
        """
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        if force_native_runtime():
            resolved_cfg = TopKConfig(platform="xla", backend="any")
        elif platform == "auto":
            resolved_cfg = None
        elif platform is not None:
            resolved_cfg = TopKConfig(
                platform=platform,
                backend="tpu" if platform == "pallas" else "any",
            )
        return ejkernel_topk(
            operand,
            k,
            axis=axis,
            mode=mode,
            mask_fill=mask_fill,
            cfg=resolved_cfg,
        )
