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

"""Exact top-k operation adapter over eJKernel ``topk``."""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules.operations import topk as ejkernel_topk  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations.configs import TopKConfig  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._common import force_native_runtime, get_operation_config

__all__ = ("TopKOp",)


@OperationRegistry.register
class TopKOp(OperationImpl):
    """Stateless exact top-k adapter over eJKernel ``topk``."""

    impl_name = "topk"
    required_metadata = MetadataField.NONE
    supported_cache = CacheType.any()
    requires_cache_default = False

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
        """Execute exact top-k through eJKernel ``topk``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        if force_native_runtime():
            resolved_cfg = TopKConfig(platform="xla", backend="any")
        elif platform == "auto":
            resolved_cfg = None
        elif platform is not None:
            resolved_cfg = TopKConfig(platform=platform, backend="tpu" if platform == "pallas" else "any")
        return ejkernel_topk(operand, k, axis=axis, mode=mode, mask_fill=mask_fill, cfg=resolved_cfg)
