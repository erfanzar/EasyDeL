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

"""MoE local-expert FFN and row-gather operation adapters over eJKernel.

Wires eJKernel's five MoE kernel operations into EasyDeL's ``OperationRegistry``
as stateless, cache-free ``OperationImpl`` adapters:

* ``MoeLocalFfnOp`` (``"moe_local_ffn"``)
* ``MoeRowGatherOp`` (``"moe_row_gather"``)
* ``MoeRowGatherSumOp`` (``"moe_row_gather_sum"``)
* ``MoeRowGatherQuantizedOp`` (``"moe_row_gather_quantized"``)
* ``MoeRowGatherSumPackedOp`` (``"moe_row_gather_sum_packed"``)
"""

from __future__ import annotations

import typing as tp
from collections.abc import Callable

import jax
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    moe_local_ffn as ejkernel_moe_local_ffn,
)
from ejkernel.modules import (
    moe_row_gather as ejkernel_moe_row_gather,
)
from ejkernel.modules import (
    moe_row_gather_quantized as ejkernel_moe_row_gather_quantized,
)
from ejkernel.modules import (
    moe_row_gather_sum as ejkernel_moe_row_gather_sum,
)
from ejkernel.modules import (
    moe_row_gather_sum_packed as ejkernel_moe_row_gather_sum_packed,
)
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

__all__ = (
    "MoeLocalFfnOp",
    "MoeRowGatherOp",
    "MoeRowGatherQuantizedOp",
    "MoeRowGatherSumOp",
    "MoeRowGatherSumPackedOp",
)


def _moe_requirements(name: str) -> OperationRequirements:
    """Build standard cache-free requirements for stateless MoE kernel adapters."""
    return (
        RequirementsBuilder(name)
        .require_metadata(MetadataField.NONE)
        .support_cache(CacheType.any())
        .no_cache_required()
        .build()
    )


def _resolve_shard_mesh(
    metadata: tp.Any,
    mesh: Mesh | None,
    in_specs: tuple[PartitionSpec | None, ...] | None,
    out_specs: tp.Any,
) -> Mesh | None:
    """Only attach metadata.mesh automatically when explicit shard_map specs are supplied."""
    if mesh is not None:
        return mesh
    if in_specs is not None and out_specs is not None and metadata is not None:
        return getattr(metadata, "mesh", None)
    return None


@OperationRegistry.register
class MoeLocalFfnOp(OperationImpl):
    """Stateless dropless local-expert MoE FFN adapter over ``ejkernel.modules.moe_local_ffn``.

    Registered under ``"moe_local_ffn"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"moe_local_ffn"``."""
        return "moe_local_ffn"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for local-expert MoE FFN."""
        del mode
        return _moe_requirements("moe_local_ffn")

    @jax.named_scope("easydel-moe-local-ffn-native")
    def forward_native(
        self,
        x: Float[Array, "tokens hidden"],
        weights: Float[Array, "tokens k"],
        experts: Int[Array, "tokens k"],
        w_gate: Float[Array, "experts hidden inter"],
        w_up: Float[Array, "experts hidden inter"],
        w_down: Float[Array, "experts inter hidden"],
        activation: Callable[[Array, Array], Array] | None = None,
        tokens_per_chunk: int | None = None,
        rows_per_window: int | None = None,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **kwargs,
    ) -> Float[Array, "tokens hidden"]:
        """Execute dropless local-expert MoE FFN via eJKernel ``moe_local_ffn``."""
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg,
            explicit_platform=platform,
            use_metadata_platform=False,
        )
        return ejkernel_moe_local_ffn(
            x,
            weights,
            experts,
            w_gate,
            w_up,
            w_down,
            activation=activation,
            tokens_per_chunk=tokens_per_chunk,
            rows_per_window=rows_per_window,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class MoeRowGatherOp(OperationImpl):
    """Stateless per-row MoE dispatch gather adapter over ``ejkernel.modules.moe_row_gather``.

    Registered under ``"moe_row_gather"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"moe_row_gather"``."""
        return "moe_row_gather"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for MoE row gather."""
        del mode
        return _moe_requirements("moe_row_gather")

    @jax.named_scope("easydel-moe-row-gather-native")
    def forward_native(
        self,
        x: Float[Array, "src_rows hidden"],
        indices: Int[Array, "rows"],  # noqa: F821
        scale: Float[Array, "rows"] | None = None,  # noqa: F821
        dot_with: Float[Array, "rows hidden"] | None = None,
        out_dtype: jax.typing.DTypeLike | None = None,
        valid_rows: Int[Array, ""] | None = None,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec | None] | PartitionSpec | None = None,
        **kwargs,
    ) -> tuple[Float[Array, "rows hidden"], Float[Array, "rows"] | None]:  # noqa: F821
        """Execute per-row MoE gather via eJKernel ``moe_row_gather``."""
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg,
            explicit_platform=platform,
            use_metadata_platform=False,
        )
        return ejkernel_moe_row_gather(
            x,
            indices,
            scale=scale,
            dot_with=dot_with,
            out_dtype=out_dtype,
            valid_rows=valid_rows,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class MoeRowGatherSumOp(OperationImpl):
    """Stateless weighted MoE gather-sum adapter over ``ejkernel.modules.moe_row_gather_sum``.

    Registered under ``"moe_row_gather_sum"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"moe_row_gather_sum"``."""
        return "moe_row_gather_sum"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for MoE row gather-sum."""
        del mode
        return _moe_requirements("moe_row_gather_sum")

    @jax.named_scope("easydel-moe-row-gather-sum-native")
    def forward_native(
        self,
        y: Float[Array, "src_rows hidden"],
        indices: Int[Array, "tokens k"],
        weights: Float[Array, "tokens k"],
        out_dtype: jax.typing.DTypeLike | None = None,
        skip_negative: bool = False,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **kwargs,
    ) -> Float[Array, "tokens hidden"]:
        """Execute weighted MoE gather-sum via eJKernel ``moe_row_gather_sum``."""
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg,
            explicit_platform=platform,
            use_metadata_platform=False,
        )
        return ejkernel_moe_row_gather_sum(
            y,
            indices,
            weights,
            out_dtype=out_dtype,
            skip_negative=skip_negative,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class MoeRowGatherQuantizedOp(OperationImpl):
    """Stateless quantized MoE row-gather adapter over ``ejkernel.modules.moe_row_gather_quantized``.

    Registered under ``"moe_row_gather_quantized"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"moe_row_gather_quantized"``."""
        return "moe_row_gather_quantized"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for quantized MoE row gather."""
        del mode
        return _moe_requirements("moe_row_gather_quantized")

    @jax.named_scope("easydel-moe-row-gather-quantized-native")
    def forward_native(
        self,
        codes: Int[Array, "src_rows hidden"],
        scale: Float[Array, "src_rows"],  # noqa: F821
        indices: Int[Array, "rows"],  # noqa: F821
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec] | None = None,
        **kwargs,
    ) -> tuple[Int[Array, "rows hidden"], Float[Array, "rows"]]:  # noqa: F821
        """Execute quantized int8+scale MoE row gather via eJKernel."""
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg,
            explicit_platform=platform,
            use_metadata_platform=False,
        )
        return ejkernel_moe_row_gather_quantized(
            codes,
            scale,
            indices,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class MoeRowGatherSumPackedOp(OperationImpl):
    """Stateless paired-packed MoE gather-sum adapter over ``ejkernel.modules.moe_row_gather_sum_packed``.

    Registered under ``"moe_row_gather_sum_packed"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"moe_row_gather_sum_packed"``."""
        return "moe_row_gather_sum_packed"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for paired-packed MoE gather-sum."""
        del mode
        return _moe_requirements("moe_row_gather_sum_packed")

    @jax.named_scope("easydel-moe-row-gather-sum-packed-native")
    def forward_native(
        self,
        packed: Int[Array, "packed_rows lanes"],
        indices: Int[Array, "tokens k"],
        weights: Float[Array, "tokens k"],
        hidden: int,
        pair_width: int,
        out_dtype: jax.typing.DTypeLike | None = None,
        skip_negative: bool = False,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **kwargs,
    ) -> Float[Array, "tokens hidden"]:
        """Execute paired-packed MoE gather-sum via eJKernel."""
        del kwargs
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=resolved_cfg,
            explicit_platform=platform,
            use_metadata_platform=False,
        )
        return ejkernel_moe_row_gather_sum_packed(
            packed,
            indices,
            weights,
            hidden,
            pair_width,
            out_dtype=out_dtype,
            skip_negative=skip_negative,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )
