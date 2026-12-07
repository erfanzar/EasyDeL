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

"""Collective communication and fused collective-matmul operation adapters over eJKernel.

Wires eJKernel's ``all_reduce``, ``reduce_scatter``, ``all_gather``,
``all_gather_matmul``, and ``reduce_scatter_matmul`` public operations into
EasyDeL's ``OperationRegistry`` as stateless, cache-free ``OperationImpl``
adapters.
"""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    all_gather as ejkernel_all_gather,
)
from ejkernel.modules.operations import (
    all_gather_matmul as ejkernel_all_gather_matmul,
)
from ejkernel.modules.operations import (
    all_reduce as ejkernel_all_reduce,
)
from ejkernel.modules.operations import (
    reduce_scatter as ejkernel_reduce_scatter,
)
from ejkernel.modules.operations import (
    reduce_scatter_matmul as ejkernel_reduce_scatter_matmul,
)
from jax import lax
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import get_operation_config, resolve_platform

__all__ = (
    "AllGatherMatmulOp",
    "AllGatherOp",
    "AllReduceOp",
    "ReduceScatterMatmulOp",
    "ReduceScatterOp",
)


def _collective_requirements(name: str) -> OperationRequirements:
    """Build standard cache-free requirements for collective operations."""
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
    out_specs: PartitionSpec | None,
) -> Mesh | None:
    """Only attach metadata.mesh automatically when explicit shard_map specs are supplied."""
    if mesh is not None:
        return mesh
    if in_specs is not None and out_specs is not None and metadata is not None:
        return getattr(metadata, "mesh", None)
    return None


@OperationRegistry.register
class AllReduceOp(OperationImpl):
    """Stateless all-reduce collective adapter over eJKernel ``all_reduce``.

    Registered under ``"all_reduce"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"all_reduce"``."""
        return "all_reduce"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for all-reduce."""
        del mode
        return _collective_requirements("all_reduce")

    @jax.named_scope("easydel-all-reduce-native")
    def forward_native(
        self,
        x: Float[Array, "..."],
        axis_name: str | tuple[str, ...],
        *,
        mode: str | None = None,
        tp_size: int | None = None,
        collective_id: int | None = 0,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **ignore,
    ) -> Float[Array, "..."]:
        """Execute all-reduce through eJKernel ``all_reduce``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_all_reduce(
            x,
            axis_name,
            mode=mode,
            tp_size=tp_size,
            collective_id=collective_id,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class ReduceScatterOp(OperationImpl):
    """Stateless reduce-scatter collective adapter over eJKernel ``reduce_scatter``.

    Registered under ``"reduce_scatter"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"reduce_scatter"``."""
        return "reduce_scatter"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for reduce-scatter."""
        del mode
        return _collective_requirements("reduce_scatter")

    @jax.named_scope("easydel-reduce-scatter-native")
    def forward_native(
        self,
        x: Float[Array, "..."],
        axis_name: str | tuple[str, ...],
        *,
        scatter_axis: int = 0,
        tiled: bool = True,
        mode: str | None = None,
        tp_size: int | None = None,
        collective_id: int | None = 0,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **ignore,
    ) -> Float[Array, "..."]:
        """Execute reduce-scatter through eJKernel ``reduce_scatter``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_reduce_scatter(
            x,
            axis_name,
            scatter_axis=scatter_axis,
            tiled=tiled,
            mode=mode,
            tp_size=tp_size,
            collective_id=collective_id,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class AllGatherOp(OperationImpl):
    """Stateless all-gather collective adapter over eJKernel ``all_gather``.

    Registered under ``"all_gather"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"all_gather"``."""
        return "all_gather"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for all-gather."""
        del mode
        return _collective_requirements("all_gather")

    @jax.named_scope("easydel-all-gather-native")
    def forward_native(
        self,
        x: Float[Array, "..."],
        axis_name: str | tuple[str, ...],
        *,
        gather_axis: int = 0,
        tiled: bool = True,
        mode: str | None = None,
        tp_size: int | None = None,
        collective_id: int | None = 0,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **ignore,
    ) -> Float[Array, "..."]:
        """Execute all-gather through eJKernel ``all_gather``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_all_gather(
            x,
            axis_name,
            gather_axis=gather_axis,
            tiled=tiled,
            mode=mode,
            tp_size=tp_size,
            collective_id=collective_id,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class AllGatherMatmulOp(OperationImpl):
    """Stateless fused all-gather + matmul adapter over eJKernel ``all_gather_matmul``.

    Registered under ``"all_gather_matmul"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"all_gather_matmul"``."""
        return "all_gather_matmul"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for all-gather matmul."""
        del mode
        return _collective_requirements("all_gather_matmul")

    @jax.named_scope("easydel-all-gather-matmul-native")
    def forward_native(
        self,
        x: Float[Array, "m_local k"],
        y: Float[Array, "k n_local"] | Float[Array, "n_local k"],
        axis_name: str,
        *,
        rhs_transpose: bool = False,
        collective_id: int | None = 0,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        tp_size: int | None = None,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **ignore,
    ) -> Float[Array, "m n_local"]:
        """Execute fused all-gather matmul through eJKernel ``all_gather_matmul``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_all_gather_matmul(
            x,
            y,
            axis_name,
            rhs_transpose=rhs_transpose,
            collective_id=collective_id,
            precision=precision,
            tp_size=tp_size,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class ReduceScatterMatmulOp(OperationImpl):
    """Stateless fused matmul + reduce-scatter adapter over eJKernel ``reduce_scatter_matmul``.

    Registered under ``"reduce_scatter_matmul"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"reduce_scatter_matmul"``."""
        return "reduce_scatter_matmul"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for reduce-scatter matmul."""
        del mode
        return _collective_requirements("reduce_scatter_matmul")

    @jax.named_scope("easydel-reduce-scatter-matmul-native")
    def forward_native(
        self,
        x: Float[Array, "m k_shard"],
        y: Float[Array, "n k_shard"],
        axis_name: str,
        *,
        collective_id: int | None = 0,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        tp_size: int | None = None,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **ignore,
    ) -> Float[Array, "m_local n"]:
        """Execute fused reduce-scatter matmul through eJKernel ``reduce_scatter_matmul``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_reduce_scatter_matmul(
            x,
            y,
            axis_name,
            collective_id=collective_id,
            precision=precision,
            tp_size=tp_size,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )
