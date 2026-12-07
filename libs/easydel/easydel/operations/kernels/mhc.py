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

"""Manifold Hyper-Connection (mHC) and Sinkhorn-Knopp operation adapters over eJKernel.

Wires all nine mHC and Sinkhorn-Knopp eJKernel operations into EasyDeL's
``OperationRegistry`` as stateless, cache-free ``OperationImpl`` adapters:

* ``MHCCollapseOp`` (``"mhc_collapse"``)
* ``MHCExpandOp`` (``"mhc_expand"``)
* ``MHCCoefficientsOp`` (``"mhc_coefficients"``)
* ``MHCDecodeReadOp`` (``"mhc_decode_read"``)
* ``MHCDecodeWriteOp`` (``"mhc_decode_write"``)
* ``MHCPrefillProjectOp`` (``"mhc_prefill_project"``)
* ``MHCPrefillReadOp`` (``"mhc_prefill_read"``)
* ``MHCPrefillWriteOp`` (``"mhc_prefill_write"``)
* ``SinkhornKnoppOp`` (``"sinkhorn_knopp"``)
"""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    mhc_coefficients as ejkernel_mhc_coefficients,
)
from ejkernel.modules.operations import (
    mhc_collapse as ejkernel_mhc_collapse,
)
from ejkernel.modules.operations import (
    mhc_decode_read as ejkernel_mhc_decode_read,
)
from ejkernel.modules.operations import (
    mhc_decode_write as ejkernel_mhc_decode_write,
)
from ejkernel.modules.operations import (
    mhc_expand as ejkernel_mhc_expand,
)
from ejkernel.modules.operations import (
    mhc_prefill_project as ejkernel_mhc_prefill_project,
)
from ejkernel.modules.operations import (
    mhc_prefill_read as ejkernel_mhc_prefill_read,
)
from ejkernel.modules.operations import (
    mhc_prefill_write as ejkernel_mhc_prefill_write,
)
from ejkernel.modules.operations import (
    sinkhorn_knopp as ejkernel_sinkhorn_knopp,
)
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
    "MHCCoefficientsOp",
    "MHCCollapseOp",
    "MHCDecodeReadOp",
    "MHCDecodeWriteOp",
    "MHCExpandOp",
    "MHCPrefillProjectOp",
    "MHCPrefillReadOp",
    "MHCPrefillWriteOp",
    "SinkhornKnoppOp",
)


def _mhc_requirements(name: str) -> OperationRequirements:
    """Build standard cache-free requirements for stateless mHC operations."""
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
    in_specs: tuple[PartitionSpec, ...] | None,
    out_specs: tp.Any,
) -> Mesh | None:
    """Only attach metadata.mesh automatically when explicit shard_map specs are supplied."""
    if mesh is not None:
        return mesh
    if in_specs is not None and out_specs is not None and metadata is not None:
        return getattr(metadata, "mesh", None)
    return None


@OperationRegistry.register
class MHCCollapseOp(OperationImpl):
    """Stateless mHC stream-collapse adapter over eJKernel ``mhc_collapse``.

    Registered under ``"mhc_collapse"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mhc_collapse"``."""
        return "mhc_collapse"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mHC collapse."""
        del mode
        return _mhc_requirements("mhc_collapse")

    @jax.named_scope("easydel-mhc-collapse-native")
    def forward_native(
        self,
        x: Float[Array, "batch seq hc width"],
        fn: Float[Array, "mix hc width"],
        base: Float[Array, "mix"],  # noqa: F821
        scale: Float[Array, "three"],  # noqa: F821
        hidden_size: int | None = None,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
        rms_eps: float = 1e-6,
        axis_name: str | tuple[str, ...] | None = None,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: tuple[PartitionSpec, ...] | None = None,
        **ignore,
    ) -> tuple[Float[Array, "batch seq hc"], Float[Array, "batch seq hc hc"], Float[Array, "batch seq width"]]:
        """Execute mHC collapse through eJKernel ``mhc_collapse``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mhc_collapse(
            x,
            fn,
            base,
            scale,
            hidden_size=hidden_size,
            sinkhorn_iters=sinkhorn_iters,
            eps=eps,
            rms_eps=rms_eps,
            axis_name=axis_name,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class MHCExpandOp(OperationImpl):
    """Stateless mHC stream-expand adapter over eJKernel ``mhc_expand``.

    Registered under ``"mhc_expand"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mhc_expand"``."""
        return "mhc_expand"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mHC expand."""
        del mode
        return _mhc_requirements("mhc_expand")

    @jax.named_scope("easydel-mhc-expand-native")
    def forward_native(
        self,
        x: Float[Array, "batch seq hc width"],
        out: Float[Array, "batch seq width"],
        post: Float[Array, "batch seq hc"],
        comb: Float[Array, "batch seq hc hc"],
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **ignore,
    ) -> Float[Array, "batch seq hc width"]:
        """Execute mHC expand through eJKernel ``mhc_expand``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mhc_expand(
            x,
            out,
            post,
            comb,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=_resolve_shard_mesh(self.metadata, mesh, in_specs, out_specs),
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class MHCCoefficientsOp(OperationImpl):
    """Stateless mHC gate/Sinkhorn coefficient adapter over eJKernel ``mhc_coefficients``.

    Registered under ``"mhc_coefficients"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mhc_coefficients"``."""
        return "mhc_coefficients"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mHC coefficients."""
        del mode
        return _mhc_requirements("mhc_coefficients")

    @jax.named_scope("easydel-mhc-coefficients-native")
    def forward_native(
        self,
        logits: Array,
        base: Array,
        scale: Array,
        hc_mult: int = 4,
        n_iters: int = 20,
        eps: float = 1e-6,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> tuple[Array, Array, Array]:
        """Execute mHC coefficient computation through eJKernel ``mhc_coefficients``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mhc_coefficients(
            logits,
            base,
            scale,
            hc_mult=hc_mult,
            n_iters=n_iters,
            eps=eps,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class MHCDecodeReadOp(OperationImpl):
    """Stateless mHC fused decode-read adapter over eJKernel ``mhc_decode_read``.

    Registered under ``"mhc_decode_read"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mhc_decode_read"``."""
        return "mhc_decode_read"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mHC decode read."""
        del mode
        return _mhc_requirements("mhc_decode_read")

    @jax.named_scope("easydel-mhc-decode-read-native")
    def forward_native(
        self,
        logits: Array,
        base: Array,
        scale: Array,
        streams: Array,
        n_iters: int = 20,
        eps: float = 1e-6,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> tuple[Array, Array]:
        """Execute mHC decode read through eJKernel ``mhc_decode_read``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mhc_decode_read(
            logits,
            base,
            scale,
            streams,
            n_iters=n_iters,
            eps=eps,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class MHCDecodeWriteOp(OperationImpl):
    """Stateless mHC fused decode-write adapter over eJKernel ``mhc_decode_write``.

    Registered under ``"mhc_decode_write"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mhc_decode_write"``."""
        return "mhc_decode_write"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mHC decode write."""
        del mode
        return _mhc_requirements("mhc_decode_write")

    @jax.named_scope("easydel-mhc-decode-write-native")
    def forward_native(
        self,
        streams: Array,
        out: Array,
        table: Array,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Array:
        """Execute mHC decode write through eJKernel ``mhc_decode_write``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mhc_decode_write(
            streams,
            out,
            table,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class MHCPrefillProjectOp(OperationImpl):
    """Stateless mHC fused prefill-project adapter over eJKernel ``mhc_prefill_project``.

    Registered under ``"mhc_prefill_project"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mhc_prefill_project"``."""
        return "mhc_prefill_project"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mHC prefill project."""
        del mode
        return _mhc_requirements("mhc_prefill_project")

    @jax.named_scope("easydel-mhc-prefill-project-native")
    def forward_native(
        self,
        streams: Array,
        fn: Array,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Array:
        """Execute mHC prefill projection through eJKernel ``mhc_prefill_project``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mhc_prefill_project(
            streams,
            fn,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class MHCPrefillReadOp(OperationImpl):
    """Stateless mHC fused prefill-read adapter over eJKernel ``mhc_prefill_read``.

    Registered under ``"mhc_prefill_read"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mhc_prefill_read"``."""
        return "mhc_prefill_read"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mHC prefill read."""
        del mode
        return _mhc_requirements("mhc_prefill_read")

    @jax.named_scope("easydel-mhc-prefill-read-native")
    def forward_native(
        self,
        stats: Array,
        base: Array,
        scale: Array,
        streams: Array,
        global_width: int,
        norm_eps: float = 1e-6,
        n_iters: int = 20,
        eps: float = 1e-6,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> tuple[Array, Array]:
        """Execute mHC prefill read through eJKernel ``mhc_prefill_read``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mhc_prefill_read(
            stats,
            base,
            scale,
            streams,
            global_width=global_width,
            norm_eps=norm_eps,
            n_iters=n_iters,
            eps=eps,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class MHCPrefillWriteOp(OperationImpl):
    """Stateless mHC fused prefill-write adapter over eJKernel ``mhc_prefill_write``.

    Registered under ``"mhc_prefill_write"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"mhc_prefill_write"``."""
        return "mhc_prefill_write"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for mHC prefill write."""
        del mode
        return _mhc_requirements("mhc_prefill_write")

    @jax.named_scope("easydel-mhc-prefill-write-native")
    def forward_native(
        self,
        streams: Array,
        out: Array,
        table: Array,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Array:
        """Execute mHC prefill write through eJKernel ``mhc_prefill_write``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_mhc_prefill_write(
            streams,
            out,
            table,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class SinkhornKnoppOp(OperationImpl):
    """Stateless Sinkhorn-Knopp doubly-stochastic projection adapter over eJKernel.

    Registered under ``"sinkhorn_knopp"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"sinkhorn_knopp"``."""
        return "sinkhorn_knopp"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for Sinkhorn-Knopp."""
        del mode
        return _mhc_requirements("sinkhorn_knopp")

    @jax.named_scope("easydel-sinkhorn-knopp-native")
    def forward_native(
        self,
        matrix: Float[Array, "batch seq rows cols"],
        n_iters: int = 20,
        eps: float = 1e-6,
        *,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Float[Array, "batch seq rows cols"]:
        """Execute Sinkhorn-Knopp projection through eJKernel ``sinkhorn_knopp``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_sinkhorn_knopp(
            matrix,
            n_iters=n_iters,
            eps=eps,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )
