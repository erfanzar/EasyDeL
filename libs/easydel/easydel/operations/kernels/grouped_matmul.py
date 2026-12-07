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

"""Grouped matmul and fused MoE W8A8 operation adapters over eJKernel.

Wires eJKernel's ``grouped_matmul``, ``grouped_matmul_channelwise``,
``grouped_matmul_w8a8``, ``moe_decode_fused_w8a8``, and ``shared_expert_w8a8``
public operations into EasyDeL's ``OperationRegistry`` as stateless, cache-free
``OperationImpl`` adapters.
"""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    grouped_matmul as ejkernel_grouped_matmul,
)
from ejkernel.modules.operations import (
    grouped_matmul_channelwise as ejkernel_grouped_matmul_channelwise,
)
from ejkernel.modules.operations import (
    grouped_matmul_w8a8 as ejkernel_grouped_matmul_w8a8,
)
from ejkernel.modules.operations import (
    moe_decode_fused_w8a8 as ejkernel_moe_decode_fused_w8a8,
)
from ejkernel.modules.operations import (
    shared_expert_w8a8 as ejkernel_shared_expert_w8a8,
)
from jax import lax
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, DTypeLike, Float, Int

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
    "GroupedMatmulChannelwiseOp",
    "GroupedMatmulOp",
    "GroupedMatmulW8A8Op",
    "MoeDecodeFusedW8A8Op",
    "SharedExpertW8A8Op",
)


def _stateless_requirements(name: str) -> OperationRequirements:
    """Build standard cache-free requirements for stateless MoE/GMM operations."""
    return (
        RequirementsBuilder(name)
        .require_metadata(MetadataField.NONE)
        .support_cache(CacheType.any())
        .no_cache_required()
        .build()
    )


@OperationRegistry.register
class GroupedMatmulOp(OperationImpl):
    """Stateless ragged grouped-matmul adapter over eJKernel ``grouped_matmul``.

    Registered under ``"grouped_matmul"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"grouped_matmul"``."""
        return "grouped_matmul"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for grouped matmul."""
        del mode
        return _stateless_requirements("grouped_matmul")

    @jax.named_scope("easydel-grouped-matmul-native")
    def forward_native(
        self,
        lhs: Float[Array, "m k"],
        rhs: Float[Array, "num_groups k n"]
        | Float[Array, "num_groups n k"]
        | Int[Array, "num_groups k n"]
        | Int[Array, "num_groups n k"],
        group_sizes: Int[Array, "num_groups_or_shards"],  # noqa: F821
        group_offset: Int[Array, "..."] | None = None,
        existing_out: Float[Array, "m out_n"] | None = None,
        *,
        preferred_element_type: DTypeLike = jnp.float32,
        rhs_scale: Float[Array, "num_groups num_blocks 1 n"] | None = None,
        rhs_bias: Float[Array, "num_groups 1 n"] | None = None,
        transpose_rhs: bool = False,
        interpret: bool = False,
        do_padding: bool = True,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        fuse_act: str | None = None,
        fuse_act_params: tuple[float, ...] = (),
        zero_initialize: bool = True,
        use_v2: bool = False,
        use_v3: bool = False,
        out_shard_callback: tp.Callable[[Float[Array, "m out_n"]], Float[Array, "m out_n"]] | None = None,
        platform: str | None = None,
        cfg: tp.Any = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        **ignore,
    ) -> Float[Array, "m out_n"]:
        """Execute grouped matrix multiplication through eJKernel ``grouped_matmul``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        resolved_mesh = mesh
        if resolved_mesh is None and in_specs is not None and out_specs is not None and self.metadata is not None:
            resolved_mesh = getattr(self.metadata, "mesh", None)
        return ejkernel_grouped_matmul(
            lhs,
            rhs,
            group_sizes,
            group_offset,
            existing_out,
            preferred_element_type=preferred_element_type,
            rhs_scale=rhs_scale,
            rhs_bias=rhs_bias,
            transpose_rhs=transpose_rhs,
            interpret=interpret,
            do_padding=do_padding,
            precision=precision,
            fuse_act=fuse_act,
            fuse_act_params=tuple(float(p) for p in (fuse_act_params or ())),
            zero_initialize=zero_initialize,
            use_v2=use_v2,
            use_v3=use_v3,
            out_shard_callback=out_shard_callback,
            platform=resolved_platform,
            cfg=resolved_cfg,
            mesh=resolved_mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )


@OperationRegistry.register
class GroupedMatmulChannelwiseOp(OperationImpl):
    """Stateless channelwise quantized grouped-matmul adapter over eJKernel.

    Registered under ``"grouped_matmul_channelwise"``. Supports W4A16, W8A16,
    W4A4, and W8A8 channelwise quantized MoE grouped matmuls.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"grouped_matmul_channelwise"``."""
        return "grouped_matmul_channelwise"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for channelwise grouped matmul."""
        del mode
        return _stateless_requirements("grouped_matmul_channelwise")

    @jax.named_scope("easydel-grouped-matmul-channelwise-native")
    def forward_native(
        self,
        lhs: Array,
        codes: Array,
        scales: Array,
        group_sizes: Array,
        *,
        activation_bits: int = 16,
        preferred_element_type: DTypeLike = jnp.bfloat16,
        tiling: tuple[int, int, int] | None = None,
        platform: str | None = None,
        mask_padding: bool = True,
        lhs_scale: Array | None = None,
        packed_pair_width: int | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Array:
        """Execute channelwise quantized grouped matmul through eJKernel."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg, default="xla")
        if resolved_platform in (None, "auto"):
            resolved_platform = "xla"
        return ejkernel_grouped_matmul_channelwise(
            lhs,
            codes,
            scales,
            group_sizes,
            activation_bits=activation_bits,
            preferred_element_type=preferred_element_type,
            tiling=tiling,
            platform=resolved_platform,
            mask_padding=mask_padding,
            lhs_scale=lhs_scale,
            packed_pair_width=packed_pair_width,
        )


@OperationRegistry.register
class GroupedMatmulW8A8Op(OperationImpl):
    """Stateless W8A8 grouped-matmul adapter over eJKernel ``grouped_matmul_w8a8``.

    Registered under ``"grouped_matmul_w8a8"``. Executes on eJKernel's XLA W8A8
    grouped-matmul path (inherently XLA-native under ``FORCE_NATIVE_RUNTIME=1``).
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"grouped_matmul_w8a8"``."""
        return "grouped_matmul_w8a8"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for W8A8 grouped matmul."""
        del mode
        return _stateless_requirements("grouped_matmul_w8a8")

    @jax.named_scope("easydel-grouped-matmul-w8a8-native")
    def forward_native(
        self,
        lhs: Array,
        rhs_codes: Array,
        rhs_scales: Array,
        group_sizes: Array,
        *,
        preferred_element_type: jnp.dtype = jnp.bfloat16,
        tiling: tuple[int, int, int] | None = None,
        **ignore,
    ) -> Array:
        """Execute W8A8 grouped matmul through eJKernel ``grouped_matmul_w8a8``."""
        del ignore
        return ejkernel_grouped_matmul_w8a8(
            lhs,
            rhs_codes,
            rhs_scales,
            group_sizes,
            preferred_element_type=preferred_element_type,
            tiling=tiling,
        )


@OperationRegistry.register
class MoeDecodeFusedW8A8Op(OperationImpl):
    """Stateless fused MoE W8A8 decode adapter over eJKernel ``moe_decode_fused_w8a8``.

    Registered under ``"moe_decode_fused_w8a8"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"moe_decode_fused_w8a8"``."""
        return "moe_decode_fused_w8a8"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for fused MoE W8A8 decode."""
        del mode
        return _stateless_requirements("moe_decode_fused_w8a8")

    @jax.named_scope("easydel-moe-decode-fused-w8a8-native")
    def forward_native(
        self,
        x: Float[Array, "tokens hidden"],
        expert_ids: Int[Array, "tokens k"],
        combine_weights: Float[Array, "tokens k"],
        gate_codes: Int[Array, "experts hidden inter"],
        gate_scales: Float[Array, "experts 1 inter"],
        up_codes: Int[Array, "experts hidden inter"],
        up_scales: Float[Array, "experts 1 inter"],
        down_codes: Int[Array, "experts inter hidden"],
        down_scales: Float[Array, "experts 1 hidden"],
        control: Int[Array, "3"],
        shared_gate_up_codes: Int[Array, "hidden two_sinter"] | None = None,
        shared_gate_up_scales: Float[Array, "1 two_sinter"] | None = None,
        shared_down_codes: Int[Array, "sinter hidden"] | None = None,
        shared_down_scales: Float[Array, "1 hidden"] | None = None,
        *,
        activation: str = "silu",
        act_params: tuple[float, ...] = (),
        shared_activation: str = "silu",
        shared_act_params: tuple[float, ...] = (),
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Float[Array, "tokens hidden"]:
        """Execute fused MoE W8A8 decode through eJKernel ``moe_decode_fused_w8a8``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_moe_decode_fused_w8a8(
            x,
            expert_ids,
            combine_weights,
            gate_codes,
            gate_scales,
            up_codes,
            up_scales,
            down_codes,
            down_scales,
            control,
            shared_gate_up_codes,
            shared_gate_up_scales,
            shared_down_codes,
            shared_down_scales,
            activation=activation,
            act_params=act_params,
            shared_activation=shared_activation,
            shared_act_params=shared_act_params,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class SharedExpertW8A8Op(OperationImpl):
    """Stateless W8A8 shared-expert MLP adapter over eJKernel ``shared_expert_w8a8``.

    Registered under ``"shared_expert_w8a8"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"shared_expert_w8a8"``."""
        return "shared_expert_w8a8"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for W8A8 shared expert."""
        del mode
        return _stateless_requirements("shared_expert_w8a8")

    @jax.named_scope("easydel-shared-expert-w8a8-native")
    def forward_native(
        self,
        rows: Float[Array, "rows hidden"],
        gate_up_codes: Int[Array, "hidden two_inter"],
        gate_up_scales: Float[Array, "1 two_inter"],
        down_codes: Int[Array, "inter hidden"],
        down_scales: Float[Array, "1 hidden"],
        *,
        activation: str = "silu",
        act_params: tuple[float, ...] = (),
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Float[Array, "rows hidden"]:
        """Execute W8A8 shared-expert MLP through eJKernel ``shared_expert_w8a8``."""
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_shared_expert_w8a8(
            rows,
            gate_up_codes,
            gate_up_scales,
            down_codes,
            down_scales,
            activation=activation,
            act_params=act_params,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )
