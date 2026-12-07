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

"""RWKV-4, RWKV-6, and RWKV-7 recurrent attention operation adapters.

Wires eJKernel's ``rwkv4``, ``rwkv6``, and ``rwkv7`` public operations into
EasyDeL's ``OperationRegistry``. Each adapter declares recurrent/hybrid cache
requirements, reads per-operation config from ``OperationMetadata``, honors
``FORCE_NATIVE_RUNTIME=1 -> platform="xla"``, and delegates execution directly
to ``ejkernel.modules.operations``.
"""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    rwkv4 as ejkernel_rwkv4,
)
from ejkernel.modules.operations import (
    rwkv6 as ejkernel_rwkv6,
)
from ejkernel.modules.operations import (
    rwkv7 as ejkernel_rwkv7,
)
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

__all__ = ("RWKV4Op", "RWKV6Op", "RWKV7Op")


def _rwkv_requirements(name: str) -> OperationRequirements:
    """Build standard recurrent-cache requirements for RWKV operations."""
    return (
        RequirementsBuilder(name)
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


@OperationRegistry.register
class RWKV4Op(OperationImpl):
    """RWKV-4 WKV linear-time recurrent attention adapter over eJKernel ``rwkv4``.

    Registered under ``"rwkv4"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"rwkv4"``."""
        return "rwkv4"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare recurrent/hybrid cache requirements for RWKV-4."""
        del mode
        return _rwkv_requirements("rwkv4")

    @jax.named_scope("easydel-rwkv4-native")
    def forward_native(
        self,
        w: Float[Array, "chans"],  # noqa: F821
        u: Float[Array, "chans"],  # noqa: F821
        k: Float[Array, "batch seq_len chans"],
        v: Float[Array, "batch seq_len chans"],
        state: Float[Array, "batch three chans"] | None = None,
        *,
        return_state: bool = False,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> (
        Float[Array, "batch seq_len chans"]
        | tuple[Float[Array, "batch seq_len chans"], Float[Array, "batch three chans"]]
    ):
        """Execute RWKV-4 WKV recurrence through eJKernel ``rwkv4``.

        Args:
            w: Channel-wise time-decay vector ``[chans]`` (non-negative).
            u: Channel-wise current-token bonus vector ``[chans]``.
            k: Key tensor ``[batch, seq_len, chans]``.
            v: Value tensor ``[batch, seq_len, chans]``.
            state: Optional initial WKV state ``[batch, 3, chans]`` storing
                ``(alpha, beta, eps)``.
            return_state: If ``True``, return ``(output, final_state)``.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``RWKV4Config`` override.
            **ignore: Additional ignored keyword arguments.

        Returns:
            Output tensor ``[batch, seq_len, chans]``, or ``(output, final_state)``
            when ``return_state=True``.
        """
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_rwkv4(
            w,
            u,
            k,
            v,
            state,
            return_state=return_state,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class RWKV6Op(OperationImpl):
    """RWKV-6 multi-head linear-time recurrent attention adapter over eJKernel ``rwkv6``.

    Registered under ``"rwkv6"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"rwkv6"``."""
        return "rwkv6"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare recurrent/hybrid cache requirements for RWKV-6."""
        del mode
        return _rwkv_requirements("rwkv6")

    @jax.named_scope("easydel-rwkv6-native")
    def forward_native(
        self,
        r: Float[Array, "batch seq_len num_heads qk_head_dim"],
        k: Float[Array, "batch seq_len num_heads qk_head_dim"],
        v: Float[Array, "batch seq_len num_heads v_head_dim"],
        w: Float[Array, "batch seq_len num_heads qk_head_dim"],
        u: Float[Array, "num_heads qk_head_dim"],
        *,
        softmax_scale: float | None = None,
        initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
        reverse: bool = False,
        cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,  # noqa: F821
        return_state: bool = False,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> (
        Float[Array, "batch seq_len num_heads v_head_dim"]
        | tuple[
            Float[Array, "batch seq_len num_heads v_head_dim"],
            Float[Array, "... num_heads qk_head_dim v_head_dim"],
        ]
    ):
        """Execute RWKV-6 recurrence through eJKernel ``rwkv6``.

        Args:
            r: Receptance (query) tensor ``[batch, seq_len, num_heads, qk_head_dim]``.
            k: Key tensor ``[batch, seq_len, num_heads, qk_head_dim]``.
            v: Value tensor ``[batch, seq_len, num_heads, v_head_dim]``.
            w: Log-decay tensor ``[batch, seq_len, num_heads, qk_head_dim]``.
            u: Per-head bonus tensor ``[num_heads, qk_head_dim]``.
            softmax_scale: Optional scaling factor for receptance.
            initial_state: Optional initial recurrent state ``[..., num_heads, K, V]``.
            reverse: Process sequence in reverse order if ``True``.
            cu_seqlens: Optional cumulative sequence lengths for packed sequences.
            return_state: If ``True``, return ``(output, final_state)``.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``RWKV6Config`` override.
            **ignore: Additional ignored keyword arguments.

        Returns:
            Output tensor, or ``(output, final_state)`` when ``return_state=True``.
        """
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_rwkv6(
            r,
            k,
            v,
            w,
            u,
            softmax_scale=softmax_scale,
            initial_state=initial_state,
            reverse=reverse,
            cu_seqlens=cu_seqlens,
            return_state=return_state,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class RWKV7Op(OperationImpl):
    """RWKV-7 DPLR recurrent attention adapter over eJKernel ``rwkv7``.

    Registered under ``"rwkv7"``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"rwkv7"``."""
        return "rwkv7"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare recurrent/hybrid cache requirements for RWKV-7."""
        del mode
        return _rwkv_requirements("rwkv7")

    @jax.named_scope("easydel-rwkv7-native")
    def forward_native(
        self,
        r: Float[Array, "batch seq_len num_heads qk_head_dim"],
        w: Float[Array, "batch seq_len num_heads qk_head_dim"],
        k: Float[Array, "batch seq_len num_heads qk_head_dim"],
        v: Float[Array, "batch seq_len num_heads v_head_dim"],
        a: Float[Array, "batch seq_len num_heads qk_head_dim"],
        b: Float[Array, "batch seq_len num_heads qk_head_dim"],
        *,
        softmax_scale: float | None = None,
        initial_state: Float[Array, "... num_heads qk_head_dim v_head_dim"] | None = None,
        reverse: bool = False,
        cu_seqlens: Int[Array, "num_seqs_plus_one"] | None = None,  # noqa: F821
        return_state: bool = False,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> (
        Float[Array, "batch seq_len num_heads v_head_dim"]
        | tuple[
            Float[Array, "batch seq_len num_heads v_head_dim"],
            Float[Array, "... num_heads qk_head_dim v_head_dim"],
        ]
    ):
        """Execute RWKV-7 DPLR recurrence through eJKernel ``rwkv7``.

        Args:
            r: Receptance (query) tensor ``[batch, seq_len, num_heads, qk_head_dim]``.
            w: Log-decay tensor ``[batch, seq_len, num_heads, qk_head_dim]``.
            k: Key tensor ``[batch, seq_len, num_heads, qk_head_dim]``.
            v: Value tensor ``[batch, seq_len, num_heads, v_head_dim]``.
            a: Low-rank update left vector ``[batch, seq_len, num_heads, qk_head_dim]``.
            b: Low-rank update right vector ``[batch, seq_len, num_heads, qk_head_dim]``.
            softmax_scale: Optional scaling factor for receptance.
            initial_state: Optional initial recurrent state ``[..., num_heads, K, V]``.
            reverse: Process sequence in reverse order if ``True``.
            cu_seqlens: Optional cumulative sequence lengths for packed sequences.
            return_state: If ``True``, return ``(output, final_state)``.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``RWKV7Config`` override.
            **ignore: Additional ignored keyword arguments.

        Returns:
            Output tensor, or ``(output, final_state)`` when ``return_state=True``.
        """
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_rwkv7(
            r,
            w,
            k,
            v,
            a,
            b,
            softmax_scale=softmax_scale,
            initial_state=initial_state,
            reverse=reverse,
            cu_seqlens=cu_seqlens,
            return_state=return_state,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )
