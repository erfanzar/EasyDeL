# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Single-token ragged short causal convolution decode over in-place slot pools.

Provides the public eJKernel operation ``ragged_short_conv_decode`` for
continuous-batching decode steps with static per-channel taps, dynamic
per-head taps, or their sum.  On TPU, dispatches to a Pallas kernel that
aliases ``conv_state`` in place and async-DMAs only the active ``token_slots``
(``O(T_active)`` state traffic instead of ``O(max_slots)``), with a mandatory
``Platform.XLA`` reference and fallback.
"""

from __future__ import annotations

from typing import Literal

from jaxtyping import Array, Bool, Float, Int

from ejkernel.kernels._registry import Backend, kernel_registry
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel, Tuner
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from .configs import RaggedShortConvDecodeConfig

_CFG_FIELDS = frozenset(getattr(RaggedShortConvDecodeConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: RaggedShortConvDecodeConfig | dict | None) -> RaggedShortConvDecodeConfig:
    """Restore an executor-serialized config or return the default."""
    if cfg is None:
        return RaggedShortConvDecodeConfig()
    if isinstance(cfg, dict):
        return RaggedShortConvDecodeConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


class RaggedShortConvDecode(Kernel[RaggedShortConvDecodeConfig, tuple[Array, Array]]):
    """Single-token ragged short causal conv decode over an in-place slot pool."""

    version = "1"

    def __init__(self):
        """Initialize the operation under ``op_id="ragged_short_conv_decode"``."""
        super().__init__(op_id="ragged_short_conv_decode")

    def get_impl(self, cfg: RaggedShortConvDecodeConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        platform = detect_platform(self.op_id, cfg.platform)
        return kernel_registry.get(self.op_id, platform=platform, backend=cfg.backend)

    def run(
        self,
        x: Float[Array, "num_tokens channels"],
        conv_state: Float[Array, "max_slots channels d_conv"],
        token_slots: Int[Array, "num_tokens"],
        weight: Float[Array, "channels d_conv"] | None = None,
        *,
        dynamic_weight: Float[Array, "num_tokens num_heads d_conv"] | None = None,
        bias: Float[Array, "channels"] | None = None,
        residual_scale: Float[Array, "channels"] | Float[Array, ""] | float | None = None,
        output_scale: float | None = None,
        valid_mask: Bool[Array, "num_tokens"] | None = None,
        activation: Literal["silu", "swish"] | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: RaggedShortConvDecodeConfig,
        **_,
    ) -> tuple[Float[Array, "num_tokens channels"], Float[Array, "max_slots channels d_conv"]]:
        """Execute ``ragged_short_conv_decode`` on the resolved backend."""
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = RaggedShortConvDecodeConfig(
                block_tokens=cfg.block_tokens,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            x,
            conv_state,
            token_slots,
            weight,
            dynamic_weight=dynamic_weight,
            bias=bias,
            residual_scale=residual_scale,
            output_scale=output_scale,
            valid_mask=valid_mask,
            activation=activation,
            block_tokens=int(cfg.block_tokens),
        )

    def heuristic_cfg(self, inv: Invocation) -> RaggedShortConvDecodeConfig:
        """Return default automatic configuration."""
        del inv
        return RaggedShortConvDecodeConfig(block_tokens=0, platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation) -> list[RaggedShortConvDecodeConfig]:
        """Return candidate configs (heuristic only; tiling is derived from VMEM)."""
        return [self.heuristic_cfg(inv)]


_ragged_short_conv_decode_executor: Executor = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback="heuristics",
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=1),
        persistent=PersistentCache("ragged-short-conv-decode"),
    )
)


def ragged_short_conv_decode(
    x: Float[Array, "num_tokens channels"],
    conv_state: Float[Array, "max_slots channels d_conv"],
    token_slots: Int[Array, "num_tokens"],
    weight: Float[Array, "channels d_conv"] | None = None,
    *,
    dynamic_weight: Float[Array, "num_tokens num_heads d_conv"] | None = None,
    bias: Float[Array, "channels"] | None = None,
    residual_scale: Float[Array, "channels"] | Float[Array, ""] | float | None = None,
    output_scale: float | None = None,
    valid_mask: Bool[Array, "num_tokens"] | None = None,
    activation: Literal["silu", "swish"] | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: RaggedShortConvDecodeConfig | None = None,
) -> tuple[Float[Array, "num_tokens channels"], Float[Array, "max_slots channels d_conv"]]:
    """Execute single-token ragged short causal convolution decode over a slot pool.

    Both ``conv_state`` windows and convolution tap weights use chronological
    (window-aligned) ordering: index ``0`` is the oldest entry in the shifted
    window and index ``d_conv - 1`` is the current decode token ``x[t]``.
    Callers storing lag-ordered taps (tap ``0`` = current token, such as
    ``DynamicResidualShortConvolution``) must reverse the trailing tap axis
    before invoking this operation.

    Inactive rows (``token_slots[t] < 0``, ``token_slots[t] >= max_slots``, or
    ``valid_mask[t] == False``) output zeros and leave ``conv_state`` unchanged.

    Args:
        x: Packed decode tokens ``[num_tokens, channels]``.
        conv_state: Rolling state pool ``[max_slots, channels, d_conv]``.
        token_slots: Target pool slot per token ``[num_tokens]`` (negative or
            out-of-range marks inactive/padding tokens).
        weight: Optional static depthwise kernel ``[channels, d_conv]`` in
            chronological order.
        dynamic_weight: Optional per-token per-head dynamic kernel
            ``[num_tokens, num_heads, d_conv]`` in chronological order.  When
            both ``weight`` and ``dynamic_weight`` are provided, their tap
            weights are summed in float32.
        bias: Optional per-channel additive bias ``[channels]``.
        residual_scale: Optional residual scale (scalar or ``[channels]``
            vector) applied as ``x + residual_scale * conv_out``; ``None``
            returns ``conv_out``.
        output_scale: Optional scalar multiplier applied to the output after
            any residual addition (e.g. ``residual_scale=1.0, output_scale=s``
            computes ``(conv_out + x) * s``).
        valid_mask: Optional boolean mask ``[num_tokens]`` indicating active rows.
        activation: Optional activation applied to ``conv_out`` before residual
            addition (``"silu"`` or ``"swish"``).
        platform: Optional backend platform override (e.g. ``"pallas"``,
            ``"xla"``, ``"auto"``).
        cfg: Optional ``RaggedShortConvDecodeConfig`` override.

    Returns:
        Tuple ``(output, updated_conv_state)`` where ``output`` has shape
        ``[num_tokens, channels]`` (same dtype as ``x``) and
        ``updated_conv_state`` has shape ``[max_slots, channels, d_conv]``
        (same dtype as ``conv_state``).
    """
    return _ragged_short_conv_decode_executor(
        RaggedShortConvDecode(),
        x=x,
        conv_state=conv_state,
        token_slots=token_slots,
        weight=weight,
        dynamic_weight=dynamic_weight,
        bias=bias,
        residual_scale=residual_scale,
        output_scale=output_scale,
        valid_mask=valid_mask,
        activation=activation,
        platform=platform,
        _cfg=cfg,
    )


__all__ = (
    "RaggedShortConvDecode",
    "RaggedShortConvDecodeConfig",
    "ragged_short_conv_decode",
)
