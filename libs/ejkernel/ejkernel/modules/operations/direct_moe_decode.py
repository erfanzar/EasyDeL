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

"""Public operation wrapper for direct-indexed zero-permute MoE decode.

Computes routed Mixture-of-Experts FFN outputs directly from
``(x, topk_ids, topk_weights, w_up, w_down)`` for small-batch inference decode
without ``repeat``, ``argsort``, ``bincount``, ``gather``, ``cumsum``, or
``unpermute`` launches. Dispatches to the 4-kernel Blackwell TileLang backend
on NVIDIA GPUs and falls back cleanly to the portable XLA reference everywhere
else.
"""

from __future__ import annotations

import functools
import os
from importlib import import_module
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import (
    AutotunePolicy,
    ConfigCache,
    ConfigSelectorChain,
    Executor,
    Invocation,
    Kernel,
    Tuner,
)
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from .configs import DirectMoeDecodeConfig

_TILELANG_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)


@functools.lru_cache(maxsize=1)
def direct_moe_decode_tilelang_available() -> bool:
    """Return whether TileLang TVM-FFI support is available for direct MoE decode."""
    try:
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
    except Exception:
        return False


class DirectMoeDecode(Kernel[DirectMoeDecodeConfig, Array]):
    """Executor-driven wrapper for direct-indexed zero-permute MoE decode."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="direct_moe_decode"``."""
        super().__init__(op_id="direct_moe_decode")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[DirectMoeDecodeConfig, Array]) -> bool:
        """Return whether the TileLang GPU backend supports this invocation."""
        if not direct_moe_decode_tilelang_available():
            return False
        for idx, name in (
            (0, "x"),
            (2, "topk_weights"),
            (3, "w_up"),
            (4, "w_down"),
            (5, "w_gate"),
            (6, "w_gate_bias"),
            (7, "w_up_bias"),
            (8, "w_down_bias"),
        ):
            arr = inv.kwargs.get(name)
            if arr is None and idx < 5 and len(inv.args) > idx:
                arr = inv.args[idx]
            raw_dtype = getattr(arr, "dtype", None)
            if raw_dtype is not None and jnp.dtype(raw_dtype) not in _TILELANG_SUPPORTED_DTYPES:
                return False
        return True

    def get_impl(self, cfg: DirectMoeDecodeConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        import_module("ejkernel.kernels._xla.direct_moe_decode")
        requested = cfg.platform
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and direct_moe_decode_tilelang_available()
            and jax.default_backend() == "gpu"
        )
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.direct_moe_decode")
        platform = detect_platform(self.op_id, requested)
        if platform == Platform.TILELANG and not tilelang_ok:
            platform = Platform.XLA
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        x: Float[Array, "tokens hidden"],
        topk_ids: Int[Array, "tokens k"],
        topk_weights: Float[Array, "tokens k"],
        w_up: Float[Array, "experts hidden n_up"] | Float[Array, "experts n_up hidden"],
        w_down: Float[Array, "experts inter hidden"] | Float[Array, "experts hidden inter"],
        *,
        activation: str = "swiglu",
        act_limit: float | None = None,
        w_gate: Float[Array, "experts hidden inter"] | Float[Array, "experts inter hidden"] | None = None,
        w_gate_bias: Float[Array, "experts inter"] | None = None,
        w_up_bias: Float[Array, "experts n_up"] | None = None,
        w_down_bias: Float[Array, "experts hidden"] | None = None,
        transpose_weights: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: DirectMoeDecodeConfig,
        **_,
    ) -> Float[Array, "tokens hidden"]:
        """Execute direct-indexed MoE decode on the selected backend."""
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = DirectMoeDecodeConfig(
                split_k_up=cfg.split_k_up,
                split_k_down=cfg.split_k_down,
                platform=platform,
                backend=resolved_backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            x,
            topk_ids,
            topk_weights,
            w_up,
            w_down,
            activation=activation,
            act_limit=act_limit,
            w_gate=w_gate,
            w_gate_bias=w_gate_bias,
            w_up_bias=w_up_bias,
            w_down_bias=w_down_bias,
            transpose_weights=bool(transpose_weights),
            split_k_up=cfg.split_k_up,
            split_k_down=cfg.split_k_down,
        )

    def heuristic_cfg(self, inv: Invocation[DirectMoeDecodeConfig, Array]) -> DirectMoeDecodeConfig:
        """Return default portable heuristic configuration."""
        _ = inv
        return DirectMoeDecodeConfig(platform="auto", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[DirectMoeDecodeConfig, Array]) -> DirectMoeDecodeConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA otherwise)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return DirectMoeDecodeConfig(platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return DirectMoeDecodeConfig(platform="tilelang", backend="gpu")
        return DirectMoeDecodeConfig(platform="xla", backend="any")

    def candidate_cfgs(self, inv: Invocation[DirectMoeDecodeConfig, Array]) -> list[DirectMoeDecodeConfig]:
        """Return default candidate list."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(self, inv: Invocation[DirectMoeDecodeConfig, Array]) -> list[DirectMoeDecodeConfig]:
        """Return GPU autotuning candidates (adaptive + split-K sweep on TileLang, plus XLA)."""
        requested = inv.kwargs.get("platform", None)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[DirectMoeDecodeConfig] = []
        if "tilelang" in platforms:
            candidates.append(
                DirectMoeDecodeConfig(split_k_up=None, split_k_down=None, platform="tilelang", backend="gpu")
            )
            for sk in (4, 8, 12, 16):
                candidates.append(
                    DirectMoeDecodeConfig(split_k_up=sk, split_k_down=sk, platform="tilelang", backend="gpu")
                )
        if "xla" in platforms:
            candidates.append(DirectMoeDecodeConfig(platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def candidate_cfgs_tpu(self, inv: Invocation[DirectMoeDecodeConfig, Array]) -> list[DirectMoeDecodeConfig]:
        """Return TPU candidates (XLA fallback)."""
        _ = inv
        return [DirectMoeDecodeConfig(platform="xla", backend="any")]

    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs


_executor: Executor[DirectMoeDecodeConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=3),
        persistent=PersistentCache("direct_moe_decode", cfg_type=DirectMoeDecodeConfig),
    )
)


def direct_moe_decode(
    x: Float[Array, "tokens hidden"],
    topk_ids: Int[Array, "tokens k"],
    topk_weights: Float[Array, "tokens k"],
    w_up: Float[Array, "experts hidden n_up"] | Float[Array, "experts n_up hidden"],
    w_down: Float[Array, "experts inter hidden"] | Float[Array, "experts hidden inter"],
    *,
    activation: str = "swiglu",
    act_limit: float | None = None,
    w_gate: Float[Array, "experts hidden inter"] | Float[Array, "experts inter hidden"] | None = None,
    w_gate_bias: Float[Array, "experts inter"] | None = None,
    w_up_bias: Float[Array, "experts n_up"] | None = None,
    w_down_bias: Float[Array, "experts hidden"] | None = None,
    transpose_weights: bool = False,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: DirectMoeDecodeConfig | None = None,
) -> Float[Array, "tokens hidden"]:
    """Execute direct-indexed zero-permute MoE decode through the eJKernel stack.

    Args:
        x: Token hidden states, shape ``(tokens, hidden)``.
        topk_ids: Selected expert indices per token, shape ``(tokens, k)``.
            Out-of-range indices (``< 0`` or ``>= experts``) are masked to zero.
        topk_weights: Routing combine weights per token, shape ``(tokens, k)``.
        w_up: Stacked up or fused gate-up expert weights, shape
            ``(experts, hidden, n_up)`` or ``(experts, n_up, hidden)`` when
            ``transpose_weights=True``.
        w_down: Stacked down-projection expert weights, shape
            ``(experts, inter, hidden)`` or ``(experts, hidden, inter)`` when
            ``transpose_weights=True``.
        activation: Activation function: ungated ``"relu2"``, ``"silu"``,
            ``"gelu"`` (``n_up == inter``) or gated ``"swiglu"``, ``"geglu"``,
            ``"clamped_swiglu"`` (``n_up == 2 * inter`` when fused or
            ``n_up == inter`` when ``w_gate`` is provided).
        act_limit: Optional positive finite clamp bound required for
            ``activation="clamped_swiglu"`` (``silu(min(gate, limit)) *
            clip(up, -limit, limit)``).
        w_gate: Optional separate gate expert weights, shape
            ``(experts, hidden, inter)`` or ``(experts, inter, hidden)`` when
            ``transpose_weights=True``.
        w_gate_bias: Optional per-expert gate bias ``(experts, inter)`` when
            ``w_gate`` is provided.
        w_up_bias: Optional per-expert up/gate-up bias ``(experts, n_up)``.
        w_down_bias: Optional per-expert down bias ``(experts, hidden)``.
        transpose_weights: Whether expert weights are stored transposed as
            ``(experts, out_dim, in_dim)``.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`DirectMoeDecodeConfig`.

    Returns:
        Combined per-token MoE output of shape ``(tokens, hidden)`` in ``x.dtype``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    return _executor(
        DirectMoeDecode(),
        x,
        topk_ids,
        topk_weights,
        w_up,
        w_down,
        activation=activation,
        act_limit=act_limit,
        w_gate=w_gate,
        w_gate_bias=w_gate_bias,
        w_up_bias=w_up_bias,
        w_down_bias=w_down_bias,
        transpose_weights=transpose_weights,
        platform=platform,
        _cfg=cfg,
    )


direct_moe_decode_op = direct_moe_decode

__all__ = (
    "DirectMoeDecode",
    "DirectMoeDecodeConfig",
    "direct_moe_decode",
    "direct_moe_decode_op",
    "direct_moe_decode_tilelang_available",
)
