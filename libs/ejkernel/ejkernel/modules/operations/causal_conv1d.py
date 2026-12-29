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

"""Public operation wrapper for dense causal depthwise 1D convolution."""

from __future__ import annotations

import os
from importlib import import_module
from typing import Literal

import jax
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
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
from .configs import CausalConv1DConfig

_CFG_FIELDS = frozenset(getattr(CausalConv1DConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: CausalConv1DConfig | dict | None) -> CausalConv1DConfig:
    if cfg is None:
        return CausalConv1DConfig()
    if isinstance(cfg, dict):
        return CausalConv1DConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


class CausalConv1D(Kernel[CausalConv1DConfig, Array | tuple[Array, Array]]):
    """Dense causal depthwise 1D convolution with optional dilation, segment masking, and state carry."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="causal_conv1d"``."""
        super().__init__(op_id="causal_conv1d")

    def get_impl(self, cfg: CausalConv1DConfig):
        """Resolve the registry implementation for ``cfg``."""
        platform = detect_platform(self.op_id, cfg.platform)
        if platform == Platform.TILELANG:
            if (
                cfg.backend in (Backend.ANY, Backend.GPU)
                and has_tilelang_ffi_support()
                and jax.default_backend() == "gpu"
            ):
                import_module("ejkernel.kernels._tilelang.causal_conv1d")
            else:
                platform = Platform.XLA
        return kernel_registry.get(self.op_id, platform=platform, backend=cfg.backend)

    def run(
        self,
        x: Float[Array, "batch seq dim"],
        weight: Float[Array, "dim width"],
        bias: Float[Array, "dim"] | None = None,
        conv_state: Float[Array, "batch dim state_len"] | None = None,
        segment_ids: Int[Array, "batch seq"] | None = None,
        *,
        dilation: int = 1,
        activation: str | None = None,
        return_conv_state: bool = False,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: CausalConv1DConfig,
    ) -> Float[Array, "batch seq dim"] | tuple[Float[Array, "batch seq dim"], Float[Array, "batch dim state_len"]]:
        """Execute causal depthwise 1D convolution on the selected backend."""
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = CausalConv1DConfig(
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            x,
            weight,
            bias=bias,
            conv_state=conv_state,
            segment_ids=segment_ids,
            dilation=dilation,
            activation=activation,
            return_conv_state=return_conv_state,
            precision=precision,
        )

    def heuristic_cfg(self, inv: Invocation[CausalConv1DConfig, Array | tuple[Array, Array]]) -> CausalConv1DConfig:
        """Return default heuristic configuration."""
        return CausalConv1DConfig(platform="auto", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[CausalConv1DConfig, Array | tuple[Array, Array]]
    ) -> list[CausalConv1DConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(
        self, inv: Invocation[CausalConv1DConfig, Array | tuple[Array, Array]]
    ) -> list[CausalConv1DConfig]:
        """Return GPU candidates for TileLang and XLA causal depthwise 1D convolution."""
        requested = inv.kwargs.get("platform", None)
        platforms = ("tilelang", "xla") if requested in (None, "auto") else (str(requested),)
        candidates: list[CausalConv1DConfig] = []
        if "tilelang" in platforms and has_tilelang_ffi_support():
            candidates.append(CausalConv1DConfig(platform="tilelang", backend="gpu"))
        if "xla" in platforms:
            candidates.append(CausalConv1DConfig(platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        x: Float[Array, "batch seq dim"],
        weight: Float[Array, "dim width"],
        bias: Float[Array, "dim"] | None = None,
        conv_state: Float[Array, "batch dim state_len"] | None = None,
        segment_ids: Int[Array, "batch seq"] | None = None,
        *,
        dilation: int = 1,
        activation: str | None = None,
        return_conv_state: bool = False,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: CausalConv1DConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | tuple[PartitionSpec, PartitionSpec] | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper over batch/channel axes."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        arrays = (x, weight, bias, conv_state, segment_ids)
        present = tuple(i for i, arr in enumerate(arrays) if arr is not None)
        if len(in_specs) == 5:
            mapped_in_specs = tuple(in_specs[i] for i in present)
        elif len(in_specs) == len(present):
            mapped_in_specs = tuple(in_specs)
        else:
            raise ValueError(f"in_specs must have 5 or {len(present)} entries, got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(*local):
            full: list[Array | None] = [None] * 5
            for i, arr in zip(present, local, strict=True):
                full[i] = arr
            return self.run(
                full[0],  # type: ignore[arg-type]
                full[1],  # type: ignore[arg-type]
                bias=full[2],
                conv_state=full[3],
                segment_ids=full[4],
                dilation=dilation,
                activation=activation,
                return_conv_state=return_conv_state,
                precision=precision,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=mapped_in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, tuple(arrays[i] for i in present)


_causal_conv1d_executor: Executor[CausalConv1DConfig, Array | tuple[Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("causal-conv1d", cfg_type=CausalConv1DConfig),
    )
)


def causal_conv1d(
    x: Float[Array, "batch seq dim"],
    weight: Float[Array, "dim width"],
    bias: Float[Array, "dim"] | None = None,
    conv_state: Float[Array, "batch dim state_len"] | None = None,
    segment_ids: Int[Array, "batch seq"] | None = None,
    *,
    dilation: int = 1,
    activation: str | None = None,
    return_conv_state: bool = False,
    precision: jax.lax.PrecisionLike = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: CausalConv1DConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | tuple[PartitionSpec, PartitionSpec] | None = None,
) -> Float[Array, "batch seq dim"] | tuple[Float[Array, "batch seq dim"], Float[Array, "batch dim state_len"]]:
    """Run causal depthwise 1D convolution through the ejkernel executor.

    Args:
        x: Input sequence ``[batch, seq, dim]``.
        weight: Depthwise kernel ``[dim, width]`` ordered oldest-to-newest.
        bias: Optional per-channel bias ``[dim]``.
        conv_state: Optional rolling state ``[batch, dim, state_len]``.
        segment_ids: Optional packed-document segment ids ``[batch, seq]``.
        dilation: Kernel dilation factor (default: 1).
        activation: Optional activation: ``None``, ``"silu"``, or ``"swish"``.
        return_conv_state: When ``True``, return ``(out, updated_conv_state)``.
        precision: Optional convolution precision for wide kernels.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`CausalConv1DConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for input arrays.
        out_specs: Partition spec(s) for output(s).

    Returns:
        Convolved sequence ``[batch, seq, dim]`` in ``x.dtype``, or
        ``(out, updated_conv_state)`` when ``return_conv_state=True``.
    """
    if cfg is not None:
        cfg_platform = cfg.get("platform") if isinstance(cfg, dict) else cfg.platform
        if platform is None and cfg_platform == Platform.TILELANG:
            platform = "tilelang"
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _causal_conv1d_executor(
        CausalConv1D(),
        x,
        weight,
        bias=bias,
        conv_state=conv_state,
        segment_ids=segment_ids,
        dilation=dilation,
        activation=activation,
        return_conv_state=return_conv_state,
        precision=precision,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


def causal_conv1d_split3(
    x0: Float[Array, "batch seq dim0"],
    x1: Float[Array, "batch seq dim1"],
    x2: Float[Array, "batch seq dim2"],
    weight: Float[Array, "dim width"],
    bias: Float[Array, "dim"] | None = None,
    segment_ids: Int[Array, "batch seq"] | None = None,
    *,
    dilation: int = 1,
    activation: str | None = "silu",
    precision: jax.lax.PrecisionLike = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: CausalConv1DConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> tuple[
    Float[Array, "batch seq dim0"],
    Float[Array, "batch seq dim1"],
    Float[Array, "batch seq dim2"],
]:
    """Run 3-segment causal depthwise 1D convolution across ``(x0, x1, x2)``.

    Dispatches each segment through :func:`causal_conv1d` (which selects the
    vectorized streaming TileLang kernel on NVIDIA GPU and XLA on TPU/CPU).
    B300 hardware benchmarks showed three specialized ``causal_conv1d_vec_stream``
    launches (2.04ms fwd / 3.02ms bwd on Nemotron-3.5 131K) outperform the
    merged split3 kernel (3.15ms fwd / 4.07ms bwd).
    """
    d0, d1, d2 = int(x0.shape[-1]), int(x1.shape[-1]), int(x2.shape[-1])
    y0 = causal_conv1d(
        x0,
        weight[:d0],
        bias[:d0] if bias is not None else None,
        None,
        segment_ids,
        dilation=dilation,
        activation=activation,
        return_conv_state=False,
        precision=precision,
        platform=platform,
        cfg=cfg,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
    )
    y1 = causal_conv1d(
        x1,
        weight[d0 : d0 + d1],
        bias[d0 : d0 + d1] if bias is not None else None,
        None,
        segment_ids,
        dilation=dilation,
        activation=activation,
        return_conv_state=False,
        precision=precision,
        platform=platform,
        cfg=cfg,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
    )
    y2 = causal_conv1d(
        x2,
        weight[d0 + d1 : d0 + d1 + d2],
        bias[d0 + d1 : d0 + d1 + d2] if bias is not None else None,
        None,
        segment_ids,
        dilation=dilation,
        activation=activation,
        return_conv_state=False,
        precision=precision,
        platform=platform,
        cfg=cfg,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
    )
    return y0, y1, y2  # type: ignore[return-value]


__all__ = (
    "CausalConv1D",
    "CausalConv1DConfig",
    "causal_conv1d",
    "causal_conv1d_split3",
)
