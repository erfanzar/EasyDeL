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

"""Public operation wrappers for ``gated_residual_mix_mean``, ``gated_residual_inject``,
and ``gated_residual_inject_rms_norm``.

Auto-routes to the 128-bit Blackwell-optimized TileLang GPU kernels (with
single-launch ``custom_vjp`` backward, zero-copy ``d_hyper`` pass-through, and
dynamic-``N`` cubin reuse) on NVIDIA GPUs when ``tilelang`` + ``jax_tvm_ffi``
are installed, and falls back cleanly to the portable XLA reference
implementations on CPU/TPU or for unsupported dtypes/shapes.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Literal

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, DTypeLike, Float

from ejkernel.callib import hash_fn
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

from ..base import detect_platform, mesh_to_jax_mesh
from .configs import BaseOperationConfig

TILELANG_MAX_HC: int = 16

_TILELANG_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)

PlatformName = Literal["triton", "pallas", "cuda", "cute", "tilelang", "xla", "auto"]


@dataclass
class GatedResidualMixMeanConfig(BaseOperationConfig):
    """Configuration for :class:`GatedResidualMixMeanOperation`."""

    __hash__ = hash_fn


@dataclass
class GatedResidualInjectConfig(BaseOperationConfig):
    """Configuration for :class:`GatedResidualInjectOperation`."""

    __hash__ = hash_fn


@dataclass
class GatedResidualInjectRmsNormConfig(BaseOperationConfig):
    """Configuration for :class:`GatedResidualInjectRmsNormOperation`."""

    __hash__ = hash_fn


def _is_nvidia_gpu() -> bool:
    """Return whether the active JAX runtime exposes at least one NVIDIA GPU."""
    try:
        for dev in jax.local_devices():
            kind = getattr(dev, "device_kind", "") or ""
            if isinstance(kind, str) and "NVIDIA" in kind.upper():
                return True
    except Exception:
        return False
    return False


@functools.lru_cache(maxsize=1)
def gated_residual_tilelang_available() -> bool:
    """Return whether TileLang TVM-FFI support is available for gated-residual kernels on NVIDIA GPUs."""
    try:
        return bool(
            _is_nvidia_gpu()
            and has_tilelang_ffi_support()
            and find_spec("ejkernel.kernels._tilelang.gated_residual") is not None
        )
    except Exception:
        return False


def _is_gpu_backend() -> bool:
    """Return whether JAX's active default backend is GPU/CUDA."""
    try:
        return jax.default_backend() in ("gpu", "cuda") and _is_nvidia_gpu()
    except Exception:
        return False


class GatedResidualMixMeanOperation(Kernel[GatedResidualMixMeanConfig, Array]):
    """Executor-driven operation wrapper for fused ``gated_residual_mix_mean``."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="gated_residual_mix_mean"``."""
        super().__init__(op_id="gated_residual_mix_mean")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[GatedResidualMixMeanConfig, Array]) -> bool:
        """Return whether the TileLang GPU kernel supports this invocation."""
        if not gated_residual_tilelang_available():
            return False
        up_logits = inv.kwargs.get("up_logits")
        if up_logits is None and len(inv.args) > 0:
            up_logits = inv.args[0]
        normed = inv.kwargs.get("normed")
        if normed is None and len(inv.args) > 1:
            normed = inv.args[1]
        if up_logits is None or normed is None or getattr(up_logits, "ndim", 0) < 1:
            return False
        if int(up_logits.size) == 0 or tuple(int(s) for s in up_logits.shape) != tuple(int(s) for s in normed.shape):
            return False
        hc = int(inv.kwargs.get("hc_count", 4))
        if not (1 <= hc <= TILELANG_MAX_HC) or int(up_logits.shape[-1]) % hc != 0:
            return False
        u_dtype = getattr(up_logits, "dtype", None)
        n_dtype = getattr(normed, "dtype", None)
        if u_dtype is None or n_dtype is None:
            return False
        return jnp.dtype(u_dtype) in _TILELANG_SUPPORTED_DTYPES and jnp.dtype(n_dtype) in _TILELANG_SUPPORTED_DTYPES

    def get_impl(self, cfg: GatedResidualMixMeanConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        import_module("ejkernel.kernels._xla.gated_residual")
        requested = cfg.platform
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU) and _is_gpu_backend() and gated_residual_tilelang_available()
        )
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.gated_residual")
        platform = detect_platform(self.op_id, requested, prefer_tilelang=has_tilelang_ffi_support())
        if platform == Platform.TILELANG and not tilelang_ok:
            platform = Platform.XLA
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        up_logits: Float[Array, "... hc_hidden"],
        normed: Float[Array, "... hc_hidden"],
        *,
        hc_count: int = 4,
        platform: PlatformName | None = None,
        cfg: GatedResidualMixMeanConfig,
        **_,
    ) -> Float[Array, "... hidden"]:
        """Execute ``gated_residual_mix_mean`` on the resolved backend."""
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = GatedResidualMixMeanConfig(platform=platform, backend=resolved_backend)
        impl = self.get_impl(cfg)
        return impl(up_logits, normed, hc_count=int(hc_count))

    def heuristic_cfg(self, inv: Invocation[GatedResidualMixMeanConfig, Array]) -> GatedResidualMixMeanConfig:
        """Return portable default configuration (XLA on non-GPU backends)."""
        _ = inv
        return GatedResidualMixMeanConfig(platform="xla", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[GatedResidualMixMeanConfig, Array]) -> GatedResidualMixMeanConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return GatedResidualMixMeanConfig(platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return GatedResidualMixMeanConfig(platform="tilelang", backend="gpu")
        return GatedResidualMixMeanConfig(platform="xla", backend="any")

    def candidate_cfgs(self, inv: Invocation[GatedResidualMixMeanConfig, Array]) -> list[GatedResidualMixMeanConfig]:
        """Return default candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(self, inv: Invocation[GatedResidualMixMeanConfig, Array]) -> list[GatedResidualMixMeanConfig]:
        """Return GPU candidate configurations."""
        requested = inv.kwargs.get("platform", None)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[GatedResidualMixMeanConfig] = []
        if "tilelang" in platforms:
            candidates.append(GatedResidualMixMeanConfig(platform="tilelang", backend="gpu"))
        if "xla" in platforms:
            candidates.append(GatedResidualMixMeanConfig(platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def candidate_cfgs_tpu(self, inv: Invocation[GatedResidualMixMeanConfig, Array]) -> list[GatedResidualMixMeanConfig]:
        """Return TPU candidate configurations (XLA)."""
        _ = inv
        return [GatedResidualMixMeanConfig(platform="xla", backend="any")]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs

    def create_shard_map_wrapper(
        self,
        up_logits: Float[Array, "... hc_hidden"],
        normed: Float[Array, "... hc_hidden"],
        *,
        hc_count: int = 4,
        platform: PlatformName | None = None,
        cfg: GatedResidualMixMeanConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for row-sharded ``gated_residual_mix_mean``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 2:
            raise ValueError(f"in_specs must have 2 entries for gated_residual_mix_mean, got {len(in_specs)}")

        jax_mesh = mesh_to_jax_mesh(mesh)
        run_cfg = cfg if cfg is not None else GatedResidualMixMeanConfig(platform=platform or "auto")

        def _wrapped(u_local, n_local):
            return self.run(
                u_local,
                n_local,
                hc_count=hc_count,
                platform=platform,
                cfg=run_cfg,
            )

        return (
            shard_map(
                _wrapped,
                mesh=jax_mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=check_vma,
            ),
            (up_logits, normed),
        )


class GatedResidualInjectOperation(Kernel[GatedResidualInjectConfig, Array]):
    """Executor-driven operation wrapper for fused ``gated_residual_inject``."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="gated_residual_inject"``."""
        super().__init__(op_id="gated_residual_inject")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[GatedResidualInjectConfig, Array]) -> bool:
        """Return whether the TileLang GPU kernel supports this invocation."""
        if not gated_residual_tilelang_available():
            return False
        hyper = inv.kwargs.get("hyper_input")
        if hyper is None and len(inv.args) > 0:
            hyper = inv.args[0]
        sublayer = inv.kwargs.get("sublayer_output")
        if sublayer is None and len(inv.args) > 1:
            sublayer = inv.args[1]
        weights = inv.kwargs.get("injection_weights")
        if weights is None and len(inv.args) > 2:
            weights = inv.args[2]
        if hyper is None or sublayer is None or weights is None or getattr(hyper, "ndim", 0) < 1:
            return False
        if int(hyper.size) == 0 or sublayer.ndim != hyper.ndim or weights.ndim != hyper.ndim:
            return False
        hc = int(weights.shape[-1])
        hidden = int(sublayer.shape[-1])
        if not (1 <= hc <= TILELANG_MAX_HC) or hidden <= 0 or int(hyper.shape[-1]) != hc * hidden:
            return False
        if tuple(int(s) for s in hyper.shape[:-1]) != tuple(int(s) for s in sublayer.shape[:-1]) or tuple(
            int(s) for s in hyper.shape[:-1]
        ) != tuple(int(s) for s in weights.shape[:-1]):
            return False
        return all(
            getattr(arr, "dtype", None) is not None and jnp.dtype(arr.dtype) in _TILELANG_SUPPORTED_DTYPES
            for arr in (hyper, sublayer, weights)
        )

    def get_impl(self, cfg: GatedResidualInjectConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        import_module("ejkernel.kernels._xla.gated_residual")
        requested = cfg.platform
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU) and _is_gpu_backend() and gated_residual_tilelang_available()
        )
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.gated_residual")
        platform = detect_platform(self.op_id, requested, prefer_tilelang=has_tilelang_ffi_support())
        if platform == Platform.TILELANG and not tilelang_ok:
            platform = Platform.XLA
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        hyper_input: Float[Array, "... hc_hidden"],
        sublayer_output: Float[Array, "... hidden"],
        injection_weights: Float[Array, "... hc"],
        *,
        platform: PlatformName | None = None,
        cfg: GatedResidualInjectConfig,
        **_,
    ) -> Float[Array, "... hc_hidden"]:
        """Execute ``gated_residual_inject`` on the resolved backend."""
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = GatedResidualInjectConfig(platform=platform, backend=resolved_backend)
        impl = self.get_impl(cfg)
        return impl(hyper_input, sublayer_output, injection_weights)

    def heuristic_cfg(self, inv: Invocation[GatedResidualInjectConfig, Array]) -> GatedResidualInjectConfig:
        """Return portable default configuration (XLA on non-GPU backends)."""
        _ = inv
        return GatedResidualInjectConfig(platform="xla", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[GatedResidualInjectConfig, Array]) -> GatedResidualInjectConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return GatedResidualInjectConfig(platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return GatedResidualInjectConfig(platform="tilelang", backend="gpu")
        return GatedResidualInjectConfig(platform="xla", backend="any")

    def candidate_cfgs(self, inv: Invocation[GatedResidualInjectConfig, Array]) -> list[GatedResidualInjectConfig]:
        """Return default candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(self, inv: Invocation[GatedResidualInjectConfig, Array]) -> list[GatedResidualInjectConfig]:
        """Return GPU candidate configurations."""
        requested = inv.kwargs.get("platform", None)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[GatedResidualInjectConfig] = []
        if "tilelang" in platforms:
            candidates.append(GatedResidualInjectConfig(platform="tilelang", backend="gpu"))
        if "xla" in platforms:
            candidates.append(GatedResidualInjectConfig(platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def candidate_cfgs_tpu(self, inv: Invocation[GatedResidualInjectConfig, Array]) -> list[GatedResidualInjectConfig]:
        """Return TPU candidate configurations (XLA)."""
        _ = inv
        return [GatedResidualInjectConfig(platform="xla", backend="any")]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs

    def create_shard_map_wrapper(
        self,
        hyper_input: Float[Array, "... hc_hidden"],
        sublayer_output: Float[Array, "... hidden"],
        injection_weights: Float[Array, "... hc"],
        *,
        platform: PlatformName | None = None,
        cfg: GatedResidualInjectConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for row-sharded ``gated_residual_inject``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 3:
            raise ValueError(f"in_specs must have 3 entries for gated_residual_inject, got {len(in_specs)}")

        jax_mesh = mesh_to_jax_mesh(mesh)
        run_cfg = cfg if cfg is not None else GatedResidualInjectConfig(platform=platform or "auto")

        def _wrapped(x_local, y_local, w_local):
            return self.run(
                x_local,
                y_local,
                w_local,
                platform=platform,
                cfg=run_cfg,
            )

        return (
            shard_map(
                _wrapped,
                mesh=jax_mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=check_vma,
            ),
            (hyper_input, sublayer_output, injection_weights),
        )


class GatedResidualInjectRmsNormOperation(Kernel[GatedResidualInjectRmsNormConfig, tuple[Array, Array]]):
    """Executor-driven operation wrapper for fused ``gated_residual_inject_rms_norm``."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="gated_residual_inject_rms_norm"``."""
        super().__init__(op_id="gated_residual_inject_rms_norm")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[GatedResidualInjectRmsNormConfig, tuple[Array, Array]]) -> bool:
        """Return whether the TileLang GPU kernel supports this invocation."""
        if not gated_residual_tilelang_available():
            return False
        hyper = inv.kwargs.get("hyper_input")
        if hyper is None and len(inv.args) > 0:
            hyper = inv.args[0]
        sublayer = inv.kwargs.get("sublayer_output")
        if sublayer is None and len(inv.args) > 1:
            sublayer = inv.args[1]
        weights = inv.kwargs.get("injection_weights")
        if weights is None and len(inv.args) > 2:
            weights = inv.args[2]
        norm_weight = inv.kwargs.get("norm_weight")
        if norm_weight is None and len(inv.args) > 3:
            norm_weight = inv.args[3]
        if hyper is None or sublayer is None or weights is None or getattr(hyper, "ndim", 0) < 1:
            return False
        if int(hyper.size) == 0 or sublayer.ndim != hyper.ndim or weights.ndim != hyper.ndim:
            return False
        hc = int(weights.shape[-1])
        hidden = int(sublayer.shape[-1])
        hc_hidden = int(hyper.shape[-1])
        if not (1 <= hc <= TILELANG_MAX_HC) or hidden <= 0 or hc_hidden != hc * hidden:
            return False
        if tuple(int(s) for s in hyper.shape[:-1]) != tuple(int(s) for s in sublayer.shape[:-1]) or tuple(
            int(s) for s in hyper.shape[:-1]
        ) != tuple(int(s) for s in weights.shape[:-1]):
            return False
        if norm_weight is not None and (getattr(norm_weight, "ndim", 0) != 1 or int(norm_weight.shape[0]) != hc_hidden):
            return False
        if not all(
            getattr(arr, "dtype", None) is not None and jnp.dtype(arr.dtype) in _TILELANG_SUPPORTED_DTYPES
            for arr in (hyper, sublayer, weights)
        ):
            return False
        if norm_weight is not None:
            nw_dtype = getattr(norm_weight, "dtype", None)
            if nw_dtype is None or jnp.dtype(nw_dtype) not in _TILELANG_SUPPORTED_DTYPES:
                return False
        comp_dt = inv.kwargs.get("compute_dtype")
        if comp_dt is not None and jnp.dtype(comp_dt) not in _TILELANG_SUPPORTED_DTYPES:
            return False
        out_dt = inv.kwargs.get("output_dtype")
        if out_dt is not None and jnp.dtype(out_dt) not in _TILELANG_SUPPORTED_DTYPES:
            return False
        return True

    def get_impl(self, cfg: GatedResidualInjectRmsNormConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        import_module("ejkernel.kernels._xla.gated_residual")
        requested = cfg.platform
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU) and _is_gpu_backend() and gated_residual_tilelang_available()
        )
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.gated_residual")
        platform = detect_platform(self.op_id, requested, prefer_tilelang=has_tilelang_ffi_support())
        if platform == Platform.TILELANG and not tilelang_ok:
            platform = Platform.XLA
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        hyper_input: Float[Array, "... hc_hidden"],
        sublayer_output: Float[Array, "... hidden"],
        injection_weights: Float[Array, "... hc"],
        norm_weight: Float[Array, "hc_hidden"] | None = None,
        *,
        eps: float = 1e-6,
        scale_offset: float = 1.0,
        fp32_scale: bool = False,
        compute_dtype: DTypeLike | None = None,
        output_dtype: DTypeLike | None = None,
        platform: PlatformName | None = None,
        cfg: GatedResidualInjectRmsNormConfig,
        **_,
    ) -> tuple[Float[Array, "... hc_hidden"], Float[Array, "... hc_hidden"]]:
        """Execute ``gated_residual_inject_rms_norm`` on the resolved backend."""
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = GatedResidualInjectRmsNormConfig(platform=platform, backend=resolved_backend)
        impl = self.get_impl(cfg)
        return impl(
            hyper_input,
            sublayer_output,
            injection_weights,
            norm_weight,
            eps=eps,
            scale_offset=scale_offset,
            fp32_scale=fp32_scale,
            compute_dtype=compute_dtype,
            output_dtype=output_dtype,
        )

    def heuristic_cfg(
        self, inv: Invocation[GatedResidualInjectRmsNormConfig, tuple[Array, Array]]
    ) -> GatedResidualInjectRmsNormConfig:
        """Return portable default configuration (XLA on non-GPU backends)."""
        _ = inv
        return GatedResidualInjectRmsNormConfig(platform="xla", backend="any")

    def heuristic_cfg_gpu(
        self, inv: Invocation[GatedResidualInjectRmsNormConfig, tuple[Array, Array]]
    ) -> GatedResidualInjectRmsNormConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return GatedResidualInjectRmsNormConfig(platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return GatedResidualInjectRmsNormConfig(platform="tilelang", backend="gpu")
        return GatedResidualInjectRmsNormConfig(platform="xla", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[GatedResidualInjectRmsNormConfig, tuple[Array, Array]]
    ) -> list[GatedResidualInjectRmsNormConfig]:
        """Return default candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(
        self, inv: Invocation[GatedResidualInjectRmsNormConfig, tuple[Array, Array]]
    ) -> list[GatedResidualInjectRmsNormConfig]:
        """Return GPU candidate configurations."""
        requested = inv.kwargs.get("platform", None)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[GatedResidualInjectRmsNormConfig] = []
        if "tilelang" in platforms:
            candidates.append(GatedResidualInjectRmsNormConfig(platform="tilelang", backend="gpu"))
        if "xla" in platforms:
            candidates.append(GatedResidualInjectRmsNormConfig(platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def candidate_cfgs_tpu(
        self, inv: Invocation[GatedResidualInjectRmsNormConfig, tuple[Array, Array]]
    ) -> list[GatedResidualInjectRmsNormConfig]:
        """Return TPU candidate configurations (XLA)."""
        _ = inv
        return [GatedResidualInjectRmsNormConfig(platform="xla", backend="any")]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs

    def create_shard_map_wrapper(
        self,
        hyper_input: Float[Array, "... hc_hidden"],
        sublayer_output: Float[Array, "... hidden"],
        injection_weights: Float[Array, "... hc"],
        norm_weight: Float[Array, "hc_hidden"] | None = None,
        *,
        eps: float = 1e-6,
        scale_offset: float = 1.0,
        fp32_scale: bool = False,
        compute_dtype: DTypeLike | None = None,
        output_dtype: DTypeLike | None = None,
        platform: PlatformName | None = None,
        cfg: GatedResidualInjectRmsNormConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | tuple[PartitionSpec | None, PartitionSpec | None] | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for row-sharded ``gated_residual_inject_rms_norm``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        jax_mesh = mesh_to_jax_mesh(mesh)
        run_cfg = cfg if cfg is not None else GatedResidualInjectRmsNormConfig(platform=platform or "auto")
        pair_out_specs = out_specs if isinstance(out_specs, tuple) else (out_specs, out_specs)
        if len(pair_out_specs) != 2:
            raise ValueError(f"out_specs must be a PartitionSpec or 2-tuple, got {out_specs!r}")

        if norm_weight is None:
            if len(in_specs) not in (3, 4):
                raise ValueError(f"in_specs must have 3 or 4 entries when norm_weight is None, got {len(in_specs)}")
            x_spec, y_spec, w_spec = in_specs[:3]

            def _wrapped_no_weight(x_local, y_local, w_local):
                return self.run(
                    x_local,
                    y_local,
                    w_local,
                    None,
                    eps=eps,
                    scale_offset=scale_offset,
                    fp32_scale=fp32_scale,
                    compute_dtype=compute_dtype,
                    output_dtype=output_dtype,
                    platform=platform,
                    cfg=run_cfg,
                )

            return (
                shard_map(
                    _wrapped_no_weight,
                    mesh=jax_mesh,
                    in_specs=(x_spec, y_spec, w_spec),
                    out_specs=pair_out_specs,
                    check_vma=check_vma,
                ),
                (hyper_input, sublayer_output, injection_weights),
            )

        if len(in_specs) != 4:
            raise ValueError(f"in_specs must have 4 entries when norm_weight is provided, got {len(in_specs)}")

        def _wrapped_with_weight(x_local, y_local, w_local, nw_local):
            return self.run(
                x_local,
                y_local,
                w_local,
                nw_local,
                eps=eps,
                scale_offset=scale_offset,
                fp32_scale=fp32_scale,
                compute_dtype=compute_dtype,
                output_dtype=output_dtype,
                platform=platform,
                cfg=run_cfg,
            )

        return (
            shard_map(
                _wrapped_with_weight,
                mesh=jax_mesh,
                in_specs=in_specs,
                out_specs=pair_out_specs,
                check_vma=check_vma,
            ),
            (hyper_input, sublayer_output, injection_weights, norm_weight),
        )


_gated_residual_inject_rms_norm_executor: Executor[GatedResidualInjectRmsNormConfig, tuple[Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=3),
        persistent=PersistentCache("gated_residual_inject_rms_norm", cfg_type=GatedResidualInjectRmsNormConfig),
    )
)


_gated_residual_mix_mean_executor: Executor[GatedResidualMixMeanConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=3),
        persistent=PersistentCache("gated_residual_mix_mean", cfg_type=GatedResidualMixMeanConfig),
    )
)

_gated_residual_inject_executor: Executor[GatedResidualInjectConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=3),
        persistent=PersistentCache("gated_residual_inject", cfg_type=GatedResidualInjectConfig),
    )
)


def gated_residual_mix_mean(
    up_logits: Float[Array, "... hc_hidden"],
    normed: Float[Array, "... hc_hidden"],
    *,
    hc_count: int = 4,
    platform: PlatformName | None = None,
    cfg: GatedResidualMixMeanConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "... hidden"]:
    """Execute fused ``mean_c(sigmoid(up_logits[..., c, :]) * normed[..., c, :])``.

    Auto-routes to the 128-bit TileLang GPU kernel on NVIDIA GPUs (with
    single-launch ``custom_vjp`` backward and dynamic ``N`` cubin reuse) and
    XLA everywhere else.

    Args:
        up_logits: Unactivated elementwise gate logits of shape ``(..., hc_count * hidden)``.
        normed: Grouped-RMSNorm residual streams of shape ``(..., hc_count * hidden)``.
        hc_count: Number of parallel residual streams dividing the last dimension.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`GatedResidualMixMeanConfig` override.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(up_logits, normed)``.
        out_specs: Output partition spec for the collapsed hidden tensor.

    Returns:
        Collapsed sub-layer input of shape ``(..., hidden)``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _gated_residual_mix_mean_executor(
        GatedResidualMixMeanOperation(),
        up_logits,
        normed,
        hc_count=int(hc_count),
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


def gated_residual_inject(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
    *,
    platform: PlatformName | None = None,
    cfg: GatedResidualInjectConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "... hc_hidden"]:
    """Execute fused ``hyper_input + flatten(sublayer_output * injection_weights)``.

    Auto-routes to the 128-bit TileLang GPU kernel on NVIDIA GPUs (with
    single-launch ``custom_vjp`` backward, zero-copy ``d_hyper`` pass-through,
    and dynamic ``N`` cubin reuse) and XLA everywhere else.

    Args:
        hyper_input: Flattened residual streams of shape ``(..., hc * hidden)``.
        sublayer_output: Sub-layer output of shape ``(..., hidden)``.
        injection_weights: Per-stream scalar write gates of shape ``(..., hc)``.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`GatedResidualInjectConfig` override.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(hyper_input, sublayer_output, injection_weights)``.
        out_specs: Output partition spec for the updated residual streams.

    Returns:
        Updated residual streams of shape ``(..., hc * hidden)``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _gated_residual_inject_executor(
        GatedResidualInjectOperation(),
        hyper_input,
        sublayer_output,
        injection_weights,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


def gated_residual_inject_rms_norm(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
    norm_weight: Float[Array, "hc_hidden"] | None = None,
    *,
    eps: float = 1e-6,
    scale_offset: float = 1.0,
    fp32_scale: bool = False,
    compute_dtype: DTypeLike | None = None,
    output_dtype: DTypeLike | None = None,
    platform: PlatformName | None = None,
    cfg: GatedResidualInjectRmsNormConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | tuple[PartitionSpec | None, PartitionSpec | None] | None = None,
) -> tuple[Float[Array, "... hc_hidden"], Float[Array, "... hc_hidden"]]:
    """Execute fused ``inject_streams`` followed by grouped ``RMSNorm``.

    Eliminates the full ``[N, hc * hidden]`` HBM roundtrip between
    ``inject_streams`` and the next sub-layer's ``hc_norm`` in forward,
    rematerialization, and backward passes (including fusing the residual
    ``d_hyper_skip + d_hyper_norm`` addition inside the backward kernel).

    Args:
        hyper_input: Flattened residual streams of shape ``(..., hc * hidden)``.
        sublayer_output: Sub-layer output of shape ``(..., hidden)``.
        injection_weights: Per-stream scalar write gates of shape ``(..., hc)``.
        norm_weight: Optional 1-D scale parameter of shape ``(hc * hidden,)``.
        eps: Epsilon added to the mean square before ``rsqrt``.
        scale_offset: Additive constant applied to ``norm_weight`` (e.g. ``1.0``).
        fp32_scale: Whether to multiply ``(norm_weight + scale_offset) * x_hat``
            in ``float32`` before casting to ``output_dtype``.
        compute_dtype: Rounding dtype for ``x_hat`` and ``norm_weight`` when
            ``fp32_scale=False``. Defaults to updated stream dtype.
        output_dtype: Output dtype override for ``normed``. Defaults to updated
            stream dtype.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`GatedResidualInjectRmsNormConfig` override.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(hyper_input, sublayer_output, injection_weights[, norm_weight])``.
        out_specs: Output partition spec (or 2-tuple of specs) for ``(updated_hyper, normed)``.

    Returns:
        Tuple ``(updated_hyper, normed)`` both of shape ``(..., hc * hidden)``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    norm_comp_dt = None if compute_dtype is None else jnp.dtype(compute_dtype)
    norm_out_dt = None if output_dtype is None else jnp.dtype(output_dtype)
    return _gated_residual_inject_rms_norm_executor(
        GatedResidualInjectRmsNormOperation(),
        hyper_input,
        sublayer_output,
        injection_weights,
        norm_weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        fp32_scale=bool(fp32_scale),
        compute_dtype=norm_comp_dt,
        output_dtype=norm_out_dt,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "TILELANG_MAX_HC",
    "GatedResidualInjectConfig",
    "GatedResidualInjectOperation",
    "GatedResidualInjectRmsNormConfig",
    "GatedResidualInjectRmsNormOperation",
    "GatedResidualMixMeanConfig",
    "GatedResidualMixMeanOperation",
    "gated_residual_inject",
    "gated_residual_inject_rms_norm",
    "gated_residual_mix_mean",
    "gated_residual_tilelang_available",
)
