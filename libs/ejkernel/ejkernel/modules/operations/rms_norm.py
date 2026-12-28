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

"""Public operation wrappers for fused ``rms_norm`` and ``rms_norm_gated``.

Auto-routes to the single-pass Blackwell-optimized TileLang GPU kernels (with
two-stage atomic-free ``custom_vjp`` backward and dynamic ``N`` cubin reuse) on
NVIDIA GPUs when ``tilelang`` + ``jax_tvm_ffi`` are installed, and falls back
cleanly to the portable XLA reference implementations on CPU/TPU or for
unsupported dtypes/shapes.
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

TILELANG_MAX_DIM: int = 16384

_TILELANG_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)

PlatformName = Literal["triton", "pallas", "cuda", "cute", "tilelang", "xla", "auto"]


@dataclass
class RMSNormConfig(BaseOperationConfig):
    """Configuration for :class:`RMSNormOperation`."""

    __hash__ = hash_fn


@dataclass
class RMSNormGatedConfig(BaseOperationConfig):
    """Configuration for :class:`RMSNormGatedOperation`."""

    __hash__ = hash_fn


@functools.lru_cache(maxsize=1)
def rms_norm_tilelang_available() -> bool:
    """Return whether TileLang TVM-FFI support is available for RMSNorm kernels."""
    try:
        return bool(has_tilelang_ffi_support() and find_spec("ejkernel.kernels._tilelang.rms_norm") is not None)
    except Exception:
        return False


def _is_gpu_backend() -> bool:
    """Return whether JAX's active default backend is GPU/CUDA."""
    try:
        return jax.default_backend() in ("gpu", "cuda")
    except Exception:
        return False


class RMSNormOperation(Kernel[RMSNormConfig, Array]):
    """Executor-driven operation wrapper for fused ``rms_norm``."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="rms_norm"``."""
        super().__init__(op_id="rms_norm")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[RMSNormConfig, Array]) -> bool:
        """Return whether the TileLang GPU kernel supports this invocation."""
        if not rms_norm_tilelang_available():
            return False
        x = inv.kwargs.get("x")
        if x is None and len(inv.args) > 0:
            x = inv.args[0]
        if x is None or getattr(x, "ndim", 0) < 1:
            return False
        dim = int(x.shape[-1])
        if not (1 <= dim <= TILELANG_MAX_DIM) or int(x.size) == 0:
            return False
        x_dtype = getattr(x, "dtype", None)
        if x_dtype is None or jnp.dtype(x_dtype) not in _TILELANG_SUPPORTED_DTYPES:
            return False
        weight = inv.kwargs.get("weight")
        if weight is None and len(inv.args) > 1:
            weight = inv.args[1]
        if weight is not None:
            w_dtype = getattr(weight, "dtype", None)
            if w_dtype is None or jnp.dtype(w_dtype) not in _TILELANG_SUPPORTED_DTYPES:
                return False
        comp_dt = inv.kwargs.get("compute_dtype")
        if comp_dt is not None and jnp.dtype(comp_dt) not in _TILELANG_SUPPORTED_DTYPES:
            return False
        out_dt = inv.kwargs.get("output_dtype")
        if out_dt is not None and jnp.dtype(out_dt) not in _TILELANG_SUPPORTED_DTYPES:
            return False
        return True

    def get_impl(self, cfg: RMSNormConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        import_module("ejkernel.kernels._xla.rms_norm")
        requested = cfg.platform
        tilelang_ok = cfg.backend in (Backend.ANY, Backend.GPU) and _is_gpu_backend() and rms_norm_tilelang_available()
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.rms_norm")
        platform = detect_platform(self.op_id, requested, prefer_tilelang=has_tilelang_ffi_support())
        if platform == Platform.TILELANG and not tilelang_ok:
            platform = Platform.XLA
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        x: Float[Array, "... dim"],
        weight: Float[Array, "dim"] | None = None,
        eps: float = 1e-6,
        *,
        scale_offset: float = 0.0,
        group_size: int | None = None,
        fp32_scale: bool = False,
        compute_dtype: DTypeLike | None = None,
        output_dtype: DTypeLike | None = None,
        platform: PlatformName | None = None,
        cfg: RMSNormConfig,
        **_,
    ) -> Float[Array, "... dim"]:
        """Execute ``rms_norm`` on the resolved backend."""
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = RMSNormConfig(platform=platform, backend=resolved_backend)
        impl = self.get_impl(cfg)
        return impl(
            x,
            weight,
            eps=eps,
            scale_offset=scale_offset,
            group_size=group_size,
            fp32_scale=fp32_scale,
            compute_dtype=compute_dtype,
            output_dtype=output_dtype,
        )

    def heuristic_cfg(self, inv: Invocation[RMSNormConfig, Array]) -> RMSNormConfig:
        """Return portable default configuration (XLA on non-GPU backends)."""
        _ = inv
        return RMSNormConfig(platform="xla", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[RMSNormConfig, Array]) -> RMSNormConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return RMSNormConfig(platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return RMSNormConfig(platform="tilelang", backend="gpu")
        return RMSNormConfig(platform="xla", backend="any")

    def candidate_cfgs(self, inv: Invocation[RMSNormConfig, Array]) -> list[RMSNormConfig]:
        """Return default candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(self, inv: Invocation[RMSNormConfig, Array]) -> list[RMSNormConfig]:
        """Return GPU candidate configurations."""
        requested = inv.kwargs.get("platform", None)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[RMSNormConfig] = []
        if "tilelang" in platforms:
            candidates.append(RMSNormConfig(platform="tilelang", backend="gpu"))
        if "xla" in platforms:
            candidates.append(RMSNormConfig(platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def candidate_cfgs_tpu(self, inv: Invocation[RMSNormConfig, Array]) -> list[RMSNormConfig]:
        """Return TPU candidate configurations (XLA)."""
        _ = inv
        return [RMSNormConfig(platform="xla", backend="any")]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs

    def create_shard_map_wrapper(
        self,
        x: Float[Array, "... dim"],
        weight: Float[Array, "dim"] | None = None,
        eps: float = 1e-6,
        *,
        scale_offset: float = 0.0,
        group_size: int | None = None,
        fp32_scale: bool = False,
        compute_dtype: DTypeLike | None = None,
        output_dtype: DTypeLike | None = None,
        platform: PlatformName | None = None,
        cfg: RMSNormConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for row-sharded ``rms_norm`` execution."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        jax_mesh = mesh_to_jax_mesh(mesh)
        run_cfg = cfg if cfg is not None else RMSNormConfig(platform=platform or "auto")

        if weight is None:
            if len(in_specs) not in (1, 2):
                raise ValueError(f"in_specs must have 1 or 2 entries when weight is None, got {len(in_specs)}")
            x_spec = in_specs[0]

            def _wrapped_no_weight(x_local):
                return self.run(
                    x_local,
                    None,
                    eps=eps,
                    scale_offset=scale_offset,
                    group_size=group_size,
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
                    in_specs=(x_spec,),
                    out_specs=out_specs,
                    check_vma=check_vma,
                ),
                (x,),
            )

        if len(in_specs) != 2:
            raise ValueError(f"in_specs must have 2 entries when weight is provided, got {len(in_specs)}")

        def _wrapped_with_weight(x_local, w_local):
            return self.run(
                x_local,
                w_local,
                eps=eps,
                scale_offset=scale_offset,
                group_size=group_size,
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
                out_specs=out_specs,
                check_vma=check_vma,
            ),
            (x, weight),
        )


class RMSNormGatedOperation(Kernel[RMSNormGatedConfig, Array]):
    """Executor-driven operation wrapper for fused grouped ``rms_norm_gated``."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="rms_norm_gated"``."""
        super().__init__(op_id="rms_norm_gated")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[RMSNormGatedConfig, Array]) -> bool:
        """Return whether the TileLang GPU kernel supports this invocation."""
        if not rms_norm_tilelang_available():
            return False
        x = inv.kwargs.get("x")
        if x is None and len(inv.args) > 0:
            x = inv.args[0]
        if x is None or getattr(x, "ndim", 0) < 1:
            return False
        dim = int(x.shape[-1])
        if not (1 <= dim <= TILELANG_MAX_DIM) or int(x.size) == 0:
            return False
        x_dtype = getattr(x, "dtype", None)
        if x_dtype is None or jnp.dtype(x_dtype) not in _TILELANG_SUPPORTED_DTYPES:
            return False
        gate = inv.kwargs.get("gate")
        if gate is None and len(inv.args) > 1:
            gate = inv.args[1]
        if gate is not None:
            g_dtype = getattr(gate, "dtype", None)
            if g_dtype is None or jnp.dtype(g_dtype) not in _TILELANG_SUPPORTED_DTYPES:
                return False
            if tuple(int(s) for s in gate.shape) != tuple(int(s) for s in x.shape):
                return False
        weight = inv.kwargs.get("weight")
        if weight is None and len(inv.args) > 2:
            weight = inv.args[2]
        if weight is None:
            return False
        w_dtype = getattr(weight, "dtype", None)
        if w_dtype is None or jnp.dtype(w_dtype) not in _TILELANG_SUPPORTED_DTYPES:
            return False
        return True

    def get_impl(self, cfg: RMSNormGatedConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        import_module("ejkernel.kernels._xla.rms_norm")
        requested = cfg.platform
        tilelang_ok = cfg.backend in (Backend.ANY, Backend.GPU) and _is_gpu_backend() and rms_norm_tilelang_available()
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.rms_norm")
        platform = detect_platform(self.op_id, requested, prefer_tilelang=has_tilelang_ffi_support())
        if platform == Platform.TILELANG and not tilelang_ok:
            platform = Platform.XLA
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        x: Float[Array, "... dim"],
        gate: Float[Array, "... dim"] | None,
        weight: Float[Array, "dim"],
        eps: float = 1e-6,
        *,
        activation: Literal["silu", "sigmoid"] = "silu",
        n_groups: int = 1,
        norm_before_gate: bool = False,
        rms_norm: bool = True,
        platform: PlatformName | None = None,
        cfg: RMSNormGatedConfig,
        **_,
    ) -> Float[Array, "... dim"]:
        """Execute ``rms_norm_gated`` on the resolved backend."""
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = RMSNormGatedConfig(platform=platform, backend=resolved_backend)
        impl = self.get_impl(cfg)
        return impl(
            x,
            gate,
            weight,
            eps=eps,
            activation=activation,
            n_groups=n_groups,
            norm_before_gate=norm_before_gate,
            rms_norm=rms_norm,
        )

    def heuristic_cfg(self, inv: Invocation[RMSNormGatedConfig, Array]) -> RMSNormGatedConfig:
        """Return portable default configuration (XLA on non-GPU backends)."""
        _ = inv
        return RMSNormGatedConfig(platform="xla", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[RMSNormGatedConfig, Array]) -> RMSNormGatedConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return RMSNormGatedConfig(platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return RMSNormGatedConfig(platform="tilelang", backend="gpu")
        return RMSNormGatedConfig(platform="xla", backend="any")

    def candidate_cfgs(self, inv: Invocation[RMSNormGatedConfig, Array]) -> list[RMSNormGatedConfig]:
        """Return default candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(self, inv: Invocation[RMSNormGatedConfig, Array]) -> list[RMSNormGatedConfig]:
        """Return GPU candidate configurations."""
        requested = inv.kwargs.get("platform", None)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[RMSNormGatedConfig] = []
        if "tilelang" in platforms:
            candidates.append(RMSNormGatedConfig(platform="tilelang", backend="gpu"))
        if "xla" in platforms:
            candidates.append(RMSNormGatedConfig(platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def candidate_cfgs_tpu(self, inv: Invocation[RMSNormGatedConfig, Array]) -> list[RMSNormGatedConfig]:
        """Return TPU candidate configurations (XLA)."""
        _ = inv
        return [RMSNormGatedConfig(platform="xla", backend="any")]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs

    def create_shard_map_wrapper(
        self,
        x: Float[Array, "... dim"],
        gate: Float[Array, "... dim"] | None,
        weight: Float[Array, "dim"],
        eps: float = 1e-6,
        *,
        activation: Literal["silu", "sigmoid"] = "silu",
        n_groups: int = 1,
        norm_before_gate: bool = False,
        rms_norm: bool = True,
        platform: PlatformName | None = None,
        cfg: RMSNormGatedConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for row-sharded ``rms_norm_gated`` execution."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        jax_mesh = mesh_to_jax_mesh(mesh)
        run_cfg = cfg if cfg is not None else RMSNormGatedConfig(platform=platform or "auto")

        if gate is None:
            if len(in_specs) == 2:
                x_spec, w_spec = in_specs
            elif len(in_specs) == 3:
                x_spec, _, w_spec = in_specs
            else:
                raise ValueError(f"in_specs must have 2 or 3 entries when gate is None, got {len(in_specs)}")

            def _wrapped_no_gate(x_local, w_local):
                return self.run(
                    x_local,
                    None,
                    w_local,
                    eps=eps,
                    activation=activation,
                    n_groups=n_groups,
                    norm_before_gate=norm_before_gate,
                    rms_norm=rms_norm,
                    platform=platform,
                    cfg=run_cfg,
                )

            return (
                shard_map(
                    _wrapped_no_gate,
                    mesh=jax_mesh,
                    in_specs=(x_spec, w_spec),
                    out_specs=out_specs,
                    check_vma=check_vma,
                ),
                (x, weight),
            )

        if len(in_specs) != 3:
            raise ValueError(f"in_specs must have 3 entries when gate is provided, got {len(in_specs)}")

        def _wrapped_with_gate(x_local, g_local, w_local):
            return self.run(
                x_local,
                g_local,
                w_local,
                eps=eps,
                activation=activation,
                n_groups=n_groups,
                norm_before_gate=norm_before_gate,
                rms_norm=rms_norm,
                platform=platform,
                cfg=run_cfg,
            )

        return (
            shard_map(
                _wrapped_with_gate,
                mesh=jax_mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=check_vma,
            ),
            (x, gate, weight),
        )


_rms_norm_executor: Executor[RMSNormConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=3),
        persistent=PersistentCache("rms_norm", cfg_type=RMSNormConfig),
    )
)

_rms_norm_gated_executor: Executor[RMSNormGatedConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=3),
        persistent=PersistentCache("rms_norm_gated", cfg_type=RMSNormGatedConfig),
    )
)


def rms_norm(
    x: Float[Array, "... dim"],
    weight: Float[Array, "dim"] | None = None,
    eps: float = 1e-6,
    *,
    scale_offset: float = 0.0,
    group_size: int | None = None,
    fp32_scale: bool = False,
    compute_dtype: DTypeLike | None = None,
    output_dtype: DTypeLike | None = None,
    platform: PlatformName | None = None,
    cfg: RMSNormConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "... dim"]:
    """Execute fused RMS normalization through the eJKernel stack.

    Auto-routes to the TileLang GPU kernel on NVIDIA GPUs (with ``custom_vjp``
    backward and dynamic ``N`` cubin reuse) and XLA everywhere else.

    Args:
        x: Input activations of shape ``(..., D)``.
        weight: Optional 1-D scale parameter of shape ``(D,)``.
        eps: Epsilon added to the mean square before ``rsqrt``.
        scale_offset: Additive constant applied to ``weight`` (e.g. ``1.0``).
        group_size: Optional group width dividing ``D`` for per-group RMSNorm.
        fp32_scale: Whether to multiply ``(weight + scale_offset) * x_hat`` in
            ``float32`` before casting to ``output_dtype``.
        compute_dtype: Rounding dtype for ``x_hat`` and ``weight`` when
            ``fp32_scale=False``. Defaults to ``x.dtype``.
        output_dtype: Output dtype override. Defaults to ``x.dtype``.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`RMSNormConfig` override.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(x,)`` or ``(x, weight)``.
        out_specs: Output partition spec for the normalized tensor.

    Returns:
        Normalized tensor of shape ``x.shape``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    norm_comp_dt = None if compute_dtype is None else jnp.dtype(compute_dtype)
    norm_out_dt = None if output_dtype is None else jnp.dtype(output_dtype)
    return _rms_norm_executor(
        RMSNormOperation(),
        x,
        weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        group_size=group_size,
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


def rms_norm_gated(
    x: Float[Array, "... dim"],
    gate: Float[Array, "... dim"] | None,
    weight: Float[Array, "dim"],
    eps: float = 1e-6,
    *,
    activation: Literal["silu", "sigmoid"] = "silu",
    n_groups: int = 1,
    norm_before_gate: bool = False,
    rms_norm: bool = True,
    platform: PlatformName | None = None,
    cfg: RMSNormGatedConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "... dim"]:
    """Execute fused grouped gated RMSNorm / LayerNorm through the eJKernel stack.

    Auto-routes to the TileLang GPU kernel on NVIDIA GPUs (with ``custom_vjp``
    backward and dynamic ``N`` cubin reuse) and XLA everywhere else.

    Args:
        x: Input activations of shape ``(..., D)``.
        gate: Optional gate activations of shape ``(..., D)``.
        weight: 1-D scale parameter of shape ``(D,)``.
        eps: Epsilon added to the mean square / variance before ``rsqrt``.
        activation: Gate activation function (``"silu"`` or ``"sigmoid"``).
        n_groups: Number of equal-sized normalization groups dividing ``D``.
        norm_before_gate: If ``True``, normalize ``x`` before multiplying by
            ``act(gate)``; if ``False``, gate ``x`` before normalizing.
        rms_norm: If ``True``, compute RMSNorm; if ``False``, subtract per-group
            mean (LayerNorm).
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`RMSNormGatedConfig` override.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(x, weight)`` or ``(x, gate, weight)``.
        out_specs: Output partition spec for the normalized tensor.

    Returns:
        Normalized tensor of shape ``x.shape`` and dtype ``x.dtype``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _rms_norm_gated_executor(
        RMSNormGatedOperation(),
        x,
        gate,
        weight,
        eps=float(eps),
        activation=activation,
        n_groups=int(n_groups),
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "TILELANG_MAX_DIM",
    "RMSNormConfig",
    "RMSNormGatedConfig",
    "RMSNormGatedOperation",
    "RMSNormOperation",
    "rms_norm",
    "rms_norm_gated",
    "rms_norm_tilelang_available",
)
