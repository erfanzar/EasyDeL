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

"""Public operation wrappers and eligibility checks for the MoE row-gather kernels.

Provides :class:`~ejkernel.ops.Kernel` classes and functional entry points for
``moe_row_gather``, ``moe_row_gather_sum``, ``moe_row_gather_quantized``, and
``moe_row_gather_sum_packed`` (Pallas TPU, TileLang NVIDIA GPU for
``moe_row_gather`` and ``moe_row_gather_sum``, with mandatory XLA fallback),
alongside the four ``*_unsupported_reason`` eligibility helpers.
"""

from __future__ import annotations

import functools
import os
from importlib import import_module
from typing import Literal

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.kernels._pallas.tpu.moe_row_gather import (
    packed_row_gather_sum_unsupported_reason,
    quantized_row_gather_unsupported_reason,
)
from ejkernel.kernels._pallas.tpu.moe_row_gather import (
    row_gather_sum_unsupported_reason as _tpu_row_gather_sum_unsupported_reason,
)
from ejkernel.kernels._pallas.tpu.moe_row_gather import (
    row_gather_unsupported_reason as _tpu_row_gather_unsupported_reason,
)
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
from .configs import MoeRowGatherConfig

_CFG_FIELDS = frozenset(getattr(MoeRowGatherConfig, "__dataclass_fields__", ()))
_TILELANG_OPS = frozenset({"moe_row_gather", "moe_row_gather_sum"})
_CUTE_OPS = frozenset({"moe_row_scatter"})
_GPU_FLOAT_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_GPU_GATHER_OUT_DTYPES = frozenset(
    {jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32), jnp.dtype(jnp.int8)}
)


@functools.lru_cache(maxsize=1)
def _tilelang_ffi_available() -> bool:
    """Return whether TileLang TVM-FFI support is installed without initializing JAX backends."""
    try:
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _cute_ffi_available() -> bool:
    """Return whether CUTLASS CuTe TVM-FFI support is installed without initializing JAX backends."""
    try:
        from ejkernel.callib._cute_ffi import has_cute_ffi_support

        return bool(has_cute_ffi_support())
    except Exception:
        return False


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


def _gpu_environment_unsupported_reason() -> str | None:
    """Return why the current GPU runtime cannot run TileLang MoE row gathers, or ``None``."""
    backend = jax.default_backend()
    if backend not in ("gpu", "cuda"):
        return f"backend is {backend}, not gpu"
    if not _tilelang_ffi_available():
        return "TileLang TVM-FFI support is unavailable"
    if not _is_nvidia_gpu():
        return "GPU device is not NVIDIA"
    return None


def _gpu_row_gather_unsupported_reason(
    x, indices, scale=None, dot_with=None, out_dtype=None, *, skip_negative: bool = False
) -> str | None:
    """Eligibility check for the TileLang GPU ``moe_row_gather`` kernel."""
    _ = skip_negative
    env_reason = _gpu_environment_unsupported_reason()
    if env_reason is not None:
        return env_reason
    if len(x.shape) != 2:
        return f"rank-{len(x.shape)} source (needs [rows, hidden])"
    src_rows, hidden = int(x.shape[0]), int(x.shape[1])
    if src_rows <= 0 or hidden <= 0:
        return f"source shape {(src_rows, hidden)} must have positive dimensions"
    if jnp.dtype(x.dtype) not in _GPU_FLOAT_DTYPES:
        return f"dtype {jnp.dtype(x.dtype).name} (needs float16/bfloat16/float32)"
    if len(indices.shape) != 1:
        return f"indices must be 1-D, got shape {tuple(indices.shape)}"
    rows = int(indices.shape[0])
    if scale is not None:
        if tuple(int(d) for d in scale.shape) != (rows,):
            return f"scale shape {tuple(scale.shape)} != ({rows},)"
        if jnp.dtype(scale.dtype) not in _GPU_FLOAT_DTYPES:
            return f"scale dtype {jnp.dtype(scale.dtype).name} (needs float16/bfloat16/float32)"
    if dot_with is not None:
        expected = (rows, *tuple(int(d) for d in x.shape[1:]))
        if tuple(int(d) for d in dot_with.shape) != expected:
            return f"dot_with shape {tuple(dot_with.shape)} != {expected}"
        if jnp.dtype(dot_with.dtype) not in _GPU_FLOAT_DTYPES:
            return f"dot_with dtype {jnp.dtype(dot_with.dtype).name} (needs float16/bfloat16/float32)"
    if out_dtype is not None and jnp.dtype(out_dtype) not in _GPU_GATHER_OUT_DTYPES:
        return f"out_dtype {jnp.dtype(out_dtype).name} (needs float16/bfloat16/float32/int8)"
    return None


def _gpu_row_gather_sum_unsupported_reason(
    y, indices, weights, out_dtype=None, *, skip_negative: bool = False
) -> str | None:
    """Eligibility check for the TileLang GPU ``moe_row_gather_sum`` kernel."""
    _ = skip_negative
    env_reason = _gpu_environment_unsupported_reason()
    if env_reason is not None:
        return env_reason
    if len(y.shape) != 2:
        return f"rank-{len(y.shape)} source (needs [rows, hidden])"
    src_rows, hidden = int(y.shape[0]), int(y.shape[1])
    if src_rows <= 0 or hidden <= 0:
        return f"source shape {(src_rows, hidden)} must have positive dimensions"
    if jnp.dtype(y.dtype) not in _GPU_FLOAT_DTYPES:
        return f"dtype {jnp.dtype(y.dtype).name} (needs float16/bfloat16/float32)"
    if len(indices.shape) != 2 or tuple(int(d) for d in weights.shape) != tuple(int(d) for d in indices.shape):
        return f"indices {tuple(indices.shape)} and weights {tuple(weights.shape)} must both be [tokens, k]"
    k = int(indices.shape[1])
    if k <= 0:
        return f"k must be positive, got {k}"
    if jnp.dtype(weights.dtype) not in _GPU_FLOAT_DTYPES:
        return f"weights dtype {jnp.dtype(weights.dtype).name} (needs float16/bfloat16/float32)"
    if out_dtype is not None and jnp.dtype(out_dtype) not in _GPU_FLOAT_DTYPES:
        return f"out_dtype {jnp.dtype(out_dtype).name} (needs float16/bfloat16/float32)"
    return None


def row_gather_unsupported_reason(
    x, indices, scale=None, dot_with=None, out_dtype=None, *, skip_negative: bool = False
) -> str | None:
    """Why ``moe_row_gather`` would use the XLA fallback for these arguments (``None``: accelerator kernel runs).

    Dispatches to the TPU Pallas eligibility check on TPU and the TileLang
    NVIDIA GPU eligibility check on GPU. Only ``.shape`` / ``.dtype`` are read,
    so ``jax.ShapeDtypeStruct`` arguments work.
    """
    backend = jax.default_backend()
    if backend == "tpu":
        return _tpu_row_gather_unsupported_reason(x, indices, scale, dot_with, skip_negative=skip_negative)
    if backend in ("gpu", "cuda"):
        return _gpu_row_gather_unsupported_reason(x, indices, scale, dot_with, out_dtype, skip_negative=skip_negative)
    return f"backend is {backend}, neither tpu nor gpu"


def row_gather_sum_unsupported_reason(y, indices, weights, out_dtype=None, *, skip_negative: bool = False) -> str | None:
    """Why ``moe_row_gather_sum`` would use the XLA fallback for these arguments (``None``: accelerator kernel runs).

    Dispatches to the TPU Pallas eligibility check on TPU and the TileLang
    NVIDIA GPU eligibility check on GPU. Only ``.shape`` / ``.dtype`` are read,
    so ``jax.ShapeDtypeStruct`` arguments work.
    """
    backend = jax.default_backend()
    if backend == "tpu":
        return _tpu_row_gather_sum_unsupported_reason(y, indices, weights, out_dtype, skip_negative=skip_negative)
    if backend in ("gpu", "cuda"):
        return _gpu_row_gather_sum_unsupported_reason(y, indices, weights, out_dtype, skip_negative=skip_negative)
    return f"backend is {backend}, neither tpu nor gpu"


def row_scatter_unsupported_reason(
    x,
    dst_indices,
    num_out_rows: int,
    scale=None,
    dot_with=None,
    out_dtype=None,
    *,
    skip_negative: bool = False,
    valid_out_mask=None,
) -> str | None:
    """Why ``moe_row_scatter`` would use the XLA fallback for these arguments (``None``: CuTe SM100 kernel runs).

    Only ``.shape`` / ``.dtype`` are read, so ``jax.ShapeDtypeStruct`` arguments work.
    """
    backend = jax.default_backend()
    if backend not in ("gpu", "cuda"):
        return f"backend is {backend}, not gpu"
    if not _cute_ffi_available():
        return "CUTLASS CuTe TVM-FFI support is unavailable"
    if not _is_nvidia_gpu():
        return "GPU device is not NVIDIA"
    try:
        from ejkernel.kernels._cute.moe_row_scatter import moe_row_scatter_cute_unsupported_reason
    except Exception as exc:
        return f"CuTe moe_row_scatter unavailable: {exc}"
    return moe_row_scatter_cute_unsupported_reason(
        x,
        dst_indices,
        num_out_rows,
        scale,
        dot_with,
        out_dtype,
        skip_negative=skip_negative,
        valid_out_mask=valid_out_mask,
    )


def _normalize_cfg(cfg: MoeRowGatherConfig | dict | None) -> MoeRowGatherConfig:
    if cfg is None:
        return MoeRowGatherConfig()
    if isinstance(cfg, dict):
        return MoeRowGatherConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


def _resolve_impl(op_id: str, cfg: MoeRowGatherConfig, platform: str | None):
    cfg = _normalize_cfg(cfg)
    if platform is not None:
        resolved_backend = (
            Backend.ANY if platform == "xla" else (Backend.GPU if platform in ("tilelang", "cute") else cfg.backend)
        )
        cfg = MoeRowGatherConfig(
            platform=platform,
            backend=resolved_backend,
        )
    requested = cfg.platform
    tilelang_ok = (
        op_id in _TILELANG_OPS
        and cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu")
        and _tilelang_ffi_available()
        and jax.default_backend() in ("gpu", "cuda")
        and _is_nvidia_gpu()
    )
    cute_ok = (
        op_id in _CUTE_OPS
        and cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu")
        and _cute_ffi_available()
        and jax.default_backend() in ("gpu", "cuda")
        and _is_nvidia_gpu()
    )
    if op_id in _TILELANG_OPS and requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
        import_module("ejkernel.kernels._tilelang.moe_row_gather")
    if op_id in _CUTE_OPS and requested in ("auto", None, "cute", Platform.CUTE) and cute_ok:
        import_module("ejkernel.kernels._cute.moe_row_scatter")
    resolved_platform = detect_platform(op_id, requested)
    if resolved_platform == Platform.TILELANG and requested in ("auto", None) and not tilelang_ok:
        resolved_platform = Platform.XLA
    if resolved_platform == Platform.CUTE and requested in ("auto", None) and not cute_ok:
        resolved_platform = Platform.XLA
    resolved_backend = (
        Backend.ANY
        if resolved_platform == Platform.XLA
        else (Backend.GPU if resolved_platform in (Platform.TILELANG, Platform.CUTE) else cfg.backend)
    )
    return kernel_registry.get(op_id, platform=resolved_platform, backend=resolved_backend)


class MoeRowGather(Kernel[MoeRowGatherConfig, tuple[Array, Array | None]]):
    """Per-row MoE dispatch gather with optional scaling and dot product (Pallas TPU, TileLang GPU, XLA)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="moe_row_gather"``."""
        super().__init__(op_id="moe_row_gather")

    def get_impl(self, cfg: MoeRowGatherConfig):
        """Resolve the registry implementation for ``cfg``."""
        return _resolve_impl(self.op_id, cfg, None)

    def run(
        self,
        x: Float[Array, "src_rows hidden"],
        indices: Int[Array, "rows"],
        scale: Float[Array, "rows"] | None = None,
        dot_with: Float[Array, "rows hidden"] | None = None,
        out_dtype: jax.typing.DTypeLike | None = None,
        valid_rows: Int[Array, ""] | None = None,
        skip_negative: bool = False,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig,
    ) -> tuple[Float[Array, "rows hidden"], Float[Array, "rows"] | None]:
        """Execute ``moe_row_gather`` on the selected backend."""
        impl = _resolve_impl(self.op_id, cfg, platform)
        return impl(x, indices, scale, dot_with, out_dtype, valid_rows, skip_negative)

    def heuristic_cfg(self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array | None]]) -> MoeRowGatherConfig:
        """Return default heuristic configuration."""
        return MoeRowGatherConfig(platform="auto", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array | None]]) -> MoeRowGatherConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return MoeRowGatherConfig(platform="xla", backend="any")
        x = inv.kwargs.get("x", inv.args[0] if len(inv.args) > 0 else None)
        indices = inv.kwargs.get("indices", inv.args[1] if len(inv.args) > 1 else None)
        scale = inv.kwargs.get("scale", inv.args[2] if len(inv.args) > 2 else None)
        dot_with = inv.kwargs.get("dot_with", inv.args[3] if len(inv.args) > 3 else None)
        out_dtype = inv.kwargs.get("out_dtype", inv.args[4] if len(inv.args) > 4 else None)
        skip_negative = inv.kwargs.get("skip_negative", inv.args[6] if len(inv.args) > 6 else False)
        if requested == "tilelang" or (
            requested in (None, "auto")
            and x is not None
            and indices is not None
            and _gpu_row_gather_unsupported_reason(
                x, indices, scale, dot_with, out_dtype, skip_negative=bool(skip_negative)
            )
            is None
        ):
            return MoeRowGatherConfig(platform="tilelang", backend="gpu")
        return MoeRowGatherConfig(platform="xla", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array | None]]
    ) -> list[MoeRowGatherConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(
        self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array | None]]
    ) -> list[MoeRowGatherConfig]:
        """Return GPU candidate configurations (TileLang + XLA when compatible)."""
        primary = self.heuristic_cfg_gpu(inv)
        if primary.platform == "tilelang":
            return [primary, MoeRowGatherConfig(platform="xla", backend="any")]
        return [primary]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu

    def create_shard_map_wrapper(
        self,
        x: Float[Array, "src_rows hidden"],
        indices: Int[Array, "rows"],
        scale: Float[Array, "rows"] | None = None,
        dot_with: Float[Array, "rows hidden"] | None = None,
        out_dtype: jax.typing.DTypeLike | None = None,
        valid_rows: Int[Array, ""] | None = None,
        skip_negative: bool = False,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec | None] | PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for ``moe_row_gather``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        arrays = (x, indices, scale, dot_with, valid_rows)
        present = tuple(i for i, arr in enumerate(arrays) if arr is not None)
        if len(in_specs) == 5:
            mapped_in_specs = tuple(in_specs[i] for i in present)
        elif len(in_specs) == 4 and valid_rows is None:
            mapped_in_specs = tuple(in_specs[i] for i in present)
        elif len(in_specs) == len(present):
            mapped_in_specs = tuple(in_specs)
        else:
            raise ValueError(f"in_specs must have 4, 5, or {len(present)} entries, got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(*local):
            full: list[Array | None] = [None] * 5
            for i, arr in zip(present, local, strict=True):
                full[i] = arr
            return self.run(
                full[0],  # type: ignore[arg-type]
                full[1],  # type: ignore[arg-type]
                full[2],
                full[3],
                out_dtype,
                full[4],
                skip_negative,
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


class MoeRowGatherSum(Kernel[MoeRowGatherConfig, Array]):
    """Weighted gather-and-reduce MoE token combine (Pallas TPU, TileLang GPU, XLA)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="moe_row_gather_sum"``."""
        super().__init__(op_id="moe_row_gather_sum")

    def get_impl(self, cfg: MoeRowGatherConfig):
        """Resolve the registry implementation for ``cfg``."""
        return _resolve_impl(self.op_id, cfg, None)

    def run(
        self,
        y: Float[Array, "src_rows hidden"],
        indices: Int[Array, "tokens k"],
        weights: Float[Array, "tokens k"],
        out_dtype: jax.typing.DTypeLike | None = None,
        skip_negative: bool = False,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig,
    ) -> Float[Array, "tokens hidden"]:
        """Execute ``moe_row_gather_sum`` on the selected backend."""
        impl = _resolve_impl(self.op_id, cfg, platform)
        return impl(y, indices, weights, out_dtype, skip_negative)

    def heuristic_cfg(self, inv: Invocation[MoeRowGatherConfig, Array]) -> MoeRowGatherConfig:
        """Return default heuristic configuration."""
        return MoeRowGatherConfig(platform="auto", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[MoeRowGatherConfig, Array]) -> MoeRowGatherConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return MoeRowGatherConfig(platform="xla", backend="any")
        y = inv.kwargs.get("y", inv.args[0] if len(inv.args) > 0 else None)
        indices = inv.kwargs.get("indices", inv.args[1] if len(inv.args) > 1 else None)
        weights = inv.kwargs.get("weights", inv.args[2] if len(inv.args) > 2 else None)
        out_dtype = inv.kwargs.get("out_dtype", inv.args[3] if len(inv.args) > 3 else None)
        skip_negative = inv.kwargs.get("skip_negative", inv.args[4] if len(inv.args) > 4 else False)
        if requested == "tilelang" or (
            requested in (None, "auto")
            and y is not None
            and indices is not None
            and weights is not None
            and _gpu_row_gather_sum_unsupported_reason(y, indices, weights, out_dtype, skip_negative=bool(skip_negative))
            is None
        ):
            return MoeRowGatherConfig(platform="tilelang", backend="gpu")
        return MoeRowGatherConfig(platform="xla", backend="any")

    def candidate_cfgs(self, inv: Invocation[MoeRowGatherConfig, Array]) -> list[MoeRowGatherConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(self, inv: Invocation[MoeRowGatherConfig, Array]) -> list[MoeRowGatherConfig]:
        """Return GPU candidate configurations (TileLang + XLA when compatible)."""
        primary = self.heuristic_cfg_gpu(inv)
        if primary.platform == "tilelang":
            return [primary, MoeRowGatherConfig(platform="xla", backend="any")]
        return [primary]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu

    def create_shard_map_wrapper(
        self,
        y: Float[Array, "src_rows hidden"],
        indices: Int[Array, "tokens k"],
        weights: Float[Array, "tokens k"],
        out_dtype: jax.typing.DTypeLike | None = None,
        skip_negative: bool = False,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for ``moe_row_gather_sum``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 3:
            raise ValueError(f"in_specs must have 3 entries for (y, indices, weights), got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(y_l, idx_l, w_l):
            return self.run(
                y_l,
                idx_l,
                w_l,
                out_dtype,
                skip_negative,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, (y, indices, weights)


class MoeRowGatherQuantized(Kernel[MoeRowGatherConfig, tuple[Array, Array]]):
    """Per-row gather of int8 codes together with fp32 row scales (Pallas TPU + XLA)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="moe_row_gather_quantized"``."""
        super().__init__(op_id="moe_row_gather_quantized")

    def get_impl(self, cfg: MoeRowGatherConfig):
        """Resolve the registry implementation for ``cfg``."""
        return _resolve_impl(self.op_id, cfg, None)

    def run(
        self,
        codes: Int[Array, "src_rows hidden"],
        scale: Float[Array, "src_rows"],
        indices: Int[Array, "rows"],
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig,
    ) -> tuple[Int[Array, "rows hidden"], Float[Array, "rows"]]:
        """Execute ``moe_row_gather_quantized`` on the selected backend."""
        impl = _resolve_impl(self.op_id, cfg, platform)
        return impl(codes, scale, indices)

    def heuristic_cfg(self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array]]) -> MoeRowGatherConfig:
        """Return default heuristic configuration."""
        return MoeRowGatherConfig(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array]]) -> list[MoeRowGatherConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        codes: Int[Array, "src_rows hidden"],
        scale: Float[Array, "src_rows"],
        indices: Int[Array, "rows"],
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec] | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for ``moe_row_gather_quantized``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 3:
            raise ValueError(f"in_specs must have 3 entries for (codes, scale, indices), got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(c_l, s_l, idx_l):
            return self.run(c_l, s_l, idx_l, platform=platform, cfg=run_cfg)

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, (codes, scale, indices)


class MoeRowGatherSumPacked(Kernel[MoeRowGatherConfig, Array]):
    """Weighted gather-sum over paired-packed int32 bfloat16 rows (Pallas TPU + XLA)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="moe_row_gather_sum_packed"``."""
        super().__init__(op_id="moe_row_gather_sum_packed")

    def get_impl(self, cfg: MoeRowGatherConfig):
        """Resolve the registry implementation for ``cfg``."""
        return _resolve_impl(self.op_id, cfg, None)

    def run(
        self,
        packed: Int[Array, "packed_rows lanes"],
        indices: Int[Array, "tokens k"],
        weights: Float[Array, "tokens k"],
        hidden: int,
        pair_width: int,
        out_dtype: jax.typing.DTypeLike | None = None,
        skip_negative: bool = False,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig,
    ) -> Float[Array, "tokens hidden"]:
        """Execute ``moe_row_gather_sum_packed`` on the selected backend."""
        impl = _resolve_impl(self.op_id, cfg, platform)
        return impl(packed, indices, weights, hidden, pair_width, out_dtype, skip_negative)

    def heuristic_cfg(self, inv: Invocation[MoeRowGatherConfig, Array]) -> MoeRowGatherConfig:
        """Return default heuristic configuration."""
        return MoeRowGatherConfig(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation[MoeRowGatherConfig, Array]) -> list[MoeRowGatherConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        packed: Int[Array, "packed_rows lanes"],
        indices: Int[Array, "tokens k"],
        weights: Float[Array, "tokens k"],
        hidden: int,
        pair_width: int,
        out_dtype: jax.typing.DTypeLike | None = None,
        skip_negative: bool = False,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for ``moe_row_gather_sum_packed``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 3:
            raise ValueError(f"in_specs must have 3 entries for (packed, indices, weights), got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(p_l, idx_l, w_l):
            return self.run(
                p_l,
                idx_l,
                w_l,
                hidden,
                pair_width,
                out_dtype,
                skip_negative,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, (packed, indices, weights)


class MoeRowScatter(Kernel[MoeRowGatherConfig, tuple[Array, Array | None]]):
    """Token-stationary MoE scatter with optional scaling, fused dot product, and padding zeroing (CuTe SM100, XLA)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="moe_row_scatter"``."""
        super().__init__(op_id="moe_row_scatter")

    def get_impl(self, cfg: MoeRowGatherConfig):
        """Resolve the registry implementation for ``cfg``."""
        return _resolve_impl(self.op_id, cfg, None)

    def run(
        self,
        x: Float[Array, "tokens hidden"],
        dst_indices: Int[Array, "tokens k"],
        num_out_rows: int,
        scale: Float[Array, "tokens k"] | None = None,
        dot_with: Float[Array, "out_rows hidden"] | None = None,
        out_dtype: jax.typing.DTypeLike | None = None,
        skip_negative: bool = False,
        valid_out_mask: Bool[Array, "out_rows"] | None = None,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig,
    ) -> tuple[Float[Array, "out_rows hidden"], Float[Array, "tokens k"] | None]:
        """Execute ``moe_row_scatter`` on the selected backend."""
        impl = _resolve_impl(self.op_id, cfg, platform)
        return impl(x, dst_indices, num_out_rows, scale, dot_with, out_dtype, skip_negative, valid_out_mask)

    def heuristic_cfg(self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array | None]]) -> MoeRowGatherConfig:
        """Return default heuristic configuration."""
        return MoeRowGatherConfig(platform="auto", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array | None]]) -> MoeRowGatherConfig:
        """Return GPU heuristic configuration (CuTe SM100 when eligible, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return MoeRowGatherConfig(platform="xla", backend="any")
        x = inv.kwargs.get("x", inv.args[0] if len(inv.args) > 0 else None)
        dst_indices = inv.kwargs.get("dst_indices", inv.args[1] if len(inv.args) > 1 else None)
        num_out_rows = inv.kwargs.get("num_out_rows", inv.args[2] if len(inv.args) > 2 else None)
        scale = inv.kwargs.get("scale", inv.args[3] if len(inv.args) > 3 else None)
        dot_with = inv.kwargs.get("dot_with", inv.args[4] if len(inv.args) > 4 else None)
        out_dtype = inv.kwargs.get("out_dtype", inv.args[5] if len(inv.args) > 5 else None)
        skip_negative = inv.kwargs.get("skip_negative", inv.args[6] if len(inv.args) > 6 else False)
        valid_out_mask = inv.kwargs.get("valid_out_mask", inv.args[7] if len(inv.args) > 7 else None)
        if requested == "cute" or (
            requested in (None, "auto")
            and x is not None
            and dst_indices is not None
            and num_out_rows is not None
            and row_scatter_unsupported_reason(
                x,
                dst_indices,
                int(num_out_rows),
                scale,
                dot_with,
                out_dtype,
                skip_negative=bool(skip_negative),
                valid_out_mask=valid_out_mask,
            )
            is None
        ):
            return MoeRowGatherConfig(platform="cute", backend="gpu")
        return MoeRowGatherConfig(platform="xla", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array | None]]
    ) -> list[MoeRowGatherConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(
        self, inv: Invocation[MoeRowGatherConfig, tuple[Array, Array | None]]
    ) -> list[MoeRowGatherConfig]:
        """Return GPU candidate configurations (CuTe + XLA when compatible)."""
        primary = self.heuristic_cfg_gpu(inv)
        if primary.platform == "cute":
            return [primary, MoeRowGatherConfig(platform="xla", backend="any")]
        return [primary]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu

    def create_shard_map_wrapper(
        self,
        x: Float[Array, "tokens hidden"],
        dst_indices: Int[Array, "tokens k"],
        num_out_rows: int,
        scale: Float[Array, "tokens k"] | None = None,
        dot_with: Float[Array, "out_rows hidden"] | None = None,
        out_dtype: jax.typing.DTypeLike | None = None,
        skip_negative: bool = False,
        valid_out_mask: Bool[Array, "out_rows"] | None = None,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRowGatherConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec | None] | PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for ``moe_row_scatter``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        arrays = (x, dst_indices, scale, dot_with, valid_out_mask)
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
                int(num_out_rows),
                full[2],
                full[3],
                out_dtype,
                skip_negative,
                full[4],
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


_moe_row_gather_executor: Executor[MoeRowGatherConfig, tuple[Array, Array | None]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("moe-row-gather", cfg_type=MoeRowGatherConfig),
    )
)

_moe_row_gather_sum_executor: Executor[MoeRowGatherConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("moe-row-gather-sum", cfg_type=MoeRowGatherConfig),
    )
)

_moe_row_gather_quantized_executor: Executor[MoeRowGatherConfig, tuple[Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("moe-row-gather-quantized", cfg_type=MoeRowGatherConfig),
    )
)

_moe_row_gather_sum_packed_executor: Executor[MoeRowGatherConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("moe-row-gather-sum-packed", cfg_type=MoeRowGatherConfig),
    )
)

_moe_row_scatter_executor: Executor[MoeRowGatherConfig, tuple[Array, Array | None]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("moe-row-scatter", cfg_type=MoeRowGatherConfig),
    )
)


def moe_row_gather(
    x: Float[Array, "src_rows hidden"],
    indices: Int[Array, "rows"],
    scale: Float[Array, "rows"] | None = None,
    dot_with: Float[Array, "rows hidden"] | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    valid_rows: Int[Array, ""] | None = None,
    skip_negative: bool = False,
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: MoeRowGatherConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec | None] | PartitionSpec | None = None,
) -> tuple[Float[Array, "rows hidden"], Float[Array, "rows"] | None]:
    """Gather rows ``out[i] = scale[i] * x[indices[i]]`` and optional dot product ``<x[indices[i]], dot_with[i]>``.

    Args:
        x: Source rows ``[src_rows, hidden]``.
        indices: Row indices ``[rows]`` (negative entries zeroed without reading when ``skip_negative=True``).
        scale: Optional fp32 per-row scale ``[rows]``.
        dot_with: Optional rows ``[rows, hidden]`` for fused dot product.
        out_dtype: Optional output dtype override.
        valid_rows: Optional scalar int32 prefix bound. When provided, only source rows ``[0, valid_rows)`` are
            read and output rows at or past ``valid_rows`` are left unspecified.
        skip_negative: When ``True``, negative indices produce exact zero rows (and exact ``0.0`` dot) with zero
            source-row reads.
        platform: Optional platform override (``"pallas"``, ``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`MoeRowGatherConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for the input arrays.
        out_specs: Partition specs for the outputs.

    Returns:
        Tuple ``(out, dot)`` where ``dot`` is ``None`` unless ``dot_with`` is given.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _moe_row_gather_executor(
        MoeRowGather(),
        x,
        indices,
        scale,
        dot_with,
        out_dtype,
        valid_rows,
        skip_negative,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


def moe_row_gather_sum(
    y: Float[Array, "src_rows hidden"],
    indices: Int[Array, "tokens k"],
    weights: Float[Array, "tokens k"],
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: MoeRowGatherConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "tokens hidden"]:
    """Gather and combine ``out[t] = sum_j weights[t, j] * y[indices[t, j]]`` in fp32.

    Args:
        y: Source rows ``[src_rows, hidden]``.
        indices: Row indices ``[tokens, k]`` (negative entries skipped when ``skip_negative=True``).
        weights: Combine weights ``[tokens, k]``.
        out_dtype: Optional output dtype override (defaults to ``y.dtype``).
        skip_negative: When ``True``, negative indices contribute exact zero without reading rows.
        platform: Optional platform override (``"pallas"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`MoeRowGatherConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(y, indices, weights)``.
        out_specs: Output partition spec.

    Returns:
        Combined rows ``[tokens, hidden]`` in ``out_dtype``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _moe_row_gather_sum_executor(
        MoeRowGatherSum(),
        y,
        indices,
        weights,
        out_dtype,
        skip_negative,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


def moe_row_gather_quantized(
    codes: Int[Array, "src_rows hidden"],
    scale: Float[Array, "src_rows"],
    indices: Int[Array, "rows"],
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: MoeRowGatherConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec] | None = None,
) -> tuple[Int[Array, "rows hidden"], Float[Array, "rows"]]:
    """Gather quantized int8 code rows together with their fp32 row scales.

    Args:
        codes: Int8 code rows ``[src_rows, hidden]``.
        scale: Fp32 row scales ``[src_rows]``.
        indices: Row indices ``[rows]``.
        platform: Optional platform override (``"pallas"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`MoeRowGatherConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(codes, scale, indices)``.
        out_specs: Partition specs for ``(gathered_codes, gathered_scale)``.

    Returns:
        Tuple ``(codes[indices], scale[indices])``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _moe_row_gather_quantized_executor(
        MoeRowGatherQuantized(),
        codes,
        scale,
        indices,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


def moe_row_gather_sum_packed(
    packed: Int[Array, "packed_rows lanes"],
    indices: Int[Array, "tokens k"],
    weights: Float[Array, "tokens k"],
    hidden: int,
    pair_width: int,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: MoeRowGatherConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "tokens hidden"]:
    """Weighted gather-sum over bfloat16 rows stored in paired-packed int32 layout.

    Args:
        packed: Packed int32 source ``[src_rows * hidden / 256, 128]``.
        indices: Row indices ``[tokens, k]``.
        weights: Combine weights ``[tokens, k]``.
        hidden: Unpacked bfloat16 row width.
        pair_width: Column-pairing block width of the packed layout.
        out_dtype: Optional output dtype override (defaults to bfloat16).
        skip_negative: When ``True``, negative indices contribute exact zero.
        platform: Optional platform override (``"pallas"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`MoeRowGatherConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(packed, indices, weights)``.
        out_specs: Output partition spec.

    Returns:
        Combined rows ``[tokens, hidden]`` in ``out_dtype``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _moe_row_gather_sum_packed_executor(
        MoeRowGatherSumPacked(),
        packed,
        indices,
        weights,
        hidden,
        pair_width,
        out_dtype,
        skip_negative,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


def moe_row_scatter(
    x: Float[Array, "tokens hidden"],
    dst_indices: Int[Array, "tokens k"],
    num_out_rows: int,
    scale: Float[Array, "tokens k"] | None = None,
    dot_with: Float[Array, "out_rows hidden"] | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
    valid_out_mask: Bool[Array, "out_rows"] | None = None,
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: MoeRowGatherConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec | None] | PartitionSpec | None = None,
) -> tuple[Float[Array, "out_rows hidden"], Float[Array, "tokens k"] | None]:
    """Token-stationary MoE scatter ``out[dst[t, j]] = scale[t, j] * x[t]`` and optional ``dot[t, j]``.

    Reads each token row ``x[t]`` ONCE and scatters to ``k`` unique destination rows in ``out``, cutting HBM traffic
    from ``2K -> K + 1`` (dispatch) and ``3K -> 2K + 1`` (combine backward with ``scale`` + ``dot_with``).

    Args:
        x: Token-stationary source rows ``[tokens, hidden]``.
        dst_indices: Unique destination row ids ``[tokens, k]`` (negative entries skipped under ``skip_negative``).
        num_out_rows: Static output row count.
        scale: Optional per-slot scale ``[tokens, k]`` applied in fp32 before casting to ``out_dtype``.
        dot_with: Optional rows ``[num_out_rows, hidden]`` for fused fp32 dot product ``dot [tokens, k]``.
        out_dtype: Optional output dtype override (defaults to ``x.dtype``).
        skip_negative: When ``True``, negative destination entries perform no read/write and output ``0.0`` dot.
        valid_out_mask: Optional ``[num_out_rows]`` boolean mask marking rows written by live destination indices
            so unwritten padding rows are zeroed cleanly in the same kernel without pre-zeroing live rows.
        platform: Optional platform override (``"cute"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`MoeRowGatherConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for the input arrays.
        out_specs: Partition specs for the outputs.

    Returns:
        Tuple ``(out [num_out_rows, hidden], dot [tokens, k] fp32 or None)``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _moe_row_scatter_executor(
        MoeRowScatter(),
        x,
        dst_indices,
        int(num_out_rows),
        scale,
        dot_with,
        out_dtype,
        skip_negative,
        valid_out_mask,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "MoeRowGather",
    "MoeRowGatherConfig",
    "MoeRowGatherQuantized",
    "MoeRowGatherSum",
    "MoeRowGatherSumPacked",
    "MoeRowScatter",
    "moe_row_gather",
    "moe_row_gather_quantized",
    "moe_row_gather_sum",
    "moe_row_gather_sum_packed",
    "moe_row_scatter",
    "packed_row_gather_sum_unsupported_reason",
    "quantized_row_gather_unsupported_reason",
    "row_gather_sum_unsupported_reason",
    "row_gather_unsupported_reason",
    "row_scatter_unsupported_reason",
)
