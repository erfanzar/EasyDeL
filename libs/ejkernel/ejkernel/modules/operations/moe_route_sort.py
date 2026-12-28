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

"""Public operation wrapper and eligibility check for fused MoE route sorting.

Provides :class:`MoeRouteSort`, :func:`moe_route_sort`, and
:func:`moe_route_sort_unsupported_reason` over the deterministic zero-atomic
TileLang NVIDIA GPU counting-sort backend and mandatory JAX/XLA fallback.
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
from jaxtyping import Array, Int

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
from .configs import MoeRouteSortConfig

_CFG_FIELDS = frozenset(getattr(MoeRouteSortConfig, "__dataclass_fields__", ()))
_GPU_MAX_EXPERTS = 1024


@functools.lru_cache(maxsize=1)
def _tilelang_ffi_available() -> bool:
    """Return whether TileLang TVM-FFI support is installed without initializing JAX backends."""
    try:
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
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
    """Return why the current runtime cannot run TileLang MoE route sort, or ``None``."""
    backend = jax.default_backend()
    if backend not in ("gpu", "cuda"):
        return f"backend is {backend}, not gpu"
    if not _tilelang_ffi_available():
        return "TileLang TVM-FFI support is unavailable"
    if not _is_nvidia_gpu():
        return "GPU device is not NVIDIA"
    return None


def _gpu_moe_route_sort_unsupported_reason(sort_keys, num_experts: int) -> str | None:
    """Eligibility check for the TileLang GPU ``moe_route_sort`` kernel."""
    env_reason = _gpu_environment_unsupported_reason()
    if env_reason is not None:
        return env_reason
    batch_tracer_cls = getattr(getattr(jax, "interpreters", None), "batching", None)
    batch_tracer_cls = getattr(batch_tracer_cls, "BatchTracer", None)
    if batch_tracer_cls is not None and isinstance(sort_keys, batch_tracer_cls):
        return "BatchTracer (vmap) is unsupported by TileLang TVM-FFI"
    if len(sort_keys.shape) != 1:
        return f"rank-{len(sort_keys.shape)} sort_keys (needs 1-D [pairs])"
    if not jnp.issubdtype(jnp.dtype(sort_keys.dtype), jnp.integer):
        return f"dtype {jnp.dtype(sort_keys.dtype).name} (needs integer)"
    num_experts_int = int(num_experts)
    if num_experts_int < 1 or num_experts_int > _GPU_MAX_EXPERTS:
        return f"num_experts {num_experts_int} outside [1, {_GPU_MAX_EXPERTS}]"
    return None


def moe_route_sort_unsupported_reason(sort_keys, num_experts: int) -> str | None:
    """Why ``moe_route_sort`` would use the XLA fallback for these arguments (``None``: accelerator kernel runs).

    Only ``.shape``, ``.dtype``, and ``BatchTracer`` membership are read, so
    ``jax.ShapeDtypeStruct`` arguments work.
    """
    backend = jax.default_backend()
    if backend in ("gpu", "cuda"):
        return _gpu_moe_route_sort_unsupported_reason(sort_keys, num_experts)
    return f"backend is {backend}, not gpu"


def _normalize_cfg(cfg: MoeRouteSortConfig | dict | None) -> MoeRouteSortConfig:
    if cfg is None:
        return MoeRouteSortConfig()
    if isinstance(cfg, dict):
        return MoeRouteSortConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


def _resolve_impl(op_id: str, cfg: MoeRouteSortConfig, platform: str | None):
    cfg = _normalize_cfg(cfg)
    if platform is not None:
        resolved_backend = Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
        cfg = MoeRouteSortConfig(
            platform=platform,
            backend=resolved_backend,
        )
    requested = cfg.platform
    tilelang_ok = (
        cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu")
        and _tilelang_ffi_available()
        and jax.default_backend() in ("gpu", "cuda")
        and _is_nvidia_gpu()
    )
    if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
        import_module("ejkernel.kernels._tilelang.moe_route_sort")
    resolved_platform = detect_platform(op_id, requested)
    if resolved_platform == Platform.TILELANG and requested in ("auto", None) and not tilelang_ok:
        resolved_platform = Platform.XLA
    resolved_backend = (
        Backend.ANY
        if resolved_platform == Platform.XLA
        else (Backend.GPU if resolved_platform == Platform.TILELANG else cfg.backend)
    )
    return kernel_registry.get(op_id, platform=resolved_platform, backend=resolved_backend)


class MoeRouteSort(Kernel[MoeRouteSortConfig, tuple[Array, Array, Array]]):
    """Fused deterministic stable MoE route sort, inverse permutation, and histogram."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="moe_route_sort"``."""
        super().__init__(op_id="moe_route_sort")

    def get_impl(self, cfg: MoeRouteSortConfig):
        """Resolve the registry implementation for ``cfg``."""
        return _resolve_impl(self.op_id, cfg, None)

    def run(
        self,
        sort_keys: Int[Array, "pairs"],
        num_experts: int,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRouteSortConfig,
    ) -> tuple[Int[Array, "pairs"], Int[Array, "pairs"], Int[Array, "num_experts"]]:
        """Execute ``moe_route_sort`` on the selected backend."""
        impl = _resolve_impl(self.op_id, cfg, platform)
        return impl(sort_keys, num_experts)

    def heuristic_cfg(self, inv: Invocation[MoeRouteSortConfig, tuple[Array, Array, Array]]) -> MoeRouteSortConfig:
        """Return default heuristic configuration."""
        return MoeRouteSortConfig(platform="auto", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[MoeRouteSortConfig, tuple[Array, Array, Array]]) -> MoeRouteSortConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs when eligible, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return MoeRouteSortConfig(platform="xla", backend="any")
        sort_keys = inv.kwargs.get("sort_keys", inv.args[0] if len(inv.args) > 0 else None)
        num_experts = inv.kwargs.get("num_experts", inv.args[1] if len(inv.args) > 1 else None)
        if requested == "tilelang" or (
            requested in (None, "auto")
            and sort_keys is not None
            and num_experts is not None
            and _gpu_moe_route_sort_unsupported_reason(sort_keys, int(num_experts)) is None
        ):
            return MoeRouteSortConfig(platform="tilelang", backend="gpu")
        return MoeRouteSortConfig(platform="xla", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[MoeRouteSortConfig, tuple[Array, Array, Array]]
    ) -> list[MoeRouteSortConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(
        self, inv: Invocation[MoeRouteSortConfig, tuple[Array, Array, Array]]
    ) -> list[MoeRouteSortConfig]:
        """Return GPU candidate configurations (TileLang + XLA when compatible)."""
        primary = self.heuristic_cfg_gpu(inv)
        if primary.platform == "tilelang":
            return [primary, MoeRouteSortConfig(platform="xla", backend="any")]
        return [primary]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu

    def create_shard_map_wrapper(
        self,
        sort_keys: Int[Array, "pairs"],
        num_experts: int,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeRouteSortConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec, PartitionSpec] | PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for ``moe_route_sort``."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 1:
            raise ValueError(f"in_specs must have 1 entry for (sort_keys,), got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(keys_l):
            return self.run(keys_l, num_experts, platform=platform, cfg=run_cfg)

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, (sort_keys,)


_moe_route_sort_executor: Executor[MoeRouteSortConfig, tuple[Array, Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("moe-route-sort", cfg_type=MoeRouteSortConfig),
    )
)


def moe_route_sort(
    sort_keys: Int[Array, "pairs"],
    num_experts: int,
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: MoeRouteSortConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec, PartitionSpec] | PartitionSpec | None = None,
) -> tuple[Int[Array, "pairs"], Int[Array, "pairs"], Int[Array, "num_experts"]]:
    """Compute exact stable route sort, inverse permutation, and per-expert counts.

    Keys ``< 0`` or ``>= num_experts`` are mapped to sentinel bucket
    ``num_experts`` (sorted stably after valid experts ``0..num_experts - 1``
    and excluded from ``group_sizes``).

    Args:
        sort_keys: 1-D integer routing keys ``[pairs]``.
        num_experts: Positive number of valid expert buckets.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`MoeRouteSortConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(sort_keys,)``.
        out_specs: Partition specs for ``(order, positions, group_sizes)``.

    Returns:
        Tuple ``(order, positions, group_sizes)``, all ``int32``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _moe_route_sort_executor(
        MoeRouteSort(),
        sort_keys,
        int(num_experts),
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "MoeRouteSort",
    "moe_route_sort",
    "moe_route_sort_unsupported_reason",
)
