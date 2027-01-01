# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Public operation wrapper and eligibility check for fused MoE route sorting."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from importlib import import_module

import jax
import jax.numpy as jnp
from jax import shard_map

from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel
from ejkernel.ops.utils.datacarrier import hash_fn

from ..base import detect_platform
from .configs import BaseOperationConfig

try:
    from .configs import MoeRouteSortConfig
except ImportError:

    @dataclass
    class MoeRouteSortConfig(BaseOperationConfig):
        """Configuration for ``moe_route_sort``."""

        __hash__ = hash_fn


@functools.lru_cache(maxsize=1)
def _tl_ok() -> bool:
    try:
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
    except Exception:
        return False


def _tl_nv_ok() -> bool:
    try:
        devs = jax.local_devices() if jax.default_backend() in ("gpu", "cuda") else ()
        return _tl_ok() and any("NVIDIA" in (getattr(d, "device_kind", "") or "").upper() for d in devs)
    except Exception:
        return False


def moe_route_sort_unsupported_reason(sort_keys, num_experts: int) -> str | None:
    """Why ``moe_route_sort`` would use XLA fallback (``None``: TileLang GPU runs)."""
    if not _tl_nv_ok():
        return "TileLang NVIDIA GPU support unavailable"
    bt = getattr(getattr(getattr(jax, "interpreters", None), "batching", None), "BatchTracer", None)
    if bt is not None and isinstance(sort_keys, bt):
        return "BatchTracer (vmap) unsupported by TileLang TVM-FFI"
    if len(sort_keys.shape) != 1 or not jnp.issubdtype(jnp.dtype(sort_keys.dtype), jnp.integer):
        return f"invalid sort_keys {tuple(sort_keys.shape)} {sort_keys.dtype}"
    return None if 1 <= int(num_experts) <= 512 else f"num_experts {int(num_experts)} outside [1, 512]"


class MoeRouteSort(Kernel[MoeRouteSortConfig, tuple[jax.Array, jax.Array, jax.Array]]):
    """Fused deterministic stable MoE route sort, inverse permutation, and histogram."""

    version = "1"

    def __init__(self) -> None:
        super().__init__(op_id="moe_route_sort")

    def get_impl(self, cfg: MoeRouteSortConfig):
        tl_ok = cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu") and _tl_nv_ok()
        if tl_ok and cfg.platform in ("auto", None, "tilelang", Platform.TILELANG):
            import_module("ejkernel.kernels._tilelang.moe_route_sort")
        import_module("ejkernel.kernels._xla.moe_route_sort")
        plat = detect_platform(self.op_id, cfg.platform, prefer_tilelang=tl_ok)
        plat = Platform.XLA if (plat == Platform.TILELANG and not tl_ok) else plat
        bk = Backend.ANY if plat == Platform.XLA else (Backend.GPU if plat == Platform.TILELANG else cfg.backend)
        return kernel_registry.get(self.op_id, platform=plat, backend=bk)

    def run(self, sort_keys, num_experts: int, *, platform=None, cfg: MoeRouteSortConfig):
        if platform is not None:
            bk = Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            cfg = MoeRouteSortConfig(platform=platform, backend=bk)
        return self.get_impl(cfg)(sort_keys, num_experts)

    def heuristic_cfg(self, inv: Invocation) -> MoeRouteSortConfig:
        return MoeRouteSortConfig(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation) -> list[MoeRouteSortConfig]:
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(self, sort_keys, num_experts, **kw):
        c, plat = kw.get("cfg"), kw.get("platform")
        rc = c if isinstance(c, MoeRouteSortConfig) else MoeRouteSortConfig()
        fn = lambda k: self.run(k, num_experts, platform=plat, cfg=rc)  # noqa: E731
        m, ins, outs, vma = kw["mesh"], kw["in_specs"], kw["out_specs"], kw.get("check_vma", False)
        return shard_map(fn, mesh=m, in_specs=ins, out_specs=outs, check_vma=vma), (sort_keys,)


_executor = Executor(ConfigSelectorChain(cache=ConfigCache(), policy=AutotunePolicy(allow_autotune=False)))


def moe_route_sort(sort_keys, num_experts: int, *, platform=None, cfg=None, mesh=None, in_specs=None, out_specs=None):
    """Compute exact stable route sort, inverse permutation, and per-expert counts."""
    if platform is None and cfg is not None and getattr(cfg, "platform", None) not in (None, "auto"):
        platform = cfg.platform
    m = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    kw = dict(platform=platform, method=m, mesh=mesh, in_specs=in_specs, out_specs=out_specs, _cfg=cfg)
    return _executor(MoeRouteSort(), sort_keys, int(num_experts), **kw)


__all__ = ("MoeRouteSort", "MoeRouteSortConfig", "moe_route_sort", "moe_route_sort_unsupported_reason")
