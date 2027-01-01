# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Sinkhorn-Knopp doubly-stochastic projection."""

from __future__ import annotations

import os
from importlib import import_module
from importlib.util import find_spec

import jax
from jaxtyping import Array

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel, Tuner
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from .configs import SinkhornKnoppConfig


class SinkhornKnopp(Kernel[SinkhornKnoppConfig, Array]):
    """Alternating row/column normalisation onto the doubly-stochastic manifold (TPU Pallas, GPU TileLang, XLA)."""

    def __init__(self):
        super().__init__(op_id="sinkhorn_knopp")

    def get_impl(self, cfg: SinkhornKnoppConfig):
        tl_mod = "ejkernel.kernels._tilelang.sinkhorn_knopp"
        try:
            devs = jax.local_devices() if jax.default_backend() in ("gpu", "cuda") else ()
            is_nv = any("NVIDIA" in (getattr(d, "device_kind", "") or "").upper() for d in devs)
        except Exception:
            is_nv = False
        tl_ok = cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu") and is_nv and has_tilelang_ffi_support()
        tl_ok = tl_ok and find_spec(tl_mod) is not None
        if tl_ok and cfg.platform in (None, "auto", Platform.TILELANG, "tilelang"):
            import_module(tl_mod)
        plat = detect_platform(self.op_id, cfg.platform, prefer_pallas=True, prefer_tilelang=tl_ok)
        plat = Platform.XLA if (plat == Platform.TILELANG and not tl_ok) else plat
        bk = Backend.ANY if plat == Platform.XLA else (Backend.GPU if plat == Platform.TILELANG else cfg.backend)
        return kernel_registry.get(self.op_id, platform=plat, backend=bk)

    def run(self, matrix, n_iters: int = 20, eps: float = 1e-6, platform=None, *, cfg: SinkhornKnoppConfig):
        if platform is not None:
            cfg = SinkhornKnoppConfig(platform=platform, backend=Backend.ANY if platform == "xla" else cfg.backend)
        return self.get_impl(cfg)(matrix, n_iters=n_iters, eps=eps)

    def heuristic_cfg(self, inv: Invocation) -> SinkhornKnoppConfig:
        return SinkhornKnoppConfig(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation):
        return [SinkhornKnoppConfig(platform="auto", backend="any")]


_pol = AutotunePolicy(
    allow_autotune=True,
    cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "autotune"),
    validate_backward=True,
)
_sinkhorn_knopp_executor: Executor[SinkhornKnoppConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(), policy=_pol, tuner=Tuner(warmup=5, iters=100), persistent=PersistentCache("sinkhorn-knopp")
    )
)


def sinkhorn_knopp(matrix, /, n_iters: int = 20, eps: float = 1e-6, *, platform=None, cfg=None):
    """Project ``matrix`` onto the doubly-stochastic manifold."""
    if platform is None and cfg is not None:
        p = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
        platform = p if p not in (None, "auto") else platform
    return _sinkhorn_knopp_executor(SinkhornKnopp(), matrix, n_iters=n_iters, eps=eps, platform=platform, _cfg=cfg)
