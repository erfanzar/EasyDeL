# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Registered mHC gate/softmax/Sinkhorn operation."""

from importlib import import_module
from importlib.util import find_spec

import jax
from jax import Array

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel

from ..base import detect_platform
from .configs import MHCCoefficientsConfig


def _is_nv_gpu() -> bool:
    try:
        devs = jax.local_devices() if jax.default_backend() in ("gpu", "cuda") else ()
        return any("NVIDIA" in (getattr(d, "device_kind", "") or "").upper() for d in devs)
    except Exception:
        return False


class MHCCoefficients(Kernel[MHCCoefficientsConfig, tuple[Array, Array, Array]]):
    """Manifold read/write gates and residual mixer with TPU Pallas and NVIDIA TileLang paths."""

    def __init__(self):
        super().__init__(op_id="mhc_coefficients")

    def get_impl(self, cfg: MHCCoefficientsConfig):
        tl_mod = "ejkernel.kernels._tilelang.mhc_coefficients"
        tl_ok = cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu") and _is_nv_gpu() and has_tilelang_ffi_support()
        tl_ok = tl_ok and find_spec(tl_mod) is not None
        if tl_ok and cfg.platform in (None, "auto", Platform.TILELANG, "tilelang"):
            import_module(tl_mod)
        plat = detect_platform(self.op_id, cfg.platform, prefer_tilelang=tl_ok)
        plat = Platform.XLA if (plat == Platform.TILELANG and not tl_ok) else plat
        bk = Backend.ANY if plat == Platform.XLA else (Backend.GPU if plat == Platform.TILELANG else cfg.backend)
        return kernel_registry.get(self.op_id, platform=plat, backend=bk)

    def run(self, logits, base, scale, hc_mult=4, n_iters=20, eps=1e-6, platform=None, *, cfg):
        if platform is not None:
            cfg = MHCCoefficientsConfig(platform=platform, backend=Backend.ANY if platform == "xla" else cfg.backend)
        return self.get_impl(cfg)(logits, base, scale, hc_mult=hc_mult, n_iters=n_iters, eps=eps)

    def heuristic_cfg(self, inv: Invocation):
        return MHCCoefficientsConfig(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation):
        return [self.heuristic_cfg(inv)]


_executor = Executor(ConfigSelectorChain(cache=ConfigCache(), policy=AutotunePolicy(allow_autotune=False)))


def mhc_coefficients(logits, base, scale, /, hc_mult=4, n_iters=20, eps=1e-6, *, platform=None, cfg=None):
    """Compute fp32 read gates, write gates and a Sinkhorn residual mixer."""
    if platform is None and cfg is not None:
        p = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
        platform = p if p not in (None, "auto") else platform
    kw = dict(hc_mult=hc_mult, n_iters=n_iters, eps=eps, platform=platform, _cfg=cfg)
    return _executor(MHCCoefficients(), logits, base, scale, **kw)
