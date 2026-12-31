# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Public operation wrapper for dense causal depthwise 1D convolution."""

from __future__ import annotations

import os
from importlib import import_module

import jax
from jax import shard_map
from jaxtyping import Array

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel, Tuner
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from .configs import CausalConv1DConfig

_CFG_FIELDS = frozenset(getattr(CausalConv1DConfig, "__dataclass_fields__", ()))


def _is_nvidia_gpu() -> bool:
    try:
        devs = jax.local_devices() if jax.default_backend() in ("gpu", "cuda") else ()
        return any("NVIDIA" in (getattr(d, "device_kind", "") or "").upper() for d in devs)
    except Exception:
        return False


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
        super().__init__(op_id="causal_conv1d")

    def get_impl(self, cfg: CausalConv1DConfig):
        tl_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu") and has_tilelang_ffi_support() and _is_nvidia_gpu()
        )
        if tl_ok and cfg.platform in (None, "auto", Platform.TILELANG, "tilelang"):
            import_module("ejkernel.kernels._tilelang.causal_conv1d")
        plat = detect_platform(self.op_id, cfg.platform, prefer_tilelang=tl_ok)
        plat = Platform.XLA if (plat == Platform.TILELANG and not tl_ok) else plat
        bk = Backend.ANY if plat == Platform.XLA else (Backend.GPU if plat == Platform.TILELANG else cfg.backend)
        return kernel_registry.get(self.op_id, platform=plat, backend=bk)

    def run(self, x, weight, bias=None, conv_state=None, segment_ids=None, *, platform=None, cfg, **kw):
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = CausalConv1DConfig(platform=platform, backend=Backend.ANY if platform == "xla" else cfg.backend)
        return self.get_impl(cfg)(x, weight, bias=bias, conv_state=conv_state, segment_ids=segment_ids, **kw)

    def heuristic_cfg(self, inv: Invocation) -> CausalConv1DConfig:
        return CausalConv1DConfig(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation) -> list[CausalConv1DConfig]:
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(self, inv: Invocation) -> list[CausalConv1DConfig]:
        req = inv.kwargs.get("platform", None)
        plats = ("tilelang", "xla") if req in (None, "auto") else (str(req),)
        cands = (
            [CausalConv1DConfig(platform="tilelang", backend="gpu")]
            if ("tilelang" in plats and has_tilelang_ffi_support() and _is_nvidia_gpu())
            else []
        )
        if "xla" in plats:
            cands.append(CausalConv1DConfig(platform="xla", backend="any"))
        return cands or [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(self, x, weight, bias=None, conv_state=None, segment_ids=None, **kw):
        mesh, in_s, out_s = kw.pop("mesh", None), kw.pop("in_specs", None), kw.pop("out_specs", None)
        cvma, run_cfg = kw.pop("check_vma", False), _normalize_cfg(kw.pop("cfg", None))
        assert mesh is not None and in_s is not None and out_s is not None
        arrays = (x, weight, bias, conv_state, segment_ids)
        present = tuple(i for i, arr in enumerate(arrays) if arr is not None)
        if len(in_s) == 5:
            mapped = tuple(in_s[i] for i in present)
        elif len(in_s) == len(present):
            mapped = tuple(in_s)
        else:
            raise ValueError(f"in_specs must have 5 or {len(present)} entries, got {len(in_s)}")

        def _wrapped(*local):
            full: list[Array | None] = [None] * 5
            for i, arr in zip(present, local, strict=True):
                full[i] = arr
            return self.run(full[0], full[1], bias=full[2], conv_state=full[3], segment_ids=full[4], cfg=run_cfg, **kw)

        return shard_map(_wrapped, mesh=mesh, in_specs=mapped, out_specs=out_s, check_vma=cvma), tuple(
            arrays[i] for i in present
        )


_pol = AutotunePolicy(
    allow_autotune=False,
    cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
    validate_backward=False,
)
_causal_conv1d_executor = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=_pol,
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("causal-conv1d", cfg_type=CausalConv1DConfig),
    )
)


def causal_conv1d(x, weight, bias=None, conv_state=None, segment_ids=None, *, platform=None, cfg=None, **kw):
    """Run causal depthwise 1D convolution through the ejkernel executor."""
    if platform is None and cfg is not None:
        cfg_plat = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
        if cfg_plat not in (None, "auto"):
            platform = cfg_plat
    mesh, in_s, out_s = kw.pop("mesh", None), kw.pop("in_specs", None), kw.pop("out_specs", None)
    method = "shard_map" if mesh is not None and in_s is not None and out_s is not None else None
    ex = dict(platform=platform, method=method, mesh=mesh, in_specs=in_s, out_specs=out_s, _cfg=cfg)
    return _causal_conv1d_executor(
        CausalConv1D(), x, weight, bias=bias, conv_state=conv_state, segment_ids=segment_ids, **kw, **ex
    )


def causal_conv1d_split3(x0, x1, x2, weight, bias=None, segment_ids=None, *, activation="silu", **kw):
    """Run 3-segment causal depthwise 1D convolution across ``(x0, x1, x2)`` via :func:`causal_conv1d`."""
    d0, d1, d2 = int(x0.shape[-1]), int(x1.shape[-1]), int(x2.shape[-1])
    if int(weight.shape[0]) != d0 + d1 + d2:
        raise ValueError(f"weight.shape[0] ({weight.shape[0]}) must equal dim0+dim1+dim2 ({d0 + d1 + d2}).")
    if kw.pop("return_conv_state", False):
        raise ValueError("causal_conv1d_split3 only supports stateless convolution.")
    kw.update(activation=activation, return_conv_state=False)
    return tuple(
        causal_conv1d(xi, weight[s:e], bias[s:e] if bias is not None else None, None, segment_ids, **kw)
        for xi, s, e in ((x0, 0, d0), (x1, d0, d0 + d1), (x2, d0 + d1, d0 + d1 + d2))
    )


__all__ = ("CausalConv1D", "CausalConv1DConfig", "causal_conv1d", "causal_conv1d_split3")
