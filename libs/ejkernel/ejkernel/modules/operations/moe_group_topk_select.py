# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Public operation wrapper for fused MoE group top-k expert selection."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from importlib import import_module

import jax
from jax import shard_map

from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel
from ejkernel.ops.utils.datacarrier import hash_fn

from ..base import detect_platform, mesh_to_jax_mesh
from .configs import BaseOperationConfig

try:
    from .configs import MoeGroupTopKSelectConfig
except ImportError:

    @dataclass
    class MoeGroupTopKSelectConfig(BaseOperationConfig):
        """Configuration for ``moe_group_topk_select``."""

        num_warps: int | None = None
        __hash__ = hash_fn


TILELANG_MAX_EXPERTS, TILELANG_MAX_K, TILELANG_MAX_GROUPS = 512, 16, 32


@functools.lru_cache(maxsize=1)
def moe_group_topk_select_tilelang_available() -> bool:
    """Return whether TileLang TVM-FFI support is available for MoE group top-k routing."""
    try:
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
    except Exception:
        return False


def _is_nv_gpu() -> bool:
    try:
        devs = jax.local_devices() if jax.default_backend() in ("gpu", "cuda") else ()
        return any("NVIDIA" in (getattr(d, "device_kind", "") or "").upper() for d in devs)
    except Exception:
        return False


class MoeGroupTopKSelect(Kernel[MoeGroupTopKSelectConfig, tuple[jax.Array, jax.Array]]):
    """Executor-driven operation wrapper for fused MoE group top-k routing."""

    version = "1"

    def __init__(self) -> None:
        super().__init__(op_id="moe_group_topk_select")

    def get_impl(self, cfg: MoeGroupTopKSelectConfig):
        import_module("ejkernel.kernels._xla.moe_group_topk_select")
        tl_ok = cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu")
        tl_ok = tl_ok and moe_group_topk_select_tilelang_available() and _is_nv_gpu()
        if tl_ok and cfg.platform in ("auto", None, "tilelang", Platform.TILELANG):
            import_module("ejkernel.kernels._tilelang.moe_group_topk_select")
        plat = detect_platform(self.op_id, cfg.platform, prefer_tilelang=tl_ok)
        plat = Platform.XLA if (plat == Platform.TILELANG and not tl_ok) else plat
        bk = Backend.ANY if plat == Platform.XLA else (Backend.GPU if plat == Platform.TILELANG else cfg.backend)
        return kernel_registry.get(self.op_id, platform=plat, backend=bk)

    def run(self, gate_logits, e_score_correction_bias=None, *, platform=None, cfg: MoeGroupTopKSelectConfig, **kw):
        if platform is not None:
            bk = Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            cfg = MoeGroupTopKSelectConfig(num_warps=cfg.num_warps, platform=platform, backend=bk)
        return self.get_impl(cfg)(gate_logits, e_score_correction_bias, num_warps=cfg.num_warps, **kw)

    def heuristic_cfg(self, inv: Invocation) -> MoeGroupTopKSelectConfig:
        return MoeGroupTopKSelectConfig(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation) -> list[MoeGroupTopKSelectConfig]:
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(self, gate_logits, e_score_correction_bias=None, **kw):
        mesh, in_s, out_s = mesh_to_jax_mesh(kw.pop("mesh", None)), kw.pop("in_specs", None), kw.pop("out_specs", None)
        cvma, cfg = kw.pop("check_vma", False), kw.pop("cfg", None)
        rc = cfg if isinstance(cfg, MoeGroupTopKSelectConfig) else MoeGroupTopKSelectConfig()
        has_b = e_score_correction_bias is not None
        args = (gate_logits, e_score_correction_bias) if has_b else (gate_logits,)
        fn = (lambda gl, b: self.run(gl, b, cfg=rc, **kw)) if has_b else (lambda gl: self.run(gl, None, cfg=rc, **kw))
        return shard_map(fn, mesh=mesh, in_specs=in_s, out_specs=out_s, check_vma=cvma), args


_executor = Executor(ConfigSelectorChain(cache=ConfigCache(), policy=AutotunePolicy(allow_autotune=False)))


def moe_group_topk_select(gate_logits, e_score_correction_bias=None, *, platform=None, cfg=None, **kw):
    """Execute fused MoE group top-k expert selection via TileLang GPU (or XLA fallback)."""
    if platform is None and cfg is not None and getattr(cfg, "platform", None) not in (None, "auto"):
        platform = cfg.platform
    mesh, in_s, out_s = kw.pop("mesh", None), kw.pop("in_specs", None), kw.pop("out_specs", None)
    m = "shard_map" if mesh is not None and in_s is not None and out_s is not None else None
    ex = dict(platform=platform, method=m, mesh=mesh, in_specs=in_s, out_specs=out_s, _cfg=cfg)
    return _executor(MoeGroupTopKSelect(), gate_logits, e_score_correction_bias, **kw, **ex)


moe_group_topk_select_op = moe_group_topk_select
__all__ = (
    "TILELANG_MAX_EXPERTS",
    "TILELANG_MAX_GROUPS",
    "TILELANG_MAX_K",
    "MoeGroupTopKSelect",
    "MoeGroupTopKSelectConfig",
    "moe_group_topk_select",
    "moe_group_topk_select_op",
    "moe_group_topk_select_tilelang_available",
)
