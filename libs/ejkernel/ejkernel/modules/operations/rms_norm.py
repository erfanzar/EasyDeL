# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Public operation wrappers for fused ``rms_norm`` and ``rms_norm_gated``."""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Literal

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, DTypeLike, Float

from ejkernel.callib import hash_fn
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel, Tuner
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform, mesh_to_jax_mesh
from .configs import BaseOperationConfig

CUTE_MAX_DIM: int = 8192
PlatformName = Literal["triton", "pallas", "cuda", "cute", "xla", "auto"]
_dt = lambda d: None if d is None else jnp.dtype(d)  # noqa: E731


@dataclass
class RMSNormConfig(BaseOperationConfig):
    """Configuration for :class:`RMSNormOperation`."""

    __hash__ = hash_fn


@dataclass
class RMSNormGatedConfig(BaseOperationConfig):
    """Configuration for :class:`RMSNormGatedOperation`."""

    __hash__ = hash_fn


def _is_nvidia_gpu() -> bool:
    """Return True only on NVIDIA GPUs (guards against AMD ROCm GPUs)."""
    try:
        devs = jax.local_devices() if jax.default_backend() in ("gpu", "cuda") else ()
        return any("NVIDIA" in str(getattr(d, "device_kind", "") or "").upper() for d in devs)
    except Exception:
        return False


@functools.lru_cache(maxsize=4)
def _cute_pkg_available(pkg: str) -> bool:
    try:
        if not _is_nvidia_gpu() or find_spec(pkg) is None:
            return False
        return bool(import_module("ejkernel.kernels._cute._sm100_utils").has_blackwell_cute_support())
    except Exception:
        return False


def rms_norm_cute_available() -> bool:
    """Return whether Blackwell SM100+ CuTe DSL RMSNorm kernels are available on NVIDIA GPU."""
    return _cute_pkg_available("ejkernel.kernels._cute.rms_norm")


class _CuteXlaOpBase(Kernel):
    """Shared Platform.CUTE (SM100+ NVIDIA GPU) / Platform.XLA dispatch base."""

    version = "1"

    def __init__(self) -> None:
        super().__init__(op_id=self._op_id)

    def _c(self, p, fb="any"):
        be = "any" if p in ("xla", Platform.XLA) else ("gpu" if p in ("cute", Platform.CUTE) else fb)
        return self._cfg_cls(platform=p, backend=be)

    def _cute_ok(self, inv: Invocation) -> bool:
        mod = f"ejkernel.kernels._cute.{self._pkg}._interface"
        return _cute_pkg_available(f"ejkernel.kernels._cute.{self._pkg}") and import_module(mod)._can_cute_inv(
            self._op_id, inv
        )

    def get_impl(self, cfg: BaseOperationConfig):
        import_module(f"ejkernel.kernels._xla.{self._pkg}")
        ok = cfg.backend in (Backend.ANY, Backend.GPU) and _cute_pkg_available(f"ejkernel.kernels._cute.{self._pkg}")
        if ok and cfg.platform in ("auto", None, "cute", Platform.CUTE):
            import_module(f"ejkernel.kernels._cute.{self._pkg}")
        plat = detect_platform(self.op_id, cfg.platform)
        plat = Platform.XLA if (plat == Platform.CUTE and not ok) else plat
        be = Backend.ANY if plat == Platform.XLA else (Backend.GPU if plat == Platform.CUTE else cfg.backend)
        return kernel_registry.get(self.op_id, platform=plat, backend=be)

    def run(self, *args, platform: PlatformName | None = None, cfg: BaseOperationConfig, **kwargs):
        return self.get_impl(cfg if platform is None else self._c(platform, cfg.backend))(*args, **kwargs)

    def heuristic_cfg(self, inv: Invocation):
        return self._c("xla")

    def heuristic_cfg_gpu(self, inv: Invocation):
        req = inv.kwargs.get("platform")
        return self._c("cute" if (req == "cute" or (req in (None, "auto") and self._cute_ok(inv))) else "xla")

    def candidate_cfgs(self, inv: Invocation):
        return [self._c("xla")]

    def candidate_cfgs_gpu(self, inv: Invocation):
        req = inv.kwargs.get("platform")
        plats = (("cute", "xla") if self._cute_ok(inv) else ("xla",)) if req in (None, "auto") else (str(req),)
        return [self._c(p) for p in plats if p in ("cute", "xla")] or [self._c("xla")]

    def _smap(self, args, kw, *, opt: int | None = None, out_pair: bool = False):
        mesh, ins, outs = kw.pop("mesh", None), kw.pop("in_specs", None), kw.pop("out_specs", None)
        assert mesh is not None and ins is not None and outs is not None
        drop = opt is not None and args[opt] is None
        pout = (outs if isinstance(outs, tuple) else (outs, outs)) if out_pair else outs
        if len(ins) not in ((len(args) - 1, len(args)) if drop else (len(args),)) or (out_pair and len(pout) != 2):
            raise ValueError(f"Invalid shard_map specs for {self.op_id}: in={ins!r}, out={outs!r}")
        vma, plat = kw.pop("check_vma", False), kw.pop("platform", None)
        rcfg = kw.pop("cfg", None) or self._cfg_cls(platform=plat or "auto")
        kept = tuple(a for i, a in enumerate(args) if i != opt) if drop else args
        specs = tuple(s for i, s in enumerate(ins) if i != opt) if (drop and len(ins) == len(args)) else ins
        fn = lambda *xs: self.run(*((*xs[:opt], None, *xs[opt:]) if drop else xs), platform=plat, cfg=rcfg, **kw)  # noqa: E731
        return jax.shard_map(fn, mesh=mesh_to_jax_mesh(mesh), in_specs=specs, out_specs=pout, check_vma=vma), kept

    candidate_cfgs_tpu = candidate_cfgs_xla = candidate_cfgs_any = candidate_cfgs
    heuristic_cfg_shard_map_gpu, candidate_cfgs_shard_map_gpu = heuristic_cfg_gpu, candidate_cfgs_gpu


class RMSNormOperation(_CuteXlaOpBase):
    """Executor-driven operation wrapper for fused ``rms_norm``."""

    _op_id, _cfg_cls, _pkg = "rms_norm", RMSNormConfig, "rms_norm"

    def create_shard_map_wrapper(self, x, weight=None, eps=1e-6, **kw):
        return self._smap((x, weight), {"eps": eps, **kw}, opt=1)


class RMSNormGatedOperation(_CuteXlaOpBase):
    """Executor-driven operation wrapper for fused grouped ``rms_norm_gated``."""

    _op_id, _cfg_cls, _pkg = "rms_norm_gated", RMSNormGatedConfig, "rms_norm"

    def create_shard_map_wrapper(self, x, gate, weight, eps=1e-6, **kw):
        return self._smap((x, gate, weight), {"eps": eps, **kw}, opt=1)


_EXECS: dict[str, Executor] = {}


def _call(op, args, cfg, platform, mesh, in_specs, out_specs, kw):
    ex = _EXECS.get(op._op_id)
    if ex is None:
        pol = AutotunePolicy(
            allow_autotune=False, cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics")
        )
        chain = ConfigSelectorChain(
            ConfigCache(), pol, Tuner(warmup=1, iters=3), PersistentCache(op._op_id, cfg_type=op._cfg_cls)
        )
        ex = _EXECS.setdefault(op._op_id, Executor(chain))
    plat = cfg.platform if (platform is None and cfg is not None and cfg.platform not in (None, "auto")) else platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return ex(op, *args, platform=plat, method=method, mesh=mesh, in_specs=in_specs, out_specs=out_specs, _cfg=cfg, **kw)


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
    """Execute fused RMS normalization (CuTe SM100+ on NVIDIA GPU, XLA fallback elsewhere)."""
    kw = {"eps": float(eps), "scale_offset": float(scale_offset), "group_size": group_size}
    kw |= {"fp32_scale": bool(fp32_scale), "compute_dtype": _dt(compute_dtype), "output_dtype": _dt(output_dtype)}
    return _call(RMSNormOperation(), (x, weight), cfg, platform, mesh, in_specs, out_specs, kw)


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
    """Execute fused grouped gated RMSNorm / LayerNorm (CuTe SM100+ on NVIDIA GPU, XLA fallback elsewhere)."""
    kw = {"eps": float(eps), "activation": activation, "n_groups": int(n_groups)}
    kw |= {"norm_before_gate": bool(norm_before_gate), "rms_norm": bool(rms_norm)}
    return _call(RMSNormGatedOperation(), (x, gate, weight), cfg, platform, mesh, in_specs, out_specs, kw)


__all__ = (
    "CUTE_MAX_DIM",
    "RMSNormConfig",
    "RMSNormGatedConfig",
    "RMSNormGatedOperation",
    "RMSNormOperation",
    "rms_norm",
    "rms_norm_cute_available",
    "rms_norm_gated",
)
