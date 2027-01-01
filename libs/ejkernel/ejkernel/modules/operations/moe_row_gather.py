# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Public operation wrappers and eligibility checks for MoE row gather/scatter kernels."""

from __future__ import annotations

import functools
import os
from importlib import import_module
from typing import Literal

import jax
from jax import shard_map
from jaxtyping import Array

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
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel, Tuner
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from .configs import MoeRowGatherConfig

_CFG_FIELDS = frozenset(getattr(MoeRowGatherConfig, "__dataclass_fields__", ()))
_TILELANG_OPS = frozenset({"moe_row_gather", "moe_row_gather_sum"})
_CUTE_OPS = frozenset({"moe_row_scatter"})
_Plat = Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None


@functools.lru_cache(maxsize=1)
def _ffi_ok(kind: str) -> bool:
    try:
        if kind == "cute":
            from ejkernel.callib._cute_ffi import has_cute_ffi_support

            return bool(has_cute_ffi_support())
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
    except Exception:
        return False


def _is_nv_gpu() -> bool:
    try:
        return any("NVIDIA" in (getattr(d, "device_kind", "") or "").upper() for d in jax.local_devices())
    except Exception:
        return False


def _gpu_env_reason(kind: str = "tilelang") -> str | None:
    if (b := jax.default_backend()) not in ("gpu", "cuda"):
        return f"backend is {b}, not gpu"
    return (None if _is_nv_gpu() else "GPU device is not NVIDIA") if _ffi_ok(kind) else f"{kind} TVM-FFI unavailable"


def row_gather_unsupported_reason(
    x, indices, scale=None, dot_with=None, out_dtype=None, *, skip_negative: bool = False
) -> str | None:
    """Why ``moe_row_gather`` would use the XLA fallback (``None``: accelerator kernel runs)."""
    if (b := jax.default_backend()) == "tpu":
        return _tpu_row_gather_unsupported_reason(x, indices, scale, dot_with, skip_negative=skip_negative)
    if b in ("gpu", "cuda"):
        if (r := _gpu_env_reason("tilelang")) is not None:
            return r
        from ejkernel.kernels._tilelang.moe_row_gather import row_gather_unsupported_reason as _gpu_r

        return _gpu_r(x, indices, scale, dot_with, out_dtype, skip_negative=skip_negative)
    return f"backend is {b}, neither tpu nor gpu"


def row_gather_sum_unsupported_reason(y, indices, weights, out_dtype=None, *, skip_negative: bool = False) -> str | None:
    """Why ``moe_row_gather_sum`` would use the XLA fallback (``None``: accelerator kernel runs)."""
    if (b := jax.default_backend()) == "tpu":
        return _tpu_row_gather_sum_unsupported_reason(y, indices, weights, out_dtype, skip_negative=skip_negative)
    if b in ("gpu", "cuda"):
        if (r := _gpu_env_reason("tilelang")) is not None:
            return r
        from ejkernel.kernels._tilelang.moe_row_gather import row_gather_sum_unsupported_reason as _gpu_r

        return _gpu_r(y, indices, weights, out_dtype, skip_negative=skip_negative)
    return f"backend is {b}, neither tpu nor gpu"


def row_scatter_unsupported_reason(
    x,
    dst_indices,
    num_out_rows: int,
    scale=None,
    dot_with=None,
    out_dtype=None,
    *,
    skip_negative=False,
    valid_out_mask=None,
) -> str | None:
    """Why ``moe_row_scatter`` would use the XLA fallback (``None``: CuTe SM100 kernel runs)."""
    if (r := _gpu_env_reason("cute")) is not None:
        return r
    try:
        from ejkernel.kernels._cute.moe_row_scatter import moe_row_scatter_cute_unsupported_reason as _cute_r
    except Exception as exc:
        return f"CuTe moe_row_scatter unavailable: {exc}"
    kw = dict(skip_negative=skip_negative, valid_out_mask=valid_out_mask)
    return _cute_r(x, dst_indices, num_out_rows, scale, dot_with, out_dtype, **kw)


def _normalize_cfg(cfg: MoeRowGatherConfig | dict | None) -> MoeRowGatherConfig:
    if cfg is None:
        return MoeRowGatherConfig()
    if isinstance(cfg, dict):
        return MoeRowGatherConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


def _resolve_platform_override(platform: str | None, cfg: MoeRowGatherConfig | dict | None) -> str | None:
    if platform is None and cfg is not None:
        p = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
        if p not in (None, "auto"):
            return p
    return platform


def _gpu_cands(primary: MoeRowGatherConfig, fast_plat: str) -> list[MoeRowGatherConfig]:
    return [primary, MoeRowGatherConfig(platform="xla", backend="any")] if primary.platform == fast_plat else [primary]


def _gpu_heur(
    inv: Invocation, fast_plat: str, arg_specs: tuple[tuple[str, int, object], ...], check_fn
) -> MoeRowGatherConfig:
    req, a = inv.kwargs.get("platform"), inv.args
    if req == "xla":
        return MoeRowGatherConfig(platform="xla", backend="any")
    vals = [inv.kwargs.get(name, a[idx] if len(a) > idx else default) for name, idx, default in arg_specs]
    ok = req == fast_plat or (req in (None, "auto") and check_fn(*vals))
    return MoeRowGatherConfig(platform=fast_plat if ok else "xla", backend="gpu" if ok else "any")


def _optional_shard_map(arrays, in_specs, out_specs, mesh, check_vma, fn, allow_4: bool = False):
    assert mesh is not None and in_specs is not None and out_specs is not None
    present = tuple(i for i, a in enumerate(arrays) if a is not None)
    if len(in_specs) == len(arrays) or (allow_4 and len(in_specs) == 4 and arrays[4] is None):
        mapped = tuple(in_specs[i] for i in present)
    elif len(in_specs) == len(present):
        mapped = tuple(in_specs)
    else:
        raise ValueError(f"in_specs length {len(in_specs)} incompatible with {len(present)} present arrays")

    def _wrapped(*local):
        full: list[Array | None] = [None] * len(arrays)
        for i, arr in zip(present, local, strict=True):
            full[i] = arr
        return fn(full)

    sh = shard_map(_wrapped, mesh=mesh, in_specs=mapped, out_specs=out_specs, check_vma=check_vma)
    return sh, tuple(arrays[i] for i in present)


def _fixed_shard_map(arrays, in_specs, out_specs, mesh, check_vma, fn):
    assert mesh is not None and in_specs is not None and out_specs is not None
    if len(in_specs) != len(arrays):
        raise ValueError(f"in_specs must have {len(arrays)} entries, got {len(in_specs)}")
    return shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=check_vma), arrays


def _resolve_impl(op_id: str, cfg: MoeRowGatherConfig, platform: str | None):
    cfg = _normalize_cfg(cfg)
    if platform is not None:
        be = Backend.ANY if platform == "xla" else (Backend.GPU if platform in ("tilelang", "cute") else cfg.backend)
        cfg = MoeRowGatherConfig(platform=platform, backend=be)
    req = cfg.platform
    gpu_be = cfg.backend in (Backend.ANY, Backend.GPU, "any", "gpu") and jax.default_backend() in ("gpu", "cuda")
    tl_ok = op_id in _TILELANG_OPS and gpu_be and _ffi_ok("tilelang") and _is_nv_gpu()
    cute_ok = op_id in _CUTE_OPS and gpu_be and _ffi_ok("cute") and _is_nv_gpu()
    if tl_ok and req in ("auto", None, "tilelang", Platform.TILELANG):
        import_module("ejkernel.kernels._tilelang.moe_row_gather")
    if cute_ok and req in ("auto", None, "cute", Platform.CUTE):
        import_module("ejkernel.kernels._cute.moe_row_scatter")
    res = detect_platform(op_id, req, prefer_tilelang=tl_ok, prefer_cute=cute_ok)
    res = Platform.XLA if ((res == Platform.TILELANG and not tl_ok) or (res == Platform.CUTE and not cute_ok)) else res
    be = (
        Backend.ANY
        if res == Platform.XLA
        else (Backend.GPU if res in (Platform.TILELANG, Platform.CUTE) else cfg.backend)
    )
    return kernel_registry.get(op_id, platform=res, backend=be)


class _MoeRowBase(Kernel[MoeRowGatherConfig, Array]):
    version = "1"

    def get_impl(self, cfg: MoeRowGatherConfig):
        return _resolve_impl(self.op_id, cfg, None)

    def heuristic_cfg(self, inv: Invocation) -> MoeRowGatherConfig:
        return MoeRowGatherConfig(platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation) -> list[MoeRowGatherConfig]:
        return [self.heuristic_cfg(inv)]


_RG_SPECS = (
    ("x", 0, None),
    ("indices", 1, None),
    ("scale", 2, None),
    ("dot_with", 3, None),
    ("out_dtype", 4, None),
    ("skip_negative", 6, False),
)
_RGS_SPECS = (
    ("y", 0, None),
    ("indices", 1, None),
    ("weights", 2, None),
    ("out_dtype", 3, None),
    ("skip_negative", 4, False),
)
_RS_SPECS = (
    ("x", 0, None),
    ("dst_indices", 1, None),
    ("num_out_rows", 2, None),
    ("scale", 3, None),
    ("dot_with", 4, None),
    ("out_dtype", 5, None),
    ("skip_negative", 6, False),
    ("valid_out_mask", 7, None),
)


class MoeRowGather(_MoeRowBase):
    """Per-row MoE dispatch gather with optional scaling and dot product (TPU Pallas, GPU TileLang, XLA)."""

    def __init__(self) -> None:
        super().__init__(op_id="moe_row_gather")

    def run(
        self,
        x,
        indices,
        scale=None,
        dot_with=None,
        out_dtype=None,
        valid_rows=None,
        skip_negative=False,
        *,
        platform=None,
        cfg,
    ):
        return _resolve_impl(self.op_id, cfg, platform)(
            x, indices, scale, dot_with, out_dtype, valid_rows, skip_negative
        )

    def heuristic_cfg_gpu(self, inv: Invocation) -> MoeRowGatherConfig:
        return _gpu_heur(
            inv,
            "tilelang",
            _RG_SPECS,
            lambda x, i, sc, dw, od, sn: (
                x is not None
                and i is not None
                and row_gather_unsupported_reason(x, i, sc, dw, od, skip_negative=bool(sn)) is None
            ),
        )

    def candidate_cfgs_gpu(self, inv: Invocation) -> list[MoeRowGatherConfig]:
        return _gpu_cands(self.heuristic_cfg_gpu(inv), "tilelang")

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu

    def create_shard_map_wrapper(
        self, x, indices, scale=None, dot_with=None, out_dtype=None, valid_rows=None, skip_negative=False, **kw
    ):
        rc, plat = _normalize_cfg(kw.get("cfg")), kw.get("platform")
        fn = lambda f: self.run(f[0], f[1], f[2], f[3], out_dtype, f[4], skip_negative, platform=plat, cfg=rc)  # noqa: E731
        args = (x, indices, scale, dot_with, valid_rows)
        return _optional_shard_map(
            args, kw["in_specs"], kw["out_specs"], kw["mesh"], kw.get("check_vma", False), fn, True
        )


class MoeRowGatherSum(_MoeRowBase):
    """Weighted gather-and-reduce MoE token combine (TPU Pallas, GPU TileLang, XLA)."""

    def __init__(self) -> None:
        super().__init__(op_id="moe_row_gather_sum")

    def run(self, y, indices, weights, out_dtype=None, skip_negative=False, *, platform=None, cfg):
        return _resolve_impl(self.op_id, cfg, platform)(y, indices, weights, out_dtype, skip_negative)

    def heuristic_cfg_gpu(self, inv: Invocation) -> MoeRowGatherConfig:
        return _gpu_heur(
            inv,
            "tilelang",
            _RGS_SPECS,
            lambda y, i, w, od, sn: (
                y is not None
                and i is not None
                and w is not None
                and row_gather_sum_unsupported_reason(y, i, w, od, skip_negative=bool(sn)) is None
            ),
        )

    def candidate_cfgs_gpu(self, inv: Invocation) -> list[MoeRowGatherConfig]:
        return _gpu_cands(self.heuristic_cfg_gpu(inv), "tilelang")

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu

    def create_shard_map_wrapper(self, y, indices, weights, out_dtype=None, skip_negative=False, **kw):
        rc, plat = _normalize_cfg(kw.get("cfg")), kw.get("platform")
        fn = lambda yl, il, wl: self.run(yl, il, wl, out_dtype, skip_negative, platform=plat, cfg=rc)  # noqa: E731
        return _fixed_shard_map(
            (y, indices, weights), kw["in_specs"], kw["out_specs"], kw["mesh"], kw.get("check_vma", False), fn
        )


class MoeRowGatherQuantized(_MoeRowBase):
    """Per-row gather of int8 codes together with fp32 row scales (Pallas TPU + XLA)."""

    def __init__(self) -> None:
        super().__init__(op_id="moe_row_gather_quantized")

    def run(self, codes, scale, indices, *, platform=None, cfg):
        return _resolve_impl(self.op_id, cfg, platform)(codes, scale, indices)

    def create_shard_map_wrapper(self, codes, scale, indices, **kw):
        rc, plat = _normalize_cfg(kw.get("cfg")), kw.get("platform")
        fn = lambda c, s, i: self.run(c, s, i, platform=plat, cfg=rc)  # noqa: E731
        return _fixed_shard_map(
            (codes, scale, indices), kw["in_specs"], kw["out_specs"], kw["mesh"], kw.get("check_vma", False), fn
        )


class MoeRowGatherSumPacked(_MoeRowBase):
    """Weighted gather-sum over paired-packed int32 bfloat16 rows (Pallas TPU + XLA)."""

    def __init__(self) -> None:
        super().__init__(op_id="moe_row_gather_sum_packed")

    def run(
        self, packed, indices, weights, hidden, pair_width, out_dtype=None, skip_negative=False, *, platform=None, cfg
    ):
        return _resolve_impl(self.op_id, cfg, platform)(
            packed, indices, weights, hidden, pair_width, out_dtype, skip_negative
        )

    def create_shard_map_wrapper(
        self, packed, indices, weights, hidden, pair_width, out_dtype=None, skip_negative=False, **kw
    ):
        rc, plat = _normalize_cfg(kw.get("cfg")), kw.get("platform")
        fn = lambda p, i, w: self.run(p, i, w, hidden, pair_width, out_dtype, skip_negative, platform=plat, cfg=rc)  # noqa: E731
        return _fixed_shard_map(
            (packed, indices, weights), kw["in_specs"], kw["out_specs"], kw["mesh"], kw.get("check_vma", False), fn
        )


class MoeRowScatter(_MoeRowBase):
    """Token-stationary MoE scatter with optional scaling, fused dot, and padding zeroing (CuTe SM100, XLA)."""

    def __init__(self) -> None:
        super().__init__(op_id="moe_row_scatter")

    def run(
        self,
        x,
        dst_indices,
        num_out_rows,
        scale=None,
        dot_with=None,
        out_dtype=None,
        skip_negative=False,
        valid_out_mask=None,
        *,
        platform=None,
        cfg,
    ):
        args = (x, dst_indices, num_out_rows, scale, dot_with, out_dtype, skip_negative, valid_out_mask)
        return _resolve_impl(self.op_id, cfg, platform)(*args)

    def heuristic_cfg_gpu(self, inv: Invocation) -> MoeRowGatherConfig:
        def _chk(x, d, no, sc, dw, od, sn, vm):
            if x is None or d is None or no is None:
                return False
            return (
                row_scatter_unsupported_reason(x, d, int(no), sc, dw, od, skip_negative=bool(sn), valid_out_mask=vm)
                is None
            )

        return _gpu_heur(inv, "cute", _RS_SPECS, _chk)

    def candidate_cfgs_gpu(self, inv: Invocation) -> list[MoeRowGatherConfig]:
        return _gpu_cands(self.heuristic_cfg_gpu(inv), "cute")

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu

    def create_shard_map_wrapper(
        self,
        x,
        dst_indices,
        num_out_rows,
        scale=None,
        dot_with=None,
        out_dtype=None,
        skip_negative=False,
        valid_out_mask=None,
        **kw,
    ):
        rc, plat, n_out = _normalize_cfg(kw.get("cfg")), kw.get("platform"), int(num_out_rows)
        fn = lambda f: self.run(f[0], f[1], n_out, f[2], f[3], out_dtype, skip_negative, f[4], platform=plat, cfg=rc)  # noqa: E731
        args = (x, dst_indices, scale, dot_with, valid_out_mask)
        return _optional_shard_map(args, kw["in_specs"], kw["out_specs"], kw["mesh"], kw.get("check_vma", False), fn)


def _make_executor(cache_name: str):
    pol = AutotunePolicy(
        allow_autotune=False,
        cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
        validate_backward=False,
    )
    return Executor(
        ConfigSelectorChain(
            cache=ConfigCache(),
            policy=pol,
            tuner=Tuner(warmup=1, iters=5),
            persistent=PersistentCache(cache_name, cfg_type=MoeRowGatherConfig),
        )
    )


_moe_row_gather_executor = _make_executor("moe-row-gather")
_moe_row_gather_sum_executor = _make_executor("moe-row-gather-sum")
_moe_row_gather_quantized_executor = _make_executor("moe-row-gather-quantized")
_moe_row_gather_sum_packed_executor = _make_executor("moe-row-gather-sum-packed")
_moe_row_scatter_executor = _make_executor("moe-row-scatter")


def _call_exec(ex, op, args: tuple, platform, cfg, mesh, in_specs, out_specs):
    platform = _resolve_platform_override(platform, cfg)
    m = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    kw = dict(platform=platform, method=m, mesh=mesh, in_specs=in_specs, out_specs=out_specs, _cfg=cfg)
    return ex(op, *args, **kw)


def moe_row_gather(
    x,
    indices,
    scale=None,
    dot_with=None,
    out_dtype=None,
    valid_rows=None,
    skip_negative: bool = False,
    *,
    platform: _Plat = None,
    cfg=None,
    mesh=None,
    in_specs=None,
    out_specs=None,
) -> tuple[Array, Array | None]:
    """Gather rows ``out[i] = scale[i] * x[indices[i]]`` and optional dot product ``<x[indices[i]], dot_with[i]>``."""
    args = (x, indices, scale, dot_with, out_dtype, valid_rows, skip_negative)
    return _call_exec(_moe_row_gather_executor, MoeRowGather(), args, platform, cfg, mesh, in_specs, out_specs)


def moe_row_gather_sum(
    y,
    indices,
    weights,
    out_dtype=None,
    skip_negative: bool = False,
    *,
    platform: _Plat = None,
    cfg=None,
    mesh=None,
    in_specs=None,
    out_specs=None,
) -> Array:
    """Gather and combine ``out[t] = sum_j weights[t, j] * y[indices[t, j]]`` in fp32."""
    args = (y, indices, weights, out_dtype, skip_negative)
    return _call_exec(_moe_row_gather_sum_executor, MoeRowGatherSum(), args, platform, cfg, mesh, in_specs, out_specs)


def moe_row_gather_quantized(
    codes, scale, indices, *, platform: _Plat = None, cfg=None, mesh=None, in_specs=None, out_specs=None
) -> tuple[Array, Array]:
    """Gather quantized int8 code rows together with their fp32 row scales."""
    args = (codes, scale, indices)
    return _call_exec(
        _moe_row_gather_quantized_executor, MoeRowGatherQuantized(), args, platform, cfg, mesh, in_specs, out_specs
    )


def moe_row_gather_sum_packed(
    packed,
    indices,
    weights,
    hidden: int,
    pair_width: int,
    out_dtype=None,
    skip_negative: bool = False,
    *,
    platform: _Plat = None,
    cfg=None,
    mesh=None,
    in_specs=None,
    out_specs=None,
) -> Array:
    """Weighted gather-sum over bfloat16 rows stored in paired-packed int32 layout."""
    args = (packed, indices, weights, hidden, pair_width, out_dtype, skip_negative)
    return _call_exec(
        _moe_row_gather_sum_packed_executor, MoeRowGatherSumPacked(), args, platform, cfg, mesh, in_specs, out_specs
    )


def moe_row_scatter(
    x,
    dst_indices,
    num_out_rows: int,
    scale=None,
    dot_with=None,
    out_dtype=None,
    skip_negative: bool = False,
    valid_out_mask=None,
    *,
    platform: _Plat = None,
    cfg=None,
    mesh=None,
    in_specs=None,
    out_specs=None,
) -> tuple[Array, Array | None]:
    """Token-stationary MoE scatter ``out[dst[t, j]] = scale[t, j] * x[t]`` and optional ``dot[t, j]``."""
    args = (x, dst_indices, int(num_out_rows), scale, dot_with, out_dtype, skip_negative, valid_out_mask)
    return _call_exec(_moe_row_scatter_executor, MoeRowScatter(), args, platform, cfg, mesh, in_specs, out_specs)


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
