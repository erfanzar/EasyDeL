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

"""Forward, backward (``dlhs``/``drhs``/down-bwd), tile policy, and ``custom_vjp`` for CuTe grouped matmul."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp

from .._sm100_utils import build_cute_tvm_ffi_call, get_persistent_num_sms, require_cutlass_sm100
from ._cute_kernels import (
    CuteGatedActBwdKernel,
    CuteGatedActFwdKernel,
    CuteGmmDownBwdFusedKernel,
    CuteGmmDrhsKernel,
    CuteGmmFwdKernel,
    _normalize_cute_fuse_act,
    _normalize_dh_act_bwd,
    has_blackwell_cute_gmm_support,
)

LutFn = Callable[[int, int, int], tuple[int, int, int] | None]
_GELU_SQRT_2_OVER_PI, _GELU_CUBIC_COEFF = math.sqrt(2.0 / math.pi), 0.044715
_SD, _BF16, _I32, _F32 = jax.ShapeDtypeStruct, jnp.bfloat16, jnp.int32, jnp.float32


@dataclass(frozen=True)
class CuteGmmTileSpec:
    """Deterministic Blackwell SM100+ tile and pipeline specification."""

    use_2cta: bool
    bm_tile: int
    bn_tile: int
    bk: int
    ab_stages: int
    acc_stages: int
    panel_m: int = 8
    dynamic_sched: bool = True
    cluster_n: int = 1


def _spec(use_2cta: bool, bm: int, bn: int, ab_s: int, acc_s: int, cn: int = 1) -> CuteGmmTileSpec:
    return CuteGmmTileSpec(use_2cta, bm, bn, 64, ab_s, acc_s, 8, True, cn if use_2cta else 1)


def _ffi(kobj, in_specs, out_specs, tag: str, *, unwrap: bool = False):
    return build_cute_tvm_ffi_call(
        kobj, in_specs=in_specs, out_specs=out_specs, tag=tag, prefix="ejkernel_cute_gmm", unwrap_single_output=unwrap
    )


def _resolve_tiling_hint(tiling: tuple[int, int, int] | LutFn | None, m: int, k: int, n: int):
    resolved = tiling(m, k, n) if callable(tiling) else tiling
    if resolved is None:
        return None
    tm, tk, tn = (int(v) for v in resolved)
    return (tm, tk, tn) if (tm > 0 and tk > 0 and tn > 0) else None


def _tile_spec_from_hint(tiling: tuple[int, int, int] | None, cn: int) -> CuteGmmTileSpec | None:
    if tiling is None:
        return None
    tm, _, tn = tiling
    if tn == 128:
        return _spec(False, 128, 128, 6, 4) if tm == 128 else _spec(True, 256, 128, 8, 4, cn)
    if tn == 192:
        return _spec(True, 256, 192, 6, 2, cn)
    if tn >= 256:
        return _spec(False, 128, 256, 4, 2) if tm == 128 else _spec(True, 256, 256, 6, 2, cn)
    return None


def _select_fwd_tile(m: int, k: int, n: int, num_groups: int, tiling=None, *, transpose_rhs=False, cluster_n=1):
    """Deterministically select a zero-spill Blackwell SM100+ tile spec for FWD/dLHS."""
    del m, k, num_groups, transpose_rhs
    cn = int(cluster_n)
    if (h := _tile_spec_from_hint(tiling, cn)) is not None:
        return h
    if n == 128:
        return _spec(True, 256, 128, 8, 4, cn)
    p256, p192 = ((n + 255) // 256) * 256, ((n + 191) // 192) * 192
    return _spec(True, 256, 192, 6, 2, cn) if p192 * 112 < p256 * 100 else _spec(True, 256, 256, 6, 2, cn)


def _select_drhs_tile(m: int, k: int, n: int, num_groups: int, *, transpose_rhs=False, tiling=None, cluster_n=1):
    """Deterministically select a zero-spill Blackwell SM100+ tile spec for ``drhs``."""
    dm, dn = (n, k) if transpose_rhs else (k, n)
    avg, cn = float(m) / float(max(1, num_groups)), int(cluster_n)
    if (h := _tile_spec_from_hint(tiling, cn)) is not None:
        return h
    if dn < 256:
        return _spec(True, 256, 192, 6, 2, cn) if dn == 192 else _spec(True, 256, 128, 8, 4, cn)
    if not ((dm >= 1024 and avg >= 1024.0) or (dm >= 256 and avg > 1024.0)):
        return _spec(False, 128, 256, 4, 2)
    p128, p192, p256 = ((dn + 127) // 128) * 128, ((dn + 191) // 192) * 192, ((dn + 255) // 256) * 256
    if avg >= 16384.0 and p128 * 106 <= p256 * 100:
        return _spec(True, 256, 128, 8, 4, cn)
    return (
        _spec(True, 256, 192, 6, 2, cn) if dn <= 2048 and p192 * 115 <= p256 * 100 else _spec(True, 256, 256, 6, 2, cn)
    )


def _select_down_bwd_fused_reg_reconfig(k: int, n: int) -> bool:
    return int(n) >= 1536 and int(k) >= 2048


def _apply_fuse_act_jax(x: jax.Array, fuse_act: str) -> jax.Array:
    """Apply supported FP32 fused activations in JAX."""
    xf = x.astype(_F32)
    if fuse_act == "relu2":
        return jnp.square(jnp.maximum(xf, 0.0))
    if fuse_act in ("silu", "gelu"):
        return jax.nn.silu(xf) if fuse_act == "silu" else jax.nn.gelu(xf, approximate=True)
    if fuse_act in ("swiglu", "geglu"):
        g, u = jnp.split(xf, 2, axis=-1)
        return (jax.nn.silu(g) if fuse_act == "swiglu" else jax.nn.gelu(g, approximate=True)) * u
    raise ValueError(f"Unsupported fuse_act: {fuse_act!r}")


def _gelu_val_and_grad(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    t = jnp.tanh(_GELU_SQRT_2_OVER_PI * (x + _GELU_CUBIC_COEFF * x * x * x))
    dg = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_CUBIC_COEFF * x * x)
    return 0.5 * x * (1.0 + t), dg


def _fuse_act_bwd_from_pre_jax(pre: jax.Array, dout: jax.Array, fuse_act: str) -> jax.Array:
    """Compute exact FP32 pre-activation gradient ``dL/d(pre)`` for supported ``fuse_act``."""
    pf, df = pre.astype(_F32), dout.astype(_F32)
    if fuse_act == "relu2":
        return df * (2.0 * jnp.maximum(pf, 0.0))
    if fuse_act == "silu":
        s = jax.nn.sigmoid(pf)
        return df * s * (1.0 + pf * (1.0 - s))
    if fuse_act == "gelu":
        return df * _gelu_val_and_grad(pf)[1]
    if fuse_act in ("swiglu", "geglu"):
        g, u = jnp.split(pf, 2, axis=-1)
        if fuse_act == "swiglu":
            s = jax.nn.sigmoid(g)
            return jnp.concatenate([df * u * s * (1.0 + g * (1.0 - s)), df * g * s], axis=-1)
        gg, dg = _gelu_val_and_grad(g)
        return jnp.concatenate([df * u * dg, df * gg], axis=-1)
    raise ValueError(f"Unsupported fuse_act for CuTe backward: {fuse_act!r}")


def _gated_act_dispatch(is_bwd: bool, pre: jax.Array, dout, fuse_act: str, group_sizes) -> jax.Array:
    kcls = CuteGatedActBwdKernel if is_bwd else CuteGatedActFwdKernel
    db = (dout if dout.dtype == _BF16 else dout.astype(_BF16)) if is_bwd else None
    if is_bwd:
        dim_ok = (
            db.ndim == 2
            and pre.shape == (int(db.shape[0]), 2 * int(db.shape[1]))
            and int(db.shape[1]) >= 8
            and not (int(db.shape[1]) % 8)
        )
    else:
        dim_ok = not (int(pre.shape[1]) % 16)
    ok = kcls and has_blackwell_cute_gmm_support() and fuse_act in ("swiglu", "geglu")
    if not (ok and pre.ndim == 2 and pre.dtype == _BF16 and int(pre.shape[0]) > 0 and dim_ok):
        fn = _fuse_act_bwd_from_pre_jax(pre, dout, fuse_act) if is_bwd else _apply_fuse_act_jax(pre, fuse_act)
        return fn.astype(_BF16)
    mr, ic, sms, msk = int(pre.shape[0]), int(pre.shape[1]) // 2, get_persistent_num_sms(), group_sizes is not None
    gs = jnp.asarray(group_sizes, dtype=_I32) if msk else jnp.zeros((1,), dtype=_I32)
    psd, osd, gsd = _SD((mr, 2 * ic), _BF16), _SD((mr, ic), _BF16), _SD((int(gs.shape[0]),), _I32)
    kobj = kcls(fuse_act=fuse_act, masked=msk, num_sms=sms)
    tag = f"gated_{('mbwd' if msk else 'bwd') if is_bwd else ('mfwd' if msk else 'fwd')}_{fuse_act}_sm{sms}"
    if is_bwd:
        return _ffi(kobj, (psd, osd, gsd), (psd,), tag, unwrap=True)(pre, db, gs)
    return _ffi(kobj, (psd, gsd), (osd,), tag, unwrap=True)(pre, gs)


def grouped_matmul_cute_gated_act_fwd(pre: jax.Array, fuse_act: str, *, group_sizes=None) -> jax.Array:
    """Apply persistent 128-bit Blackwell CuTe SwiGLU/GeGLU forward when eligible, else JAX."""
    return _gated_act_dispatch(False, pre, None, fuse_act, group_sizes)


@jax.named_scope("ejk_grouped_matmul_cute_gated_act_bwd")
def grouped_matmul_cute_gated_act_bwd(pre: jax.Array, dout: jax.Array, fuse_act: str, *, group_sizes=None) -> jax.Array:
    """Apply persistent 128-bit Blackwell CuTe SwiGLU/GeGLU backward when eligible, else JAX."""
    return _gated_act_dispatch(True, pre, dout, fuse_act, group_sizes)


def _build_gmm(kcls, kind: str, spec: CuteGmmTileSpec, opts: dict, rc: bool, extra: str, **kextra):
    dyn = spec.dynamic_sched if opts.get("dynamic_sched") is None else bool(opts["dynamic_sched"])
    pm = spec.panel_m if opts.get("panel_m") is None else max(1, int(opts["panel_m"]))
    kw = {**asdict(spec), "panel_m": pm, "dynamic_sched": dyn, "use_reg_reconfig": bool(rc), **kextra}
    kobj = kcls(num_sms=get_persistent_num_sms(), **kw)
    # Keep the FFI cache distinct from kernels with relaxed slot reuse.
    scheduler = "dyn1_release" if dyn else "dyn0"
    tag = (
        f"{kind}_c{kobj.cluster_m}x{kobj.cluster_n}_bm{spec.bm_tile}_bn{spec.bn_tile}"
        f"_s{spec.ab_stages}_a{spec.acc_stages}_pm{pm}_{scheduler}_rc{int(bool(rc))}_{extra}_sm{kobj.grid_ctas}"
    )
    return kobj, tag


def _fwd_work_specs(m: int, n: int, g: int, spec: CuteGmmTileSpec, cn: int):
    nnw = ((n + spec.bn_tile - 1) // spec.bn_tile + cn - 1) // cn
    mmt = max(1, ((m + spec.bm_tile - 1) // spec.bm_tile) + g)
    return _SD((mmt,), _I32), _SD((max(1, mmt * nnw),), _I32), _SD((4,), _I32)


@jax.named_scope("ejk_grouped_matmul_cute_fwd")
def grouped_matmul_cute_fwd(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array, **opts) -> jax.Array:
    """Execute the persistent Blackwell SM100+ CuTe grouped matmul forward/``dlhs`` kernel."""
    tr, fuse_act = bool(opts.get("transpose_rhs", False)), opts.get("fuse_act")
    rc, pp = bool(opts.get("use_reg_reconfig", False)), bool(opts.get("prepack_epi", False))
    canonical_act, act_mode, is_gated = _normalize_cute_fuse_act(fuse_act)
    if act_mode < 0:
        raise ValueError(f"CuTe grouped matmul forward does not support fuse_act={fuse_act!r}.")
    if is_gated:
        gs_g = jnp.asarray(group_sizes, dtype=_I32)[: int(rhs.shape[0])]
        return grouped_matmul_cute_gated_act_fwd(
            grouped_matmul_cute_fwd(lhs, rhs, gs_g, **{**opts, "fuse_act": None}), canonical_act, group_sizes=gs_g
        )

    require_cutlass_sm100(require_tcgen05=True)
    m, k, g, n = int(lhs.shape[0]), int(lhs.shape[1]), int(rhs.shape[0]), int(rhs.shape[1] if tr else rhs.shape[2])
    spec = _select_fwd_tile(m, k, n, g, opts.get("tiling"), transpose_rhs=tr, cluster_n=int(opts.get("cluster_n", 1)))
    extra = f"pp{int(pp)}_tr{int(tr)}_{canonical_act or 'none'}"
    kobj, tag = _build_gmm(
        CuteGmmFwdKernel, "fwd", spec, opts, rc, extra, transpose_rhs=tr, fuse_act=canonical_act, prepack_epi=pp
    )
    tsd, wsd, msd = _fwd_work_specs(m, n, g, spec, kobj.cluster_n)
    in_s = (_SD((m, k), _BF16), _SD((g, n, k) if tr else (g, k, n), _BF16), _SD((g,), _I32))
    out_s = (tsd, tsd, tsd, wsd, msd, _SD((m, n), _BF16))
    return _ffi(kobj, in_s, out_s, tag)(lhs, rhs, jnp.asarray(group_sizes, dtype=_I32)[:g])[-1]


@jax.named_scope("ejk_grouped_matmul_cute_drhs")
def grouped_matmul_cute_drhs(lhs, dout, group_sizes, *, num_groups: int, **opts) -> jax.Array:
    """Execute the persistent Blackwell SM100+ CuTe weight-gradient ``drhs`` kernel."""
    require_cutlass_sm100(require_tcgen05=True)
    tr, rc = bool(opts.get("transpose_rhs", False)), bool(opts.get("use_reg_reconfig", False))
    pp = bool(opts.get("prepack_epi", True))
    m, k, n, g = int(lhs.shape[0]), int(lhs.shape[1]), int(dout.shape[1]), int(num_groups)
    spec = _select_drhs_tile(
        m, k, n, g, transpose_rhs=tr, tiling=opts.get("tiling"), cluster_n=int(opts.get("cluster_n", 1))
    )
    kobj, tag = _build_gmm(CuteGmmDrhsKernel, "drhs", spec, opts, rc, f"pp{int(pp)}_tr{int(tr)}", prepack_epi=pp)
    dm, dn = (n, k) if tr else (k, n)
    nmt = (dm + spec.bm_tile - 1) // spec.bm_tile
    nnw = ((dn + spec.bn_tile - 1) // spec.bn_tile + kobj.cluster_n - 1) // kobj.cluster_n
    gs_sd = _SD((g,), _I32)
    in_s = (_SD((m, dm), _BF16), _SD((m, dn), _BF16), gs_sd)
    out_s = (gs_sd, gs_sd, gs_sd, _SD((max(1, nmt * nnw),), _I32), _SD((4,), _I32), _SD((g, dm, dn), _BF16))
    x_in, y_in = (dout, lhs) if tr else (lhs, dout)
    return _ffi(kobj, in_s, out_s, tag)(x_in, y_in, jnp.asarray(group_sizes, dtype=_I32)[:g])[-1]


@jax.named_scope("ejk_grouped_matmul_cute_down_bwd_fused")
def grouped_matmul_cute_down_bwd_fused(
    g_sorted, wd_kernel, group_sizes, h, w_sorted, **opts
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute the fused Blackwell SM100+ MoE down-projection backward kernel."""
    require_cutlass_sm100(require_tcgen05=True)
    tr, rc_opt = bool(opts.get("transpose_rhs", True)), opts.get("use_reg_reconfig")
    dh_act, _ = _normalize_dh_act_bwd(opts.get("dh_act_bwd"))
    m, k, g = int(g_sorted.shape[0]), int(g_sorted.shape[1]), int(wd_kernel.shape[0])
    n = int(wd_kernel.shape[1] if tr else wd_kernel.shape[2])
    if tuple(h.shape) != (m, n) or tuple(w_sorted.shape) != (m,):
        raise ValueError(f"Expected h ({m}, {n}) and w_sorted ({m},), got {h.shape} and {w_sorted.shape}.")
    spec = _select_fwd_tile(m, k, n, g, opts.get("tiling"), transpose_rhs=tr, cluster_n=int(opts.get("cluster_n", 1)))
    eff_rc = _select_down_bwd_fused_reg_reconfig(k, n) if rc_opt is None else bool(rc_opt)
    extra = f"da{dh_act or 'none'}_tr{int(tr)}"
    kobj, tag = _build_gmm(
        CuteGmmDownBwdFusedKernel, "downbwd", spec, opts, eff_rc, extra, transpose_rhs=tr, dh_act_bwd=dh_act
    )
    tsd, wsd, msd = _fwd_work_specs(m, n, g, spec, kobj.cluster_n)
    h_sd, w_sd = _SD((m, n), _BF16), _SD((m,), _F32)
    in_s = (_SD((m, k), _BF16), _SD((g, n, k) if tr else (g, k, n), _BF16), _SD((g,), _I32), h_sd, w_sd)
    gs = jnp.asarray(group_sizes, dtype=_I32)[:g]
    wf = w_sorted if w_sorted.dtype == _F32 else w_sorted.astype(_F32)
    # Persistent CTAs finish in arbitrary order. Give each output-column
    # tile a disjoint stripe, then reduce the small FP32 router gradient.
    tiles = (n + spec.bn_tile - 1) // spec.bn_tile
    out_s = (tsd, tsd, tsd, wsd, msd, h_sd, h_sd, _SD((tiles * m,), _F32))
    dh, hs, partials = _ffi(kobj, in_s, out_s, tag)(g_sorted, wd_kernel, gs, h, wf)[5:]
    return dh, hs, partials.reshape(tiles, m).sum(axis=0)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _grouped_matmul_cute_vjp(lhs, rhs, group_sizes, tiling, transpose_rhs: bool, fuse_act: str | None) -> jax.Array:
    return grouped_matmul_cute_fwd(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, fuse_act=fuse_act, tiling=tiling)


def _grouped_matmul_cute_fwd_rule(lhs, rhs, group_sizes, tiling, transpose_rhs: bool, fuse_act: str | None):
    if fuse_act is None:
        out = grouped_matmul_cute_fwd(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, fuse_act=None, tiling=tiling)
        return out, (lhs, rhs, group_sizes, None)
    act_in = "relu2" if fuse_act == "relu2" else None
    saved = jax.ad_checkpoint.checkpoint_name(
        grouped_matmul_cute_fwd(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, fuse_act=act_in, tiling=tiling),
        "moe_up_fwd",
    )
    if fuse_act == "relu2":
        return saved, (lhs, rhs, group_sizes, saved)
    gs = jnp.asarray(group_sizes, dtype=_I32)[: int(rhs.shape[0])]
    out = (
        grouped_matmul_cute_gated_act_fwd(saved, fuse_act, group_sizes=gs)
        if fuse_act in ("swiglu", "geglu")
        else _apply_fuse_act_jax(saved, fuse_act).astype(_BF16)
    )
    return out, (lhs, rhs, group_sizes, saved)


def _grouped_matmul_cute_bwd_rule(tiling, transpose_rhs: bool, fuse_act: str | None, residual, dout: jax.Array):
    del tiling
    lhs, rhs, group_sizes, saved = residual
    if fuse_act is None:
        dc = dout.astype(_BF16)
    elif fuse_act == "relu2":
        dc = (dout.astype(_F32) * (2.0 * jnp.sqrt(jnp.maximum(saved.astype(_F32), 0.0)))).astype(_BF16)
    elif fuse_act in ("swiglu", "geglu"):
        gs = jnp.asarray(group_sizes, dtype=_I32)[: int(rhs.shape[0])]
        dc = grouped_matmul_cute_gated_act_bwd(saved, dout, fuse_act, group_sizes=gs)
    else:
        dc = _fuse_act_bwd_from_pre_jax(saved, dout, fuse_act).astype(_BF16)
    dlhs = grouped_matmul_cute_fwd(dc, rhs, group_sizes, transpose_rhs=not transpose_rhs, fuse_act=None, tiling=None)
    drhs = grouped_matmul_cute_drhs(lhs, dc, group_sizes, num_groups=int(rhs.shape[0]), transpose_rhs=transpose_rhs)
    return dlhs, drhs, None


_grouped_matmul_cute_vjp.defvjp(_grouped_matmul_cute_fwd_rule, _grouped_matmul_cute_bwd_rule)


def grouped_matmul_cute(lhs, rhs, group_sizes, *, tiling=None, transpose_rhs: bool = False, fuse_act=None) -> jax.Array:
    """Execute differentiable Blackwell SM100+ CuTe grouped matmul via ``jax.custom_vjp``."""
    canonical_act, act_mode, _ = _normalize_cute_fuse_act(fuse_act)
    if act_mode < 0:
        raise ValueError(f"CuTe grouped matmul does not support fuse_act={fuse_act!r}.")
    return _grouped_matmul_cute_vjp(
        lhs, rhs, jnp.asarray(group_sizes, dtype=_I32), tiling, bool(transpose_rhs), canonical_act
    )


__all__ = (
    "CuteGmmTileSpec",
    "LutFn",
    "_apply_fuse_act_jax",
    "_fuse_act_bwd_from_pre_jax",
    "_grouped_matmul_cute_vjp",
    "_resolve_tiling_hint",
    "_select_down_bwd_fused_reg_reconfig",
    "_select_drhs_tile",
    "_select_fwd_tile",
    "grouped_matmul_cute",
    "grouped_matmul_cute_down_bwd_fused",
    "grouped_matmul_cute_drhs",
    "grouped_matmul_cute_fwd",
    "grouped_matmul_cute_gated_act_bwd",
    "grouped_matmul_cute_gated_act_fwd",
)
