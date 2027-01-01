# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang GPU registry entry, TVM-FFI dispatch, and exact ``custom_vjp`` for MoE group top-k routing."""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.moe_group_topk_select import moe_group_topk_select_xla, validate_moe_group_topk_select_args
from . import _kernel as _k
from ._kernel import TILELANG_MAX_EXPERTS, TILELANG_MAX_GROUPS, TILELANG_MAX_K

_FLAGS_IEEE = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FLAGS_FAST = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", "--use_fast_math")
_F16 = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_DT = _F16 | frozenset({jnp.dtype(jnp.float32)})
_PCACHE, _CCACHE, _LOCK = {}, {}, threading.Lock()


def _ffi(pk: tuple, tok: int, mk, out_sd, dt):
    ck = (pk, int(tok))
    with _LOCK:
        if (fn := _CCACHE.get(ck)) is not None:
            return fn
        if (p := _PCACHE.get(pk)) is None:
            _PCACHE[pk] = p = mk()
        fl = _FLAGS_FAST if jnp.dtype(dt) in _F16 else _FLAGS_IEEE
        _CCACHE[ck] = fn = build_tilelang_call(p, output_shape_dtype=out_sd, compile_flags=fl)
        return fn


def _fwd_call(gl, bbuf, cfg, aux: bool):
    tok, (ki, sfn, bm, ng, tg, gk, gs, norm, sc, eps, w, exp) = int(gl.shape[0]), cfg
    at, ak, sd = (tok if aux else 1), (ki if aux else 1), jax.ShapeDtypeStruct
    pk = ("f", exp, ki, sfn, bm, ng, tg, gk, gs, norm, sc, eps, str(gl.dtype), str(bbuf.dtype), w, aux)
    out = (sd((tok, ki), jnp.float32), sd((tok, ki), jnp.int32), sd((at, ak), jnp.float32), sd((at,), jnp.int32))
    args = (exp, ki, sfn, bm, ng, tg, gk, gs, norm, sc, eps, gl.dtype, bbuf.dtype, w, aux)
    return _ffi(pk, tok, lambda: _k.make_moe_group_topk_select_fwd_prim_func(*args), out, gl.dtype)(gl, bbuf)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _core(gl: jax.Array, bbuf: jax.Array, cfg: tuple) -> tuple[jax.Array, jax.Array]:
    return _fwd_call(gl, bbuf, cfg, False)[:2]


def _core_fwd(gl: jax.Array, bbuf: jax.Array, cfg: tuple):
    w, idx, aux_r, aux_e = _fwd_call(gl, bbuf, cfg, True)
    return (w, idx), (gl if cfg[1] == "softmax" else jnp.empty((1, 1), dtype=gl.dtype), idx, aux_r, aux_e)


def _core_bwd(cfg: tuple, res, ct):
    ki, sfn, _, _, _, _, _, norm, sc, eps, w, exp = cfg
    lres, idx, aux_r, aux_e = res
    tok, ldt = int(idx.shape[0]), lres.dtype
    pk, out = ("b", exp, ki, sfn, norm, sc, eps, str(ldt), w), jax.ShapeDtypeStruct((tok, exp), ldt)
    mk = lambda: _k.make_moe_group_topk_select_bwd_prim_func(exp, ki, sfn, norm, sc, eps, ldt, w)  # noqa: E731
    return _ffi(pk, tok, mk, out, ldt)(lres, ct[0].astype(jnp.float32), idx, aux_r, aux_e), None


_core.defvjp(_core_fwd, _core_bwd)


@kernel_registry.register("moe_group_topk_select", Platform.TILELANG, Backend.GPU, priority=20)
def moe_group_topk_select_tilelang(
    gate_logits,
    e_score_correction_bias=None,
    *,
    norm_topk_prob=True,
    routed_scaling_factor=1.0,
    norm_eps=1e-20,
    num_warps=None,
    **kw,
) -> tuple[jax.Array, jax.Array]:
    """Execute fused MoE group top-k selection on GPU via TileLang (falling back cleanly to XLA)."""
    sfn, gs = str(kw.get("score_fn", "sigmoid")), str(kw.get("group_score", "topk_sum"))
    tok, exp, ki, ng, tg, gk, bm = validate_moe_group_topk_select_args(gate_logits, e_score_correction_bias, **kw)
    ldt = jnp.dtype(gate_logits.dtype)
    ok = (
        has_tilelang_ffi_support() and exp <= TILELANG_MAX_EXPERTS and ki <= TILELANG_MAX_K and ng <= TILELANG_MAX_GROUPS
    )
    ok = ok and ldt in _DT and _k.select_vec_width(exp, ldt) > 1
    ok = ok and (not (ng > 1 and min(tg, ng) < ng) or gs == "max" or min(gk, exp // ng) <= 2)
    ok = ok and (e_score_correction_bias is None or jnp.dtype(e_score_correction_bias.dtype) in _DT)
    if not ok:
        xkw = dict(**kw, norm_topk_prob=norm_topk_prob, routed_scaling_factor=routed_scaling_factor, norm_eps=norm_eps)
        return moe_group_topk_select_xla(gate_logits, e_score_correction_bias, **xkw)
    if tok == 0:
        return gate_logits[:, :ki].astype(jnp.float32) * 0.0, jnp.empty((0, ki), dtype=jnp.int32)
    b_in = e_score_correction_bias.reshape(1, exp) if bm == 1 else e_score_correction_bias
    bbuf = jnp.empty((1, 1), dtype=jnp.float32) if bm == 0 else jax.lax.stop_gradient(b_in)
    w = max(1, min(8, int(num_warps))) if num_warps is not None else (1 if (tok <= 148 or exp <= 128) else 4)
    cfg = (ki, sfn, bm, ng, tg, gk, gs, bool(norm_topk_prob), float(routed_scaling_factor), float(norm_eps), w, exp)
    return _core(gate_logits, bbuf, cfg)


moe_group_topk_select = moe_group_topk_select_tilelang
__all__ = (
    "TILELANG_MAX_EXPERTS",
    "TILELANG_MAX_GROUPS",
    "TILELANG_MAX_K",
    "moe_group_topk_select",
    "moe_group_topk_select_tilelang",
)
