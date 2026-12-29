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

"""JAX TVM-FFI glue and exact ``custom_vjp`` for TileLang MoE group top-k routing."""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ..._xla.moe_group_topk_select._xla_impl_fwd import validate_moe_group_topk_select_args
from ._kernel import (
    TILELANG_MAX_EXPERTS,
    TILELANG_MAX_GROUPS,
    TILELANG_MAX_K,
    make_moe_group_topk_select_bwd_prim_func,
    make_moe_group_topk_select_fwd_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", "--use_fast_math")
_LOW_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})

_FWD_PRIM_CACHE: dict[tuple, object] = {}
_FWD_CACHE: dict[tuple, callable] = {}
_BWD_PRIM_CACHE: dict[tuple, object] = {}
_BWD_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _compile_flags_for_dtype(dtype) -> tuple[str, ...]:
    """Use ``--use_fast_math`` (SFU ``ex2.approx``/``rcp.approx``) for fp16/bf16; IEEE-exact for fp32."""
    return _FAST_MATH_COMPILE_FLAGS if jnp.dtype(dtype) in _LOW_PREC_DTYPES else _DEFAULT_COMPILE_FLAGS


def _resolve_num_warps(tokens: int, experts: int, requested: int | None) -> int:
    """Choose warp count per CTA from measured B300 SM100 sweeps.

    1 warp/CTA wins for small decode batches (``tokens <= 148``) and
    ``experts <= 128`` (Nemotron 3.5); 4 warps/CTA wins for ``experts >= 256``
    (Qwen3.5 4.2x over W=2, Kimi-K3, Qwen4-MoE/Exp). Never selects W=2.
    """
    if requested is not None:
        return max(1, min(8, int(requested)))
    if int(tokens) <= 148 or int(experts) <= 128:
        return 1
    return 4


def _get_fwd_ffi(
    *,
    tokens: int,
    experts: int,
    k: int,
    score_fn: str,
    bias_mode: int,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: str,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float,
    logits_dtype,
    bias_dtype,
    num_warps: int,
    save_aux: bool,
):
    """Build or retrieve the cached TileLang forward FFI callable."""
    prim_key = (
        int(experts),
        int(k),
        str(score_fn),
        int(bias_mode),
        int(n_group),
        int(topk_group),
        int(group_topk_k),
        str(group_score),
        bool(norm_topk_prob),
        float(routed_scaling_factor),
        float(norm_eps),
        str(jnp.dtype(logits_dtype)),
        str(jnp.dtype(bias_dtype)),
        int(num_warps),
        bool(save_aux),
    )
    call_key = (prim_key, int(tokens))
    with _LOCK:
        cached = _FWD_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_group_topk_select_fwd_prim_func(
                tokens=tokens,
                experts=experts,
                k=k,
                score_fn=score_fn,
                bias_mode=bias_mode,
                n_group=n_group,
                topk_group=topk_group,
                group_topk_k=group_topk_k,
                group_score=group_score,
                norm_topk_prob=norm_topk_prob,
                routed_scaling_factor=routed_scaling_factor,
                norm_eps=norm_eps,
                logits_dtype=logits_dtype,
                bias_dtype=bias_dtype,
                num_warps=num_warps,
                save_aux=save_aux,
            )
            _FWD_PRIM_CACHE[prim_key] = prim
        aux_t = int(tokens) if save_aux else 1
        aux_k = int(k) if save_aux else 1
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((tokens, k), jnp.float32),
                jax.ShapeDtypeStruct((tokens, k), jnp.int32),
                jax.ShapeDtypeStruct((aux_t, aux_k), jnp.float32),
                jax.ShapeDtypeStruct((aux_t,), jnp.int32),
            ),
            compile_flags=_compile_flags_for_dtype(logits_dtype),
        )
        _FWD_CACHE[call_key] = ffi
        return ffi


def _get_bwd_ffi(
    *,
    tokens: int,
    experts: int,
    k: int,
    score_fn: str,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float,
    logits_dtype,
    num_warps: int,
):
    """Build or retrieve the cached TileLang backward FFI callable."""
    prim_key = (
        int(experts),
        int(k),
        str(score_fn),
        bool(norm_topk_prob),
        float(routed_scaling_factor),
        float(norm_eps),
        str(jnp.dtype(logits_dtype)),
        int(num_warps),
    )
    call_key = (prim_key, int(tokens))
    with _LOCK:
        cached = _BWD_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_group_topk_select_bwd_prim_func(
                tokens=tokens,
                experts=experts,
                k=k,
                score_fn=score_fn,
                norm_topk_prob=norm_topk_prob,
                routed_scaling_factor=routed_scaling_factor,
                norm_eps=norm_eps,
                logits_dtype=logits_dtype,
                num_warps=num_warps,
            )
            _BWD_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((tokens, experts), logits_dtype),
            compile_flags=_compile_flags_for_dtype(logits_dtype),
        )
        _BWD_CACHE[call_key] = ffi
        return ffi


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(2, 14)))
def _moe_group_topk_select_core(
    gate_logits: jax.Array,
    bias_buf: jax.Array,
    k: int,
    score_fn: str,
    bias_mode: int,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: str,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float,
    num_warps: int,
    experts: int,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable TileLang core; ``bias_buf`` is detached via ``stop_gradient``."""
    tokens = int(gate_logits.shape[0])
    ffi = _get_fwd_ffi(
        tokens=tokens,
        experts=experts,
        k=k,
        score_fn=score_fn,
        bias_mode=bias_mode,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score=group_score,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        logits_dtype=gate_logits.dtype,
        bias_dtype=bias_buf.dtype,
        num_warps=num_warps,
        save_aux=False,
    )
    out_w, out_i, _, _ = ffi(gate_logits, bias_buf)
    return out_w, out_i


def _moe_group_topk_select_fwd(
    gate_logits: jax.Array,
    bias_buf: jax.Array,
    k: int,
    score_fn: str,
    bias_mode: int,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: str,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float,
    num_warps: int,
    experts: int,
):
    tokens = int(gate_logits.shape[0])
    ffi = _get_fwd_ffi(
        tokens=tokens,
        experts=experts,
        k=k,
        score_fn=score_fn,
        bias_mode=bias_mode,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score=group_score,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        logits_dtype=gate_logits.dtype,
        bias_dtype=bias_buf.dtype,
        num_warps=num_warps,
        save_aux=True,
    )
    out_w, out_i, aux_raw, aux_elig = ffi(gate_logits, bias_buf)
    logits_res = gate_logits if score_fn == "softmax" else jnp.empty((1, 1), dtype=gate_logits.dtype)
    return (out_w, out_i), (logits_res, out_i, aux_raw, aux_elig)


def _moe_group_topk_select_bwd(
    k: int,
    score_fn: str,
    bias_mode: int,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: str,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float,
    num_warps: int,
    experts: int,
    residual,
    ct,
):
    _ = (bias_mode, n_group, topk_group, group_topk_k, group_score)
    logits_res, topk_indices, aux_raw, aux_elig = residual
    tokens = int(topk_indices.shape[0])
    logits_dtype = logits_res.dtype
    ct_weights, _ = ct
    ct_w_f32 = ct_weights.astype(jnp.float32)

    bwd_ffi = _get_bwd_ffi(
        tokens=tokens,
        experts=experts,
        k=k,
        score_fn=score_fn,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        logits_dtype=logits_dtype,
        num_warps=num_warps,
    )
    d_logits = bwd_ffi(logits_res, ct_w_f32, topk_indices, aux_raw, aux_elig)
    return d_logits, None


_moe_group_topk_select_core.defvjp(_moe_group_topk_select_fwd, _moe_group_topk_select_bwd)


def moe_group_topk_select_tilelang(
    gate_logits: jax.Array,
    e_score_correction_bias: jax.Array | None = None,
    *,
    k: int = 1,
    score_fn: str = "sigmoid",
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    group_score: str = "topk_sum",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
    num_warps: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Execute fused MoE group top-k selection on GPU via one TileLang kernel."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("TileLang TVM-FFI support is unavailable for moe_group_topk_select.")

    tokens, experts, k_int, n_group_int, topk_group_int, group_topk_k_int, bias_mode = (
        validate_moe_group_topk_select_args(
            gate_logits,
            e_score_correction_bias,
            k=k,
            score_fn=score_fn,
            n_group=n_group,
            topk_group=topk_group,
            group_topk_k=group_topk_k,
            group_score=group_score,
        )
    )

    if experts > TILELANG_MAX_EXPERTS:
        raise EjkernelRuntimeError(
            f"tile-lang moe_group_topk_select supports experts <= {TILELANG_MAX_EXPERTS}, got {experts}."
        )
    if k_int > TILELANG_MAX_K:
        raise EjkernelRuntimeError(f"tile-lang moe_group_topk_select supports k <= {TILELANG_MAX_K}, got {k_int}.")
    if n_group_int > TILELANG_MAX_GROUPS:
        raise EjkernelRuntimeError(
            f"tile-lang moe_group_topk_select supports n_group <= {TILELANG_MAX_GROUPS}, got {n_group_int}."
        )

    if jnp.dtype(gate_logits.dtype) not in _SUPPORTED_DTYPES:
        raise EjkernelRuntimeError(
            f"tile-lang moe_group_topk_select supports float16/bfloat16/float32 gate_logits, got {gate_logits.dtype}."
        )
    if e_score_correction_bias is not None and jnp.dtype(e_score_correction_bias.dtype) not in _SUPPORTED_DTYPES:
        raise EjkernelRuntimeError(
            "tile-lang moe_group_topk_select supports float16/bfloat16/float32 e_score_correction_bias, "
            f"got {e_score_correction_bias.dtype}."
        )

    if tokens == 0:
        return (
            gate_logits[:, :k_int].astype(jnp.float32) * 0.0,
            jnp.empty((0, k_int), dtype=jnp.int32),
        )

    if bias_mode == 0:
        bias_buf = jnp.empty((1, 1), dtype=jnp.float32)
    elif bias_mode == 1:
        assert e_score_correction_bias is not None
        bias_buf = jax.lax.stop_gradient(e_score_correction_bias.reshape(1, experts))
    else:
        assert e_score_correction_bias is not None
        bias_buf = jax.lax.stop_gradient(e_score_correction_bias)

    warps = _resolve_num_warps(tokens, experts, num_warps)
    return _moe_group_topk_select_core(
        gate_logits,
        bias_buf,
        k_int,
        str(score_fn),
        int(bias_mode),
        n_group_int,
        topk_group_int,
        group_topk_k_int,
        str(group_score),
        bool(norm_topk_prob),
        float(routed_scaling_factor),
        float(norm_eps),
        warps,
        experts,
    )


__all__ = (
    "TILELANG_MAX_EXPERTS",
    "TILELANG_MAX_GROUPS",
    "TILELANG_MAX_K",
    "moe_group_topk_select_tilelang",
)
