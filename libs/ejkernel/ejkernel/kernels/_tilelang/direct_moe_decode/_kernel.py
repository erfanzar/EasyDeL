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

"""Blackwell-SOTA zero-permute direct-indexed TileLang MoE decode kernels.

Eliminates ``repeat``, ``argsort``, ``bincount``, ``gather``, ``cumsum``, and
``unpermute`` during small-batch inference decode (``1 <= T <= 8``) by
indexing ``W_up[topk_ids[t, k]]`` and ``W_down[topk_ids[t, k]]`` directly
across bandwidth-saturating, CUDA-graph-capturable ``@T.prim_func`` kernels.

Architecture for primary row-major weights ``(E, K_in, N_out)``:
- **Register-direct 128-bit ``LDG.E.128`` 2-buffer ping-pong streaming** (when
  dimensions are tile-aligned and total elements fit int32 indexing): loads
  ``(BK, BN)`` weight tiles directly into 4-register fragments via ``T.copy``
  with a lean 2-buffer software-prefetch ping-pong (``w_f0``, ``w_f1``) —
  compiling in ~4s with zero register spills — preloads the tiny token vector
  ``X[t, :]`` once into shared memory, runs the entire K-reduction loop with
  **zero ``W_sh`` shared memory and zero CTA barriers**, and finishes with a
  single end-of-K ``T.reduce_sum(dim=0)``.
  Uses ``BN=32, BK=32, threads=128`` (64B = two 32B HBM3e/L2 sectors per row)
  for small-grid decode (doubling CTAs vs ``BN=64`` / quadrupling vs ``BN=128``
  and aligning cleanly with 64-multiple widths like ``1856`` / ``2688`` /
  ``3712``) or ``BN=64, BK=16, threads=128`` (128B full cache line) when static
  ``K * (N_out // 64) >= 444`` already fills 3+ B300 waves.
- **Single-pass fused ``split_k == 1`` kernels** eliminate separate reduction
  launches and all FP32 partial global traffic whenever ``split_k == 1``:
  1. :func:`make_moe_up_fused_act_prim_func`: fuses direct-indexed up/gate-up
     projection + optional bias + FP32 activation (``relu2``/``silu``/``gelu``
     or dual-projection ``swiglu``/``geglu`` reading ``X`` once) into one
     launch writing ``Inter[T, K, I]`` directly.
  2. :func:`make_moe_down_fused_single_prim_func`: for single-route MLPs
     (``K == 1``, e.g. shared experts and dense decode MLPs), fuses down
     projection + optional bias + ``TopkWeights[t, 0]`` scaling directly into
     one launch writing ``Out[T, H]`` — collapsing 4 launches down to 2.
- **Balanced split-K kernels** (:func:`make_moe_up_splitk_prim_func`,
  :func:`make_moe_up_reduce_act_prim_func`,
  :func:`make_moe_down_splitk_prim_func`,
  :func:`make_moe_down_reduce_combine_prim_func`) saturate all 148 B300 SMs
  for small-grid decode (``T * K * n_tiles < 592`` CTAs, including ``K == 1``
  shared experts and ``K == 6`` routed decode at ``T == 1``) using the same
  2-buffer ping-pong 128-bit ``LDG.E.128`` register-direct streaming (zero
  ``W_sh`` SMEM, zero K-loop barriers), 128-bit vectorized coalesced FP32
  partial reductions, ``transpose_weights=True``, unaligned dimensions, and
  ``>= 2B``-element weight tensors (via ``int64`` expert indexing) with
  balanced ``base_k + (bz < rem_k)`` K-tile partitioning.

All kernels strictly follow TileLang 0.1.9 + Blackwell SM100 lowering rules:
no ``from __future__ import annotations``, no ``ast.IfExp`` inside
``@T.prim_func``, ``out_idx=None`` with explicit input+output buffer lists,
``T.alloc_var`` for mutable scalars, unconditional top-level ``T.alloc_shared``
padded to ``>= 1024B``, and zero runtime ``if`` wrapping ``T.copy``,
``T.Parallel``, ``T.reduce_sum``, or ``T.sync_threads()``.
"""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

SUPPORTED_ACTIVATIONS = frozenset({"relu2", "silu", "gelu", "swiglu", "geglu", "clamped_swiglu"})
GATED_ACTIVATIONS = frozenset({"swiglu", "geglu", "clamped_swiglu"})

_NEG_LOG2E: float = -1.4426950408889634
_NEG_TWO_LOG2E: float = -2.8853900817779268
_GELU_C: float = 0.7978845608028654
_GELU_A: float = 0.044715
_INT32_ELEM_LIMIT: int = 2_000_000_000


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang direct_moe_decode: {dtype}")
    return mapping[canonical]


def resolve_direct_moe_tile(
    *,
    k: int,
    k_in: int,
    n_out: int,
    experts: int,
    w_dtype,
    transpose_weights: bool,
    total_n_dim: int | None = None,
) -> tuple[int, int, int, bool]:
    """Return static ``(bn, bk, threads, use_vec_w)`` for direct MoE projections.

    Depends strictly on static model dimensions (never on dynamic ``T`` or
    ``SK``) so one compiled cubin serves all eSurge decode token buckets.
    """
    if transpose_weights:
        return 4, 128, 128, False

    w_itemsize = int(jnp.dtype(w_dtype).itemsize)
    vec_elems = 8 if w_itemsize == 2 else 4
    n_i = int(n_out)
    k_in_i = int(k_in)
    k_i = int(k)
    e_i = int(experts)

    if n_i >= 64 and (n_i % 64) == 0 and k_i * (n_i // 64) >= 444:
        bn, bk = 64, 16
    else:
        bn, bk = 32, 32
    threads = 128

    tensor_n = n_i if total_n_dim is None else int(total_n_dim)
    total_elems = e_i * k_in_i * tensor_n
    use_vec_w = (
        (total_elems < _INT32_ELEM_LIMIT)
        and (k_in_i >= bk)
        and ((k_in_i % bk) == 0)
        and (n_i >= bn)
        and ((n_i % bn) == 0)
        and ((bn % vec_elems) == 0)
        and (((bk * bn) % (threads * vec_elems)) == 0)
    )
    return bn, bk, threads, use_vec_w


def make_moe_up_fused_act_prim_func(
    *,
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    n_up: int,
    inter: int,
    activation: str,
    has_bias: bool,
    x_dtype,
    w_dtype,
    out_dtype,
    bias_dtype,
    act_limit: float | None = None,
    has_separate_gate: bool = False,
    has_gate_bias: bool = False,
    w_gate_dtype=None,
    gate_bias_dtype=None,
):
    """Build single-pass fused ``split_k == 1`` up/gate-up + bias + activation ``@T.prim_func``.

    Eliminates ``Partials_up`` FP32 traffic and the ``moe_up_reduce_act`` launch
    completely. Streams ``WUp`` (and optional separate ``WGate``) directly into
    registers via 128-bit ``T.copy`` with lean 2-buffer ping-pong software
    prefetching (single-load for ungated, dual-load for gated ``swiglu``/
    ``geglu``/``clamped_swiglu`` reading ``X`` once), preloads ``X[t, :]`` once
    before the K-loop (zero CTA barriers in the K-loop), and fuses optional
    bias + FP32 activation before storing ``Inter[T, K, I]``.

    Buffer contract (``out_idx=None``):
        Gated:
            Inputs (0..5): ``(X [T, H], TopkIds [T, K], WGate [WG_E, WG_H, WG_N],
            WUp [E, H, N_up], WGateBias [BG_E, BG_N], WUpBias [B_E, B_N])``
            Output (6): ``Inter [T, K, I]`` (``out_dtype``)
        Ungated:
            Inputs (0..3): ``(X [T, H], TopkIds [T, K], WUp [E, H, N_up], WUpBias [B_E, B_N])``
            Output (4): ``Inter [T, K, I]`` (``out_dtype``)
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    wg_ts = _dtype_str(w_dtype if w_gate_dtype is None else w_gate_dtype)
    out_ts = _dtype_str(out_dtype)
    bias_ts = _dtype_str(bias_dtype)
    gate_bias_ts = _dtype_str(bias_dtype if gate_bias_dtype is None else gate_bias_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    H = int(hidden)
    K_ = int(k)
    E = int(experts)
    N_UP = int(n_up)
    I_ = int(inter)
    TK = T_ * K_
    B_E = E if has_bias else 1
    B_N = N_UP if has_bias else 1
    WG_E = E if has_separate_gate else 1
    WG_H = H if has_separate_gate else 1
    WG_N = I_ if has_separate_gate else 1
    BG_E = E if (has_separate_gate and has_gate_bias) else 1
    BG_N = I_ if (has_separate_gate and has_gate_bias) else 1

    BN, BK, THREADS, _ = resolve_direct_moe_tile(
        k=K_,
        k_in=H,
        n_out=I_,
        experts=E,
        w_dtype=w_dtype,
        transpose_weights=False,
        total_n_dim=N_UP,
    )
    I_TILES = (I_ + BN - 1) // BN
    K_TILES = H // BK
    # For E=1 (shared/dense MLP), put TK on gridDim.x so all tokens for a weight tile
    # co-schedule across adjacent SMs and hit W[0, :, i0:i0+BN] together in L2 cache.
    swap_grid = ((int(tokens) * K_) > 65535) or ((E == 1) and (I_TILES <= 65535))
    grid_x = TK if swap_grid else I_TILES
    grid_y = I_TILES if swap_grid else TK

    x_sh_is_f32 = x_ts == "float32"
    use_x_sh = (H <= 8192) if x_sh_is_f32 else (H <= 16384)
    x_sh_ts = accum if x_sh_is_f32 else x_ts
    X_SH_LEN = max(256, ((H + 255) // 256) * 256) if x_sh_is_f32 else max(512, ((H + 511) // 512) * 512)
    H_LOAD_ITERS = (H + THREADS - 1) // THREADS

    is_gated = activation in GATED_ACTIVATIONS
    use_relu2 = activation == "relu2"
    use_silu = activation == "silu"
    use_swiglu = activation == "swiglu"
    use_clamped_swiglu = activation == "clamped_swiglu"
    limit_f = float(act_limit) if use_clamped_swiglu else 0.0
    neg_limit_f = -limit_f
    neg_log2e = _NEG_LOG2E
    neg_two_log2e = _NEG_TWO_LOG2E
    gelu_c = _GELU_C
    gelu_a = _GELU_A

    use_pair_pipe = K_TILES >= 2
    PAIR_MAIN = (K_TILES - 1) // 2 if use_pair_pipe else 0
    PAIR_REM_START = PAIR_MAIN * 2
    PAIR_REM_ODD = (K_TILES - 1) % 2 if use_pair_pipe else 0

    if is_gated:

        @T.prim_func
        def moe_up_fused_gated(
            X: T.Tensor((T_, H), x_ts),
            TopkIds: T.Tensor((T_, K_), "int32"),
            WGate: T.Tensor((WG_E, WG_H, WG_N), wg_ts),
            WUp: T.Tensor((E, H, N_UP), w_ts),
            WGateBias: T.Tensor((BG_E, BG_N), gate_bias_ts),
            WUpBias: T.Tensor((B_E, B_N), bias_ts),
            Inter: T.Tensor((T_, K_, I_), out_ts),
        ):
            with T.Kernel(grid_x, grid_y, threads=THREADS) as (gx, gy):
                if swap_grid:
                    by = gx
                    bx = gy
                else:
                    bx = gx
                    by = gy
                tid = T.get_thread_binding(0)
                t_idx = by // K_
                k_idx = by - t_idx * K_
                i0 = bx * BN

                if use_x_sh:
                    X_sh = T.alloc_shared((X_SH_LEN,), x_sh_ts)
                out_sh = T.alloc_shared((256,), accum)
                wg_f0 = T.alloc_fragment((BK, BN), wg_ts)
                wu_f0 = T.alloc_fragment((BK, BN), w_ts)
                wg_f1 = T.alloc_fragment((BK, BN), wg_ts)
                wu_f1 = T.alloc_fragment((BK, BN), w_ts)
                acc_g = T.alloc_fragment((BK, BN), accum)
                acc_u = T.alloc_fragment((BK, BN), accum)
                red_g = T.alloc_fragment((BN,), accum)
                red_u = T.alloc_fragment((BN,), accum)

                gv_v = T.alloc_var("float32")
                uv_v = T.alloc_var("float32")
                act_v = T.alloc_var("float32")
                e_exp_v = T.alloc_var("float32")
                sig_v = T.alloc_var("float32")
                inner_v = T.alloc_var("float32")
                z_v = T.alloc_var("float32")
                t_v = T.alloc_var("float32")
                tanh_v = T.alloc_var("float32")

                e_raw = T.Cast("int32", TopkIds[t_idx, k_idx])
                valid_e = (e_raw >= 0) & (e_raw < E)
                safe_e = T.if_then_else(valid_e, e_raw, 0)
                is_valid_v = T.if_then_else(valid_e, 1, 0)

                if use_x_sh:
                    for blk in T.serial(H_LOAD_ITERS):
                        h_i = blk * THREADS + tid
                        if valid_e & (h_i < H):
                            if x_sh_is_f32:
                                X_sh[h_i] = T.Cast(accum, X[t_idx, h_i])
                            else:
                                X_sh[h_i] = X[t_idx, h_i]
                    T.sync_threads()

                T.fill(acc_g, 0.0)
                T.fill(acc_u, 0.0)

                for _v in T.serial(is_valid_v):
                    if use_pair_pipe:
                        if has_separate_gate:
                            T.copy(WGate[safe_e, 0:BK, i0 : i0 + BN], wg_f0)
                            T.copy(WUp[safe_e, 0:BK, i0 : i0 + BN], wu_f0)
                        else:
                            T.copy(WUp[safe_e, 0:BK, i0 : i0 + BN], wg_f0)
                            T.copy(WUp[safe_e, 0:BK, I_ + i0 : I_ + i0 + BN], wu_f0)

                        if PAIR_MAIN > 0:
                            for grp in T.serial(PAIR_MAIN):
                                k0 = grp * (2 * BK)
                                k1 = k0 + BK
                                k2 = k0 + 2 * BK

                                if has_separate_gate:
                                    T.copy(WGate[safe_e, k1 : k1 + BK, i0 : i0 + BN], wg_f1)
                                    T.copy(WUp[safe_e, k1 : k1 + BK, i0 : i0 + BN], wu_f1)
                                else:
                                    T.copy(WUp[safe_e, k1 : k1 + BK, i0 : i0 + BN], wg_f1)
                                    T.copy(WUp[safe_e, k1 : k1 + BK, I_ + i0 : I_ + i0 + BN], wu_f1)
                                for ki, ni in T.Parallel(BK, BN):
                                    if use_x_sh:
                                        if x_sh_is_f32:
                                            xv = X_sh[k0 + ki]
                                        else:
                                            xv = T.Cast(accum, X_sh[k0 + ki])
                                    else:
                                        xv = T.Cast(accum, X[t_idx, k0 + ki])
                                    acc_g[ki, ni] = acc_g[ki, ni] + xv * T.Cast(accum, wg_f0[ki, ni])
                                    acc_u[ki, ni] = acc_u[ki, ni] + xv * T.Cast(accum, wu_f0[ki, ni])

                                if has_separate_gate:
                                    T.copy(WGate[safe_e, k2 : k2 + BK, i0 : i0 + BN], wg_f0)
                                    T.copy(WUp[safe_e, k2 : k2 + BK, i0 : i0 + BN], wu_f0)
                                else:
                                    T.copy(WUp[safe_e, k2 : k2 + BK, i0 : i0 + BN], wg_f0)
                                    T.copy(WUp[safe_e, k2 : k2 + BK, I_ + i0 : I_ + i0 + BN], wu_f0)
                                for ki, ni in T.Parallel(BK, BN):
                                    if use_x_sh:
                                        if x_sh_is_f32:
                                            xv = X_sh[k1 + ki]
                                        else:
                                            xv = T.Cast(accum, X_sh[k1 + ki])
                                    else:
                                        xv = T.Cast(accum, X[t_idx, k1 + ki])
                                    acc_g[ki, ni] = acc_g[ki, ni] + xv * T.Cast(accum, wg_f1[ki, ni])
                                    acc_u[ki, ni] = acc_u[ki, ni] + xv * T.Cast(accum, wu_f1[ki, ni])

                        rk0 = PAIR_REM_START * BK
                        if PAIR_REM_ODD == 0:
                            for ki, ni in T.Parallel(BK, BN):
                                if use_x_sh:
                                    if x_sh_is_f32:
                                        xv = X_sh[rk0 + ki]
                                    else:
                                        xv = T.Cast(accum, X_sh[rk0 + ki])
                                else:
                                    xv = T.Cast(accum, X[t_idx, rk0 + ki])
                                acc_g[ki, ni] = acc_g[ki, ni] + xv * T.Cast(accum, wg_f0[ki, ni])
                                acc_u[ki, ni] = acc_u[ki, ni] + xv * T.Cast(accum, wu_f0[ki, ni])
                        else:
                            rk1 = rk0 + BK
                            if has_separate_gate:
                                T.copy(WGate[safe_e, rk1 : rk1 + BK, i0 : i0 + BN], wg_f1)
                                T.copy(WUp[safe_e, rk1 : rk1 + BK, i0 : i0 + BN], wu_f1)
                            else:
                                T.copy(WUp[safe_e, rk1 : rk1 + BK, i0 : i0 + BN], wg_f1)
                                T.copy(WUp[safe_e, rk1 : rk1 + BK, I_ + i0 : I_ + i0 + BN], wu_f1)
                            for ki, ni in T.Parallel(BK, BN):
                                if use_x_sh:
                                    if x_sh_is_f32:
                                        xv = X_sh[rk0 + ki]
                                    else:
                                        xv = T.Cast(accum, X_sh[rk0 + ki])
                                else:
                                    xv = T.Cast(accum, X[t_idx, rk0 + ki])
                                acc_g[ki, ni] = acc_g[ki, ni] + xv * T.Cast(accum, wg_f0[ki, ni])
                                acc_u[ki, ni] = acc_u[ki, ni] + xv * T.Cast(accum, wu_f0[ki, ni])
                            for ki, ni in T.Parallel(BK, BN):
                                if use_x_sh:
                                    if x_sh_is_f32:
                                        xv = X_sh[rk1 + ki]
                                    else:
                                        xv = T.Cast(accum, X_sh[rk1 + ki])
                                else:
                                    xv = T.Cast(accum, X[t_idx, rk1 + ki])
                                acc_g[ki, ni] = acc_g[ki, ni] + xv * T.Cast(accum, wg_f1[ki, ni])
                                acc_u[ki, ni] = acc_u[ki, ni] + xv * T.Cast(accum, wu_f1[ki, ni])
                    else:
                        if has_separate_gate:
                            T.copy(WGate[safe_e, 0:BK, i0 : i0 + BN], wg_f0)
                            T.copy(WUp[safe_e, 0:BK, i0 : i0 + BN], wu_f0)
                        else:
                            T.copy(WUp[safe_e, 0:BK, i0 : i0 + BN], wg_f0)
                            T.copy(WUp[safe_e, 0:BK, I_ + i0 : I_ + i0 + BN], wu_f0)
                        for ki, ni in T.Parallel(BK, BN):
                            if use_x_sh:
                                if x_sh_is_f32:
                                    xv = X_sh[ki]
                                else:
                                    xv = T.Cast(accum, X_sh[ki])
                            else:
                                xv = T.Cast(accum, X[t_idx, ki])
                            acc_g[ki, ni] = acc_g[ki, ni] + xv * T.Cast(accum, wg_f0[ki, ni])
                            acc_u[ki, ni] = acc_u[ki, ni] + xv * T.Cast(accum, wu_f0[ki, ni])

                T.reduce_sum(acc_g, red_g, dim=0, clear=True)
                T.reduce_sum(acc_u, red_u, dim=0, clear=True)
                for j in T.Parallel(BN):
                    out_sh[j] = red_g[j]
                    out_sh[BN + j] = red_u[j]
                T.sync_threads()

                if tid < BN:
                    i_col = i0 + tid
                    if i_col < I_:
                        if valid_e:
                            gv_v = out_sh[tid]
                            uv_v = out_sh[BN + tid]
                            if has_separate_gate:
                                if has_gate_bias:
                                    gv_v = gv_v + T.Cast(accum, WGateBias[safe_e, i_col])
                                if has_bias:
                                    uv_v = uv_v + T.Cast(accum, WUpBias[safe_e, i_col])
                            else:
                                if has_bias:
                                    gv_v = gv_v + T.Cast(accum, WUpBias[safe_e, i_col])
                                    uv_v = uv_v + T.Cast(accum, WUpBias[safe_e, I_ + i_col])
                            if use_swiglu:
                                e_exp_v = T.exp2(neg_log2e * T.abs(gv_v))
                                sig_v = T.if_then_else(gv_v >= 0.0, 1.0 / (1.0 + e_exp_v), e_exp_v / (1.0 + e_exp_v))
                                act_v = (gv_v * sig_v) * uv_v
                            elif use_clamped_swiglu:
                                gv_v = T.min(gv_v, limit_f)
                                uv_v = T.max(T.min(uv_v, limit_f), neg_limit_f)
                                e_exp_v = T.exp2(neg_log2e * T.abs(gv_v))
                                sig_v = T.if_then_else(gv_v >= 0.0, 1.0 / (1.0 + e_exp_v), e_exp_v / (1.0 + e_exp_v))
                                act_v = (gv_v * sig_v) * uv_v
                            else:
                                inner_v = gelu_c * (gv_v + gelu_a * gv_v * gv_v * gv_v)
                                z_v = T.exp2(neg_two_log2e * T.abs(inner_v))
                                t_v = (1.0 - z_v) / (1.0 + z_v)
                                tanh_v = T.if_then_else(inner_v >= 0.0, t_v, 0.0 - t_v)
                                act_v = (0.5 * gv_v * (1.0 + tanh_v)) * uv_v
                            Inter[t_idx, k_idx, i_col] = T.Cast(out_ts, act_v)
                        else:
                            Inter[t_idx, k_idx, i_col] = T.Cast(out_ts, 0.0)

        return moe_up_fused_gated

    @T.prim_func
    def moe_up_fused_ungated(
        X: T.Tensor((T_, H), x_ts),
        TopkIds: T.Tensor((T_, K_), "int32"),
        WUp: T.Tensor((E, H, N_UP), w_ts),
        WUpBias: T.Tensor((B_E, B_N), bias_ts),
        Inter: T.Tensor((T_, K_, I_), out_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=THREADS) as (gx, gy):
            if swap_grid:
                by = gx
                bx = gy
            else:
                bx = gx
                by = gy
            tid = T.get_thread_binding(0)
            t_idx = by // K_
            k_idx = by - t_idx * K_
            i0 = bx * BN

            if use_x_sh:
                X_sh = T.alloc_shared((X_SH_LEN,), x_sh_ts)
            out_sh = T.alloc_shared((256,), accum)
            w_f0 = T.alloc_fragment((BK, BN), w_ts)
            w_f1 = T.alloc_fragment((BK, BN), w_ts)
            acc = T.alloc_fragment((BK, BN), accum)
            red_f = T.alloc_fragment((BN,), accum)

            gv_v = T.alloc_var("float32")
            act_v = T.alloc_var("float32")
            r_v = T.alloc_var("float32")
            e_exp_v = T.alloc_var("float32")
            sig_v = T.alloc_var("float32")
            inner_v = T.alloc_var("float32")
            z_v = T.alloc_var("float32")
            t_v = T.alloc_var("float32")
            tanh_v = T.alloc_var("float32")

            e_raw = T.Cast("int32", TopkIds[t_idx, k_idx])
            valid_e = (e_raw >= 0) & (e_raw < E)
            safe_e = T.if_then_else(valid_e, e_raw, 0)
            is_valid_v = T.if_then_else(valid_e, 1, 0)

            if use_x_sh:
                for blk in T.serial(H_LOAD_ITERS):
                    h_i = blk * THREADS + tid
                    if valid_e & (h_i < H):
                        if x_sh_is_f32:
                            X_sh[h_i] = T.Cast(accum, X[t_idx, h_i])
                        else:
                            X_sh[h_i] = X[t_idx, h_i]
                T.sync_threads()

            T.fill(acc, 0.0)

            for _v in T.serial(is_valid_v):
                if use_pair_pipe:
                    T.copy(WUp[safe_e, 0:BK, i0 : i0 + BN], w_f0)

                    if PAIR_MAIN > 0:
                        for grp in T.serial(PAIR_MAIN):
                            k0 = grp * (2 * BK)
                            k1 = k0 + BK
                            k2 = k0 + 2 * BK

                            T.copy(WUp[safe_e, k1 : k1 + BK, i0 : i0 + BN], w_f1)
                            for ki, ni in T.Parallel(BK, BN):
                                if use_x_sh:
                                    if x_sh_is_f32:
                                        xv = X_sh[k0 + ki]
                                    else:
                                        xv = T.Cast(accum, X_sh[k0 + ki])
                                else:
                                    xv = T.Cast(accum, X[t_idx, k0 + ki])
                                acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f0[ki, ni])

                            T.copy(WUp[safe_e, k2 : k2 + BK, i0 : i0 + BN], w_f0)
                            for ki, ni in T.Parallel(BK, BN):
                                if use_x_sh:
                                    if x_sh_is_f32:
                                        xv = X_sh[k1 + ki]
                                    else:
                                        xv = T.Cast(accum, X_sh[k1 + ki])
                                else:
                                    xv = T.Cast(accum, X[t_idx, k1 + ki])
                                acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f1[ki, ni])

                    rk0 = PAIR_REM_START * BK
                    if PAIR_REM_ODD == 0:
                        for ki, ni in T.Parallel(BK, BN):
                            if use_x_sh:
                                if x_sh_is_f32:
                                    xv = X_sh[rk0 + ki]
                                else:
                                    xv = T.Cast(accum, X_sh[rk0 + ki])
                            else:
                                xv = T.Cast(accum, X[t_idx, rk0 + ki])
                            acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f0[ki, ni])
                    else:
                        rk1 = rk0 + BK
                        T.copy(WUp[safe_e, rk1 : rk1 + BK, i0 : i0 + BN], w_f1)
                        for ki, ni in T.Parallel(BK, BN):
                            if use_x_sh:
                                if x_sh_is_f32:
                                    xv = X_sh[rk0 + ki]
                                else:
                                    xv = T.Cast(accum, X_sh[rk0 + ki])
                            else:
                                xv = T.Cast(accum, X[t_idx, rk0 + ki])
                            acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f0[ki, ni])
                        for ki, ni in T.Parallel(BK, BN):
                            if use_x_sh:
                                if x_sh_is_f32:
                                    xv = X_sh[rk1 + ki]
                                else:
                                    xv = T.Cast(accum, X_sh[rk1 + ki])
                            else:
                                xv = T.Cast(accum, X[t_idx, rk1 + ki])
                            acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f1[ki, ni])
                else:
                    T.copy(WUp[safe_e, 0:BK, i0 : i0 + BN], w_f0)
                    for ki, ni in T.Parallel(BK, BN):
                        if use_x_sh:
                            if x_sh_is_f32:
                                xv = X_sh[ki]
                            else:
                                xv = T.Cast(accum, X_sh[ki])
                        else:
                            xv = T.Cast(accum, X[t_idx, ki])
                        acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f0[ki, ni])

            T.reduce_sum(acc, red_f, dim=0, clear=True)
            for j in T.Parallel(BN):
                out_sh[j] = red_f[j]
            T.sync_threads()

            if tid < BN:
                i_col = i0 + tid
                if i_col < I_:
                    if valid_e:
                        gv_v = out_sh[tid]
                        if has_bias:
                            gv_v = gv_v + T.Cast(accum, WUpBias[safe_e, i_col])
                        if use_relu2:
                            r_v = T.max(gv_v, 0.0)
                            act_v = r_v * r_v
                        elif use_silu:
                            e_exp_v = T.exp2(neg_log2e * T.abs(gv_v))
                            sig_v = T.if_then_else(gv_v >= 0.0, 1.0 / (1.0 + e_exp_v), e_exp_v / (1.0 + e_exp_v))
                            act_v = gv_v * sig_v
                        else:
                            inner_v = gelu_c * (gv_v + gelu_a * gv_v * gv_v * gv_v)
                            z_v = T.exp2(neg_two_log2e * T.abs(inner_v))
                            t_v = (1.0 - z_v) / (1.0 + z_v)
                            tanh_v = T.if_then_else(inner_v >= 0.0, t_v, 0.0 - t_v)
                            act_v = 0.5 * gv_v * (1.0 + tanh_v)
                        Inter[t_idx, k_idx, i_col] = T.Cast(out_ts, act_v)
                    else:
                        Inter[t_idx, k_idx, i_col] = T.Cast(out_ts, 0.0)

    return moe_up_fused_ungated


def make_moe_down_fused_single_prim_func(
    *,
    tokens: int,
    hidden: int,
    experts: int,
    inter: int,
    has_bias: bool,
    inter_dtype,
    w_dtype,
    out_dtype,
    topk_weight_dtype,
    bias_dtype,
):
    """Build single-pass fused ``split_k == 1, K == 1`` down + bias + scale ``@T.prim_func``.

    Eliminates ``Partials_down`` and ``moe_down_reduce_combine`` completely for
    single-route shared experts and dense decode MLPs (``K == 1``).

    Buffer contract (``out_idx=None``):
        Inputs (0..4): ``(Inter [T, 1, I], TopkIds [T, 1], TopkWeights [T, 1], WDown [E, I, H], WDownBias [B_E, B_H])``
        Output (5): ``Out [T, H]`` (``out_dtype``)
    """
    in_ts = _dtype_str(inter_dtype)
    w_ts = _dtype_str(w_dtype)
    out_ts = _dtype_str(out_dtype)
    tw_ts = _dtype_str(topk_weight_dtype)
    bias_ts = _dtype_str(bias_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    H = int(hidden)
    E = int(experts)
    I_ = int(inter)
    B_E = E if has_bias else 1
    B_H = H if has_bias else 1

    BN, BK, THREADS, _ = resolve_direct_moe_tile(
        k=1,
        k_in=I_,
        n_out=H,
        experts=E,
        w_dtype=w_dtype,
        transpose_weights=False,
    )
    H_TILES = (H + BN - 1) // BN
    K_TILES = I_ // BK
    swap_grid = (int(tokens) > 65535) or ((E == 1) and (H_TILES <= 65535))
    grid_x = T_ if swap_grid else H_TILES
    grid_y = H_TILES if swap_grid else T_

    i_sh_is_f32 = in_ts == "float32"
    use_i_sh = (I_ <= 8192) if i_sh_is_f32 else (I_ <= 16384)
    i_sh_ts = accum if i_sh_is_f32 else in_ts
    I_SH_LEN = max(256, ((I_ + 255) // 256) * 256) if i_sh_is_f32 else max(512, ((I_ + 511) // 512) * 512)
    I_LOAD_ITERS = (I_ + THREADS - 1) // THREADS

    use_pair_pipe = K_TILES >= 2
    PAIR_MAIN = (K_TILES - 1) // 2 if use_pair_pipe else 0
    PAIR_REM_START = PAIR_MAIN * 2
    PAIR_REM_ODD = (K_TILES - 1) % 2 if use_pair_pipe else 0

    @T.prim_func
    def moe_down_fused_single(
        Inter: T.Tensor((T_, 1, I_), in_ts),
        TopkIds: T.Tensor((T_, 1), "int32"),
        TopkWeights: T.Tensor((T_, 1), tw_ts),
        WDown: T.Tensor((E, I_, H), w_ts),
        WDownBias: T.Tensor((B_E, B_H), bias_ts),
        Out: T.Tensor((T_, H), out_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=THREADS) as (gx, gy):
            if swap_grid:
                t_idx = gx
                bx = gy
            else:
                bx = gx
                t_idx = gy
            tid = T.get_thread_binding(0)
            h0 = bx * BN

            if use_i_sh:
                I_sh = T.alloc_shared((I_SH_LEN,), i_sh_ts)
            out_sh = T.alloc_shared((256,), accum)
            w_f0 = T.alloc_fragment((BK, BN), w_ts)
            w_f1 = T.alloc_fragment((BK, BN), w_ts)
            acc = T.alloc_fragment((BK, BN), accum)
            red_f = T.alloc_fragment((BN,), accum)

            val_v = T.alloc_var("float32")
            w_v = T.alloc_var("float32")

            e_raw = T.Cast("int32", TopkIds[t_idx, 0])
            valid_e = (e_raw >= 0) & (e_raw < E)
            safe_e = T.if_then_else(valid_e, e_raw, 0)
            is_valid_v = T.if_then_else(valid_e, 1, 0)

            if use_i_sh:
                for blk in T.serial(I_LOAD_ITERS):
                    ii = blk * THREADS + tid
                    if valid_e & (ii < I_):
                        if i_sh_is_f32:
                            I_sh[ii] = T.Cast(accum, Inter[t_idx, 0, ii])
                        else:
                            I_sh[ii] = Inter[t_idx, 0, ii]
                T.sync_threads()

            T.fill(acc, 0.0)

            for _v in T.serial(is_valid_v):
                if use_pair_pipe:
                    T.copy(WDown[safe_e, 0:BK, h0 : h0 + BN], w_f0)

                    if PAIR_MAIN > 0:
                        for grp in T.serial(PAIR_MAIN):
                            k0 = grp * (2 * BK)
                            k1 = k0 + BK
                            k2 = k0 + 2 * BK

                            T.copy(WDown[safe_e, k1 : k1 + BK, h0 : h0 + BN], w_f1)
                            for ki, ni in T.Parallel(BK, BN):
                                if use_i_sh:
                                    if i_sh_is_f32:
                                        iv = I_sh[k0 + ki]
                                    else:
                                        iv = T.Cast(accum, I_sh[k0 + ki])
                                else:
                                    iv = T.Cast(accum, Inter[t_idx, 0, k0 + ki])
                                acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])

                            T.copy(WDown[safe_e, k2 : k2 + BK, h0 : h0 + BN], w_f0)
                            for ki, ni in T.Parallel(BK, BN):
                                if use_i_sh:
                                    if i_sh_is_f32:
                                        iv = I_sh[k1 + ki]
                                    else:
                                        iv = T.Cast(accum, I_sh[k1 + ki])
                                else:
                                    iv = T.Cast(accum, Inter[t_idx, 0, k1 + ki])
                                acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f1[ki, ni])

                    rk0 = PAIR_REM_START * BK
                    if PAIR_REM_ODD == 0:
                        for ki, ni in T.Parallel(BK, BN):
                            if use_i_sh:
                                if i_sh_is_f32:
                                    iv = I_sh[rk0 + ki]
                                else:
                                    iv = T.Cast(accum, I_sh[rk0 + ki])
                            else:
                                iv = T.Cast(accum, Inter[t_idx, 0, rk0 + ki])
                            acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])
                    else:
                        rk1 = rk0 + BK
                        T.copy(WDown[safe_e, rk1 : rk1 + BK, h0 : h0 + BN], w_f1)
                        for ki, ni in T.Parallel(BK, BN):
                            if use_i_sh:
                                if i_sh_is_f32:
                                    iv = I_sh[rk0 + ki]
                                else:
                                    iv = T.Cast(accum, I_sh[rk0 + ki])
                            else:
                                iv = T.Cast(accum, Inter[t_idx, 0, rk0 + ki])
                            acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])
                        for ki, ni in T.Parallel(BK, BN):
                            if use_i_sh:
                                if i_sh_is_f32:
                                    iv = I_sh[rk1 + ki]
                                else:
                                    iv = T.Cast(accum, I_sh[rk1 + ki])
                            else:
                                iv = T.Cast(accum, Inter[t_idx, 0, rk1 + ki])
                            acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f1[ki, ni])
                else:
                    T.copy(WDown[safe_e, 0:BK, h0 : h0 + BN], w_f0)
                    for ki, ni in T.Parallel(BK, BN):
                        if use_i_sh:
                            if i_sh_is_f32:
                                iv = I_sh[ki]
                            else:
                                iv = T.Cast(accum, I_sh[ki])
                        else:
                            iv = T.Cast(accum, Inter[t_idx, 0, ki])
                        acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])

            T.reduce_sum(acc, red_f, dim=0, clear=True)
            for j in T.Parallel(BN):
                out_sh[j] = red_f[j]
            T.sync_threads()

            if tid < BN:
                h_col = h0 + tid
                if h_col < H:
                    if valid_e:
                        val_v = out_sh[tid]
                        if has_bias:
                            val_v = val_v + T.Cast(accum, WDownBias[safe_e, h_col])
                        w_v = T.Cast(accum, TopkWeights[t_idx, 0])
                        Out[t_idx, h_col] = T.Cast(out_ts, val_v * w_v)
                    else:
                        Out[t_idx, h_col] = T.Cast(out_ts, 0.0)

    return moe_down_fused_single


def make_moe_down_fused_combine_prim_func(
    *,
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    inter: int,
    has_bias: bool,
    inter_dtype,
    w_dtype,
    out_dtype,
    topk_weight_dtype,
    bias_dtype,
):
    """Build single-pass fused ``split_k == 1, K > 1`` down + bias + weighted top-K combine ``@T.prim_func``.

    Eliminates ``Partials_down [1, T, K, H]`` FP32 HBM traffic and the separate
    ``moe_down_reduce_combine`` launch whenever ``T * ceildiv(H, BN)`` already
    saturates Blackwell SMs (``>= 592`` CTAs, e.g. ``T = 16..64`` decode buckets),
    collapsing the entire routed MoE decode to two kernel launches total.

    Buffer contract (``out_idx=None``):
        Inputs (0..4): ``(Inter [T, K, I], TopkIds [T, K], TopkWeights [T, K], WDown [E, I, H], WDownBias [B_E, B_H])``
        Output (5): ``Out [T, H]`` (``out_dtype``)
    """
    in_ts = _dtype_str(inter_dtype)
    w_ts = _dtype_str(w_dtype)
    out_ts = _dtype_str(out_dtype)
    tw_ts = _dtype_str(topk_weight_dtype)
    bias_ts = _dtype_str(bias_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    H = int(hidden)
    K_ = int(k)
    E = int(experts)
    I_ = int(inter)
    B_E = E if has_bias else 1
    B_H = H if has_bias else 1

    BN, BK, THREADS, _ = resolve_direct_moe_tile(
        k=K_,
        k_in=I_,
        n_out=H,
        experts=E,
        w_dtype=w_dtype,
        transpose_weights=False,
    )
    H_TILES = (H + BN - 1) // BN
    K_TILES = I_ // BK
    swap_grid = int(tokens) > 65535
    grid_x = T_ if swap_grid else H_TILES
    grid_y = H_TILES if swap_grid else T_

    i_sh_is_f32 = in_ts == "float32"
    use_i_sh = (I_ <= 8192) if i_sh_is_f32 else (I_ <= 16384)
    i_sh_ts = accum if i_sh_is_f32 else in_ts
    I_SH_LEN = max(256, ((I_ + 255) // 256) * 256) if i_sh_is_f32 else max(512, ((I_ + 511) // 512) * 512)
    I_LOAD_ITERS = (I_ + THREADS - 1) // THREADS

    use_pair_pipe = K_TILES >= 2
    PAIR_MAIN = (K_TILES - 1) // 2 if use_pair_pipe else 0
    PAIR_REM_START = PAIR_MAIN * 2
    PAIR_REM_ODD = (K_TILES - 1) % 2 if use_pair_pipe else 0

    @T.prim_func
    def moe_down_fused_combine(
        Inter: T.Tensor((T_, K_, I_), in_ts),
        TopkIds: T.Tensor((T_, K_), "int32"),
        TopkWeights: T.Tensor((T_, K_), tw_ts),
        WDown: T.Tensor((E, I_, H), w_ts),
        WDownBias: T.Tensor((B_E, B_H), bias_ts),
        Out: T.Tensor((T_, H), out_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=THREADS) as (gx, gy):
            if swap_grid:
                t_idx = gx
                bx = gy
            else:
                bx = gx
                t_idx = gy
            tid = T.get_thread_binding(0)
            h0 = bx * BN

            if use_i_sh:
                I_sh = T.alloc_shared((I_SH_LEN,), i_sh_ts)
            out_sh = T.alloc_shared((256,), accum)
            combine_sh = T.alloc_shared((256,), accum)
            w_f0 = T.alloc_fragment((BK, BN), w_ts)
            w_f1 = T.alloc_fragment((BK, BN), w_ts)
            acc = T.alloc_fragment((BK, BN), accum)
            red_f = T.alloc_fragment((BN,), accum)

            val_v = T.alloc_var("float32")
            w_v = T.alloc_var("float32")

            if tid < BN:
                combine_sh[tid] = 0.0
            T.sync_threads()

            for k_i in T.serial(K_):
                e_raw = T.Cast("int32", TopkIds[t_idx, k_i])
                valid_e = (e_raw >= 0) & (e_raw < E)
                safe_e = T.if_then_else(valid_e, e_raw, 0)
                is_valid_v = T.if_then_else(valid_e, 1, 0)

                if use_i_sh:
                    for blk in T.serial(I_LOAD_ITERS):
                        ii = blk * THREADS + tid
                        if valid_e & (ii < I_):
                            if i_sh_is_f32:
                                I_sh[ii] = T.Cast(accum, Inter[t_idx, k_i, ii])
                            else:
                                I_sh[ii] = Inter[t_idx, k_i, ii]
                    T.sync_threads()

                T.fill(acc, 0.0)

                for _v in T.serial(is_valid_v):
                    if use_pair_pipe:
                        T.copy(WDown[safe_e, 0:BK, h0 : h0 + BN], w_f0)

                        if PAIR_MAIN > 0:
                            for grp in T.serial(PAIR_MAIN):
                                k0 = grp * (2 * BK)
                                k1 = k0 + BK
                                k2 = k0 + 2 * BK

                                T.copy(WDown[safe_e, k1 : k1 + BK, h0 : h0 + BN], w_f1)
                                for ki, ni in T.Parallel(BK, BN):
                                    if use_i_sh:
                                        if i_sh_is_f32:
                                            iv = I_sh[k0 + ki]
                                        else:
                                            iv = T.Cast(accum, I_sh[k0 + ki])
                                    else:
                                        iv = T.Cast(accum, Inter[t_idx, k_i, k0 + ki])
                                    acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])

                                T.copy(WDown[safe_e, k2 : k2 + BK, h0 : h0 + BN], w_f0)
                                for ki, ni in T.Parallel(BK, BN):
                                    if use_i_sh:
                                        if i_sh_is_f32:
                                            iv = I_sh[k1 + ki]
                                        else:
                                            iv = T.Cast(accum, I_sh[k1 + ki])
                                    else:
                                        iv = T.Cast(accum, Inter[t_idx, k_i, k1 + ki])
                                    acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f1[ki, ni])

                        rk0 = PAIR_REM_START * BK
                        if PAIR_REM_ODD == 0:
                            for ki, ni in T.Parallel(BK, BN):
                                if use_i_sh:
                                    if i_sh_is_f32:
                                        iv = I_sh[rk0 + ki]
                                    else:
                                        iv = T.Cast(accum, I_sh[rk0 + ki])
                                else:
                                    iv = T.Cast(accum, Inter[t_idx, k_i, rk0 + ki])
                                acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])
                        else:
                            rk1 = rk0 + BK
                            T.copy(WDown[safe_e, rk1 : rk1 + BK, h0 : h0 + BN], w_f1)
                            for ki, ni in T.Parallel(BK, BN):
                                if use_i_sh:
                                    if i_sh_is_f32:
                                        iv = I_sh[rk0 + ki]
                                    else:
                                        iv = T.Cast(accum, I_sh[rk0 + ki])
                                else:
                                    iv = T.Cast(accum, Inter[t_idx, k_i, rk0 + ki])
                                acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])
                            for ki, ni in T.Parallel(BK, BN):
                                if use_i_sh:
                                    if i_sh_is_f32:
                                        iv = I_sh[rk1 + ki]
                                    else:
                                        iv = T.Cast(accum, I_sh[rk1 + ki])
                                else:
                                    iv = T.Cast(accum, Inter[t_idx, k_i, rk1 + ki])
                                acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f1[ki, ni])
                    else:
                        T.copy(WDown[safe_e, 0:BK, h0 : h0 + BN], w_f0)
                        for ki, ni in T.Parallel(BK, BN):
                            if use_i_sh:
                                if i_sh_is_f32:
                                    iv = I_sh[ki]
                                else:
                                    iv = T.Cast(accum, I_sh[ki])
                            else:
                                iv = T.Cast(accum, Inter[t_idx, k_i, ki])
                            acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])

                T.reduce_sum(acc, red_f, dim=0, clear=True)
                for j in T.Parallel(BN):
                    out_sh[j] = red_f[j]
                T.sync_threads()

                if tid < BN:
                    h_col = h0 + tid
                    if (h_col < H) & valid_e:
                        val_v = out_sh[tid]
                        if has_bias:
                            val_v = val_v + T.Cast(accum, WDownBias[safe_e, h_col])
                        w_v = T.Cast(accum, TopkWeights[t_idx, k_i])
                        combine_sh[tid] = combine_sh[tid] + val_v * w_v
                T.sync_threads()

            if tid < BN:
                h_col = h0 + tid
                if h_col < H:
                    Out[t_idx, h_col] = T.Cast(out_ts, combine_sh[tid])

    return moe_down_fused_combine


def make_moe_up_splitk_prim_func(
    *,
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    n_up: int,
    split_k: int,
    x_dtype,
    w_dtype,
    transpose_weights: bool = False,
):
    """Build Kernel 1: direct-indexed balanced split-K up/gate-up projection ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Inputs (0..2): ``(X [T, H], TopkIds [T, K], WUp [E, H, N_up] | [E, N_up, H])``
        Output (3): ``Partials [SPLIT_K, T, K, N_up]`` (``float32``)
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    H = int(hidden)
    K_ = int(k)
    E = int(experts)
    N_UP = int(n_up)
    SK = tilelang_dynamic("SK", "int32")
    TK = T_ * K_
    swap_grid = (int(tokens) * K_) > 65535
    use_int64 = (E * H * N_UP) >= _INT32_ELEM_LIMIT

    if transpose_weights:
        ROWS = 4
        BK = 128
        THREADS = 128
        N_TILES = (N_UP + ROWS - 1) // ROWS
        grid_x = TK if swap_grid else N_TILES
        grid_y = N_TILES if swap_grid else TK
        K_TILES = (H + BK - 1) // BK
        tiles_per_split_hint = (K_TILES + int(split_k) - 1) // int(split_k)
        k_aligned = (H % BK) == 0
        pipe_stages_t = 1 if use_int64 else (3 if tiles_per_split_hint >= 3 else (2 if tiles_per_split_hint >= 2 else 1))

        @T.prim_func
        def moe_up_splitk_t(
            X: T.Tensor((T_, H), x_ts),
            TopkIds: T.Tensor((T_, K_), "int32"),
            WUp: T.Tensor((E, N_UP, H), w_ts),
            Partials: T.Tensor((SK, T_, K_, N_UP), accum),
        ):
            with T.Kernel(grid_x, grid_y, SK, threads=THREADS) as (gx, gy, bz):
                if swap_grid:
                    by = gx
                    bx = gy
                else:
                    bx = gx
                    by = gy
                tid = T.get_thread_binding(0)
                warp_id = tid // 32
                lane = tid - warp_id * 32
                t_idx = by // K_
                k_idx = by - t_idx * K_
                n0 = bx * ROWS

                W_sh = T.alloc_shared((ROWS, BK), w_ts)
                X_sh = T.alloc_shared((256,), accum)
                red_sh = T.alloc_shared((ROWS, 64), accum)
                acc_v = T.alloc_var("float32")

                e_raw = T.Cast("int32", TopkIds[t_idx, k_idx])
                valid_e = (e_raw >= 0) & (e_raw < E)
                safe_e = T.if_then_else(valid_e, e_raw, 0)
                base_k = K_TILES // SK
                rem_k = K_TILES - base_k * SK
                tile_start = bz * base_k + T.min(bz, rem_k)
                tile_cnt = base_k + T.if_then_else(bz < rem_k, 1, 0)
                eff_tiles = T.if_then_else(valid_e, tile_cnt, 0)
                k_base = tile_start * BK

                acc_v = 0.0
                if pipe_stages_t >= 2:
                    for step in T.Pipelined(eff_tiles, num_stages=pipe_stages_t):
                        T.copy(
                            WUp[safe_e, n0 : n0 + ROWS, k_base + step * BK : k_base + step * BK + BK],
                            W_sh,
                        )
                        for kk in T.Parallel(BK):
                            h_load = k_base + step * BK + kk
                            if k_aligned:
                                X_sh[kk] = T.Cast(accum, X[t_idx, h_load])
                            else:
                                X_sh[kk] = T.if_then_else(
                                    h_load < H,
                                    T.Cast(accum, X[t_idx, T.min(h_load, H - 1)]),
                                    0.0,
                                )
                        for u in T.unroll(4):
                            kk = u * 32 + lane
                            acc_v = acc_v + X_sh[kk] * T.Cast(accum, W_sh[warp_id, kk])
                elif use_int64:
                    safe_e64 = T.Cast("int64", safe_e)
                    row_out_v = n0 + warp_id
                    safe_row = T.min(row_out_v, N_UP - 1)
                    for step in T.serial(eff_tiles):
                        h_load = k_base + step * BK + tid
                        if k_aligned:
                            X_sh[tid] = T.Cast(accum, X[t_idx, h_load])
                        else:
                            X_sh[tid] = T.if_then_else(
                                h_load < H,
                                T.Cast(accum, X[t_idx, T.min(h_load, H - 1)]),
                                0.0,
                            )
                        T.sync_threads()
                        for u in T.unroll(4):
                            kk = u * 32 + lane
                            h_col = k_base + step * BK + kk
                            if k_aligned:
                                acc_v = acc_v + X_sh[kk] * T.Cast(accum, WUp[safe_e64, safe_row, h_col])
                            else:
                                if h_col < H:
                                    acc_v = acc_v + X_sh[kk] * T.Cast(accum, WUp[safe_e64, safe_row, h_col])
                        T.sync_threads()
                else:
                    for step in T.serial(eff_tiles):
                        T.copy(
                            WUp[safe_e, n0 : n0 + ROWS, k_base + step * BK : k_base + step * BK + BK],
                            W_sh,
                        )
                        h_load = k_base + step * BK + tid
                        if k_aligned:
                            X_sh[tid] = T.Cast(accum, X[t_idx, h_load])
                        else:
                            X_sh[tid] = T.if_then_else(
                                h_load < H,
                                T.Cast(accum, X[t_idx, T.min(h_load, H - 1)]),
                                0.0,
                            )
                        T.sync_threads()
                        for u in T.unroll(4):
                            kk = u * 32 + lane
                            acc_v = acc_v + X_sh[kk] * T.Cast(accum, W_sh[warp_id, kk])
                        T.sync_threads()

                red_sh[warp_id, lane] = acc_v
                T.sync_threads()

                for s_idx in T.unroll(5):
                    stride = 16 >> s_idx
                    if lane < stride:
                        red_sh[warp_id, lane] = red_sh[warp_id, lane] + red_sh[warp_id, lane + stride]
                    T.sync_threads()

                if lane == 0:
                    row_out = n0 + warp_id
                    if row_out < N_UP:
                        Partials[bz, t_idx, k_idx, row_out] = red_sh[warp_id, 0]

        return moe_up_splitk_t

    BN_VEC, BK_VEC, THREADS_VEC, use_vec_w = resolve_direct_moe_tile(
        k=K_,
        k_in=H,
        n_out=N_UP,
        experts=E,
        w_dtype=w_dtype,
        transpose_weights=False,
    )
    if use_vec_w:
        BN = BN_VEC
        BK = BK_VEC
        THREADS = THREADS_VEC
        N_TILES = N_UP // BN
        K_TILES = H // BK
        vec_swap_grid = swap_grid or ((E == 1) and (N_TILES <= 65535))
        grid_x = TK if vec_swap_grid else N_TILES
        grid_y = N_TILES if vec_swap_grid else TK
        x_sh_is_f32 = x_ts == "float32"
        use_x_sh = (H <= 8192) if x_sh_is_f32 else (H <= 16384)
        x_sh_ts = accum if x_sh_is_f32 else x_ts
        X_SH_LEN = max(256, ((H + 255) // 256) * 256) if x_sh_is_f32 else max(512, ((H + 511) // 512) * 512)

        @T.prim_func
        def moe_up_splitk_vec(
            X: T.Tensor((T_, H), x_ts),
            TopkIds: T.Tensor((T_, K_), "int32"),
            WUp: T.Tensor((E, H, N_UP), w_ts),
            Partials: T.Tensor((SK, T_, K_, N_UP), accum),
        ):
            with T.Kernel(grid_x, grid_y, SK, threads=THREADS) as (gx, gy, bz):
                if vec_swap_grid:
                    by = gx
                    bx = gy
                else:
                    bx = gx
                    by = gy
                tid = T.get_thread_binding(0)
                t_idx = by // K_
                k_idx = by - t_idx * K_
                n0 = bx * BN

                if use_x_sh:
                    X_sh = T.alloc_shared((X_SH_LEN,), x_sh_ts)
                out_sh = T.alloc_shared((256,), accum)
                w_f0 = T.alloc_fragment((BK, BN), w_ts)
                w_f1 = T.alloc_fragment((BK, BN), w_ts)
                acc = T.alloc_fragment((BK, BN), accum)
                red_f = T.alloc_fragment((BN,), accum)

                e_raw_v = T.alloc_var("int32")
                safe_e_v = T.alloc_var("int32")
                base_k_v = T.alloc_var("int32")
                rem_k_v = T.alloc_var("int32")
                tile_start_v = T.alloc_var("int32")
                tile_cnt_v = T.alloc_var("int32")
                eff_tiles_v = T.alloc_var("int32")
                k_base_v = T.alloc_var("int32")
                has_work_v = T.alloc_var("int32")
                pair_main_v = T.alloc_var("int32")
                rem_start_v = T.alloc_var("int32")
                has_odd_v = T.alloc_var("int32")
                rk0_v = T.alloc_var("int32")
                rk1_v = T.alloc_var("int32")

                e_raw_v = T.Cast("int32", TopkIds[t_idx, k_idx])
                valid_e = (e_raw_v >= 0) & (e_raw_v < E)
                safe_e_v = T.if_then_else(valid_e, e_raw_v, 0)
                base_k_v = K_TILES // SK
                rem_k_v = K_TILES - base_k_v * SK
                tile_start_v = bz * base_k_v + T.min(bz, rem_k_v)
                tile_cnt_v = base_k_v + T.if_then_else(bz < rem_k_v, 1, 0)
                eff_tiles_v = T.if_then_else(valid_e, tile_cnt_v, 0)
                k_base_v = tile_start_v * BK

                if use_x_sh:
                    load_elems = eff_tiles_v * BK
                    load_iters = (load_elems + THREADS - 1) // THREADS
                    for blk in T.serial(load_iters):
                        loc_i = blk * THREADS + tid
                        if loc_i < load_elems:
                            h_i = T.min(T.max(k_base_v + loc_i, 0), H - 1)
                            if x_sh_is_f32:
                                X_sh[h_i] = T.Cast(accum, X[t_idx, h_i])
                            else:
                                X_sh[h_i] = X[t_idx, h_i]
                    T.sync_threads()

                T.fill(acc, 0.0)

                has_work_v = T.if_then_else(eff_tiles_v >= 1, 1, 0)
                pair_main_v = T.if_then_else(eff_tiles_v >= 2, (eff_tiles_v - 1) // 2, 0)
                rem_start_v = pair_main_v * 2
                has_odd_v = T.if_then_else(eff_tiles_v >= 2, (eff_tiles_v - 1) - rem_start_v, 0)

                for _hw in T.serial(has_work_v):
                    T.copy(WUp[safe_e_v, k_base_v : k_base_v + BK, n0 : n0 + BN], w_f0)

                    for grp in T.serial(pair_main_v):
                        k0 = k_base_v + grp * (2 * BK)
                        k1 = k0 + BK
                        k2 = k0 + 2 * BK

                        T.copy(WUp[safe_e_v, k1 : k1 + BK, n0 : n0 + BN], w_f1)
                        for ki, ni in T.Parallel(BK, BN):
                            if use_x_sh:
                                if x_sh_is_f32:
                                    xv = X_sh[k0 + ki]
                                else:
                                    xv = T.Cast(accum, X_sh[k0 + ki])
                            else:
                                xv = T.Cast(accum, X[t_idx, k0 + ki])
                            acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f0[ki, ni])

                        T.copy(WUp[safe_e_v, k2 : k2 + BK, n0 : n0 + BN], w_f0)
                        for ki, ni in T.Parallel(BK, BN):
                            if use_x_sh:
                                if x_sh_is_f32:
                                    xv = X_sh[k1 + ki]
                                else:
                                    xv = T.Cast(accum, X_sh[k1 + ki])
                            else:
                                xv = T.Cast(accum, X[t_idx, k1 + ki])
                            acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f1[ki, ni])

                    rk0_v = k_base_v + rem_start_v * BK
                    rk1_v = rk0_v + BK
                    for _ro in T.serial(has_odd_v):
                        T.copy(WUp[safe_e_v, rk1_v : rk1_v + BK, n0 : n0 + BN], w_f1)
                    for ki, ni in T.Parallel(BK, BN):
                        if use_x_sh:
                            if x_sh_is_f32:
                                xv = X_sh[rk0_v + ki]
                            else:
                                xv = T.Cast(accum, X_sh[rk0_v + ki])
                        else:
                            xv = T.Cast(accum, X[t_idx, rk0_v + ki])
                        acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f0[ki, ni])
                    for _rob in T.serial(has_odd_v):
                        for ki, ni in T.Parallel(BK, BN):
                            if use_x_sh:
                                if x_sh_is_f32:
                                    xv = X_sh[rk1_v + ki]
                                else:
                                    xv = T.Cast(accum, X_sh[rk1_v + ki])
                            else:
                                xv = T.Cast(accum, X[t_idx, rk1_v + ki])
                            acc[ki, ni] = acc[ki, ni] + xv * T.Cast(accum, w_f1[ki, ni])

                T.reduce_sum(acc, red_f, dim=0, clear=True)
                for j in T.Parallel(BN):
                    out_sh[j] = red_f[j]
                T.sync_threads()

                if tid < BN:
                    Partials[bz, t_idx, k_idx, n0 + tid] = out_sh[tid]

        return moe_up_splitk_vec

    BN = 128
    BK = 64
    THREADS = 128
    N_TILES = (N_UP + BN - 1) // BN
    grid_x = TK if swap_grid else N_TILES
    grid_y = N_TILES if swap_grid else TK
    K_TILES = (H + BK - 1) // BK
    tiles_per_split_hint = (K_TILES + int(split_k) - 1) // int(split_k)
    k_aligned = (H % BK) == 0
    n_aligned = (N_UP % BN) == 0
    pipe_stages = 1 if use_int64 else (3 if tiles_per_split_hint >= 3 else (2 if tiles_per_split_hint >= 2 else 1))
    use_vec_int64 = use_int64 and k_aligned and n_aligned
    VEC64 = 8 if w_ts != "float32" else 4
    NCOLS_VEC64 = BN // VEC64
    KROWS_PAR64 = THREADS // NCOLS_VEC64
    K_SUB_ITERS64 = BK // KROWS_PAR64
    x_sh64_is_f32 = x_ts == "float32"
    use_x_sh64 = (H <= 8192) if x_sh64_is_f32 else (H <= 16384)
    x_sh64_ts = accum if x_sh64_is_f32 else x_ts
    X_SH64_LEN = max(256, ((H + 255) // 256) * 256) if x_sh64_is_f32 else max(512, ((H + 511) // 512) * 512)

    @T.prim_func
    def moe_up_splitk(
        X: T.Tensor((T_, H), x_ts),
        TopkIds: T.Tensor((T_, K_), "int32"),
        WUp: T.Tensor((E, H, N_UP), w_ts),
        Partials: T.Tensor((SK, T_, K_, N_UP), accum),
    ):
        with T.Kernel(grid_x, grid_y, SK, threads=THREADS) as (gx, gy, bz):
            if swap_grid:
                by = gx
                bx = gy
            else:
                bx = gx
                by = gy
            tid = T.get_thread_binding(0)
            if use_vec_int64:
                if use_x_sh64:
                    X_sh64 = T.alloc_shared((X_SH64_LEN,), x_sh64_ts)
                red_sh64 = T.alloc_shared((KROWS_PAR64, BN), accum)
                w_loc64 = T.alloc_local((VEC64,), w_ts)
                acc_loc64 = T.alloc_local((VEC64,), accum)
            else:
                X_sh = T.alloc_shared((256,), accum)
                if not use_int64:
                    W_sh = T.alloc_shared((BK, BN), w_ts)
                    acc = T.alloc_fragment((BN,), accum)

            t_idx = by // K_
            k_idx = by - t_idx * K_
            n0 = bx * BN

            e_raw = T.Cast("int32", TopkIds[t_idx, k_idx])
            valid_e = (e_raw >= 0) & (e_raw < E)
            safe_e = T.if_then_else(valid_e, e_raw, 0)
            base_k = K_TILES // SK
            rem_k = K_TILES - base_k * SK
            tile_start = bz * base_k + T.min(bz, rem_k)
            tile_cnt = base_k + T.if_then_else(bz < rem_k, 1, 0)
            eff_tiles = T.if_then_else(valid_e, tile_cnt, 0)
            k_base = tile_start * BK

            if not use_int64:
                T.fill(acc, 0.0)
            if pipe_stages >= 2:
                for step in T.Pipelined(eff_tiles, num_stages=pipe_stages):
                    for kk in T.Parallel(BK):
                        h_idx = k_base + step * BK + kk
                        if k_aligned:
                            X_sh[kk] = T.Cast(accum, X[t_idx, h_idx])
                        else:
                            X_sh[kk] = T.if_then_else(
                                h_idx < H,
                                T.Cast(accum, X[t_idx, T.min(h_idx, H - 1)]),
                                0.0,
                            )
                    T.copy(
                        WUp[safe_e, k_base + step * BK : k_base + step * BK + BK, n0 : n0 + BN],
                        W_sh,
                    )
                    for kk in T.serial(BK):
                        for j in T.Parallel(BN):
                            acc[j] = acc[j] + X_sh[kk] * T.Cast(accum, W_sh[kk, j])
            elif use_vec_int64:
                safe_e64 = T.Cast("int64", safe_e)
                lane_n = tid % NCOLS_VEC64
                row_k = tid // NCOLS_VEC64
                n_vec = n0 + lane_n * VEC64
                acc_s = T.alloc_var("float32")

                if use_x_sh64:
                    load_elems = eff_tiles * BK
                    load_iters = (load_elems + THREADS - 1) // THREADS
                    for blk in T.serial(load_iters):
                        loc_i = blk * THREADS + tid
                        if loc_i < load_elems:
                            h_i = k_base + loc_i
                            if x_sh64_is_f32:
                                X_sh64[h_i] = T.Cast(accum, X[t_idx, h_i])
                            else:
                                X_sh64[h_i] = X[t_idx, h_i]
                    T.sync_threads()

                for u in T.unroll(VEC64):
                    acc_loc64[u] = 0.0

                for step in T.serial(eff_tiles):
                    for kr in T.serial(K_SUB_ITERS64):
                        h_row = k_base + step * BK + kr * KROWS_PAR64 + row_k
                        if use_x_sh64:
                            if x_sh64_is_f32:
                                xv_v = X_sh64[h_row]
                            else:
                                xv_v = T.Cast(accum, X_sh64[h_row])
                        else:
                            xv_v = T.Cast(accum, X[t_idx, h_row])
                        for u in T.vectorized(VEC64):
                            w_loc64[u] = WUp[safe_e64, h_row, n_vec + u]
                        for u in T.unroll(VEC64):
                            acc_loc64[u] = acc_loc64[u] + xv_v * T.Cast(accum, w_loc64[u])

                for u in T.unroll(VEC64):
                    red_sh64[row_k, lane_n * VEC64 + u] = acc_loc64[u]
                T.sync_threads()

                acc_s = 0.0
                for rk in T.unroll(KROWS_PAR64):
                    acc_s = acc_s + red_sh64[rk, tid]
                Partials[bz, t_idx, k_idx, n0 + tid] = acc_s
            elif use_int64:
                safe_e64 = T.Cast("int64", safe_e)
                n_col_v = n0 + tid
                safe_n = T.min(n_col_v, N_UP - 1)
                acc_s = T.alloc_var("float32")
                acc_s = 0.0
                for step in T.serial(eff_tiles):
                    if tid < BK:
                        h_idx = k_base + step * BK + tid
                        if k_aligned:
                            X_sh[tid] = T.Cast(accum, X[t_idx, h_idx])
                        else:
                            X_sh[tid] = T.if_then_else(
                                h_idx < H,
                                T.Cast(accum, X[t_idx, T.min(h_idx, H - 1)]),
                                0.0,
                            )
                    T.sync_threads()
                    for kk in T.serial(BK):
                        h_row = k_base + step * BK + kk
                        if k_aligned:
                            acc_s = acc_s + X_sh[kk] * T.Cast(accum, WUp[safe_e64, h_row, safe_n])
                        else:
                            if h_row < H:
                                acc_s = acc_s + X_sh[kk] * T.Cast(accum, WUp[safe_e64, h_row, safe_n])
                    T.sync_threads()
                if n_col_v < N_UP:
                    Partials[bz, t_idx, k_idx, n_col_v] = acc_s
            else:
                for step in T.serial(eff_tiles):
                    for kk in T.Parallel(BK):
                        h_idx = k_base + step * BK + kk
                        if k_aligned:
                            X_sh[kk] = T.Cast(accum, X[t_idx, h_idx])
                        else:
                            X_sh[kk] = T.if_then_else(
                                h_idx < H,
                                T.Cast(accum, X[t_idx, T.min(h_idx, H - 1)]),
                                0.0,
                            )
                    T.copy(
                        WUp[safe_e, k_base + step * BK : k_base + step * BK + BK, n0 : n0 + BN],
                        W_sh,
                    )
                    for kk in T.serial(BK):
                        for j in T.Parallel(BN):
                            acc[j] = acc[j] + X_sh[kk] * T.Cast(accum, W_sh[kk, j])

            if not use_int64:
                for j in T.Parallel(BN):
                    n_col = n0 + j
                    if n_col < N_UP:
                        Partials[bz, t_idx, k_idx, n_col] = acc[j]

    return moe_up_splitk


def make_moe_up_reduce_act_prim_func(
    *,
    tokens: int,
    k: int,
    experts: int,
    n_up: int,
    inter: int,
    split_k: int,
    activation: str,
    has_bias: bool,
    out_dtype,
    bias_dtype,
    act_limit: float | None = None,
    has_separate_gate: bool = False,
    has_gate_bias: bool = False,
    gate_bias_dtype=None,
):
    """Build Kernel 2: FP32 split-K reduction + optional bias + activation ``@T.prim_func``.

    Grid: ``(ceildiv(inter, 64), tokens * k)``, ``threads = 64``.

    Buffer contract (``out_idx=None``):
        Inputs (0..4): ``(Partials [SPLIT_K, T, K, N_up], PartialsUp [PU_SK, PU_T, PU_K, PU_I],
        TopkIds [T, K], WGateBias [BG_E, BG_N], WUpBias [B_E, B_N])``
        Output (5): ``Inter [T, K, I]`` (``out_dtype``)
    """
    _ = split_k
    out_ts = _dtype_str(out_dtype)
    bias_ts = _dtype_str(bias_dtype)
    gate_bias_ts = _dtype_str(bias_dtype if gate_bias_dtype is None else gate_bias_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    K_ = int(k)
    E = int(experts)
    N_UP = int(n_up)
    I_ = int(inter)
    SK = tilelang_dynamic("SK", "int32")
    TK = T_ * K_
    B_E = E if has_bias else 1
    B_N = N_UP if has_bias else 1
    BG_E = E if (has_separate_gate and has_gate_bias) else 1
    BG_N = I_ if (has_separate_gate and has_gate_bias) else 1
    PU_SK = SK if has_separate_gate else 1
    PU_T = T_ if has_separate_gate else 1
    PU_K = K_ if has_separate_gate else 1
    PU_I = I_ if has_separate_gate else 1
    use_vec_red = (I_ >= 128) and ((I_ % 128) == 0)
    VEC = 4
    if use_vec_red:
        BV = 32
        THREADS = 32
        IV = I_ // VEC
        N_UP_V = N_UP // VEC
        I_TILES = (IV + BV - 1) // BV
    else:
        BN = 64
        THREADS = 64
        I_TILES = (I_ + BN - 1) // BN
    swap_grid = (int(tokens) * K_) > 65535
    grid_x = TK if swap_grid else I_TILES
    grid_y = I_TILES if swap_grid else TK

    is_gated = activation in GATED_ACTIVATIONS
    use_relu2 = activation == "relu2"
    use_silu = activation == "silu"
    use_swiglu = activation == "swiglu"
    use_clamped_swiglu = activation == "clamped_swiglu"
    limit_f = float(act_limit) if use_clamped_swiglu else 0.0
    neg_limit_f = -limit_f
    neg_log2e = _NEG_LOG2E
    neg_two_log2e = _NEG_TWO_LOG2E
    gelu_c = _GELU_C
    gelu_a = _GELU_A

    if use_vec_red:
        PU_IV = IV if has_separate_gate else 1
        PU_VEC = VEC if has_separate_gate else 1
        B_NV = N_UP_V if has_bias else 1
        B_VEC = VEC if has_bias else 1
        BG_NV = IV if (has_separate_gate and has_gate_bias) else 1
        BG_VEC = VEC if (has_separate_gate and has_gate_bias) else 1

        @T.prim_func
        def moe_up_reduce_act_vec(
            Partials: T.Tensor((SK, T_, K_, N_UP_V, VEC), accum),
            PartialsUp: T.Tensor((PU_SK, PU_T, PU_K, PU_IV, PU_VEC), accum),
            TopkIds: T.Tensor((T_, K_), "int32"),
            WGateBias: T.Tensor((BG_E, BG_NV, BG_VEC), gate_bias_ts),
            WUpBias: T.Tensor((B_E, B_NV, B_VEC), bias_ts),
            Inter: T.Tensor((T_, K_, IV, VEC), out_ts),
        ):
            with T.Kernel(grid_x, grid_y, threads=THREADS) as (gx, gy):
                if swap_grid:
                    by = gx
                    bx = gy
                else:
                    bx = gx
                    by = gy
                t_idx = by // K_
                k_idx = by - t_idx * K_
                v0 = bx * BV

                g_acc = T.alloc_fragment((BV, VEC), accum)
                tmp_f = T.alloc_fragment((BV, VEC), accum)
                if is_gated:
                    u_acc = T.alloc_fragment((BV, VEC), accum)
                if has_separate_gate and has_gate_bias:
                    gb_f = T.alloc_fragment((BV, VEC), gate_bias_ts)
                if has_bias:
                    ub_f = T.alloc_fragment((BV, VEC), bias_ts)
                out_f = T.alloc_fragment((BV, VEC), out_ts)

                e_raw = T.Cast("int32", TopkIds[t_idx, k_idx])
                valid_e = (e_raw >= 0) & (e_raw < E)
                safe_e = T.if_then_else(valid_e, e_raw, 0)
                is_valid_e = T.if_then_else(valid_e, 1, 0)

                for i, e in T.Parallel(BV, VEC):
                    out_f[i, e] = T.Cast(out_ts, 0.0)

                for _ve in T.serial(is_valid_e):
                    T.fill(g_acc, 0.0)
                    if is_gated:
                        T.fill(u_acc, 0.0)
                        for sk in T.serial(SK):
                            T.copy(Partials[sk, t_idx, k_idx, v0 : v0 + BV, :], tmp_f)
                            for i, e in T.Parallel(BV, VEC):
                                g_acc[i, e] = g_acc[i, e] + tmp_f[i, e]
                            if has_separate_gate:
                                T.copy(PartialsUp[sk, t_idx, k_idx, v0 : v0 + BV, :], tmp_f)
                            else:
                                T.copy(Partials[sk, t_idx, k_idx, IV + v0 : IV + v0 + BV, :], tmp_f)
                            for i, e in T.Parallel(BV, VEC):
                                u_acc[i, e] = u_acc[i, e] + tmp_f[i, e]
                        if has_separate_gate:
                            if has_gate_bias:
                                T.copy(WGateBias[safe_e, v0 : v0 + BV, :], gb_f)
                                for i, e in T.Parallel(BV, VEC):
                                    g_acc[i, e] = g_acc[i, e] + T.Cast(accum, gb_f[i, e])
                            if has_bias:
                                T.copy(WUpBias[safe_e, v0 : v0 + BV, :], ub_f)
                                for i, e in T.Parallel(BV, VEC):
                                    u_acc[i, e] = u_acc[i, e] + T.Cast(accum, ub_f[i, e])
                        else:
                            if has_bias:
                                T.copy(WUpBias[safe_e, v0 : v0 + BV, :], ub_f)
                                for i, e in T.Parallel(BV, VEC):
                                    g_acc[i, e] = g_acc[i, e] + T.Cast(accum, ub_f[i, e])
                                T.copy(WUpBias[safe_e, IV + v0 : IV + v0 + BV, :], ub_f)
                                for i, e in T.Parallel(BV, VEC):
                                    u_acc[i, e] = u_acc[i, e] + T.Cast(accum, ub_f[i, e])
                        for i, e in T.Parallel(BV, VEC):
                            gv_j = g_acc[i, e]
                            uv_j = u_acc[i, e]
                            if use_swiglu:
                                e_j = T.exp2(neg_log2e * T.abs(gv_j))
                                sig_j = T.if_then_else(gv_j >= 0.0, 1.0 / (1.0 + e_j), e_j / (1.0 + e_j))
                                out_f[i, e] = T.Cast(out_ts, (gv_j * sig_j) * uv_j)
                            elif use_clamped_swiglu:
                                gv_c = T.min(gv_j, limit_f)
                                uv_c = T.max(T.min(uv_j, limit_f), neg_limit_f)
                                e_j = T.exp2(neg_log2e * T.abs(gv_c))
                                sig_j = T.if_then_else(gv_c >= 0.0, 1.0 / (1.0 + e_j), e_j / (1.0 + e_j))
                                out_f[i, e] = T.Cast(out_ts, (gv_c * sig_j) * uv_c)
                            else:
                                inner_j = gelu_c * (gv_j + gelu_a * gv_j * gv_j * gv_j)
                                z_j = T.exp2(neg_two_log2e * T.abs(inner_j))
                                t_j = (1.0 - z_j) / (1.0 + z_j)
                                tanh_j = T.if_then_else(inner_j >= 0.0, t_j, 0.0 - t_j)
                                out_f[i, e] = T.Cast(out_ts, (0.5 * gv_j * (1.0 + tanh_j)) * uv_j)
                    else:
                        for sk in T.serial(SK):
                            T.copy(Partials[sk, t_idx, k_idx, v0 : v0 + BV, :], tmp_f)
                            for i, e in T.Parallel(BV, VEC):
                                g_acc[i, e] = g_acc[i, e] + tmp_f[i, e]
                        if has_bias:
                            T.copy(WUpBias[safe_e, v0 : v0 + BV, :], ub_f)
                            for i, e in T.Parallel(BV, VEC):
                                g_acc[i, e] = g_acc[i, e] + T.Cast(accum, ub_f[i, e])
                        for i, e in T.Parallel(BV, VEC):
                            gv_j = g_acc[i, e]
                            if use_relu2:
                                r_j = T.max(gv_j, 0.0)
                                out_f[i, e] = T.Cast(out_ts, r_j * r_j)
                            elif use_silu:
                                e_j = T.exp2(neg_log2e * T.abs(gv_j))
                                sig_j = T.if_then_else(gv_j >= 0.0, 1.0 / (1.0 + e_j), e_j / (1.0 + e_j))
                                out_f[i, e] = T.Cast(out_ts, gv_j * sig_j)
                            else:
                                inner_j = gelu_c * (gv_j + gelu_a * gv_j * gv_j * gv_j)
                                z_j = T.exp2(neg_two_log2e * T.abs(inner_j))
                                t_j = (1.0 - z_j) / (1.0 + z_j)
                                tanh_j = T.if_then_else(inner_j >= 0.0, t_j, 0.0 - t_j)
                                out_f[i, e] = T.Cast(out_ts, 0.5 * gv_j * (1.0 + tanh_j))

                T.copy(out_f, Inter[t_idx, k_idx, v0 : v0 + BV, :])

        return moe_up_reduce_act_vec

    @T.prim_func
    def moe_up_reduce_act(
        Partials: T.Tensor((SK, T_, K_, N_UP), accum),
        PartialsUp: T.Tensor((PU_SK, PU_T, PU_K, PU_I), accum),
        TopkIds: T.Tensor((T_, K_), "int32"),
        WGateBias: T.Tensor((BG_E, BG_N), gate_bias_ts),
        WUpBias: T.Tensor((B_E, B_N), bias_ts),
        Inter: T.Tensor((T_, K_, I_), out_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=THREADS) as (gx, gy):
            if swap_grid:
                by = gx
                bx = gy
            else:
                bx = gx
                by = gy
            tid = T.get_thread_binding(0)
            t_idx = by // K_
            k_idx = by - t_idx * K_
            i_col = bx * BN + tid

            e_v = T.alloc_var("int32")
            gv_v = T.alloc_var("float32")
            uv_v = T.alloc_var("float32")
            act_v = T.alloc_var("float32")
            r_v = T.alloc_var("float32")
            e_exp_v = T.alloc_var("float32")
            sig_v = T.alloc_var("float32")
            inner_v = T.alloc_var("float32")
            z_v = T.alloc_var("float32")
            t_v = T.alloc_var("float32")
            tanh_v = T.alloc_var("float32")

            if i_col < I_:
                e_v = T.Cast("int32", TopkIds[t_idx, k_idx])
                if (e_v >= 0) & (e_v < E):
                    gv_v = 0.0
                    if is_gated:
                        uv_v = 0.0
                        for sk in T.serial(SK):
                            gv_v = gv_v + Partials[sk, t_idx, k_idx, i_col]
                            if has_separate_gate:
                                uv_v = uv_v + PartialsUp[sk, t_idx, k_idx, i_col]
                            else:
                                uv_v = uv_v + Partials[sk, t_idx, k_idx, I_ + i_col]
                        if has_separate_gate:
                            if has_gate_bias:
                                gv_v = gv_v + T.Cast(accum, WGateBias[e_v, i_col])
                            if has_bias:
                                uv_v = uv_v + T.Cast(accum, WUpBias[e_v, i_col])
                        else:
                            if has_bias:
                                gv_v = gv_v + T.Cast(accum, WUpBias[e_v, i_col])
                                uv_v = uv_v + T.Cast(accum, WUpBias[e_v, I_ + i_col])
                        if use_swiglu:
                            e_exp_v = T.exp2(neg_log2e * T.abs(gv_v))
                            sig_v = T.if_then_else(gv_v >= 0.0, 1.0 / (1.0 + e_exp_v), e_exp_v / (1.0 + e_exp_v))
                            act_v = (gv_v * sig_v) * uv_v
                        elif use_clamped_swiglu:
                            gv_v = T.min(gv_v, limit_f)
                            uv_v = T.max(T.min(uv_v, limit_f), neg_limit_f)
                            e_exp_v = T.exp2(neg_log2e * T.abs(gv_v))
                            sig_v = T.if_then_else(gv_v >= 0.0, 1.0 / (1.0 + e_exp_v), e_exp_v / (1.0 + e_exp_v))
                            act_v = (gv_v * sig_v) * uv_v
                        else:
                            inner_v = gelu_c * (gv_v + gelu_a * gv_v * gv_v * gv_v)
                            z_v = T.exp2(neg_two_log2e * T.abs(inner_v))
                            t_v = (1.0 - z_v) / (1.0 + z_v)
                            tanh_v = T.if_then_else(inner_v >= 0.0, t_v, 0.0 - t_v)
                            act_v = (0.5 * gv_v * (1.0 + tanh_v)) * uv_v
                    else:
                        for sk in T.serial(SK):
                            gv_v = gv_v + Partials[sk, t_idx, k_idx, i_col]
                        if has_bias:
                            gv_v = gv_v + T.Cast(accum, WUpBias[e_v, i_col])
                        if use_relu2:
                            r_v = T.max(gv_v, 0.0)
                            act_v = r_v * r_v
                        elif use_silu:
                            e_exp_v = T.exp2(neg_log2e * T.abs(gv_v))
                            sig_v = T.if_then_else(gv_v >= 0.0, 1.0 / (1.0 + e_exp_v), e_exp_v / (1.0 + e_exp_v))
                            act_v = gv_v * sig_v
                        else:
                            inner_v = gelu_c * (gv_v + gelu_a * gv_v * gv_v * gv_v)
                            z_v = T.exp2(neg_two_log2e * T.abs(inner_v))
                            t_v = (1.0 - z_v) / (1.0 + z_v)
                            tanh_v = T.if_then_else(inner_v >= 0.0, t_v, 0.0 - t_v)
                            act_v = 0.5 * gv_v * (1.0 + tanh_v)
                    Inter[t_idx, k_idx, i_col] = T.Cast(out_ts, act_v)
                else:
                    Inter[t_idx, k_idx, i_col] = T.Cast(out_ts, 0.0)

    return moe_up_reduce_act


def make_moe_down_splitk_prim_func(
    *,
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    inter: int,
    split_k: int,
    inter_dtype,
    w_dtype,
    transpose_weights: bool = False,
):
    """Build Kernel 3: direct-indexed balanced split-K down projection ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Inputs (0..2): ``(Inter [T, K, I], TopkIds [T, K], WDown [E, I, H] | [E, H, I])``
        Output (3): ``Partials [SPLIT_K, T, K, H]`` (``float32``)
    """
    in_ts = _dtype_str(inter_dtype)
    w_ts = _dtype_str(w_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    H = int(hidden)
    K_ = int(k)
    E = int(experts)
    I_ = int(inter)
    SK = tilelang_dynamic("SK", "int32")
    TK = T_ * K_
    swap_grid = (int(tokens) * K_) > 65535
    use_int64 = (E * I_ * H) >= _INT32_ELEM_LIMIT

    if transpose_weights:
        ROWS = 4
        BK = 128
        THREADS = 128
        H_TILES = (H + ROWS - 1) // ROWS
        grid_x = TK if swap_grid else H_TILES
        grid_y = H_TILES if swap_grid else TK
        K_TILES = (I_ + BK - 1) // BK
        tiles_per_split_hint = (K_TILES + int(split_k) - 1) // int(split_k)
        k_aligned = (I_ % BK) == 0
        pipe_stages_t = 1 if use_int64 else (3 if tiles_per_split_hint >= 3 else (2 if tiles_per_split_hint >= 2 else 1))

        @T.prim_func
        def moe_down_splitk_t(
            Inter: T.Tensor((T_, K_, I_), in_ts),
            TopkIds: T.Tensor((T_, K_), "int32"),
            WDown: T.Tensor((E, H, I_), w_ts),
            Partials: T.Tensor((SK, T_, K_, H), accum),
        ):
            with T.Kernel(grid_x, grid_y, SK, threads=THREADS) as (gx, gy, bz):
                if swap_grid:
                    by = gx
                    bx = gy
                else:
                    bx = gx
                    by = gy
                tid = T.get_thread_binding(0)
                warp_id = tid // 32
                lane = tid - warp_id * 32
                t_idx = by // K_
                k_idx = by - t_idx * K_
                h0 = bx * ROWS

                W_sh = T.alloc_shared((ROWS, BK), w_ts)
                I_sh = T.alloc_shared((256,), accum)
                red_sh = T.alloc_shared((ROWS, 64), accum)
                acc_v = T.alloc_var("float32")

                e_raw = T.Cast("int32", TopkIds[t_idx, k_idx])
                valid_e = (e_raw >= 0) & (e_raw < E)
                safe_e = T.if_then_else(valid_e, e_raw, 0)
                base_k = K_TILES // SK
                rem_k = K_TILES - base_k * SK
                tile_start = bz * base_k + T.min(bz, rem_k)
                tile_cnt = base_k + T.if_then_else(bz < rem_k, 1, 0)
                eff_tiles = T.if_then_else(valid_e, tile_cnt, 0)
                k_base = tile_start * BK

                acc_v = 0.0
                if pipe_stages_t >= 2:
                    for step in T.Pipelined(eff_tiles, num_stages=pipe_stages_t):
                        T.copy(
                            WDown[safe_e, h0 : h0 + ROWS, k_base + step * BK : k_base + step * BK + BK],
                            W_sh,
                        )
                        for kk in T.Parallel(BK):
                            i_load = k_base + step * BK + kk
                            if k_aligned:
                                I_sh[kk] = T.Cast(accum, Inter[t_idx, k_idx, i_load])
                            else:
                                I_sh[kk] = T.if_then_else(
                                    i_load < I_,
                                    T.Cast(accum, Inter[t_idx, k_idx, T.min(i_load, I_ - 1)]),
                                    0.0,
                                )
                        for u in T.unroll(4):
                            kk = u * 32 + lane
                            acc_v = acc_v + I_sh[kk] * T.Cast(accum, W_sh[warp_id, kk])
                elif use_int64:
                    safe_e64 = T.Cast("int64", safe_e)
                    row_out_v = h0 + warp_id
                    safe_row = T.min(row_out_v, H - 1)
                    for step in T.serial(eff_tiles):
                        i_load = k_base + step * BK + tid
                        if k_aligned:
                            I_sh[tid] = T.Cast(accum, Inter[t_idx, k_idx, i_load])
                        else:
                            I_sh[tid] = T.if_then_else(
                                i_load < I_,
                                T.Cast(accum, Inter[t_idx, k_idx, T.min(i_load, I_ - 1)]),
                                0.0,
                            )
                        T.sync_threads()
                        for u in T.unroll(4):
                            kk = u * 32 + lane
                            i_col = k_base + step * BK + kk
                            if k_aligned:
                                acc_v = acc_v + I_sh[kk] * T.Cast(accum, WDown[safe_e64, safe_row, i_col])
                            else:
                                if i_col < I_:
                                    acc_v = acc_v + I_sh[kk] * T.Cast(accum, WDown[safe_e64, safe_row, i_col])
                        T.sync_threads()
                else:
                    for step in T.serial(eff_tiles):
                        T.copy(
                            WDown[safe_e, h0 : h0 + ROWS, k_base + step * BK : k_base + step * BK + BK],
                            W_sh,
                        )
                        i_load = k_base + step * BK + tid
                        if k_aligned:
                            I_sh[tid] = T.Cast(accum, Inter[t_idx, k_idx, i_load])
                        else:
                            I_sh[tid] = T.if_then_else(
                                i_load < I_,
                                T.Cast(accum, Inter[t_idx, k_idx, T.min(i_load, I_ - 1)]),
                                0.0,
                            )
                        T.sync_threads()
                        for u in T.unroll(4):
                            kk = u * 32 + lane
                            acc_v = acc_v + I_sh[kk] * T.Cast(accum, W_sh[warp_id, kk])
                        T.sync_threads()

                red_sh[warp_id, lane] = acc_v
                T.sync_threads()

                for s_idx in T.unroll(5):
                    stride = 16 >> s_idx
                    if lane < stride:
                        red_sh[warp_id, lane] = red_sh[warp_id, lane] + red_sh[warp_id, lane + stride]
                    T.sync_threads()

                if lane == 0:
                    row_out = h0 + warp_id
                    if row_out < H:
                        Partials[bz, t_idx, k_idx, row_out] = red_sh[warp_id, 0]

        return moe_down_splitk_t

    BN_VEC, BK_VEC, THREADS_VEC, use_vec_w = resolve_direct_moe_tile(
        k=K_,
        k_in=I_,
        n_out=H,
        experts=E,
        w_dtype=w_dtype,
        transpose_weights=False,
    )
    if use_vec_w:
        BN = BN_VEC
        BK = BK_VEC
        THREADS = THREADS_VEC
        H_TILES = H // BN
        K_TILES = I_ // BK
        vec_swap_grid = swap_grid or ((E == 1) and (H_TILES <= 65535))
        grid_x = TK if vec_swap_grid else H_TILES
        grid_y = H_TILES if vec_swap_grid else TK
        i_sh_is_f32 = in_ts == "float32"
        use_i_sh = (I_ <= 8192) if i_sh_is_f32 else (I_ <= 16384)
        i_sh_ts = accum if i_sh_is_f32 else in_ts
        I_SH_LEN = max(256, ((I_ + 255) // 256) * 256) if i_sh_is_f32 else max(512, ((I_ + 511) // 512) * 512)

        @T.prim_func
        def moe_down_splitk_vec(
            Inter: T.Tensor((T_, K_, I_), in_ts),
            TopkIds: T.Tensor((T_, K_), "int32"),
            WDown: T.Tensor((E, I_, H), w_ts),
            Partials: T.Tensor((SK, T_, K_, H), accum),
        ):
            with T.Kernel(grid_x, grid_y, SK, threads=THREADS) as (gx, gy, bz):
                if vec_swap_grid:
                    by = gx
                    bx = gy
                else:
                    bx = gx
                    by = gy
                tid = T.get_thread_binding(0)
                t_idx = by // K_
                k_idx = by - t_idx * K_
                h0 = bx * BN

                if use_i_sh:
                    I_sh = T.alloc_shared((I_SH_LEN,), i_sh_ts)
                out_sh = T.alloc_shared((256,), accum)
                w_f0 = T.alloc_fragment((BK, BN), w_ts)
                w_f1 = T.alloc_fragment((BK, BN), w_ts)
                acc = T.alloc_fragment((BK, BN), accum)
                red_f = T.alloc_fragment((BN,), accum)

                e_raw_v = T.alloc_var("int32")
                safe_e_v = T.alloc_var("int32")
                base_k_v = T.alloc_var("int32")
                rem_k_v = T.alloc_var("int32")
                tile_start_v = T.alloc_var("int32")
                tile_cnt_v = T.alloc_var("int32")
                eff_tiles_v = T.alloc_var("int32")
                k_base_v = T.alloc_var("int32")
                has_work_v = T.alloc_var("int32")
                pair_main_v = T.alloc_var("int32")
                rem_start_v = T.alloc_var("int32")
                has_odd_v = T.alloc_var("int32")
                rk0_v = T.alloc_var("int32")
                rk1_v = T.alloc_var("int32")

                e_raw_v = T.Cast("int32", TopkIds[t_idx, k_idx])
                valid_e = (e_raw_v >= 0) & (e_raw_v < E)
                safe_e_v = T.if_then_else(valid_e, e_raw_v, 0)
                base_k_v = K_TILES // SK
                rem_k_v = K_TILES - base_k_v * SK
                tile_start_v = bz * base_k_v + T.min(bz, rem_k_v)
                tile_cnt_v = base_k_v + T.if_then_else(bz < rem_k_v, 1, 0)
                eff_tiles_v = T.if_then_else(valid_e, tile_cnt_v, 0)
                k_base_v = tile_start_v * BK

                if use_i_sh:
                    load_elems = eff_tiles_v * BK
                    load_iters = (load_elems + THREADS - 1) // THREADS
                    for blk in T.serial(load_iters):
                        loc_i = blk * THREADS + tid
                        if loc_i < load_elems:
                            ii = T.min(T.max(k_base_v + loc_i, 0), I_ - 1)
                            if i_sh_is_f32:
                                I_sh[ii] = T.Cast(accum, Inter[t_idx, k_idx, ii])
                            else:
                                I_sh[ii] = Inter[t_idx, k_idx, ii]
                    T.sync_threads()

                T.fill(acc, 0.0)

                has_work_v = T.if_then_else(eff_tiles_v >= 1, 1, 0)
                pair_main_v = T.if_then_else(eff_tiles_v >= 2, (eff_tiles_v - 1) // 2, 0)
                rem_start_v = pair_main_v * 2
                has_odd_v = T.if_then_else(eff_tiles_v >= 2, (eff_tiles_v - 1) - rem_start_v, 0)

                for _hw in T.serial(has_work_v):
                    T.copy(WDown[safe_e_v, k_base_v : k_base_v + BK, h0 : h0 + BN], w_f0)

                    for grp in T.serial(pair_main_v):
                        k0 = k_base_v + grp * (2 * BK)
                        k1 = k0 + BK
                        k2 = k0 + 2 * BK

                        T.copy(WDown[safe_e_v, k1 : k1 + BK, h0 : h0 + BN], w_f1)
                        for ki, ni in T.Parallel(BK, BN):
                            if use_i_sh:
                                if i_sh_is_f32:
                                    iv = I_sh[k0 + ki]
                                else:
                                    iv = T.Cast(accum, I_sh[k0 + ki])
                            else:
                                iv = T.Cast(accum, Inter[t_idx, k_idx, k0 + ki])
                            acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])

                        T.copy(WDown[safe_e_v, k2 : k2 + BK, h0 : h0 + BN], w_f0)
                        for ki, ni in T.Parallel(BK, BN):
                            if use_i_sh:
                                if i_sh_is_f32:
                                    iv = I_sh[k1 + ki]
                                else:
                                    iv = T.Cast(accum, I_sh[k1 + ki])
                            else:
                                iv = T.Cast(accum, Inter[t_idx, k_idx, k1 + ki])
                            acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f1[ki, ni])

                    rk0_v = k_base_v + rem_start_v * BK
                    rk1_v = rk0_v + BK
                    for _ro in T.serial(has_odd_v):
                        T.copy(WDown[safe_e_v, rk1_v : rk1_v + BK, h0 : h0 + BN], w_f1)
                    for ki, ni in T.Parallel(BK, BN):
                        if use_i_sh:
                            if i_sh_is_f32:
                                iv = I_sh[rk0_v + ki]
                            else:
                                iv = T.Cast(accum, I_sh[rk0_v + ki])
                        else:
                            iv = T.Cast(accum, Inter[t_idx, k_idx, rk0_v + ki])
                        acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f0[ki, ni])
                    for _rob in T.serial(has_odd_v):
                        for ki, ni in T.Parallel(BK, BN):
                            if use_i_sh:
                                if i_sh_is_f32:
                                    iv = I_sh[rk1_v + ki]
                                else:
                                    iv = T.Cast(accum, I_sh[rk1_v + ki])
                            else:
                                iv = T.Cast(accum, Inter[t_idx, k_idx, rk1_v + ki])
                            acc[ki, ni] = acc[ki, ni] + iv * T.Cast(accum, w_f1[ki, ni])

                T.reduce_sum(acc, red_f, dim=0, clear=True)
                for j in T.Parallel(BN):
                    out_sh[j] = red_f[j]
                T.sync_threads()

                if tid < BN:
                    Partials[bz, t_idx, k_idx, h0 + tid] = out_sh[tid]

        return moe_down_splitk_vec

    BN = 128
    BK = 64
    THREADS = 128
    H_TILES = (H + BN - 1) // BN
    grid_x = TK if swap_grid else H_TILES
    grid_y = H_TILES if swap_grid else TK
    K_TILES = (I_ + BK - 1) // BK
    tiles_per_split_hint = (K_TILES + int(split_k) - 1) // int(split_k)
    k_aligned = (I_ % BK) == 0
    h_aligned = (H % BN) == 0
    pipe_stages = 1 if use_int64 else (3 if tiles_per_split_hint >= 3 else (2 if tiles_per_split_hint >= 2 else 1))
    use_vec_int64 = use_int64 and k_aligned and h_aligned
    VEC64 = 8 if w_ts != "float32" else 4
    NCOLS_VEC64 = BN // VEC64
    KROWS_PAR64 = THREADS // NCOLS_VEC64
    K_SUB_ITERS64 = BK // KROWS_PAR64
    i_sh64_is_f32 = in_ts == "float32"
    use_i_sh64 = (I_ <= 8192) if i_sh64_is_f32 else (I_ <= 16384)
    i_sh64_ts = accum if i_sh64_is_f32 else in_ts
    I_SH64_LEN = max(256, ((I_ + 255) // 256) * 256) if i_sh64_is_f32 else max(512, ((I_ + 511) // 512) * 512)

    @T.prim_func
    def moe_down_splitk(
        Inter: T.Tensor((T_, K_, I_), in_ts),
        TopkIds: T.Tensor((T_, K_), "int32"),
        WDown: T.Tensor((E, I_, H), w_ts),
        Partials: T.Tensor((SK, T_, K_, H), accum),
    ):
        with T.Kernel(grid_x, grid_y, SK, threads=THREADS) as (gx, gy, bz):
            if swap_grid:
                by = gx
                bx = gy
            else:
                bx = gx
                by = gy
            tid = T.get_thread_binding(0)
            if use_vec_int64:
                if use_i_sh64:
                    I_sh64 = T.alloc_shared((I_SH64_LEN,), i_sh64_ts)
                red_sh64 = T.alloc_shared((KROWS_PAR64, BN), accum)
                w_loc64 = T.alloc_local((VEC64,), w_ts)
                acc_loc64 = T.alloc_local((VEC64,), accum)
            else:
                I_sh = T.alloc_shared((256,), accum)
                if not use_int64:
                    W_sh = T.alloc_shared((BK, BN), w_ts)
                    acc = T.alloc_fragment((BN,), accum)

            t_idx = by // K_
            k_idx = by - t_idx * K_
            h0 = bx * BN

            e_raw = T.Cast("int32", TopkIds[t_idx, k_idx])
            valid_e = (e_raw >= 0) & (e_raw < E)
            safe_e = T.if_then_else(valid_e, e_raw, 0)
            base_k = K_TILES // SK
            rem_k = K_TILES - base_k * SK
            tile_start = bz * base_k + T.min(bz, rem_k)
            tile_cnt = base_k + T.if_then_else(bz < rem_k, 1, 0)
            eff_tiles = T.if_then_else(valid_e, tile_cnt, 0)
            k_base = tile_start * BK

            if not use_int64:
                T.fill(acc, 0.0)
            if pipe_stages >= 2:
                for step in T.Pipelined(eff_tiles, num_stages=pipe_stages):
                    for kk in T.Parallel(BK):
                        i_idx = k_base + step * BK + kk
                        if k_aligned:
                            I_sh[kk] = T.Cast(accum, Inter[t_idx, k_idx, i_idx])
                        else:
                            I_sh[kk] = T.if_then_else(
                                i_idx < I_,
                                T.Cast(accum, Inter[t_idx, k_idx, T.min(i_idx, I_ - 1)]),
                                0.0,
                            )
                    T.copy(
                        WDown[safe_e, k_base + step * BK : k_base + step * BK + BK, h0 : h0 + BN],
                        W_sh,
                    )
                    for kk in T.serial(BK):
                        for j in T.Parallel(BN):
                            acc[j] = acc[j] + I_sh[kk] * T.Cast(accum, W_sh[kk, j])
            elif use_vec_int64:
                safe_e64 = T.Cast("int64", safe_e)
                lane_h = tid % NCOLS_VEC64
                row_k = tid // NCOLS_VEC64
                h_vec = h0 + lane_h * VEC64
                acc_s = T.alloc_var("float32")

                if use_i_sh64:
                    load_elems = eff_tiles * BK
                    load_iters = (load_elems + THREADS - 1) // THREADS
                    for blk in T.serial(load_iters):
                        loc_i = blk * THREADS + tid
                        if loc_i < load_elems:
                            ii = k_base + loc_i
                            if i_sh64_is_f32:
                                I_sh64[ii] = T.Cast(accum, Inter[t_idx, k_idx, ii])
                            else:
                                I_sh64[ii] = Inter[t_idx, k_idx, ii]
                    T.sync_threads()

                for u in T.unroll(VEC64):
                    acc_loc64[u] = 0.0

                for step in T.serial(eff_tiles):
                    for kr in T.serial(K_SUB_ITERS64):
                        i_row = k_base + step * BK + kr * KROWS_PAR64 + row_k
                        if use_i_sh64:
                            if i_sh64_is_f32:
                                iv_v = I_sh64[i_row]
                            else:
                                iv_v = T.Cast(accum, I_sh64[i_row])
                        else:
                            iv_v = T.Cast(accum, Inter[t_idx, k_idx, i_row])
                        for u in T.vectorized(VEC64):
                            w_loc64[u] = WDown[safe_e64, i_row, h_vec + u]
                        for u in T.unroll(VEC64):
                            acc_loc64[u] = acc_loc64[u] + iv_v * T.Cast(accum, w_loc64[u])

                for u in T.unroll(VEC64):
                    red_sh64[row_k, lane_h * VEC64 + u] = acc_loc64[u]
                T.sync_threads()

                acc_s = 0.0
                for rk in T.unroll(KROWS_PAR64):
                    acc_s = acc_s + red_sh64[rk, tid]
                Partials[bz, t_idx, k_idx, h0 + tid] = acc_s
            elif use_int64:
                safe_e64 = T.Cast("int64", safe_e)
                h_col_v = h0 + tid
                safe_h = T.min(h_col_v, H - 1)
                acc_s = T.alloc_var("float32")
                acc_s = 0.0
                for step in T.serial(eff_tiles):
                    if tid < BK:
                        i_idx = k_base + step * BK + tid
                        if k_aligned:
                            I_sh[tid] = T.Cast(accum, Inter[t_idx, k_idx, i_idx])
                        else:
                            I_sh[tid] = T.if_then_else(
                                i_idx < I_,
                                T.Cast(accum, Inter[t_idx, k_idx, T.min(i_idx, I_ - 1)]),
                                0.0,
                            )
                    T.sync_threads()
                    for kk in T.serial(BK):
                        i_row = k_base + step * BK + kk
                        if k_aligned:
                            acc_s = acc_s + I_sh[kk] * T.Cast(accum, WDown[safe_e64, i_row, safe_h])
                        else:
                            if i_row < I_:
                                acc_s = acc_s + I_sh[kk] * T.Cast(accum, WDown[safe_e64, i_row, safe_h])
                    T.sync_threads()
                if h_col_v < H:
                    Partials[bz, t_idx, k_idx, h_col_v] = acc_s
            else:
                for step in T.serial(eff_tiles):
                    for kk in T.Parallel(BK):
                        i_idx = k_base + step * BK + kk
                        if k_aligned:
                            I_sh[kk] = T.Cast(accum, Inter[t_idx, k_idx, i_idx])
                        else:
                            I_sh[kk] = T.if_then_else(
                                i_idx < I_,
                                T.Cast(accum, Inter[t_idx, k_idx, T.min(i_idx, I_ - 1)]),
                                0.0,
                            )
                    T.copy(
                        WDown[safe_e, k_base + step * BK : k_base + step * BK + BK, h0 : h0 + BN],
                        W_sh,
                    )
                    for kk in T.serial(BK):
                        for j in T.Parallel(BN):
                            acc[j] = acc[j] + I_sh[kk] * T.Cast(accum, W_sh[kk, j])

            if not use_int64:
                for j in T.Parallel(BN):
                    h_col = h0 + j
                    if h_col < H:
                        Partials[bz, t_idx, k_idx, h_col] = acc[j]

    return moe_down_splitk


def make_moe_down_reduce_combine_prim_func(
    *,
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    split_k: int,
    has_bias: bool,
    out_dtype,
    topk_weight_dtype,
    bias_dtype,
):
    """Build Kernel 4: fused FP32 split-K reduction + bias + weighted top-K combine.

    Grid: ``(ceildiv(hidden, 64), tokens)``, ``threads = 64``.

    Buffer contract (``out_idx=None``):
        Inputs (0..3): ``(Partials [SPLIT_K, T, K, H], TopkIds [T, K], TopkWeights [T, K], WDownBias [B_E, B_H])``
        Output (4): ``Out [T, H]`` (``out_dtype``)
    """
    _ = split_k
    out_ts = _dtype_str(out_dtype)
    w_ts = _dtype_str(topk_weight_dtype)
    bias_ts = _dtype_str(bias_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    H = int(hidden)
    K_ = int(k)
    E = int(experts)
    SK = tilelang_dynamic("SK", "int32")
    B_E = E if has_bias else 1
    B_H = H if has_bias else 1
    use_vec_cmb = (H >= 128) and ((H % 128) == 0)
    VEC = 4
    if use_vec_cmb:
        BV = 32
        THREADS = 32
        HV = H // VEC
        H_TILES = (HV + BV - 1) // BV
    else:
        BN = 64
        THREADS = 64
        H_TILES = (H + BN - 1) // BN
    swap_grid = int(tokens) > 65535
    grid_x = T_ if swap_grid else H_TILES
    grid_y = H_TILES if swap_grid else T_

    if use_vec_cmb:
        B_HV = HV if has_bias else 1
        B_VEC = VEC if has_bias else 1

        @T.prim_func
        def moe_down_reduce_combine_vec(
            Partials: T.Tensor((SK, T_, K_, HV, VEC), accum),
            TopkIds: T.Tensor((T_, K_), "int32"),
            TopkWeights: T.Tensor((T_, K_), w_ts),
            WDownBias: T.Tensor((B_E, B_HV, B_VEC), bias_ts),
            Out: T.Tensor((T_, HV, VEC), out_ts),
        ):
            with T.Kernel(grid_x, grid_y, threads=THREADS) as (gx, gy):
                if swap_grid:
                    by = gx
                    bx = gy
                else:
                    bx = gx
                    by = gy
                v0 = bx * BV
                t_idx = by

                out_acc = T.alloc_fragment((BV, VEC), accum)
                route_acc = T.alloc_fragment((BV, VEC), accum)
                tmp_f = T.alloc_fragment((BV, VEC), accum)
                if has_bias:
                    bias_f = T.alloc_fragment((BV, VEC), bias_ts)
                out_cast = T.alloc_fragment((BV, VEC), out_ts)
                w_v = T.alloc_var("float32")

                T.fill(out_acc, 0.0)
                for k_i in T.serial(K_):
                    e_raw = T.Cast("int32", TopkIds[t_idx, k_i])
                    valid_k = (e_raw >= 0) & (e_raw < E)
                    safe_e = T.if_then_else(valid_k, e_raw, 0)
                    is_valid_k = T.if_then_else(valid_k, 1, 0)
                    for _vk in T.serial(is_valid_k):
                        T.fill(route_acc, 0.0)
                        for sk in T.serial(SK):
                            T.copy(Partials[sk, t_idx, k_i, v0 : v0 + BV, :], tmp_f)
                            for i, e in T.Parallel(BV, VEC):
                                route_acc[i, e] = route_acc[i, e] + tmp_f[i, e]
                        if has_bias:
                            T.copy(WDownBias[safe_e, v0 : v0 + BV, :], bias_f)
                            for i, e in T.Parallel(BV, VEC):
                                route_acc[i, e] = route_acc[i, e] + T.Cast(accum, bias_f[i, e])
                        w_v = T.Cast(accum, TopkWeights[t_idx, k_i])
                        for i, e in T.Parallel(BV, VEC):
                            out_acc[i, e] = out_acc[i, e] + route_acc[i, e] * w_v

                for i, e in T.Parallel(BV, VEC):
                    out_cast[i, e] = T.Cast(out_ts, out_acc[i, e])
                T.copy(out_cast, Out[t_idx, v0 : v0 + BV, :])

        return moe_down_reduce_combine_vec

    @T.prim_func
    def moe_down_reduce_combine(
        Partials: T.Tensor((SK, T_, K_, H), accum),
        TopkIds: T.Tensor((T_, K_), "int32"),
        TopkWeights: T.Tensor((T_, K_), w_ts),
        WDownBias: T.Tensor((B_E, B_H), bias_ts),
        Out: T.Tensor((T_, H), out_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=THREADS) as (gx, gy):
            if swap_grid:
                by = gx
                bx = gy
            else:
                bx = gx
                by = gy
            tid = T.get_thread_binding(0)
            h_col = bx * BN + tid
            t_idx = by

            out_acc_v = T.alloc_var("float32")
            route_acc_v = T.alloc_var("float32")
            w_v = T.alloc_var("float32")
            e_v = T.alloc_var("int32")

            if h_col < H:
                out_acc_v = 0.0
                for k_i in T.serial(K_):
                    e_v = T.Cast("int32", TopkIds[t_idx, k_i])
                    if (e_v >= 0) & (e_v < E):
                        route_acc_v = 0.0
                        for sk in T.serial(SK):
                            route_acc_v = route_acc_v + Partials[sk, t_idx, k_i, h_col]
                        if has_bias:
                            route_acc_v = route_acc_v + T.Cast(accum, WDownBias[e_v, h_col])
                        w_v = T.Cast(accum, TopkWeights[t_idx, k_i])
                        out_acc_v = out_acc_v + route_acc_v * w_v
                Out[t_idx, h_col] = T.Cast(out_ts, out_acc_v)

    return moe_down_reduce_combine


__all__ = (
    "GATED_ACTIVATIONS",
    "SUPPORTED_ACTIVATIONS",
    "make_moe_down_fused_combine_prim_func",
    "make_moe_down_fused_single_prim_func",
    "make_moe_down_reduce_combine_prim_func",
    "make_moe_down_splitk_prim_func",
    "make_moe_up_fused_act_prim_func",
    "make_moe_up_reduce_act_prim_func",
    "make_moe_up_splitk_prim_func",
    "resolve_direct_moe_tile",
)
