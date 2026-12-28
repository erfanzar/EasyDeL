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

"""Single-launch TileLang GPU forward & backward kernels for MoE group top-k routing.

Fuses the entire MoE expert-selection pipeline (fp32 score activation, optional
1D/2D steering-only selection bias, optional group top-k / max filtering,
descending top-k with exact lowest-index tie-breaking and ``-inf`` handling,
unbiased weight gather, optional finite-safe normalization, and output scaling)
into **one single CUDA kernel launch** — eliminating 9-12 serial XLA kernels
per MoE layer and the ``O(T * K * E)`` temporary broadcast tensor in both
small-batch inference decode and 131K-token training.

Backward is likewise a **single native TileLang kernel launch** that computes
exact cotangents for ``gate_logits`` (with zero gradient w.r.t.
``e_score_correction_bias`` and exact handling of ineligible slots and
vanishing-mass normalization) without reading ``gate_logits`` at all for
``score_fn in ("sigmoid", "none")``.

All kernels strictly follow TileLang 0.1.9 + Blackwell SM100 lowering rules:
no ``from __future__ import annotations``, no ``ast.IfExp`` inside
``@T.prim_func``, ``out_idx=None`` with explicit input+output buffer lists,
``T.alloc_var`` for mutable scalars, unconditional top-level ``T.alloc_shared``
allocations, and zero runtime ``if`` wrapping ``T.sync_threads()``.
"""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

TILELANG_MAX_EXPERTS: int = 512
TILELANG_MAX_K: int = 16
TILELANG_MAX_GROUPS: int = 32

_FLT_MIN_NEG: float = -3.4028234663852886e38


def _align4(n: int) -> int:
    """Round an element count up to a multiple of 4 (16 bytes for 32-bit SMEM rows)."""
    return ((int(n) + 3) // 4) * 4


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang moe_group_topk_select: {dtype}")
    return mapping[canonical]


def make_moe_group_topk_select_fwd_prim_func(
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
    save_aux: bool = False,
):
    """Build the single-launch fused MoE group top-k forward ``@T.prim_func``.

    Each 32-lane warp processes one token independently in shared memory:

    - ``WARPS = 1`` (``threads = 32``, grid ``(T,)``) spreads small decode
      batches (``T <= 148``) across all Blackwell SMs with ~1.3-5 KB SMEM.
    - ``WARPS = 4`` (``threads = 128``, grid ``(ceildiv(T, 4),)``) saturates SM
      warp occupancy and HBM3e bandwidth on large prefill / 131K training
      batches.

    Buffer contract (``out_idx=None``):
        Inputs (0..1):
            ``GateLogits [T, E]`` (``logits_dtype``),
            ``Bias [B_ROWS, B_COLS]`` (``bias_dtype``; ``(1, 1)`` dummy when
            ``bias_mode == 0``, ``(1, E)`` when ``bias_mode == 1``, ``(T, E)``
            when ``bias_mode == 2``).
        Outputs (2..5):
            ``OutWeights [T, K]`` (``float32``),
            ``OutIndices [T, K]`` (``int32``),
            ``AuxRaw [AUX_T, AUX_K]`` (``float32``; ``(1, 1)`` unused when
            ``save_aux=False``),
            ``AuxElig [AUX_T]`` (``int32`` bitmask of eligible selected slots;
            ``(1,)`` unused when ``save_aux=False``).
    """
    _ = tokens
    logits_ts = _dtype_str(logits_dtype)
    bias_ts = _dtype_str(bias_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    E = int(experts)
    K_ = int(k)
    NG = int(n_group)
    GS = E // NG
    KEPT_G = min(int(topk_group), NG)
    USE_GROUP = (NG > 1) and (KEPT_G < NG)
    GRP_K = min(int(group_topk_k), GS)
    USE_GRP_MAX = USE_GROUP and ((group_score == "max") or (GRP_K == 1))
    USE_GRP_TOP2 = USE_GROUP and (group_score == "topk_sum") and (GRP_K == 2)
    USE_GRP_SUM_ALL = USE_GROUP and (group_score == "topk_sum") and (GRP_K == GS) and (GRP_K > 2)
    USE_GRP_GENERAL = USE_GROUP and (not USE_GRP_MAX) and (not USE_GRP_TOP2) and (not USE_GRP_SUM_ALL)

    USE_SIGMOID = score_fn == "sigmoid"
    USE_SOFTMAX = score_fn == "softmax"
    HAS_BIAS_1D = int(bias_mode) == 1
    HAS_BIAS_2D = int(bias_mode) == 2
    DO_NORM = bool(norm_topk_prob)
    SAVE_AUX = bool(save_aux)

    SCALE_F = float(routed_scaling_factor)
    EPS_F = float(norm_eps)
    FLT_MIN_F = float(_FLT_MIN_NEG)

    WARPS = int(num_warps)
    THREADS = WARPS * 32
    ELEMS_PER_LANE = (E + 31) // 32

    B_ROWS = T_ if HAS_BIAS_2D else 1
    B_COLS = E if (HAS_BIAS_1D or HAS_BIAS_2D) else 1
    AUX_T = T_ if SAVE_AUX else 1
    AUX_K = K_ if SAVE_AUX else 1
    NG_ALLOC = NG if USE_GROUP else 1
    E_USED_ALLOC = E if USE_GRP_GENERAL else 1

    # Pad every SMEM row and 1D allocation to a multiple of 4 elements (16 bytes)
    # so NVCC SLP-vectorized ld.shared.v2/v4 on warp rows w >= 1 never triggers
    # CUDA_ERROR_MISALIGNED_ADDRESS on Blackwell SM100. RED_STRIDE = 36 (144 B)
    # is both 16-byte aligned and 32-bank conflict-free (36 % 32 == 4).
    #
    # Additionally, NG_PAD MUST NEVER equal ``32 // GS`` (nor be a power of 2):
    # for e.g. ``(E=32, NG=4 -> GS=8, NG_PAD=4)`` with ``WARPS >= 2``, TileLang
    # folds ``s_grp_elig[w, e // GS]`` to ``buf[(tid >> 3) + off]`` while the
    # preceding ``if (lane == 0)`` block accesses ``s_grp_elig[w, 0]`` at byte
    # offset ``w * 16 == (tid >> 1)`` (valid only for ``lane == 0``). NVCC 13.x
    # CSE erroneously merges the two and emits ``ld.shared.b32 [buf + (tid >> 1)]``
    # for all lanes, causing odd byte offsets -> CUDA_ERROR_MISALIGNED_ADDRESS.
    E_PAD = _align4(E)
    K_PAD = _align4(K_)
    WARPS_PAD = _align4(WARPS)
    NG_PAD = _align4(NG_ALLOC) + 4
    if (NG_PAD & (NG_PAD - 1)) == 0:
        NG_PAD += 4
    if USE_GROUP and GS > 0 and (32 % GS == 0) and NG_PAD == (32 // GS):
        NG_PAD += 4
    E_USED_PAD = _align4(E_USED_ALLOC)
    RED_STRIDE = 36

    @T.prim_func
    def moe_group_topk_select_fwd(
        GateLogits: T.Tensor((T_, E), logits_ts),
        Bias: T.Tensor((B_ROWS, B_COLS), bias_ts),
        OutWeights: T.Tensor((T_, K_), accum),
        OutIndices: T.Tensor((T_, K_), "int32"),
        AuxRaw: T.Tensor((AUX_T, AUX_K), accum),
        AuxElig: T.Tensor((AUX_T,), "int32"),
    ):
        with T.Kernel(T.ceildiv(T_, WARPS), threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            w = tid // 32
            lane = tid - w * 32
            t_idx = bx * WARPS + w
            valid_t = t_idx < T_
            safe_t = T.min(t_idx, T_ - 1)

            s_score = T.alloc_shared((WARPS, E_PAD), accum)
            s_choice = T.alloc_shared((WARPS, E_PAD), accum)
            s_red_val = T.alloc_shared((WARPS, RED_STRIDE), accum)
            s_red_key = T.alloc_shared((WARPS, RED_STRIDE), "int32")
            s_red_idx = T.alloc_shared((WARPS, RED_STRIDE), "int32")
            s_out_w = T.alloc_shared((WARPS, K_PAD), accum)
            s_out_idx = T.alloc_shared((WARPS, K_PAD), "int32")
            s_denom = T.alloc_shared((WARPS_PAD,), accum)
            s_grp_score = T.alloc_shared((WARPS, NG_PAD), accum)
            s_grp_elig = T.alloc_shared((WARPS, NG_PAD), "int32")
            s_grp_used = T.alloc_shared((WARPS, E_USED_PAD), "int32")
            r_key = T.alloc_local((ELEMS_PER_LANE,), "int32")

            zero_v = T.alloc_var(accum)
            one_v = T.alloc_var(accum)
            neg_inf_v = T.alloc_var(accum)
            flt_min_v = T.alloc_var(accum)
            scale_v = T.alloc_var(accum)
            eps_v = T.alloc_var(accum)
            key_masked_v = T.alloc_var("int32")
            sign_mask_v = T.alloc_var("int32")
            bits_v = T.alloc_var("int32")

            x_v = T.alloc_var(accum)
            e_exp_v = T.alloc_var(accum)
            s_v = T.alloc_var(accum)
            b_v = T.alloc_var(accum)
            c_v = T.alloc_var(accum)
            best_v = T.alloc_var(accum)
            best_k = T.alloc_var("int32")
            best_i = T.alloc_var("int32")
            cand_k = T.alloc_var("int32")
            cand_i = T.alloc_var("int32")
            acc_v = T.alloc_var(accum)
            row_max_v = T.alloc_var(accum)
            row_inv_sum_v = T.alloc_var(accum)
            mass_v = T.alloc_var(accum)
            denom_v = T.alloc_var(accum)
            win_idx_v = T.alloc_var("int32")
            win_raw_v = T.alloc_var(accum)
            elig_bits_v = T.alloc_var("int32")

            g_best1_v = T.alloc_var(accum)
            g_best2_v = T.alloc_var(accum)
            g_sum_v = T.alloc_var(accum)
            g_val_v = T.alloc_var(accum)
            g_found_v = T.alloc_var("int32")
            g_win_v = T.alloc_var("int32")
            g_elig_v = T.alloc_var("int32")
            g_used_v = T.alloc_var("int32")

            zero_v = 0.0
            one_v = 1.0
            neg_inf_v = -T.infinity(accum)
            flt_min_v = T.Cast(accum, FLT_MIN_F)
            scale_v = T.Cast(accum, SCALE_F)
            eps_v = T.Cast(accum, EPS_F)
            key_masked_v = -2147483647
            sign_mask_v = 2147483647

            # ------------------------------------------------------------------
            # Phase 1: Compute fp32 scores and selection choice scores in SMEM
            # ------------------------------------------------------------------
            if USE_SOFTMAX:
                best_v = neg_inf_v
                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e < E:
                        x_v = T.Cast(accum, GateLogits[safe_t, e])
                        s_score[w, e] = x_v
                        best_v = T.max(best_v, x_v)
                s_red_val[w, lane] = best_v
                T.sync_threads()

                for shift in T.unroll(5):
                    if lane < (16 >> shift):
                        s_red_val[w, lane] = T.max(s_red_val[w, lane], s_red_val[w, lane + (16 >> shift)])
                    T.sync_threads()
                row_max_v = s_red_val[w, 0]

                acc_v = zero_v
                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e < E:
                        e_exp_v = T.exp(s_score[w, e] - row_max_v)
                        s_score[w, e] = e_exp_v
                        acc_v = acc_v + e_exp_v
                s_red_val[w, lane] = acc_v
                T.sync_threads()

                for shift in T.unroll(5):
                    if lane < (16 >> shift):
                        s_red_val[w, lane] = s_red_val[w, lane] + s_red_val[w, lane + (16 >> shift)]
                    T.sync_threads()
                row_inv_sum_v = one_v / s_red_val[w, 0]

                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e < E:
                        s_v = s_score[w, e] * row_inv_sum_v
                        if HAS_BIAS_1D:
                            b_v = T.Cast(accum, Bias[0, e])
                            c_v = s_v + b_v
                        elif HAS_BIAS_2D:
                            b_v = T.Cast(accum, Bias[safe_t, e])
                            c_v = s_v + b_v
                        else:
                            c_v = s_v
                        s_score[w, e] = s_v
                        if USE_GROUP:
                            s_choice[w, e] = c_v
                        else:
                            c_v = T.if_then_else(c_v < flt_min_v, flt_min_v, c_v)
                            bits_v = T.reinterpret(c_v, "int32")
                            r_key[u] = T.if_then_else(bits_v >= 0, bits_v, -1 - (bits_v & sign_mask_v))
                    else:
                        r_key[u] = key_masked_v
                T.sync_threads()
            else:
                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e < E:
                        x_v = T.Cast(accum, GateLogits[safe_t, e])
                        if USE_SIGMOID:
                            s_v = one_v / (one_v + T.exp(zero_v - x_v))
                        else:
                            s_v = x_v
                        if HAS_BIAS_1D:
                            b_v = T.Cast(accum, Bias[0, e])
                            c_v = s_v + b_v
                        elif HAS_BIAS_2D:
                            b_v = T.Cast(accum, Bias[safe_t, e])
                            c_v = s_v + b_v
                        else:
                            c_v = s_v
                        s_score[w, e] = s_v
                        if USE_GROUP:
                            s_choice[w, e] = c_v
                        else:
                            c_v = T.if_then_else(c_v < flt_min_v, flt_min_v, c_v)
                            bits_v = T.reinterpret(c_v, "int32")
                            r_key[u] = T.if_then_else(bits_v >= 0, bits_v, -1 - (bits_v & sign_mask_v))
                    else:
                        r_key[u] = key_masked_v
                T.sync_threads()

            # ------------------------------------------------------------------
            # Phase 2: Optional group scoring and group-limited masking
            # ------------------------------------------------------------------
            if USE_GROUP:
                if lane < NG:
                    s_grp_elig[w, lane] = 0
                    if USE_GRP_MAX:
                        g_best1_v = neg_inf_v
                        for j in T.serial(GS):
                            g_val_v = s_choice[w, lane * GS + j]
                            g_best1_v = T.max(g_best1_v, g_val_v)
                        s_grp_score[w, lane] = g_best1_v
                    elif USE_GRP_TOP2:
                        g_best1_v = neg_inf_v
                        g_best2_v = neg_inf_v
                        for j in T.serial(GS):
                            g_val_v = s_choice[w, lane * GS + j]
                            if g_val_v >= g_best1_v:
                                g_best2_v = g_best1_v
                                g_best1_v = g_val_v
                            else:
                                if g_val_v > g_best2_v:
                                    g_best2_v = g_val_v
                        s_grp_score[w, lane] = g_best1_v + g_best2_v
                    elif USE_GRP_SUM_ALL:
                        g_sum_v = zero_v
                        for j in T.serial(GS):
                            g_sum_v = g_sum_v + s_choice[w, lane * GS + j]
                        s_grp_score[w, lane] = g_sum_v
                    else:
                        for j in T.serial(GS):
                            s_grp_used[w, lane * GS + j] = 0
                        g_sum_v = zero_v
                        for _pick_i in T.serial(GRP_K):
                            g_found_v = 0
                            g_best1_v = neg_inf_v
                            g_win_v = 0
                            for j in T.serial(GS):
                                g_used_v = s_grp_used[w, lane * GS + j]
                                if g_used_v == 0:
                                    g_val_v = s_choice[w, lane * GS + j]
                                    if g_found_v == 0:
                                        g_best1_v = g_val_v
                                        g_win_v = j
                                        g_found_v = 1
                                    else:
                                        if g_val_v > g_best1_v:
                                            g_best1_v = g_val_v
                                            g_win_v = j
                            s_grp_used[w, lane * GS + g_win_v] = 1
                            g_sum_v = g_sum_v + g_best1_v
                        s_grp_score[w, lane] = g_sum_v
                T.sync_threads()

                if lane == 0:
                    for _pick_g in T.serial(KEPT_G):
                        g_found_v = 0
                        g_best1_v = neg_inf_v
                        g_win_v = 0
                        for g_i in T.serial(NG):
                            g_elig_v = s_grp_elig[w, g_i]
                            if g_elig_v == 0:
                                g_val_v = s_grp_score[w, g_i]
                                if g_found_v == 0:
                                    g_best1_v = g_val_v
                                    g_win_v = g_i
                                    g_found_v = 1
                                else:
                                    if g_val_v > g_best1_v:
                                        g_best1_v = g_val_v
                                        g_win_v = g_i
                        s_grp_elig[w, T.min(T.max(g_win_v, 0), NG_ALLOC - 1)] = 1
                T.sync_threads()

                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e < E:
                        g_elig_v = s_grp_elig[w, e // GS]
                        if g_elig_v == 0:
                            c_v = flt_min_v
                            s_score[w, e] = zero_v
                        else:
                            c_v = s_choice[w, e]
                            c_v = T.if_then_else(c_v < flt_min_v, flt_min_v, c_v)
                        bits_v = T.reinterpret(c_v, "int32")
                        r_key[u] = T.if_then_else(bits_v >= 0, bits_v, -1 - (bits_v & sign_mask_v))
                    else:
                        r_key[u] = key_masked_v
                T.sync_threads()

            # ------------------------------------------------------------------
            # Phase 3: Register-resident parallel binary-tree top-k selection
            # Exact IEEE 754 totalOrder (+0.0 > -0.0) & lower-index tie-breaking
            # ------------------------------------------------------------------
            mass_v = zero_v
            elig_bits_v = 0
            for step in T.serial(K_):
                best_k = key_masked_v
                best_i = E
                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e < E:
                        cand_k = r_key[u]
                        if cand_k > key_masked_v:
                            if (best_i >= E) | (cand_k > best_k) | ((cand_k == best_k) & (e < best_i)):
                                best_k = cand_k
                                best_i = e
                s_red_key[w, lane] = best_k
                s_red_idx[w, lane] = best_i
                T.sync_threads()

                for shift in T.unroll(5):
                    if lane < (16 >> shift):
                        best_i = s_red_idx[w, lane]
                        best_k = s_red_key[w, lane]
                        cand_i = s_red_idx[w, lane + (16 >> shift)]
                        cand_k = s_red_key[w, lane + (16 >> shift)]
                        if cand_i < E:
                            if (best_i >= E) | (cand_k > best_k) | ((cand_k == best_k) & (cand_i < best_i)):
                                s_red_key[w, lane] = cand_k
                                s_red_idx[w, lane] = cand_i
                    T.sync_threads()

                if lane == 0:
                    win_idx_v = T.min(T.max(s_red_idx[w, 0], 0), E - 1)
                    win_raw_v = s_score[w, T.min(T.max(win_idx_v, 0), E - 1)]
                    s_out_idx[w, step] = win_idx_v
                    s_out_w[w, step] = win_raw_v
                    mass_v = mass_v + win_raw_v
                    if SAVE_AUX:
                        if USE_GROUP:
                            g_elig_v = s_grp_elig[w, T.min(T.max(win_idx_v // GS, 0), NG_ALLOC - 1)]
                            if g_elig_v != 0:
                                elig_bits_v = elig_bits_v | (1 << step)
                        else:
                            elig_bits_v = elig_bits_v | (1 << step)
                T.sync_threads()

                win_idx_v = s_out_idx[w, step]
                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e == win_idx_v:
                        r_key[u] = key_masked_v

            # ------------------------------------------------------------------
            # Phase 4: Normalize, scale, and coalesced output store
            # ------------------------------------------------------------------
            if lane == 0:
                if DO_NORM:
                    denom_v = T.if_then_else(mass_v == zero_v, one_v, mass_v + eps_v)
                    s_denom[w] = denom_v
                if SAVE_AUX:
                    if valid_t:
                        AuxElig[safe_t] = elig_bits_v
            T.sync_threads()

            if valid_t:
                if lane < K_:
                    win_raw_v = s_out_w[w, lane]
                    if SAVE_AUX:
                        AuxRaw[safe_t, lane] = win_raw_v
                    if DO_NORM:
                        denom_v = s_denom[w]
                        OutWeights[safe_t, lane] = (win_raw_v / denom_v) * scale_v
                    else:
                        OutWeights[safe_t, lane] = win_raw_v * scale_v
                    OutIndices[safe_t, lane] = s_out_idx[w, lane]

    return moe_group_topk_select_fwd


def make_moe_group_topk_select_bwd_prim_func(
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
    """Build the single-launch fused MoE group top-k backward ``@T.prim_func``.

    Computes exact ``dGateLogits [T, E]`` in ``logits_dtype`` using the
    finite-safe linear normalization VJP (identical to ``_normalize_jvp``'s
    transpose) and exact slot-eligibility masking from ``EligBits [T]``.

    For ``score_fn in ("sigmoid", "none")``, ``GateLogits`` is NOT read (a
    ``(1, 1)`` dummy buffer is passed), eliminating activation memory retention
    of ``gate_logits [T, E]`` across layers during 131K training.

    Buffer contract (``out_idx=None``):
        Inputs (0..4):
            ``GateLogits [LOGITS_T, LOGITS_E]`` (``logits_dtype``; ``(1, 1)``
            dummy unless ``score_fn == "softmax"``),
            ``CtWeights [T, K]`` (``float32``),
            ``TopkIndices [T, K]`` (``int32``),
            ``RawWeights [T, K]`` (``float32``),
            ``EligBits [T]`` (``int32``).
        Output (5):
            ``dGateLogits [T, E]`` (``logits_dtype``).
    """
    _ = tokens
    logits_ts = _dtype_str(logits_dtype)
    accum = "float32"

    T_ = tilelang_dynamic("T", "int32")
    E = int(experts)
    K_ = int(k)
    USE_SIGMOID = score_fn == "sigmoid"
    USE_SOFTMAX = score_fn == "softmax"
    DO_NORM = bool(norm_topk_prob)

    SCALE_F = float(routed_scaling_factor)
    EPS_F = float(norm_eps)

    WARPS = int(num_warps)
    THREADS = WARPS * 32
    ELEMS_PER_LANE = (E + 31) // 32

    LOGITS_T = T_ if USE_SOFTMAX else 1
    LOGITS_E = E if USE_SOFTMAX else 1
    E_SOFT_ALLOC = E if USE_SOFTMAX else 1

    E_PAD = _align4(E)
    E_SOFT_PAD = _align4(E_SOFT_ALLOC)
    WARPS_PAD = _align4(WARPS)
    RED_STRIDE = 36

    @T.prim_func
    def moe_group_topk_select_bwd(
        GateLogits: T.Tensor((LOGITS_T, LOGITS_E), logits_ts),
        CtWeights: T.Tensor((T_, K_), accum),
        TopkIndices: T.Tensor((T_, K_), "int32"),
        RawWeights: T.Tensor((T_, K_), accum),
        EligBits: T.Tensor((T_,), "int32"),
        dGateLogits: T.Tensor((T_, E), logits_ts),
    ):
        with T.Kernel(T.ceildiv(T_, WARPS), threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            w = tid // 32
            lane = tid - w * 32
            t_idx = bx * WARPS + w
            valid_t = t_idx < T_
            safe_t = T.min(t_idx, T_ - 1)

            s_gs = T.alloc_shared((WARPS, E_PAD), accum)
            s_prob = T.alloc_shared((WARPS, E_SOFT_PAD), accum)
            s_red = T.alloc_shared((WARPS, RED_STRIDE), accum)
            s_scalar = T.alloc_shared((WARPS_PAD,), accum)
            s_dot = T.alloc_shared((WARPS_PAD,), accum)

            zero_v = T.alloc_var(accum)
            one_v = T.alloc_var(accum)
            neg_inf_v = T.alloc_var(accum)
            scale_v = T.alloc_var(accum)
            eps_v = T.alloc_var(accum)

            elig_bits_v = T.alloc_var("int32")
            idx_j_v = T.alloc_var("int32")
            is_elig_v = T.alloc_var("int32")
            mass_v = T.alloc_var(accum)
            denom_v = T.alloc_var(accum)
            dot_norm_v = T.alloc_var(accum)
            dot_soft_v = T.alloc_var(accum)
            raw_j_v = T.alloc_var(accum)
            u_bar_j_v = T.alloc_var(accum)
            g_raw_v = T.alloc_var(accum)
            g_sel_v = T.alloc_var(accum)

            x_v = T.alloc_var(accum)
            best_v = T.alloc_var(accum)
            row_max_v = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)
            e_exp_v = T.alloc_var(accum)
            row_inv_sum_v = T.alloc_var(accum)

            zero_v = 0.0
            one_v = 1.0
            neg_inf_v = -T.infinity(accum)
            scale_v = T.Cast(accum, SCALE_F)
            eps_v = T.Cast(accum, EPS_F)

            # Zero per-token score-gradient buffer in SMEM
            for u in T.serial(ELEMS_PER_LANE):
                e = u * 32 + lane
                if e < E:
                    s_gs[w, e] = zero_v
            T.sync_threads()

            # Compute per-selected-slot cotangents and scatter into s_gs
            if lane == 0:
                elig_bits_v = T.Cast("int32", EligBits[safe_t])
                mass_v = zero_v
                denom_v = one_v
                dot_norm_v = zero_v
                if DO_NORM:
                    for j in T.serial(K_):
                        mass_v = mass_v + RawWeights[safe_t, j]
                    denom_v = T.if_then_else(mass_v == zero_v, one_v, mass_v + eps_v)
                    for j in T.serial(K_):
                        raw_j_v = RawWeights[safe_t, j]
                        u_bar_j_v = CtWeights[safe_t, j] * scale_v
                        dot_norm_v = dot_norm_v + u_bar_j_v * (raw_j_v / denom_v)

                dot_soft_v = zero_v
                for j in T.serial(K_):
                    idx_j_v = T.Cast("int32", TopkIndices[safe_t, j])
                    raw_j_v = RawWeights[safe_t, j]
                    u_bar_j_v = CtWeights[safe_t, j] * scale_v
                    if DO_NORM:
                        g_raw_v = T.if_then_else(
                            mass_v == zero_v,
                            u_bar_j_v,
                            (u_bar_j_v - dot_norm_v) / denom_v,
                        )
                    else:
                        g_raw_v = u_bar_j_v

                    is_elig_v = (elig_bits_v >> j) & 1
                    g_sel_v = T.if_then_else(is_elig_v != 0, g_raw_v, zero_v)

                    if (idx_j_v >= 0) & (idx_j_v < E):
                        if USE_SIGMOID:
                            s_gs[w, T.min(T.max(idx_j_v, 0), E - 1)] = s_gs[
                                w, T.min(T.max(idx_j_v, 0), E - 1)
                            ] + g_sel_v * raw_j_v * (one_v - raw_j_v)
                        elif USE_SOFTMAX:
                            s_gs[w, T.min(T.max(idx_j_v, 0), E - 1)] = s_gs[w, T.min(T.max(idx_j_v, 0), E - 1)] + g_sel_v
                            dot_soft_v = dot_soft_v + g_sel_v * raw_j_v
                        else:
                            s_gs[w, T.min(T.max(idx_j_v, 0), E - 1)] = s_gs[w, T.min(T.max(idx_j_v, 0), E - 1)] + g_sel_v

                if USE_SOFTMAX:
                    s_dot[w] = dot_soft_v
            T.sync_threads()

            # Propagate through softmax (when enabled) and coalesced-write dGateLogits
            if USE_SOFTMAX:
                best_v = neg_inf_v
                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e < E:
                        x_v = T.Cast(accum, GateLogits[safe_t, e])
                        s_prob[w, e] = x_v
                        best_v = T.max(best_v, x_v)
                s_red[w, lane] = best_v
                T.sync_threads()

                if lane == 0:
                    row_max_v = neg_inf_v
                    for l_i in T.serial(32):
                        row_max_v = T.max(row_max_v, s_red[w, l_i])
                    s_scalar[w] = row_max_v
                T.sync_threads()
                row_max_v = s_scalar[w]

                acc_v = zero_v
                for u in T.serial(ELEMS_PER_LANE):
                    e = u * 32 + lane
                    if e < E:
                        e_exp_v = T.exp(s_prob[w, e] - row_max_v)
                        s_prob[w, e] = e_exp_v
                        acc_v = acc_v + e_exp_v
                s_red[w, lane] = acc_v
                T.sync_threads()

                if lane == 0:
                    acc_v = zero_v
                    for l_i in T.serial(32):
                        acc_v = acc_v + s_red[w, l_i]
                    s_scalar[w] = one_v / acc_v
                T.sync_threads()
                row_inv_sum_v = s_scalar[w]
                dot_soft_v = s_dot[w]

                if valid_t:
                    for u in T.serial(ELEMS_PER_LANE):
                        e = u * 32 + lane
                        if e < E:
                            dGateLogits[safe_t, e] = T.Cast(
                                logits_ts,
                                (s_prob[w, e] * row_inv_sum_v) * (s_gs[w, e] - dot_soft_v),
                            )
            else:
                if valid_t:
                    for u in T.serial(ELEMS_PER_LANE):
                        e = u * 32 + lane
                        if e < E:
                            dGateLogits[safe_t, e] = T.Cast(logits_ts, s_gs[w, e])

    return moe_group_topk_select_bwd


__all__ = (
    "TILELANG_MAX_EXPERTS",
    "TILELANG_MAX_GROUPS",
    "TILELANG_MAX_K",
    "make_moe_group_topk_select_bwd_prim_func",
    "make_moe_group_topk_select_fwd_prim_func",
)
