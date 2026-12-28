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

"""Native TileLang ``@T.prim_func`` kernels for packed/ragged Mamba-2 (SSM-2).

Eliminates the 4D ``[num_rows, seq_len, H, P]`` scatter and pure-XLA ``lax.scan``
bottleneck in eSurge inference across Nemotron-H / Mamba-2 / Falcon-H1 models:

1. **Path 1 — Specialized Decode (``is_decode=True``):**
   - :func:`make_ragged_mamba2_fused_decode_prim_func`: mega-fused single-kernel
     decode (**1 launch/layer**, zero ``ConvOut``/``YOut`` HBM roundtrips, dual
     in-place ``ConvState`` and ``SSMState`` aliasing) used for narrow-group
     high-batch shapes (``H // G < 4`` or ``N < 64``, with
     ``n_groups * num_tokens >= 256``). Fuses coalesced-SMEM depthwise causal
     conv1d + bias + SiLU, register-lean 128-bit vectorized ``T.copy`` SSM-2
     recurrence (reading aligned ``B``/``C`` from SMEM, in-place ``Y_sh``
     skip+output accumulation saving 2 KiB SMEM, 3-stage cross-head pipelining
     for ``fp32`` states, warp-shuffle ``T.reduce_sum`` with zero Stage-B
     barriers), and grouped ``RMSNormGated`` / SiLU gating.
   - :func:`make_ragged_ssm2_conv1d_decode_prim_func` +
     :func:`make_ragged_ssm2_decode_prim_func` +
     :func:`make_ragged_rmsnorm_gated_prim_func`: high-occupancy head-parallel
     decode path used for ALL wide multi-head-per-group models (``H // G >= 4``
     and ``N >= 64``, e.g. Nemotron 3.5 ``H=64, G=8, P=64, N=128`` across
     ``B=1..128+`` where ``ssm2_decode`` launches ``512..16,384`` ultra-lean
     CTAs eliminating the 2-wave tail quantization of 1,024-CTA mega-fused
     while keeping ``ConvOut``/``YOut`` L2-resident), low-batch regimes, and
     non-fused shapes (e.g. ``norm_n_groups != n_groups``). Stage A stages
     ``ConvState`` through coalesced SMEM tiles, Stage B launches
     ``ceildiv(P, P_PER_CTA) * H * NT`` ultra-lean ``128``-thread CTAs
     (``512`` CTAs even at ``B=1``; ``16,384`` CTAs at ``B=128``) reading
     ``B``/``C`` from SMEM with 3-stage ``fp32`` / 2-stage ``bf16`` 128-bit
     ``T.copy`` pipelining and zero Stage-B barriers, and Stage C runs
     single-pass SMEM-cached ``RMSNormGated``.
2. **Path 2 — Varlen Chunked Tensor-Core SSD (``is_decode=False``, ``P >= 16, N >= 16``):**
   - :func:`make_varlen_ssm2_build_chunks_prim_func`: splits active requests
     bounded by ``Distribution[2]`` into pure-request virtual chunks of length
     ``L in {32, 64}`` (zero cross-request boundaries inside any chunk).
   - :func:`make_varlen_ssm2_chunk_cumsum_and_states_prim_func`: per-chunk
     softplus/clip ``dt`` + ``dA_cumsum`` + Tensor-Core ``T.gemm`` local states
     ``X_scaled^T @ B`` slicing directly from flat ``ConvOut``.
   - :func:`make_varlen_ssm2_state_passing_prim_func`: ``O(NC_r)`` inter-chunk
     state passing per request with dual in-place aliasing
     (``States -> PrevStates`` and ``SSMState -> SSMStateOut``).
   - :func:`make_varlen_ssm2_chunk_output_prim_func`: Tensor-Core ``T.gemm``
     fused intra-chunk ``CB @ X`` + inter-chunk ``C_scaled @ PrevStates^T`` +
     skip ``D * X`` directly to flat ``[T, H * P]``.
3. **Small-Dim Varlen Serial Fallback (``P < 16`` or ``N < 16``):**
   :func:`make_varlen_ssm2_serial_prim_func` handles compact unit-test shapes
   natively on GPU with zero chunking restrictions.
4. **Fused Grouped Output Norm & Gate / Padding Mask:**
   :func:`make_ragged_rmsnorm_gated_prim_func` and
   :func:`make_ragged_zero_padding_prim_func` fuse grouped ``RMSNormGated``
   (both ``norm_before_gate=False`` and ``True``) and zero padding rows cleanly.

All kernels obey TileLang 0.1.9 + Blackwell SM100 lowering rules: no
``from __future__ import annotations``, no ``ast.IfExp`` inside ``@T.prim_func``,
all ``shared.dyn`` scalars copied to ``T.alloc_var("int32")`` before
``T.serial``/``if``, explicit ``tid``-strided ``T.serial`` loops for indirect
accesses and global zero-fills, and zero runtime ``if`` wrapping ``T.Parallel``/
``T.copy``/``T.gemm``/``T.reduce_sum``/``T.sync_threads()``.
"""

import math

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

_LOG2E: float = 1.4426950408889634
_EXP_CLAMP_MAX: float = 80.0


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang ragged_ssm2: {dtype}")
    return mapping[canonical]


def _chunk_tile_dims(head_dim: int, ssm_state_size: int, ts: str) -> tuple[int, int]:
    """Select Tensor-Core-safe ``(BP, BN)`` tile extents in ``{32, 64}``."""
    if ts == "float32":
        return 32, 32
    bp = 32 if head_dim <= 32 else 64
    bn = 32 if ssm_state_size <= 32 else 64
    return bp, bn


def resolve_ssm2_decode_schedule(
    *,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    ssm_state_size: int,
    ssm_dtype,
    block_p: int | None = None,
    pipe_stages: int | None = None,
) -> tuple[bool, int, int, int, int]:
    """Resolve ``(use_vec_ssm, vec_bp, p_per_cta, decode_threads, pipe_stages)``.

    Shared by :func:`make_ragged_ssm2_decode_prim_func` and the ``_impl.py``
    compile cache key so dynamic-shape cubin reuse never drifts from kernel
    tiling. Targets ``128`` threads/CTA (4 warps/CTA) on the vectorized path
    for maximal Blackwell SM100 register-cliff headroom and CTA occupancy:

    - High-batch (``H * NT >= 1024``, e.g. ``B >= 16`` for ``H=64``): defaults
      to ``p_per_cta <= 32`` (``P_TILES = 2`` for ``P=64``, ``2,048`` CTAs at
      ``B=16`` and ``4,096`` CTAs at ``B=32``) with 3-stage ``fp32`` software
      pipelining (2-stage for ``bf16``/``fp16``) across ``8`` tiles/CTA —
      **1 cubin** across all eSurge buckets ``16..4096``.
    - Low-batch (``H * NT < 1024``, e.g. ``B = 1..15`` for ``H=64``): defaults
      to ``p_per_cta <= 8`` (``P_TILES = 8`` for ``P=64``, ``512`` CTAs even at
      ``B=1``) with 2-stage software pipelining across ``2`` tiles/CTA.
    """
    ssm_ts = ssm_dtype if isinstance(ssm_dtype, str) else _dtype_str(ssm_dtype)
    nt_hint = int(num_tokens)
    h_dim = int(num_heads)
    p_dim = int(head_dim)
    n_dim = int(ssm_state_size)

    is_pow2_n = (n_dim >= 32) and ((n_dim & (n_dim - 1)) == 0)
    elem_bytes = 4 if ssm_ts == "float32" else 2
    vec_elems = 16 // elem_bytes
    use_vec_ssm = False
    vec_bp = 0
    decode_threads = 128

    if is_pow2_n and (n_dim % vec_elems == 0):
        threads_per_row = min(32, max(1, n_dim // vec_elems))
        req_bp = None if block_p is None else max(1, min(p_dim, int(block_p)))
        # Prefer 128 threads/CTA (4 warps/CTA -> up to 16 CTAs/SM on SM100),
        # then 64, 256, 32. When block_p is explicitly given, prefer a vec_bp
        # that divides block_p first.
        for require_div_req in (True, False) if req_bp is not None else (False,):
            for target_threads in (128, 64, 256, 32):
                if target_threads % threads_per_row != 0:
                    continue
                cand_bp = target_threads // threads_per_row
                if cand_bp < 1 or (p_dim % cand_bp != 0):
                    continue
                if require_div_req and (req_bp % cand_bp != 0):
                    continue
                if (cand_bp * n_dim) % (target_threads * vec_elems) == 0:
                    vec_bp = cand_bp
                    decode_threads = target_threads
                    use_vec_ssm = True
                    break
            if use_vec_ssm:
                break

    if not use_vec_ssm:
        n_pad = max(32, 1 << (max(1, n_dim) - 1).bit_length())
        decode_threads = 128 if n_pad >= 64 else 64
        if n_pad >= 256:
            vec_bp = 4 if p_dim >= 4 else (2 if p_dim >= 2 else 1)
        else:
            vec_bp = 8 if p_dim >= 8 else (4 if p_dim >= 4 else (2 if p_dim >= 2 else 1))
        while (vec_bp * n_pad) % decode_threads != 0 and decode_threads > 32:
            decode_threads //= 2
        return False, vec_bp, vec_bp, decode_threads, 1

    if block_p is not None:
        desired_p = max(vec_bp, min(p_dim, int(block_p)))
    elif h_dim * nt_hint >= 1024:
        desired_p = min(p_dim, max(vec_bp, 32))
    else:
        desired_p = min(p_dim, max(vec_bp, 8))

    p_per_cta = vec_bp
    for cand_p in range(desired_p, vec_bp - 1, -vec_bp):
        if p_dim % cand_p == 0:
            p_per_cta = cand_p
            break

    bytes_per_thread = ((vec_bp * n_dim) // decode_threads) * elem_bytes
    tiles_per_cta = p_per_cta // vec_bp
    reuse_h_as_prod = ssm_ts == "float32"
    req_stages = 3 if pipe_stages is None else int(pipe_stages)
    if req_stages >= 3 and reuse_h_as_prod and tiles_per_cta >= 4 and bytes_per_thread <= 16:
        eff_pipe_stages = 3
    elif req_stages >= 2 and tiles_per_cta >= 2 and bytes_per_thread <= 16:
        eff_pipe_stages = 2
    else:
        eff_pipe_stages = 1

    return True, vec_bp, p_per_cta, decode_threads, eff_pipe_stages


def make_ragged_mamba2_fused_decode_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    d_conv: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    has_conv_bias: bool,
    has_dt_bias: bool,
    has_dt_limit: bool,
    dt_min: float,
    dt_max: float,
    has_norm_weight: bool,
    has_gate: bool,
    norm_before_gate: bool,
    norm_eps: float,
    x_dtype,
    conv_state_dtype,
    conv_weight_dtype,
    conv_bias_dtype,
    dt_dtype,
    dt_bias_dtype,
    a_dtype,
    d_dtype,
    gate_dtype,
    norm_weight_dtype,
    ssm_dtype,
    conv_weight_channel_last: bool = False,
    use_packed_proj: bool = False,
    proj_dim: int = 0,
    gate_offset: int = 0,
    conv_offset: int = 0,
    dt_offset: int = 0,
    prefer_128_threads: bool | None = None,
    swap_grid: bool | None = None,
):
    """Build mega-fused single-kernel Mamba-2 decode ``@T.prim_func``.

    Fuses all three decode stages into ONE GPU launch with zero intermediate
    ``ConvOut`` or ``YOut`` HBM roundtrips:

    - **Stage A:** Depthwise causal conv1d + optional bias + SiLU + in-place
      ``ConvState -> ConvStateOut`` shift for all ``REPEAT * P`` ``X`` channels,
      ``N`` ``B`` channels, and ``N`` ``C`` channels owned by group ``gx``, plus
      per-head ``dt`` / ``dA`` / ``D`` precomputation in SMEM. Supports both
      ``(CONV_DIM, W)`` and coalesced ``(W, CONV_DIM)`` ``ConvWeight`` layouts
      and direct zero-copy reads from ``projected_in_proj``.
    - **Stage B:** 128-bit vectorized ``T.copy`` SSM-2 recurrence
      (``LDG.E.128`` / ``STG.E.128`` via register fragments + warp-shuffle
      ``T.reduce_sum`` with **zero** CTA barriers inside Stage B) when ``N`` is
      a power of two ``>= 32`` and ``P % VEC_BP == 0``, with a general
      warp-cooperative fallback for arbitrary non-power-of-two shapes.
    - **Stage C:** Optional grouped ``RMSNormGated`` (using hardware
      ``T.reduce_sum`` with zero ``red_sh`` SMEM on the vectorized path) or
      plain ``y * silu(gate)`` / identity output store plus padding zeroing.

    Grid: token-indexed ``(n_groups, num_tokens)`` with O(1) CSR fast path +
    O(log NR_Q) binary search fallback so zero empty CTAs are launched when
    ``num_tokens < num_qsl_seqs``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={3: 1, 4: 2}``):
        Inputs (0..13): ``(ConvIn, DtRaw, Gate, ConvState, SSMState, ConvWeight,
        ConvBias, ALog, D, DtBias, NormW, QueryStartLoc, StateIndices, Distribution)``
        Outputs (0..2): ``(Out, ConvStateOut, SSMStateOut)``
    """
    x_ts = _dtype_str(x_dtype)
    st_ts = _dtype_str(conv_state_dtype)
    w_ts = _dtype_str(conv_weight_dtype)
    cb_ts = _dtype_str(conv_bias_dtype)
    dt_ts = _dtype_str(dt_dtype)
    dtb_ts = _dtype_str(dt_bias_dtype)
    a_ts = _dtype_str(a_dtype)
    d_ts = _dtype_str(d_dtype)
    g_ts = _dtype_str(gate_dtype)
    nw_ts = _dtype_str(norm_weight_dtype)
    ssm_ts = _dtype_str(ssm_dtype)
    accum = "float32"

    _ = num_slots, num_state_indices
    NT_HINT = int(num_tokens)
    NT = tilelang_dynamic("NT", "int32")
    H = int(num_heads)
    G = int(n_groups)
    P = int(head_dim)
    N_ = int(ssm_state_size)
    W = int(d_conv)
    INTER = H * P
    CONV_DIM = INTER + 2 * G * N_
    NS = tilelang_dynamic("NS", "int32")
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    REPEAT = H // G
    GS = REPEAT * P
    CB_LEN = CONV_DIM if has_conv_bias else 1
    DTB_LEN = H if has_dt_bias else 1
    CONV_IN_C = int(proj_dim) if use_packed_proj else CONV_DIM
    DT_T = 1 if use_packed_proj else NT
    DT_C = 1 if use_packed_proj else H
    GATE_T = NT if (has_gate and not use_packed_proj) else 1
    GATE_C = INTER if (has_gate and not use_packed_proj) else 1
    NW_LEN = INTER if has_norm_weight else 1
    CW0 = W if conv_weight_channel_last else CONV_DIM
    CW1 = CONV_DIM if conv_weight_channel_last else W
    CONV_OFF = int(conv_offset) if use_packed_proj else 0
    DT_OFF = int(dt_offset) if use_packed_proj else 0
    GATE_OFF = int(gate_offset) if (use_packed_proj and has_gate) else 0
    BSEARCH_STEPS = 16 if int(num_qsl_seqs) <= 32768 else max(1, (int(num_qsl_seqs) + 1).bit_length())
    use_swap_grid = (NT_HINT > 65535) if swap_grid is None else bool(swap_grid)
    grid_x = NT if use_swap_grid else G
    grid_y = G if use_swap_grid else NT

    dt_min_f = float(dt_min)
    dt_max_f = float(dt_max)
    eps_f = float(norm_eps)

    is_pow2_n = (N_ >= 32) and ((N_ & (N_ - 1)) == 0)
    elem_bytes = 4 if ssm_ts == "float32" else 2
    vec_elems = 16 // elem_bytes
    use_vec_ssm = False
    VEC_BP = 0
    THREADS = 256 if (GS >= 512 and N_ >= 64) else 128
    if is_pow2_n and (N_ % vec_elems == 0):
        threads_per_row = min(32, max(1, N_ // vec_elems))
        # At high batch (G * NT >= 896, e.g. 1024 CTAs on 148 B300 SMs = 6.92 CTAs/SM),
        # VEC_BP=4 (THREADS=128) launches all 1024 CTAs in ONE wave (7 CTAs/SM, 896 thr/SM,
        # zero wave-tail quantization, and immune to the >64 reg/thread cliff up to 72 regs).
        # At lower batch (G * NT <= 512), keep VEC_BP=8 (THREADS=256) for 2x warps/SM.
        want_128_threads = (G * NT_HINT >= 896) if prefer_128_threads is None else bool(prefer_128_threads)
        use_128_threads = want_128_threads and (threads_per_row == 32)
        if use_128_threads:
            cand_bps = (4, 8, 16, 2)
        elif GS >= 256:
            cand_bps = (16, 8, 4, 2)
        else:
            cand_bps = (8, 16, 4, 2)
        for cand_bp in cand_bps:
            cand_threads = cand_bp * threads_per_row
            if (P % cand_bp == 0) and (64 <= cand_threads <= 256) and ((cand_bp * N_) % (cand_threads * vec_elems) == 0):
                VEC_BP = cand_bp
                THREADS = cand_threads
                use_vec_ssm = True
                break
        if not use_vec_ssm:
            for cand_bp in (16, 8, 4, 2):
                cand_threads = cand_bp * threads_per_row
                if (
                    (P % cand_bp == 0)
                    and (32 <= cand_threads <= 256)
                    and ((cand_bp * N_) % (cand_threads * vec_elems) == 0)
                ):
                    VEC_BP = cand_bp
                    THREADS = cand_threads
                    use_vec_ssm = True
                    break

    bytes_per_thread = ((VEC_BP * N_) // THREADS) * elem_bytes if use_vec_ssm else 0
    PT_PER_HEAD = (P // VEC_BP) if use_vec_ssm else 1
    TOTAL_TILES = (REPEAT * PT_PER_HEAD) if use_vec_ssm else 1
    # Reuse h_f in-place for T.reduce_sum when SSMState is fp32 (saves 4 regs/thread ->
    # funds a 3-buffer cross-head software pipeline at only 13 fragment regs/thread!).
    reuse_h_as_prod = use_vec_ssm and (ssm_ts == "float32")
    use_triple_pipe = reuse_h_as_prod and (TOTAL_TILES >= 4) and (bytes_per_thread <= 16)
    use_double_pipe = use_vec_ssm and (not use_triple_pipe) and (TOTAL_TILES >= 2) and (bytes_per_thread <= 16)
    TRIPLE_MAIN = ((TOTAL_TILES - 2) // 3) if use_triple_pipe else 0
    TRIPLE_REM = ((TOTAL_TILES - 2) % 3) if use_triple_pipe else 0
    TRIPLE_TAIL = 3 * TRIPLE_MAIN
    DOUBLE_MAIN = ((TOTAL_TILES - 1) // 2) if use_double_pipe else 0
    DOUBLE_REM = ((TOTAL_TILES - 1) % 2) if use_double_pipe else 0
    DOUBLE_TAIL = 2 * DOUBLE_MAIN
    INIT_R1 = (1 // PT_PER_HEAD) if use_vec_ssm else 0
    INIT_P1 = ((1 % PT_PER_HEAD) * VEC_BP) if use_vec_ssm else 0

    NUM_WARPS = THREADS // 32
    USE_REG_BC = (not use_vec_ssm) and (N_ == 128)

    BATCH_ROWS = 8 if GS >= 64 else 1
    RP_BATCH_STEPS = math.ceil(GS / (NUM_WARPS * BATCH_ROWS))
    N_STEPS = math.ceil(N_ / 32)
    CS_TILE = THREADS
    CS_X_ELEMS = min(CS_TILE, GS) * W
    CS_X_STEPS = math.ceil(CS_X_ELEMS / THREADS)
    CS_BC_ELEMS = min(CS_TILE, N_) * W
    CS_BC_STEPS = math.ceil(CS_BC_ELEMS / THREADS)
    X_TILES = math.ceil(GS / CS_TILE)
    BC_TILES = math.ceil(N_ / CS_TILE)
    HEAD_STEPS = math.ceil(REPEAT / THREADS)
    GS_STEPS = math.ceil(GS / THREADS)

    @T.prim_func
    def ragged_mamba2_fused_decode(
        ConvIn: T.Tensor((NT, CONV_IN_C), x_ts),
        DtRaw: T.Tensor((DT_T, DT_C), dt_ts),
        Gate: T.Tensor((GATE_T, GATE_C), g_ts),
        ConvState: T.Tensor((NS, CONV_DIM, W), st_ts),
        SSMState: T.Tensor((NS, H, P, N_), ssm_ts),
        ConvWeight: T.Tensor((CW0, CW1), w_ts),
        ConvBias: T.Tensor((CB_LEN,), cb_ts),
        ALog: T.Tensor((H,), a_ts),
        D: T.Tensor((H,), d_ts),
        DtBias: T.Tensor((DTB_LEN,), dtb_ts),
        NormW: T.Tensor((NW_LEN,), nw_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        Out: T.Tensor((NT, INTER), x_ts),
        ConvStateOut: T.Tensor((NS, CONV_DIM, W), st_ts),
        SSMStateOut: T.Tensor((NS, H, P, N_), ssm_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=THREADS) as (bx_g, by_g):
            if use_swap_grid:
                tx = bx_g
                gx = by_g
            else:
                gx = bx_g
                tx = by_g
            tid = T.get_thread_binding(0)
            warp_id = tid // 32
            lane = tid - warp_id * 32

            g_base = gx * GS
            b_base = INTER + gx * N_
            c_base = INTER + G * N_ + gx * N_

            # Separate aligned SMEM buffers (allocated before small int32/st_ts buffers
            # so x_sh, Y_sh, b_sh, c_sh stay 16B-aligned for LDS.128). Y_sh is
            # initialized to (d * x) and updated in-place to (y + d * x) in Stage B.
            x_sh = T.alloc_shared((GS,), accum)
            Y_sh = T.alloc_shared((GS,), accum)
            b_sh = T.alloc_shared((N_,), accum)
            c_sh = T.alloc_shared((N_,), accum)
            dt_sh = T.alloc_shared((REPEAT,), accum)
            da_sh = T.alloc_shared((REPEAT,), accum)
            d_sh = T.alloc_shared((REPEAT,), accum)
            if W > 1:
                cs_sh = T.alloc_shared((CS_TILE, W + 1), st_ts)
            # [req_active, slot_r]
            meta_sh = T.alloc_shared((2,), "int32")
            if use_vec_ssm:
                h_f0 = T.alloc_fragment((VEC_BP, N_), ssm_ts)
                if use_triple_pipe:
                    h_f1 = T.alloc_fragment((VEC_BP, N_), ssm_ts)
                    h_f2 = T.alloc_fragment((VEC_BP, N_), ssm_ts)
                elif use_double_pipe:
                    h_f1 = T.alloc_fragment((VEC_BP, N_), ssm_ts)
                if not reuse_h_as_prod:
                    prod_f = T.alloc_fragment((VEC_BP, N_), accum)
                y_f = T.alloc_fragment((VEC_BP,), accum)
            else:
                red_sh = T.alloc_shared((2, NUM_WARPS, BATCH_ROWS, 33), accum)
                if USE_REG_BC:
                    b_reg = T.alloc_local((4,), accum)
                    c_reg = T.alloc_local((4,), accum)
            if has_norm_weight:
                sq_f = T.alloc_fragment((THREADS,), accum)
                tot_sq_f = T.alloc_fragment((1,), accum)

            nr_q_tmp = T.alloc_var("int32")
            nv_tmp = T.alloc_var("int32")
            q0_tmp = T.alloc_var("int32")
            tv_tmp = T.alloc_var("int32")
            r_tmp = T.alloc_var("int32")
            lo_tmp = T.alloc_var("int32")
            hi_tmp = T.alloc_var("int32")
            mid_tmp = T.alloc_var("int32")
            sr_tmp = T.alloc_var("int32")
            er_tmp = T.alloc_var("int32")

            if tid == 0:
                nr_q_tmp = NR_Q_P1 - 1
                nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), nr_q_tmp)
                q0_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                tv_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_tmp]), 0), NT)
                meta_sh[0] = 0
                meta_sh[1] = -1
                if (nv_tmp > 0) & (tx >= q0_tmp) & (tx < tv_tmp):
                    tx_safe = T.min(tx, T.max(nr_q_tmp - 1, 0))
                    fast_s0 = T.Cast("int32", QueryStartLoc[tx_safe])
                    fast_s1 = T.Cast("int32", QueryStartLoc[tx_safe + 1])
                    if (tx < nv_tmp) & (fast_s0 == tx) & (fast_s1 == tx + 1):
                        r_tmp = tx
                    else:
                        lo_tmp = 0
                        hi_tmp = nv_tmp
                        for _step in T.serial(BSEARCH_STEPS):
                            mid_tmp = (lo_tmp + hi_tmp) // 2
                            q_mid = T.Cast("int32", QueryStartLoc[T.min(mid_tmp, nr_q_tmp)])
                            go_right = (lo_tmp < hi_tmp) & (q_mid <= tx)
                            go_left = (lo_tmp < hi_tmp) & (q_mid > tx)
                            lo_tmp = T.if_then_else(go_right, mid_tmp + 1, lo_tmp)
                            hi_tmp = T.if_then_else(go_left, mid_tmp, hi_tmp)
                        r_tmp = T.min(T.max(lo_tmp - 1, 0), T.max(nr_q_tmp - 1, 0))
                    sr_tmp = T.Cast("int32", QueryStartLoc[r_tmp])
                    er_tmp = T.Cast("int32", QueryStartLoc[r_tmp + 1])
                    if (r_tmp < nv_tmp) & (sr_tmp == tx) & (er_tmp == tx + 1):
                        meta_sh[0] = 1
                        if r_tmp < NR_S:
                            meta_sh[1] = T.Cast("int32", StateIndices[r_tmp])
            T.sync_threads()

            req_active_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            slot_ok_v = T.alloc_var("int32")
            slot_invalid_v = T.alloc_var("int32")
            pad_zero_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            gc_v = T.alloc_var("int32")
            seg_base_v = T.alloc_var("int32")

            x_cur_v = T.alloc_var("float32")
            acc_v = T.alloc_var("float32")
            dt_in_v = T.alloc_var("float32")
            dt_tmp = T.alloc_var("float32")
            da_v = T.alloc_var("float32")
            if not use_vec_ssm:
                x_dt_v = T.alloc_var("float32")
                h_old_v = T.alloc_var("float32")
                h_new_v = T.alloc_var("float32")
                row_sum_v = T.alloc_var("float32")
            inv_v = T.alloc_var("float32")
            yv_v = T.alloc_var("float32")
            gv_v = T.alloc_var("float32")
            out_v = T.alloc_var("float32")

            req_active_v = meta_sh[0]
            slot_v = meta_sh[1]
            slot_ok_v = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            slot_invalid_v = 1 - slot_ok_v
            pad_zero_v = 1 - req_active_v
            safe_slot_v = T.if_then_else(slot_ok_v != 0, slot_v, 0)

            for _active in T.serial(req_active_v):
                # Stage A: Coalesced-SMEM depthwise causal conv1d + bias + SiLU + in-place ConvState shift
                for tile_i in T.serial(X_TILES):
                    tile_off = tile_i * CS_TILE
                    if W > 1:
                        for s in T.serial(CS_X_STEPS):
                            flat = s * THREADS + tid
                            if flat < CS_X_ELEMS:
                                lc = flat // W
                                lk = flat - lc * W
                                if (tile_off + lc < GS) & (slot_ok_v != 0):
                                    cs_sh[lc, lk] = ConvState[safe_slot_v, g_base + tile_off + lc, lk]
                        T.sync_threads()

                    if tile_off + tid < GS:
                        gc_v = g_base + tile_off + tid
                        if use_packed_proj:
                            x_cur_v = T.Cast(accum, ConvIn[tx, CONV_OFF + gc_v])
                        else:
                            x_cur_v = T.Cast(accum, ConvIn[tx, gc_v])
                        if has_conv_bias:
                            acc_v = T.Cast(accum, ConvBias[gc_v])
                        else:
                            acc_v = 0.0
                        if W > 1:
                            if slot_ok_v != 0:
                                for k in T.serial(W - 1):
                                    tap_v = cs_sh[tid, k + 1]
                                    cs_sh[tid, k] = tap_v
                                    if conv_weight_channel_last:
                                        acc_v = acc_v + T.Cast(accum, tap_v) * T.Cast(accum, ConvWeight[k, gc_v])
                                    else:
                                        acc_v = acc_v + T.Cast(accum, tap_v) * T.Cast(accum, ConvWeight[gc_v, k])
                            cs_sh[tid, W - 1] = T.Cast(st_ts, x_cur_v)
                        if conv_weight_channel_last:
                            acc_v = acc_v + x_cur_v * T.Cast(accum, ConvWeight[W - 1, gc_v])
                        else:
                            acc_v = acc_v + x_cur_v * T.Cast(accum, ConvWeight[gc_v, W - 1])
                        acc_v = acc_v / (1.0 + T.exp(-acc_v))
                        x_sh[tile_off + tid] = acc_v
                        if (W == 1) & (slot_ok_v != 0):
                            ConvStateOut[safe_slot_v, gc_v, 0] = T.Cast(st_ts, x_cur_v)

                    if W > 1:
                        T.sync_threads()
                        for s in T.serial(CS_X_STEPS):
                            flat = s * THREADS + tid
                            if flat < CS_X_ELEMS:
                                lc = flat // W
                                lk = flat - lc * W
                                if (tile_off + lc < GS) & (slot_ok_v != 0):
                                    ConvStateOut[safe_slot_v, g_base + tile_off + lc, lk] = cs_sh[lc, lk]
                        T.sync_threads()

                for bc_id in T.serial(2):
                    seg_base_v = T.if_then_else(bc_id == 0, b_base, c_base)
                    for tile_i in T.serial(BC_TILES):
                        tile_off = tile_i * CS_TILE
                        if W > 1:
                            for s in T.serial(CS_BC_STEPS):
                                flat = s * THREADS + tid
                                if flat < CS_BC_ELEMS:
                                    lc = flat // W
                                    lk = flat - lc * W
                                    if (tile_off + lc < N_) & (slot_ok_v != 0):
                                        cs_sh[lc, lk] = ConvState[safe_slot_v, seg_base_v + tile_off + lc, lk]
                            T.sync_threads()

                        if tile_off + tid < N_:
                            gc_v = seg_base_v + tile_off + tid
                            if use_packed_proj:
                                x_cur_v = T.Cast(accum, ConvIn[tx, CONV_OFF + gc_v])
                            else:
                                x_cur_v = T.Cast(accum, ConvIn[tx, gc_v])
                            if has_conv_bias:
                                acc_v = T.Cast(accum, ConvBias[gc_v])
                            else:
                                acc_v = 0.0
                            if W > 1:
                                if slot_ok_v != 0:
                                    for k in T.serial(W - 1):
                                        tap_v = cs_sh[tid, k + 1]
                                        cs_sh[tid, k] = tap_v
                                        if conv_weight_channel_last:
                                            acc_v = acc_v + T.Cast(accum, tap_v) * T.Cast(accum, ConvWeight[k, gc_v])
                                        else:
                                            acc_v = acc_v + T.Cast(accum, tap_v) * T.Cast(accum, ConvWeight[gc_v, k])
                                cs_sh[tid, W - 1] = T.Cast(st_ts, x_cur_v)
                            if conv_weight_channel_last:
                                acc_v = acc_v + x_cur_v * T.Cast(accum, ConvWeight[W - 1, gc_v])
                            else:
                                acc_v = acc_v + x_cur_v * T.Cast(accum, ConvWeight[gc_v, W - 1])
                            acc_v = acc_v / (1.0 + T.exp(-acc_v))
                            if bc_id == 0:
                                b_sh[tile_off + tid] = acc_v
                            else:
                                c_sh[tile_off + tid] = acc_v
                            if (W == 1) & (slot_ok_v != 0):
                                ConvStateOut[safe_slot_v, gc_v, 0] = T.Cast(st_ts, x_cur_v)

                        if W > 1:
                            T.sync_threads()
                            for s in T.serial(CS_BC_STEPS):
                                flat = s * THREADS + tid
                                if flat < CS_BC_ELEMS:
                                    lc = flat // W
                                    lk = flat - lc * W
                                    if (tile_off + lc < N_) & (slot_ok_v != 0):
                                        ConvStateOut[safe_slot_v, seg_base_v + tile_off + lc, lk] = cs_sh[lc, lk]
                            T.sync_threads()

                for idx in T.serial(HEAD_STEPS):
                    r = idx * THREADS + tid
                    if r < REPEAT:
                        hx_h = gx * REPEAT + r
                        d_sh[r] = T.Cast(accum, D[hx_h])
                        a_real = -T.exp(T.Cast(accum, ALog[hx_h]))
                        if use_packed_proj:
                            dt_in_v = T.Cast(accum, ConvIn[tx, DT_OFF + hx_h])
                        else:
                            dt_in_v = T.Cast(accum, DtRaw[tx, hx_h])
                        if has_dt_bias:
                            z_dt = dt_in_v + T.Cast(accum, DtBias[hx_h])
                        else:
                            z_dt = dt_in_v
                        dt_tmp = T.if_then_else(
                            z_dt >= 0.0,
                            z_dt + T.log(1.0 + T.exp(-z_dt)),
                            T.log(1.0 + T.exp(z_dt)),
                        )
                        if has_dt_limit:
                            dt_tmp = T.min(T.max(dt_tmp, dt_min_f), dt_max_f)
                        dt_sh[r] = dt_tmp
                        da_sh[r] = T.exp(dt_tmp * a_real)

                T.sync_threads()

                # Pre-scale x_sh in-place to (x * dt) and initialize Y_sh to (d * x) so Stage B
                # drops dt_v/d_v registers, dt_sh/d_sh reads, per-tile x*dt & d*x multiplies,
                # and an entire GS-element SMEM buffer (reusing Y_sh in-place).
                for idx in T.serial(GS_STEPS):
                    k = idx * THREADS + tid
                    if k < GS:
                        r_h = k // P
                        x_raw_v = x_sh[k]
                        Y_sh[k] = d_sh[r_h] * x_raw_v
                        x_sh[k] = x_raw_v * dt_sh[r_h]

                T.sync_threads()

                # Stage B: 128-bit vectorized T.copy SSM-2 recurrence reading B & C directly from
                # aligned SMEM (freeing 8-16 regs/thread vs register-cached b_f/c_f -> staying under
                # SM100's 64/72-reg occupancy cliff!), true cross-head software pipelining (3-buffer
                # ring for fp32 -> 32 B/thread in flight with only 13 fragment regs!), pure
                # warp-shuffle T.reduce_sum, ZERO CTA barriers, and ZERO red_sh SMEM.
                if use_vec_ssm:
                    for _sv in T.serial(slot_ok_v):
                        if use_triple_pipe:
                            # Prologue: launch first 2 tiles into h_f0 & h_f1
                            T.copy(SSMState[safe_slot_v, gx * REPEAT, 0:VEC_BP, :], h_f0)
                            T.copy(
                                SSMState[safe_slot_v, gx * REPEAT + INIT_R1, INIT_P1 : INIT_P1 + VEC_BP, :],
                                h_f1,
                            )

                            if TRIPLE_MAIN > 0:
                                for grp in T.serial(TRIPLE_MAIN):
                                    # Phase 0: consume h_f0 (ti0), prefetch ti0+2 -> h_f2
                                    ti0 = grp * 3
                                    ti_pf0 = ti0 + 2
                                    hx_pf0 = gx * REPEAT + (ti_pf0 // PT_PER_HEAD)
                                    p_pf0 = (ti_pf0 % PT_PER_HEAD) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx_pf0, p_pf0 : p_pf0 + VEC_BP, :], h_f2)

                                    r0 = ti0 // PT_PER_HEAD
                                    p0 = (ti0 % PT_PER_HEAD) * VEC_BP
                                    hx0 = gx * REPEAT + r0
                                    row0 = ti0 * VEC_BP
                                    da_v = da_sh[r0]
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f0[r, n] = da_v * h_f0[r, n] + x_sh[row0 + r] * b_sh[n]
                                    T.copy(h_f0, SSMStateOut[safe_slot_v, hx0, p0 : p0 + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f0[r, n] = h_f0[r, n] * c_sh[n]
                                    T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[row0 + r] = y_f[r] + Y_sh[row0 + r]

                                    # Phase 1: consume h_f1 (ti1), prefetch ti1+2 -> h_f0
                                    ti1 = ti0 + 1
                                    ti_pf1 = ti0 + 3
                                    hx_pf1 = gx * REPEAT + (ti_pf1 // PT_PER_HEAD)
                                    p_pf1 = (ti_pf1 % PT_PER_HEAD) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx_pf1, p_pf1 : p_pf1 + VEC_BP, :], h_f0)

                                    r1 = ti1 // PT_PER_HEAD
                                    p1 = (ti1 % PT_PER_HEAD) * VEC_BP
                                    hx1 = gx * REPEAT + r1
                                    row1 = ti1 * VEC_BP
                                    da_v = da_sh[r1]
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f1[r, n] = da_v * h_f1[r, n] + x_sh[row1 + r] * b_sh[n]
                                    T.copy(h_f1, SSMStateOut[safe_slot_v, hx1, p1 : p1 + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f1[r, n] = h_f1[r, n] * c_sh[n]
                                    T.reduce_sum(h_f1, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[row1 + r] = y_f[r] + Y_sh[row1 + r]

                                    # Phase 2: consume h_f2 (ti2), prefetch ti2+2 -> h_f1
                                    ti2 = ti0 + 2
                                    ti_pf2 = ti0 + 4
                                    hx_pf2 = gx * REPEAT + (ti_pf2 // PT_PER_HEAD)
                                    p_pf2 = (ti_pf2 % PT_PER_HEAD) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx_pf2, p_pf2 : p_pf2 + VEC_BP, :], h_f1)

                                    r2 = ti2 // PT_PER_HEAD
                                    p2 = (ti2 % PT_PER_HEAD) * VEC_BP
                                    hx2 = gx * REPEAT + r2
                                    row2 = ti2 * VEC_BP
                                    da_v = da_sh[r2]
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f2[r, n] = da_v * h_f2[r, n] + x_sh[row2 + r] * b_sh[n]
                                    T.copy(h_f2, SSMStateOut[safe_slot_v, hx2, p2 : p2 + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f2[r, n] = h_f2[r, n] * c_sh[n]
                                    T.reduce_sum(h_f2, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[row2 + r] = y_f[r] + Y_sh[row2 + r]

                            # Epilogue: tiles TRIPLE_TAIL (in h_f0) and TRIPLE_TAIL+1 (in h_f1) are in flight
                            if TRIPLE_REM >= 1:
                                e_pf2 = TRIPLE_TAIL + 2
                                e_hx_pf2 = gx * REPEAT + (e_pf2 // PT_PER_HEAD)
                                e_p_pf2 = (e_pf2 % PT_PER_HEAD) * VEC_BP
                                T.copy(SSMState[safe_slot_v, e_hx_pf2, e_p_pf2 : e_p_pf2 + VEC_BP, :], h_f2)

                            e_r0 = TRIPLE_TAIL // PT_PER_HEAD
                            e_p0 = (TRIPLE_TAIL % PT_PER_HEAD) * VEC_BP
                            e_hx0 = gx * REPEAT + e_r0
                            e_row0 = TRIPLE_TAIL * VEC_BP
                            da_v = da_sh[e_r0]
                            for r, n in T.Parallel(VEC_BP, N_):
                                h_f0[r, n] = da_v * h_f0[r, n] + x_sh[e_row0 + r] * b_sh[n]
                            T.copy(h_f0, SSMStateOut[safe_slot_v, e_hx0, e_p0 : e_p0 + VEC_BP, :])
                            for r, n in T.Parallel(VEC_BP, N_):
                                h_f0[r, n] = h_f0[r, n] * c_sh[n]
                            T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                            for r in T.Parallel(VEC_BP):
                                Y_sh[e_row0 + r] = y_f[r] + Y_sh[e_row0 + r]

                            if TRIPLE_REM == 2:
                                e_pf3 = TRIPLE_TAIL + 3
                                e_hx_pf3 = gx * REPEAT + (e_pf3 // PT_PER_HEAD)
                                e_p_pf3 = (e_pf3 % PT_PER_HEAD) * VEC_BP
                                T.copy(SSMState[safe_slot_v, e_hx_pf3, e_p_pf3 : e_p_pf3 + VEC_BP, :], h_f0)

                            e_t1 = TRIPLE_TAIL + 1
                            e_r1 = e_t1 // PT_PER_HEAD
                            e_p1 = (e_t1 % PT_PER_HEAD) * VEC_BP
                            e_hx1 = gx * REPEAT + e_r1
                            e_row1 = e_t1 * VEC_BP
                            da_v = da_sh[e_r1]
                            for r, n in T.Parallel(VEC_BP, N_):
                                h_f1[r, n] = da_v * h_f1[r, n] + x_sh[e_row1 + r] * b_sh[n]
                            T.copy(h_f1, SSMStateOut[safe_slot_v, e_hx1, e_p1 : e_p1 + VEC_BP, :])
                            for r, n in T.Parallel(VEC_BP, N_):
                                h_f1[r, n] = h_f1[r, n] * c_sh[n]
                            T.reduce_sum(h_f1, y_f, dim=1, clear=True)
                            for r in T.Parallel(VEC_BP):
                                Y_sh[e_row1 + r] = y_f[r] + Y_sh[e_row1 + r]

                            if TRIPLE_REM >= 1:
                                e_t2 = TRIPLE_TAIL + 2
                                e_r2 = e_t2 // PT_PER_HEAD
                                e_p2 = (e_t2 % PT_PER_HEAD) * VEC_BP
                                e_hx2 = gx * REPEAT + e_r2
                                e_row2 = e_t2 * VEC_BP
                                da_v = da_sh[e_r2]
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f2[r, n] = da_v * h_f2[r, n] + x_sh[e_row2 + r] * b_sh[n]
                                T.copy(h_f2, SSMStateOut[safe_slot_v, e_hx2, e_p2 : e_p2 + VEC_BP, :])
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f2[r, n] = h_f2[r, n] * c_sh[n]
                                T.reduce_sum(h_f2, y_f, dim=1, clear=True)
                                for r in T.Parallel(VEC_BP):
                                    Y_sh[e_row2 + r] = y_f[r] + Y_sh[e_row2 + r]

                            if TRIPLE_REM == 2:
                                e_t3 = TRIPLE_TAIL + 3
                                e_r3 = e_t3 // PT_PER_HEAD
                                e_p3 = (e_t3 % PT_PER_HEAD) * VEC_BP
                                e_hx3 = gx * REPEAT + e_r3
                                e_row3 = e_t3 * VEC_BP
                                da_v = da_sh[e_r3]
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = da_v * h_f0[r, n] + x_sh[e_row3 + r] * b_sh[n]
                                T.copy(h_f0, SSMStateOut[safe_slot_v, e_hx3, e_p3 : e_p3 + VEC_BP, :])
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = h_f0[r, n] * c_sh[n]
                                T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                for r in T.Parallel(VEC_BP):
                                    Y_sh[e_row3 + r] = y_f[r] + Y_sh[e_row3 + r]

                        elif use_double_pipe:
                            # 2-buffer cross-head ping-pong for bf16/fp16 SSMState or TOTAL_TILES in {2, 3}
                            T.copy(SSMState[safe_slot_v, gx * REPEAT, 0:VEC_BP, :], h_f0)
                            if DOUBLE_MAIN > 0:
                                for grp in T.serial(DOUBLE_MAIN):
                                    ti0 = grp * 2
                                    ti_pf0 = ti0 + 1
                                    hx_pf0 = gx * REPEAT + (ti_pf0 // PT_PER_HEAD)
                                    p_pf0 = (ti_pf0 % PT_PER_HEAD) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx_pf0, p_pf0 : p_pf0 + VEC_BP, :], h_f1)

                                    r0 = ti0 // PT_PER_HEAD
                                    p0 = (ti0 % PT_PER_HEAD) * VEC_BP
                                    hx0 = gx * REPEAT + r0
                                    row0 = ti0 * VEC_BP
                                    da_v = da_sh[r0]
                                    if reuse_h_as_prod:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f0[r, n] = da_v * h_f0[r, n] + x_sh[row0 + r] * b_sh[n]
                                        T.copy(h_f0, SSMStateOut[safe_slot_v, hx0, p0 : p0 + VEC_BP, :])
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f0[r, n] = h_f0[r, n] * c_sh[n]
                                        T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                    else:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_val0 = da_v * T.Cast(accum, h_f0[r, n]) + x_sh[row0 + r] * b_sh[n]
                                            h_f0[r, n] = T.Cast(ssm_ts, h_val0)
                                            prod_f[r, n] = h_val0 * c_sh[n]
                                        T.copy(h_f0, SSMStateOut[safe_slot_v, hx0, p0 : p0 + VEC_BP, :])
                                        T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[row0 + r] = y_f[r] + Y_sh[row0 + r]

                                    ti1 = ti0 + 1
                                    ti_pf1 = ti0 + 2
                                    hx_pf1 = gx * REPEAT + (ti_pf1 // PT_PER_HEAD)
                                    p_pf1 = (ti_pf1 % PT_PER_HEAD) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx_pf1, p_pf1 : p_pf1 + VEC_BP, :], h_f0)

                                    r1 = ti1 // PT_PER_HEAD
                                    p1 = (ti1 % PT_PER_HEAD) * VEC_BP
                                    hx1 = gx * REPEAT + r1
                                    row1 = ti1 * VEC_BP
                                    da_v = da_sh[r1]
                                    if reuse_h_as_prod:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f1[r, n] = da_v * h_f1[r, n] + x_sh[row1 + r] * b_sh[n]
                                        T.copy(h_f1, SSMStateOut[safe_slot_v, hx1, p1 : p1 + VEC_BP, :])
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f1[r, n] = h_f1[r, n] * c_sh[n]
                                        T.reduce_sum(h_f1, y_f, dim=1, clear=True)
                                    else:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_val1 = da_v * T.Cast(accum, h_f1[r, n]) + x_sh[row1 + r] * b_sh[n]
                                            h_f1[r, n] = T.Cast(ssm_ts, h_val1)
                                            prod_f[r, n] = h_val1 * c_sh[n]
                                        T.copy(h_f1, SSMStateOut[safe_slot_v, hx1, p1 : p1 + VEC_BP, :])
                                        T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[row1 + r] = y_f[r] + Y_sh[row1 + r]

                            if DOUBLE_REM == 1:
                                d_pf1 = DOUBLE_TAIL + 1
                                d_hx_pf1 = gx * REPEAT + (d_pf1 // PT_PER_HEAD)
                                d_p_pf1 = (d_pf1 % PT_PER_HEAD) * VEC_BP
                                T.copy(SSMState[safe_slot_v, d_hx_pf1, d_p_pf1 : d_p_pf1 + VEC_BP, :], h_f1)

                            d_r0 = DOUBLE_TAIL // PT_PER_HEAD
                            d_p0 = (DOUBLE_TAIL % PT_PER_HEAD) * VEC_BP
                            d_hx0 = gx * REPEAT + d_r0
                            d_row0 = DOUBLE_TAIL * VEC_BP
                            da_v = da_sh[d_r0]
                            if reuse_h_as_prod:
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = da_v * h_f0[r, n] + x_sh[d_row0 + r] * b_sh[n]
                                T.copy(h_f0, SSMStateOut[safe_slot_v, d_hx0, d_p0 : d_p0 + VEC_BP, :])
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = h_f0[r, n] * c_sh[n]
                                T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                            else:
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_val0 = da_v * T.Cast(accum, h_f0[r, n]) + x_sh[d_row0 + r] * b_sh[n]
                                    h_f0[r, n] = T.Cast(ssm_ts, h_val0)
                                    prod_f[r, n] = h_val0 * c_sh[n]
                                T.copy(h_f0, SSMStateOut[safe_slot_v, d_hx0, d_p0 : d_p0 + VEC_BP, :])
                                T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                            for r in T.Parallel(VEC_BP):
                                Y_sh[d_row0 + r] = y_f[r] + Y_sh[d_row0 + r]

                            if DOUBLE_REM == 1:
                                d_t1 = DOUBLE_TAIL + 1
                                d_r1 = d_t1 // PT_PER_HEAD
                                d_p1 = (d_t1 % PT_PER_HEAD) * VEC_BP
                                d_hx1 = gx * REPEAT + d_r1
                                d_row1 = d_t1 * VEC_BP
                                da_v = da_sh[d_r1]
                                if reuse_h_as_prod:
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f1[r, n] = da_v * h_f1[r, n] + x_sh[d_row1 + r] * b_sh[n]
                                    T.copy(h_f1, SSMStateOut[safe_slot_v, d_hx1, d_p1 : d_p1 + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f1[r, n] = h_f1[r, n] * c_sh[n]
                                    T.reduce_sum(h_f1, y_f, dim=1, clear=True)
                                else:
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_val1 = da_v * T.Cast(accum, h_f1[r, n]) + x_sh[d_row1 + r] * b_sh[n]
                                        h_f1[r, n] = T.Cast(ssm_ts, h_val1)
                                        prod_f[r, n] = h_val1 * c_sh[n]
                                    T.copy(h_f1, SSMStateOut[safe_slot_v, d_hx1, d_p1 : d_p1 + VEC_BP, :])
                                    T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                for r in T.Parallel(VEC_BP):
                                    Y_sh[d_row1 + r] = y_f[r] + Y_sh[d_row1 + r]
                        else:
                            for r_head in T.serial(REPEAT):
                                hx = gx * REPEAT + r_head
                                da_v = da_sh[r_head]
                                head_row_base = r_head * P
                                for pt in T.serial(PT_PER_HEAD):
                                    p0 = pt * VEC_BP
                                    T.copy(
                                        SSMState[safe_slot_v, hx, p0 : p0 + VEC_BP, :],
                                        h_f0,
                                    )
                                    if reuse_h_as_prod:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f0[r, n] = da_v * h_f0[r, n] + x_sh[head_row_base + p0 + r] * b_sh[n]
                                        T.copy(
                                            h_f0,
                                            SSMStateOut[safe_slot_v, hx, p0 : p0 + VEC_BP, :],
                                        )
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f0[r, n] = h_f0[r, n] * c_sh[n]
                                        T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                    else:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_val = (
                                                da_v * T.Cast(accum, h_f0[r, n]) + x_sh[head_row_base + p0 + r] * b_sh[n]
                                            )
                                            h_f0[r, n] = T.Cast(ssm_ts, h_val)
                                            prod_f[r, n] = h_val * c_sh[n]
                                        T.copy(
                                            h_f0,
                                            SSMStateOut[safe_slot_v, hx, p0 : p0 + VEC_BP, :],
                                        )
                                        T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[head_row_base + p0 + r] = y_f[r] + Y_sh[head_row_base + p0 + r]

                    for _iv in T.serial(slot_invalid_v):
                        for r_head in T.serial(REPEAT):
                            head_row_base = r_head * P
                            for pt in T.serial(PT_PER_HEAD):
                                p0 = pt * VEC_BP
                                if reuse_h_as_prod:
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f0[r, n] = (x_sh[head_row_base + p0 + r] * b_sh[n]) * c_sh[n]
                                    T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                else:
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_val_inv = x_sh[head_row_base + p0 + r] * b_sh[n]
                                        prod_f[r, n] = h_val_inv * c_sh[n]
                                    T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                for r in T.Parallel(VEC_BP):
                                    Y_sh[head_row_base + p0 + r] = y_f[r] + Y_sh[head_row_base + p0 + r]
                else:
                    if USE_REG_BC:
                        for ni in T.unroll(4):
                            b_reg[ni] = b_sh[ni * 32 + lane]
                            c_reg[ni] = c_sh[ni * 32 + lane]

                    for bstep in T.serial(RP_BATCH_STEPS):
                        buf_i = bstep & 1
                        for sub in T.serial(BATCH_ROWS):
                            rp = (bstep * BATCH_ROWS + sub) * NUM_WARPS + warp_id
                            if rp < GS:
                                r_idx = rp // P
                                p_idx = rp - r_idx * P
                                hx = gx * REPEAT + r_idx
                                da_v = da_sh[r_idx]
                                x_dt_v = x_sh[rp]

                                acc_v = 0.0
                                if USE_REG_BC:
                                    if slot_ok_v != 0:
                                        for ni in T.unroll(4):
                                            n = ni * 32 + lane
                                            h_old_v = T.Cast(accum, SSMState[safe_slot_v, hx, p_idx, n])
                                            h_new_v = da_v * h_old_v + x_dt_v * b_reg[ni]
                                            SSMStateOut[safe_slot_v, hx, p_idx, n] = T.Cast(ssm_ts, h_new_v)
                                            acc_v = acc_v + h_new_v * c_reg[ni]
                                    else:
                                        for ni in T.unroll(4):
                                            h_new_v = x_dt_v * b_reg[ni]
                                            acc_v = acc_v + h_new_v * c_reg[ni]
                                else:
                                    for ni in T.serial(N_STEPS):
                                        n = ni * 32 + lane
                                        if n < N_:
                                            if slot_ok_v != 0:
                                                h_old_v = T.Cast(accum, SSMState[safe_slot_v, hx, p_idx, n])
                                            else:
                                                h_old_v = 0.0
                                            h_new_v = da_v * h_old_v + x_dt_v * b_sh[n]
                                            if slot_ok_v != 0:
                                                SSMStateOut[safe_slot_v, hx, p_idx, n] = T.Cast(ssm_ts, h_new_v)
                                            acc_v = acc_v + h_new_v * c_sh[n]
                                red_sh[buf_i, warp_id, sub, lane] = acc_v
                            else:
                                red_sh[buf_i, warp_id, sub, lane] = 0.0

                        T.sync_threads()

                        if lane < BATCH_ROWS:
                            rp2 = (bstep * BATCH_ROWS + lane) * NUM_WARPS + warp_id
                            if rp2 < GS:
                                row_sum_v = 0.0
                                for j in T.serial(32):
                                    row_sum_v = row_sum_v + red_sh[buf_i, warp_id, lane, j]
                                Y_sh[rp2] = row_sum_v + Y_sh[rp2]

                T.sync_threads()

                # Stage C: Fused grouped RMSNormGated / SiLU gate -> Out[tx]
                if has_norm_weight:
                    for i in T.Parallel(THREADS):
                        sq_f[i] = 0.0
                    for idx in T.serial(GS_STEPS):
                        for i in T.Parallel(THREADS):
                            k = idx * THREADS + i
                            if k < GS:
                                yv_raw = Y_sh[k]
                                if has_gate and (not norm_before_gate):
                                    if use_packed_proj:
                                        gv_c = T.Cast(accum, ConvIn[tx, GATE_OFF + g_base + k])
                                    else:
                                        gv_c = T.Cast(accum, Gate[tx, g_base + k])
                                    yv_eff = yv_raw * (gv_c / (1.0 + T.exp(-gv_c)))
                                    Y_sh[k] = yv_eff
                                    sq_f[i] = sq_f[i] + yv_eff * yv_eff
                                else:
                                    sq_f[i] = sq_f[i] + yv_raw * yv_raw
                    T.reduce_sum(sq_f, tot_sq_f, dim=0, clear=True)
                    inv_v = 1.0 / T.sqrt(tot_sq_f[0] / float(GS) + eps_f)

                for idx in T.serial(GS_STEPS):
                    k = idx * THREADS + tid
                    if k < GS:
                        gc_out = g_base + k
                        yv_v = Y_sh[k]
                        if has_norm_weight:
                            wv = T.Cast(accum, NormW[gc_out])
                            if has_gate and norm_before_gate:
                                if use_packed_proj:
                                    gv_v = T.Cast(accum, ConvIn[tx, GATE_OFF + gc_out])
                                else:
                                    gv_v = T.Cast(accum, Gate[tx, gc_out])
                                out_v = yv_v * inv_v * wv * (gv_v / (1.0 + T.exp(-gv_v)))
                            else:
                                out_v = yv_v * inv_v * wv
                        else:
                            if has_gate:
                                if use_packed_proj:
                                    gv_v = T.Cast(accum, ConvIn[tx, GATE_OFF + gc_out])
                                else:
                                    gv_v = T.Cast(accum, Gate[tx, gc_out])
                                out_v = yv_v * (gv_v / (1.0 + T.exp(-gv_v)))
                            else:
                                out_v = yv_v
                        Out[tx, gc_out] = T.Cast(x_ts, out_v)

            if pad_zero_v != 0:
                for idx in T.serial(GS_STEPS):
                    k = idx * THREADS + tid
                    if k < GS:
                        Out[tx, g_base + k] = T.Cast(x_ts, 0.0)

    return ragged_mamba2_fused_decode


def make_ragged_ssm2_conv1d_decode_prim_func(
    *,
    num_tokens: int,
    conv_dim: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    d_conv: int,
    has_conv_bias: bool,
    conv_weight_channel_last: bool,
    x_dtype,
    conv_state_dtype,
    conv_weight_dtype,
    conv_bias_dtype,
    in_dim: int | None = None,
    conv_offset: int = 0,
    block_c: int | None = None,
    conv_out_dtype=None,
    swap_grid: bool | None = None,
):
    """Build dedicated high-occupancy single-step decode causal conv1d ``@T.prim_func``.

    Token-indexed ``(ceildiv(conv_dim, BC), num_tokens)`` grid launches zero
    empty CTAs when ``num_tokens < num_qsl_seqs``, supports both ``(CONV_DIM, W)``
    and coalesced ``(W, CONV_DIM)`` weights, reads directly from ``projected_in_proj``
    at ``conv_offset``, fuses bias + SiLU + padding zeroing, and updates
    ``ConvStateOut`` in-place via ``input_output_aliases={1: 1}``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={1: 1}``):
        Inputs (0..6): ``(X, ConvState, ConvWeight, ConvBias, QueryStartLoc,
        StateIndices, Distribution)``
        Outputs (0..1): ``(ConvOut, ConvStateOut)``
    """
    x_ts = _dtype_str(x_dtype)
    conv_out_ts = _dtype_str(x_dtype if conv_out_dtype is None else conv_out_dtype)
    st_ts = _dtype_str(conv_state_dtype)
    w_ts = _dtype_str(conv_weight_dtype)
    cb_ts = _dtype_str(conv_bias_dtype)
    accum = "float32"

    _ = num_slots, num_state_indices
    NT_HINT = int(num_tokens)
    NT = tilelang_dynamic("NT", "int32")
    C = int(conv_dim)
    IN_DIM = int(in_dim) if in_dim is not None else C
    CONV_OFF = int(conv_offset)
    NS = tilelang_dynamic("NS", "int32")
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    W = int(d_conv)
    CB_LEN = C if has_conv_bias else 1
    CW0 = W if conv_weight_channel_last else C
    CW1 = C if conv_weight_channel_last else W
    BSEARCH_STEPS = 16 if int(num_qsl_seqs) <= 32768 else max(1, (int(num_qsl_seqs) + 1).bit_length())

    if block_c is not None:
        BC = int(block_c)
    elif NT_HINT <= 4 and C >= 64:
        BC = 64
    elif C >= 128:
        BC = 128
    elif C >= 64:
        BC = 64
    else:
        BC = 32
    threads = BC
    C_TILES = (C + BC - 1) // BC
    use_swap_grid = (NT_HINT > 65535) if swap_grid is None else bool(swap_grid)
    grid_x = NT if use_swap_grid else C_TILES
    grid_y = C_TILES if use_swap_grid else NT

    @T.prim_func
    def ragged_ssm2_conv1d_decode(
        X: T.Tensor((NT, IN_DIM), x_ts),
        ConvState: T.Tensor((NS, C, W), st_ts),
        ConvWeight: T.Tensor((CW0, CW1), w_ts),
        ConvBias: T.Tensor((CB_LEN,), cb_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        ConvOut: T.Tensor((NT, C), conv_out_ts),
        ConvStateOut: T.Tensor((NS, C, W), st_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx_g, by_g):
            if use_swap_grid:
                tx = bx_g
                cx = by_g
            else:
                cx = bx_g
                tx = by_g
            tid = T.get_thread_binding(0)
            meta_sh = T.alloc_shared((2,), "int32")
            if W > 1:
                cs_sh = T.alloc_shared((BC, W + 1), st_ts)
            acc_v = T.alloc_var("float32")

            nr_q_tmp = T.alloc_var("int32")
            nv_tmp = T.alloc_var("int32")
            q0_tmp = T.alloc_var("int32")
            tv_tmp = T.alloc_var("int32")
            r_tmp = T.alloc_var("int32")
            lo_tmp = T.alloc_var("int32")
            hi_tmp = T.alloc_var("int32")
            mid_tmp = T.alloc_var("int32")
            sr_tmp = T.alloc_var("int32")
            er_tmp = T.alloc_var("int32")

            if tid == 0:
                nr_q_tmp = NR_Q_P1 - 1
                nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), nr_q_tmp)
                q0_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                tv_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_tmp]), 0), NT)
                meta_sh[0] = 0
                meta_sh[1] = -1
                if (nv_tmp > 0) & (tx >= q0_tmp) & (tx < tv_tmp):
                    tx_safe = T.min(tx, T.max(nr_q_tmp - 1, 0))
                    fast_s0 = T.Cast("int32", QueryStartLoc[tx_safe])
                    fast_s1 = T.Cast("int32", QueryStartLoc[tx_safe + 1])
                    if (tx < nv_tmp) & (fast_s0 == tx) & (fast_s1 == tx + 1):
                        r_tmp = tx
                    else:
                        lo_tmp = 0
                        hi_tmp = nv_tmp
                        for _step in T.serial(BSEARCH_STEPS):
                            mid_tmp = (lo_tmp + hi_tmp) // 2
                            q_mid = T.Cast("int32", QueryStartLoc[T.min(mid_tmp, nr_q_tmp)])
                            go_right = (lo_tmp < hi_tmp) & (q_mid <= tx)
                            go_left = (lo_tmp < hi_tmp) & (q_mid > tx)
                            lo_tmp = T.if_then_else(go_right, mid_tmp + 1, lo_tmp)
                            hi_tmp = T.if_then_else(go_left, mid_tmp, hi_tmp)
                        r_tmp = T.min(T.max(lo_tmp - 1, 0), T.max(nr_q_tmp - 1, 0))
                    sr_tmp = T.Cast("int32", QueryStartLoc[r_tmp])
                    er_tmp = T.Cast("int32", QueryStartLoc[r_tmp + 1])
                    if (r_tmp < nv_tmp) & (sr_tmp == tx) & (er_tmp == tx + 1):
                        meta_sh[0] = 1
                        if r_tmp < NR_S:
                            meta_sh[1] = T.Cast("int32", StateIndices[r_tmp])
            T.sync_threads()

            req_active_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            slot_ok_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")

            req_active_v = meta_sh[0]
            slot_v = meta_sh[1]
            slot_ok_v = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            safe_slot_v = T.if_then_else(slot_ok_v != 0, slot_v, 0)
            c_base = cx * BC

            if W > 1:
                for s in T.serial(W):
                    flat = s * threads + tid
                    lc = flat // W
                    lk = flat - lc * W
                    g_c_ld = c_base + lc
                    if (req_active_v != 0) & (slot_ok_v != 0) & (g_c_ld < C):
                        cs_sh[lc, lk] = ConvState[safe_slot_v, g_c_ld, lk]
                T.sync_threads()

            g_c = c_base + tid
            if g_c < C:
                if req_active_v != 0:
                    x_cur = T.Cast(accum, X[tx, CONV_OFF + g_c])
                    if has_conv_bias:
                        acc_v = T.Cast(accum, ConvBias[g_c])
                    else:
                        acc_v = 0.0

                    if W > 1:
                        if slot_ok_v != 0:
                            for k in T.serial(W - 1):
                                tap_v = cs_sh[tid, k + 1]
                                cs_sh[tid, k] = tap_v
                                if conv_weight_channel_last:
                                    acc_v = acc_v + T.Cast(accum, tap_v) * T.Cast(accum, ConvWeight[k, g_c])
                                else:
                                    acc_v = acc_v + T.Cast(accum, tap_v) * T.Cast(accum, ConvWeight[g_c, k])
                        cs_sh[tid, W - 1] = T.Cast(st_ts, x_cur)

                    if conv_weight_channel_last:
                        acc_v = acc_v + x_cur * T.Cast(accum, ConvWeight[W - 1, g_c])
                    else:
                        acc_v = acc_v + x_cur * T.Cast(accum, ConvWeight[g_c, W - 1])
                    acc_v = acc_v / (1.0 + T.exp(-acc_v))
                    ConvOut[tx, g_c] = T.Cast(conv_out_ts, acc_v)

                    if (W == 1) & (slot_ok_v != 0):
                        ConvStateOut[safe_slot_v, g_c, 0] = T.Cast(st_ts, x_cur)
                else:
                    ConvOut[tx, g_c] = T.Cast(conv_out_ts, 0.0)

            if W > 1:
                T.sync_threads()
                for s in T.serial(W):
                    flat = s * threads + tid
                    lc = flat // W
                    lk = flat - lc * W
                    g_c_st = c_base + lc
                    if (req_active_v != 0) & (slot_ok_v != 0) & (g_c_st < C):
                        ConvStateOut[safe_slot_v, g_c_st, lk] = cs_sh[lc, lk]

    return ragged_ssm2_conv1d_decode


def make_ragged_ssm2_decode_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    has_dt_bias: bool,
    has_dt_limit: bool,
    dt_min: float,
    dt_max: float,
    fuse_silu_gate: bool,
    x_dtype,
    dt_dtype,
    dt_bias_dtype,
    a_dtype,
    d_dtype,
    gate_dtype,
    ssm_dtype,
    dt_in_dim: int | None = None,
    dt_offset: int = 0,
    gate_in_dim: int | None = None,
    gate_offset: int = 0,
    y_out_dtype=None,
    block_p: int | None = None,
    pipe_stages: int | None = None,
    swap_grid: bool | None = None,
):
    """Build specialized high-occupancy head-parallel single-step decode SSM-2 ``@T.prim_func``.

    Token-indexed ``(ceildiv(P, P_PER_CTA), H, num_tokens)`` grid saturates all
    SMs across every batch size — ``512`` CTAs even at ``B=1`` (``P_PER_CTA=8``)
    and ``16,384`` ultra-lean ``128``-thread CTAs at ``B=128``
    (``P_PER_CTA=32``) with zero wave-tail quantization, aligned SMEM-cached
    ``B`` (pre-scaled by ``dt``) & ``C`` (zero-bank-conflict ``LDS.128`` without
    register duplication), in-place ``fp32`` ``h_f`` reuse (no ``prod_f``
    register duplication), 128-bit vectorized ``T.copy`` software pipelining
    (3-stage ring default for ``fp32`` when ``tiles_per_cta >= 4``, 2-stage
    otherwise) with **zero** CTA barriers inside the ``SSMState`` loop,
    warp-shuffle ``T.reduce_sum``, and optional zero-copy ``projected_in_proj``
    indexing for ``DtRaw`` and ``Gate``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={6: 1}``):
        ``(ConvOut, DtRaw, DtBias, ALog, D, Gate, SSMState, QueryStartLoc,
        StateIndices, Distribution, YOut, SSMStateOut)``
    """
    x_ts = _dtype_str(x_dtype)
    y_out_ts = _dtype_str(x_dtype if y_out_dtype is None else y_out_dtype)
    dt_ts = _dtype_str(dt_dtype)
    dtb_ts = _dtype_str(dt_bias_dtype)
    a_ts = _dtype_str(a_dtype)
    d_ts = _dtype_str(d_dtype)
    g_ts = _dtype_str(gate_dtype)
    ssm_ts = _dtype_str(ssm_dtype)
    accum = "float32"

    _ = num_slots, num_state_indices
    NT_HINT = int(num_tokens)
    NT = tilelang_dynamic("NT", "int32")
    H = int(num_heads)
    G = int(n_groups)
    P = int(head_dim)
    N_ = int(ssm_state_size)
    INTER = H * P
    CONV_DIM = INTER + 2 * G * N_
    NS = tilelang_dynamic("NS", "int32")
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    REPEAT = H // G
    DTB_LEN = H if has_dt_bias else 1
    DT_IN_C = int(dt_in_dim) if dt_in_dim is not None else H
    DT_OFF = int(dt_offset)
    GATE_T = NT if fuse_silu_gate else 1
    GATE_C = (int(gate_in_dim) if gate_in_dim is not None else INTER) if fuse_silu_gate else 1
    GATE_OFF = int(gate_offset) if fuse_silu_gate else 0
    BSEARCH_STEPS = 16 if int(num_qsl_seqs) <= 32768 else max(1, (int(num_qsl_seqs) + 1).bit_length())

    dt_min_f = float(dt_min)
    dt_max_f = float(dt_max)

    use_vec_ssm, VEC_BP, P_PER_CTA, decode_threads, eff_pipe_stages = resolve_ssm2_decode_schedule(
        num_tokens=NT_HINT,
        num_heads=H,
        head_dim=P,
        ssm_state_size=N_,
        ssm_dtype=ssm_ts,
        block_p=block_p,
        pipe_stages=pipe_stages,
    )
    N_PAD = N_ if use_vec_ssm else max(32, 1 << (max(1, N_) - 1).bit_length())
    TILES_PER_CTA = (P_PER_CTA // VEC_BP) if use_vec_ssm else 1
    reuse_h_as_prod = use_vec_ssm and (ssm_ts == "float32")
    use_triple_pipe = use_vec_ssm and (eff_pipe_stages == 3)
    use_double_pipe = use_vec_ssm and (eff_pipe_stages == 2)
    TRIPLE_MAIN = ((TILES_PER_CTA - 2) // 3) if use_triple_pipe else 0
    TRIPLE_REM = ((TILES_PER_CTA - 2) % 3) if use_triple_pipe else 0
    TRIPLE_TAIL = 3 * TRIPLE_MAIN
    DOUBLE_MAIN = ((TILES_PER_CTA - 1) // 2) if use_double_pipe else 0
    DOUBLE_REM = ((TILES_PER_CTA - 1) % 2) if use_double_pipe else 0
    DOUBLE_TAIL = 2 * DOUBLE_MAIN

    P_TILES = (P + P_PER_CTA - 1) // P_PER_CTA
    use_swap_grid = (NT_HINT > 65535) if swap_grid is None else bool(swap_grid)
    grid_x = NT if use_swap_grid else P_TILES
    grid_z = P_TILES if use_swap_grid else NT

    @T.prim_func
    def ragged_ssm2_decode(
        ConvOut: T.Tensor((NT, CONV_DIM), x_ts),
        DtRaw: T.Tensor((NT, DT_IN_C), dt_ts),
        DtBias: T.Tensor((DTB_LEN,), dtb_ts),
        ALog: T.Tensor((H,), a_ts),
        D: T.Tensor((H,), d_ts),
        Gate: T.Tensor((GATE_T, GATE_C), g_ts),
        SSMState: T.Tensor((NS, H, P, N_), ssm_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        YOut: T.Tensor((NT, INTER), y_out_ts),
        SSMStateOut: T.Tensor((NS, H, P, N_), ssm_ts),
    ):
        with T.Kernel(grid_x, H, grid_z, threads=decode_threads) as (gx_k, hx, gz_k):
            if use_swap_grid:
                tx = gx_k
                px = gz_k
            else:
                px = gx_k
                tx = gz_k
            tid = T.get_thread_binding(0)
            gx = hx // REPEAT
            p_start = px * P_PER_CTA

            B_sh = T.alloc_shared((N_PAD,), accum)
            C_sh = T.alloc_shared((N_PAD,), accum)
            X_sh = T.alloc_shared((P_PER_CTA,), accum)
            Y_sh = T.alloc_shared((P_PER_CTA,), accum)
            # [req_active, slot_r]
            meta_sh = T.alloc_shared((2,), "int32")
            if use_vec_ssm:
                h_f0 = T.alloc_fragment((VEC_BP, N_), ssm_ts)
                if use_triple_pipe:
                    h_f1 = T.alloc_fragment((VEC_BP, N_), ssm_ts)
                    h_f2 = T.alloc_fragment((VEC_BP, N_), ssm_ts)
                elif use_double_pipe:
                    h_f1 = T.alloc_fragment((VEC_BP, N_), ssm_ts)
                if not reuse_h_as_prod:
                    prod_f = T.alloc_fragment((VEC_BP, N_), accum)
            else:
                prod_f = T.alloc_fragment((VEC_BP, N_PAD), accum)
            y_f = T.alloc_fragment((VEC_BP,), accum)
            dt_var = T.alloc_var("float32")

            nr_q_tmp = T.alloc_var("int32")
            nv_tmp = T.alloc_var("int32")
            q0_tmp = T.alloc_var("int32")
            tv_tmp = T.alloc_var("int32")
            r_tmp = T.alloc_var("int32")
            lo_tmp = T.alloc_var("int32")
            hi_tmp = T.alloc_var("int32")
            mid_tmp = T.alloc_var("int32")
            sr_tmp = T.alloc_var("int32")
            er_tmp = T.alloc_var("int32")

            if tid == 0:
                nr_q_tmp = NR_Q_P1 - 1
                nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), nr_q_tmp)
                q0_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                tv_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_tmp]), 0), NT)
                meta_sh[0] = 0
                meta_sh[1] = -1
                if (nv_tmp > 0) & (tx >= q0_tmp) & (tx < tv_tmp):
                    tx_safe = T.min(tx, T.max(nr_q_tmp - 1, 0))
                    fast_s0 = T.Cast("int32", QueryStartLoc[tx_safe])
                    fast_s1 = T.Cast("int32", QueryStartLoc[tx_safe + 1])
                    if (tx < nv_tmp) & (fast_s0 == tx) & (fast_s1 == tx + 1):
                        r_tmp = tx
                    else:
                        lo_tmp = 0
                        hi_tmp = nv_tmp
                        for _step in T.serial(BSEARCH_STEPS):
                            mid_tmp = (lo_tmp + hi_tmp) // 2
                            q_mid = T.Cast("int32", QueryStartLoc[T.min(mid_tmp, nr_q_tmp)])
                            go_right = (lo_tmp < hi_tmp) & (q_mid <= tx)
                            go_left = (lo_tmp < hi_tmp) & (q_mid > tx)
                            lo_tmp = T.if_then_else(go_right, mid_tmp + 1, lo_tmp)
                            hi_tmp = T.if_then_else(go_left, mid_tmp, hi_tmp)
                        r_tmp = T.min(T.max(lo_tmp - 1, 0), T.max(nr_q_tmp - 1, 0))
                    sr_tmp = T.Cast("int32", QueryStartLoc[r_tmp])
                    er_tmp = T.Cast("int32", QueryStartLoc[r_tmp + 1])
                    if (r_tmp < nv_tmp) & (sr_tmp == tx) & (er_tmp == tx + 1):
                        meta_sh[0] = 1
                        if r_tmp < NR_S:
                            meta_sh[1] = T.Cast("int32", StateIndices[r_tmp])
            T.sync_threads()

            req_active_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            slot_ok_v = T.alloc_var("int32")
            slot_invalid_v = T.alloc_var("int32")
            pad_zero_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")

            req_active_v = meta_sh[0]
            slot_v = meta_sh[1]
            slot_ok_v = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            slot_invalid_v = 1 - slot_ok_v
            pad_zero_v = 1 - req_active_v
            safe_slot_v = T.if_then_else(slot_ok_v != 0, slot_v, 0)

            b_col_base = INTER + gx * N_
            c_col_base = INTER + G * N_ + gx * N_

            for _active in T.serial(req_active_v):
                d_val = T.Cast(accum, D[hx])
                a_real = -T.exp(T.Cast(accum, ALog[hx]))
                if has_dt_bias:
                    z_dt = T.Cast(accum, DtRaw[tx, DT_OFF + hx]) + T.Cast(accum, DtBias[hx])
                else:
                    z_dt = T.Cast(accum, DtRaw[tx, DT_OFF + hx])
                dt_var = T.if_then_else(
                    z_dt >= 0.0,
                    z_dt + T.log(1.0 + T.exp(-z_dt)),
                    T.log(1.0 + T.exp(z_dt)),
                )
                if has_dt_limit:
                    dt_var = T.min(T.max(dt_var, dt_min_f), dt_max_f)
                dt_val = dt_var
                da_val = T.exp(dt_val * a_real)

                for ni in T.serial(T.ceildiv(N_PAD, decode_threads)):
                    n = ni * decode_threads + tid
                    if n < N_PAD:
                        if n < N_:
                            B_sh[n] = dt_val * T.Cast(accum, ConvOut[tx, b_col_base + n])
                            C_sh[n] = T.Cast(accum, ConvOut[tx, c_col_base + n])
                        else:
                            B_sh[n] = 0.0
                            C_sh[n] = 0.0
                for idx in T.serial(T.ceildiv(P_PER_CTA, decode_threads)):
                    lp = idx * decode_threads + tid
                    if lp < P_PER_CTA:
                        p_idx = p_start + lp
                        if p_idx < P:
                            X_sh[lp] = T.Cast(accum, ConvOut[tx, hx * P + p_idx])
                        else:
                            X_sh[lp] = 0.0
                T.sync_threads()

                if use_vec_ssm:
                    for _sv in T.serial(slot_ok_v):
                        if use_triple_pipe:
                            p_init1 = p_start + VEC_BP
                            T.copy(SSMState[safe_slot_v, hx, p_start : p_start + VEC_BP, :], h_f0)
                            T.copy(SSMState[safe_slot_v, hx, p_init1 : p_init1 + VEC_BP, :], h_f1)

                            if TRIPLE_MAIN > 0:
                                for grp in T.serial(TRIPLE_MAIN):
                                    ti0 = grp * 3
                                    p_pf0 = p_start + (ti0 + 2) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx, p_pf0 : p_pf0 + VEC_BP, :], h_f2)

                                    lp0 = ti0 * VEC_BP
                                    gp0 = p_start + lp0
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f0[r, n] = da_val * h_f0[r, n] + X_sh[lp0 + r] * B_sh[n]
                                    T.copy(h_f0, SSMStateOut[safe_slot_v, hx, gp0 : gp0 + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f0[r, n] = h_f0[r, n] * C_sh[n]
                                    T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[lp0 + r] = y_f[r] + d_val * X_sh[lp0 + r]

                                    ti1 = ti0 + 1
                                    p_pf1 = p_start + (ti0 + 3) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx, p_pf1 : p_pf1 + VEC_BP, :], h_f0)

                                    lp1 = ti1 * VEC_BP
                                    gp1 = p_start + lp1
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f1[r, n] = da_val * h_f1[r, n] + X_sh[lp1 + r] * B_sh[n]
                                    T.copy(h_f1, SSMStateOut[safe_slot_v, hx, gp1 : gp1 + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f1[r, n] = h_f1[r, n] * C_sh[n]
                                    T.reduce_sum(h_f1, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[lp1 + r] = y_f[r] + d_val * X_sh[lp1 + r]

                                    ti2 = ti0 + 2
                                    p_pf2 = p_start + (ti0 + 4) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx, p_pf2 : p_pf2 + VEC_BP, :], h_f1)

                                    lp2 = ti2 * VEC_BP
                                    gp2 = p_start + lp2
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f2[r, n] = da_val * h_f2[r, n] + X_sh[lp2 + r] * B_sh[n]
                                    T.copy(h_f2, SSMStateOut[safe_slot_v, hx, gp2 : gp2 + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f2[r, n] = h_f2[r, n] * C_sh[n]
                                    T.reduce_sum(h_f2, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[lp2 + r] = y_f[r] + d_val * X_sh[lp2 + r]

                            if TRIPLE_REM >= 1:
                                e_pf2 = p_start + (TRIPLE_TAIL + 2) * VEC_BP
                                T.copy(SSMState[safe_slot_v, hx, e_pf2 : e_pf2 + VEC_BP, :], h_f2)

                            e_lp0 = TRIPLE_TAIL * VEC_BP
                            e_gp0 = p_start + e_lp0
                            for r, n in T.Parallel(VEC_BP, N_):
                                h_f0[r, n] = da_val * h_f0[r, n] + X_sh[e_lp0 + r] * B_sh[n]
                            T.copy(h_f0, SSMStateOut[safe_slot_v, hx, e_gp0 : e_gp0 + VEC_BP, :])
                            for r, n in T.Parallel(VEC_BP, N_):
                                h_f0[r, n] = h_f0[r, n] * C_sh[n]
                            T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                            for r in T.Parallel(VEC_BP):
                                Y_sh[e_lp0 + r] = y_f[r] + d_val * X_sh[e_lp0 + r]

                            if TRIPLE_REM == 2:
                                e_pf3 = p_start + (TRIPLE_TAIL + 3) * VEC_BP
                                T.copy(SSMState[safe_slot_v, hx, e_pf3 : e_pf3 + VEC_BP, :], h_f0)

                            e_lp1 = (TRIPLE_TAIL + 1) * VEC_BP
                            e_gp1 = p_start + e_lp1
                            for r, n in T.Parallel(VEC_BP, N_):
                                h_f1[r, n] = da_val * h_f1[r, n] + X_sh[e_lp1 + r] * B_sh[n]
                            T.copy(h_f1, SSMStateOut[safe_slot_v, hx, e_gp1 : e_gp1 + VEC_BP, :])
                            for r, n in T.Parallel(VEC_BP, N_):
                                h_f1[r, n] = h_f1[r, n] * C_sh[n]
                            T.reduce_sum(h_f1, y_f, dim=1, clear=True)
                            for r in T.Parallel(VEC_BP):
                                Y_sh[e_lp1 + r] = y_f[r] + d_val * X_sh[e_lp1 + r]

                            if TRIPLE_REM >= 1:
                                e_lp2 = (TRIPLE_TAIL + 2) * VEC_BP
                                e_gp2 = p_start + e_lp2
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f2[r, n] = da_val * h_f2[r, n] + X_sh[e_lp2 + r] * B_sh[n]
                                T.copy(h_f2, SSMStateOut[safe_slot_v, hx, e_gp2 : e_gp2 + VEC_BP, :])
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f2[r, n] = h_f2[r, n] * C_sh[n]
                                T.reduce_sum(h_f2, y_f, dim=1, clear=True)
                                for r in T.Parallel(VEC_BP):
                                    Y_sh[e_lp2 + r] = y_f[r] + d_val * X_sh[e_lp2 + r]

                            if TRIPLE_REM == 2:
                                e_lp3 = (TRIPLE_TAIL + 3) * VEC_BP
                                e_gp3 = p_start + e_lp3
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = da_val * h_f0[r, n] + X_sh[e_lp3 + r] * B_sh[n]
                                T.copy(h_f0, SSMStateOut[safe_slot_v, hx, e_gp3 : e_gp3 + VEC_BP, :])
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = h_f0[r, n] * C_sh[n]
                                T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                for r in T.Parallel(VEC_BP):
                                    Y_sh[e_lp3 + r] = y_f[r] + d_val * X_sh[e_lp3 + r]

                        elif use_double_pipe:
                            T.copy(SSMState[safe_slot_v, hx, p_start : p_start + VEC_BP, :], h_f0)
                            if DOUBLE_MAIN > 0:
                                for grp in T.serial(DOUBLE_MAIN):
                                    ti0 = grp * 2
                                    p_pf0 = p_start + (ti0 + 1) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx, p_pf0 : p_pf0 + VEC_BP, :], h_f1)

                                    lp0 = ti0 * VEC_BP
                                    gp0 = p_start + lp0
                                    if reuse_h_as_prod:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f0[r, n] = da_val * h_f0[r, n] + X_sh[lp0 + r] * B_sh[n]
                                        T.copy(h_f0, SSMStateOut[safe_slot_v, hx, gp0 : gp0 + VEC_BP, :])
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f0[r, n] = h_f0[r, n] * C_sh[n]
                                        T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                    else:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_val0 = da_val * T.Cast(accum, h_f0[r, n]) + X_sh[lp0 + r] * B_sh[n]
                                            h_f0[r, n] = T.Cast(ssm_ts, h_val0)
                                            prod_f[r, n] = h_val0 * C_sh[n]
                                        T.copy(h_f0, SSMStateOut[safe_slot_v, hx, gp0 : gp0 + VEC_BP, :])
                                        T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[lp0 + r] = y_f[r] + d_val * X_sh[lp0 + r]

                                    ti1 = ti0 + 1
                                    p_pf1 = p_start + (ti0 + 2) * VEC_BP
                                    T.copy(SSMState[safe_slot_v, hx, p_pf1 : p_pf1 + VEC_BP, :], h_f0)

                                    lp1 = ti1 * VEC_BP
                                    gp1 = p_start + lp1
                                    if reuse_h_as_prod:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f1[r, n] = da_val * h_f1[r, n] + X_sh[lp1 + r] * B_sh[n]
                                        T.copy(h_f1, SSMStateOut[safe_slot_v, hx, gp1 : gp1 + VEC_BP, :])
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_f1[r, n] = h_f1[r, n] * C_sh[n]
                                        T.reduce_sum(h_f1, y_f, dim=1, clear=True)
                                    else:
                                        for r, n in T.Parallel(VEC_BP, N_):
                                            h_val1 = da_val * T.Cast(accum, h_f1[r, n]) + X_sh[lp1 + r] * B_sh[n]
                                            h_f1[r, n] = T.Cast(ssm_ts, h_val1)
                                            prod_f[r, n] = h_val1 * C_sh[n]
                                        T.copy(h_f1, SSMStateOut[safe_slot_v, hx, gp1 : gp1 + VEC_BP, :])
                                        T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                    for r in T.Parallel(VEC_BP):
                                        Y_sh[lp1 + r] = y_f[r] + d_val * X_sh[lp1 + r]

                            if DOUBLE_REM == 1:
                                d_pf1 = p_start + (DOUBLE_TAIL + 1) * VEC_BP
                                T.copy(SSMState[safe_slot_v, hx, d_pf1 : d_pf1 + VEC_BP, :], h_f1)

                            d_lp0 = DOUBLE_TAIL * VEC_BP
                            d_gp0 = p_start + d_lp0
                            if reuse_h_as_prod:
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = da_val * h_f0[r, n] + X_sh[d_lp0 + r] * B_sh[n]
                                T.copy(h_f0, SSMStateOut[safe_slot_v, hx, d_gp0 : d_gp0 + VEC_BP, :])
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = h_f0[r, n] * C_sh[n]
                                T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                            else:
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_val0 = da_val * T.Cast(accum, h_f0[r, n]) + X_sh[d_lp0 + r] * B_sh[n]
                                    h_f0[r, n] = T.Cast(ssm_ts, h_val0)
                                    prod_f[r, n] = h_val0 * C_sh[n]
                                T.copy(h_f0, SSMStateOut[safe_slot_v, hx, d_gp0 : d_gp0 + VEC_BP, :])
                                T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                            for r in T.Parallel(VEC_BP):
                                Y_sh[d_lp0 + r] = y_f[r] + d_val * X_sh[d_lp0 + r]

                            if DOUBLE_REM == 1:
                                d_lp1 = (DOUBLE_TAIL + 1) * VEC_BP
                                d_gp1 = p_start + d_lp1
                                if reuse_h_as_prod:
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f1[r, n] = da_val * h_f1[r, n] + X_sh[d_lp1 + r] * B_sh[n]
                                    T.copy(h_f1, SSMStateOut[safe_slot_v, hx, d_gp1 : d_gp1 + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f1[r, n] = h_f1[r, n] * C_sh[n]
                                    T.reduce_sum(h_f1, y_f, dim=1, clear=True)
                                else:
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_val1 = da_val * T.Cast(accum, h_f1[r, n]) + X_sh[d_lp1 + r] * B_sh[n]
                                        h_f1[r, n] = T.Cast(ssm_ts, h_val1)
                                        prod_f[r, n] = h_val1 * C_sh[n]
                                    T.copy(h_f1, SSMStateOut[safe_slot_v, hx, d_gp1 : d_gp1 + VEC_BP, :])
                                    T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                for r in T.Parallel(VEC_BP):
                                    Y_sh[d_lp1 + r] = y_f[r] + d_val * X_sh[d_lp1 + r]
                        else:
                            for pt in T.serial(TILES_PER_CTA):
                                lp_s = pt * VEC_BP
                                gp_s = p_start + lp_s
                                T.copy(SSMState[safe_slot_v, hx, gp_s : gp_s + VEC_BP, :], h_f0)
                                if reuse_h_as_prod:
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f0[r, n] = da_val * h_f0[r, n] + X_sh[lp_s + r] * B_sh[n]
                                    T.copy(h_f0, SSMStateOut[safe_slot_v, hx, gp_s : gp_s + VEC_BP, :])
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_f0[r, n] = h_f0[r, n] * C_sh[n]
                                    T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                                else:
                                    for r, n in T.Parallel(VEC_BP, N_):
                                        h_val = da_val * T.Cast(accum, h_f0[r, n]) + X_sh[lp_s + r] * B_sh[n]
                                        h_f0[r, n] = T.Cast(ssm_ts, h_val)
                                        prod_f[r, n] = h_val * C_sh[n]
                                    T.copy(h_f0, SSMStateOut[safe_slot_v, hx, gp_s : gp_s + VEC_BP, :])
                                    T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                                for r in T.Parallel(VEC_BP):
                                    Y_sh[lp_s + r] = y_f[r] + d_val * X_sh[lp_s + r]

                    for _iv in T.serial(slot_invalid_v):
                        for pt in T.serial(TILES_PER_CTA):
                            lp_iv = pt * VEC_BP
                            if reuse_h_as_prod:
                                for r, n in T.Parallel(VEC_BP, N_):
                                    h_f0[r, n] = (X_sh[lp_iv + r] * B_sh[n]) * C_sh[n]
                                T.reduce_sum(h_f0, y_f, dim=1, clear=True)
                            else:
                                for r, n in T.Parallel(VEC_BP, N_):
                                    prod_f[r, n] = (X_sh[lp_iv + r] * B_sh[n]) * C_sh[n]
                                T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                            for r in T.Parallel(VEC_BP):
                                Y_sh[lp_iv + r] = y_f[r] + d_val * X_sh[lp_iv + r]
                else:
                    for r, n in T.Parallel(VEC_BP, N_PAD):
                        p_idx = p_start + r
                        if (p_idx < P) & (n < N_):
                            h_old = T.if_then_else(
                                slot_ok_v != 0,
                                T.Cast(accum, SSMState[safe_slot_v, hx, p_idx, n]),
                                0.0,
                            )
                            h_new = da_val * h_old + B_sh[n] * X_sh[r]
                            if slot_ok_v != 0:
                                SSMStateOut[safe_slot_v, hx, p_idx, n] = T.Cast(ssm_ts, h_new)
                            prod_f[r, n] = h_new * C_sh[n]
                        else:
                            prod_f[r, n] = 0.0

                    T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                    for r in T.Parallel(VEC_BP):
                        Y_sh[r] = y_f[r] + d_val * X_sh[r]

                T.sync_threads()

                for idx in T.serial(T.ceildiv(P_PER_CTA, decode_threads)):
                    lp = idx * decode_threads + tid
                    if lp < P_PER_CTA:
                        p_idx = p_start + lp
                        if p_idx < P:
                            if fuse_silu_gate:
                                g_v = T.Cast(accum, Gate[tx, GATE_OFF + hx * P + p_idx])
                                out_v = Y_sh[lp] * (g_v / (1.0 + T.exp(-g_v)))
                            else:
                                out_v = Y_sh[lp]
                            YOut[tx, hx * P + p_idx] = T.Cast(y_out_ts, out_v)

            if pad_zero_v != 0:
                for idx in T.serial(T.ceildiv(P_PER_CTA, decode_threads)):
                    lp = idx * decode_threads + tid
                    if lp < P_PER_CTA:
                        p_idx = p_start + lp
                        if p_idx < P:
                            YOut[tx, hx * P + p_idx] = T.Cast(y_out_ts, 0.0)

    return ragged_ssm2_decode


def make_varlen_ssm2_build_chunks_prim_func(
    *,
    num_tokens: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    chunk_size: int,
    max_chunks: int,
):
    """Build single-CTA metadata kernel splitting active requests into virtual chunks.

    Each virtual chunk belongs strictly to ONE request so Tensor-Core SSD runs
    with zero cross-request boundary masks.

    Grid: ``(1,)``, ``threads=32``.

    Buffer contract (``out_idx=None``):
        ``(QueryStartLoc, StateIndices, Distribution, Bounds, ChunkMeta, ReqChunkRange)``
    """
    _ = num_tokens, num_slots, num_qsl_seqs, num_state_indices, max_chunks
    NR_Q = tilelang_dynamic("NR_Q", "int32")
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    L = int(chunk_size)
    MC = tilelang_dynamic("MC", "int32")

    @T.prim_func
    def varlen_ssm2_build_chunks(
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        Bounds: T.Tensor((2,), "int32"),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        ReqChunkRange: T.Tensor((NR_Q, 2), "int32"),
    ):
        with T.Kernel(1, threads=32) as (_bx,):
            tid = T.get_thread_binding(0)
            nt_v = T.alloc_var("int32")
            ns_v = T.alloc_var("int32")
            nv_v = T.alloc_var("int32")
            q0_v = T.alloc_var("int32")
            tv_v = T.alloc_var("int32")
            vc_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            ec_v = T.alloc_var("int32")
            eff_len_v = T.alloc_var("int32")
            nc_r_v = T.alloc_var("int32")
            slot_r_v = T.alloc_var("int32")
            slot_clean_v = T.alloc_var("int32")
            c_start_v = T.alloc_var("int32")
            c_len_v = T.alloc_var("int32")

            if tid == 0:
                nt_v = T.Cast("int32", Bounds[0])
                ns_v = T.Cast("int32", Bounds[1])
                nv_v = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NR_Q)
                q0_v = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), nt_v)
                tv_v = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_v]), 0), nt_v)
                vc_v = 0

                for r in T.serial(NR_Q):
                    ReqChunkRange[r, 0] = vc_v
                    ReqChunkRange[r, 1] = 0
                    if r < nv_v:
                        sr_v = T.Cast("int32", QueryStartLoc[r])
                        er_v = T.Cast("int32", QueryStartLoc[r + 1])
                        if (sr_v >= q0_v) & (sr_v < tv_v) & (er_v > sr_v):
                            ec_v = T.min(er_v, tv_v)
                            eff_len_v = ec_v - sr_v
                            if eff_len_v > 0:
                                nc_r_v = (eff_len_v + L - 1) // L
                                slot_clean_v = -1
                                if r < NR_S:
                                    slot_r_v = T.Cast("int32", StateIndices[r])
                                    if (slot_r_v >= 0) & (slot_r_v < ns_v):
                                        slot_clean_v = slot_r_v
                                ReqChunkRange[r, 0] = vc_v
                                ReqChunkRange[r, 1] = nc_r_v
                                for k in T.serial(nc_r_v):
                                    if vc_v < MC:
                                        c_start_v = sr_v + k * L
                                        c_len_v = T.min(L, ec_v - c_start_v)
                                        ChunkMeta[vc_v, 0] = c_start_v
                                        ChunkMeta[vc_v, 1] = c_len_v
                                        ChunkMeta[vc_v, 2] = r
                                        ChunkMeta[vc_v, 3] = slot_clean_v
                                        vc_v = vc_v + 1

                for rem in T.serial(MC):
                    if rem >= vc_v:
                        ChunkMeta[rem, 0] = 0
                        ChunkMeta[rem, 1] = 0
                        ChunkMeta[rem, 2] = -1
                        ChunkMeta[rem, 3] = -1

    return varlen_ssm2_build_chunks


def make_varlen_ssm2_chunk_cumsum_and_states_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    max_chunks: int,
    has_dt_bias: bool,
    has_dt_limit: bool,
    dt_min: float,
    dt_max: float,
    x_dtype,
    dt_dtype,
    dt_bias_dtype,
    a_dtype,
    threads: int = 128,
    gemm_dtype=None,
):
    """Build Varlen Chunked SSD Stage 2: per-chunk cumsum + Tensor-Core local states.

    Grid: ``(max_chunks, H)``. Inactive virtual chunks (``clen == 0``) skip all
    ``T.gemm`` and HBM writes via ``n_pt = 0``.

    Buffer contract (``out_idx=None``):
        ``(ConvOut, DtRaw, DtBias, ALog, ChunkMeta, dA_cumsum, DtOut, States)``
    """
    x_ts = _dtype_str(x_dtype)
    gemm_ts = _dtype_str(x_dtype if gemm_dtype is None else gemm_dtype)
    dt_ts = _dtype_str(dt_dtype)
    dtb_ts = _dtype_str(dt_bias_dtype)
    a_ts = _dtype_str(a_dtype)
    accum = "float32"

    _ = num_tokens, max_chunks
    NT = tilelang_dynamic("NT", "int32")
    H = int(num_heads)
    G = int(n_groups)
    P = int(head_dim)
    N_ = int(ssm_state_size)
    INTER = H * P
    CONV_DIM = INTER + 2 * G * N_
    L = int(chunk_size)
    MC = tilelang_dynamic("MC", "int32")
    REPEAT = H // G
    DTB_LEN = H if has_dt_bias else 1
    use_bf16_split = (x_ts == "float32") and (gemm_ts == "bfloat16")
    BP, BN = _chunk_tile_dims(P, N_, gemm_ts)
    NUM_PT = math.ceil(P / BP)
    NUM_NT = math.ceil(N_ / BN)
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX
    dt_min_f = float(dt_min)
    dt_max_f = float(dt_max)

    @T.prim_func
    def varlen_ssm2_chunk_cumsum_and_states(
        ConvOut: T.Tensor((NT, CONV_DIM), x_ts),
        DtRaw: T.Tensor((NT, H), dt_ts),
        DtBias: T.Tensor((DTB_LEN,), dtb_ts),
        ALog: T.Tensor((H,), a_ts),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        dA_cumsum: T.Tensor((MC, H, L), accum),
        DtOut: T.Tensor((MC, H, L), accum),
        States: T.Tensor((MC, H, P, N_), accum),
    ):
        with T.Kernel(MC, H, threads=threads) as (vc, hx):
            tid = T.get_thread_binding(0)
            gx = hx // REPEAT
            X_sc_sh = T.alloc_shared((L, BP), gemm_ts)
            B_sh = T.alloc_shared((L, BN), gemm_ts)
            if use_bf16_split:
                X_sc_lo_sh = T.alloc_shared((L, BP), gemm_ts)
                B_lo_sh = T.alloc_shared((L, BN), gemm_ts)
            meta_sh = T.alloc_shared((2,), "int32")
            dt_sh = T.alloc_shared((L,), accum)
            dA_cs_sh = T.alloc_shared((L,), accum)
            state_acc = T.alloc_fragment((BP, BN), accum)
            run_v = T.alloc_var("float32")
            dt_tmp = T.alloc_var("float32")

            if tid == 0:
                meta_sh[0] = ChunkMeta[vc, 0]
                meta_sh[1] = ChunkMeta[vc, 1]
            T.sync_threads()

            t_start = T.alloc_var("int32")
            clen = T.alloc_var("int32")
            has_chunk = T.alloc_var("int32")
            n_pt = T.alloc_var("int32")

            t_start = meta_sh[0]
            clen = meta_sh[1]
            has_chunk = T.if_then_else(clen > 0, 1, 0)
            n_pt = T.if_then_else(clen > 0, NUM_PT, 0)

            a_real = -T.exp(T.Cast(accum, ALog[hx]))
            b_col_base = INTER + gx * N_

            for idx in T.serial(T.ceildiv(L, threads)):
                l = idx * threads + tid
                if l < L:
                    if l < clen:
                        if has_dt_bias:
                            z_v = T.Cast(accum, DtRaw[t_start + l, hx]) + T.Cast(accum, DtBias[hx])
                        else:
                            z_v = T.Cast(accum, DtRaw[t_start + l, hx])
                        dt_tmp = T.if_then_else(
                            z_v >= 0.0,
                            z_v + T.log(1.0 + T.exp(-z_v)),
                            T.log(1.0 + T.exp(z_v)),
                        )
                        if has_dt_limit:
                            dt_tmp = T.min(T.max(dt_tmp, dt_min_f), dt_max_f)
                        dt_sh[l] = dt_tmp
                    else:
                        dt_sh[l] = 0.0
            T.sync_threads()

            if tid == 0:
                run_v = 0.0
                for l in T.serial(L):
                    run_v = run_v + dt_sh[l] * a_real
                    dA_cs_sh[l] = run_v
            T.sync_threads()

            for idx in T.serial(T.ceildiv(L, threads)):
                l = idx * threads + tid
                if (has_chunk != 0) & (l < L):
                    dA_cumsum[vc, hx, l] = dA_cs_sh[l]
                    DtOut[vc, hx, l] = dt_sh[l]

            for pt in T.serial(n_pt):
                for l, p in T.Parallel(L, BP):
                    p_idx = pt * BP + p
                    if (l < clen) & (p_idx < P):
                        decay = T.exp2(T.min(dA_cs_sh[L - 1] - dA_cs_sh[l], exp_cap) * log2e)
                        x_v = T.Cast(accum, ConvOut[t_start + l, hx * P + p_idx])
                        if use_bf16_split:
                            x_sc_v = x_v * dt_sh[l] * decay
                            x_hi = T.Cast(gemm_ts, x_sc_v)
                            X_sc_sh[l, p] = x_hi
                            X_sc_lo_sh[l, p] = T.Cast(gemm_ts, x_sc_v - T.Cast(accum, x_hi))
                        else:
                            X_sc_sh[l, p] = T.Cast(gemm_ts, x_v * dt_sh[l] * decay)
                    else:
                        X_sc_sh[l, p] = T.Cast(gemm_ts, 0.0)
                        if use_bf16_split:
                            X_sc_lo_sh[l, p] = T.Cast(gemm_ts, 0.0)
                T.sync_threads()

                for nt in T.serial(NUM_NT):
                    for l, n in T.Parallel(L, BN):
                        n_idx = nt * BN + n
                        if (l < clen) & (n_idx < N_):
                            if use_bf16_split:
                                b_v = T.Cast(accum, ConvOut[t_start + l, b_col_base + n_idx])
                                b_hi = T.Cast(gemm_ts, b_v)
                                B_sh[l, n] = b_hi
                                B_lo_sh[l, n] = T.Cast(gemm_ts, b_v - T.Cast(accum, b_hi))
                            else:
                                B_sh[l, n] = T.Cast(gemm_ts, ConvOut[t_start + l, b_col_base + n_idx])
                        else:
                            B_sh[l, n] = T.Cast(gemm_ts, 0.0)
                            if use_bf16_split:
                                B_lo_sh[l, n] = T.Cast(gemm_ts, 0.0)
                    T.sync_threads()

                    T.clear(state_acc)
                    if gemm_ts == "float32":
                        for l in T.serial(L):
                            for p, n in T.Parallel(BP, BN):
                                state_acc[p, n] = state_acc[p, n] + X_sc_sh[l, p] * B_sh[l, n]
                    elif use_bf16_split:
                        T.gemm(X_sc_sh, B_sh, state_acc, transpose_A=True)
                        T.gemm(X_sc_sh, B_lo_sh, state_acc, transpose_A=True)
                        T.gemm(X_sc_lo_sh, B_sh, state_acc, transpose_A=True)
                    else:
                        T.gemm(X_sc_sh, B_sh, state_acc, transpose_A=True)

                    for p, n in T.Parallel(BP, BN):
                        p_idx = pt * BP + p
                        n_idx = nt * BN + n
                        if (p_idx < P) & (n_idx < N_):
                            States[vc, hx, p_idx, n_idx] = state_acc[p, n]
                    T.sync_threads()

    return varlen_ssm2_chunk_cumsum_and_states


def make_varlen_ssm2_state_passing_prim_func(
    *,
    num_heads: int,
    head_dim: int,
    ssm_state_size: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    chunk_size: int,
    max_chunks: int,
    ssm_dtype,
    threads: int = 128,
):
    """Build Varlen Chunked SSD Stage 3: ``O(NC_r)`` inter-chunk state passing.

    Uses dual in-place aliasing: ``States -> PrevStates`` (zero extra state
    buffer!) and ``SSMStateIn -> SSMStateOut`` (zero pool copy!).

    Grid: ``(ceildiv(P, BP_sp) * ceildiv(N, BN_sp), H, num_qsl_seqs)``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={0: 0, 2: 1}``):
        ``(States, dA_cumsum, SSMStateIn, ReqChunkRange, StateIndices, PrevStates, SSMStateOut)``
    """
    _ = num_slots, num_state_indices, max_chunks
    ssm_ts = _dtype_str(ssm_dtype)
    accum = "float32"

    H = int(num_heads)
    P = int(head_dim)
    N_ = int(ssm_state_size)
    NS = tilelang_dynamic("NS", "int32")
    NR_Q = tilelang_dynamic("NR_Q", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    L = int(chunk_size)
    MC = tilelang_dynamic("MC", "int32")

    BP_sp = 16
    BN_sp = 64 if N_ > 32 else 32
    num_p = math.ceil(P / BP_sp)
    num_n = math.ceil(N_ / BN_sp)
    tile_count = num_p * num_n
    swap_grid = int(num_qsl_seqs) > 65535
    grid_x = NR_Q if swap_grid else tile_count
    grid_z = tile_count if swap_grid else NR_Q
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    @T.prim_func
    def varlen_ssm2_state_passing(
        States: T.Tensor((MC, H, P, N_), accum),
        dA_cumsum: T.Tensor((MC, H, L), accum),
        SSMStateIn: T.Tensor((NS, H, P, N_), ssm_ts),
        ReqChunkRange: T.Tensor((NR_Q, 2), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        PrevStates: T.Tensor((MC, H, P, N_), accum),
        SSMStateOut: T.Tensor((NS, H, P, N_), ssm_ts),
    ):
        with T.Kernel(grid_x, H, grid_z, threads=threads) as (gx_k, hx, gz_k):
            if swap_grid:
                rx = gx_k
                tile_idx = gz_k
            else:
                tile_idx = gx_k
                rx = gz_k
            tid = T.get_thread_binding(0)
            pt = tile_idx // num_n
            nt = tile_idx % num_n

            meta_sh = T.alloc_shared((3,), "int32")
            h_run = T.alloc_fragment((BP_sp, BN_sp), accum)
            decay_f = T.alloc_fragment((1,), accum)

            if tid == 0:
                meta_sh[0] = ReqChunkRange[rx, 0]
                meta_sh[1] = ReqChunkRange[rx, 1]
                if rx < NR_S:
                    meta_sh[2] = T.Cast("int32", StateIndices[rx])
                else:
                    meta_sh[2] = -1
            T.sync_threads()

            vc_start_v = T.alloc_var("int32")
            vc_count_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            slot_ok_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            has_req_v = T.alloc_var("int32")

            vc_start_v = meta_sh[0]
            vc_count_v = meta_sh[1]
            slot_v = meta_sh[2]
            slot_ok_v = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            has_req_v = T.if_then_else(vc_count_v > 0, 1, 0)
            safe_slot_v = T.if_then_else((has_req_v != 0) & (slot_ok_v != 0), slot_v, 0)

            for i, j in T.Parallel(BP_sp, BN_sp):
                p_idx = pt * BP_sp + i
                n_idx = nt * BN_sp + j
                if (has_req_v != 0) & (slot_ok_v != 0) & (p_idx < P) & (n_idx < N_):
                    h_run[i, j] = T.Cast(accum, SSMStateIn[safe_slot_v, hx, p_idx, n_idx])
                else:
                    h_run[i, j] = 0.0

            for k in T.serial(vc_count_v):
                vc = vc_start_v + k
                decay_f[0] = T.exp2(T.min(dA_cumsum[vc, hx, L - 1], exp_cap) * log2e)
                for i, j in T.Parallel(BP_sp, BN_sp):
                    p_idx = pt * BP_sp + i
                    n_idx = nt * BN_sp + j
                    if (p_idx < P) & (n_idx < N_):
                        local_s = States[vc, hx, p_idx, n_idx]
                        PrevStates[vc, hx, p_idx, n_idx] = h_run[i, j]
                        h_run[i, j] = decay_f[0] * h_run[i, j] + local_s

            for i, j in T.Parallel(BP_sp, BN_sp):
                p_idx = pt * BP_sp + i
                n_idx = nt * BN_sp + j
                if (has_req_v != 0) & (slot_ok_v != 0) & (p_idx < P) & (n_idx < N_):
                    SSMStateOut[safe_slot_v, hx, p_idx, n_idx] = T.Cast(ssm_ts, h_run[i, j])

    return varlen_ssm2_state_passing


def make_varlen_ssm2_chunk_output_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    max_chunks: int,
    x_dtype,
    d_dtype,
    threads: int = 128,
    y_out_dtype=None,
    gemm_dtype=None,
):
    """Build Varlen Chunked SSD Stage 4: fused intra-chunk + inter-chunk Tensor-Core output.

    Grid: ``(max_chunks, H)``. Inactive virtual chunks execute 0 iterations via
    ``has_chunk = 0``. Writes directly into flat ``YOut[num_tokens, H * P]``.

    Buffer contract (``out_idx=None``):
        ``(ConvOut, D, dA_cumsum, DtOut, PrevStates, ChunkMeta, YOut)``
    """
    x_ts = _dtype_str(x_dtype)
    gemm_ts = _dtype_str(x_dtype if gemm_dtype is None else gemm_dtype)
    y_out_ts = _dtype_str(x_dtype if y_out_dtype is None else y_out_dtype)
    d_ts = _dtype_str(d_dtype)
    accum = "float32"

    _ = num_tokens, max_chunks
    NT = tilelang_dynamic("NT", "int32")
    H = int(num_heads)
    G = int(n_groups)
    P = int(head_dim)
    N_ = int(ssm_state_size)
    INTER = H * P
    CONV_DIM = INTER + 2 * G * N_
    L = int(chunk_size)
    MC = tilelang_dynamic("MC", "int32")
    REPEAT = H // G
    use_bf16_split = (x_ts == "float32") and (gemm_ts == "bfloat16")
    BP, BN = _chunk_tile_dims(P, N_, gemm_ts)
    NUM_PT = math.ceil(P / BP)
    NUM_NT = math.ceil(N_ / BN)
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    @T.prim_func
    def varlen_ssm2_chunk_output(
        ConvOut: T.Tensor((NT, CONV_DIM), x_ts),
        D: T.Tensor((H,), d_ts),
        dA_cumsum: T.Tensor((MC, H, L), accum),
        DtOut: T.Tensor((MC, H, L), accum),
        PrevStates: T.Tensor((MC, H, P, N_), accum),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        YOut: T.Tensor((NT, INTER), y_out_ts),
    ):
        with T.Kernel(MC, H, threads=threads) as (vc, hx):
            tid = T.get_thread_binding(0)
            gx = hx // REPEAT
            b_col_base = INTER + gx * N_
            c_col_base = INTER + G * N_ + gx * N_

            C_sh = T.alloc_shared((L, BN), gemm_ts)
            B_sh = T.alloc_shared((L, BN), gemm_ts)
            CB_sh = T.alloc_shared((L, L), gemm_ts)
            X_sh = T.alloc_shared((L, BP), gemm_ts)
            C_sc_sh = T.alloc_shared((L, BN), gemm_ts)
            H_sh = T.alloc_shared((BP, BN), gemm_ts)
            if use_bf16_split:
                C_lo_sh = T.alloc_shared((L, BN), gemm_ts)
                B_lo_sh = T.alloc_shared((L, BN), gemm_ts)
                CB_lo_sh = T.alloc_shared((L, L), gemm_ts)
                X_lo_sh = T.alloc_shared((L, BP), gemm_ts)
                C_sc_lo_sh = T.alloc_shared((L, BN), gemm_ts)
                H_lo_sh = T.alloc_shared((BP, BN), gemm_ts)
            meta_sh = T.alloc_shared((2,), "int32")
            dA_cs_sh = T.alloc_shared((L,), accum)
            dt_sh = T.alloc_shared((L,), accum)

            cb_acc = T.alloc_fragment((L, L), accum)
            o_acc = T.alloc_fragment((L, BP), accum)

            if tid == 0:
                meta_sh[0] = ChunkMeta[vc, 0]
                meta_sh[1] = ChunkMeta[vc, 1]
            T.sync_threads()

            t_start = T.alloc_var("int32")
            clen = T.alloc_var("int32")
            has_chunk = T.alloc_var("int32")

            t_start = meta_sh[0]
            clen = meta_sh[1]
            has_chunk = T.if_then_else(clen > 0, 1, 0)
            d_val = T.Cast(accum, D[hx])

            for _run in T.serial(has_chunk):
                for idx in T.serial(T.ceildiv(L, threads)):
                    l = idx * threads + tid
                    if l < L:
                        dA_cs_sh[l] = dA_cumsum[vc, hx, l]
                        dt_sh[l] = DtOut[vc, hx, l]
                T.sync_threads()

                T.clear(cb_acc)
                for nt in T.serial(NUM_NT):
                    for l, n in T.Parallel(L, BN):
                        n_idx = nt * BN + n
                        if (l < clen) & (n_idx < N_):
                            if use_bf16_split:
                                c_v = T.Cast(accum, ConvOut[t_start + l, c_col_base + n_idx])
                                b_v = T.Cast(accum, ConvOut[t_start + l, b_col_base + n_idx])
                                c_hi = T.Cast(gemm_ts, c_v)
                                b_hi = T.Cast(gemm_ts, b_v)
                                C_sh[l, n] = c_hi
                                B_sh[l, n] = b_hi
                                C_lo_sh[l, n] = T.Cast(gemm_ts, c_v - T.Cast(accum, c_hi))
                                B_lo_sh[l, n] = T.Cast(gemm_ts, b_v - T.Cast(accum, b_hi))
                            else:
                                C_sh[l, n] = T.Cast(gemm_ts, ConvOut[t_start + l, c_col_base + n_idx])
                                B_sh[l, n] = T.Cast(gemm_ts, ConvOut[t_start + l, b_col_base + n_idx])
                        else:
                            C_sh[l, n] = T.Cast(gemm_ts, 0.0)
                            B_sh[l, n] = T.Cast(gemm_ts, 0.0)
                            if use_bf16_split:
                                C_lo_sh[l, n] = T.Cast(gemm_ts, 0.0)
                                B_lo_sh[l, n] = T.Cast(gemm_ts, 0.0)
                    T.sync_threads()
                    if gemm_ts == "float32":
                        for n in T.serial(BN):
                            for i, j in T.Parallel(L, L):
                                cb_acc[i, j] = cb_acc[i, j] + C_sh[i, n] * B_sh[j, n]
                    elif use_bf16_split:
                        T.gemm(C_sh, B_sh, cb_acc, transpose_B=True)
                        T.gemm(C_sh, B_lo_sh, cb_acc, transpose_B=True)
                        T.gemm(C_lo_sh, B_sh, cb_acc, transpose_B=True)
                    else:
                        T.gemm(C_sh, B_sh, cb_acc, transpose_B=True)
                    T.sync_threads()

                for i, j in T.Parallel(L, L):
                    diff = T.if_then_else(i >= j, dA_cs_sh[i] - dA_cs_sh[j], 0.0)
                    decay = T.if_then_else(i >= j, T.exp2(T.min(diff, exp_cap) * log2e), 0.0)
                    if use_bf16_split:
                        cb_v = cb_acc[i, j] * decay * dt_sh[j]
                        cb_hi = T.Cast(gemm_ts, cb_v)
                        CB_sh[i, j] = cb_hi
                        CB_lo_sh[i, j] = T.Cast(gemm_ts, cb_v - T.Cast(accum, cb_hi))
                    else:
                        CB_sh[i, j] = T.Cast(gemm_ts, cb_acc[i, j] * decay * dt_sh[j])
                T.sync_threads()

                for pt in T.serial(NUM_PT):
                    for l, p in T.Parallel(L, BP):
                        p_idx = pt * BP + p
                        if (l < clen) & (p_idx < P):
                            if use_bf16_split:
                                x_v = T.Cast(accum, ConvOut[t_start + l, hx * P + p_idx])
                                x_hi = T.Cast(gemm_ts, x_v)
                                X_sh[l, p] = x_hi
                                X_lo_sh[l, p] = T.Cast(gemm_ts, x_v - T.Cast(accum, x_hi))
                            else:
                                X_sh[l, p] = T.Cast(gemm_ts, ConvOut[t_start + l, hx * P + p_idx])
                        else:
                            X_sh[l, p] = T.Cast(gemm_ts, 0.0)
                            if use_bf16_split:
                                X_lo_sh[l, p] = T.Cast(gemm_ts, 0.0)
                    T.sync_threads()

                    T.clear(o_acc)
                    if gemm_ts == "float32":
                        for j in T.serial(L):
                            for i, p in T.Parallel(L, BP):
                                o_acc[i, p] = o_acc[i, p] + CB_sh[i, j] * X_sh[j, p]
                    elif use_bf16_split:
                        T.gemm(CB_sh, X_sh, o_acc)
                        T.gemm(CB_sh, X_lo_sh, o_acc)
                        T.gemm(CB_lo_sh, X_sh, o_acc)
                    else:
                        T.gemm(CB_sh, X_sh, o_acc)
                    T.sync_threads()

                    for nt in T.serial(NUM_NT):
                        for l, n in T.Parallel(L, BN):
                            n_idx = nt * BN + n
                            if (l < clen) & (n_idx < N_):
                                decay_h = T.exp2(T.min(dA_cs_sh[l], exp_cap) * log2e)
                                c_v = T.Cast(accum, ConvOut[t_start + l, c_col_base + n_idx])
                                if use_bf16_split:
                                    c_sc_v = c_v * decay_h
                                    c_sc_hi = T.Cast(gemm_ts, c_sc_v)
                                    C_sc_sh[l, n] = c_sc_hi
                                    C_sc_lo_sh[l, n] = T.Cast(gemm_ts, c_sc_v - T.Cast(accum, c_sc_hi))
                                else:
                                    C_sc_sh[l, n] = T.Cast(gemm_ts, c_v * decay_h)
                            else:
                                C_sc_sh[l, n] = T.Cast(gemm_ts, 0.0)
                                if use_bf16_split:
                                    C_sc_lo_sh[l, n] = T.Cast(gemm_ts, 0.0)
                        for p, n in T.Parallel(BP, BN):
                            p_idx = pt * BP + p
                            n_idx = nt * BN + n
                            if (p_idx < P) & (n_idx < N_):
                                if use_bf16_split:
                                    h_v = PrevStates[vc, hx, p_idx, n_idx]
                                    h_hi = T.Cast(gemm_ts, h_v)
                                    H_sh[p, n] = h_hi
                                    H_lo_sh[p, n] = T.Cast(gemm_ts, h_v - T.Cast(accum, h_hi))
                                else:
                                    H_sh[p, n] = T.Cast(gemm_ts, PrevStates[vc, hx, p_idx, n_idx])
                            else:
                                H_sh[p, n] = T.Cast(gemm_ts, 0.0)
                                if use_bf16_split:
                                    H_lo_sh[p, n] = T.Cast(gemm_ts, 0.0)
                        T.sync_threads()
                        if gemm_ts == "float32":
                            for n in T.serial(BN):
                                for i, p in T.Parallel(L, BP):
                                    o_acc[i, p] = o_acc[i, p] + C_sc_sh[i, n] * H_sh[p, n]
                        elif use_bf16_split:
                            T.gemm(C_sc_sh, H_sh, o_acc, transpose_B=True)
                            T.gemm(C_sc_sh, H_lo_sh, o_acc, transpose_B=True)
                            T.gemm(C_sc_lo_sh, H_sh, o_acc, transpose_B=True)
                        else:
                            T.gemm(C_sc_sh, H_sh, o_acc, transpose_B=True)
                        T.sync_threads()

                    for l, p in T.Parallel(L, BP):
                        p_idx = pt * BP + p
                        if (l < clen) & (p_idx < P):
                            if x_ts != gemm_ts:
                                x_skip_v = T.Cast(accum, ConvOut[t_start + l, hx * P + p_idx])
                            else:
                                x_skip_v = T.Cast(accum, X_sh[l, p])
                            YOut[t_start + l, hx * P + p_idx] = T.Cast(
                                y_out_ts,
                                o_acc[l, p] + d_val * x_skip_v,
                            )
                    T.sync_threads()

    return varlen_ssm2_chunk_output


def make_varlen_ssm2_serial_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    has_dt_bias: bool,
    has_dt_limit: bool,
    dt_min: float,
    dt_max: float,
    x_dtype,
    dt_dtype,
    dt_bias_dtype,
    a_dtype,
    d_dtype,
    ssm_dtype,
    y_out_dtype=None,
):
    """Build native TileLang varlen serial fallback for small ``P < 16`` or ``N < 16``.

    Uses explicit ``tid``-strided ``T.serial`` loops with zero ``T.Parallel``
    layout restrictions so arbitrary compact dimensions (e.g. ``P=16, N=8`` or
    ``P=3, N=5``) compile and execute cleanly on GPU.

    Grid: ``(num_qsl_seqs, H)``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 1}``):
        ``(ConvOut, DtRaw, DtBias, ALog, D, SSMStateIn, QueryStartLoc,
        StateIndices, Distribution, YOut, SSMStateOut)``
    """
    x_ts = _dtype_str(x_dtype)
    y_out_ts = _dtype_str(x_dtype if y_out_dtype is None else y_out_dtype)
    dt_ts = _dtype_str(dt_dtype)
    dtb_ts = _dtype_str(dt_bias_dtype)
    a_ts = _dtype_str(a_dtype)
    d_ts = _dtype_str(d_dtype)
    ssm_ts = _dtype_str(ssm_dtype)
    accum = "float32"

    _ = num_tokens, num_slots, num_qsl_seqs, num_state_indices
    NT = tilelang_dynamic("NT", "int32")
    H = int(num_heads)
    G = int(n_groups)
    P = int(head_dim)
    N_ = int(ssm_state_size)
    INTER = H * P
    CONV_DIM = INTER + 2 * G * N_
    NS = tilelang_dynamic("NS", "int32")
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    REPEAT = H // G
    DTB_LEN = H if has_dt_bias else 1
    threads = 64 if (P * N_) > 32 else 32
    dt_min_f = float(dt_min)
    dt_max_f = float(dt_max)

    @T.prim_func
    def varlen_ssm2_serial(
        ConvOut: T.Tensor((NT, CONV_DIM), x_ts),
        DtRaw: T.Tensor((NT, H), dt_ts),
        DtBias: T.Tensor((DTB_LEN,), dtb_ts),
        ALog: T.Tensor((H,), a_ts),
        D: T.Tensor((H,), d_ts),
        SSMStateIn: T.Tensor((NS, H, P, N_), ssm_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        YOut: T.Tensor((NT, INTER), y_out_ts),
        SSMStateOut: T.Tensor((NS, H, P, N_), ssm_ts),
    ):
        with T.Kernel(NR_Q_P1 - 1, H, threads=threads) as (rx, hx):
            tid = T.get_thread_binding(0)
            gx = hx // REPEAT
            b_col_base = INTER + gx * N_
            c_col_base = INTER + G * N_ + gx * N_

            meta_sh = T.alloc_shared((5,), "int32")
            h_sh = T.alloc_shared((P, N_), accum)
            x_sh = T.alloc_shared((P,), accum)
            b_sh = T.alloc_shared((N_,), accum)
            c_sh = T.alloc_shared((N_,), accum)
            dt_var = T.alloc_var("float32")
            acc_v = T.alloc_var("float32")

            nv_tmp = T.alloc_var("int32")
            q0_tmp = T.alloc_var("int32")
            tv_tmp = T.alloc_var("int32")
            sr_tmp = T.alloc_var("int32")
            er_tmp = T.alloc_var("int32")
            ec_tmp = T.alloc_var("int32")
            slot_tmp = T.alloc_var("int32")

            if tid == 0:
                nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NR_Q_P1 - 1)
                q0_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                tv_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_tmp]), 0), NT)
                meta_sh[0] = 0
                meta_sh[1] = 0
                meta_sh[2] = 0
                meta_sh[3] = 0
                meta_sh[4] = 0
                if rx < nv_tmp:
                    sr_tmp = T.Cast("int32", QueryStartLoc[rx])
                    er_tmp = T.Cast("int32", QueryStartLoc[rx + 1])
                    if (sr_tmp >= q0_tmp) & (sr_tmp < tv_tmp) & (er_tmp > sr_tmp):
                        ec_tmp = T.min(er_tmp, tv_tmp)
                        if ec_tmp > sr_tmp:
                            meta_sh[0] = 1
                            meta_sh[1] = sr_tmp
                            meta_sh[2] = ec_tmp - sr_tmp
                            if rx < NR_S:
                                slot_tmp = T.Cast("int32", StateIndices[rx])
                                if (slot_tmp >= 0) & (slot_tmp < NS):
                                    meta_sh[3] = slot_tmp
                                    meta_sh[4] = 1
            T.sync_threads()

            active_v = T.alloc_var("int32")
            start_v = T.alloc_var("int32")
            eff_len_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            slot_ok_v = T.alloc_var("int32")

            active_v = meta_sh[0]
            start_v = meta_sh[1]
            eff_len_v = meta_sh[2]
            slot_v = meta_sh[3]
            slot_ok_v = meta_sh[4]

            d_val = T.Cast(accum, D[hx])
            a_real = -T.exp(T.Cast(accum, ALog[hx]))

            for idx in T.serial(T.ceildiv(P * N_, threads)):
                flat = idx * threads + tid
                if flat < P * N_:
                    p = flat // N_
                    n = flat - p * N_
                    if (active_v != 0) & (slot_ok_v != 0):
                        h_sh[p, n] = T.Cast(accum, SSMStateIn[slot_v, hx, p, n])
                    else:
                        h_sh[p, n] = 0.0
            T.sync_threads()

            for step in T.serial(eff_len_v):
                t = start_v + step
                if has_dt_bias:
                    z_dt = T.Cast(accum, DtRaw[t, hx]) + T.Cast(accum, DtBias[hx])
                else:
                    z_dt = T.Cast(accum, DtRaw[t, hx])
                dt_var = T.if_then_else(
                    z_dt >= 0.0,
                    z_dt + T.log(1.0 + T.exp(-z_dt)),
                    T.log(1.0 + T.exp(z_dt)),
                )
                if has_dt_limit:
                    dt_var = T.min(T.max(dt_var, dt_min_f), dt_max_f)
                dt_v = dt_var
                da_v = T.exp(dt_v * a_real)

                for idx in T.serial(T.ceildiv(P, threads)):
                    p = idx * threads + tid
                    if p < P:
                        x_sh[p] = T.Cast(accum, ConvOut[t, hx * P + p])
                for idx in T.serial(T.ceildiv(N_, threads)):
                    n = idx * threads + tid
                    if n < N_:
                        b_sh[n] = dt_v * T.Cast(accum, ConvOut[t, b_col_base + n])
                        c_sh[n] = T.Cast(accum, ConvOut[t, c_col_base + n])
                T.sync_threads()

                for idx in T.serial(T.ceildiv(P * N_, threads)):
                    flat = idx * threads + tid
                    if flat < P * N_:
                        p = flat // N_
                        n = flat - p * N_
                        h_sh[p, n] = da_v * h_sh[p, n] + b_sh[n] * x_sh[p]
                T.sync_threads()

                for idx in T.serial(T.ceildiv(P, threads)):
                    p = idx * threads + tid
                    if p < P:
                        acc_v = d_val * x_sh[p]
                        for n in T.serial(N_):
                            acc_v = acc_v + h_sh[p, n] * c_sh[n]
                        YOut[t, hx * P + p] = T.Cast(y_out_ts, acc_v)
                T.sync_threads()

            for idx in T.serial(T.ceildiv(P * N_, threads)):
                flat = idx * threads + tid
                if (active_v != 0) & (slot_ok_v != 0) & (flat < P * N_):
                    p = flat // N_
                    n = flat - p * N_
                    SSMStateOut[slot_v, hx, p, n] = T.Cast(ssm_ts, h_sh[p, n])

    return varlen_ssm2_serial


def make_ragged_rmsnorm_gated_prim_func(
    *,
    num_tokens: int,
    intermediate_size: int,
    num_qsl_seqs: int,
    norm_n_groups: int,
    norm_eps: float,
    has_norm_weight: bool,
    has_gate: bool,
    norm_before_gate: bool,
    x_dtype,
    gate_dtype,
    norm_weight_dtype,
    gate_in_dim: int | None = None,
    gate_offset: int = 0,
    y_in_dtype=None,
    swap_grid: bool | None = None,
):
    """Build fused grouped ``RMSNormGated`` / ``silu(gate)`` + padding-zero kernel.

    Grid: ``(norm_n_groups, num_tokens)``. Handles arbitrary group sizes
    ``GS = intermediate_size // norm_n_groups`` via single-pass SMEM caching
    when ``GS <= 2048`` (avoiding redundant global reads of ``YIn``/``Gate``
    and duplicate SiLU ``exp``) and tiled streaming reduction otherwise, with
    optional zero-copy ``gate_offset`` indexing into ``projected_in_proj``.

    Buffer contract (``out_idx=None``):
        ``(YIn, Gate, NormW, QueryStartLoc, Distribution, Out)``
    """
    _ = num_qsl_seqs
    x_ts = _dtype_str(x_dtype)
    y_in_ts = _dtype_str(x_dtype if y_in_dtype is None else y_in_dtype)
    g_ts = _dtype_str(gate_dtype)
    nw_ts = _dtype_str(norm_weight_dtype)
    accum = "float32"

    NT = tilelang_dynamic("NT", "int32")
    INTER = int(intermediate_size)
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NG = int(norm_n_groups) if has_norm_weight else 1
    GS = INTER // NG
    eps_f = float(norm_eps)
    GATE_T = NT if has_gate else 1
    GATE_C = (int(gate_in_dim) if gate_in_dim is not None else INTER) if has_gate else 1
    GATE_OFF = int(gate_offset) if has_gate else 0
    NW_LEN = INTER if has_norm_weight else 1
    cache_y_in_smem = has_norm_weight and (GS <= 2048)

    if GS >= 512:
        BG = 256
    elif GS >= 128:
        BG = 128
    elif GS >= 64:
        BG = 64
    else:
        BG = 32
    threads = BG
    N_BLKS = (GS + BG - 1) // BG
    use_swap_grid = (int(num_tokens) > 65535) if swap_grid is None else bool(swap_grid)
    grid_x = NT if use_swap_grid else NG
    grid_y = NG if use_swap_grid else NT

    @T.prim_func
    def ragged_rmsnorm_gated(
        YIn: T.Tensor((NT, INTER), y_in_ts),
        Gate: T.Tensor((GATE_T, GATE_C), g_ts),
        NormW: T.Tensor((NW_LEN,), nw_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        Out: T.Tensor((NT, INTER), x_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx_g, by_g):
            if use_swap_grid:
                tx = bx_g
                ng = by_g
            else:
                ng = bx_g
                tx = by_g
            tid = T.get_thread_binding(0)
            valid_sh = T.alloc_shared((1,), "int32")
            if cache_y_in_smem:
                Y_eff_sh = T.alloc_shared((GS,), accum)
            sq_f = T.alloc_fragment((BG,), accum)
            total_f = T.alloc_fragment((1,), accum)
            if has_norm_weight:
                inv_v = T.alloc_var("float32")

            nv_tmp = T.alloc_var("int32")
            q0_tmp = T.alloc_var("int32")
            tv_tmp = T.alloc_var("int32")

            if tid == 0:
                nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NR_Q_P1 - 1)
                q0_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                tv_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_tmp]), 0), NT)
                valid_sh[0] = T.if_then_else((nv_tmp > 0) & (tx >= q0_tmp) & (tx < tv_tmp), 1, 0)
            T.sync_threads()

            tok_valid = T.alloc_var("int32")
            tok_valid = valid_sh[0]
            g_base = ng * GS

            if has_norm_weight:
                for i in T.Parallel(BG):
                    sq_f[i] = 0.0
                for blk in T.serial(N_BLKS):
                    for i in T.Parallel(BG):
                        k = blk * BG + i
                        if (tok_valid != 0) & (k < GS):
                            gc = g_base + k
                            yv_raw = T.Cast(accum, YIn[tx, gc])
                            if has_gate and (not norm_before_gate):
                                gv = T.Cast(accum, Gate[tx, GATE_OFF + gc])
                                yv_eff = yv_raw * (gv / (1.0 + T.exp(-gv)))
                                if cache_y_in_smem:
                                    Y_eff_sh[k] = yv_eff
                                sq_f[i] = sq_f[i] + yv_eff * yv_eff
                            else:
                                if cache_y_in_smem:
                                    Y_eff_sh[k] = yv_raw
                                sq_f[i] = sq_f[i] + yv_raw * yv_raw
                T.reduce_sum(sq_f, total_f, dim=0, clear=True)
                if cache_y_in_smem:
                    T.sync_threads()
                inv_v = 1.0 / T.sqrt(total_f[0] / float(GS) + eps_f)

            for blk in T.serial(N_BLKS):
                k = blk * BG + tid
                if k < GS:
                    gc = g_base + k
                    if tok_valid != 0:
                        if has_norm_weight:
                            wv = T.Cast(accum, NormW[gc])
                            if has_gate and (not norm_before_gate):
                                if cache_y_in_smem:
                                    out_v = Y_eff_sh[k] * inv_v * wv
                                else:
                                    yv = T.Cast(accum, YIn[tx, gc])
                                    gv = T.Cast(accum, Gate[tx, GATE_OFF + gc])
                                    out_v = (yv * (gv / (1.0 + T.exp(-gv)))) * inv_v * wv
                            elif has_gate:
                                if cache_y_in_smem:
                                    yv = Y_eff_sh[k]
                                else:
                                    yv = T.Cast(accum, YIn[tx, gc])
                                gv = T.Cast(accum, Gate[tx, GATE_OFF + gc])
                                out_v = yv * inv_v * wv * (gv / (1.0 + T.exp(-gv)))
                            else:
                                if cache_y_in_smem:
                                    yv = Y_eff_sh[k]
                                else:
                                    yv = T.Cast(accum, YIn[tx, gc])
                                out_v = yv * inv_v * wv
                        else:
                            yv = T.Cast(accum, YIn[tx, gc])
                            if has_gate:
                                gv = T.Cast(accum, Gate[tx, GATE_OFF + gc])
                                out_v = yv * (gv / (1.0 + T.exp(-gv)))
                            else:
                                out_v = yv
                        Out[tx, gc] = T.Cast(x_ts, out_v)
                    else:
                        Out[tx, gc] = T.Cast(x_ts, 0.0)

    return ragged_rmsnorm_gated


def make_ragged_zero_padding_prim_func(
    *,
    num_tokens: int,
    intermediate_size: int,
    num_qsl_seqs: int,
    x_dtype,
    block_c: int = 128,
):
    """In-place zero padding rows outside ``[QSL[0], QSL[Distribution[2]])``.

    Grid: ``(ceildiv(intermediate_size, block_c), num_tokens)``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={0: 0}``):
        ``(YIn, QueryStartLoc, Distribution, YOut)``
    """
    _ = num_qsl_seqs
    x_ts = _dtype_str(x_dtype)
    NT = tilelang_dynamic("NT", "int32")
    INTER = int(intermediate_size)
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    BC = int(block_c)
    threads = BC
    C_TILES = (INTER + BC - 1) // BC
    swap_grid = int(num_tokens) > 65535
    grid_x = NT if swap_grid else C_TILES
    grid_y = C_TILES if swap_grid else NT

    @T.prim_func
    def ragged_zero_padding(
        YIn: T.Tensor((NT, INTER), x_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        YOut: T.Tensor((NT, INTER), x_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx_g, by_g):
            if swap_grid:
                tx = bx_g
                cx = by_g
            else:
                cx = bx_g
                tx = by_g
            tid = T.get_thread_binding(0)
            pad_sh = T.alloc_shared((1,), "int32")
            nv_tmp = T.alloc_var("int32")
            q0_tmp = T.alloc_var("int32")
            tv_tmp = T.alloc_var("int32")

            if tid == 0:
                nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NR_Q_P1 - 1)
                q0_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                tv_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_tmp]), 0), NT)
                pad_sh[0] = T.if_then_else((nv_tmp <= 0) | (tx < q0_tmp) | (tx >= tv_tmp), 1, 0)
            T.sync_threads()

            is_pad = T.alloc_var("int32")
            is_pad = pad_sh[0]
            gc = cx * BC + tid
            if (is_pad != 0) & (gc < INTER):
                YOut[tx, gc] = T.Cast(x_ts, 0.0)

    return ragged_zero_padding
