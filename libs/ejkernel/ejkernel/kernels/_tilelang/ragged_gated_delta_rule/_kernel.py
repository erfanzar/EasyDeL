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

"""TileLang Ragged Gated Delta Rule forward and backward kernels.

Implements the GDR step from the XLA reference:

    k_state = k @ state
    v_diff = v - exp(g) * k_state
    v_new = beta * v_diff
    q_state = (q * scale) @ state
    q_k = sum(q * scale * k)
    out = exp(g) * q_state + q_k * v_new
    new_state = state * exp(g) + k outer v_new

Inference forward architecture (zero ``HScan`` allocation):

* **Hybrid Chunked WY Tensor-Core Prefill + Direct Short-Seq Decode** (when
  ``num_tokens >= 16``, ``32 <= Dq <= 128``, ``Dv >= 32``, both multiples of
  32, and ``chunk_size >= 16``):
  1. :func:`make_ragged_build_chunks_prim_func` splits requests with
     ``q_len >= 16`` into pure-request virtual chunks of length ``BT in {32, 64}``
     while routing ``1 <= q_len < 16`` (including ``q_len == 1`` decode) to the
     direct register kernel and skipping padding/empty rows (``q_len == 0``) and
     guarding negative/OOB state slots (``state_indices < 0`` or ``>= NS``).
  2. :func:`make_ragged_short_direct_prim_func` executes ``1 <= q_len < 16``
     requests with ``Dv``-tiled register recurrence (``O(q_len)`` steps per CTA,
     zero WY overhead, FP32 ``Beta``/``Decay``) and cooperatively zeroes
     unowned padding tokens.
  3. :func:`make_ragged_chunk_wy_prep_prim_func` runs parallel over ``(MC, H)``
     with 3-term BF16-split Tensor-Core ``T.gemm`` for ``A = (beta * K) @ K^T``,
     ping-pong Hillis-Steele ``G_cs`` in SMEM, exact IEEE FP32
     ``T = (I + A)^{-1}`` via 16x16 forward substitution + block-recursive
     merges, and FP32-stored ``W``, ``U``, ``K_hat``, ``Q_hat`` via 3-term
     split Tensor-Core GEMMs.
  4. :func:`make_ragged_chunk_state_recurrence_prim_func` runs ``O(ceil(L/BT))``
     inter-chunk 3-term split Tensor-Core ``T.gemm`` state updates per long
     request in FP32 registers with FP32 ``PrevH``/``V_new_all`` and in-place
     ``StateIn -> StateOut`` aliasing.
  5. :func:`make_ragged_chunk_output_prim_func` runs parallel over ``(MC, H)``
     computing ``O = Q_g @ PrevH + tril(Q @ K^T) @ V_new`` via 3-term split
     Tensor-Core ``T.gemm`` directly into the aliased ``Out`` buffer.
* **Standalone Fast Direct Path** (``num_tokens < 16`` or unaligned/small
  ``Dq, Dv``): :func:`make_ragged_short_direct_prim_func` with
  ``max_qlen_exclusive=0`` handles all requests in one launch in ``O(q_len)``
  steps per CTA.

Differentiable VJP path retains :func:`make_ragged_prim_func` and
:func:`make_ragged_bwd_simple_prim_func` for exact reverse-mode gradients.
All kernels obey TileLang 0.1.9 + Blackwell SM100 lowering rules: zero runtime
``if`` wrapping ``T.Parallel``/``T.gemm``/``T.reduce_sum``/``T.sync_threads()``,
zero ``[ThreadSync] tid == 0`` warnings, and native SM100 layouts.
"""

import math

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

_SHORT_SEQ_THRESHOLD = 16


def _pick_chunk_tile(num_tokens: int, chunk_size: int) -> int:
    """Select the Tensor-Core chunk tile size ``BT`` in ``{32, 64}``."""
    if int(chunk_size) <= 32 or int(num_tokens) <= 32:
        return 32
    return 64


def _dtype_str(dtype) -> str:
    """Convert a JAX/NumPy floating-point dtype to its TileLang string name.

    Args:
        dtype: Any dtype accepted by ``jnp.dtype()``.

    Returns:
        One of ``"float16"``, ``"bfloat16"``, or ``"float32"``.

    Raises:
        TypeError: if ``dtype`` is not one of the three supported types.
    """
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for ragged GDR: {dtype}")
    return mapping[canonical]


def _l2_eps_for_dtype(ts: str) -> float:
    """Return float32 value of ``1e-6`` rounded to ``ts`` (matching v1 XLA ``_l2norm``)."""
    if ts == "bfloat16":
        return 9.98377799987793e-07
    if ts == "float16":
        return 1.0132789611816406e-06
    return 1.0e-6


def make_decode_step_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_slots: int,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Build the decode-only (one token per request) GDR step ``@T.prim_func``.

    Grid: ``T.Kernel(num_tokens, num_heads)``. Each CTA loads the state slot
    for its token, applies the single GDR update step, then writes the output
    activation and the updated state back.

    Accumulation dtype is always ``float32`` regardless of the input dtype.

    Args:
        num_tokens: Total token count ``NT`` (= number of requests for decode).
        num_heads: Number of heads ``H``.
        qk_head_dim: Q/K head dimension ``Dq``.
        v_head_dim: V head dimension ``Dv``.
        num_slots: State pool size ``NS``.
        use_decay: If ``False`` the kernel skips ``exp(Decay)`` and uses 1.0.
        use_qk_l2norm: If ``True`` Q and K are L2-normalised before the inner product.
        dtype: Compute dtype for all non-state tensors.
        threads: Threads per CUDA CTA (default 128).

    Returns:
        A TileLang ``@T.prim_func`` (``rgdr_step``).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    NT, H, Dq, Dv, NS = num_tokens, num_heads, qk_head_dim, v_head_dim, num_slots
    HS = NT + 1 + (NT % 2)
    scale = 1.0 / math.sqrt(Dq)

    @T.prim_func
    def rgdr_step(
        Q: T.Tensor((NT, H, Dq), ts),
        K: T.Tensor((NT, H, Dq), ts),
        V: T.Tensor((NT, H, Dv), ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H), accum),
        State0: T.Tensor((NS, H, Dq, Dv), accum),
        StateIndices: T.Tensor((NT,), "int32"),
        Out: T.Tensor((NT, H, Dv), ts),
        StateF: T.Tensor((NS, H, Dq, Dv), accum),
        HScan: T.Tensor((NT, HS, H, Dq, Dv), accum),
    ):
        with T.Kernel(NT, H, threads=threads) as (tx, hx):
            slot_v = T.alloc_var("int32")
            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)
            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            qk_v = T.alloc_var(accum)

            slot_v = StateIndices[tx]

            state = T.alloc_fragment((Dq, Dv), accum)
            prod_2d = T.alloc_fragment((Dq, Dv), accum)
            k_state_f = T.alloc_fragment((Dv,), accum)
            q_state_f = T.alloc_fragment((Dv,), accum)

            q_raw_s = T.alloc_shared((Dq,), accum)
            k_raw_s = T.alloc_shared((Dq,), accum)
            q_s = T.alloc_shared((Dq,), accum)
            k_s = T.alloc_shared((Dq,), accum)
            v_s = T.alloc_shared((Dv,), accum)
            k_state_s = T.alloc_shared((Dv,), accum)
            v_new_s = T.alloc_shared((Dv,), accum)
            q_state_s = T.alloc_shared((Dv,), accum)

            for i in T.Parallel(Dq):
                q_raw_s[i] = T.Cast(accum, Q[tx, hx, i])
                k_raw_s[i] = T.Cast(accum, K[tx, hx, i])
            for j in T.Parallel(Dv):
                v_s[j] = T.Cast(accum, V[tx, hx, j])
            T.sync_threads()

            beta_v = Beta[tx, hx]
            if use_decay:
                g_exp_v = T.exp(Decay[tx, hx])
            else:
                g_exp_v = 1.0

            if use_qk_l2norm:
                q_norm_v = 0.0
                k_norm_v = 0.0
                for i in T.serial(Dq):
                    q_norm_v = q_norm_v + q_raw_s[i] * q_raw_s[i]
                    k_norm_v = k_norm_v + k_raw_s[i] * k_raw_s[i]
                inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                for i in T.Parallel(Dq):
                    q_s[i] = q_raw_s[i] * inv_q_v * scale
                    k_s[i] = k_raw_s[i] * inv_k_v
            else:
                for i in T.Parallel(Dq):
                    q_s[i] = q_raw_s[i] * scale
                    k_s[i] = k_raw_s[i]
            T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                state[i, j] = State0[slot_v, hx, i, j]
                HScan[tx, 0, hx, i, j] = state[i, j]

            for i, j in T.Parallel(Dq, Dv):
                prod_2d[i, j] = k_s[i] * state[i, j]
            T.reduce_sum(prod_2d, k_state_f, dim=0, clear=True)
            for j in T.Parallel(Dv):
                k_state_s[j] = k_state_f[j]
            T.sync_threads()

            for j in T.Parallel(Dv):
                v_new_s[j] = beta_v * (v_s[j] - g_exp_v * k_state_s[j])
            T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                prod_2d[i, j] = q_s[i] * state[i, j]
            T.reduce_sum(prod_2d, q_state_f, dim=0, clear=True)
            for j in T.Parallel(Dv):
                q_state_s[j] = q_state_f[j]
            T.sync_threads()

            qk_v = 0.0
            for i in T.serial(Dq):
                qk_v = qk_v + q_s[i] * k_s[i]

            for j in T.Parallel(Dv):
                Out[tx, hx, j] = T.Cast(ts, g_exp_v * q_state_s[j] + qk_v * v_new_s[j])

            for i, j in T.Parallel(Dq, Dv):
                next_state = state[i, j] * g_exp_v + k_s[i] * v_new_s[j]
                StateF[slot_v, hx, i, j] = next_state
                HScan[tx, 1, hx, i, j] = next_state

    return rgdr_step


def make_decode_bwd_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_slots: int,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Build the decode-path GDR backward ``@T.prim_func``.

    Grid: ``T.Kernel(num_slots, num_heads)``. Each CTA finds the token that
    maps to its slot (by scanning ``StateIndices``), re-computes intermediate
    activations from ``HScan``, and accumulates gradients for ``Q``, ``K``,
    ``V``, ``Beta``, ``Decay``, and ``State0``. All 1D vectors used in 2D
    ``T.Parallel(Dq, Dv)`` loops are staged in ``T.alloc_shared`` so TileLang
    layout inference never projects a 2D fragment onto a 1D fragment.

    Args:
        num_tokens: ``NT`` (decode: equals num_requests).
        num_heads: ``H``.
        qk_head_dim: ``Dq``.
        v_head_dim: ``Dv``.
        num_slots: ``NS``.
        use_decay: Whether to differentiate through the decay gate.
        use_qk_l2norm: Whether Q/K were L2-normalised in the forward pass.
        dtype: Compute dtype.
        threads: Threads per CUDA CTA (default 128).

    Returns:
        A TileLang ``@T.prim_func`` (``rgdr_step_bwd``).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    NT, H, Dq, Dv, NS = num_tokens, num_heads, qk_head_dim, v_head_dim, num_slots
    HS = NT + 1 + (NT % 2)
    scale = 1.0 / math.sqrt(Dq)

    @T.prim_func
    def rgdr_step_bwd(
        Q: T.Tensor((NT, H, Dq), ts),
        K: T.Tensor((NT, H, Dq), ts),
        V: T.Tensor((NT, H, Dv), ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H), accum),
        HScan: T.Tensor((NT, HS, H, Dq, Dv), accum),
        StateIndices: T.Tensor((NT,), "int32"),
        dO: T.Tensor((NT, H, Dv), ts),
        dStateF: T.Tensor((NS, H, Dq, Dv), accum),
        dQ: T.Tensor((NT, H, Dq), ts),
        dK: T.Tensor((NT, H, Dq), ts),
        dV: T.Tensor((NT, H, Dv), ts),
        dBeta: T.Tensor((NT, H), accum),
        dDecay: T.Tensor((NT, H), accum),
        dState0: T.Tensor((NS, H, Dq, Dv), accum),
    ):
        with T.Kernel(NS, H, threads=threads) as (sx, hx):
            tid = T.get_thread_binding(0)
            token_v = T.alloc_var("int32")
            tx = T.alloc_var("int32")
            active_slot_i = T.alloc_var("int32")

            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)
            dbeta_acc_v = T.alloc_var(accum)
            dg_acc_v = T.alloc_var(accum)
            dotq_v = T.alloc_var(accum)
            dotk_v = T.alloc_var(accum)

            token_v = -1
            for tok in T.serial(NT):
                if StateIndices[tok] == sx:
                    token_v = tok
            active_slot_i = T.if_then_else(token_v >= 0, 1, 0)
            tx = T.if_then_else(active_slot_i != 0, token_v, 0)

            dh = T.alloc_fragment((Dq, Dv), accum)
            dh_pre = T.alloc_fragment((Dq, Dv), accum)
            h_prev = T.alloc_fragment((Dq, Dv), accum)
            prod_2d = T.alloc_fragment((Dq, Dv), accum)

            q_raw_s = T.alloc_shared((Dq,), accum)
            k_raw_s = T.alloc_shared((Dq,), accum)
            q_s = T.alloc_shared((Dq,), accum)
            k_s = T.alloc_shared((Dq,), accum)
            v_s = T.alloc_shared((Dv,), accum)
            do_s = T.alloc_shared((Dv,), accum)
            kv_mem_s = T.alloc_shared((Dv,), accum)
            delta_s = T.alloc_shared((Dv,), accum)
            ddelta_s = T.alloc_shared((Dv,), accum)
            dkv_s = T.alloc_shared((Dv,), accum)
            dv_s = T.alloc_shared((Dv,), accum)
            dq_s = T.alloc_shared((Dq,), accum)
            dk1_s = T.alloc_shared((Dq,), accum)
            dk_s = T.alloc_shared((Dq,), accum)
            dg_rows_s = T.alloc_shared((Dq,), accum)

            kv_mem_f = T.alloc_fragment((Dv,), accum)
            dq_f = T.alloc_fragment((Dq,), accum)
            dk1_f = T.alloc_fragment((Dq,), accum)
            ddelta_f = T.alloc_fragment((Dv,), accum)
            dk2_f = T.alloc_fragment((Dq,), accum)
            dg_rows_f = T.alloc_fragment((Dq,), accum)

            for i, j in T.Parallel(Dq, Dv):
                dh[i, j] = dStateF[sx, hx, i, j]

            for i in T.Parallel(Dq):
                q_raw_s[i] = T.Cast(accum, Q[tx, hx, i])
                k_raw_s[i] = T.Cast(accum, K[tx, hx, i])
            for j in T.Parallel(Dv):
                v_s[j] = T.Cast(accum, V[tx, hx, j])
                do_s[j] = T.Cast(accum, dO[tx, hx, j])
            T.sync_threads()

            if use_qk_l2norm:
                q_norm_v = 0.0
                k_norm_v = 0.0
                for i in T.serial(Dq):
                    q_norm_v = q_norm_v + q_raw_s[i] * q_raw_s[i]
                    k_norm_v = k_norm_v + k_raw_s[i] * k_raw_s[i]
                inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                for i in T.Parallel(Dq):
                    q_s[i] = q_raw_s[i] * inv_q_v
                    k_s[i] = k_raw_s[i] * inv_k_v
            else:
                inv_q_v = 1.0
                inv_k_v = 1.0
                for i in T.Parallel(Dq):
                    q_s[i] = q_raw_s[i]
                    k_s[i] = k_raw_s[i]
            T.sync_threads()

            beta_v = Beta[tx, hx]
            if use_decay:
                g_exp_v = T.exp(Decay[tx, hx])
            else:
                g_exp_v = 1.0

            for i, j in T.Parallel(Dq, Dv):
                h_prev[i, j] = HScan[tx, 0, hx, i, j]
                prod_2d[i, j] = h_prev[i, j] * g_exp_v * k_s[i]
            T.reduce_sum(prod_2d, kv_mem_f, dim=0, clear=True)
            for j in T.Parallel(Dv):
                kv_mem_s[j] = kv_mem_f[j]
            T.sync_threads()

            for j in T.Parallel(Dv):
                delta_s[j] = beta_v * (v_s[j] - kv_mem_s[j])
            T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                prod_2d[i, j] = HScan[tx, 1, hx, i, j] * do_s[j]
            T.reduce_sum(prod_2d, dq_f, dim=1, clear=True)
            for i in T.Parallel(Dq):
                dq_s[i] = dq_f[i] * scale

            for i, j in T.Parallel(Dq, Dv):
                dh_pre[i, j] = dh[i, j] + q_s[i] * scale * do_s[j]
                prod_2d[i, j] = dh_pre[i, j] * delta_s[j]
            T.reduce_sum(prod_2d, dk1_f, dim=1, clear=True)
            for i in T.Parallel(Dq):
                dk1_s[i] = dk1_f[i]

            for i, j in T.Parallel(Dq, Dv):
                prod_2d[i, j] = dh_pre[i, j] * k_s[i]
            T.reduce_sum(prod_2d, ddelta_f, dim=0, clear=True)
            for j in T.Parallel(Dv):
                ddelta_s[j] = ddelta_f[j]
            T.sync_threads()

            for j in T.Parallel(Dv):
                dv_s[j] = ddelta_s[j] * beta_v
                dkv_s[j] = -ddelta_s[j] * beta_v
            dbeta_acc_v = 0.0
            for j in T.serial(Dv):
                dbeta_acc_v = dbeta_acc_v + ddelta_s[j] * (v_s[j] - kv_mem_s[j])
            T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                dh_pre[i, j] = dh_pre[i, j] + dkv_s[j] * k_s[i]
                prod_2d[i, j] = dkv_s[j] * h_prev[i, j] * g_exp_v
            T.reduce_sum(prod_2d, dk2_f, dim=1, clear=True)
            for i in T.Parallel(Dq):
                dk_s[i] = dk1_s[i] + dk2_f[i]
            T.sync_threads()

            dg_acc_v = 0.0
            if use_decay:
                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = dh_pre[i, j] * h_prev[i, j]
                T.reduce_sum(prod_2d, dg_rows_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dg_rows_s[i] = dg_rows_f[i]
                T.sync_threads()
                for i in T.serial(Dq):
                    dg_acc_v = dg_acc_v + dg_rows_s[i]

            if use_qk_l2norm:
                dotq_v = 0.0
                dotk_v = 0.0
                for i in T.serial(Dq):
                    dotq_v = dotq_v + dq_s[i] * q_s[i]
                    dotk_v = dotk_v + dk_s[i] * k_s[i]
                for i in T.Parallel(Dq):
                    if active_slot_i != 0:
                        dQ[tx, hx, i] = T.Cast(ts, inv_q_v * (dq_s[i] - q_s[i] * dotq_v))
                        dK[tx, hx, i] = T.Cast(ts, inv_k_v * (dk_s[i] - k_s[i] * dotk_v))
            else:
                for i in T.Parallel(Dq):
                    if active_slot_i != 0:
                        dQ[tx, hx, i] = T.Cast(ts, dq_s[i])
                        dK[tx, hx, i] = T.Cast(ts, dk_s[i])

            for j in T.Parallel(Dv):
                if active_slot_i != 0:
                    dV[tx, hx, j] = T.Cast(ts, dv_s[j])
            if (active_slot_i != 0) & (tid == 0):
                dBeta[tx, hx] = dbeta_acc_v
                if use_decay:
                    dDecay[tx, hx] = dg_acc_v * g_exp_v
                else:
                    dDecay[tx, hx] = 0.0

            for i, j in T.Parallel(Dq, Dv):
                dState0[sx, hx, i, j] = T.if_then_else(active_slot_i != 0, dh_pre[i, j] * g_exp_v, dh[i, j])

    return rgdr_step_bwd


def make_ragged_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_slots: int,
    num_requests: int,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Build the general ragged GDR forward ``@T.prim_func`` (prefill + decode mix).

    Grid: ``T.Kernel(num_requests, num_heads)``. Each CTA:

    1. Checks whether request ``rx`` has tokens (``tok_start < tok_end``); empty
       rows ignore ``StateIndices[rx]`` and leave the state pool untouched.
    2. Walks all ``num_tokens`` positions via ``T.serial(NT)``; applies the
       GDR step only when ``t in [QueryStartLoc[rx], QueryStartLoc[rx+1])``.
    3. Writes the accumulated output to ``O``, the updated state to
       ``StateF[slot, hx]`` (only when non-empty), and per-position snapshots
       to ``HScan``.

    Args:
        num_tokens: Total tokens ``NT`` across all requests.
        num_heads: ``H``.
        qk_head_dim: ``Dq``.
        v_head_dim: ``Dv``.
        num_slots: State pool size ``NS``.
        num_requests: Number of requests ``NR``.
        use_decay: Whether to apply ``exp(Decay)`` per token.
        use_qk_l2norm: Whether to L2-normalise Q and K before the inner product.
        dtype: Compute dtype.
        threads: Threads per CUDA CTA (default 128).

    Returns:
        A TileLang ``@T.prim_func`` (``rgdr_ragged``).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    NT, H, Dq, Dv = num_tokens, num_heads, qk_head_dim, v_head_dim
    NS, NR = num_slots, num_requests
    HS = NT + 1 + (NT % 2)
    scale = 1.0 / math.sqrt(Dq)

    @T.prim_func
    def rgdr_ragged(
        Q: T.Tensor((NT, H, Dq), ts),
        K: T.Tensor((NT, H, Dq), ts),
        V: T.Tensor((NT, H, Dv), ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H), accum),
        State0: T.Tensor((NS, H, Dq, Dv), accum),
        QueryStartLoc: T.Tensor((NR + 1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        Out: T.Tensor((NT, H, Dv), ts),
        StateF: T.Tensor((NS, H, Dq, Dv), accum),
        HScan: T.Tensor((NR, HS, H, Dq, Dv), accum),
    ):
        with T.Kernel(NR, H, threads=threads) as (rx, hx):
            slot_v = T.alloc_var("int32")
            tok_start = T.alloc_var("int32")
            tok_end = T.alloc_var("int32")
            has_tokens_i = T.alloc_var("int32")
            local_pos = T.alloc_var("int32")

            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)
            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            qk_v = T.alloc_var(accum)

            tok_start = QueryStartLoc[rx]
            tok_end = QueryStartLoc[rx + 1]
            has_tokens_i = T.if_then_else(tok_start < tok_end, 1, 0)
            slot_v = T.if_then_else(has_tokens_i != 0, StateIndices[rx], 0)
            local_pos = 0

            state = T.alloc_fragment((Dq, Dv), accum)
            prod_2d = T.alloc_fragment((Dq, Dv), accum)

            q_raw_s = T.alloc_shared((Dq,), accum)
            k_raw_s = T.alloc_shared((Dq,), accum)
            q_s = T.alloc_shared((Dq,), accum)
            k_s = T.alloc_shared((Dq,), accum)
            v_s = T.alloc_shared((Dv,), accum)
            k_state_s = T.alloc_shared((Dv,), accum)
            v_new_s = T.alloc_shared((Dv,), accum)
            q_state_s = T.alloc_shared((Dv,), accum)

            k_state_f = T.alloc_fragment((Dv,), accum)
            q_state_f = T.alloc_fragment((Dv,), accum)

            for i, j in T.Parallel(Dq, Dv):
                state[i, j] = T.if_then_else(has_tokens_i != 0, State0[slot_v, hx, i, j], 0.0)
                if has_tokens_i != 0:
                    HScan[rx, 0, hx, i, j] = state[i, j]

            for t in T.serial(NT):
                active = (t >= tok_start) & (t < tok_end)

                for i in T.Parallel(Dq):
                    q_raw_s[i] = T.Cast(accum, Q[t, hx, i])
                    k_raw_s[i] = T.Cast(accum, K[t, hx, i])
                for j in T.Parallel(Dv):
                    v_s[j] = T.Cast(accum, V[t, hx, j])
                T.sync_threads()

                beta_v = Beta[t, hx]
                if use_decay:
                    g_exp_v = T.exp(Decay[t, hx])
                else:
                    g_exp_v = 1.0

                if use_qk_l2norm:
                    q_norm_v = 0.0
                    k_norm_v = 0.0
                    for i in T.serial(Dq):
                        q_norm_v = q_norm_v + q_raw_s[i] * q_raw_s[i]
                        k_norm_v = k_norm_v + k_raw_s[i] * k_raw_s[i]
                    inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                    inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i] * inv_q_v * scale
                        k_s[i] = k_raw_s[i] * inv_k_v
                else:
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i] * scale
                        k_s[i] = k_raw_s[i]
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = k_s[i] * state[i, j]
                T.reduce_sum(prod_2d, k_state_f, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    k_state_s[j] = k_state_f[j]
                T.sync_threads()

                for j in T.Parallel(Dv):
                    v_new_s[j] = beta_v * (v_s[j] - g_exp_v * k_state_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = q_s[i] * state[i, j]
                T.reduce_sum(prod_2d, q_state_f, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    q_state_s[j] = q_state_f[j]
                T.sync_threads()

                qk_v = 0.0
                for i in T.serial(Dq):
                    qk_v = qk_v + q_s[i] * k_s[i]

                for j in T.Parallel(Dv):
                    out_val = g_exp_v * q_state_s[j] + qk_v * v_new_s[j]
                    if active:
                        Out[t, hx, j] = T.Cast(ts, out_val)

                for i, j in T.Parallel(Dq, Dv):
                    new_s = state[i, j] * g_exp_v + k_s[i] * v_new_s[j]
                    state[i, j] = T.if_then_else(active, new_s, state[i, j])
                    if active:
                        HScan[rx, local_pos + 1, hx, i, j] = state[i, j]

                if active:
                    local_pos = local_pos + 1
                T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                if has_tokens_i != 0:
                    StateF[slot_v, hx, i, j] = state[i, j]

    return rgdr_ragged


def make_ragged_bwd_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_slots: int,
    num_requests: int,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Build the request-indexed reverse-time adjoint for the ragged GDR scan.

    Note: ``_impl.py`` uses :func:`make_ragged_bwd_simple_prim_func` (slot-indexed)
    as the active backward kernel so unused state slots pass through their
    cotangent without needing a separate zero-init pass. This request-indexed
    variant is kept hardened with ``T.alloc_shared`` 1D vectors and unconditional
    ``T.Parallel`` + ``T.reduce_sum`` reductions for reference and testing.

    Args:
        num_tokens: ``NT``.
        num_heads: ``H``.
        qk_head_dim: ``Dq``.
        v_head_dim: ``Dv``.
        num_slots: ``NS``.
        num_requests: ``NR``.
        use_decay: Whether to differentiate through the decay gate.
        use_qk_l2norm: Whether Q/K were L2-normalised in the forward pass.
        dtype: Compute dtype.
        threads: Threads per CUDA CTA (default 128).

    Returns:
        A TileLang ``@T.prim_func`` (``rgdr_bwd``).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    NT, H, Dq, Dv = num_tokens, num_heads, qk_head_dim, v_head_dim
    NS, NR = num_slots, num_requests
    HS = NT + 1 + (NT % 2)
    scale = 1.0 / math.sqrt(Dq)

    @T.prim_func
    def rgdr_bwd(
        Q: T.Tensor((NT, H, Dq), ts),
        K: T.Tensor((NT, H, Dq), ts),
        V: T.Tensor((NT, H, Dv), ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H), accum),
        HScan: T.Tensor((NR, HS, H, Dq, Dv), accum),
        QueryStartLoc: T.Tensor((NR + 1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        dO: T.Tensor((NT, H, Dv), ts),
        dStateF: T.Tensor((NS, H, Dq, Dv), accum),
        dQ: T.Tensor((NT, H, Dq), ts),
        dK: T.Tensor((NT, H, Dq), ts),
        dV: T.Tensor((NT, H, Dv), ts),
        dBeta: T.Tensor((NT, H), accum),
        dDecay: T.Tensor((NT, H), accum),
        dState0: T.Tensor((NS, H, Dq, Dv), accum),
    ):
        with T.Kernel(NR, H, threads=threads) as (rx, hx):
            tid = T.get_thread_binding(0)
            slot_v = T.alloc_var("int32")
            tok_start = T.alloc_var("int32")
            tok_end = T.alloc_var("int32")
            has_tokens_i = T.alloc_var("int32")
            seq_len = T.alloc_var("int32")

            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)
            dbeta_acc_v = T.alloc_var(accum)
            dg_acc_v = T.alloc_var(accum)
            dotq_v = T.alloc_var(accum)
            dotk_v = T.alloc_var(accum)

            tok_start = QueryStartLoc[rx]
            tok_end = QueryStartLoc[rx + 1]
            has_tokens_i = T.if_then_else(tok_start < tok_end, 1, 0)
            slot_v = T.if_then_else(has_tokens_i != 0, StateIndices[rx], 0)
            seq_len = T.if_then_else(has_tokens_i != 0, tok_end - tok_start, 0)

            dh = T.alloc_fragment((Dq, Dv), accum)
            dh_pre = T.alloc_fragment((Dq, Dv), accum)
            h_prev = T.alloc_fragment((Dq, Dv), accum)
            prod_2d = T.alloc_fragment((Dq, Dv), accum)

            q_raw_s = T.alloc_shared((Dq,), accum)
            k_raw_s = T.alloc_shared((Dq,), accum)
            q_s = T.alloc_shared((Dq,), accum)
            k_s = T.alloc_shared((Dq,), accum)
            v_s = T.alloc_shared((Dv,), accum)
            do_s = T.alloc_shared((Dv,), accum)
            kv_mem_s = T.alloc_shared((Dv,), accum)
            delta_s = T.alloc_shared((Dv,), accum)
            ddelta_s = T.alloc_shared((Dv,), accum)
            dkv_s = T.alloc_shared((Dv,), accum)
            dv_s = T.alloc_shared((Dv,), accum)
            dq_s = T.alloc_shared((Dq,), accum)
            dk1_s = T.alloc_shared((Dq,), accum)
            dk_s = T.alloc_shared((Dq,), accum)
            dg_rows_s = T.alloc_shared((Dq,), accum)

            kv_mem_f = T.alloc_fragment((Dv,), accum)
            dq_f = T.alloc_fragment((Dq,), accum)
            dk1_f = T.alloc_fragment((Dq,), accum)
            ddelta_f = T.alloc_fragment((Dv,), accum)
            dk2_f = T.alloc_fragment((Dq,), accum)
            dg_rows_f = T.alloc_fragment((Dq,), accum)

            for i, j in T.Parallel(Dq, Dv):
                dh[i, j] = T.if_then_else(has_tokens_i != 0, dStateF[slot_v, hx, i, j], 0.0)

            for local_iter in T.serial(NT):
                active = (has_tokens_i != 0) & (local_iter < seq_len)
                local_pos = seq_len - 1 - local_iter
                t = T.if_then_else(active, tok_start + local_pos, 0)
                scan_pos = T.if_then_else(active, local_pos + 1, 1)

                for i in T.Parallel(Dq):
                    q_raw_s[i] = T.Cast(accum, Q[t, hx, i])
                    k_raw_s[i] = T.Cast(accum, K[t, hx, i])
                for j in T.Parallel(Dv):
                    v_s[j] = T.Cast(accum, V[t, hx, j])
                    do_s[j] = T.Cast(accum, dO[t, hx, j])
                T.sync_threads()

                if use_qk_l2norm:
                    q_norm_v = 0.0
                    k_norm_v = 0.0
                    for i in T.serial(Dq):
                        q_norm_v = q_norm_v + q_raw_s[i] * q_raw_s[i]
                        k_norm_v = k_norm_v + k_raw_s[i] * k_raw_s[i]
                    inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                    inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i] * inv_q_v
                        k_s[i] = k_raw_s[i] * inv_k_v
                else:
                    inv_q_v = 1.0
                    inv_k_v = 1.0
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i]
                        k_s[i] = k_raw_s[i]
                T.sync_threads()

                beta_v = Beta[t, hx]
                if use_decay:
                    g_exp_v = T.exp(Decay[t, hx])
                else:
                    g_exp_v = 1.0

                for i, j in T.Parallel(Dq, Dv):
                    h_prev[i, j] = HScan[rx, scan_pos - 1, hx, i, j]
                    prod_2d[i, j] = h_prev[i, j] * g_exp_v * k_s[i]
                T.reduce_sum(prod_2d, kv_mem_f, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    kv_mem_s[j] = kv_mem_f[j]
                T.sync_threads()

                for j in T.Parallel(Dv):
                    delta_s[j] = beta_v * (v_s[j] - kv_mem_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = HScan[rx, scan_pos, hx, i, j] * do_s[j]
                T.reduce_sum(prod_2d, dq_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dq_s[i] = dq_f[i] * scale

                for i, j in T.Parallel(Dq, Dv):
                    dh_pre[i, j] = dh[i, j] + q_s[i] * scale * do_s[j]
                    prod_2d[i, j] = dh_pre[i, j] * delta_s[j]
                T.reduce_sum(prod_2d, dk1_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dk1_s[i] = dk1_f[i]

                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = dh_pre[i, j] * k_s[i]
                T.reduce_sum(prod_2d, ddelta_f, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    ddelta_s[j] = ddelta_f[j]
                T.sync_threads()

                for j in T.Parallel(Dv):
                    dv_s[j] = ddelta_s[j] * beta_v
                    dkv_s[j] = -ddelta_s[j] * beta_v
                dbeta_acc_v = 0.0
                for j in T.serial(Dv):
                    dbeta_acc_v = dbeta_acc_v + ddelta_s[j] * (v_s[j] - kv_mem_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    dh_pre[i, j] = dh_pre[i, j] + dkv_s[j] * k_s[i]
                    prod_2d[i, j] = dkv_s[j] * h_prev[i, j] * g_exp_v
                T.reduce_sum(prod_2d, dk2_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dk_s[i] = dk1_s[i] + dk2_f[i]
                T.sync_threads()

                dg_acc_v = 0.0
                if use_decay:
                    for i, j in T.Parallel(Dq, Dv):
                        prod_2d[i, j] = dh_pre[i, j] * h_prev[i, j]
                    T.reduce_sum(prod_2d, dg_rows_f, dim=1, clear=True)
                    for i in T.Parallel(Dq):
                        dg_rows_s[i] = dg_rows_f[i]
                    T.sync_threads()
                    for i in T.serial(Dq):
                        dg_acc_v = dg_acc_v + dg_rows_s[i]

                if use_qk_l2norm:
                    dotq_v = 0.0
                    dotk_v = 0.0
                    for i in T.serial(Dq):
                        dotq_v = dotq_v + dq_s[i] * q_s[i]
                        dotk_v = dotk_v + dk_s[i] * k_s[i]
                    for i in T.Parallel(Dq):
                        if active:
                            dQ[t, hx, i] = T.Cast(ts, inv_q_v * (dq_s[i] - q_s[i] * dotq_v))
                            dK[t, hx, i] = T.Cast(ts, inv_k_v * (dk_s[i] - k_s[i] * dotk_v))
                else:
                    for i in T.Parallel(Dq):
                        if active:
                            dQ[t, hx, i] = T.Cast(ts, dq_s[i])
                            dK[t, hx, i] = T.Cast(ts, dk_s[i])

                for j in T.Parallel(Dv):
                    if active:
                        dV[t, hx, j] = T.Cast(ts, dv_s[j])
                if active & (tid == 0):
                    dBeta[t, hx] = dbeta_acc_v
                    if use_decay:
                        dDecay[t, hx] = dg_acc_v * g_exp_v
                    else:
                        dDecay[t, hx] = 0.0

                for i, j in T.Parallel(Dq, Dv):
                    dh[i, j] = T.if_then_else(active, dh_pre[i, j] * g_exp_v, dh[i, j])
                T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                if has_tokens_i != 0:
                    dState0[slot_v, hx, i, j] = dh[i, j]

    return rgdr_bwd


def make_ragged_bwd_simple_prim_func(
    *,
    num_tokens: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_slots: int,
    num_requests: int,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Build the slot-indexed reverse-time adjoint for ragged GDR.

    This is the **active** backward kernel used by ``_impl.py``. Each CTA owns
    one state slot ``(sx, hx)``:

    1. Scans ``StateIndices`` and ``QueryStartLoc`` to find the unique non-empty
       request owning slot ``sx`` (empty rows are ignored even if they alias a
       live slot).
    2. Iterates ``NT`` reverse steps unconditionally using ``T.alloc_shared``
       for all 1D vectors and unconditional ``T.Parallel`` + ``T.reduce_sum``
       reductions, predicating only output stores and ``dh`` updates by
       ``active``.
    3. For an unused slot the state is an identity map, so ``dStateF[sx]``
       passes through to ``dState0[sx]`` unchanged.

    Args:
        num_tokens: ``NT``.
        num_heads: ``H``.
        qk_head_dim: ``Dq``.
        v_head_dim: ``Dv``.
        num_slots: ``NS``.
        num_requests: ``NR``.
        use_decay: Whether to differentiate through the decay gate.
        use_qk_l2norm: Whether Q/K were L2-normalised in the forward pass.
        dtype: Compute dtype.
        threads: Threads per CUDA CTA (default 128).

    Returns:
        A TileLang ``@T.prim_func`` (``rgdr_bwd_simple``).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    NT, H, Dq, Dv = num_tokens, num_heads, qk_head_dim, v_head_dim
    NS, NR = num_slots, num_requests
    HS = NT + 1 + (NT % 2)
    scale = 1.0 / math.sqrt(Dq)

    @T.prim_func
    def rgdr_bwd_simple(
        Q: T.Tensor((NT, H, Dq), ts),
        K: T.Tensor((NT, H, Dq), ts),
        V: T.Tensor((NT, H, Dv), ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H), accum),
        HScan: T.Tensor((NR, HS, H, Dq, Dv), accum),
        QueryStartLoc: T.Tensor((NR + 1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        dO: T.Tensor((NT, H, Dv), ts),
        dStateF: T.Tensor((NS, H, Dq, Dv), accum),
        dQ: T.Tensor((NT, H, Dq), ts),
        dK: T.Tensor((NT, H, Dq), ts),
        dV: T.Tensor((NT, H, Dv), ts),
        dBeta: T.Tensor((NT, H), accum),
        dDecay: T.Tensor((NT, H), accum),
        dState0: T.Tensor((NS, H, Dq, Dv), accum),
    ):
        with T.Kernel(NS, H, threads=threads) as (sx, hx):
            tid = T.get_thread_binding(0)
            req_v = T.alloc_var("int32")
            active_req_i = T.alloc_var("int32")
            rx = T.alloc_var("int32")
            tok_start = T.alloc_var("int32")
            tok_end = T.alloc_var("int32")
            seq_len = T.alloc_var("int32")

            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)
            dbeta_acc_v = T.alloc_var(accum)
            dg_acc_v = T.alloc_var(accum)
            dotq_v = T.alloc_var(accum)
            dotk_v = T.alloc_var(accum)

            req_v = -1
            for req in T.serial(NR):
                if (StateIndices[req] == sx) & (QueryStartLoc[req] < QueryStartLoc[req + 1]):
                    req_v = req
            active_req_i = T.if_then_else(req_v >= 0, 1, 0)
            rx = T.if_then_else(active_req_i != 0, req_v, 0)
            tok_start = T.if_then_else(active_req_i != 0, QueryStartLoc[rx], 0)
            tok_end = T.if_then_else(active_req_i != 0, QueryStartLoc[rx + 1], 0)
            seq_len = T.if_then_else(active_req_i != 0, tok_end - tok_start, 0)

            dh = T.alloc_fragment((Dq, Dv), accum)
            dh_pre = T.alloc_fragment((Dq, Dv), accum)
            h_prev = T.alloc_fragment((Dq, Dv), accum)
            prod_2d = T.alloc_fragment((Dq, Dv), accum)

            q_raw_s = T.alloc_shared((Dq,), accum)
            k_raw_s = T.alloc_shared((Dq,), accum)
            q_s = T.alloc_shared((Dq,), accum)
            k_s = T.alloc_shared((Dq,), accum)
            v_s = T.alloc_shared((Dv,), accum)
            do_s = T.alloc_shared((Dv,), accum)
            kv_mem_s = T.alloc_shared((Dv,), accum)
            delta_s = T.alloc_shared((Dv,), accum)
            ddelta_s = T.alloc_shared((Dv,), accum)
            dkv_s = T.alloc_shared((Dv,), accum)
            dv_s = T.alloc_shared((Dv,), accum)
            dq_s = T.alloc_shared((Dq,), accum)
            dk1_s = T.alloc_shared((Dq,), accum)
            dk_s = T.alloc_shared((Dq,), accum)
            dg_rows_s = T.alloc_shared((Dq,), accum)

            kv_mem_f = T.alloc_fragment((Dv,), accum)
            dq_f = T.alloc_fragment((Dq,), accum)
            dk1_f = T.alloc_fragment((Dq,), accum)
            ddelta_f = T.alloc_fragment((Dv,), accum)
            dk2_f = T.alloc_fragment((Dq,), accum)
            dg_rows_f = T.alloc_fragment((Dq,), accum)

            for i, j in T.Parallel(Dq, Dv):
                dh[i, j] = dStateF[sx, hx, i, j]

            for local_iter in T.serial(NT):
                active = (active_req_i != 0) & (local_iter < seq_len)
                local_pos = seq_len - 1 - local_iter
                t = T.if_then_else(active, tok_start + local_pos, 0)
                scan_pos = T.if_then_else(active, local_pos + 1, 1)

                for i in T.Parallel(Dq):
                    q_raw_s[i] = T.Cast(accum, Q[t, hx, i])
                    k_raw_s[i] = T.Cast(accum, K[t, hx, i])
                for j in T.Parallel(Dv):
                    v_s[j] = T.Cast(accum, V[t, hx, j])
                    do_s[j] = T.Cast(accum, dO[t, hx, j])
                T.sync_threads()

                if use_qk_l2norm:
                    q_norm_v = 0.0
                    k_norm_v = 0.0
                    for i in T.serial(Dq):
                        q_norm_v = q_norm_v + q_raw_s[i] * q_raw_s[i]
                        k_norm_v = k_norm_v + k_raw_s[i] * k_raw_s[i]
                    inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                    inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i] * inv_q_v
                        k_s[i] = k_raw_s[i] * inv_k_v
                else:
                    inv_q_v = 1.0
                    inv_k_v = 1.0
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i]
                        k_s[i] = k_raw_s[i]
                T.sync_threads()

                beta_v = Beta[t, hx]
                if use_decay:
                    g_exp_v = T.exp(Decay[t, hx])
                else:
                    g_exp_v = 1.0

                for i, j in T.Parallel(Dq, Dv):
                    h_prev[i, j] = HScan[rx, scan_pos - 1, hx, i, j]
                    prod_2d[i, j] = h_prev[i, j] * g_exp_v * k_s[i]
                T.reduce_sum(prod_2d, kv_mem_f, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    kv_mem_s[j] = kv_mem_f[j]
                T.sync_threads()

                for j in T.Parallel(Dv):
                    delta_s[j] = beta_v * (v_s[j] - kv_mem_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = HScan[rx, scan_pos, hx, i, j] * do_s[j]
                T.reduce_sum(prod_2d, dq_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dq_s[i] = dq_f[i] * scale

                for i, j in T.Parallel(Dq, Dv):
                    dh_pre[i, j] = dh[i, j] + q_s[i] * scale * do_s[j]
                    prod_2d[i, j] = dh_pre[i, j] * delta_s[j]
                T.reduce_sum(prod_2d, dk1_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dk1_s[i] = dk1_f[i]

                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = dh_pre[i, j] * k_s[i]
                T.reduce_sum(prod_2d, ddelta_f, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    ddelta_s[j] = ddelta_f[j]
                T.sync_threads()

                for j in T.Parallel(Dv):
                    dv_s[j] = ddelta_s[j] * beta_v
                    dkv_s[j] = -ddelta_s[j] * beta_v
                dbeta_acc_v = 0.0
                for j in T.serial(Dv):
                    dbeta_acc_v = dbeta_acc_v + ddelta_s[j] * (v_s[j] - kv_mem_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    dh_pre[i, j] = dh_pre[i, j] + dkv_s[j] * k_s[i]
                    prod_2d[i, j] = dkv_s[j] * h_prev[i, j] * g_exp_v
                T.reduce_sum(prod_2d, dk2_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dk_s[i] = dk1_s[i] + dk2_f[i]
                T.sync_threads()

                dg_acc_v = 0.0
                if use_decay:
                    for i, j in T.Parallel(Dq, Dv):
                        prod_2d[i, j] = dh_pre[i, j] * h_prev[i, j]
                    T.reduce_sum(prod_2d, dg_rows_f, dim=1, clear=True)
                    for i in T.Parallel(Dq):
                        dg_rows_s[i] = dg_rows_f[i]
                    T.sync_threads()
                    for i in T.serial(Dq):
                        dg_acc_v = dg_acc_v + dg_rows_s[i]

                if use_qk_l2norm:
                    dotq_v = 0.0
                    dotk_v = 0.0
                    for i in T.serial(Dq):
                        dotq_v = dotq_v + dq_s[i] * q_s[i]
                        dotk_v = dotk_v + dk_s[i] * k_s[i]
                    for i in T.Parallel(Dq):
                        if active:
                            dQ[t, hx, i] = T.Cast(ts, inv_q_v * (dq_s[i] - q_s[i] * dotq_v))
                            dK[t, hx, i] = T.Cast(ts, inv_k_v * (dk_s[i] - k_s[i] * dotk_v))
                else:
                    for i in T.Parallel(Dq):
                        if active:
                            dQ[t, hx, i] = T.Cast(ts, dq_s[i])
                            dK[t, hx, i] = T.Cast(ts, dk_s[i])

                for j in T.Parallel(Dv):
                    if active:
                        dV[t, hx, j] = T.Cast(ts, dv_s[j])
                if active & (tid == 0):
                    dBeta[t, hx] = dbeta_acc_v
                    if use_decay:
                        dDecay[t, hx] = dg_acc_v * g_exp_v
                    else:
                        dDecay[t, hx] = 0.0

                for i, j in T.Parallel(Dq, Dv):
                    dh[i, j] = T.if_then_else(active, dh_pre[i, j] * g_exp_v, dh[i, j])
                T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                dState0[sx, hx, i, j] = dh[i, j]

    return rgdr_bwd_simple


# ==============================================================================
# INFERENCE FAST PATH: DV-TILED DIRECT DECODE + CHUNKED WY TENSOR-CORE PREFILL
# ==============================================================================


def make_ragged_short_direct_prim_func(
    *,
    num_tokens: int = 0,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_slots: int = 0,
    num_requests: int = 0,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    max_qlen_exclusive: int = 0,
    swap_grid: bool | None = None,
    l2norm_in_input_dtype: bool = False,
):
    """Build ``Dv``-tiled direct per-request GDR recurrence (zero ``HScan``).

    Uses ``tilelang_dynamic`` on ``(NT, NS, NR, NR_P1)`` so a single compiled
    cubin serves all eSurge ``(num_tokens, num_requests, num_slots)`` buckets.

    Grid: ``T.Kernel(Dv // BV, NR, H)`` (swapped to ``(NR, Dv // BV, H)`` when
    ``num_requests > 65535``) where ``BV = 16`` for ``Dv >= 64`` divisible by
    16 (saturating all 148 B300 SMs at ``B = 1`` with 128-bit ``T.copy`` state
    streaming), else ``Dv``.

    * When ``max_qlen_exclusive > 0`` (hybrid mode, e.g. ``16``), processes only
      short/decode requests with ``1 <= q_len < max_qlen_exclusive`` in
      ``O(q_len)`` steps per CTA (1 step for decode!) and skips long prefill
      requests (handled by the WY Tensor-Core stages) with 0 iterations.
    * When ``max_qlen_exclusive <= 0`` (standalone mode), processes all active
      requests with ``q_len >= 1``.
    * Empty rows (``q_len == 0``) skip with 0 iterations. Invalid/padding slots
      (``StateIndices[r] < 0`` or ``>= num_slots``) start from zero state and
      skip ``StateF`` writeback.
    * Unowned leading/trailing padding tokens (outside ``[QSL[0], QSL[NR])``)
      are cooperatively zeroed in ``Out`` with zero overhead when unpadded.

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 1}``):
        Inputs (0..7): ``(Q, K, V, Beta, Decay, State0, QueryStartLoc, StateIndices)``
        Outputs (0..1): ``(Out, StateF)``
    """
    _ = num_tokens, num_slots
    ts = _dtype_str(dtype)
    accum = "float32"
    H, Dq, Dv = int(num_heads), int(qk_head_dim), int(v_head_dim)
    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")
    if Dv >= 64 and (Dv % 16 == 0):
        BV = 16
    elif Dv >= 64 and (Dv % 32 == 0):
        BV = 32
    else:
        BV = Dv
    NUM_VB = Dv // BV
    area = Dq * BV
    if area <= 64:
        threads = 32
    elif area >= 8192:
        threads = 512
    elif area > 4096:
        threads = 256
    else:
        threads = 128
    use_vec_state = (Dq >= 16) and (BV % 4 == 0) and ((Dq * BV) % (threads * 4) == 0)
    scale = 1.0 / math.sqrt(Dq)
    round_l2 = bool(l2norm_in_input_dtype) and (ts != "float32")
    l2_eps = _l2_eps_for_dtype(ts) if round_l2 else 1e-6
    eff_max_qlen = max(0, int(max_qlen_exclusive))
    handle_all = eff_max_qlen <= 0
    max_qlen_ex = eff_max_qlen
    use_swap_grid = (int(num_requests) > 65535) if swap_grid is None else bool(swap_grid)
    grid_x = NR if use_swap_grid else NUM_VB
    grid_y = NUM_VB if use_swap_grid else NR

    @T.prim_func
    def rgdr_short_direct(
        Q: T.Tensor((NT, H, Dq), ts),
        K: T.Tensor((NT, H, Dq), ts),
        V: T.Tensor((NT, H, Dv), ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H), accum),
        State0: T.Tensor((NS, H, Dq, Dv), accum),
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        Out: T.Tensor((NT, H, Dv), ts),
        StateF: T.Tensor((NS, H, Dq, Dv), accum),
    ):
        with T.Kernel(grid_x, grid_y, H, threads=threads) as (gx_k, gy_k, hx):
            if use_swap_grid:
                rx = gx_k
                vbx = gy_k
            else:
                vbx = gx_k
                rx = gy_k
            v_base = vbx * BV

            q0_v = T.alloc_var("int32")
            q_end_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            qlen_v = T.alloc_var("int32")
            run_req_v = T.alloc_var("int32")
            slot_raw_v = T.alloc_var("int32")
            slot_ok_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            head_iters_v = T.alloc_var("int32")
            tail_iters_v = T.alloc_var("int32")

            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)
            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            qk_v = T.alloc_var(accum)

            state = T.alloc_fragment((Dq, BV), accum)
            prod_2d = T.alloc_fragment((Dq, BV), accum)
            k_state_f = T.alloc_fragment((BV,), accum)
            q_state_f = T.alloc_fragment((BV,), accum)

            q_raw_s = T.alloc_shared((Dq,), accum)
            k_raw_s = T.alloc_shared((Dq,), accum)
            q_s = T.alloc_shared((Dq,), accum)
            k_s = T.alloc_shared((Dq,), accum)
            v_s = T.alloc_shared((BV,), accum)
            k_state_s = T.alloc_shared((BV,), accum)
            v_new_s = T.alloc_shared((BV,), accum)
            q_state_s = T.alloc_shared((BV,), accum)

            q0_v = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
            q_end_v = T.min(T.max(T.Cast("int32", QueryStartLoc[NR]), q0_v), NT)
            sr_v = T.min(T.max(T.Cast("int32", QueryStartLoc[rx]), q0_v), q_end_v)
            er_v = T.min(T.max(T.Cast("int32", QueryStartLoc[rx + 1]), sr_v), q_end_v)
            qlen_v = er_v - sr_v
            if handle_all:
                run_req_v = T.if_then_else(qlen_v > 0, 1, 0)
            else:
                run_req_v = T.if_then_else((qlen_v > 0) & (qlen_v < max_qlen_ex), 1, 0)
            slot_raw_v = T.Cast("int32", StateIndices[rx])
            slot_ok_v = T.if_then_else((slot_raw_v >= 0) & (slot_raw_v < NS), 1, 0)
            safe_slot_v = T.if_then_else(slot_ok_v != 0, slot_raw_v, 0)

            for _run in T.serial(run_req_v):
                if use_vec_state:
                    for i, j in T.Parallel(Dq, BV):
                        state[i, j] = 0.0
                    for _rd in T.serial(slot_ok_v):
                        T.copy(State0[safe_slot_v, hx, 0:Dq, v_base : v_base + BV], state)
                else:
                    for i, j in T.Parallel(Dq, BV):
                        state[i, j] = T.if_then_else(slot_ok_v != 0, State0[safe_slot_v, hx, i, v_base + j], 0.0)

                for step in T.serial(qlen_v):
                    t = sr_v + step
                    for i in T.Parallel(Dq):
                        q_raw_s[i] = T.Cast(accum, Q[t, hx, i])
                        k_raw_s[i] = T.Cast(accum, K[t, hx, i])
                    for j in T.Parallel(BV):
                        v_s[j] = T.Cast(accum, V[t, hx, v_base + j])
                    T.sync_threads()

                    beta_v = Beta[t, hx]
                    if use_decay:
                        g_exp_v = T.exp(T.min(Decay[t, hx], 20.0))
                    else:
                        g_exp_v = 1.0

                    if use_qk_l2norm:
                        q_norm_v = 0.0
                        k_norm_v = 0.0
                        if round_l2:
                            for i in T.serial(Dq):
                                q_norm_v = q_norm_v + T.Cast(accum, T.Cast(ts, q_raw_s[i] * q_raw_s[i]))
                                k_norm_v = k_norm_v + T.Cast(accum, T.Cast(ts, k_raw_s[i] * k_raw_s[i]))
                            q_den = T.Cast(accum, T.Cast(ts, T.Cast(accum, T.Cast(ts, q_norm_v)) + l2_eps))
                            k_den = T.Cast(accum, T.Cast(ts, T.Cast(accum, T.Cast(ts, k_norm_v)) + l2_eps))
                            inv_q_v = T.Cast(accum, T.Cast(ts, 1.0 / T.sqrt(q_den)))
                            inv_k_v = T.Cast(accum, T.Cast(ts, 1.0 / T.sqrt(k_den)))
                            for i in T.Parallel(Dq):
                                q_n = T.Cast(accum, T.Cast(ts, q_raw_s[i] * inv_q_v))
                                k_n = T.Cast(accum, T.Cast(ts, k_raw_s[i] * inv_k_v))
                                q_s[i] = q_n * scale
                                k_s[i] = k_n
                        else:
                            for i in T.serial(Dq):
                                q_norm_v = q_norm_v + q_raw_s[i] * q_raw_s[i]
                                k_norm_v = k_norm_v + k_raw_s[i] * k_raw_s[i]
                            inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                            inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                            for i in T.Parallel(Dq):
                                q_s[i] = q_raw_s[i] * inv_q_v * scale
                                k_s[i] = k_raw_s[i] * inv_k_v
                    else:
                        for i in T.Parallel(Dq):
                            q_s[i] = q_raw_s[i] * scale
                            k_s[i] = k_raw_s[i]
                    T.sync_threads()

                    for i, j in T.Parallel(Dq, BV):
                        prod_2d[i, j] = k_s[i] * state[i, j]
                    T.reduce_sum(prod_2d, k_state_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        k_state_s[j] = k_state_f[j]
                    T.sync_threads()

                    for j in T.Parallel(BV):
                        v_new_s[j] = beta_v * (v_s[j] - g_exp_v * k_state_s[j])
                    T.sync_threads()

                    for i, j in T.Parallel(Dq, BV):
                        prod_2d[i, j] = q_s[i] * state[i, j]
                    T.reduce_sum(prod_2d, q_state_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        q_state_s[j] = q_state_f[j]
                    T.sync_threads()

                    qk_v = 0.0
                    for i in T.serial(Dq):
                        qk_v = qk_v + q_s[i] * k_s[i]

                    for j in T.Parallel(BV):
                        Out[t, hx, v_base + j] = T.Cast(ts, g_exp_v * q_state_s[j] + qk_v * v_new_s[j])

                    for i, j in T.Parallel(Dq, BV):
                        state[i, j] = state[i, j] * g_exp_v + k_s[i] * v_new_s[j]
                    T.sync_threads()

                if use_vec_state:
                    for _wr in T.serial(slot_ok_v):
                        T.copy(state, StateF[safe_slot_v, hx, 0:Dq, v_base : v_base + BV])
                else:
                    for i, j in T.Parallel(Dq, BV):
                        if slot_ok_v != 0:
                            StateF[safe_slot_v, hx, i, v_base + j] = state[i, j]

            head_iters_v = T.if_then_else(q0_v > 0, (q0_v + NR - 1) // NR, 0)
            for p in T.serial(head_iters_v):
                tok = rx + p * NR
                for j in T.Parallel(BV):
                    if tok < q0_v:
                        Out[tok, hx, v_base + j] = T.Cast(ts, 0.0)

            tail_iters_v = T.if_then_else(q_end_v < NT, (NT - q_end_v + NR - 1) // NR, 0)
            for p in T.serial(tail_iters_v):
                tok = q_end_v + rx + p * NR
                for j in T.Parallel(BV):
                    if tok < NT:
                        Out[tok, hx, v_base + j] = T.Cast(ts, 0.0)

    return rgdr_short_direct


def make_ragged_build_chunks_prim_func(
    *,
    num_tokens: int = 0,
    num_slots: int = 0,
    num_requests: int = 0,
    block_t: int,
    max_chunks: int = 0,
    short_threshold: int = _SHORT_SEQ_THRESHOLD,
):
    """Build single-CTA metadata kernel partitioning ``q_len >= short_threshold`` requests into virtual chunks.

    Each virtual chunk belongs strictly to one request so Tensor-Core WY stages
    run with zero cross-request boundaries. Uses ``tilelang_dynamic`` on
    ``(NR, NR_P1, MC)`` and reads ``(NT, NS)`` from ``Bounds`` so one compiled
    cubin serves all eSurge buckets per ``(block_t, short_threshold)``.
    Allocates zero shared memory and issues zero barriers.

    Grid: ``T.Kernel(1, threads=32)``.

    Buffer contract (``out_idx=None``):
        Inputs (0..2): ``(QueryStartLoc [NR+1], StateIndices [NR], Bounds [2])``
        Outputs (0..1): ``(ChunkMeta [MC, 4], ReqChunkRange [NR, 3])``
    """
    _ = num_tokens, num_slots, num_requests, max_chunks
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")
    MC = tilelang_dynamic("MC", "int32")
    BT = int(block_t)
    SHORT_THRESH = int(short_threshold)

    @T.prim_func
    def rgdr_build_chunks(
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        Bounds: T.Tensor((2,), "int32"),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        ReqChunkRange: T.Tensor((NR, 3), "int32"),
    ):
        with T.Kernel(1, threads=32) as (_bx,):
            tid = T.get_thread_binding(0)
            nt_v = T.alloc_var("int32")
            ns_v = T.alloc_var("int32")
            q0_v = T.alloc_var("int32")
            qend_v = T.alloc_var("int32")
            vc_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            qlen_v = T.alloc_var("int32")
            nc_r_v = T.alloc_var("int32")
            slot_r_v = T.alloc_var("int32")
            slot_clean_v = T.alloc_var("int32")
            c_start_v = T.alloc_var("int32")
            c_len_v = T.alloc_var("int32")

            if tid == 0:
                nt_v = T.Cast("int32", Bounds[0])
                ns_v = T.Cast("int32", Bounds[1])
                q0_v = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), nt_v)
                qend_v = T.min(T.max(T.Cast("int32", QueryStartLoc[NR]), q0_v), nt_v)
                vc_v = 0
                for r in T.serial(NR):
                    sr_v = T.min(T.max(T.Cast("int32", QueryStartLoc[r]), q0_v), qend_v)
                    er_v = T.min(T.max(T.Cast("int32", QueryStartLoc[r + 1]), sr_v), qend_v)
                    qlen_v = er_v - sr_v
                    slot_r_v = T.Cast("int32", StateIndices[r])
                    slot_clean_v = T.if_then_else((slot_r_v >= 0) & (slot_r_v < ns_v), slot_r_v, -1)
                    ReqChunkRange[r, 0] = vc_v
                    ReqChunkRange[r, 1] = 0
                    ReqChunkRange[r, 2] = slot_clean_v
                    if qlen_v >= SHORT_THRESH:
                        nc_r_v = (qlen_v + BT - 1) // BT
                        ReqChunkRange[r, 1] = nc_r_v
                        for k in T.serial(nc_r_v):
                            if vc_v < MC:
                                c_start_v = sr_v + k * BT
                                c_len_v = T.min(BT, er_v - c_start_v)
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

    return rgdr_build_chunks


def make_ragged_chunk_wy_prep_prim_func(
    *,
    num_tokens: int = 0,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    max_chunks: int = 0,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
    l2norm_in_input_dtype: bool = False,
):
    """Stage 1: Ragged chunk WY preparation with 3-term split Tensor-Core ``T.gemm`` and exact FP32 ``(I + A)^{-1}``.

    Keeps all WY intermediates (``W``, ``U``, ``G_cs``, ``K_hat``, ``Q_hat``)
    in ``float32`` and evaluates ``A``, ``W``, and ``U`` via 3-term BF16 split
    Tensor-Core GEMMs (``hi @ hi + hi @ lo + lo @ hi``) so alternating-sign
    entries of ``T = (I + A)^{-1}`` retain FP32-grade precision.

    Uses ``tilelang_dynamic`` on ``(NT, MC)`` so one compiled cubin serves all
    eSurge token/chunk buckets per static ``(H, Dq, Dv, BT, flags, dtype)``.

    Grid: ``T.Kernel(MC, H)``. Inactive virtual chunks (``clen == 0``)
    exit in 0 iterations via CTA-uniform ``T.serial(has_chunk)``.

    Buffer contract (``out_idx=None``):
        Inputs (0..5): ``(Q, K, V, Beta [fp32], Decay [fp32], ChunkMeta)``
        Outputs (0..4): ``(W [fp32], U [fp32], G_cs [fp32], K_hat [fp32], Q_hat [fp32])``
    """
    _ = num_tokens, max_chunks
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    H, Dq, Dv = int(num_heads), int(qk_head_dim), int(v_head_dim)
    BT = int(block_t)
    NT = tilelang_dynamic("NT", "int32")
    MC = tilelang_dynamic("MC", "int32")
    scale = 1.0 / math.sqrt(Dq)
    round_l2 = bool(l2norm_in_input_dtype) and (ts != "float32")
    l2_eps = _l2_eps_for_dtype(ts) if round_l2 else 1e-6
    BK = 32
    BV = 32
    NB16 = BT // 16
    N32 = BT // 32

    @T.prim_func
    def rgdr_chunk_wy_prep(
        Q: T.Tensor((NT, H, Dq), ts),
        K: T.Tensor((NT, H, Dq), ts),
        V: T.Tensor((NT, H, Dv), ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H), accum),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        W: T.Tensor((MC, H, BT, Dq), accum),
        U: T.Tensor((MC, H, BT, Dv), accum),
        G_cs: T.Tensor((MC, H, BT), accum),
        K_hat: T.Tensor((MC, H, BT, Dq), accum),
        Q_hat: T.Tensor((MC, H, BT, Dq), accum),
    ):
        with T.Kernel(MC, H, threads=threads) as (vc, hx):
            t_start = T.alloc_var("int32")
            clen = T.alloc_var("int32")
            has_chunk = T.alloc_var("int32")

            # 1D shared vectors (never index 1D fragments inside 2D T.Parallel)
            beta_s = T.alloc_shared((BT,), accum)
            g_a_s = T.alloc_shared((BT,), accum)
            g_b_s = T.alloc_shared((BT,), accum)
            q_inv_s = T.alloc_shared((BT,), accum)
            k_inv_s = T.alloc_shared((BT,), accum)

            # 2D shared tiles for 3-term split Tensor-Core T.gemm and exact FP32 triangular inverse
            A_s = T.alloc_shared((BT, BT), accum)
            T_s = T.alloc_shared((BT, BT), accum)
            M_s = T.alloc_shared((32, 32), accum)
            T_hi_sh = T.alloc_shared((BT, BT), bf)
            T_lo_sh = T.alloc_shared((BT, BT), bf)
            L_hi_sh = T.alloc_shared((BT, BK), bf)
            L_lo_sh = T.alloc_shared((BT, BK), bf)
            R_hi_sh = T.alloc_shared((BT, BK), bf)
            R_lo_sh = T.alloc_shared((BT, BK), bf)

            A_frag = T.alloc_fragment((BT, BT), accum)
            W_frag = T.alloc_fragment((BT, BK), accum)
            U_frag = T.alloc_fragment((BT, BV), accum)
            row_acc = T.alloc_fragment((NB16, 16), accum)
            M1_f = T.alloc_fragment((N32 * 16, 16), accum)
            if BT == 64:
                M2_f = T.alloc_fragment((32, 32), accum)
            if use_qk_l2norm:
                sq_q_f = T.alloc_fragment((BT, BK), accum)
                sq_k_f = T.alloc_fragment((BT, BK), accum)
                q_norm_f = T.alloc_fragment((BT,), accum)
                k_norm_f = T.alloc_fragment((BT,), accum)
                q_sum_f = T.alloc_fragment((BT,), accum)
                k_sum_f = T.alloc_fragment((BT,), accum)

            t_start = ChunkMeta[vc, 0]
            clen = ChunkMeta[vc, 1]
            has_chunk = T.if_then_else(clen > 0, 1, 0)

            for _run in T.serial(has_chunk):
                # 1. Load FP32 beta & decay; compute chunk prefix sum G_cs via Hillis-Steele ping-pong.
                for i in T.Parallel(BT):
                    in_b = i < clen
                    t = T.min(t_start + i, NT - 1)
                    beta_s[i] = T.if_then_else(in_b, Beta[t, hx], 0.0)
                    if use_decay:
                        g_a_s[i] = T.if_then_else(in_b, Decay[t, hx], 0.0)
                    else:
                        g_a_s[i] = 0.0
                T.sync_threads()

                if use_decay:
                    for i in T.Parallel(BT):
                        g_b_s[i] = T.if_then_else(i >= 1, g_a_s[i] + g_a_s[T.max(i - 1, 0)], g_a_s[i])
                    T.sync_threads()
                    for i in T.Parallel(BT):
                        g_a_s[i] = T.if_then_else(i >= 2, g_b_s[i] + g_b_s[T.max(i - 2, 0)], g_b_s[i])
                    T.sync_threads()
                    for i in T.Parallel(BT):
                        g_b_s[i] = T.if_then_else(i >= 4, g_a_s[i] + g_a_s[T.max(i - 4, 0)], g_a_s[i])
                    T.sync_threads()
                    for i in T.Parallel(BT):
                        g_a_s[i] = T.if_then_else(i >= 8, g_b_s[i] + g_b_s[T.max(i - 8, 0)], g_b_s[i])
                    T.sync_threads()
                    for i in T.Parallel(BT):
                        g_b_s[i] = T.if_then_else(i >= 16, g_a_s[i] + g_a_s[T.max(i - 16, 0)], g_a_s[i])
                    T.sync_threads()
                    if BT == 64:
                        for i in T.Parallel(BT):
                            g_a_s[i] = T.if_then_else(i >= 32, g_b_s[i] + g_b_s[T.max(i - 32, 0)], g_b_s[i])
                        T.sync_threads()
                    else:
                        for i in T.Parallel(BT):
                            g_a_s[i] = g_b_s[i]
                        T.sync_threads()

                for i in T.Parallel(BT):
                    G_cs[vc, hx, i] = g_a_s[i]

                # 2. Compute L2 norms of Q and K across tiled Dq.
                # ``round_l2=True`` matches v1 XLA ``_l2norm`` in input dtype;
                # ``round_l2=False`` matches v2 XLA pure-FP32 ``l2norm``.
                if use_qk_l2norm:
                    T.clear(q_sum_f)
                    T.clear(k_sum_f)
                    for kb in T.serial(Dq // BK):
                        for i, d in T.Parallel(BT, BK):
                            in_b = i < clen
                            t = T.min(t_start + i, NT - 1)
                            qv = T.if_then_else(in_b, T.Cast(accum, Q[t, hx, kb * BK + d]), 0.0)
                            kv = T.if_then_else(in_b, T.Cast(accum, K[t, hx, kb * BK + d]), 0.0)
                            if round_l2:
                                sq_q_f[i, d] = T.Cast(accum, T.Cast(ts, qv * qv))
                                sq_k_f[i, d] = T.Cast(accum, T.Cast(ts, kv * kv))
                            else:
                                sq_q_f[i, d] = qv * qv
                                sq_k_f[i, d] = kv * kv
                        T.reduce_sum(sq_q_f, q_norm_f, dim=1, clear=True)
                        T.reduce_sum(sq_k_f, k_norm_f, dim=1, clear=True)
                        for i in T.Parallel(BT):
                            q_sum_f[i] = q_sum_f[i] + q_norm_f[i]
                            k_sum_f[i] = k_sum_f[i] + k_norm_f[i]
                    for i in T.Parallel(BT):
                        in_b = i < clen
                        if round_l2:
                            q_den = T.Cast(accum, T.Cast(ts, T.Cast(accum, T.Cast(ts, q_sum_f[i])) + l2_eps))
                            k_den = T.Cast(accum, T.Cast(ts, T.Cast(accum, T.Cast(ts, k_sum_f[i])) + l2_eps))
                            q_inv_s[i] = T.if_then_else(in_b, T.Cast(accum, T.Cast(ts, 1.0 / T.sqrt(q_den))), 1.0)
                            k_inv_s[i] = T.if_then_else(in_b, T.Cast(accum, T.Cast(ts, 1.0 / T.sqrt(k_den))), 1.0)
                        else:
                            q_inv_s[i] = T.if_then_else(in_b, 1.0 / T.sqrt(q_sum_f[i] + 1e-6), 1.0)
                            k_inv_s[i] = T.if_then_else(in_b, 1.0 / T.sqrt(k_sum_f[i] + 1e-6), 1.0)
                else:
                    for i in T.Parallel(BT):
                        q_inv_s[i] = 1.0
                        k_inv_s[i] = 1.0
                T.sync_threads()

                # 3. Materialize FP32 Q_hat / K_hat and accumulate A = (beta * K_hat) @ K_hat^T via 3-term split T.gemm.
                T.clear(A_frag)
                for kb in T.serial(Dq // BK):
                    for i, d in T.Parallel(BT, BK):
                        in_b = i < clen
                        t = T.min(t_start + i, NT - 1)
                        if round_l2 and use_qk_l2norm:
                            q_raw = T.if_then_else(in_b, T.Cast(accum, Q[t, hx, kb * BK + d]), 0.0)
                            k_raw = T.if_then_else(in_b, T.Cast(accum, K[t, hx, kb * BK + d]), 0.0)
                            qv = T.Cast(accum, T.Cast(ts, q_raw * q_inv_s[i])) * scale
                            kv = T.Cast(accum, T.Cast(ts, k_raw * k_inv_s[i]))
                        else:
                            qv = T.if_then_else(
                                in_b,
                                T.Cast(accum, Q[t, hx, kb * BK + d]) * q_inv_s[i] * scale,
                                0.0,
                            )
                            kv = T.if_then_else(
                                in_b,
                                T.Cast(accum, K[t, hx, kb * BK + d]) * k_inv_s[i],
                                0.0,
                            )
                        Q_hat[vc, hx, i, kb * BK + d] = qv
                        K_hat[vc, hx, i, kb * BK + d] = kv
                        kbv = kv * beta_s[i]
                        lhi = T.Cast(bf, kbv)
                        L_hi_sh[i, d] = lhi
                        L_lo_sh[i, d] = T.Cast(bf, kbv - T.Cast(accum, lhi))
                        rhi = T.Cast(bf, kv)
                        R_hi_sh[i, d] = rhi
                        R_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, rhi))
                    T.sync_threads()
                    T.gemm(L_hi_sh, R_hi_sh, A_frag, transpose_B=True)
                    T.gemm(L_hi_sh, R_lo_sh, A_frag, transpose_B=True)
                    T.gemm(L_lo_sh, R_hi_sh, A_frag, transpose_B=True)
                    T.sync_threads()

                # 4. Strictly lower-triangular mask with causal decay -> A_s (FP32); initialize T_s = I.
                for i, j in T.Parallel(BT, BT):
                    valid_pair = i > j
                    if use_decay:
                        diff = T.if_then_else(valid_pair, T.min(g_a_s[i] - g_a_s[j], 20.0), -80.0)
                        A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j] * T.exp(diff), 0.0)
                    else:
                        A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j], 0.0)
                    T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                T.sync_threads()

                # 5. Exact IEEE FP32 unit lower-triangular inverse T_s = (I + A_s)^{-1} inside SMEM.
                # 5a: 16x16 diagonal blocks via forward substitution.
                for r0 in T.serial(15):
                    r = r0 + 1
                    T.clear(row_acc)
                    for m in T.serial(16):
                        for b, c in T.Parallel(NB16, 16):
                            row_acc[b, c] = row_acc[b, c] - A_s[b * 16 + r, b * 16 + m] * T_s[b * 16 + m, b * 16 + c]
                    for b, c in T.Parallel(NB16, 16):
                        if c < r:
                            T_s[b * 16 + r, b * 16 + c] = row_acc[b, c]
                    T.sync_threads()

                # 5b: Merge 16 -> 32.
                T.clear(M1_f)
                for m in T.serial(16):
                    for rc, c in T.Parallel(N32 * 16, 16):
                        b = rc // 16
                        r = rc % 16
                        M1_f[rc, c] = M1_f[rc, c] + A_s[b * 32 + 16 + r, b * 32 + m] * T_s[b * 32 + m, b * 32 + c]
                for rc, c in T.Parallel(N32 * 16, 16):
                    M_s[rc, c] = M1_f[rc, c]
                T.sync_threads()
                T.clear(M1_f)
                for m in T.serial(16):
                    for rc, c in T.Parallel(N32 * 16, 16):
                        b = rc // 16
                        r = rc % 16
                        M1_f[rc, c] = M1_f[rc, c] - T_s[b * 32 + 16 + r, b * 32 + 16 + m] * M_s[b * 16 + m, c]
                for rc, c in T.Parallel(N32 * 16, 16):
                    b = rc // 16
                    r = rc % 16
                    T_s[b * 32 + 16 + r, b * 32 + c] = M1_f[rc, c]
                T.sync_threads()

                # 5c: Merge 32 -> 64 (only for BT == 64).
                if BT == 64:
                    T.clear(M2_f)
                    for m in T.serial(32):
                        for r, c in T.Parallel(32, 32):
                            M2_f[r, c] = M2_f[r, c] + A_s[32 + r, m] * T_s[m, c]
                    for r, c in T.Parallel(32, 32):
                        M_s[r, c] = M2_f[r, c]
                    T.sync_threads()
                    T.clear(M2_f)
                    for m in T.serial(32):
                        for r, c in T.Parallel(32, 32):
                            M2_f[r, c] = M2_f[r, c] - T_s[32 + r, 32 + m] * M_s[m, c]
                    for r, c in T.Parallel(32, 32):
                        T_s[32 + r, c] = M2_f[r, c]
                    T.sync_threads()

                for i, j in T.Parallel(BT, BT):
                    tv = T_s[i, j]
                    thi = T.Cast(bf, tv)
                    T_hi_sh[i, j] = thi
                    T_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
                T.sync_threads()

                # 6. WY factor W = T @ (beta * exp(g_cs) * K_hat) via 3-term split Tensor-Core T.gemm.
                for kb in T.serial(Dq // BK):
                    for i, d in T.Parallel(BT, BK):
                        kv = K_hat[vc, hx, i, kb * BK + d]
                        if use_decay:
                            val = kv * beta_s[i] * T.exp(T.min(g_a_s[i], 20.0))
                        else:
                            val = kv * beta_s[i]
                        lhi = T.Cast(bf, val)
                        L_hi_sh[i, d] = lhi
                        L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, lhi))
                    T.sync_threads()
                    T.clear(W_frag)
                    T.gemm(T_hi_sh, L_hi_sh, W_frag)
                    T.gemm(T_hi_sh, L_lo_sh, W_frag)
                    T.gemm(T_lo_sh, L_hi_sh, W_frag)
                    for i, d in T.Parallel(BT, BK):
                        W[vc, hx, i, kb * BK + d] = W_frag[i, d]
                    T.sync_threads()

                # 7. WY factor U = T @ (beta * V) via 3-term split Tensor-Core T.gemm.
                for vb in T.serial(Dv // BV):
                    for i, d in T.Parallel(BT, BV):
                        in_b = i < clen
                        t = T.min(t_start + i, NT - 1)
                        vv = T.if_then_else(in_b, T.Cast(accum, V[t, hx, vb * BV + d]), 0.0)
                        val = vv * beta_s[i]
                        lhi = T.Cast(bf, val)
                        L_hi_sh[i, d] = lhi
                        L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, lhi))
                    T.sync_threads()
                    T.clear(U_frag)
                    T.gemm(T_hi_sh, L_hi_sh, U_frag)
                    T.gemm(T_hi_sh, L_lo_sh, U_frag)
                    T.gemm(T_lo_sh, L_hi_sh, U_frag)
                    for i, d in T.Parallel(BT, BV):
                        U[vc, hx, i, vb * BV + d] = U_frag[i, d]
                    T.sync_threads()

    return rgdr_chunk_wy_prep


def make_ragged_chunk_state_recurrence_prim_func(
    *,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_slots: int = 0,
    num_requests: int = 0,
    block_t: int,
    max_chunks: int = 0,
    use_decay: bool,
    dtype,
    swap_grid: bool | None = None,
):
    """Stage 2: Inter-chunk 3-term split Tensor-Core ``T.gemm`` state recurrence per long request.

    Keeps all inputs and outputs (``W``, ``U``, ``K_hat``, ``G_cs``, ``StateIn``,
    ``StateOut``, ``PrevH``, ``V_new_all``) in ``float32`` so recurrent states
    stored back into the pool after prefill retain full FP32 accuracy for
    subsequent decode steps.

    Uses ``tilelang_dynamic`` on ``(NS, NR, MC)`` so one compiled cubin serves
    all eSurge request/slot/chunk buckets per static ``(H, Dq, Dv, BT, flags, dtype)``.

    Grid: ``T.Kernel(Dv // BV, H, NR)`` (swapped to ``(NR, H, Dv // BV)`` when
    ``num_requests > 65535``). Requests with ``nc_r == 0`` (empty or short-seq
    requests handled by ``rgdr_short_direct``) exit in 0 iterations.
    Invalid/padding slots (``slot < 0`` or ``>= NS``) start from zero state and
    skip ``StateOut`` writeback.

    Buffer contract (``out_idx=None``, ``input_output_aliases={4: 0}``):
        Inputs (0..5): ``(W [fp32], U [fp32], K_hat [fp32], G_cs [fp32], StateIn [fp32], ReqChunkRange)``
        Outputs (0..2): ``(StateOut [fp32], PrevH [fp32], V_new_all [fp32])``
    """
    _ = num_slots, max_chunks, dtype
    bf = "bfloat16"
    accum = "float32"
    H, Dq, Dv = int(num_heads), int(qk_head_dim), int(v_head_dim)
    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    BT = int(block_t)
    MC = tilelang_dynamic("MC", "int32")
    BV = 32
    threads = 256 if (Dq * BV > 4096) else 128
    num_vb = Dv // BV
    use_swap_grid = (int(num_requests) > 65535) if swap_grid is None else bool(swap_grid)
    grid_x = NR if use_swap_grid else num_vb
    grid_z = num_vb if use_swap_grid else NR

    @T.prim_func
    def rgdr_chunk_state_recurrence(
        W: T.Tensor((MC, H, BT, Dq), accum),
        U: T.Tensor((MC, H, BT, Dv), accum),
        K_hat: T.Tensor((MC, H, BT, Dq), accum),
        G_cs: T.Tensor((MC, H, BT), accum),
        StateIn: T.Tensor((NS, H, Dq, Dv), accum),
        ReqChunkRange: T.Tensor((NR, 3), "int32"),
        StateOut: T.Tensor((NS, H, Dq, Dv), accum),
        PrevH: T.Tensor((MC, H, Dq, Dv), accum),
        V_new_all: T.Tensor((MC, H, BT, Dv), accum),
    ):
        with T.Kernel(grid_x, H, grid_z, threads=threads) as (gx_k, hx, gz_k):
            if use_swap_grid:
                rx = gx_k
                vbx = gz_k
            else:
                vbx = gx_k
                rx = gz_k
            v_base = vbx * BV

            vc_start = T.alloc_var("int32")
            nc_r = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            has_req = T.alloc_var("int32")
            slot_ok = T.alloc_var("int32")
            safe_slot = T.alloc_var("int32")
            g_end_exp = T.alloc_var(accum)

            H_frag = T.alloc_fragment((Dq, BV), accum)
            VP_frag = T.alloc_fragment((BT, BV), accum)
            H_hi_sh = T.alloc_shared((Dq, BV), bf)
            H_lo_sh = T.alloc_shared((Dq, BV), bf)
            W_hi_sh = T.alloc_shared((BT, Dq), bf)
            W_lo_sh = T.alloc_shared((BT, Dq), bf)
            V_hi_sh = T.alloc_shared((BT, BV), bf)
            V_lo_sh = T.alloc_shared((BT, BV), bf)
            g_cs_s = T.alloc_shared((BT,), accum)

            vc_start = ReqChunkRange[rx, 0]
            nc_r = ReqChunkRange[rx, 1]
            slot_v = ReqChunkRange[rx, 2]
            has_req = T.if_then_else(nc_r > 0, 1, 0)
            slot_ok = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            safe_slot = T.if_then_else(slot_ok != 0, slot_v, 0)

            for _run in T.serial(has_req):
                for i, j in T.Parallel(Dq, BV):
                    H_frag[i, j] = T.if_then_else(slot_ok != 0, StateIn[safe_slot, hx, i, v_base + j], 0.0)

                for k in T.serial(nc_r):
                    vc = vc_start + k

                    for i, j in T.Parallel(Dq, BV):
                        hv = H_frag[i, j]
                        PrevH[vc, hx, i, v_base + j] = hv
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[i, j] = hhi
                        H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    for i in T.Parallel(BT):
                        g_cs_s[i] = G_cs[vc, hx, i]
                    for i, d in T.Parallel(BT, Dq):
                        wv = W[vc, hx, i, d]
                        whi = T.Cast(bf, wv)
                        W_hi_sh[i, d] = whi
                        W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()

                    # V_new = U - W @ H via 3-term split Tensor-Core T.gemm
                    T.clear(VP_frag)
                    T.gemm(W_hi_sh, H_hi_sh, VP_frag)
                    T.gemm(W_hi_sh, H_lo_sh, VP_frag)
                    T.gemm(W_lo_sh, H_hi_sh, VP_frag)
                    T.sync_threads()

                    for i, j in T.Parallel(BT, BV):
                        vn = U[vc, hx, i, v_base + j] - VP_frag[i, j]
                        V_new_all[vc, hx, i, v_base + j] = vn
                        vhi = T.Cast(bf, vn)
                        V_hi_sh[i, j] = vhi
                        V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))

                    if use_decay:
                        g_end_exp = T.exp(T.min(g_cs_s[BT - 1], 20.0))
                        for i, d in T.Parallel(BT, Dq):
                            kdv = K_hat[vc, hx, i, d] * T.exp(T.min(g_cs_s[BT - 1] - g_cs_s[i], 20.0))
                            khi = T.Cast(bf, kdv)
                            W_hi_sh[i, d] = khi
                            W_lo_sh[i, d] = T.Cast(bf, kdv - T.Cast(accum, khi))
                    else:
                        g_end_exp = 1.0
                        for i, d in T.Parallel(BT, Dq):
                            kdv = K_hat[vc, hx, i, d]
                            khi = T.Cast(bf, kdv)
                            W_hi_sh[i, d] = khi
                            W_lo_sh[i, d] = T.Cast(bf, kdv - T.Cast(accum, khi))
                    T.sync_threads()

                    # H = exp(g_end) * H + K_dec^T @ V_new via 3-term split Tensor-Core T.gemm
                    if use_decay:
                        for i, j in T.Parallel(Dq, BV):
                            H_frag[i, j] = H_frag[i, j] * g_end_exp
                    T.gemm(W_hi_sh, V_hi_sh, H_frag, transpose_A=True)
                    T.gemm(W_hi_sh, V_lo_sh, H_frag, transpose_A=True)
                    T.gemm(W_lo_sh, V_hi_sh, H_frag, transpose_A=True)
                    T.sync_threads()

                for i, j in T.Parallel(Dq, BV):
                    if slot_ok != 0:
                        StateOut[safe_slot, hx, i, v_base + j] = H_frag[i, j]

    return rgdr_chunk_state_recurrence


def make_ragged_chunk_output_prim_func(
    *,
    num_tokens: int = 0,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    max_chunks: int = 0,
    use_decay: bool,
    dtype,
    threads: int = 128,
):
    """Stage 3: Parallel 3-term split Tensor-Core ``O = Q_g @ PrevH + QK_m @ V_new`` into aliased ragged ``Out``.

    Uses ``tilelang_dynamic`` on ``(NT, MC)`` so one compiled cubin serves all
    eSurge token/chunk buckets per static ``(H, Dq, Dv, BT, flags, dtype)``.

    Grid: ``T.Kernel(MC, H)``. Inactive virtual chunks exit in 0
    iterations; partial chunks write only ``i < clen`` rows so adjacent
    requests and short-seq/zeroed-padding rows in ``Out`` are preserved intact.

    Buffer contract (``out_idx=None``, ``input_output_aliases={6: 0}``):
        Inputs (0..6): ``(Q_hat [fp32], K_hat [fp32], G_cs [fp32], PrevH [fp32], V_new_all [fp32], ChunkMeta, OutIn)``
        Output (0): ``Out``
    """
    _ = num_tokens, max_chunks
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    H, Dq, Dv = int(num_heads), int(qk_head_dim), int(v_head_dim)
    BT = int(block_t)
    NT = tilelang_dynamic("NT", "int32")
    MC = tilelang_dynamic("MC", "int32")
    BK = 32
    BV = 32

    @T.prim_func
    def rgdr_chunk_output(
        Q_hat: T.Tensor((MC, H, BT, Dq), accum),
        K_hat: T.Tensor((MC, H, BT, Dq), accum),
        G_cs: T.Tensor((MC, H, BT), accum),
        PrevH: T.Tensor((MC, H, Dq, Dv), accum),
        V_new_all: T.Tensor((MC, H, BT, Dv), accum),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        OutIn: T.Tensor((NT, H, Dv), ts),
        Out: T.Tensor((NT, H, Dv), ts),
    ):
        with T.Kernel(MC, H, threads=threads) as (vc, hx):
            t_start = T.alloc_var("int32")
            clen = T.alloc_var("int32")
            has_chunk = T.alloc_var("int32")

            g_cs_s = T.alloc_shared((BT,), accum)
            Q_hi_sh = T.alloc_shared((BT, BK), bf)
            Q_lo_sh = T.alloc_shared((BT, BK), bf)
            R_hi_sh = T.alloc_shared((BT, BK), bf)
            R_lo_sh = T.alloc_shared((BT, BK), bf)
            QK_hi_sh = T.alloc_shared((BT, BT), bf)
            QK_lo_sh = T.alloc_shared((BT, BT), bf)
            H_hi_sh = T.alloc_shared((BK, BV), bf)
            H_lo_sh = T.alloc_shared((BK, BV), bf)
            QK_frag = T.alloc_fragment((BT, BT), accum)
            O_frag = T.alloc_fragment((BT, BV), accum)

            t_start = ChunkMeta[vc, 0]
            clen = ChunkMeta[vc, 1]
            has_chunk = T.if_then_else(clen > 0, 1, 0)

            for _run in T.serial(has_chunk):
                for i in T.Parallel(BT):
                    g_cs_s[i] = G_cs[vc, hx, i]
                T.sync_threads()

                # 1. QK = Q_hat @ K_hat^T via 3-term split Tensor-Core T.gemm
                T.clear(QK_frag)
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        qv = Q_hat[vc, hx, i, k_base + d]
                        qhi = T.Cast(bf, qv)
                        Q_hi_sh[i, d] = qhi
                        Q_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        kv = K_hat[vc, hx, i, k_base + d]
                        khi = T.Cast(bf, kv)
                        R_hi_sh[i, d] = khi
                        R_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                    T.sync_threads()
                    T.gemm(Q_hi_sh, R_hi_sh, QK_frag, transpose_B=True)
                    T.gemm(Q_hi_sh, R_lo_sh, QK_frag, transpose_B=True)
                    T.gemm(Q_lo_sh, R_hi_sh, QK_frag, transpose_B=True)
                    T.sync_threads()

                for i, j in T.Parallel(BT, BT):
                    valid_pair = i >= j
                    if use_decay:
                        diff = T.if_then_else(valid_pair, T.min(g_cs_s[i] - g_cs_s[j], 20.0), -80.0)
                        qkv = T.if_then_else(valid_pair, QK_frag[i, j] * T.exp(diff), 0.0)
                    else:
                        qkv = T.if_then_else(valid_pair, QK_frag[i, j], 0.0)
                    qkhi = T.Cast(bf, qkv)
                    QK_hi_sh[i, j] = qkhi
                    QK_lo_sh[i, j] = T.Cast(bf, qkv - T.Cast(accum, qkhi))
                T.sync_threads()

                # 2. O = Q_g @ PrevH + QK_m @ V_new via 3-term split Tensor-Core T.gemm
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    T.clear(O_frag)
                    for kb in T.serial(Dq // BK):
                        k_base = kb * BK
                        for i, d in T.Parallel(BT, BK):
                            qv = Q_hat[vc, hx, i, k_base + d]
                            if use_decay:
                                qgv = qv * T.exp(T.min(g_cs_s[i], 20.0))
                            else:
                                qgv = qv
                            qhi = T.Cast(bf, qgv)
                            Q_hi_sh[i, d] = qhi
                            Q_lo_sh[i, d] = T.Cast(bf, qgv - T.Cast(accum, qhi))
                        for d, j in T.Parallel(BK, BV):
                            hv = PrevH[vc, hx, k_base + d, v_base + j]
                            hhi = T.Cast(bf, hv)
                            H_hi_sh[d, j] = hhi
                            H_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                        T.sync_threads()
                        T.gemm(Q_hi_sh, H_hi_sh, O_frag)
                        T.gemm(Q_hi_sh, H_lo_sh, O_frag)
                        T.gemm(Q_lo_sh, H_hi_sh, O_frag)
                        T.sync_threads()

                    for i, j in T.Parallel(BT, BV):
                        vv = V_new_all[vc, hx, i, v_base + j]
                        vhi = T.Cast(bf, vv)
                        R_hi_sh[i, j] = vhi
                        R_lo_sh[i, j] = T.Cast(bf, vv - T.Cast(accum, vhi))
                    T.sync_threads()
                    T.gemm(QK_hi_sh, R_hi_sh, O_frag)
                    T.gemm(QK_hi_sh, R_lo_sh, O_frag)
                    T.gemm(QK_lo_sh, R_hi_sh, O_frag)
                    T.sync_threads()

                    for i, j in T.Parallel(BT, BV):
                        if i < clen:
                            Out[t_start + i, hx, v_base + j] = T.Cast(ts, O_frag[i, j])

    return rgdr_chunk_output
