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

"""JAX glue for tile-lang ragged Gated Delta Rule.

Architecture
------------
Kernel variants are compiled on demand and cached under ``_LOCK``:

* **Hybrid Chunked WY Tensor-Core Prefill + Direct Short-Seq Decode**
  (two-level ``_*_PRIM_CACHE`` + ``_*_CACHE`` over ``tilelang_dynamic``
  ``(NT, NS, NR, MC)`` so each kernel compiles once per static
  ``(H, Dq, Dv, BT, flags, dtype)`` across all eSurge token buckets): used for
  inference primal passes when ``num_tokens >= 16``, ``32 <= Dq <= 128``,
  ``Dv >= 32``, both multiples of 32, and ``chunk_size >= 16``. Requests with
  ``q_len >= 16`` run on Blackwell Tensor Cores (``BT in {32, 64}``) with exact
  FP32 ``(I+A)^{-1}`` and zero ``HScan`` allocation, while ``1 <= q_len < 16``
  (including decode) run in the ``Dv``-tiled direct register kernel in
  ``O(q_len)`` steps.
* **Standalone Direct Forward** (``_SHORT_DIRECT_CACHE`` with
  ``max_qlen_exclusive=0``): single-launch ``Dv``-tiled per-request recurrence
  (zero ``HScan``) for ``num_tokens < 16`` or small/unaligned head dims.
* **Differentiable VJP Forward & Backward** (``_RAGGED_FFI_CACHE`` /
  ``_RAGGED_BWD_CACHE``): retains ``HScan`` for exact reverse-mode ``jax.grad``.
* **Decode helpers** (``_FFI_CACHE`` / ``_DECODE_BWD_CACHE``): retained for
  direct kernel callers with fixed 1-token-per-request layouts.

JAX VJP wiring
--------------
:func:`_ragged_gdr_core` is decorated with ``@jax.custom_vjp``. Its primal body
executes the zero-``HScan`` inference fast path (Hybrid Chunked WY or direct
short-seq), while :func:`_ragged_gdr_fwd` / :func:`_ragged_gdr_bwd` provide
exact gradients when differentiated. Zero banned JAX compute calls appear in
``_impl.py`` or ``_interface.py``.
"""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ....callib._tilelang_call import build_tilelang_call
from ....callib._tilelang_ffi import has_tilelang_ffi_support
from ._kernel import (
    _SHORT_SEQ_THRESHOLD,
    _pick_chunk_tile,
    make_decode_bwd_prim_func,
    make_decode_step_prim_func,
    make_ragged_build_chunks_prim_func,
    make_ragged_bwd_simple_prim_func,
    make_ragged_chunk_output_prim_func,
    make_ragged_chunk_state_recurrence_prim_func,
    make_ragged_chunk_wy_prep_prim_func,
    make_ragged_prim_func,
    make_ragged_short_direct_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)

_FFI_CACHE: dict[tuple, callable] = {}
_RAGGED_FFI_CACHE: dict[tuple, callable] = {}
_DECODE_BWD_CACHE: dict[tuple, callable] = {}
_RAGGED_BWD_CACHE: dict[tuple, callable] = {}
_SHORT_DIRECT_PRIM_CACHE: dict[tuple, object] = {}
_SHORT_DIRECT_CACHE: dict[tuple, callable] = {}
_BUILD_CHUNKS_PRIM_CACHE: dict[tuple, object] = {}
_BUILD_CHUNKS_CACHE: dict[tuple, callable] = {}
_WY_PREP_PRIM_CACHE: dict[tuple, object] = {}
_WY_PREP_CACHE: dict[tuple, callable] = {}
_STATE_REC_PRIM_CACHE: dict[tuple, object] = {}
_STATE_REC_CACHE: dict[tuple, callable] = {}
_CHUNK_OUT_PRIM_CACHE: dict[tuple, object] = {}
_CHUNK_OUT_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _max_virtual_chunks(num_tokens: int, num_requests: int, block_t: int) -> int:
    """Return the exact tight upper bound on virtual chunks for ``q_len >= 16`` requests."""
    k_max = min(int(num_requests), int(num_tokens) // _SHORT_SEQ_THRESHOLD)
    if k_max <= 0:
        return 0
    return max(1, k_max + (int(num_tokens) - k_max) // int(block_t))


def _use_chunked_wy(
    num_tokens: int,
    num_requests: int,
    qk_head_dim: int,
    v_head_dim: int,
    chunk_size: int,
    dtype=None,
) -> bool:
    """Return True when the Hybrid Chunked WY Tensor-Core path should execute.

    All WY Tensor-Core stages (``wy_prep``, ``state_recurrence``, ``chunk_output``)
    keep FP32 intermediates, exact IEEE-FP32 ``(I + A)^{-1}``, and 3-term BF16-split
    Tensor-Core GEMMs (``hi @ hi + hi @ lo + lo @ hi``), so ``float32`` inputs run
    through WY Tensor Cores with full FP32-grade accuracy alongside ``bfloat16`` and
    ``float16``.
    """
    _ = dtype
    return (
        int(chunk_size) >= _SHORT_SEQ_THRESHOLD
        and int(num_tokens) >= _SHORT_SEQ_THRESHOLD
        and int(num_requests) >= 1
        and 32 <= int(qk_head_dim) <= 128
        and int(v_head_dim) >= 32
        and (int(qk_head_dim) % 32 == 0)
        and (int(v_head_dim) % 32 == 0)
    )


def _forward_threads(qk_head_dim: int, v_head_dim: int) -> int:
    """Select CTA thread count for forward kernels by state tile area."""
    area = qk_head_dim * v_head_dim
    if area <= 64:
        return 32
    if area >= 8192:
        return 512
    return 128


def _backward_threads(qk_head_dim: int, v_head_dim: int) -> int:
    """Select CTA thread count for backward kernels without over-replicating tiny tiles."""
    area = qk_head_dim * v_head_dim
    if area <= 64:
        return 32
    if area >= 8192:
        return 512
    return 128


def _get_ffi(NT, H, Dq, Dv, NS, use_decay, use_qk_l2norm, dtype):
    """Return (possibly cached) decode-forward FFI for given static shapes.

    The compiled kernel produces three outputs:
    ``(O[NT, H, Dv], StateF[NS, H, Dq, Dv] fp32, HScan[NT, NT+1+(NT%2), H, Dq, Dv] fp32)``.
    ``StateF`` is aliased to input slot 5 (the initial state), so the state
    pool is updated in-place.
    """
    key = (NT, H, Dq, Dv, NS, bool(use_decay), bool(use_qk_l2norm), str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _FFI_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_decode_step_prim_func(
            num_tokens=NT,
            num_heads=H,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            num_slots=NS,
            use_decay=use_decay,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
            threads=_forward_threads(Dq, Dv),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((NT, H, Dv), dtype),
                jax.ShapeDtypeStruct((NS, H, Dq, Dv), jnp.float32),
                jax.ShapeDtypeStruct((NT, NT + 1 + (NT % 2), H, Dq, Dv), jnp.float32),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FFI_CACHE[key] = ffi
        return ffi


def _get_ragged_bwd_ffi(NT, H, Dq, Dv, NS, NR, use_decay, use_qk_l2norm, dtype):
    """Return (possibly cached) ragged-backward FFI for given static shapes.

    Outputs: ``(dQ, dK, dV, dBeta, dDecay, dState0)`` all in the compute
    dtype except ``dState0`` which is float32.
    """
    key = ("bwd", NT, H, Dq, Dv, NS, NR, bool(use_decay), bool(use_qk_l2norm), str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _RAGGED_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_ragged_bwd_simple_prim_func(
            num_tokens=NT,
            num_heads=H,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            num_slots=NS,
            num_requests=NR,
            use_decay=use_decay,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
            threads=_backward_threads(Dq, Dv),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((NT, H, Dq), dtype),
                jax.ShapeDtypeStruct((NT, H, Dq), dtype),
                jax.ShapeDtypeStruct((NT, H, Dv), dtype),
                jax.ShapeDtypeStruct((NT, H), jnp.float32),
                jax.ShapeDtypeStruct((NT, H), jnp.float32),
                jax.ShapeDtypeStruct((NS, H, Dq, Dv), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RAGGED_BWD_CACHE[key] = ffi
        return ffi


def _get_decode_bwd_ffi(NT, H, Dq, Dv, NS, use_decay, use_qk_l2norm, dtype):
    """Return (possibly cached) decode-backward FFI for given static shapes.

    Outputs: ``(dQ, dK, dV, dBeta, dDecay, dState0)`` where ``dBeta``, ``dDecay``,
    and ``dState0`` are float32 and ``dQ``, ``dK``, ``dV`` match ``dtype``.
    """
    key = ("decode_bwd", NT, H, Dq, Dv, NS, bool(use_decay), bool(use_qk_l2norm), str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _DECODE_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_decode_bwd_prim_func(
            num_tokens=NT,
            num_heads=H,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            num_slots=NS,
            use_decay=use_decay,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
            threads=_backward_threads(Dq, Dv),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((NT, H, Dq), dtype),
                jax.ShapeDtypeStruct((NT, H, Dq), dtype),
                jax.ShapeDtypeStruct((NT, H, Dv), dtype),
                jax.ShapeDtypeStruct((NT, H), jnp.float32),
                jax.ShapeDtypeStruct((NT, H), jnp.float32),
                jax.ShapeDtypeStruct((NS, H, Dq, Dv), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECODE_BWD_CACHE[key] = ffi
        return ffi


def _get_short_direct_ffi(
    NT, H, Dq, Dv, NS, NR, use_decay, use_qk_l2norm, dtype, max_qlen_exclusive, l2norm_in_input_dtype=False
):
    """Return cached ``Dv``-tiled direct per-request FFI (reuses 1 cubin across buckets)."""
    eff_max_qlen = max(0, int(max_qlen_exclusive))
    swap_grid = int(NR) > 65535
    prim_key = (
        "short_direct",
        int(H),
        int(Dq),
        int(Dv),
        bool(use_decay),
        bool(use_qk_l2norm),
        str(jnp.dtype(dtype)),
        eff_max_qlen,
        bool(swap_grid),
        bool(l2norm_in_input_dtype),
    )
    call_key = (prim_key, int(NT), int(NS))
    with _LOCK:
        cached = _SHORT_DIRECT_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SHORT_DIRECT_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_short_direct_prim_func(
                num_tokens=NT,
                num_heads=H,
                qk_head_dim=Dq,
                v_head_dim=Dv,
                num_slots=NS,
                num_requests=NR,
                use_decay=use_decay,
                use_qk_l2norm=use_qk_l2norm,
                dtype=dtype,
                max_qlen_exclusive=eff_max_qlen,
                swap_grid=swap_grid,
                l2norm_in_input_dtype=bool(l2norm_in_input_dtype),
            )
            _SHORT_DIRECT_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((NT, H, Dv), dtype),
                jax.ShapeDtypeStruct((NS, H, Dq, Dv), jnp.float32),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SHORT_DIRECT_CACHE[call_key] = ffi
        return ffi


def _get_build_chunks_ffi(NT, NS, NR, BT, MC):
    """Return cached virtual-chunk metadata builder FFI (reuses 1 cubin per ``BT`` across buckets)."""
    prim_key = ("build_chunks", int(BT), int(_SHORT_SEQ_THRESHOLD))
    call_key = (prim_key, int(NR), int(MC))
    with _LOCK:
        cached = _BUILD_CHUNKS_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _BUILD_CHUNKS_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_build_chunks_prim_func(
                num_tokens=NT,
                num_slots=NS,
                num_requests=NR,
                block_t=BT,
                max_chunks=MC,
                short_threshold=_SHORT_SEQ_THRESHOLD,
            )
            _BUILD_CHUNKS_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((MC, 4), jnp.int32),
                jax.ShapeDtypeStruct((NR, 3), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BUILD_CHUNKS_CACHE[call_key] = ffi
        return ffi


def _get_chunk_wy_prep_ffi(NT, H, Dq, Dv, BT, MC, use_decay, use_qk_l2norm, dtype, l2norm_in_input_dtype=False):
    """Return cached Stage-1 WY prep Tensor-Core FFI (reuses 1 cubin per ``BT`` across buckets)."""
    prim_key = (
        "wy_prep",
        int(H),
        int(Dq),
        int(Dv),
        int(BT),
        bool(use_decay),
        bool(use_qk_l2norm),
        str(jnp.dtype(dtype)),
        bool(l2norm_in_input_dtype),
    )
    call_key = (prim_key, int(MC))
    with _LOCK:
        cached = _WY_PREP_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _WY_PREP_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_chunk_wy_prep_prim_func(
                num_tokens=NT,
                num_heads=H,
                qk_head_dim=Dq,
                v_head_dim=Dv,
                block_t=BT,
                max_chunks=MC,
                use_decay=use_decay,
                use_qk_l2norm=use_qk_l2norm,
                dtype=dtype,
                l2norm_in_input_dtype=bool(l2norm_in_input_dtype),
            )
            _WY_PREP_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((MC, H, BT, Dq), jnp.float32),
                jax.ShapeDtypeStruct((MC, H, BT, Dv), jnp.float32),
                jax.ShapeDtypeStruct((MC, H, BT), jnp.float32),
                jax.ShapeDtypeStruct((MC, H, BT, Dq), jnp.float32),
                jax.ShapeDtypeStruct((MC, H, BT, Dq), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _WY_PREP_CACHE[call_key] = ffi
        return ffi


def _get_chunk_state_rec_ffi(H, Dq, Dv, NS, NR, BT, MC, use_decay, dtype):
    """Return cached Stage-2 inter-chunk state recurrence Tensor-Core FFI (reuses 1 cubin per ``BT``)."""
    swap_grid = int(NR) > 65535
    prim_key = (
        "state_rec",
        int(H),
        int(Dq),
        int(Dv),
        int(BT),
        bool(use_decay),
        str(jnp.dtype(dtype)),
        bool(swap_grid),
    )
    call_key = (prim_key, int(NS), int(MC))
    with _LOCK:
        cached = _STATE_REC_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _STATE_REC_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_chunk_state_recurrence_prim_func(
                num_heads=H,
                qk_head_dim=Dq,
                v_head_dim=Dv,
                num_slots=NS,
                num_requests=NR,
                block_t=BT,
                max_chunks=MC,
                use_decay=use_decay,
                dtype=dtype,
                swap_grid=swap_grid,
            )
            _STATE_REC_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((NS, H, Dq, Dv), jnp.float32),
                jax.ShapeDtypeStruct((MC, H, Dq, Dv), jnp.float32),
                jax.ShapeDtypeStruct((MC, H, BT, Dv), jnp.float32),
            ),
            input_output_aliases={4: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_REC_CACHE[call_key] = ffi
        return ffi


def _get_chunk_out_ffi(NT, H, Dq, Dv, BT, MC, use_decay, dtype):
    """Return cached Stage-3 chunked output Tensor-Core FFI (reuses 1 cubin per ``BT`` across buckets)."""
    prim_key = (
        "chunk_out",
        int(H),
        int(Dq),
        int(Dv),
        int(BT),
        bool(use_decay),
        str(jnp.dtype(dtype)),
    )
    call_key = (prim_key, int(NT))
    with _LOCK:
        cached = _CHUNK_OUT_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _CHUNK_OUT_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_chunk_output_prim_func(
                num_tokens=NT,
                num_heads=H,
                qk_head_dim=Dq,
                v_head_dim=Dv,
                block_t=BT,
                max_chunks=MC,
                use_decay=use_decay,
                dtype=dtype,
            )
            _CHUNK_OUT_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((NT, H, Dv), dtype),
            input_output_aliases={6: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_OUT_CACHE[call_key] = ffi
        return ffi


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11))
def _ragged_gdr_core(
    query,
    key,
    value,
    beta,
    decay_buf,
    recurrent_state,
    query_start_loc,
    state_indices,
    use_decay,
    use_qk_l2norm,
    chunk_size,
    l2norm_in_input_dtype,
):
    """Core GDR primitive registered with ``@jax.custom_vjp``.

    Runs the zero-``HScan`` inference fast path:

    * Hybrid Chunked WY Tensor-Core prefill (``q_len >= 16``) + ``Dv``-tiled
      direct short-seq/decode (``1 <= q_len < 16``) when shapes are Tensor-Core
      aligned and ``num_tokens >= 16``.
    * Single-launch ``Dv``-tiled direct recurrence otherwise.

    Args:
        query: ``[num_tokens, num_heads, qk_head_dim]``.
        key: ``[num_tokens, num_heads, qk_head_dim]``.
        value: ``[num_tokens, num_heads, v_head_dim]``.
        beta: ``[num_tokens, num_heads]`` scalar gate.
        decay_buf: ``[num_tokens, num_heads]`` gating decay buffer; equals
            ``beta`` when ``use_decay`` is ``False``.
        recurrent_state: float32 state pool ``[num_slots, num_heads, Dq, Dv]``.
        query_start_loc: CSR pointer array ``[num_requests + 1]`` (int32).
        state_indices: Slot-index array ``[num_requests]`` (int32).
        use_decay: Whether the decay buffer contains meaningful values.
        use_qk_l2norm: Whether to L2-normalise Q and K before the inner product.
        chunk_size: Prefill chunk size hint (selects ``BT in {32, 64}``).
        l2norm_in_input_dtype: If ``True``, round Q/K L2 normalization in the
            input dtype (matching v1 XLA); if ``False``, keep pure FP32
            (matching v2 XLA).

    Returns:
        ``(output [num_tokens, num_heads, v_head_dim], final_state [num_slots, num_heads, Dq, Dv] fp32)``.
    """
    NT, H, Dq = query.shape
    Dv = value.shape[-1]
    NS = recurrent_state.shape[0]
    NR = state_indices.shape[0]
    qsl_i32 = query_start_loc.astype(jnp.int32)
    si_i32 = state_indices.astype(jnp.int32)
    state_f32 = recurrent_state.astype(jnp.float32)

    if _use_chunked_wy(NT, NR, Dq, Dv, chunk_size, dtype=query.dtype):
        bt = _pick_chunk_tile(NT, chunk_size)
        mc = _max_virtual_chunks(NT, NR, bt)
        if mc > 0:
            build_chunks = _get_build_chunks_ffi(NT, NS, NR, bt, mc)
            bounds_i32 = jnp.asarray((NT, NS), dtype=jnp.int32)
            chunk_meta, req_chunk_range = build_chunks(qsl_i32, si_i32, bounds_i32)

            short_ffi = _get_short_direct_ffi(
                NT,
                H,
                Dq,
                Dv,
                NS,
                NR,
                use_decay,
                use_qk_l2norm,
                query.dtype,
                _SHORT_SEQ_THRESHOLD,
                l2norm_in_input_dtype=l2norm_in_input_dtype,
            )
            out_mid, state_mid = short_ffi(query, key, value, beta, decay_buf, state_f32, qsl_i32, si_i32)

            wy_prep = _get_chunk_wy_prep_ffi(
                NT,
                H,
                Dq,
                Dv,
                bt,
                mc,
                use_decay,
                use_qk_l2norm,
                query.dtype,
                l2norm_in_input_dtype=l2norm_in_input_dtype,
            )
            w_buf, u_buf, g_cs, k_hat, q_hat = wy_prep(query, key, value, beta, decay_buf, chunk_meta)

            state_rec = _get_chunk_state_rec_ffi(H, Dq, Dv, NS, NR, bt, mc, use_decay, query.dtype)
            state_f, prev_h, v_new_all = state_rec(w_buf, u_buf, k_hat, g_cs, state_mid, req_chunk_range)

            chunk_out = _get_chunk_out_ffi(NT, H, Dq, Dv, bt, mc, use_decay, query.dtype)
            out = chunk_out(q_hat, k_hat, g_cs, prev_h, v_new_all, chunk_meta, out_mid)
            return out, state_f

    direct_ffi = _get_short_direct_ffi(
        NT,
        H,
        Dq,
        Dv,
        NS,
        NR,
        use_decay,
        use_qk_l2norm,
        query.dtype,
        0,
        l2norm_in_input_dtype=l2norm_in_input_dtype,
    )
    return direct_ffi(query, key, value, beta, decay_buf, state_f32, qsl_i32, si_i32)


def _ragged_gdr_fwd(
    query,
    key,
    value,
    beta,
    decay_buf,
    recurrent_state,
    query_start_loc,
    state_indices,
    use_decay,
    use_qk_l2norm,
    chunk_size,
    l2norm_in_input_dtype,
):
    """VJP forward rule for :func:`_ragged_gdr_core`.

    Retains ``hscan`` (shape ``[num_requests, NT+1+(NT%2), num_heads, Dq, Dv]``
    fp32) in the VJP residual so the backward kernel replays each request's
    tokens in reverse order using the exact CSR bounds.

    Returns:
        ``((output, final_state), residual)``.
    """
    _ = chunk_size, l2norm_in_input_dtype
    NT, H, Dq = query.shape
    Dv = value.shape[-1]
    NS = recurrent_state.shape[0]
    NR = state_indices.shape[0]
    qsl_i32 = query_start_loc.astype(jnp.int32)
    si_i32 = state_indices.astype(jnp.int32)
    ffi = _get_ragged_ffi(NT, H, Dq, Dv, NS, NR, use_decay, use_qk_l2norm, query.dtype)
    o, sf, hscan = ffi(
        query,
        key,
        value,
        beta,
        decay_buf,
        recurrent_state.astype(jnp.float32),
        qsl_i32,
        si_i32,
    )
    residual = (query, key, value, beta, decay_buf, hscan, qsl_i32, si_i32)
    return (o, sf), residual


def _ragged_gdr_bwd(use_decay, use_qk_l2norm, chunk_size, l2norm_in_input_dtype, residual, grads):
    """VJP backward rule for :func:`_ragged_gdr_core`.

    Produces gradients for all differentiable inputs; ``dDecay`` is ``None``
    when ``use_decay`` is ``False``, and the last two entries (for integer
    ``query_start_loc`` and ``state_indices``) are always ``None``.
    """
    _ = chunk_size, l2norm_in_input_dtype
    query, key, value, beta, decay_buf, hscan, query_start_loc, state_indices = residual
    d_o, d_state_f = grads
    NT, H, Dq = query.shape
    Dv = value.shape[-1]
    NS = d_state_f.shape[0]
    NR = state_indices.shape[0]
    bwd = _get_ragged_bwd_ffi(NT, H, Dq, Dv, NS, NR, use_decay, use_qk_l2norm, query.dtype)
    dq, dk, dv, dbeta, ddecay, dstate0 = bwd(
        query,
        key,
        value,
        beta,
        decay_buf,
        hscan,
        query_start_loc,
        state_indices,
        d_o.astype(query.dtype),
        d_state_f.astype(jnp.float32),
    )
    return dq, dk, dv, dbeta, ddecay if use_decay else None, dstate0, None, None


_ragged_gdr_core.defvjp(_ragged_gdr_fwd, _ragged_gdr_bwd)


def _get_ragged_ffi(NT, H, Dq, Dv, NS, NR, use_decay, use_qk_l2norm, dtype):
    """Return (possibly cached) ragged-forward FFI for given static shapes.

    The compiled kernel produces three outputs:
    ``(O[NT, H, Dv], StateF[NS, H, Dq, Dv] fp32, HScan[NR, NT+1+(NT%2), H, Dq, Dv] fp32)``.
    ``StateF`` is aliased to input slot 5 (the initial state).
    """
    key = (NT, H, Dq, Dv, NS, NR, bool(use_decay), bool(use_qk_l2norm), str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _RAGGED_FFI_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_ragged_prim_func(
            num_tokens=NT,
            num_heads=H,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            num_slots=NS,
            num_requests=NR,
            use_decay=use_decay,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
            threads=_forward_threads(Dq, Dv),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((NT, H, Dv), dtype),
                jax.ShapeDtypeStruct((NS, H, Dq, Dv), jnp.float32),
                jax.ShapeDtypeStruct((NR, NT + 1 + (NT % 2), H, Dq, Dv), jnp.float32),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RAGGED_FFI_CACHE[key] = ffi
        return ffi


def ragged_gdr_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array | None,
    recurrent_state: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    l2norm_in_input_dtype: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Ragged Gated Delta Rule - handles decode, chunked WY prefill, mixed batches, and padding rows.

    Wraps :func:`_ragged_gdr_core` (which has a registered VJP) with static
    shape checks and optional decay handling.

    When ``decay`` is ``None`` a dummy buffer equal to ``beta`` is passed so
    kernel shapes remain fixed; the ``use_decay=False`` flag tells the kernel to
    set ``exp(g) = 1`` unconditionally.

    Args:
        query: ``[num_tokens, num_heads, qk_head_dim]``.
        key: ``[num_tokens, num_heads, qk_head_dim]``.
        value: ``[num_tokens, num_heads, v_head_dim]``.
        beta: ``[num_tokens, num_heads]`` scalar gate.
        decay: ``[num_tokens, num_heads]`` log-space decay or ``None``.
        recurrent_state: Float32 state pool
            ``[num_slots, num_heads, qk_head_dim, v_head_dim]``.
        query_start_loc: CSR pointer array ``[num_requests + 1]``.
        state_indices: Slot index per request ``[num_requests]``.
        chunk_size: Prefill chunk tile size hint (selects ``32`` or ``64`` for
            Tensor-Core WY prefill).
        use_qk_l2norm: Whether to L2-normalise Q and K before the inner product.
        l2norm_in_input_dtype: If ``True`` (default for v1), match v1 XLA's
            input-dtype ``_l2norm`` rounding; if ``False`` (used by v2), keep
            pure FP32 L2 normalization.

    Returns:
        ``(output, final_state)`` - see :func:`_ragged_gdr_core`.

    Raises:
        RuntimeError: if ``tilelang`` or ``jax_tvm_ffi`` are not available.
        ValueError: if static CSR / state-pool shapes are inconsistent.
    """
    if query_start_loc.shape != (state_indices.shape[0] + 1,):
        raise ValueError("ragged GDR needs one more offset than state indices")
    if not has_tilelang_ffi_support():
        raise RuntimeError("ragged_gdr_tilelang requires tilelang + jax_tvm_ffi.")
    state_f32 = recurrent_state.astype(jnp.float32)
    if query.shape[0] == 0:
        return value, state_f32
    if state_indices.shape[0] == 0 or state_f32.shape[0] == 0:
        raise ValueError("ragged GDR requires non-empty state_indices and recurrent_state when num_tokens > 0")
    use_decay = decay is not None
    # Keep beta and log-decay in float32: rounding small decays to bf16/fp16
    # (e.g. exp(-1e-3) -> 1.0) silently drops decay and compounds across steps.
    beta_in = beta.astype(jnp.float32)
    decay_buf = decay.astype(jnp.float32) if decay is not None else jax.lax.stop_gradient(beta_in)

    return _ragged_gdr_core(
        query,
        key,
        value,
        beta_in,
        decay_buf,
        state_f32,
        query_start_loc,
        state_indices,
        use_decay,
        use_qk_l2norm,
        int(chunk_size),
        bool(l2norm_in_input_dtype),
    )
