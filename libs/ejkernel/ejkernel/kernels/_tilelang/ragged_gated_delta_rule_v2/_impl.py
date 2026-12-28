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

"""JAX TVM-FFI glue for native TileLang ragged Gated Delta Rule (GDN) v2.

Adapts packed-inference ``ragged_gated_delta_rule_v2`` inputs to the WY-chunked
Tensor-Core prefill + ``Dv``-tiled direct decode TileLang kernels in
``..ragged_gated_delta_rule._impl`` (with a native TileLang warp-cooperative
fallback for tiny / non-aligned ``(d_k, d_v)`` shapes).

Execution stages (zero banned JAX compute calls):

1. ``rgdr_v2_sanitize_meta``: clamps ``query_start_loc`` past ``distribution[2]``
   and sanitizes inactive / out-of-range ``state_indices`` to ``-1`` (slot 0 is
   valid, matching ``_xla_impl_fwd.py`` verbatim).
2. ``rgdr_v2_prep_qkv_gates``: single fused pass performing optional SiLU on
   ``mixed_qkv``, Q/K/V unpacking, GQA head expansion (``n_v // n_kq``),
   float32 ``beta = sigmoid(b)`` and
   ``decay = -exp(A_log) * softplus(a + dt_bias)``, and zeroing invalid-slot /
   padding token rows.
3. Optional ``rgdr_v2_mask_init_state`` (only when ``mask_initial_state=True``
   and ``has_initial_state is not None``): zeroes recurrent state slots in-place
   only for active, non-empty, valid-slot fresh requests.
4. Core recurrence:
   - Pure decode batches (``distribution[0] == distribution[2]``) skip WY chunk
     allocations and execute only the single-launch ``Dv``-tiled direct decode
     kernel via ``ragged_gdr_tilelang(..., chunk_size=1)``.
   - Prefill and mixed batches execute the Hybrid Chunked WY Tensor-Core
     prefill + ``Dv``-tiled direct short-seq decode pipeline via
     ``ragged_gdr_tilelang(..., chunk_size=chunk_size)``.
   - Tiny / unaligned ``(d_k, d_v)`` geometries run ``rgdr_v2_serial`` natively.
"""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ..ragged_gated_delta_rule._impl import ragged_gdr_tilelang
from ._kernel import (
    make_v2_decode_fused_prim_func,
    make_v2_mask_init_state_prim_func,
    make_v2_prep_qkv_gates_prim_func,
    make_v2_sanitize_meta_prim_func,
    make_v2_serial_gdr_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)

_DECODE_FUSED_PRIM_CACHE: dict[tuple, object] = {}
_DECODE_FUSED_FFI_CACHE: dict[tuple, callable] = {}
_SANITIZE_PRIM_CACHE: dict[tuple, object] = {}
_SANITIZE_FFI_CACHE: dict[tuple, callable] = {}
_PREP_PRIM_CACHE: dict[tuple, object] = {}
_PREP_FFI_CACHE: dict[tuple, callable] = {}
_MASK_INIT_PRIM_CACHE: dict[tuple, object] = {}
_MASK_INIT_FFI_CACHE: dict[tuple, callable] = {}
_SERIAL_PRIM_CACHE: dict[tuple, object] = {}
_SERIAL_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _supports_fast_gdr_tilelang(d_k: int, d_v: int) -> bool:
    """Return True when ``(d_k, d_v)`` matches the fast WY + ``Dv``-tiled kernel geometry."""
    dq = int(d_k)
    dv = int(d_v)
    return dq in (8, 16, 32, 64, 128) and (dv in (8, 16, 32) or (dv >= 64 and dv % 64 == 0))


def _get_decode_fused_ffi(
    *,
    num_tokens: int,
    num_slots: int,
    num_requests: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    apply_silu: bool,
    use_qk_l2norm: bool,
    mask_initial_state: bool,
    rt_dtype,
    state_dtype,
):
    """Return cached single-launch mega-fused v2 decode FFI (zero full-pool casts)."""
    nt, ns, nr = int(num_tokens), int(num_slots), int(num_requests)
    hk, hv, dq, dv = int(n_kq), int(n_v), int(d_k), int(d_v)
    preferred_bv = 16 if (nt * hv < 128) else 32
    bsearch_steps = 16 if nr <= 32768 else max(1, (nr + 1).bit_length() + 1)
    swap_grid = nt > 65535
    use_int64 = (ns * hv * dq * dv) >= 2_000_000_000
    prim_key = (
        hk,
        hv,
        dq,
        dv,
        bool(apply_silu),
        bool(use_qk_l2norm),
        bool(mask_initial_state),
        str(jnp.dtype(rt_dtype)),
        str(jnp.dtype(state_dtype)),
        preferred_bv,
        bsearch_steps,
        swap_grid,
        use_int64,
    )
    call_key = (prim_key, nt, ns, nr)
    with _LOCK:
        cached = _DECODE_FUSED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DECODE_FUSED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_v2_decode_fused_prim_func(
                n_kq=hk,
                n_v=hv,
                d_k=dq,
                d_v=dv,
                apply_silu=bool(apply_silu),
                use_qk_l2norm=bool(use_qk_l2norm),
                mask_initial_state=bool(mask_initial_state),
                rt_dtype=rt_dtype,
                state_dtype=state_dtype,
                preferred_bv=preferred_bv,
                bsearch_steps=bsearch_steps,
                swap_grid=swap_grid,
                use_int64_rec_idx=use_int64,
            )
            _DECODE_FUSED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((ns, hv, dq, dv), state_dtype),
                jax.ShapeDtypeStruct((nt, hv * dv), rt_dtype),
            ),
            input_output_aliases={3: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECODE_FUSED_FFI_CACHE[call_key] = ffi
        return ffi


def _get_sanitize_meta_ffi(num_slots: int, num_requests: int):
    """Return cached metadata sanitization FFI (reuses one cubin per ``num_slots``)."""
    prim_key = (int(num_slots),)
    call_key = (int(num_slots), int(num_requests))
    with _LOCK:
        cached = _SANITIZE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SANITIZE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_v2_sanitize_meta_prim_func(num_slots=int(num_slots))
            _SANITIZE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((int(num_requests) + 1,), jnp.int32),
                jax.ShapeDtypeStruct((int(num_requests),), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SANITIZE_FFI_CACHE[call_key] = ffi
        return ffi


def _get_prep_qkv_gates_ffi(
    num_tokens: int,
    num_requests: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    apply_silu: bool,
    dtype,
):
    """Return cached fused QKV + beta/decay prep FFI (reuses one cubin across buckets)."""
    bsearch_steps = 16 if int(num_requests) <= 32768 else max(1, (int(num_requests) + 1).bit_length() + 1)
    dt_str = str(jnp.dtype(dtype))
    prim_key = (int(n_kq), int(n_v), int(d_k), int(d_v), bool(apply_silu), dt_str, bsearch_steps)
    call_key = (prim_key, int(num_tokens), int(num_requests))
    with _LOCK:
        cached = _PREP_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _PREP_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_v2_prep_qkv_gates_prim_func(
                n_kq=int(n_kq),
                n_v=int(n_v),
                d_k=int(d_k),
                d_v=int(d_v),
                apply_silu=bool(apply_silu),
                dtype=dtype,
                bsearch_steps=bsearch_steps,
            )
            _PREP_PRIM_CACHE[prim_key] = prim
        nt, hv, dq, dv = int(num_tokens), int(n_v), int(d_k), int(d_v)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nt, hv, dq), dtype),
                jax.ShapeDtypeStruct((nt, hv, dq), dtype),
                jax.ShapeDtypeStruct((nt, hv, dv), dtype),
                jax.ShapeDtypeStruct((nt, hv), jnp.float32),
                jax.ShapeDtypeStruct((nt, hv), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PREP_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mask_init_state_ffi(num_slots: int, num_requests: int, n_v: int, d_k: int, d_v: int):
    """Return cached in-place initial-state masking FFI (reuses one cubin across buckets)."""
    prim_key = (int(n_v), int(d_k), int(d_v))
    call_key = (prim_key, int(num_slots), int(num_requests))
    with _LOCK:
        cached = _MASK_INIT_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _MASK_INIT_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_v2_mask_init_state_prim_func(
                n_v=int(n_v),
                d_k=int(d_k),
                d_v=int(d_v),
            )
            _MASK_INIT_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(num_slots), int(n_v), int(d_k), int(d_v)), jnp.float32),
            input_output_aliases={0: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _MASK_INIT_FFI_CACHE[call_key] = ffi
        return ffi


def _get_serial_gdr_ffi(
    num_tokens: int,
    num_slots: int,
    num_requests: int,
    num_heads: int,
    d_k: int,
    d_v: int,
    use_qk_l2norm: bool,
    dtype,
):
    """Return cached warp-cooperative fallback GDR FFI for arbitrary ``(d_k, d_v)``."""
    dt_str = str(jnp.dtype(dtype))
    prim_key = (int(num_heads), int(d_k), int(d_v), bool(use_qk_l2norm), dt_str)
    call_key = (prim_key, int(num_tokens), int(num_slots), int(num_requests))
    with _LOCK:
        cached = _SERIAL_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SERIAL_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_v2_serial_gdr_prim_func(
                num_heads=int(num_heads),
                qk_head_dim=int(d_k),
                v_head_dim=int(d_v),
                use_qk_l2norm=bool(use_qk_l2norm),
                dtype=dtype,
            )
            _SERIAL_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((int(num_tokens), int(num_heads), int(d_v)), dtype),
                jax.ShapeDtypeStruct((int(num_slots), int(num_heads), int(d_k), int(d_v)), jnp.float32),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SERIAL_FFI_CACHE[call_key] = ffi
        return ffi


def ragged_gated_delta_rule_v2_tilelang(
    mixed_qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    recurrent_state: jax.Array,
    A_log: jax.Array,
    dt_bias: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    has_initial_state: jax.Array | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    chunk_size: int = 64,
    use_qk_norm_in_gdn: bool = True,
    apply_silu_in_gdr: bool = False,
    mask_initial_state: bool = False,
    runtime_dtype: object | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run packed-inference ragged GDN v2 natively on NVIDIA GPUs via TileLang TVM-FFI.

    Args:
        mixed_qkv: Packed Q/K/V stream of shape ``(num_tokens, 2*n_kq*d_k + n_v*d_v)``.
        b: Pre-sigmoid beta logits, shape ``(num_tokens, n_v)``.
        a: Pre-softplus decay logits, shape ``(num_tokens, n_v)``.
        recurrent_state: Global state pool ``(num_slots, n_v, d_k, d_v)``. Keeps
            its storage dtype in and out.
        A_log: Per-value-head log-decay parameter ``(n_v,)``.
        dt_bias: Per-value-head delta-time bias ``(n_v,)``.
        query_start_loc: CSR cumulative token offsets ``(num_requests + 1,)``.
        state_indices: Per-request state pool slots ``(num_requests,)``.
        distribution: Int32 triple ``(decode_end, prefill_end, total)``.
        has_initial_state: Optional per-request boolean mask ``(num_requests,)``.
        n_kq: Number of key/query heads before GQA expansion.
        n_v: Number of value heads.
        d_k: Per-head key/query dimension.
        d_v: Per-head value dimension.
        chunk_size: Prefill chunk size hint (default 64).
        use_qk_norm_in_gdn: Whether to L2-normalize Q and K before recurrence.
        apply_silu_in_gdr: Whether to apply SiLU to ``mixed_qkv`` before split.
        mask_initial_state: Whether to zero stale slots for fresh requests
            where ``has_initial_state`` is ``False``.
        runtime_dtype: Optional dtype for ``mixed_qkv``, ``a``, ``b``, and
            output activations (defaults to ``mixed_qkv.dtype``).

    Returns:
        Tuple ``(updated_recurrent_state, output)`` where
        ``updated_recurrent_state`` matches ``recurrent_state`` shape and dtype
        and ``output`` has shape ``(num_tokens, n_v * d_v)`` in
        ``runtime_dtype``.
    """
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang ragged_gated_delta_rule_v2 requires `tilelang` and `jax_tvm_ffi`.")

    n_kq = int(n_kq)
    n_v = int(n_v)
    d_k = int(d_k)
    d_v = int(d_v)
    chunk_size = int(chunk_size)

    if n_kq <= 0 or n_v <= 0 or d_k <= 0 or d_v <= 0:
        raise EjkernelRuntimeError(
            f"n_kq, n_v, d_k, and d_v must be positive integers, got n_kq={n_kq}, n_v={n_v}, d_k={d_k}, d_v={d_v}."
        )
    if n_v % n_kq != 0:
        raise EjkernelRuntimeError(f"n_v ({n_v}) must be divisible by n_kq ({n_kq}).")

    key_dim = n_kq * d_k
    expected_mixed_dim = 2 * key_dim + n_v * d_v
    if mixed_qkv.ndim != 2 or int(mixed_qkv.shape[-1]) != expected_mixed_dim:
        raise EjkernelRuntimeError(
            f"mixed_qkv must have shape (num_tokens, {expected_mixed_dim}), got {tuple(mixed_qkv.shape)}."
        )
    if recurrent_state.ndim != 4 or tuple(int(s) for s in recurrent_state.shape[1:]) != (n_v, d_k, d_v):
        raise EjkernelRuntimeError(
            f"recurrent_state must have shape (num_slots, {n_v}, {d_k}, {d_v}), got {tuple(recurrent_state.shape)}."
        )
    if query_start_loc.shape != (state_indices.shape[0] + 1,):
        raise EjkernelRuntimeError(
            f"query_start_loc length ({query_start_loc.shape[0]}) must equal "
            f"state_indices length + 1 ({state_indices.shape[0] + 1})."
        )
    if distribution.shape != (3,):
        raise EjkernelRuntimeError(f"distribution must have shape (3,), got {tuple(distribution.shape)}.")

    rt_dtype = jnp.dtype(mixed_qkv.dtype if runtime_dtype is None else runtime_dtype)
    state_dtype = jnp.dtype(recurrent_state.dtype)
    if rt_dtype not in _SUPPORTED_DTYPES:
        raise EjkernelRuntimeError(
            f"tile-lang ragged_gated_delta_rule_v2 supports float16/bfloat16/float32 activations, got {rt_dtype}."
        )
    if state_dtype not in _SUPPORTED_DTYPES:
        raise EjkernelRuntimeError(
            f"tile-lang ragged_gated_delta_rule_v2 supports float16/bfloat16/float32 state, got {state_dtype}."
        )

    num_tokens = int(mixed_qkv.shape[0])
    num_slots = int(recurrent_state.shape[0])
    num_requests = int(state_indices.shape[0])

    mixed_qkv_rt = mixed_qkv.astype(rt_dtype)
    if num_tokens == 0:
        return recurrent_state, mixed_qkv_rt[:, 2 * key_dim :]
    if num_requests == 0 or num_slots == 0:
        raise EjkernelRuntimeError(
            "ragged_gated_delta_rule_v2 requires non-empty state_indices and recurrent_state when num_tokens > 0."
        )

    b_rt = b.astype(rt_dtype).reshape(num_tokens, n_v)
    a_rt = a.astype(rt_dtype).reshape(num_tokens, n_v)
    A_log_f32 = A_log.astype(jnp.float32)
    dt_bias_f32 = dt_bias.astype(jnp.float32)
    qsl_i32 = query_start_loc.astype(jnp.int32)
    si_i32 = state_indices.astype(jnp.int32)
    dist_i32 = distribution.astype(jnp.int32)
    use_mask_init = bool(mask_initial_state and has_initial_state is not None)
    has_init_i32 = has_initial_state.astype(jnp.int32) if use_mask_init else si_i32

    is_decode_only = dist_i32[0] == dist_i32[2]

    def _decode_branch(st):
        decode_ffi = _get_decode_fused_ffi(
            num_tokens=num_tokens,
            num_slots=num_slots,
            num_requests=num_requests,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            apply_silu=bool(apply_silu_in_gdr),
            use_qk_l2norm=bool(use_qk_norm_in_gdn),
            mask_initial_state=use_mask_init,
            rt_dtype=rt_dtype,
            state_dtype=state_dtype,
        )
        return decode_ffi(
            mixed_qkv_rt,
            b_rt,
            a_rt,
            st,
            A_log_f32,
            dt_bias_f32,
            qsl_i32,
            si_i32,
            dist_i32,
            has_init_i32,
        )

    def _prefill_branch(st):
        sanitize_ffi = _get_sanitize_meta_ffi(num_slots=num_slots, num_requests=num_requests)
        eff_qsl, eff_si = sanitize_ffi(qsl_i32, si_i32, dist_i32)

        prep_ffi = _get_prep_qkv_gates_ffi(
            num_tokens=num_tokens,
            num_requests=num_requests,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            apply_silu=bool(apply_silu_in_gdr),
            dtype=rt_dtype,
        )
        q, k, v, beta, decay = prep_ffi(mixed_qkv_rt, b_rt, a_rt, A_log_f32, dt_bias_f32, eff_qsl, eff_si)

        state_f32 = st.astype(jnp.float32)
        if use_mask_init:
            mask_ffi = _get_mask_init_state_ffi(
                num_slots=num_slots,
                num_requests=num_requests,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
            )
            state_f32 = mask_ffi(state_f32, eff_qsl, eff_si, has_init_i32)

        if _supports_fast_gdr_tilelang(d_k, d_v):
            out, state_f = ragged_gdr_tilelang(
                q,
                k,
                v,
                beta,
                decay,
                state_f32,
                eff_qsl,
                eff_si,
                chunk_size=chunk_size,
                use_qk_l2norm=bool(use_qk_norm_in_gdn),
                l2norm_in_input_dtype=False,
            )
        else:
            serial_ffi = _get_serial_gdr_ffi(
                num_tokens=num_tokens,
                num_slots=num_slots,
                num_requests=num_requests,
                num_heads=n_v,
                d_k=d_k,
                d_v=d_v,
                use_qk_l2norm=bool(use_qk_norm_in_gdn),
                dtype=rt_dtype,
            )
            out, state_f = serial_ffi(q, k, v, beta, decay, state_f32, eff_qsl, eff_si)

        return state_f.astype(state_dtype), out.reshape(num_tokens, n_v * d_v).astype(rt_dtype)

    if max(d_k, d_v) <= 256:
        return jax.lax.cond(is_decode_only, _decode_branch, _prefill_branch, recurrent_state)
    return _prefill_branch(recurrent_state)
