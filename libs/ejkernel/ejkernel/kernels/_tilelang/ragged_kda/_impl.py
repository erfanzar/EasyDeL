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

"""JAX TVM-FFI glue for native TileLang ragged per-channel-decay KDA (``ragged_kda``).

Uses two-level caching (``_PRIM_CACHE`` keyed on static model dimensions/flags and
``_FFI_CACHE`` keyed on runtime shapes) paired with ``tilelang_dynamic`` dimensions
so one compiled cubin serves all eSurge ``(num_tokens, num_requests)`` buckets.
Zero banned JAX compute calls appear here or in ``_interface.py``.
"""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.kda_chunk._xla_impl import resolve_precision

from ._kernel import (
    _SHORT_SEQ_THRESHOLD,
    _pick_chunk_block_t,
    make_rkda_build_chunks_prim_func,
    make_rkda_chunk_output_prim_func,
    make_rkda_chunk_output_sm100_tmem_prim_func,
    make_rkda_chunk_state_rec_prim_func,
    make_rkda_chunk_state_rec_sm100_tmem_prim_func,
    make_rkda_chunk_wy_prep_prim_func,
    make_rkda_chunk_wy_prep_sm100_tmem_prim_func,
    make_rkda_classify_batch_prim_func,
    make_rkda_decode_step_prim_func,
    make_rkda_serial_prim_func,
    make_rkda_short_direct_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)


@functools.lru_cache(maxsize=1)
def _get_gpu_compute_capability() -> int | None:
    """Return active NVIDIA GPU compute capability as ``major * 10 + minor`` (e.g. ``103`` for B300)."""
    try:
        if jax.default_backend() != "gpu":
            return None
        devices = jax.devices("gpu")
        if devices:
            cc = getattr(devices[0], "compute_capability", None)
            if cc is not None:
                if isinstance(cc, str) and "." in cc:
                    major, minor = cc.split(".", 1)
                    return int(major) * 10 + int(minor[:1] or 0)
                if isinstance(cc, tuple) and len(cc) >= 2:
                    return int(cc[0]) * 10 + int(cc[1])
                cc_int = round(cc * 10) if isinstance(cc, float) else int(cc)
                if cc_int < 20:
                    cc_int *= 10
                return cc_int
    except Exception:
        pass
    return None


def _is_sm100_tmem_gpu() -> bool:
    """Return True on datacenter Blackwell SM100/SM103 GPUs supporting TMEM + ``tcgen05``."""
    cc = _get_gpu_compute_capability()
    return cc is not None and 100 <= cc < 120


def _can_use_sm100_tmem(block_t: int, k_dim: int, v_dim: int) -> bool:
    """Return True when ``ragged_kda`` chunked prefill qualifies for Blackwell SM100 TMEM + ``tcgen05``."""
    if not _is_sm100_tmem_gpu():
        return False
    return int(block_t) == 64 and int(k_dim) in (64, 128) and int(v_dim) >= 64 and (int(v_dim) % 64) == 0


_CLASSIFY_PRIM_CACHE: dict[tuple, object] = {}
_CLASSIFY_FFI_CACHE: dict[tuple, callable] = {}
_DECODE_STEP_PRIM_CACHE: dict[tuple, object] = {}
_DECODE_STEP_FFI_CACHE: dict[tuple, callable] = {}
_BUILD_PRIM_CACHE: dict[tuple, object] = {}
_BUILD_FFI_CACHE: dict[tuple, callable] = {}
_SHORT_PRIM_CACHE: dict[tuple, object] = {}
_SHORT_FFI_CACHE: dict[tuple, callable] = {}
_WY_PRIM_CACHE: dict[tuple, object] = {}
_WY_FFI_CACHE: dict[tuple, callable] = {}
_STATE_PRIM_CACHE: dict[tuple, object] = {}
_STATE_FFI_CACHE: dict[tuple, callable] = {}
_OUT_PRIM_CACHE: dict[tuple, object] = {}
_OUT_FFI_CACHE: dict[tuple, callable] = {}
_SERIAL_PRIM_CACHE: dict[tuple, object] = {}
_SERIAL_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _supports_fast_rkda_tilelang(k_dim: int, v_dim: int) -> bool:
    """Return True when ``(K, V)`` matches the fast ``Dv``-tiled + WY Tensor-Core geometry."""
    kd = int(k_dim)
    vd = int(v_dim)
    return 32 <= kd <= 128 and kd % 32 == 0 and vd >= 32 and vd % 32 == 0


def _use_chunked_wy(num_tokens: int, num_requests: int, k_dim: int, v_dim: int, chunk_size: int, short_thresh: int):
    """Return True when the Hybrid Chunked WY Tensor-Core prefill pipeline should run."""
    return (
        int(chunk_size) >= 32
        and int(num_tokens) > int(short_thresh)
        and int(num_requests) >= 1
        and _supports_fast_rkda_tilelang(k_dim, v_dim)
    )


def _max_virtual_chunks(num_tokens: int, num_requests: int, block_t: int, short_thresh: int) -> int:
    """Tight mathematical upper bound on virtual chunks for requests with ``lens > short_thresh``."""
    min_long = int(short_thresh) + 1
    k_max = min(int(num_requests), int(num_tokens) // min_long)
    if k_max <= 0:
        return 0
    return max(1, k_max + (int(num_tokens) - k_max) // int(block_t))


def _get_classify_batch_ffi(
    *,
    num_heads: int,
    k_dim: int,
    q_dtype,
):
    prim_key = (int(num_heads), int(k_dim), str(jnp.dtype(q_dtype)))
    call_key = prim_key
    with _LOCK:
        cached = _CLASSIFY_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _CLASSIFY_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rkda_classify_batch_prim_func(
                num_heads=int(num_heads),
                k_dim=int(k_dim),
                q_dtype=q_dtype,
            )
            _CLASSIFY_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((1,), jnp.int32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CLASSIFY_FFI_CACHE[call_key] = ffi
        return ffi


def _get_decode_step_ffi(
    *,
    num_tokens: int,
    num_slots: int,
    num_requests: int,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    use_qk_l2norm: bool,
    has_state_indices: bool,
    has_init_mask: bool,
    has_read_offset: bool,
    q_dtype,
    state_dtype,
):
    large_batch = (int(num_requests) * int(num_heads)) > 512
    swap_grid = int(num_requests) > 65535
    use_int64_rec_idx = (int(num_slots) * int(num_heads) * int(k_dim) * int(v_dim)) >= 2_000_000_000
    prim_key = (
        int(num_heads),
        int(k_dim),
        int(v_dim),
        bool(use_qk_l2norm),
        bool(has_state_indices),
        bool(has_init_mask),
        bool(has_read_offset),
        bool(large_batch),
        bool(swap_grid),
        bool(use_int64_rec_idx),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(state_dtype)),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _DECODE_STEP_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DECODE_STEP_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rkda_decode_step_prim_func(
                num_slots=int(num_slots),
                num_heads=int(num_heads),
                k_dim=int(k_dim),
                v_dim=int(v_dim),
                use_qk_l2norm=bool(use_qk_l2norm),
                has_state_indices=bool(has_state_indices),
                has_init_mask=bool(has_init_mask),
                has_read_offset=bool(has_read_offset),
                q_dtype=q_dtype,
                state_dtype=state_dtype,
                large_batch=bool(large_batch),
                swap_grid=swap_grid,
            )
            _DECODE_STEP_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((int(num_tokens), int(num_heads), int(v_dim)), jnp.float32),
                jax.ShapeDtypeStruct((int(num_slots), int(num_heads), int(k_dim), int(v_dim)), state_dtype),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECODE_STEP_FFI_CACHE[call_key] = ffi
        return ffi


def _get_build_chunks_ffi(
    *,
    num_slots: int,
    num_requests: int,
    num_heads: int,
    k_dim: int,
    block_t: int,
    max_chunks: int,
    short_row_max: int,
    short_thresh: int,
    has_state_indices: bool,
    has_init_mask: bool,
    has_read_offset: bool,
    has_commit_lens: bool,
    q_dtype,
):
    prim_key = (
        int(num_slots),
        int(num_heads),
        int(k_dim),
        int(block_t),
        int(short_row_max),
        int(short_thresh),
        bool(has_state_indices),
        bool(has_init_mask),
        bool(has_read_offset),
        bool(has_commit_lens),
        str(jnp.dtype(q_dtype)),
    )
    call_key = (prim_key, int(num_requests), int(max_chunks))
    with _LOCK:
        cached = _BUILD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _BUILD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rkda_build_chunks_prim_func(
                num_slots=int(num_slots),
                num_heads=int(num_heads),
                k_dim=int(k_dim),
                block_t=int(block_t),
                short_row_max=int(short_row_max),
                short_thresh=int(short_thresh),
                has_state_indices=bool(has_state_indices),
                has_init_mask=bool(has_init_mask),
                has_read_offset=bool(has_read_offset),
                has_commit_lens=bool(has_commit_lens),
                q_dtype=q_dtype,
            )
            _BUILD_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((int(max_chunks), 4), jnp.int32),
                jax.ShapeDtypeStruct((int(num_requests), 8), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BUILD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_short_direct_ffi(
    *,
    num_tokens: int,
    num_slots: int,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    use_qk_l2norm: bool,
    q_dtype,
    state_dtype,
):
    prim_key = (
        int(num_heads),
        int(k_dim),
        int(v_dim),
        bool(use_qk_l2norm),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(state_dtype)),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _SHORT_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SHORT_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rkda_short_direct_prim_func(
                num_heads=int(num_heads),
                k_dim=int(k_dim),
                v_dim=int(v_dim),
                use_qk_l2norm=bool(use_qk_l2norm),
                q_dtype=q_dtype,
                state_dtype=state_dtype,
            )
            _SHORT_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((int(num_tokens), int(num_heads), int(v_dim)), jnp.float32),
                jax.ShapeDtypeStruct((int(num_slots), int(num_heads), int(k_dim), int(v_dim)), state_dtype),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SHORT_FFI_CACHE[call_key] = ffi
        return ffi


def _get_wy_prep_ffi(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    max_chunks: int,
    use_qk_l2norm: bool,
    high_prec: bool,
    q_dtype,
):
    use_sm100 = _can_use_sm100_tmem(block_t, k_dim, v_dim)
    prim_key = (
        int(num_heads),
        int(k_dim),
        int(v_dim),
        int(block_t),
        bool(use_qk_l2norm),
        bool(high_prec),
        str(jnp.dtype(q_dtype)),
        use_sm100,
    )
    call_key = (prim_key, int(max_chunks))
    with _LOCK:
        cached = _WY_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _WY_PRIM_CACHE.get(prim_key)
        if prim is None:
            factory = make_rkda_chunk_wy_prep_sm100_tmem_prim_func if use_sm100 else make_rkda_chunk_wy_prep_prim_func
            prim = factory(
                num_heads=int(num_heads),
                k_dim=int(k_dim),
                v_dim=int(v_dim),
                block_t=int(block_t),
                use_qk_l2norm=bool(use_qk_l2norm),
                high_prec=bool(high_prec),
                q_dtype=q_dtype,
            )
            _WY_PRIM_CACHE[prim_key] = prim
        mid_dtype = jnp.float32 if high_prec else jnp.bfloat16
        mc, h, bt, kd, vd = int(max_chunks), int(num_heads), int(block_t), int(k_dim), int(v_dim)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((mc, h, bt, kd), mid_dtype),
                jax.ShapeDtypeStruct((mc, h, bt, vd), jnp.float32),
                jax.ShapeDtypeStruct((mc, h, bt, kd), jnp.float32),
                jax.ShapeDtypeStruct((mc, h, bt, bt), mid_dtype),
                jax.ShapeDtypeStruct((mc, h, bt, kd), mid_dtype),
                jax.ShapeDtypeStruct((mc, h, bt, kd), mid_dtype),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _WY_FFI_CACHE[call_key] = ffi
        return ffi


def _get_state_rec_ffi(
    *,
    num_slots: int,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    max_chunks: int,
    high_prec: bool,
    state_dtype,
):
    use_sm100 = _can_use_sm100_tmem(block_t, k_dim, v_dim)
    prim_key = (
        int(num_heads),
        int(k_dim),
        int(v_dim),
        int(block_t),
        bool(high_prec),
        str(jnp.dtype(state_dtype)),
        use_sm100,
    )
    call_key = (prim_key, int(num_slots), int(max_chunks))
    with _LOCK:
        cached = _STATE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _STATE_PRIM_CACHE.get(prim_key)
        if prim is None:
            factory = (
                make_rkda_chunk_state_rec_sm100_tmem_prim_func if use_sm100 else make_rkda_chunk_state_rec_prim_func
            )
            prim = factory(
                num_heads=int(num_heads),
                k_dim=int(k_dim),
                v_dim=int(v_dim),
                block_t=int(block_t),
                high_prec=bool(high_prec),
                state_dtype=state_dtype,
            )
            _STATE_PRIM_CACHE[prim_key] = prim
        mid_dtype = jnp.float32 if high_prec else jnp.bfloat16
        ns, mc, h, bt, kd, vd = int(num_slots), int(max_chunks), int(num_heads), int(block_t), int(k_dim), int(v_dim)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((ns, h, kd, vd), state_dtype),
                jax.ShapeDtypeStruct((mc, h, kd, vd), mid_dtype),
                jax.ShapeDtypeStruct((mc, h, bt, vd), mid_dtype),
            ),
            input_output_aliases={5: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_FFI_CACHE[call_key] = ffi
        return ffi


def _get_chunk_out_ffi(
    *,
    num_tokens: int,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    high_prec: bool,
):
    use_sm100 = _can_use_sm100_tmem(block_t, k_dim, v_dim)
    prim_key = (int(num_heads), int(k_dim), int(v_dim), int(block_t), bool(high_prec), use_sm100)
    call_key = (prim_key, int(num_tokens))
    with _LOCK:
        cached = _OUT_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _OUT_PRIM_CACHE.get(prim_key)
        if prim is None:
            factory = make_rkda_chunk_output_sm100_tmem_prim_func if use_sm100 else make_rkda_chunk_output_prim_func
            prim = factory(
                num_heads=int(num_heads),
                k_dim=int(k_dim),
                v_dim=int(v_dim),
                block_t=int(block_t),
                high_prec=bool(high_prec),
            )
            _OUT_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(num_tokens), int(num_heads), int(v_dim)), jnp.float32),
            input_output_aliases={6: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _OUT_FFI_CACHE[call_key] = ffi
        return ffi


def _get_serial_ffi(
    *,
    num_tokens: int,
    num_slots: int,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    use_qk_l2norm: bool,
    q_dtype,
    state_dtype,
):
    prim_key = (
        int(num_heads),
        int(k_dim),
        int(v_dim),
        bool(use_qk_l2norm),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(state_dtype)),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _SERIAL_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SERIAL_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rkda_serial_prim_func(
                num_heads=int(num_heads),
                k_dim=int(k_dim),
                v_dim=int(v_dim),
                use_qk_l2norm=bool(use_qk_l2norm),
                q_dtype=q_dtype,
                state_dtype=state_dtype,
            )
            _SERIAL_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((int(num_tokens), int(num_heads), int(v_dim)), jnp.float32),
                jax.ShapeDtypeStruct((int(num_slots), int(num_heads), int(k_dim), int(v_dim)), state_dtype),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SERIAL_FFI_CACHE[call_key] = ffi
        return ffi


def ragged_kda_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    recurrent_state: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array | None,
    has_initial_state: jax.Array | None = None,
    read_offset: jax.Array | None = None,
    commit_lens: jax.Array | None = None,
    *,
    short_row_max: int = 1,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    precision: str = "highest",
) -> tuple[jax.Array, jax.Array]:
    """Execute post-conv ragged per-channel-decay KDA natively on NVIDIA GPUs via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang ragged_kda requires both `tilelang` and `jax_tvm_ffi`.")

    num_tokens, num_heads, k_dim = (int(x) for x in query.shape)
    v_dim = int(value.shape[-1])
    num_slots = int(recurrent_state.shape[0])
    num_requests = int(query_start_loc.shape[0]) - 1
    state_dtype = recurrent_state.dtype

    if num_tokens == 0:
        return value.astype(jnp.float32), recurrent_state

    # Harmonize Q/K/V dtype to query's dtype (inputs are bf16/fp16/fp32); keep Beta/Decay in fp32.
    q_dtype = query.dtype
    k_in = key if key.dtype == q_dtype else key.astype(q_dtype)
    v_in = value if value.dtype == q_dtype else value.astype(q_dtype)
    beta_f32 = beta.astype(jnp.float32)
    decay_f32 = decay.astype(jnp.float32)
    qsl_i32 = query_start_loc.astype(jnp.int32)

    qsl_head = qsl_i32[:-1]
    has_si = state_indices is not None
    has_hi = has_initial_state is not None
    has_ro = read_offset is not None
    has_cl = commit_lens is not None
    si_in = state_indices.astype(jnp.int32) if has_si else qsl_head
    hi_in = has_initial_state.astype(jnp.int32) if has_hi else qsl_head
    ro_in = read_offset.astype(jnp.int32) if has_ro else qsl_head
    cl_in = commit_lens.astype(jnp.int32) if has_cl else qsl_head

    srm = int(short_row_max)
    short_thresh = max(_SHORT_SEQ_THRESHOLD, srm)
    # Always use FP32 WY intermediates + 3-term BF16 split TC GEMMs: T = (I + A)^{-1}
    # has alternating-sign entries whose 7-bit BF16 truncation introduces ~0.05-0.34
    # error vs XLA's TF32 precision="default", whereas ragged_kda is memory-bound and
    # FP32/3-term TC keeps < 3e-3 exact parity at full speed (and halves cubin compiles).
    _ = resolve_precision(precision)
    high_prec = True

    def _run_decode_step(st: jax.Array) -> tuple[jax.Array, jax.Array]:
        decode_ffi = _get_decode_step_ffi(
            num_tokens=num_tokens,
            num_slots=num_slots,
            num_requests=num_requests,
            num_heads=num_heads,
            k_dim=k_dim,
            v_dim=v_dim,
            use_qk_l2norm=bool(use_qk_l2norm),
            has_state_indices=has_si,
            has_init_mask=has_hi,
            has_read_offset=has_ro,
            q_dtype=q_dtype,
            state_dtype=state_dtype,
        )
        return decode_ffi(query, k_in, v_in, beta_f32, decay_f32, st, qsl_i32, si_in, hi_in, ro_in)

    def _run_general(st: jax.Array) -> tuple[jax.Array, jax.Array]:
        if _use_chunked_wy(num_tokens, num_requests, k_dim, v_dim, int(chunk_size), short_thresh):
            bt = _pick_chunk_block_t(num_tokens, int(chunk_size))
            mc = _max_virtual_chunks(num_tokens, num_requests, bt, short_thresh)
            if mc > 0:
                build_ffi = _get_build_chunks_ffi(
                    num_slots=num_slots,
                    num_requests=num_requests,
                    num_heads=num_heads,
                    k_dim=k_dim,
                    block_t=bt,
                    max_chunks=mc,
                    short_row_max=srm,
                    short_thresh=short_thresh,
                    has_state_indices=has_si,
                    has_init_mask=has_hi,
                    has_read_offset=has_ro,
                    has_commit_lens=has_cl,
                    q_dtype=q_dtype,
                )
                chunk_meta, req_meta = build_ffi(qsl_i32, si_in, hi_in, ro_in, cl_in, query)

                short_ffi = _get_short_direct_ffi(
                    num_tokens=num_tokens,
                    num_slots=num_slots,
                    num_heads=num_heads,
                    k_dim=k_dim,
                    v_dim=v_dim,
                    use_qk_l2norm=bool(use_qk_l2norm),
                    q_dtype=q_dtype,
                    state_dtype=state_dtype,
                )
                out_mid, state_mid = short_ffi(query, k_in, v_in, beta_f32, decay_f32, st, qsl_i32, req_meta)

                wy_ffi = _get_wy_prep_ffi(
                    num_heads=num_heads,
                    k_dim=k_dim,
                    v_dim=v_dim,
                    block_t=bt,
                    max_chunks=mc,
                    use_qk_l2norm=bool(use_qk_l2norm),
                    high_prec=high_prec,
                    q_dtype=q_dtype,
                )
                w_buf, u_buf, g_cs, attn_qk, q_hat, k_hat = wy_ffi(query, k_in, v_in, beta_f32, decay_f32, chunk_meta)

                state_ffi = _get_state_rec_ffi(
                    num_slots=num_slots,
                    num_heads=num_heads,
                    k_dim=k_dim,
                    v_dim=v_dim,
                    block_t=bt,
                    max_chunks=mc,
                    high_prec=high_prec,
                    state_dtype=state_dtype,
                )
                state_f, prev_h, v_new_all = state_ffi(w_buf, u_buf, k_hat, g_cs, req_meta, state_mid)

                out_ffi = _get_chunk_out_ffi(
                    num_tokens=num_tokens,
                    num_heads=num_heads,
                    k_dim=k_dim,
                    v_dim=v_dim,
                    block_t=bt,
                    high_prec=high_prec,
                )
                out = out_ffi(q_hat, g_cs, attn_qk, prev_h, v_new_all, chunk_meta, out_mid)
                return out, state_f

        # Direct-only path (short multi-token rows or unaligned head dimensions).
        build_ffi = _get_build_chunks_ffi(
            num_slots=num_slots,
            num_requests=num_requests,
            num_heads=num_heads,
            k_dim=k_dim,
            block_t=32,
            max_chunks=1,
            short_row_max=srm,
            short_thresh=0,
            has_state_indices=has_si,
            has_init_mask=has_hi,
            has_read_offset=has_ro,
            has_commit_lens=has_cl,
            q_dtype=q_dtype,
        )
        _, req_meta = build_ffi(qsl_i32, si_in, hi_in, ro_in, cl_in, query)

        if _supports_fast_rkda_tilelang(k_dim, v_dim):
            short_ffi = _get_short_direct_ffi(
                num_tokens=num_tokens,
                num_slots=num_slots,
                num_heads=num_heads,
                k_dim=k_dim,
                v_dim=v_dim,
                use_qk_l2norm=bool(use_qk_l2norm),
                q_dtype=q_dtype,
                state_dtype=state_dtype,
            )
            return short_ffi(query, k_in, v_in, beta_f32, decay_f32, st, qsl_i32, req_meta)

        serial_ffi = _get_serial_ffi(
            num_tokens=num_tokens,
            num_slots=num_slots,
            num_heads=num_heads,
            k_dim=k_dim,
            v_dim=v_dim,
            use_qk_l2norm=bool(use_qk_l2norm),
            q_dtype=q_dtype,
            state_dtype=state_dtype,
        )
        return serial_ffi(query, k_in, v_in, beta_f32, decay_f32, st, qsl_i32, req_meta)

    if _supports_fast_rkda_tilelang(k_dim, v_dim):
        if num_tokens == 1:
            return _run_decode_step(recurrent_state)
        classify_ffi = _get_classify_batch_ffi(num_heads=num_heads, k_dim=k_dim, q_dtype=q_dtype)
        is_decode_flag = classify_ffi(qsl_i32, query)
        return jax.lax.cond(is_decode_flag[0] != 0, _run_decode_step, _run_general, recurrent_state)

    return _run_general(recurrent_state)


__all__ = (
    "_get_build_chunks_ffi",
    "_get_chunk_out_ffi",
    "_get_classify_batch_ffi",
    "_get_decode_step_ffi",
    "_get_serial_ffi",
    "_get_short_direct_ffi",
    "_get_state_rec_ffi",
    "_get_wy_prep_ffi",
    "ragged_kda_tilelang",
)
