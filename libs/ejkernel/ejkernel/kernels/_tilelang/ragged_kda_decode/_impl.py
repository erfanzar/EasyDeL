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

"""JAX TVM-FFI glue and two-level dynamic cubin caching for TileLang ``ragged_kda_decode``."""

from __future__ import annotations

import threading
import typing as tp

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._kernel import make_ragged_kda_decode_prim_func

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32)})

_DECODE_PRIM_CACHE: dict[tuple, object] = {}
_DECODE_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def unsupported_reason(
    query: tp.Any,
    key: tp.Any,
    value: tp.Any,
    beta: tp.Any,
    decay: tp.Any,
    recurrent_state: tp.Any,
    state_indices: tp.Any | None,
    valid: tp.Any,
    has_initial_state: tp.Any | None,
) -> str | None:
    """Return a short reason if TileLang ``ragged_kda_decode`` cannot run this call, else ``None``."""
    _ = (valid, has_initial_state)
    num_rows, num_heads, head_dim = map(int, query.shape)
    v_dim = int(value.shape[-1])
    num_slots = int(recurrent_state.shape[0])
    if min(num_rows, num_slots, num_heads, head_dim, v_dim) < 1:
        return "TileLang ragged_kda_decode requires positive row, slot, head, and feature counts"
    if max(head_dim, v_dim) > 256:
        return f"head dimensions ({head_dim}, {v_dim}) must be in [1, 256]"
    if num_slots >= 2**31 or num_rows * num_heads >= 2**31:
        return "slot and row-head indices must fit in int32"
    if state_indices is not None and not jnp.issubdtype(jnp.dtype(state_indices.dtype), jnp.integer):
        return f"state_indices must be integral, got {jnp.dtype(state_indices.dtype).name}"
    for arr_dtype in (
        query.dtype,
        key.dtype,
        value.dtype,
        beta.dtype,
        decay.dtype,
        recurrent_state.dtype,
    ):
        if jnp.dtype(arr_dtype) not in _SUPPORTED_DTYPES:
            return f"dtype {jnp.dtype(arr_dtype).name} is not bfloat16, float16 or float32"
    return None


def _get_decode_ffi(
    *,
    num_rows: int,
    num_slots: int,
    num_heads: int,
    head_dim: int,
    v_dim: int,
    q_dtype,
    k_dtype,
    v_dtype,
    beta_dtype,
    decay_dtype,
    state_dtype,
    has_state_indices: bool,
    has_init_mask: bool,
    use_qk_l2norm: bool,
):
    large_batch = (int(num_rows) * int(num_heads)) > 512
    swap_grid = int(num_rows) > 65535
    use_int64_rec_idx = (int(num_slots) * int(num_heads) * int(head_dim) * int(v_dim)) >= 2_000_000_000
    prim_key = (
        int(num_heads),
        int(head_dim),
        int(v_dim),
        bool(large_batch),
        bool(swap_grid),
        bool(use_int64_rec_idx),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        str(jnp.dtype(v_dtype)),
        str(jnp.dtype(beta_dtype)),
        str(jnp.dtype(decay_dtype)),
        str(jnp.dtype(state_dtype)),
        bool(has_state_indices),
        bool(has_init_mask),
        bool(use_qk_l2norm),
    )
    call_key = (prim_key, int(num_rows), int(num_slots))
    with _LOCK:
        cached = _DECODE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DECODE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_kda_decode_prim_func(
                num_slots=int(num_slots),
                num_heads=int(num_heads),
                head_dim=int(head_dim),
                v_dim=int(v_dim),
                q_dtype=q_dtype,
                k_dtype=k_dtype,
                v_dtype=v_dtype,
                beta_dtype=beta_dtype,
                decay_dtype=decay_dtype,
                state_dtype=state_dtype,
                has_state_indices=bool(has_state_indices),
                has_init_mask=bool(has_init_mask),
                use_qk_l2norm=bool(use_qk_l2norm),
                large_batch=bool(large_batch),
                swap_grid=bool(swap_grid),
            )
            _DECODE_PRIM_CACHE[prim_key] = prim
        nr, ns, h, kd, vd = int(num_rows), int(num_slots), int(num_heads), int(head_dim), int(v_dim)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nr, h, vd), jnp.float32),
                jax.ShapeDtypeStruct((ns, h, kd, vd), state_dtype),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECODE_FFI_CACHE[call_key] = ffi
        return ffi


def ragged_kda_decode_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    recurrent_state: jax.Array,
    state_indices: jax.Array | None,
    valid: jax.Array,
    has_initial_state: jax.Array | None = None,
    *,
    use_qk_l2norm: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Execute per-row KDA decode over an in-place aliased state pool via Blackwell TileLang."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang ragged_kda_decode requires `tilelang` + `jax_tvm_ffi`.")

    num_rows, num_heads, head_dim = map(int, query.shape)
    v_dim = int(value.shape[-1])
    num_slots = int(recurrent_state.shape[0])

    valid_i32 = jnp.asarray(valid, dtype=jnp.int32)
    has_si = state_indices is not None
    has_hi = has_initial_state is not None
    si_in = jnp.asarray(state_indices, dtype=jnp.int32) if has_si else valid_i32
    hi_in = jnp.asarray(has_initial_state, dtype=jnp.int32) if has_hi else valid_i32

    ffi = _get_decode_ffi(
        num_rows=num_rows,
        num_slots=num_slots,
        num_heads=num_heads,
        head_dim=head_dim,
        v_dim=v_dim,
        q_dtype=query.dtype,
        k_dtype=key.dtype,
        v_dtype=value.dtype,
        beta_dtype=beta.dtype,
        decay_dtype=decay.dtype,
        state_dtype=recurrent_state.dtype,
        has_state_indices=has_si,
        has_init_mask=has_hi,
        use_qk_l2norm=bool(use_qk_l2norm),
    )
    return ffi(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        si_in,
        valid_i32,
        hi_in,
    )


__all__ = (
    "_get_decode_ffi",
    "ragged_kda_decode_tilelang",
    "unsupported_reason",
)
