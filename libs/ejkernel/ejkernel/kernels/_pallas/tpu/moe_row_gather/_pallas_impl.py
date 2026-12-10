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

"""Pallas TPU row gathers for MoE token dispatch and expert-output combine.

A bfloat16 ``[N, H]`` row covers 1/16 of a ``(16, 128)`` tile, and Mosaic only DMAs at tile-aligned offsets of tiled
dimensions, so single rows cannot be fetched from the native layout. The source is first repacked by one streaming
kernel into int32 ``[N * S, 128]`` (``S = packed_rows(H)``, rounded up to a multiple of 8 so each row occupies whole
``(8, 128)`` int32 tiles): each paired row holds two 128-lane column blocks (low and high 16 bits), an odd multiple of
128 places its trailing 128 columns in the low 16 bits of one additional row, and any remaining rows up to ``S`` are
unused tile-alignment padding. When ``H`` is a multiple of 2048, ``S == H / 256`` with zero padding. The gather kernels
put every row copy of a grid step in flight on one DMA semaphore, wait once, unpack with strided sublane loads and
write the native bfloat16 layout.

Sparse gather-sum (``skip_negative``, e.g. one tensor-parallel shard's routes with ~1/tp of the slots live) visits only
the live slots; see :func:`gather_sum_rows`.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
I32 = jnp.int32
LANES = 128
SUBLANES = 8
INDEX_BLOCK = SUBLANES * LANES
"""Rows per gather step: SMEM index blocks are ``(rows / 128, 128)`` and need ``rows / 128`` to be a multiple of 8."""
COMPUTE_ROWS = 128
DEFAULT_VMEM_LIMIT = 64 * 2**20
VMEM_BUDGET = 48 * 2**20
LIVE_WAIT_ROWS = 64
"""Row copies retired per semaphore wait in the sparse (``skip_negative``) gather-sum."""
LIVE_ISSUE_UNROLL = 32
"""Row copies issued per unrolled group in the sparse gather-sum (divides 128, so a group shares one list row)."""
_PACK_BLOCKS = (256, 128, 64, 32, 16)


def _bf16_data_rows(hidden: int) -> int:
    """Active int32 ``(·, 128)`` rows holding ``hidden`` bfloat16 columns (two per word, optional 128-col tail)."""
    return -(-hidden // (2 * LANES))


def packed_rows(hidden: int) -> int:
    """int32 ``(·, 128)`` rows holding one packed bfloat16 row of width ``hidden``: a multiple of 8 (whole tiles)."""
    return -(-_bf16_data_rows(hidden) // SUBLANES) * SUBLANES


def _pack_block(n: int) -> int | None:
    return next((tb for tb in _PACK_BLOCKS if n % tb == 0), None)


def _source_reason(shape: tuple[int, ...], dtype) -> str | None:
    if len(shape) != 2:
        return f"rank-{len(shape)} source (needs [rows, hidden])"
    if jnp.dtype(dtype) != jnp.bfloat16:
        return f"dtype {jnp.dtype(dtype).name} (needs bfloat16)"
    n, h = shape
    if h <= 0 or h % LANES:
        return f"hidden size {h} is not a positive multiple of {LANES}"
    if _pack_block(n) is None:
        return f"{n} source rows is not a multiple of {_PACK_BLOCKS[-1]}"
    return None


def gather_unsupported_reason(src_shape, dtype, rows: int, *, has_dot: bool = False) -> str | None:
    """Why :func:`gather_rows` cannot run these shapes (``None`` when it can)."""
    reason = _source_reason(tuple(src_shape), dtype)
    if reason is not None:
        return reason
    n, h = src_shape
    if rows <= 0 or rows % INDEX_BLOCK:
        return f"{rows} gathered rows is not a positive multiple of {INDEX_BLOCK}"
    if n < INDEX_BLOCK:
        return f"{n} source rows is fewer than {INDEX_BLOCK}"
    sub = packed_rows(h)
    need = INDEX_BLOCK * sub * LANES * 4 + INDEX_BLOCK * h * 2 * (2 + (2 if has_dot else 0))
    if need > VMEM_BUDGET:
        return f"a {INDEX_BLOCK}-row step needs {need >> 20} MiB of VMEM (budget {VMEM_BUDGET >> 20} MiB)"
    return None


def gather_sum_block_tokens(k: int) -> int:
    """Tokens per gather-sum step: ``tokens * k`` a multiple of :data:`INDEX_BLOCK` and tokens a multiple of 16."""
    tb = INDEX_BLOCK // math.gcd(k, INDEX_BLOCK)
    return tb * 16 // math.gcd(tb, 16)


def gather_sum_unsupported_reason(src_shape, dtype, tokens: int, k: int, out_dtype=None) -> str | None:
    """Why :func:`gather_sum_rows` cannot run these shapes (``None`` when it can)."""
    reason = _source_reason(tuple(src_shape), dtype)
    if reason is not None:
        return reason
    if k <= 0:
        return f"k must be positive, got {k}"
    m, h = src_shape
    tb = gather_sum_block_tokens(k)
    if tokens <= 0 or tokens % tb:
        return f"{tokens} tokens is not a positive multiple of {tb}"
    if m < tb * k:
        return f"{m} source rows is fewer than {tb * k}"
    sub = packed_rows(h)
    need = tb * k * sub * LANES * 4 + 2 * tb * h * jnp.dtype(out_dtype or dtype).itemsize
    if need > VMEM_BUDGET:
        return f"a {tb}-token step needs {need >> 20} MiB of VMEM (budget {VMEM_BUDGET >> 20} MiB)"
    return None


def _unpack_lo(words):
    return lax.bitcast_convert_type(lax.shift_left(words, jnp.int32(16)), F32)


def _unpack(words):
    return _unpack_lo(words), lax.bitcast_convert_type(words & jnp.int32(-65536), F32)


def _clamped_index(idx_ref, j, n_src: int):
    row = idx_ref[lax.div(j, LANES), lax.rem(j, LANES)]
    return jnp.minimum(jnp.maximum(row, 0), n_src - 1)


# ------------------------------------------------------------------------------------------------------------- pack
def _pack_kernel(x_ref, o_ref, *, block, sub, pairs, has_tail):
    # bf16 -> f32 is exact (f32 bits = bf16 bits << 16).
    half = pairs * LANES
    for a in range(pairs):
        lo = lax.bitcast_convert_type(x_ref[:, a * LANES : (a + 1) * LANES].astype(F32), I32)
        hi = lax.bitcast_convert_type(x_ref[:, half + a * LANES : half + (a + 1) * LANES].astype(F32), I32)
        o_ref[pl.ds(a, block, stride=sub), :] = lax.shift_right_logical(lo, jnp.int32(16)) | (hi & jnp.int32(-65536))
    if has_tail:
        tail_col = 2 * half
        lo = lax.bitcast_convert_type(x_ref[:, tail_col : tail_col + LANES].astype(F32), I32)
        o_ref[pl.ds(pairs, block, stride=sub), :] = lax.shift_right_logical(lo, jnp.int32(16))


def _pack_valid_pipelined_kernel(
    valid_ref,
    x_hbm,
    o_hbm,
    x_buf,
    o_buf,
    sem_in,
    sem_out,
    *,
    block,
    sub,
    pairs,
    has_tail,
    n_blocks,
):
    """Double-buffered, 2-core Megacore-pipelined pack visiting only blocks covering ``[0, valid_rows)``."""
    core = pl.program_id(0)
    n_cores = pl.num_programs(0)
    valid_n = jnp.maximum(valid_ref[0], 0)
    n_active = jnp.minimum(lax.div(valid_n + block - 1, block), n_blocks)
    per_core = lax.div(n_active + n_cores - 1, n_cores)
    start_b = jnp.minimum(core * per_core, n_active)
    end_b = jnp.minimum(start_b + per_core, n_active)
    count = end_b - start_b

    @pl.when(count > 0)
    def _run():
        b0 = start_b * block
        pltpu.make_async_copy(x_hbm.at[pl.ds(pl.multiple_of(b0, block), block)], x_buf.at[0], sem_in.at[0]).start()

        def step(k, _):
            cur = k & 1
            nxt = cur ^ 1
            b_cur = start_b + k

            @pl.when(k + 1 < count)
            def _pf():
                b_nxt = (b_cur + 1) * block
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(pl.multiple_of(b_nxt, block), block)], x_buf.at[nxt], sem_in.at[nxt]
                ).start()

            pltpu.make_async_copy(
                x_hbm.at[pl.ds(pl.multiple_of(b_cur * block, block), block)], x_buf.at[cur], sem_in.at[cur]
            ).wait()

            @pl.when(k >= 2)
            def _wait_prev_out():
                b_prev2 = (b_cur - 2) * block * sub
                pltpu.make_async_copy(
                    o_buf.at[cur],
                    o_hbm.at[pl.ds(pl.multiple_of(b_prev2, block * sub), block * sub)],
                    sem_out.at[cur],
                ).wait()

            _pack_kernel(x_buf.at[cur], o_buf.at[cur], block=block, sub=sub, pairs=pairs, has_tail=has_tail)
            pltpu.make_async_copy(
                o_buf.at[cur],
                o_hbm.at[pl.ds(pl.multiple_of(b_cur * block * sub, block * sub), block * sub)],
                sem_out.at[cur],
            ).start()
            return 0

        lax.fori_loop(0, count, step, 0)
        last1 = count - 1
        s1 = last1 & 1
        pltpu.make_async_copy(
            o_buf.at[s1],
            o_hbm.at[pl.ds(pl.multiple_of((start_b + last1) * block * sub, block * sub), block * sub)],
            sem_out.at[s1],
        ).wait()

        @pl.when(count >= 2)
        def _drain2():
            last2 = count - 2
            s2 = last2 & 1
            pltpu.make_async_copy(
                o_buf.at[s2],
                o_hbm.at[pl.ds(pl.multiple_of((start_b + last2) * block * sub, block * sub), block * sub)],
                sem_out.at[s2],
            ).wait()


def pack_rows(
    x: jax.Array,
    *,
    valid_rows: jax.Array | None = None,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
    """bfloat16 ``[N, H]`` -> int32 ``[N * S, 128]`` (``S = packed_rows(H)``, a multiple of 8).

    Row ``i`` occupies packed rows ``[i * S, (i + 1) * S)``. With ``P = H // 256`` paired rows, row ``a < P`` holds
    column ``a * 128 + l`` (low 16 bits) and column ``P * 128 + a * 128 + l`` (high 16 bits); when ``H`` is an odd
    multiple of 128, row ``P`` holds the trailing 128 columns ``2 * P * 128 + l`` in its low 16 bits. Remaining rows
    up to ``S`` are tile-alignment padding and never read. When ``H`` is a multiple of 2048, ``S == H // 256`` and
    this matches the unpadded ``pack_rows_paired(x, H)`` layout bit for bit.

    When ``valid_rows`` is provided (scalar int32), only blocks covering rows ``[0, valid_rows)`` are read and
    packed (using double-buffered Megacore DMAs); packed rows past ``ceil(valid_rows / block) * block`` are left
    untouched in HBM.
    """
    n, h = x.shape
    sub, block = packed_rows(h), _pack_block(n)
    pairs = h // (2 * LANES)
    has_tail = bool((h // LANES) % 2)
    vmem_limit = int(vmem_limit_bytes or DEFAULT_VMEM_LIMIT)
    if valid_rows is not None and 2 * (block * h * 2 + block * sub * LANES * 4) <= VMEM_BUDGET:
        vr = jnp.asarray(valid_rows, dtype=I32).reshape(1)
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(2,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, block, h), x.dtype),
                pltpu.VMEM((2, block * sub, LANES), I32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        )
        return pl.pallas_call(
            functools.partial(
                _pack_valid_pipelined_kernel,
                block=block,
                sub=sub,
                pairs=pairs,
                has_tail=has_tail,
                n_blocks=n // block,
            ),
            grid_spec=grid_spec,
            out_shape=jax.ShapeDtypeStruct((n * sub, LANES), I32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=vmem_limit),
            name=f"moe_row_pack_valid_b{block}",
        )(vr, x)
    return pl.pallas_call(
        functools.partial(_pack_kernel, block=block, sub=sub, pairs=pairs, has_tail=has_tail),
        grid=(n // block,),
        in_specs=[pl.BlockSpec((block, h), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((block * sub, LANES), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((n * sub, LANES), I32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=vmem_limit),
        name=f"moe_row_pack_b{block}",
    )(x)


# ----------------------------------------------------------------------------------------------------------- gather
def _gather_kernel(idx_ref, *refs, block, sub, pairs, has_tail, n_src, has_scale, has_dot):
    it = iter(refs)
    src_hbm = next(it)
    scale_ref = next(it) if has_scale else None
    dot_in = next(it) if has_dot else None
    out_ref = next(it)
    dot_out = next(it) if has_dot else None
    buf, sem = next(it), next(it)

    def issue(j, carry):
        row = _clamped_index(idx_ref, j, n_src)
        pltpu.make_async_copy(
            src_hbm.at[pl.ds(pl.multiple_of(row * sub, sub), sub)],
            buf.at[pl.ds(pl.multiple_of(j * sub, sub), sub)],
            sem,
        ).start()
        return carry

    lax.fori_loop(0, block, issue, 0, unroll=8)
    # One descriptor covering the whole buffer: its byte count equals the `block` row copies signalled.
    pltpu.make_async_copy(src_hbm.at[pl.ds(0, block * sub)], buf, sem).wait()
    half = pairs * LANES
    for c in range(block // COMPUTE_ROWS):
        r0, r1 = c * COMPUTE_ROWS, (c + 1) * COMPUTE_ROWS
        factor = scale_ref[r0:r1, :] if has_scale else None
        acc = None
        for a in range(pairs):
            lo, hi = _unpack(buf[pl.ds(r0 * sub + a, COMPUTE_ROWS, stride=sub), :])
            cols_lo = slice(a * LANES, (a + 1) * LANES)
            cols_hi = slice(half + a * LANES, half + (a + 1) * LANES)
            if has_dot:
                term = lo * dot_in[r0:r1, cols_lo].astype(F32) + hi * dot_in[r0:r1, cols_hi].astype(F32)
                acc = term if acc is None else acc + term
            if has_scale:
                lo, hi = lo * factor, hi * factor
            if jnp.issubdtype(out_ref.dtype, jnp.integer):
                # Integer-valued rows (e.g. int8 codes carried as bfloat16): f32 -> int32 -> int8 is exact.
                lo, hi = lo.astype(I32), hi.astype(I32)
            out_ref[r0:r1, cols_lo] = lo.astype(out_ref.dtype)
            out_ref[r0:r1, cols_hi] = hi.astype(out_ref.dtype)
        if has_tail:
            lo = _unpack_lo(buf[pl.ds(r0 * sub + pairs, COMPUTE_ROWS, stride=sub), :])
            cols_tail = slice(2 * half, 2 * half + LANES)
            if has_dot:
                term = lo * dot_in[r0:r1, cols_tail].astype(F32)
                acc = term if acc is None else acc + term
            if has_scale:
                lo = lo * factor
            if jnp.issubdtype(out_ref.dtype, jnp.integer):
                lo = lo.astype(I32)
            out_ref[r0:r1, cols_tail] = lo.astype(out_ref.dtype)
        if has_dot:
            dot_out[r0:r1, :] = jnp.sum(acc, axis=1, keepdims=True)


def _gather_valid_pipelined_kernel(
    valid_ref,
    idx_hbm,
    src_hbm,
    out_hbm,
    idx_smem,
    buf,
    out_vmem,
    sem_idx,
    sem_in,
    sem_out,
    *,
    block,
    sub,
    pairs,
    has_tail,
    n_src,
    n_blocks,
):
    """Double-buffered, 2-core Megacore-pipelined gather visiting only blocks covering ``[0, valid_rows)``."""
    core = pl.program_id(0)
    n_cores = pl.num_programs(0)
    valid_n = jnp.maximum(valid_ref[0], 0)
    n_active = jnp.minimum(lax.div(valid_n + block - 1, block), n_blocks)
    per_core = lax.div(n_active + n_cores - 1, n_cores)
    start_b = jnp.minimum(core * per_core, n_active)
    end_b = jnp.minimum(start_b + per_core, n_active)
    count = end_b - start_b
    max_src = jnp.maximum(jnp.minimum(valid_n, n_src) - 1, 0)
    idx_rows_per_blk = block // LANES

    @pl.when(count > 0)
    def _run():
        def issue_block(b_idx, slot):
            idx_slice = idx_hbm.at[pl.ds(pl.multiple_of(b_idx * idx_rows_per_blk, idx_rows_per_blk), idx_rows_per_blk)]
            pltpu.make_async_copy(idx_slice, idx_smem.at[slot], sem_idx).start()
            pltpu.make_async_copy(idx_slice, idx_smem.at[slot], sem_idx).wait()

            def issue_row(j, carry):
                row = idx_smem[slot, lax.div(j, LANES), lax.rem(j, LANES)]
                row = jnp.minimum(jnp.maximum(row, 0), max_src)
                pltpu.make_async_copy(
                    src_hbm.at[pl.ds(pl.multiple_of(row * sub, sub), sub)],
                    buf.at[slot, pl.ds(pl.multiple_of(j * sub, sub), sub)],
                    sem_in.at[slot],
                ).start()
                return carry

            lax.fori_loop(0, block, issue_row, 0, unroll=8)

        issue_block(start_b, 0)

        def step(k, _):
            cur = k & 1
            nxt = cur ^ 1
            b_cur = start_b + k

            @pl.when(k + 1 < count)
            def _pf():
                issue_block(b_cur + 1, nxt)

            pltpu.make_async_copy(src_hbm.at[pl.ds(0, block * sub)], buf.at[cur], sem_in.at[cur]).wait()

            @pl.when(k >= 2)
            def _wait_out():
                pltpu.make_async_copy(
                    out_vmem.at[cur],
                    out_hbm.at[pl.ds(pl.multiple_of((b_cur - 2) * block, block), block)],
                    sem_out.at[cur],
                ).wait()

            half = pairs * LANES
            for c in range(block // COMPUTE_ROWS):
                r0, r1 = c * COMPUTE_ROWS, (c + 1) * COMPUTE_ROWS
                for a in range(pairs):
                    lo, hi = _unpack(buf[cur, pl.ds(r0 * sub + a, COMPUTE_ROWS, stride=sub), :])
                    out_vmem[cur, r0:r1, a * LANES : (a + 1) * LANES] = lo.astype(out_vmem.dtype)
                    out_vmem[cur, r0:r1, half + a * LANES : half + (a + 1) * LANES] = hi.astype(out_vmem.dtype)
                if has_tail:
                    lo = _unpack_lo(buf[cur, pl.ds(r0 * sub + pairs, COMPUTE_ROWS, stride=sub), :])
                    out_vmem[cur, r0:r1, 2 * half : 2 * half + LANES] = lo.astype(out_vmem.dtype)

            pltpu.make_async_copy(
                out_vmem.at[cur],
                out_hbm.at[pl.ds(pl.multiple_of(b_cur * block, block), block)],
                sem_out.at[cur],
            ).start()
            return 0

        lax.fori_loop(0, count, step, 0)
        last1 = count - 1
        s1 = last1 & 1
        pltpu.make_async_copy(
            out_vmem.at[s1],
            out_hbm.at[pl.ds(pl.multiple_of((start_b + last1) * block, block), block)],
            sem_out.at[s1],
        ).wait()

        @pl.when(count >= 2)
        def _drain2():
            last2 = count - 2
            s2 = last2 & 1
            pltpu.make_async_copy(
                out_vmem.at[s2],
                out_hbm.at[pl.ds(pl.multiple_of((start_b + last2) * block, block), block)],
                sem_out.at[s2],
            ).wait()


def gather_rows(
    x: jax.Array,
    indices: jax.Array,
    scale: jax.Array | None = None,
    dot_with: jax.Array | None = None,
    *,
    out_dtype=None,
    valid_rows: jax.Array | None = None,
    vmem_limit_bytes: int | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """``out[i] = scale[i] * x[indices[i]]`` and ``dot[i] = <x[indices[i]], dot_with[i]>`` by per-row DMA.

    ``out_dtype`` int8 (no ``scale``) writes integer-valued source rows (int8 codes carried as bfloat16) as int8
    directly, bit for bit ``x[indices].astype(int8)``. Shapes must satisfy :func:`gather_unsupported_reason`.

    When ``valid_rows`` is given (scalar int32), both source and output are prefix-bounded to ``[0, valid_rows)``:
    only ``x[:valid_rows]`` is read, ``indices`` is clamped to ``[0, max(min(valid_rows, src_rows) - 1, 0)]``, and
    output rows at or past ``valid_rows`` are left unspecified (skipping HBM reads and writes for inactive tail
    blocks on TPU when ``scale`` and ``dot_with`` are ``None``).
    """
    n, h = x.shape
    rows = indices.shape[0]
    block, sub = INDEX_BLOCK, packed_rows(h)
    pairs = h // (2 * LANES)
    has_tail = bool((h // LANES) % 2)
    has_scale, has_dot = scale is not None, dot_with is not None
    out_dtype = jnp.dtype(out_dtype or x.dtype)
    if out_dtype not in (jnp.dtype(x.dtype), jnp.dtype(jnp.int8)) or (out_dtype == jnp.int8 and has_scale):
        raise ValueError(f"out_dtype {out_dtype} unsupported (x.dtype, or int8 without scale)")
    vmem_limit = int(vmem_limit_bytes or DEFAULT_VMEM_LIMIT)

    pipelined_need = 2 * (block * sub * LANES * 4 + block * h * out_dtype.itemsize)
    if (
        valid_rows is not None
        and not has_scale
        and not has_dot
        and out_dtype == jnp.dtype(x.dtype)
        and pipelined_need <= VMEM_BUDGET
    ):
        vr = jnp.asarray(valid_rows, dtype=I32).reshape(1)
        packed = pack_rows(x, valid_rows=valid_rows, vmem_limit_bytes=vmem_limit_bytes)
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(2,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.SMEM((2, block // LANES, LANES), I32),
                pltpu.VMEM((2, block * sub, LANES), I32),
                pltpu.VMEM((2, block, h), out_dtype),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        )
        out = pl.pallas_call(
            functools.partial(
                _gather_valid_pipelined_kernel,
                block=block,
                sub=sub,
                pairs=pairs,
                has_tail=has_tail,
                n_src=n,
                n_blocks=rows // block,
            ),
            grid_spec=grid_spec,
            out_shape=jax.ShapeDtypeStruct((rows, h), out_dtype),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=vmem_limit),
            name="moe_row_gather_valid",
        )(vr, indices.astype(I32).reshape(rows // LANES, LANES), packed)
        return out, None

    if valid_rows is not None:
        max_src = jnp.maximum(jnp.minimum(jnp.asarray(valid_rows, dtype=I32), n) - 1, 0)
        indices = jnp.minimum(jnp.maximum(indices.astype(I32), 0), max_src)

    in_specs = [
        pl.BlockSpec((block // LANES, LANES), lambda i: (i, 0), memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    args = [indices.astype(I32).reshape(rows // LANES, LANES), pack_rows(x, vmem_limit_bytes=vmem_limit_bytes)]
    if has_scale:
        in_specs.append(pl.BlockSpec((block, 1), lambda i: (i, 0)))
        args.append(scale.astype(F32).reshape(rows, 1))
    if has_dot:
        in_specs.append(pl.BlockSpec((block, h), lambda i: (i, 0)))
        args.append(dot_with)
    out_specs = [pl.BlockSpec((block, h), lambda i: (i, 0))]
    out_shape = [jax.ShapeDtypeStruct((rows, h), out_dtype)]
    if has_dot:
        out_specs.append(pl.BlockSpec((block, 1), lambda i: (i, 0)))
        out_shape.append(jax.ShapeDtypeStruct((rows, 1), F32))
    res = pl.pallas_call(
        functools.partial(
            _gather_kernel,
            block=block,
            sub=sub,
            pairs=pairs,
            has_tail=has_tail,
            n_src=n,
            has_scale=has_scale,
            has_dot=has_dot,
        ),
        grid=(rows // block,),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=[pltpu.VMEM((block * sub, LANES), I32), pltpu.SemaphoreType.DMA(())],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=vmem_limit),
        name=f"moe_row_gather_s{int(has_scale)}_d{int(has_dot)}" + ("_i8" if out_dtype == jnp.int8 else ""),
    )(*args)
    return (res[0], res[1][:, 0]) if has_dot else (res[0], None)


# ------------------------------------------------------------------------------------------- quantized row gather
_QPACK_BLOCKS = (256, 128, 64, 32)
"""Pack row blocks for int8 sources (int8 tiles hold 32 rows)."""


def _quantized_code_rows(hidden: int) -> int:
    """Active int32 ``(·, 128)`` rows holding ``hidden`` int8 codes (four 128-lane chunks per row)."""
    return -(-hidden // (4 * LANES))


def quantized_packed_rows(hidden: int) -> int:
    """int32 ``(·, 128)`` rows of one packed int8 row of width ``hidden`` plus its scale: a multiple of 8 (one tile)."""
    return -(-(_quantized_code_rows(hidden) + 1) // SUBLANES) * SUBLANES


def quantized_gather_unsupported_reason(src_shape, dtype, scale_shape, scale_dtype, rows: int) -> str | None:
    """Why :func:`gather_quantized_rows` cannot run these shapes (``None`` when it can)."""
    if len(src_shape) != 2:
        return f"rank-{len(src_shape)} codes (needs [rows, hidden])"
    if jnp.dtype(dtype) != jnp.int8:
        return f"codes dtype {jnp.dtype(dtype).name} (needs int8)"
    n, h = src_shape
    if tuple(scale_shape) != (n,) or jnp.dtype(scale_dtype) != jnp.float32:
        return f"scale must be float32 [{n}], got {jnp.dtype(scale_dtype).name} {tuple(scale_shape)}"
    if h <= 0 or h % LANES:
        return f"hidden size {h} is not a positive multiple of {LANES}"
    if next((tb for tb in _QPACK_BLOCKS if n % tb == 0), None) is None:
        return f"{n} source rows is not a multiple of {_QPACK_BLOCKS[-1]}"
    if rows <= 0 or rows % INDEX_BLOCK:
        return f"{rows} gathered rows is not a positive multiple of {INDEX_BLOCK}"
    if n < INDEX_BLOCK:
        return f"{n} source rows is fewer than {INDEX_BLOCK}"
    need = INDEX_BLOCK * quantized_packed_rows(h) * LANES * 4 + 2 * INDEX_BLOCK * h
    if need > VMEM_BUDGET:
        return f"a {INDEX_BLOCK}-row step needs {need >> 20} MiB of VMEM (budget {VMEM_BUDGET >> 20} MiB)"
    return None


def _pack_quantized_kernel(c_ref, s_ref, o_ref, *, block, sub, n_chunks):
    # Rows 0 .. full_quads - 1 pack four 128-lane code chunks into bytes 0..3; an optional remainder row packs the
    # final 1..3 chunks into bytes 0..rem-1, and row `code_rows` holds the scale bits (in every lane).
    full_quads, rem_chunks = divmod(n_chunks, 4)
    code_rows = full_quads + int(rem_chunks > 0)
    for a in range(full_quads):
        word = None
        for b in range(4):
            col = (b * full_quads + a) * LANES
            byte = c_ref[:, col : col + LANES].astype(I32) & jnp.int32(255)
            byte = lax.shift_left(byte, jnp.int32(8 * b)) if b else byte
            word = byte if word is None else word | byte
        o_ref[pl.ds(a, block, stride=sub), :] = word
    if rem_chunks:
        word = None
        base_col = 4 * full_quads * LANES
        for b in range(rem_chunks):
            col = base_col + b * LANES
            byte = c_ref[:, col : col + LANES].astype(I32) & jnp.int32(255)
            byte = lax.shift_left(byte, jnp.int32(8 * b)) if b else byte
            word = byte if word is None else word | byte
        o_ref[pl.ds(full_quads, block, stride=sub), :] = word
    # Scale bits arrive as int32 (bitcast in XLA): no f32 value passes through the vector unit (denormals stay exact).
    o_ref[pl.ds(code_rows, block, stride=sub), :] = jnp.broadcast_to(s_ref[...], (block, LANES))


def pack_quantized_rows(codes: jax.Array, scale: jax.Array, *, vmem_limit_bytes: int | None = None) -> jax.Array:
    """int8 ``[N, H]`` codes + f32 ``[N]`` scales -> int32 ``[N * S, 128]`` (``S = quantized_packed_rows(H)``).

    Row ``i`` occupies packed rows ``[i * S, (i + 1) * S)``: rows ``0 .. ceil(H / 512) - 1`` hold its codes up to four
    128-lane chunks per word, row ``ceil(H / 512)`` its scale's bits (in every lane); the remaining rows are padding
    and never read.
    """
    n, h = codes.shape
    sub, block = quantized_packed_rows(h), next(tb for tb in _QPACK_BLOCKS if n % tb == 0)
    return pl.pallas_call(
        functools.partial(_pack_quantized_kernel, block=block, sub=sub, n_chunks=h // LANES),
        grid=(n // block,),
        in_specs=[pl.BlockSpec((block, h), lambda i: (i, 0)), pl.BlockSpec((block, 1), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((block * sub, LANES), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((n * sub, LANES), I32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=int(vmem_limit_bytes or DEFAULT_VMEM_LIMIT)
        ),
        name=f"moe_row_pack_q_b{block}",
    )(codes, lax.bitcast_convert_type(scale.astype(F32), I32).reshape(n, 1))


def _gather_quantized_kernel(idx_ref, src_hbm, out_ref, scale_ref, buf, sem, *, block, sub, n_chunks, n_src):
    def issue(j, carry):
        row = _clamped_index(idx_ref, j, n_src)
        pltpu.make_async_copy(
            src_hbm.at[pl.ds(pl.multiple_of(row * sub, sub), sub)],
            buf.at[pl.ds(pl.multiple_of(j * sub, sub), sub)],
            sem,
        ).start()
        return carry

    lax.fori_loop(0, block, issue, 0, unroll=8)
    # One descriptor covering the whole buffer: its byte count equals the `block` row copies signalled.
    pltpu.make_async_copy(src_hbm.at[pl.ds(0, block * sub)], buf, sem).wait()
    full_quads, rem_chunks = divmod(n_chunks, 4)
    code_rows = full_quads + int(rem_chunks > 0)
    for c in range(block // COMPUTE_ROWS):
        r0, r1 = c * COMPUTE_ROWS, (c + 1) * COMPUTE_ROWS
        for a in range(full_quads):
            words = buf[pl.ds(r0 * sub + a, COMPUTE_ROWS, stride=sub), :]
            for b in range(4):
                # Byte b, sign-extended: exactly the packed int8 code.
                byte = lax.shift_right_arithmetic(lax.shift_left(words, jnp.int32(24 - 8 * b)), jnp.int32(24))
                col = (b * full_quads + a) * LANES
                out_ref[r0:r1, col : col + LANES] = byte.astype(out_ref.dtype)
        if rem_chunks:
            words = buf[pl.ds(r0 * sub + full_quads, COMPUTE_ROWS, stride=sub), :]
            base_col = 4 * full_quads * LANES
            for b in range(rem_chunks):
                byte = lax.shift_right_arithmetic(lax.shift_left(words, jnp.int32(24 - 8 * b)), jnp.int32(24))
                col = base_col + b * LANES
                out_ref[r0:r1, col : col + LANES] = byte.astype(out_ref.dtype)
        # Scale bits stay int32 in the kernel (bitcast to f32 in XLA): subnormal scales are not flushed.
        scale_ref[r0:r1, :] = buf[pl.ds(r0 * sub + code_rows, COMPUTE_ROWS, stride=sub), :][:, :1]


def gather_quantized_rows(
    codes: jax.Array, scale: jax.Array, indices: jax.Array, *, vmem_limit_bytes: int | None = None
) -> tuple[jax.Array, jax.Array]:
    """``(codes[indices], scale[indices])`` for int8 ``[N, H]`` codes and f32 ``[N]`` scales by one DMA per row.

    Each row's scale travels in the same packed slot as its codes (:func:`pack_quantized_rows`), so the scales cost no
    second gather. Pure bit movement: bit for bit ``jnp.take`` of both (indices clamped to range), except that a
    subnormal scale is flushed to zero on TPU (measured on v5p); the row quantization never produces one there (its
    ``amax / qmax`` divide already flushes), so its scales are always gathered exactly. Shapes must satisfy
    :func:`quantized_gather_unsupported_reason`.
    """
    n, h = codes.shape
    rows = indices.shape[0]
    block, sub = INDEX_BLOCK, quantized_packed_rows(h)
    out, out_scale = pl.pallas_call(
        functools.partial(_gather_quantized_kernel, block=block, sub=sub, n_chunks=h // LANES, n_src=n),
        grid=(rows // block,),
        in_specs=[
            pl.BlockSpec((block // LANES, LANES), lambda i: (i, 0), memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[pl.BlockSpec((block, h), lambda i: (i, 0)), pl.BlockSpec((block, 1), lambda i: (i, 0))],
        out_shape=[jax.ShapeDtypeStruct((rows, h), jnp.int8), jax.ShapeDtypeStruct((rows, 1), I32)],
        scratch_shapes=[pltpu.VMEM((block * sub, LANES), I32), pltpu.SemaphoreType.DMA(())],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=int(vmem_limit_bytes or DEFAULT_VMEM_LIMIT)
        ),
        name="moe_row_gather_q",
    )(
        indices.astype(I32).reshape(rows // LANES, LANES),
        pack_quantized_rows(codes, scale, vmem_limit_bytes=vmem_limit_bytes),
    )
    return out, lax.bitcast_convert_type(out_scale[:, 0], F32)


# ------------------------------------------------------------------------------------------------------- gather-sum
def _gather_sum_kernel(
    idx_ref, w_ref, src_hbm, out_ref, buf, sem, *, block, k, sub, pairs, has_tail, n_src, pair_width=None
):
    # Copy j of token t lands in buffer row block (j * block + t), so each copy index is a contiguous run of tokens.
    def issue_all(slot, carry):
        t, j = lax.div(slot, k), lax.rem(slot, k)
        row = _clamped_index(idx_ref, slot, n_src)
        pltpu.make_async_copy(
            src_hbm.at[pl.ds(pl.multiple_of(row * sub, sub), sub)],
            buf.at[pl.ds(pl.multiple_of((j * block + t) * sub, sub), sub)],
            sem,
        ).start()
        return carry

    lax.fori_loop(0, block * k, issue_all, 0, unroll=8)
    # One descriptor covering the whole buffer: its byte count equals the ``block * k`` row copies signalled.
    pltpu.make_async_copy(src_hbm.at[pl.ds(0, block * k * sub)], buf, sem).wait()
    _weighted_sum(
        w_ref,
        out_ref,
        buf,
        block=block,
        k=k,
        sub=sub,
        pairs=pairs,
        has_tail=has_tail,
        mask_dead=False,
        pair_width=pair_width,
    )


def _gather_sum_live_kernel(
    count_ref,
    src_ref,
    dst_ref,
    w_ref,
    src_hbm,
    out_ref,
    buf,
    sem,
    *,
    block,
    k,
    sub,
    pairs,
    has_tail,
    wait_rows,
    unroll,
    pair_width=None,
):
    # Grid step i owns entries [0, count[i]) of its (source, destination) offset list block
    # (:func:`_live_slot_offsets`): packed buffer rows ``[dst, dst + sub)`` (buffer row ``j * block + t`` as in the
    # dense kernel) receive packed source rows ``[src, src + sub)``. Only live slots are visited; dead slots leave
    # stale buffer rows, which their zeroed weights mask in the sum. Copies are issued in unrolled groups of
    # ``unroll`` entries (one list row and lane base per group), so the scalar issue loop stays below the DMA rate.
    n = count_ref[pl.program_id(0)]

    def copy(r, c):
        pltpu.make_async_copy(
            src_hbm.at[pl.ds(pl.multiple_of(src_ref[r, c], sub), sub)],
            buf.at[pl.ds(pl.multiple_of(dst_ref[r, c], sub), sub)],
            sem,
        ).start()

    def group(g, carry):
        base = g * unroll
        r, c0 = lax.shift_right_logical(base, jnp.int32(7)), lax.bitwise_and(base, jnp.int32(LANES - 1))
        for u in range(unroll):
            copy(r, c0 + u)
        return carry

    groups = lax.div(n, unroll)
    lax.fori_loop(0, groups, group, 0)

    def single(q, carry):
        copy(lax.shift_right_logical(q, jnp.int32(7)), lax.bitwise_and(q, jnp.int32(LANES - 1)))
        return carry

    lax.fori_loop(groups * unroll, n, single, 0)

    def waiter(rows):
        # A descriptor of ``rows`` source rows: its byte count equals that many row copies signalled.
        def wait(q, carry):
            pltpu.make_async_copy(src_hbm.at[pl.ds(0, rows * sub)], buf.at[pl.ds(0, rows * sub)], sem).wait()
            return carry

        return wait

    lax.fori_loop(0, lax.div(n, wait_rows), waiter(wait_rows), 0)
    lax.fori_loop(0, lax.rem(n, wait_rows), waiter(1), 0)
    _weighted_sum(
        w_ref,
        out_ref,
        buf,
        block=block,
        k=k,
        sub=sub,
        pairs=pairs,
        has_tail=has_tail,
        mask_dead=True,
        pair_width=pair_width,
    )


def _weighted_sum(w_ref, out_ref, buf, *, block, k, sub, pairs, has_tail, mask_dead, pair_width=None):
    """``out[t] = sum_j w[t, j] * unpack(buffer row j * block + t)`` with fp32 accumulation, in slot order.

    Paired row ``a < pairs`` of a source row holds columns ``n * W + c`` (low) and ``n * W + W / 2 + c`` (high) with
    ``n, c = divmod(a, W / 256)`` scaled by 128 (``W = pair_width``, default ``2 * pairs * 128``: the
    :func:`pack_rows` layout). When ``has_tail`` (odd multiple of 128), packed row ``pairs`` holds the trailing 128
    columns in its low 16 bits.
    """
    w = w_ref[...].astype(F32)
    if pairs:
        width = pair_width or 2 * pairs * LANES
        per_block = width // (2 * LANES)
        for a in range(pairs):
            n_blk, a_in = divmod(a, per_block)
            lo_col = n_blk * width + a_in * LANES
            hi_col = lo_col + width // 2
            acc_lo = acc_hi = None
            for j in range(k):
                lo, hi = _unpack(buf[pl.ds(j * block * sub + a, block, stride=sub), :])
                wj = w[:, j : j + 1]
                term_lo, term_hi = lo * wj, hi * wj
                if mask_dead:
                    # Skipped slots leave stale (possibly non-finite) buffer rows; the wrapper zeroed their weights.
                    live = jnp.broadcast_to(wj, term_lo.shape) != 0.0
                    term_lo = jnp.where(live, term_lo, 0.0)
                    term_hi = jnp.where(live, term_hi, 0.0)
                acc_lo = term_lo if acc_lo is None else acc_lo + term_lo
                acc_hi = term_hi if acc_hi is None else acc_hi + term_hi
            out_ref[:, lo_col : lo_col + LANES] = acc_lo.astype(out_ref.dtype)
            out_ref[:, hi_col : hi_col + LANES] = acc_hi.astype(out_ref.dtype)
    if has_tail:
        tail_col = 2 * pairs * LANES
        acc_lo = None
        for j in range(k):
            lo = _unpack_lo(buf[pl.ds(j * block * sub + pairs, block, stride=sub), :])
            wj = w[:, j : j + 1]
            term_lo = lo * wj
            if mask_dead:
                live = jnp.broadcast_to(wj, term_lo.shape) != 0.0
                term_lo = jnp.where(live, term_lo, 0.0)
            acc_lo = term_lo if acc_lo is None else acc_lo + term_lo
        out_ref[:, tail_col : tail_col + LANES] = acc_lo.astype(out_ref.dtype)


def live_slot_lists(indices: jax.Array, block: int, n_src: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per grid step of ``block`` tokens, its live (non-negative) slots listed ahead of its dead ones.

    Args:
        indices: ``[tokens, k]`` source rows, negative = dead slot; ``tokens`` a multiple of ``block``.
        block: Tokens per grid step.
        n_src: Source rows (live indices are clamped to ``n_src - 1``).

    Returns:
        ``(counts [tokens / block], keys, rows)``, ``keys`` / ``rows`` int32 ``[tokens * k / 128, 128]``. Step ``i``
        owns the ``block * k`` entries from ``i * block * k``; its first ``counts[i]`` are live, and entry ``q``
        copies source row ``rows[q]`` into buffer row ``keys[q] mod (block * k)`` (``j * block + t`` for slot ``j``
        of local token ``t``).

    Raises:
        ValueError: When ``2 * tokens * k`` does not fit int32.
    """
    tokens, k = indices.shape
    nb, span = tokens // block, block * k
    if 2 * tokens * k >= 2**31:
        raise ValueError(f"gather_sum_rows(skip_negative=True): {tokens} x {k} slots overflow the int32 sort keys")
    t = jnp.arange(tokens, dtype=I32)
    dst = jnp.arange(k, dtype=I32)[None, :] * block + (t % block)[:, None]
    live = indices >= 0
    key = (t // block)[:, None] * (2 * span) + jnp.where(live, 0, span) + dst
    rows = jnp.clip(indices, 0, n_src - 1).astype(I32)
    keys, rows = lax.sort((key.astype(I32).reshape(-1), rows.reshape(-1)), num_keys=1)
    counts = jnp.sum(live.reshape(nb, span), axis=1, dtype=I32)
    return counts, keys.reshape(-1, LANES), rows.reshape(-1, LANES)


def _live_slot_offsets(indices: jax.Array, block: int, n_src: int, sub: int):
    """:func:`live_slot_lists` as packed-row DMA offsets: ``(counts, src = rows * sub, dst = (keys mod span) * sub)``."""
    counts, keys, rows = live_slot_lists(indices, block, n_src)
    span = block * indices.shape[1]
    return counts, rows * sub, lax.rem(keys, jnp.int32(span)) * sub


def gather_sum_rows(
    y: jax.Array,
    indices: jax.Array,
    weights: jax.Array,
    out_dtype=None,
    *,
    skip_negative: bool = False,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
    """``out[t] = sum_j weights[t, j] * y[indices[t, j]]`` (fp32 accumulation) by per-row DMA.

    With ``skip_negative`` a negative index marks an inactive slot: it contributes nothing (whatever its weight) and
    issues no DMA. An XLA sort lists each grid step's live slots first (:func:`live_slot_lists`) and the kernel
    visits only those, so sparse slot patterns (e.g. only this device's routes of a token) pay only for live rows; a
    scalar loop that tested every slot would cost more than the row copies themselves. Without ``skip_negative``
    indices are clamped to range. Shapes must satisfy :func:`gather_sum_unsupported_reason`.
    """
    m, h = y.shape
    packed = pack_rows(y, vmem_limit_bytes=vmem_limit_bytes)
    return _gather_sum_packed(
        packed,
        m,
        h,
        None,
        indices,
        weights,
        out_dtype or y.dtype,
        skip_negative=skip_negative,
        vmem_limit_bytes=vmem_limit_bytes,
    )


def gather_sum_packed_unsupported_reason(packed_shape, dtype, hidden, pair_width, tokens, k, out_dtype) -> str | None:
    """Why :func:`gather_sum_packed_rows` cannot run these shapes (``None`` when it can).

    The externally-packed ``pack_rows_paired`` layout stores ``hidden / 256`` packed rows per source row without
    inter-row padding, so per-row tile-aligned DMA without a repack pass requires ``hidden`` to be a multiple of
    ``2 * LANES * SUBLANES`` (2048).
    """
    if len(packed_shape) != 2 or packed_shape[1] != LANES or jnp.dtype(dtype) != I32:
        return f"packed source must be int32 [rows, {LANES}], got {jnp.dtype(dtype).name} {tuple(packed_shape)}"
    if hidden <= 0 or hidden % (2 * LANES * SUBLANES):
        return f"hidden size {hidden} is not a positive multiple of {2 * LANES * SUBLANES}"
    if pair_width <= 0 or pair_width % (2 * LANES) or hidden % pair_width:
        return f"pair width {pair_width} must be a positive multiple of {2 * LANES} dividing {hidden}"
    if k <= 0:
        return f"k must be positive, got {k}"
    sub = hidden // (2 * LANES)
    if packed_shape[0] % sub:
        return f"{packed_shape[0]} packed rows is not a multiple of {sub}"
    m = packed_shape[0] // sub
    tb = gather_sum_block_tokens(k)
    if tokens <= 0 or tokens % tb:
        return f"{tokens} tokens is not a positive multiple of {tb}"
    if m < tb * k:
        return f"{m} source rows is fewer than {tb * k}"
    need = tb * k * sub * LANES * 4 + 2 * tb * hidden * jnp.dtype(out_dtype or jnp.bfloat16).itemsize
    if need > VMEM_BUDGET:
        return f"a {tb}-token step needs {need >> 20} MiB of VMEM (budget {VMEM_BUDGET >> 20} MiB)"
    return None


def gather_sum_packed_rows(
    packed: jax.Array,
    indices: jax.Array,
    weights: jax.Array,
    hidden: int,
    pair_width: int,
    out_dtype=None,
    *,
    skip_negative: bool = False,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
    """:func:`gather_sum_rows` of bfloat16 rows already in the int32 paired layout (``pack_rows_paired``).

    ``pair_width == hidden`` is the :func:`pack_rows` layout (when ``hidden`` is a multiple of 2048); a narrower width
    (e.g. one TensorCore's output columns of a grouped matmul that writes this layout itself) only changes which output
    columns each packed word feeds: every output element gets the same fp32 terms in the same slot order. Shapes must
    satisfy :func:`gather_sum_packed_unsupported_reason`.
    """
    m = packed.shape[0] // (hidden // (2 * LANES))
    return _gather_sum_packed(
        packed,
        m,
        hidden,
        pair_width,
        indices,
        weights,
        out_dtype or jnp.bfloat16,
        skip_negative=skip_negative,
        vmem_limit_bytes=vmem_limit_bytes,
    )


def _gather_sum_packed(packed, m, h, pair_width, indices, weights, out_dtype, *, skip_negative, vmem_limit_bytes):
    tokens, k = indices.shape
    block, sub = gather_sum_block_tokens(k), packed_rows(h)
    pairs = h // (2 * LANES)
    has_tail = bool((h // LANES) % 2)
    span = block * k
    out_shape = jax.ShapeDtypeStruct((tokens, h), jnp.dtype(out_dtype))
    scratch = [pltpu.VMEM((span * sub, LANES), I32), pltpu.SemaphoreType.DMA(())]
    params = pltpu.CompilerParams(
        dimension_semantics=("parallel",), vmem_limit_bytes=int(vmem_limit_bytes or DEFAULT_VMEM_LIMIT)
    )
    if not skip_negative:
        return pl.pallas_call(
            functools.partial(
                _gather_sum_kernel,
                block=block,
                k=k,
                sub=sub,
                pairs=pairs,
                has_tail=has_tail,
                n_src=m,
                pair_width=pair_width,
            ),
            grid=(tokens // block,),
            in_specs=[
                pl.BlockSpec((span // LANES, LANES), lambda i: (i, 0), memory_space=pltpu.SMEM),
                pl.BlockSpec((block, k), lambda i: (i, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec((block, h), lambda i: (i, 0)),
            out_shape=out_shape,
            scratch_shapes=scratch,
            compiler_params=params,
            name=f"moe_row_gather_sum_k{k}",
        )(indices.astype(I32).reshape(tokens * k // LANES, LANES), weights.astype(F32), packed)
    weights = jnp.where(indices >= 0, weights.astype(F32), 0.0)
    counts, src, dst = _live_slot_offsets(indices, block, m, sub)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(tokens // block,),
        in_specs=[
            pl.BlockSpec((span // LANES, LANES), lambda i, c: (i, 0), memory_space=pltpu.SMEM),
            pl.BlockSpec((span // LANES, LANES), lambda i, c: (i, 0), memory_space=pltpu.SMEM),
            pl.BlockSpec((block, k), lambda i, c: (i, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec((block, h), lambda i, c: (i, 0)),
        scratch_shapes=scratch,
    )
    return pl.pallas_call(
        functools.partial(
            _gather_sum_live_kernel,
            block=block,
            k=k,
            sub=sub,
            pairs=pairs,
            has_tail=has_tail,
            wait_rows=LIVE_WAIT_ROWS,
            unroll=LIVE_ISSUE_UNROLL,
            pair_width=pair_width,
        ),
        grid_spec=grid_spec,
        out_shape=out_shape,
        compiler_params=params,
        name=f"moe_row_gather_sum_k{k}_live",
    )(counts, src, dst, weights, packed)
