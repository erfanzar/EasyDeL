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

"""Focused SM100/SM103 TMEM parity tests and B300 S=131072 stage benchmark for SSM-2."""

from __future__ import annotations

import argparse
import re
import time

import jax
import jax.numpy as jnp
import pytest

if __package__:
    from ._helpers import _SEED, _max_abs, _tl, _xla
else:
    _SEED = 1234
    _max_abs = _tl = _xla = None


def _max_rel(a: jax.Array, b: jax.Array, eps: float = 1e-3) -> float:
    """Return max elementwise relative difference ``|a - b| / max(|b|, eps)``."""
    a_f = a.astype(jnp.float32)
    b_f = b.astype(jnp.float32)
    return float(jnp.max(jnp.abs(a_f - b_f) / jnp.maximum(jnp.abs(b_f), eps)))


def _make_segment_ids(batch: int, seq_len: int) -> jax.Array:
    """Build packed segment IDs exercising cross-chunk runs, intra-chunk resets, and -1 padding."""
    pad_len = min(19, max(4, seq_len // 16))
    active = seq_len - pad_len
    s0 = max(1, active // 3)
    s1 = max(1, active // 3)
    s2 = active - s0 - s1
    row = jnp.concatenate(
        [
            jnp.full((s0,), 0, dtype=jnp.int32),
            jnp.full((s1,), 1, dtype=jnp.int32),
            jnp.full((s2,), 2, dtype=jnp.int32),
            jnp.full((pad_len,), -1, dtype=jnp.int32),
        ]
    )
    return jnp.broadcast_to(row[None, :], (batch, seq_len))


def _make_nemotron35_inputs(
    *,
    seed: int,
    batch: int = 1,
    seq_len: int = 512,
    num_heads: int = 64,
    head_dim: int = 64,
    n_groups: int = 8,
    ssm_state_size: int = 128,
    dtype=jnp.bfloat16,
    bc_dtype=None,
    use_segment_ids: bool = False,
):
    eff_bc_dtype = dtype if bc_dtype is None else bc_dtype
    ks = jax.random.split(jax.random.PRNGKey(seed), 8)
    x = (jax.random.normal(ks[0], (batch, seq_len, num_heads, head_dim), dtype=jnp.float32) * 0.08).astype(dtype)
    A = -(jax.random.uniform(ks[1], (num_heads,), dtype=jnp.float32) * 0.4 + 0.05)
    Bp = (jax.random.normal(ks[2], (batch, seq_len, n_groups, ssm_state_size), dtype=jnp.float32) * 0.08).astype(
        eff_bc_dtype
    )
    C = (jax.random.normal(ks[3], (batch, seq_len, n_groups, ssm_state_size), dtype=jnp.float32) * 0.08).astype(
        eff_bc_dtype
    )
    D = (jax.random.normal(ks[4], (num_heads,), dtype=jnp.float32) * 0.25).astype(jnp.float32)
    dt = (jax.random.uniform(ks[5], (batch, seq_len, num_heads), dtype=jnp.float32) * 0.25 + 0.02).astype(jnp.float32)
    h0 = (jax.random.normal(ks[6], (batch, num_heads, head_dim, ssm_state_size), dtype=jnp.float32) * 0.05).astype(
        jnp.float32
    )
    cot_y = (jax.random.normal(ks[7], (batch, seq_len, num_heads * head_dim), dtype=jnp.float32) * 0.05).astype(
        jnp.float32
    )
    seg_ids = _make_segment_ids(batch, seq_len) if use_segment_ids else None
    return (x, A, Bp, C, D, dt, h0), cot_y, seg_ids


@pytest.mark.parametrize(
    ("seq_len", "use_segment_ids", "dtype"),
    [
        (512, False, jnp.bfloat16),
        (300, False, jnp.bfloat16),
        (512, True, jnp.bfloat16),
        (300, True, jnp.bfloat16),
        (256, False, jnp.float16),
        (300, True, jnp.float16),
    ],
)
def test_ssm2_sm100_nemotron35_fwd_bwd_parity(seq_len, use_segment_ids, dtype):
    """Verify exact fwd + bwd parity vs XLA on Nemotron 3.5 (H=64, P=64, N=128, G=8, L=128)."""
    G, L = 8, 128
    seed = _SEED + 4100 + seq_len + 17 * int(use_segment_ids) + (0 if dtype == jnp.bfloat16 else 100)
    args, cot_y, seg_ids = _make_nemotron35_inputs(
        seed=seed,
        batch=1,
        seq_len=seq_len,
        num_heads=64,
        head_dim=64,
        n_groups=G,
        ssm_state_size=128,
        dtype=dtype,
        use_segment_ids=use_segment_ids,
    )

    tl_fn = _tl("state_space_v2")
    xla_fn = _xla("state_space_v2")

    def _run(fn, x_, A_, Bp_, C_, D_, dt_, h0_):
        return fn(
            x_,
            A_,
            Bp_,
            C_,
            D_,
            dt_,
            initial_state=h0_,
            n_groups=G,
            segment_ids=seg_ids,
            chunk_size=L,
        )

    y_tl, hf_tl, _ = jax.jit(lambda *a: _run(tl_fn, *a))(*args)
    y_xla, hf_xla, _ = jax.jit(lambda *a: _run(xla_fn, *a))(*args)

    fwd_tol = 3.5e-2 if dtype == jnp.bfloat16 else 1.5e-2
    assert bool(jnp.isfinite(y_tl).all()), "non-finite fwd y"
    assert bool(jnp.isfinite(hf_tl).all()), "non-finite fwd hf"
    assert _max_abs(y_tl, y_xla) < fwd_tol, f"fwd y diff={_max_abs(y_tl, y_xla):.4e} >= {fwd_tol}"
    assert _max_abs(hf_tl, hf_xla) < fwd_tol, f"fwd hf diff={_max_abs(hf_tl, hf_xla):.4e} >= {fwd_tol}"
    if use_segment_ids:
        pad_mask = seg_ids < 0
        assert float(jnp.max(jnp.abs(jnp.where(pad_mask[..., None], y_tl, 0.0)))) == 0.0

    def _loss(fn, *a):
        y, hf, _ = _run(fn, *a)
        return jnp.sum(y.astype(jnp.float32) * cot_y) + 0.05 * jnp.sum(hf.astype(jnp.float32))

    grads_tl = jax.jit(lambda *a: jax.grad(_loss, argnums=tuple(range(1, 8)))(tl_fn, *a))(*args)
    grads_xla = jax.jit(lambda *a: jax.grad(_loss, argnums=tuple(range(1, 8)))(xla_fn, *a))(*args)

    for g_tl, g_x, name in zip(grads_tl, grads_xla, ("x", "A", "B", "C", "D", "dt", "h0"), strict=True):
        assert bool(jnp.isfinite(g_tl).all()), f"non-finite grad d{name}"
        abs_err = _max_abs(g_tl, g_x)
        rel_err = _max_rel(g_tl, g_x)
        assert abs_err < 1.5e-1 or rel_err < 5e-2, f"grad d{name} mismatch: abs={abs_err:.4e}, rel={rel_err:.4e}"


@pytest.mark.parametrize(
    ("seq_len", "head_dim", "ssm_state_size", "bc_fp32", "use_segment_ids"),
    [
        (256, 64, 64, False, False),
        (300, 64, 64, True, True),
        (256, 128, 64, False, False),
        (256, 128, 128, False, True),
        (256, 64, 256, False, False),
        (300, 64, 128, True, False),
    ],
)
def test_ssm2_sm100_geometry_and_dtype_variants(seq_len, head_dim, ssm_state_size, bc_fp32, use_segment_ids):
    """Verify all SM100 TMEM code paths (P=64/128, N=64/128/256, bc_out_dtype=bf16/fp32, seg/non-seg)."""
    G, L = 4, 128
    seed = _SEED + 5200 + seq_len + head_dim + ssm_state_size + 7 * int(bc_fp32) + 31 * int(use_segment_ids)
    args, cot_y, seg_ids = _make_nemotron35_inputs(
        seed=seed,
        batch=1,
        seq_len=seq_len,
        num_heads=16,
        head_dim=head_dim,
        n_groups=G,
        ssm_state_size=ssm_state_size,
        dtype=jnp.bfloat16,
        bc_dtype=jnp.float32 if bc_fp32 else jnp.bfloat16,
        use_segment_ids=use_segment_ids,
    )

    tl_fn = _tl("state_space_v2")
    xla_fn = _xla("state_space_v2")

    def _run(fn, x_, A_, Bp_, C_, D_, dt_, h0_):
        return fn(
            x_,
            A_,
            Bp_,
            C_,
            D_,
            dt_,
            initial_state=h0_,
            n_groups=G,
            segment_ids=seg_ids,
            chunk_size=L,
        )

    y_tl, hf_tl, _ = jax.jit(lambda *a: _run(tl_fn, *a))(*args)
    y_xla, hf_xla, _ = jax.jit(lambda *a: _run(xla_fn, *a))(*args)
    assert _max_abs(y_tl, y_xla) < 4e-2
    assert _max_abs(hf_tl, hf_xla) < 5e-2

    def _loss(fn, *a):
        y, hf, _ = _run(fn, *a)
        return jnp.sum(y.astype(jnp.float32) * cot_y) + 0.05 * jnp.sum(hf.astype(jnp.float32))

    grads_tl = jax.jit(lambda *a: jax.grad(_loss, argnums=tuple(range(1, 8)))(tl_fn, *a))(*args)
    grads_xla = jax.jit(lambda *a: jax.grad(_loss, argnums=tuple(range(1, 8)))(xla_fn, *a))(*args)
    for g_tl, g_x, name in zip(grads_tl, grads_xla, ("x", "A", "B", "C", "D", "dt", "h0"), strict=True):
        assert bool(jnp.isfinite(g_tl).all()), f"non-finite grad d{name}"
        abs_err = _max_abs(g_tl, g_x)
        rel_err = _max_rel(g_tl, g_x)
        assert abs_err < 1.5e-1 or rel_err < 5e-2, f"grad d{name} mismatch: abs={abs_err:.4e}, rel={rel_err:.4e}"


@pytest.mark.parametrize("has_segment_ids", [False, True])
def test_ssm2_sm100_codegen_tmem_smem_and_mbar_invariants(has_segment_ids):
    """Verify tcgen05 codegen, phase-tracked mbarriers, and 1024B descriptor alignment on SM100/SM103."""
    from ejkernel.kernels._tilelang.state_space_v2._impl import _is_sm100_tmem_gpu
    from ejkernel.kernels._tilelang.state_space_v2._kernel import (
        make_chunk_bwd_db_dc_sm100_tmem_prim_func,
        make_chunk_bwd_dx_ddt_sm100_tmem_prim_func,
        make_chunk_output_sm100_tmem_prim_func,
    )

    if not _is_sm100_tmem_gpu():
        pytest.skip("SM100 tcgen05 codegen check requires datacenter Blackwell GPU (100 <= cc < 120).")

    import tilelang

    common = dict(
        batch=1,
        seq_len=2048,
        num_heads=64,
        n_groups=8,
        head_dim=64,
        ssm_state_size=128,
        chunk_size=128,
        dtype=jnp.bfloat16,
        has_segment_ids=has_segment_ids,
    )
    prims = {
        "chunk_output": make_chunk_output_sm100_tmem_prim_func(**common, state_dtype=jnp.bfloat16),
        "bwd_db_dc": make_chunk_bwd_db_dc_sm100_tmem_prim_func(
            **common, bc_out_dtype=jnp.bfloat16, state_dtype=jnp.bfloat16
        ),
        "bwd_dx_ddt": make_chunk_bwd_dx_ddt_sm100_tmem_prim_func(**common, state_dtype=jnp.bfloat16),
    }
    expected_mbars = {
        "chunk_output": ("mbar_cb", "mbar_inter", "mbar_intra"),
        "bwd_db_dc": ("mbar_dyx", "mbar_dc_intra", "mbar_db_intra", "mbar_dc_inter", "mbar_db_inter"),
        "bwd_dx_ddt": ("mbar_cb", "mbar_dyx", "mbar_v", "mbar_u"),
    }
    hardcoded_wait0_re = re.compile(r"\bmbar_[A-Za-z][A-Za-z0-9_]*(?:\[[^\]]*\])?\.wait\(\s*0\s*\)")
    shmem_alias_re = re.compile(r"\b([A-Za-z_]\w*)\s*=\s*(?:\([^)]*\)\s*)*\(?buf_dyn_shmem(?:\s*\+\s*(\d+))?\)?")

    for name, prim in prims.items():
        src = tilelang.compile(
            prim,
            out_idx=None,
            execution_backend="tvm_ffi",
            pass_configs={"tl.enable_fast_math": True},
            compile_flags=["-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
        ).get_kernel_source()
        assert "tcgen05" in src, f"Missing tcgen05 in {name}"
        bad_wait = hardcoded_wait0_re.search(src)
        assert bad_wait is None, f"Hardcoded .wait(0) in {name}: {bad_wait.group(0)}"
        for mbar_name in expected_mbars[name]:
            assert re.search(rf"\b{mbar_name}(?:_[0-9]+)?(?:\[[^\]]*\])?\.wait\(\s*(?!0\s*\))[^)]+\)", src), (
                f"Missing phase-tracked {mbar_name}.wait(...) in {name}"
            )
        var_offsets = {
            m.group(1): int(m.group(2)) if m.group(2) is not None else 0 for m in shmem_alias_re.finditer(src)
        }
        misaligned = []
        for call_m in re.finditer(r"initialize_tcgen05_descriptor\s*\(", src):
            pos = call_m.end()
            depth = 1
            while pos < len(src) and depth > 0:
                if src[pos] == "(":
                    depth += 1
                elif src[pos] == ")":
                    depth -= 1
                pos += 1
            call_args = src[call_m.end() : pos - 1]
            for direct in re.finditer(r"buf_dyn_shmem\s*\+\s*(\d+)", call_args):
                off = int(direct.group(1))
                if off % 1024 != 0:
                    misaligned.append((direct.group(0), off))
            for ident in re.finditer(r"\b([A-Za-z_]\w*)\b", call_args):
                vname = ident.group(1)
                if vname in var_offsets and var_offsets[vname] % 1024 != 0:
                    misaligned.append((vname, var_offsets[vname]))
        assert not misaligned, f"Non-1024B-aligned tcgen05 descriptor offset in {name}: {misaligned}"


def _bench_fn(fn, args, *, warmup: int, iters: int) -> float:
    """Return median steady-state execution time in milliseconds."""
    jitted = jax.jit(fn)
    for _ in range(warmup):
        out = jitted(*args)
        jax.block_until_ready(out)
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = jitted(*args)
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def _run_b300_benchmark(
    *,
    seq_len: int = 131072,
    warmup: int = 5,
    iters: int = 20,
    segmented: bool = False,
    dtype_name: str = "bf16",
) -> None:
    """Benchmark every SM100 SSM-2 stage and total fwd+bwd on Nemotron 3.5 geometry."""
    from ejkernel.kernels._tilelang.state_space_v2._impl import (
        _get_bwd_db_dc_ffi,
        _get_bwd_dh_out_ffi,
        _get_bwd_dx_ddt_ffi,
        _get_bwd_state_passing_ffi,
        _get_chunk_output_ffi,
        _get_chunk_states_ffi,
        _get_gpu_compute_capability,
        _get_reduce_bhc_pair,
        _get_state_passing_ffi,
        _is_sm100_tmem_gpu,
        _state_store_dtype,
        ssm2_tilelang,
    )

    B, S, H, P, N, G, L = 1, int(seq_len), 64, 64, 128, 8, 128
    NC = (S + L - 1) // L
    dtype = jnp.bfloat16 if dtype_name == "bf16" else jnp.float16
    st_dtype = _state_store_dtype(dtype)
    cc = _get_gpu_compute_capability()

    print(
        f"Device: {jax.devices()[0]} (cc={cc}, sm100_tmem={_is_sm100_tmem_gpu()}) | "
        f"B={B}, S={S}, H={H}, P={P}, N={N}, G={G}, L={L}, dtype={dtype_name}, seg={segmented}"
    )

    ks = jax.random.split(jax.random.PRNGKey(0), 8)
    x = (jax.random.normal(ks[0], (B, S, H, P), dtype=jnp.float32) * 0.08).astype(dtype)
    A = -(jax.random.uniform(ks[1], (H,), dtype=jnp.float32) * 0.4 + 0.05)
    Bp = (jax.random.normal(ks[2], (B, S, G, N), dtype=jnp.float32) * 0.08).astype(dtype)
    C = (jax.random.normal(ks[3], (B, S, G, N), dtype=jnp.float32) * 0.08).astype(dtype)
    D = (jax.random.normal(ks[4], (H,), dtype=jnp.float32) * 0.25).astype(jnp.float32)
    dt = (jax.random.uniform(ks[5], (B, S, H), dtype=jnp.float32) * 0.25 + 0.02).astype(jnp.float32)
    h0 = jnp.zeros((B, H, P, N), dtype=jnp.float32)
    dY = (jax.random.normal(ks[6], (B, S, H, P), dtype=jnp.float32) * 0.05).astype(dtype)
    dHf = jnp.zeros((B, H, P, N), dtype=jnp.float32)
    seg_ids = _make_segment_ids(B, S) if segmented else None

    f_cumsum = _get_chunk_states_ffi(B, S, H, G, P, N, L, dtype, has_segment_ids=segmented)
    f_sp = _get_state_passing_ffi(B, S, H, P, N, L, state_dtype=st_dtype, has_segment_ids=segmented)
    f_out = _get_chunk_output_ffi(B, S, H, G, P, N, L, dtype, state_dtype=st_dtype, has_segment_ids=segmented)
    f_dh = _get_bwd_dh_out_ffi(B, S, H, G, P, N, L, dtype, has_segment_ids=segmented)
    f_bsp = _get_bwd_state_passing_ffi(B, S, H, P, N, L, state_dtype=st_dtype, has_segment_ids=segmented)
    f_dbdc = _get_bwd_db_dc_ffi(
        B, S, H, G, P, N, L, dtype, bc_out_dtype=dtype, state_dtype=st_dtype, has_segment_ids=segmented
    )
    f_dxddt = _get_bwd_dx_ddt_ffi(B, S, H, G, P, N, L, dtype, state_dtype=st_dtype, has_segment_ids=segmented)
    f_red = _get_reduce_bhc_pair(B, H, NC, jnp.float32, jnp.float32)

    if segmented:
        dA_cs, states, chunk_flags = jax.jit(f_cumsum)(x, A, Bp, dt, seg_ids)
        prev_states, _hf, chunk_gates = jax.jit(f_sp)(states, dA_cs, h0, chunk_flags)
        dH_out = jax.jit(f_dh)(dY, C, dA_cs, seg_ids)
        dZ, _dH0 = jax.jit(f_bsp)(dH_out, dA_cs, dHf, chunk_gates)
        _dBp, _dC, ds1, dS_inter = jax.jit(f_dbdc)(x, Bp, C, dt, dA_cs, prev_states, dY, dZ, seg_ids)
        _dX, _dDt, dA_bhc, dD_bhc = jax.jit(f_dxddt)(x, A, Bp, C, D, dt, dA_cs, dY, dZ, ds1, dS_inter, seg_ids)
    else:
        dA_cs, states = jax.jit(f_cumsum)(x, A, Bp, dt)
        prev_states, _hf = jax.jit(f_sp)(states, dA_cs, h0)
        dH_out = jax.jit(f_dh)(dY, C, dA_cs)
        dZ, _dH0 = jax.jit(f_bsp)(dH_out, dA_cs, dHf)
        _dBp, _dC, ds1, dS_inter = jax.jit(f_dbdc)(x, Bp, C, dt, dA_cs, prev_states, dY, dZ)
        _dX, _dDt, dA_bhc, dD_bhc = jax.jit(f_dxddt)(x, A, Bp, C, D, dt, dA_cs, dY, dZ, ds1, dS_inter)

    jax.block_until_ready((dA_bhc, dD_bhc))

    stage_specs = [
        ("cumsum_states", f_cumsum, (x, A, Bp, dt, seg_ids) if segmented else (x, A, Bp, dt)),
        ("state_passing", f_sp, (states, dA_cs, h0, chunk_flags) if segmented else (states, dA_cs, h0)),
        (
            "chunk_output",
            f_out,
            (x, Bp, C, D, dt, dA_cs, prev_states, seg_ids) if segmented else (x, Bp, C, D, dt, dA_cs, prev_states),
        ),
        ("bwd_dh_out", f_dh, (dY, C, dA_cs, seg_ids) if segmented else (dY, C, dA_cs)),
        ("bwd_state_passing", f_bsp, (dH_out, dA_cs, dHf, chunk_gates) if segmented else (dH_out, dA_cs, dHf)),
        (
            "bwd_db_dc",
            f_dbdc,
            (x, Bp, C, dt, dA_cs, prev_states, dY, dZ, seg_ids)
            if segmented
            else (x, Bp, C, dt, dA_cs, prev_states, dY, dZ),
        ),
        (
            "bwd_dx_ddt",
            f_dxddt,
            (x, A, Bp, C, D, dt, dA_cs, dY, dZ, ds1, dS_inter, seg_ids)
            if segmented
            else (x, A, Bp, C, D, dt, dA_cs, dY, dZ, ds1, dS_inter),
        ),
        ("reduce_bhc_pair", f_red, (dA_bhc, dD_bhc)),
    ]

    stage_times: dict[str, float] = {}
    for name, fn, fn_args in stage_specs:
        stage_times[name] = _bench_fn(fn, fn_args, warmup=warmup, iters=iters)

    def _fwd_bwd(x_, A_, Bp_, C_, D_, dt_, h0_):
        def _loss(xa, Aa, Ba, Ca, Da, dta, h0a):
            y_, hf_ = ssm2_tilelang(xa, Aa, Ba, Ca, Da, dta, initial_state=h0a, segment_ids=seg_ids, chunk_size=L)
            return jnp.sum(y_.astype(jnp.float32) * dY.astype(jnp.float32)) + 0.05 * jnp.sum(hf_.astype(jnp.float32))

        return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6))(x_, A_, Bp_, C_, D_, dt_, h0_)

    total_fwd_bwd = _bench_fn(_fwd_bwd, (x, A, Bp, C, D, dt, h0), warmup=warmup, iters=iters)
    stage_sum = sum(stage_times.values())

    print("\nPer-Stage Median Timings (ms / layer):")
    for name, ms in stage_times.items():
        print(f"  {name:<20s}: {ms:7.3f} ms")
    print(f"  {'sum(stages)':<20s}: {stage_sum:7.3f} ms")
    print(f"  {'total fwd+bwd':<20s}: {total_fwd_bwd:7.3f} ms")
    print(f"  {'23 layers (mb)':<20s}: {total_fwd_bwd * 23.0:7.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark SM100 TMEM SSM-2 stages on Nemotron 3.5 geometry.")
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--segmented", action="store_true")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    ns = parser.parse_args()
    _run_b300_benchmark(
        seq_len=ns.seq_len,
        warmup=ns.warmup,
        iters=ns.iters,
        segmented=ns.segmented,
        dtype_name=ns.dtype,
    )
