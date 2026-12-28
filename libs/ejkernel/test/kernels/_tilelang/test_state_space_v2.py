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

"""TileLang parity tests for state_space_v2."""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import pytest

from ._helpers import (
    _FP16_FWD_TOL,
    _SEED,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


def _max_rel(a: jax.Array, b: jax.Array, eps: float = 1e-3) -> float:
    """Return max elementwise relative difference ``|a - b| / max(|b|, eps)``."""
    a_f = a.astype(jnp.float32)
    b_f = b.astype(jnp.float32)
    return float(jnp.max(jnp.abs(a_f - b_f) / jnp.maximum(jnp.abs(b_f), eps)))


def test_state_space_v2_parity():
    B, S, H, P, N = 1, 8, 4, 32, 16
    key = jax.random.PRNGKey(_SEED)
    ks = jax.random.split(key, 6)
    x = _randn(ks[0], (B, S, H, P))
    A = -(jax.random.uniform(ks[1], (H,)) * 0.5 + 0.01).astype(jnp.float16)
    B_ssm = _randn(ks[2], (B, S, 1, N))
    C = _randn(ks[3], (B, S, 1, N))
    D_skip = _randn(ks[4], (H,))
    dt = (jax.random.uniform(ks[5], (B, S, H)) * 0.5 + 0.1).astype(jnp.float16)
    o_tl, _, _ = _tl("state_space_v2")(x, A, B_ssm, C, D_skip, dt)
    o_x, _, _ = _xla("state_space_v2")(x, A, B_ssm, C, D_skip, dt)
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL


def test_state_space_v2_grouped_parity_bwd():
    B, S, H, P, N = 1, 8, 4, 16, 8
    G = 2
    key = jax.random.PRNGKey(_SEED + 23)
    ks = jax.random.split(key, 6)
    x = _randn(ks[0], (B, S, H, P))
    A = -(jax.random.uniform(ks[1], (H,)) * 0.5 + 0.05).astype(jnp.float16)
    Bp = _randn(ks[2], (B, S, G, N))
    C = _randn(ks[3], (B, S, G, N))
    Dsk = _randn(ks[4], (H,))
    dt = (jax.random.uniform(ks[5], (B, S, H)) * 0.5 + 0.1).astype(jnp.float16)
    tl, xla = _tl("state_space_v2"), _xla("state_space_v2")
    o_tl, sf_tl, _ = tl(x, A, Bp, C, Dsk, dt, n_groups=G)
    o_x, sf_x, _ = xla(x, A, Bp, C, Dsk, dt, n_groups=G)
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    assert _max_abs(sf_tl, sf_x) < _FP16_FWD_TOL

    def loss(fn, *args):
        y, st, _ = fn(*args, n_groups=G)
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(st.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(tl, x, A, Bp, C, Dsk, dt)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(xla, x, A, Bp, C, Dsk, dt)
    for a_tl, a_x, name in zip(g_tl, g_x, "x A Bp C Dsk dt".split(), strict=True):
        assert _max_abs(a_tl, a_x) < 3e-2, f"grad d{name} too large"


@pytest.mark.parametrize("use_gated_rmsnorm", [False, True])
def test_state_space_v2_gate_parity_bwd(use_gated_rmsnorm):
    B, S, H, P, N = 1, 4, 2, 8, 8
    key = jax.random.PRNGKey(_SEED + 25 + int(use_gated_rmsnorm))
    ks = jax.random.split(key, 7)
    x = _randn(ks[0], (B, S, H, P))
    A = -(jax.random.uniform(ks[1], (H,)) * 0.5 + 0.05).astype(jnp.float16)
    Bp = _randn(ks[2], (B, S, 1, N))
    C = _randn(ks[3], (B, S, 1, N))
    Dsk = _randn(ks[4], (H,))
    dt = (jax.random.uniform(ks[5], (B, S, H)) * 0.5 + 0.1).astype(jnp.float16)
    gate = _randn(ks[6], (B, S, H * P), scale=0.4)
    kwargs = {"gate": gate, "use_gated_rmsnorm": use_gated_rmsnorm, "rmsnorm_eps": 1e-4}
    tl, xla = _tl("state_space_v2"), _xla("state_space_v2")
    o_tl, sf_tl, _ = tl(x, A, Bp, C, Dsk, dt, **kwargs)
    o_x, sf_x, _ = xla(x, A, Bp, C, Dsk, dt, **kwargs)
    assert _max_abs(o_tl, o_x) < 2e-2
    assert _max_abs(sf_tl, sf_x) < _FP16_FWD_TOL

    def loss(fn, *args):
        y, st, _ = fn(*args[:6], gate=args[6], use_gated_rmsnorm=use_gated_rmsnorm, rmsnorm_eps=1e-4)
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(st.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6, 7))(tl, x, A, Bp, C, Dsk, dt, gate)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6, 7))(xla, x, A, Bp, C, Dsk, dt, gate)
    for a_tl, a_x, name in zip(g_tl, g_x, "x A Bp C Dsk dt gate".split(), strict=True):
        assert _max_abs(a_tl, a_x) < 5e-2, f"grad d{name} too large"


def test_state_space_v2_bwd():
    B, S, H, P, N = 1, 12, 2, 32, 16
    key = jax.random.PRNGKey(_SEED)
    ks = jax.random.split(key, 6)
    x = _randn(ks[0], (B, S, H, P))
    A = -(jax.random.uniform(ks[1], (H,)) * 0.5 + 0.05).astype(jnp.float16)
    Bp = _randn(ks[2], (B, S, 1, N))
    C = _randn(ks[3], (B, S, 1, N))
    Dsk = _randn(ks[4], (H,))
    dt = (jax.random.uniform(ks[5], (B, S, H)) * 0.5 + 0.1).astype(jnp.float16)
    tl = _tl("state_space_v2")

    def f_tl(*a):
        return jnp.sum(tl(*a)[0].astype(jnp.float32))

    g_tl = jax.grad(f_tl, argnums=(0, 1, 2, 3, 4, 5))(x, A, Bp, C, Dsk, dt)
    for a, nm in zip(g_tl, "x A Bp C Dsk dt".split(), strict=True):
        assert bool(jnp.isfinite(a).all()), f"grad d{nm} has non-finite values"


@pytest.mark.parametrize("use_segment_ids", [False, True])
@pytest.mark.parametrize("use_gated_rmsnorm", [False, True])
def test_state_space_v2_nemotron35_sm100_tmem_parity_bwd(use_segment_ids, use_gated_rmsnorm):
    """Verify fwd + bwd parity on Nemotron-3.5 geometry (H=64, P=64, G=8, N=128, C=128, bf16).

    Covers ``initial_state``, ``gate`` (plain SiLU and gated RMSNorm), ``D``,
    ``dt_bias`` + ``dt_limit`` clipping, and packed ``segment_ids`` with
    cross-chunk boundaries, intra-chunk resets, and ``-1`` padding.
    """
    B, S, H, P, G, N, C_CHUNK = 1, 256, 64, 64, 8, 128, 128
    dt_limit = (0.01, 0.35)
    key = jax.random.PRNGKey(_SEED + 901 + 10 * int(use_segment_ids) + int(use_gated_rmsnorm))
    ks = jax.random.split(key, 10)

    x = (jax.random.normal(ks[0], (B, S, H, P), dtype=jnp.float32) * 0.08).astype(jnp.bfloat16)
    A = -(jax.random.uniform(ks[1], (H,), dtype=jnp.float32) * 0.4 + 0.05)
    Bp = (jax.random.normal(ks[2], (B, S, G, N), dtype=jnp.float32) * 0.08).astype(jnp.bfloat16)
    C_proj = (jax.random.normal(ks[3], (B, S, G, N), dtype=jnp.float32) * 0.08).astype(jnp.bfloat16)
    Dsk = (jax.random.normal(ks[4], (H,), dtype=jnp.float32) * 0.25).astype(jnp.float32)
    dt_raw = jax.random.normal(ks[5], (B, S, H), dtype=jnp.float32) * 1.5 - 1.5
    dt_bias = jax.random.normal(ks[6], (H,), dtype=jnp.float32) * 0.5 - 0.5
    gate = (jax.random.normal(ks[7], (B, S, H * P), dtype=jnp.float32) * 0.3).astype(jnp.bfloat16)
    initial_state = (jax.random.normal(ks[8], (B, H, P, N), dtype=jnp.float32) * 0.05).astype(jnp.float32)
    cot_y = (jax.random.normal(ks[9], (B, S, H * P), dtype=jnp.float32) * 0.05).astype(jnp.float32)

    seg_ids = None
    if use_segment_ids:
        # Pack 3 segments across 2x128 chunks with cross-chunk continuity,
        # an intra-chunk reset inside chunk 0 (at t=90) and chunk 1 (at t=180),
        # and trailing -1 padding tokens (t >= 240).
        seg_row = jnp.concatenate(
            [
                jnp.full((90,), 0, dtype=jnp.int32),
                jnp.full((90,), 1, dtype=jnp.int32),
                jnp.full((60,), 2, dtype=jnp.int32),
                jnp.full((16,), -1, dtype=jnp.int32),
            ]
        )
        seg_ids = seg_row[None, :]

    tl_fn = _tl("state_space_v2")
    xla_fn = _xla("state_space_v2")

    def _run(fn, x_, A_, Bp_, C_, D_, dt_raw_, dt_bias_, gate_, h0_):
        dt_eff = jnp.clip(jax.nn.softplus(dt_raw_ + dt_bias_[None, None, :]), dt_limit[0], dt_limit[1])
        return fn(
            x_,
            A_,
            Bp_,
            C_,
            D_,
            dt_eff,
            gate=gate_,
            initial_state=h0_,
            n_groups=G,
            act_fn=jax.nn.silu,
            use_gated_rmsnorm=use_gated_rmsnorm,
            rmsnorm_eps=1e-5,
            segment_ids=seg_ids,
            chunk_size=C_CHUNK,
        )

    args = (x, A, Bp, C_proj, Dsk, dt_raw, dt_bias, gate, initial_state)
    y_tl, hf_tl, _ = jax.jit(lambda *a: _run(tl_fn, *a))(*args)
    y_xla, hf_xla, _ = jax.jit(lambda *a: _run(xla_fn, *a))(*args)

    assert _max_abs(y_tl, y_xla) < 0.035, f"fwd y diff too large: {_max_abs(y_tl, y_xla)}"
    assert _max_abs(hf_tl, hf_xla) < 0.035, f"fwd hf diff too large: {_max_abs(hf_tl, hf_xla)}"
    if use_segment_ids:
        assert float(jnp.max(jnp.abs(y_tl[:, 240:, :]))) == 0.0

    def _loss(fn, *a):
        y, hf, _ = _run(fn, *a)
        return jnp.sum(y.astype(jnp.float32) * cot_y) + 0.05 * jnp.sum(hf.astype(jnp.float32))

    grads_tl = jax.jit(lambda *a: jax.grad(_loss, argnums=tuple(range(1, 10)))(tl_fn, *a))(*args)
    grads_xla = jax.jit(lambda *a: jax.grad(_loss, argnums=tuple(range(1, 10)))(xla_fn, *a))(*args)

    names = ("x", "A", "B", "C", "D", "dt_raw", "dt_bias", "gate", "initial_state")
    for g_tl, g_x, name in zip(grads_tl, grads_xla, names, strict=True):
        assert bool(jnp.isfinite(g_tl).all()), f"non-finite grad d{name}"
        abs_err = _max_abs(g_tl, g_x)
        rel_err = _max_rel(g_tl, g_x)
        assert abs_err < 1.5e-1 or rel_err < 5e-2, f"grad d{name} mismatch: abs={abs_err:.4e}, rel={rel_err:.4e}"


@pytest.mark.parametrize(
    ("seq_len", "head_dim", "ssm_state_size"),
    [
        (300, 64, 128),  # unaligned S tail with N=128 transpose_out path
        (256, 64, 64),  # P=64, N=64 direct 64x64 TMEM path
        (256, 128, 64),  # P=128, N=64 direct 128x64 TMEM path
        (256, 64, 256),  # N=256 multi-nt (num_nt=2) SM100 path
    ],
)
def test_state_space_v2_sm100_tmem_geometry_variants_bwd(seq_len, head_dim, ssm_state_size):
    """Verify SM100 TMEM + tcgen05 fwd + bwd parity across aligned/unaligned S and P/N tile modes."""
    B, S, H, P, G, N, C_CHUNK = 1, seq_len, 16, head_dim, 4, ssm_state_size, 128
    key = jax.random.PRNGKey(_SEED + 1009 + seq_len + head_dim + ssm_state_size)
    ks = jax.random.split(key, 8)
    x = (jax.random.normal(ks[0], (B, S, H, P), dtype=jnp.float32) * 0.08).astype(jnp.bfloat16)
    A = -(jax.random.uniform(ks[1], (H,), dtype=jnp.float32) * 0.4 + 0.05)
    Bp = (jax.random.normal(ks[2], (B, S, G, N), dtype=jnp.float32) * 0.08).astype(jnp.bfloat16)
    C_proj = (jax.random.normal(ks[3], (B, S, G, N), dtype=jnp.float32) * 0.08).astype(jnp.bfloat16)
    Dsk = (jax.random.normal(ks[4], (H,), dtype=jnp.float32) * 0.25).astype(jnp.float32)
    dt = (jax.random.uniform(ks[5], (B, S, H), dtype=jnp.float32) * 0.2 + 0.05).astype(jnp.float32)
    h0 = (jax.random.normal(ks[6], (B, H, P, N), dtype=jnp.float32) * 0.05).astype(jnp.float32)
    cot_y = (jax.random.normal(ks[7], (B, S, H * P), dtype=jnp.float32) * 0.05).astype(jnp.float32)

    tl_fn = _tl("state_space_v2")
    xla_fn = _xla("state_space_v2")

    def _run(fn, x_, A_, Bp_, C_, D_, dt_, h0_):
        return fn(x_, A_, Bp_, C_, D_, dt_, initial_state=h0_, n_groups=G, chunk_size=C_CHUNK)

    args = (x, A, Bp, C_proj, Dsk, dt, h0)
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
def test_state_space_v2_sm100_emits_tcgen05_cuda(has_segment_ids):
    """Verify generated CUDA for all 5 SM100 TMEM SSM-2 kernels emits tcgen05 when 100 <= cc < 120."""
    from ejkernel.kernels._tilelang.state_space_v2._impl import _is_sm100_tmem_gpu
    from ejkernel.kernels._tilelang.state_space_v2._kernel import (
        make_chunk_bwd_db_dc_sm100_tmem_prim_func,
        make_chunk_bwd_dh_out_sm100_tmem_prim_func,
        make_chunk_bwd_dx_ddt_sm100_tmem_prim_func,
        make_chunk_cumsum_and_states_sm100_tmem_prim_func,
        make_chunk_output_sm100_tmem_prim_func,
    )

    if not _is_sm100_tmem_gpu():
        pytest.skip("SM100 tcgen05 codegen check requires datacenter Blackwell GPU (100 <= cc < 120).")

    import tilelang

    common = dict(
        batch=1,
        seq_len=256,
        num_heads=64,
        n_groups=8,
        head_dim=64,
        ssm_state_size=128,
        chunk_size=128,
        dtype=jnp.bfloat16,
        has_segment_ids=has_segment_ids,
    )
    prims = {
        "cumsum_states": make_chunk_cumsum_and_states_sm100_tmem_prim_func(**common),
        "chunk_output": make_chunk_output_sm100_tmem_prim_func(**common, state_dtype=jnp.bfloat16),
        "bwd_dh_out": make_chunk_bwd_dh_out_sm100_tmem_prim_func(**common),
        "bwd_db_dc": make_chunk_bwd_db_dc_sm100_tmem_prim_func(
            **common,
            bc_out_dtype=jnp.bfloat16,
            state_dtype=jnp.bfloat16,
        ),
        "bwd_dx_ddt": make_chunk_bwd_dx_ddt_sm100_tmem_prim_func(**common, state_dtype=jnp.bfloat16),
    }
    for name, prim in prims.items():
        src = tilelang.compile(
            prim,
            out_idx=None,
            execution_backend="tvm_ffi",
            pass_configs={"tl.enable_fast_math": True},
            compile_flags=["-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
        ).get_kernel_source()
        assert "tcgen05" in src, f"Expected tcgen05 instructions in SM100 TMEM {name} CUDA source."


@pytest.mark.parametrize("has_segment_ids", [False, True])
def test_state_space_v2_sm100_tmem_multi_head_loop_parity_and_mbar_phase(has_segment_ids):
    """Regression test for SM100/SM103 mbarrier parity race & deadlock inside T.serial loops.

    Verifies at ``B=1, S=2048, H=128, G=8, P=64, N=128, L=128`` (where
    ``hr == 4`` so ``for r in T.serial(hr)`` executes 4 iterations per CTA and
    ``repeat == 16`` in ``bwd_db_dc``):
      (a) All 5 SM100 TMEM kernels emit ``tcgen05`` instructions with
          phase-tracked ``mbar_*.wait(p_*)`` and ZERO hardcoded
          ``mbar_*.wait(0)`` calls.
      (b) Full forward + backward numerical parity vs XLA holds across all
          128 heads (including odd ``r`` iterations) for both
          ``has_segment_ids=False`` and ``has_segment_ids=True``.
    """
    from ejkernel.kernels._tilelang.state_space_v2._impl import _is_sm100_tmem_gpu
    from ejkernel.kernels._tilelang.state_space_v2._kernel import (
        make_chunk_bwd_db_dc_sm100_tmem_prim_func,
        make_chunk_bwd_dh_out_sm100_tmem_prim_func,
        make_chunk_bwd_dx_ddt_sm100_tmem_prim_func,
        make_chunk_cumsum_and_states_sm100_tmem_prim_func,
        make_chunk_output_sm100_tmem_prim_func,
    )

    B, S, H, G, P, N, C_CHUNK = 1, 2048, 128, 8, 64, 128, 128

    if _is_sm100_tmem_gpu():
        import tilelang

        common = dict(
            batch=B,
            seq_len=S,
            num_heads=H,
            n_groups=G,
            head_dim=P,
            ssm_state_size=N,
            chunk_size=C_CHUNK,
            dtype=jnp.bfloat16,
            has_segment_ids=has_segment_ids,
        )
        prims = {
            "cumsum_states": make_chunk_cumsum_and_states_sm100_tmem_prim_func(**common),
            "chunk_output": make_chunk_output_sm100_tmem_prim_func(**common, state_dtype=jnp.bfloat16),
            "bwd_dh_out": make_chunk_bwd_dh_out_sm100_tmem_prim_func(**common),
            "bwd_db_dc": make_chunk_bwd_db_dc_sm100_tmem_prim_func(
                **common,
                bc_out_dtype=jnp.bfloat16,
                state_dtype=jnp.bfloat16,
            ),
            "bwd_dx_ddt": make_chunk_bwd_dx_ddt_sm100_tmem_prim_func(**common, state_dtype=jnp.bfloat16),
        }
        expected_mbars = {
            "cumsum_states": ("mbar_st",),
            "chunk_output": ("mbar_cb", "mbar_inter", "mbar_intra"),
            "bwd_dh_out": ("mbar_dh",),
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
            assert "tcgen05" in src, f"Expected tcgen05 instructions in SM100 TMEM {name} CUDA source."
            bad_wait = hardcoded_wait0_re.search(src)
            assert bad_wait is None, (
                f"Found hardcoded .wait(0) in SM100 TMEM {name} (has_segment_ids={has_segment_ids}): {bad_wait.group(0)}"
            )
            for mbar_name in expected_mbars[name]:
                assert re.search(
                    rf"\b{mbar_name}(?:_[0-9]+)?(?:\[[^\]]*\])?\.wait\(\s*(?!0\s*\))[^)]+\)",
                    src,
                ), (
                    f"Expected phase-tracked {mbar_name}.wait(p_*) in SM100 TMEM {name} "
                    f"(has_segment_ids={has_segment_ids})."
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
            assert not misaligned, (
                f"Found non-1024B-aligned tcgen05 descriptor offset in SM100 TMEM {name}: {misaligned}"
            )
            if name == "bwd_dx_ddt":
                bounds = [int(m.group(1)) for m in re.finditer(r"__launch_bounds__\(\s*(\d+)", src)]
                assert bounds and all(b <= 256 for b in bounds), (
                    f"Expected __launch_bounds__ <= 256 in SM100 TMEM bwd_dx_ddt, got {bounds}"
                )

    key = jax.random.PRNGKey(_SEED + 2048 + int(has_segment_ids))
    ks = jax.random.split(key, 8)
    x = (jax.random.normal(ks[0], (B, S, H, P), dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
    A = -(jax.random.uniform(ks[1], (H,), dtype=jnp.float32) * 0.4 + 0.05)
    Bp = (jax.random.normal(ks[2], (B, S, G, N), dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
    C_proj = (jax.random.normal(ks[3], (B, S, G, N), dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
    Dsk = (jax.random.normal(ks[4], (H,), dtype=jnp.float32) * 0.25).astype(jnp.float32)
    dt = (jax.random.uniform(ks[5], (B, S, H), dtype=jnp.float32) * 0.2 + 0.05).astype(jnp.float32)
    h0 = (jax.random.normal(ks[6], (B, H, P, N), dtype=jnp.float32) * 0.05).astype(jnp.float32)
    cot_y = (jax.random.normal(ks[7], (B, S, H * P), dtype=jnp.float32) * 0.02).astype(jnp.float32)

    seg_ids = None
    if has_segment_ids:
        seg_row = jnp.concatenate(
            [
                jnp.full((500,), 0, dtype=jnp.int32),
                jnp.full((600,), 1, dtype=jnp.int32),
                jnp.full((550,), 2, dtype=jnp.int32),
                jnp.full((350,), 3, dtype=jnp.int32),
                jnp.full((48,), -1, dtype=jnp.int32),
            ]
        )
        seg_ids = seg_row[None, :]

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
            chunk_size=C_CHUNK,
        )

    args = (x, A, Bp, C_proj, Dsk, dt, h0)
    y_tl, hf_tl, _ = jax.jit(lambda *a: _run(tl_fn, *a))(*args)
    y_xla, hf_xla, _ = jax.jit(lambda *a: _run(xla_fn, *a))(*args)
    assert _max_abs(y_tl, y_xla) < 4e-2, f"fwd y diff too large: {_max_abs(y_tl, y_xla)}"
    assert _max_abs(hf_tl, hf_xla) < 5e-2, f"fwd hf diff too large: {_max_abs(hf_tl, hf_xla)}"
    if has_segment_ids:
        assert float(jnp.max(jnp.abs(y_tl[:, 2000:, :]))) == 0.0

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
