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

"""TileLang parity and gradient tests for grouped_matmul."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import pytest
from ejkernel.modules.operations import grouped_matmul as grouped_matmul_op

from ._helpers import _SEED, _max_abs, _randn, _tl, _xla

_ALGORITHM = "grouped_matmul"


@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_grouped_matmul_parity(transpose_rhs):
    M, K, N = 64, 32, 16
    num_groups = 4
    group_size = M // num_groups
    key = jax.random.PRNGKey(_SEED)
    ks = jax.random.split(key, 3)
    lhs = _randn(ks[0], (M, K), scale=0.3)
    rhs_k_n = _randn(ks[1], (num_groups, K, N), scale=0.3)
    rhs = jnp.swapaxes(rhs_k_n, 1, 2) if transpose_rhs else rhs_k_n
    existing_out = _randn(ks[2], (M, N), scale=0.05)
    group_sizes = jnp.full((num_groups,), group_size, dtype=jnp.int32)
    kwargs = {"existing_out": existing_out, "transpose_rhs": transpose_rhs}
    out_tl = _tl(_ALGORITHM)(lhs, rhs, group_sizes, **kwargs)
    out_xla = _xla(_ALGORITHM)(lhs, rhs, group_sizes, **kwargs)
    assert _max_abs(out_tl, out_xla) < 5e-2

    def loss(fn, lhs_, rhs_, existing_):
        out = fn(lhs_, rhs_, group_sizes, existing_out=existing_, transpose_rhs=transpose_rhs)
        return jnp.sum(out.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3))(_tl(_ALGORITHM), lhs, rhs, existing_out)
    g_x = jax.grad(loss, argnums=(1, 2, 3))(_xla(_ALGORITHM), lhs, rhs, existing_out)
    for a_tl, a_x, grad_name in zip(g_tl, g_x, "lhs rhs existing".split(), strict=True):
        assert _max_abs(a_tl, a_x) < 5e-2, f"grad d{grad_name} too large"


def test_grouped_matmul_group_offset():
    K, N = 16, 12
    group_sizes = jnp.array([5, 7, 9, 3], dtype=jnp.int32)
    group_offset = jnp.array([1], dtype=jnp.int32)
    M = 16
    num_groups = 2
    key = jax.random.PRNGKey(_SEED + 37)
    k1, k2, k3 = jax.random.split(key, 3)
    lhs = _randn(k1, (M, K), scale=0.25)
    rhs = _randn(k2, (num_groups, K, N), scale=0.25)
    existing_out = _randn(k3, (M, N), scale=0.05)
    kwargs = {"group_offset": group_offset, "existing_out": existing_out}
    out_tl = _tl(_ALGORITHM)(lhs, rhs, group_sizes, **kwargs)
    local_sizes = group_sizes[1:3]
    group_ids = jnp.repeat(jnp.arange(num_groups, dtype=jnp.int32), local_sizes, total_repeat_length=M)
    out_ref = jax.vmap(lambda row, group: row @ rhs[group])(lhs.astype(jnp.float32), group_ids).astype(jnp.float16)
    out_ref = out_ref + existing_out
    assert _max_abs(out_tl, out_ref) < 5e-2

    def loss_tl(lhs_, rhs_, existing_):
        out = _tl(_ALGORITHM)(lhs_, rhs_, group_sizes, group_offset=group_offset, existing_out=existing_)
        return jnp.sum(out.astype(jnp.float32))

    def loss_ref(lhs_, rhs_, existing_):
        out = jax.vmap(lambda row, group: row @ rhs_[group])(lhs_.astype(jnp.float32), group_ids).astype(jnp.float16)
        return jnp.sum((out + existing_).astype(jnp.float32))

    g_tl = jax.grad(loss_tl, argnums=(0, 1, 2))(lhs, rhs, existing_out)
    g_x = jax.grad(loss_ref, argnums=(0, 1, 2))(lhs, rhs, existing_out)
    for a_tl, a_x, grad_name in zip(g_tl, g_x, "lhs rhs existing".split(), strict=True):
        assert _max_abs(a_tl, a_x) < 5e-2, f"group_offset grad d{grad_name} too large"


@pytest.mark.parametrize("fuse_act", ["relu2", "silu", "gelu", "swiglu", "geglu"])
@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize("with_existing", [False, True])
def test_grouped_matmul_fused_activations_fwd_bwd(fuse_act, transpose_rhs, with_existing):
    M, K = 320, 128
    is_gated = fuse_act in ("swiglu", "geglu")
    N_out = 192
    N_rhs = 2 * N_out if is_gated else N_out
    num_groups = 5
    group_sizes = jnp.array([73, 0, 131, 45, 51], dtype=jnp.int32)  # sum=300 < M=320 (20 tail rows + empty group)

    key = jax.random.PRNGKey(_SEED + 101)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    lhs = (jax.random.normal(k1, (M, K), dtype=jnp.float32) * 0.15).astype(jnp.bfloat16)
    rhs_k_n = (jax.random.normal(k2, (num_groups, K, N_rhs), dtype=jnp.float32) * 0.15).astype(jnp.bfloat16)
    rhs = jnp.swapaxes(rhs_k_n, 1, 2) if transpose_rhs else rhs_k_n
    existing_out = (
        (jax.random.normal(k3, (M, N_out), dtype=jnp.float32) * 0.1).astype(jnp.bfloat16) if with_existing else None
    )
    cotangent = (jax.random.normal(k4, (M, N_out), dtype=jnp.float32) * 0.25).astype(jnp.bfloat16)

    tl_fn = _tl(_ALGORITHM)
    xla_fn = _xla(_ALGORITHM)

    @functools.partial(jax.jit, static_argnums=(0,))
    def run_fwd(fn, lhs_, rhs_, ext_):
        return fn(
            lhs_,
            rhs_,
            group_sizes,
            preferred_element_type=jnp.bfloat16,
            existing_out=ext_,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )

    out_tl = run_fwd(tl_fn, lhs, rhs, existing_out)
    out_xla = run_fwd(xla_fn, lhs, rhs, existing_out)
    assert out_tl.shape == (M, N_out)
    assert out_tl.dtype == jnp.bfloat16
    assert _max_abs(out_tl, out_xla) < 6e-2, f"{fuse_act} fwd mismatch"

    def loss(fn, lhs_, rhs_, ext_):
        out = fn(
            lhs_,
            rhs_,
            group_sizes,
            preferred_element_type=jnp.bfloat16,
            existing_out=ext_,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )
        return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32))

    if with_existing:
        g_tl = jax.jit(lambda l_, r_, e_: jax.grad(loss, argnums=(1, 2, 3))(tl_fn, l_, r_, e_))(lhs, rhs, existing_out)
        g_xla = jax.jit(lambda l_, r_, e_: jax.grad(loss, argnums=(1, 2, 3))(xla_fn, l_, r_, e_))(lhs, rhs, existing_out)
        names = ("lhs", "rhs", "existing")
    else:
        g_tl = jax.jit(lambda l_, r_: jax.grad(loss, argnums=(1, 2))(tl_fn, l_, r_, None))(lhs, rhs)
        g_xla = jax.jit(lambda l_, r_: jax.grad(loss, argnums=(1, 2))(xla_fn, l_, r_, None))(lhs, rhs)
        names = ("lhs", "rhs")

    for a_tl, a_x, grad_name in zip(g_tl, g_xla, names, strict=True):
        assert _max_abs(a_tl, a_x) < 1.5e-1, f"{fuse_act} grad d{grad_name} mismatch"
    # Empty group 1 must receive exact zero weight gradient.
    assert float(jnp.max(jnp.abs(g_tl[1][1]))) == 0.0
    # Unassigned tail rows [300:320] must receive exact zero lhs gradient.
    assert float(jnp.max(jnp.abs(g_tl[0][300:]))) == 0.0


@pytest.mark.parametrize("n_dim", [320, 512])
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_grouped_matmul_blackwell_large_tiles_parity(n_dim, transpose_rhs):
    """Exercise Blackwell SM100 128x256x64 forward + 3-stage pipelined drhs on ragged M >= 4096."""
    M, K, N = 4096, 256, n_dim
    num_groups = 16
    # Mix empty experts, sub-tile experts, multi-tile experts, and tail rows (sum = 4050 < 4096).
    group_sizes = jnp.array(
        [0, 311, 256, 17, 519, 0, 384, 193, 275, 412, 64, 129, 491, 333, 666, 0],
        dtype=jnp.int32,
    )
    key = jax.random.PRNGKey(_SEED + 211 + n_dim)
    k1, k2, k3 = jax.random.split(key, 3)
    lhs = (jax.random.normal(k1, (M, K), dtype=jnp.float32) * 0.1).astype(jnp.bfloat16)
    rhs_k_n = (jax.random.normal(k2, (num_groups, K, N), dtype=jnp.float32) * 0.1).astype(jnp.bfloat16)
    rhs = jnp.swapaxes(rhs_k_n, 1, 2) if transpose_rhs else rhs_k_n
    cotangent = (jax.random.normal(k3, (M, N), dtype=jnp.float32) * 0.1).astype(jnp.bfloat16)

    @functools.partial(jax.jit, static_argnums=(0,))
    def fwd_bwd(platform_name, lhs_, rhs_):
        def loss(l_, r_):
            out = grouped_matmul_op(
                l_,
                r_,
                group_sizes,
                preferred_element_type=jnp.bfloat16,
                transpose_rhs=transpose_rhs,
                platform=platform_name,
            )
            return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32)), out

        (_, out), (dlhs, drhs) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(lhs_, rhs_)
        return out, dlhs, drhs

    out_tl, dlhs_tl, drhs_tl = fwd_bwd("tilelang", lhs, rhs)
    out_xla, dlhs_xla, drhs_xla = fwd_bwd("xla", lhs, rhs)

    assert _max_abs(out_tl, out_xla) < 6e-2
    assert _max_abs(dlhs_tl, dlhs_xla) < 1e-1
    assert _max_abs(drhs_tl, drhs_xla) < 1.5e-1
    for empty_g in (0, 5, 15):
        assert float(jnp.max(jnp.abs(drhs_tl[empty_g]))) == 0.0
    assert float(jnp.max(jnp.abs(out_tl[4050:]))) == 0.0
    assert float(jnp.max(jnp.abs(dlhs_tl[4050:]))) == 0.0


@pytest.mark.parametrize("shape_case", ["nemotron_up", "nemotron_down", "dsv4"])
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_grouped_matmul_sm100_tmem_nemotron_and_dsv4_parity(shape_case, transpose_rhs):
    """Verify SM100 TMEM + tcgen05 fwd/dlhs/drhs parity on Nemotron (2688x1856) and DSv4 (4096x4096) shapes."""
    if shape_case == "nemotron_up":
        M, K, N = 1024, 2688, 1856
    elif shape_case == "nemotron_down":
        M, K, N = 1024, 1856, 2688
    else:
        M, K, N = 1024, 4096, 4096
    num_groups = 10
    # Exercises empty groups (first & last), sub-BM (17), single full BM (64),
    # 1 full + 1 tail (65), 2 full < stages (128, 191), exact stages*BM (192),
    # > stages*BM with remainder (200, 147), and 20 tail rows (sum=1004 < 1024).
    group_sizes = jnp.array([0, 17, 64, 65, 128, 191, 192, 200, 147, 0], dtype=jnp.int32)

    key = jax.random.PRNGKey(_SEED + 307 + hash(shape_case) % 997)
    k1, k2, k3 = jax.random.split(key, 3)
    lhs = (jax.random.normal(k1, (M, K), dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
    rhs_k_n = (jax.random.normal(k2, (num_groups, K, N), dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
    rhs = jnp.swapaxes(rhs_k_n, 1, 2) if transpose_rhs else rhs_k_n
    cotangent = (jax.random.normal(k3, (M, N), dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)

    @functools.partial(jax.jit, static_argnums=(0,))
    def fwd_bwd(platform_name, lhs_, rhs_):
        def loss(l_, r_):
            out = grouped_matmul_op(
                l_,
                r_,
                group_sizes,
                preferred_element_type=jnp.bfloat16,
                transpose_rhs=transpose_rhs,
                platform=platform_name,
            )
            return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32)), out

        (_, out), (dlhs, drhs) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(lhs_, rhs_)
        return out, dlhs, drhs

    out_tl, dlhs_tl, drhs_tl = fwd_bwd("tilelang", lhs, rhs)
    out_xla, dlhs_xla, drhs_xla = fwd_bwd("xla", lhs, rhs)

    assert _max_abs(out_tl, out_xla) < 1e-1
    assert _max_abs(dlhs_tl, dlhs_xla) < 1.5e-1
    assert _max_abs(drhs_tl, drhs_xla) < 2e-1
    for empty_g in (0, 9):
        assert float(jnp.max(jnp.abs(drhs_tl[empty_g]))) == 0.0
    assert float(jnp.max(jnp.abs(out_tl[1004:]))) == 0.0
    assert float(jnp.max(jnp.abs(dlhs_tl[1004:]))) == 0.0


@pytest.mark.parametrize("fuse_act", ["relu2", "swiglu", "geglu"])
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_grouped_matmul_sm100_tmem_non_multiple_and_all_empty(fuse_act, transpose_rhs):
    """Verify non-multiple M/N/K (K % 16 == 0, N % 8 == 0), fused fwd-only + bwd, and all-empty experts."""
    M, K = 1040, 208  # non-multiple of BM=128 and BK=64 (K % 16 == 0)
    is_gated = fuse_act in ("swiglu", "geglu")
    N_out = 264  # non-multiple of BN=128/256 (N_out % 8 == 0)
    N_rhs = 2 * N_out if is_gated else N_out
    num_groups = 8
    group_sizes = jnp.array([0, 133, 64, 257, 192, 0, 311, 51], dtype=jnp.int32)  # sum=1008 < 1040
    empty_sizes = jnp.zeros((num_groups,), dtype=jnp.int32)

    key = jax.random.PRNGKey(_SEED + 419)
    k1, k2, k3 = jax.random.split(key, 3)
    lhs = (jax.random.normal(k1, (M, K), dtype=jnp.float32) * 0.1).astype(jnp.bfloat16)
    rhs_k_n = (jax.random.normal(k2, (num_groups, K, N_rhs), dtype=jnp.float32) * 0.1).astype(jnp.bfloat16)
    rhs = jnp.swapaxes(rhs_k_n, 1, 2) if transpose_rhs else rhs_k_n
    cotangent = (jax.random.normal(k3, (M, N_out), dtype=jnp.float32) * 0.1).astype(jnp.bfloat16)

    tl_fn = _tl(_ALGORITHM)
    xla_fn = _xla(_ALGORITHM)

    # Forward-only (exercises fused dual-TMEM swiglu/geglu path on SM100)
    out_tl = jax.jit(
        lambda l_, r_, gs_: tl_fn(
            l_,
            r_,
            gs_,
            preferred_element_type=jnp.bfloat16,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )
    )(lhs, rhs, group_sizes)
    out_xla = jax.jit(
        lambda l_, r_, gs_: xla_fn(
            l_,
            r_,
            gs_,
            preferred_element_type=jnp.bfloat16,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )
    )(lhs, rhs, group_sizes)
    assert _max_abs(out_tl, out_xla) < 8e-2
    assert float(jnp.max(jnp.abs(out_tl[1008:]))) == 0.0

    # Trainable fwd + bwd parity on non-multiple M/N/K with fused activations.
    def loss_active(fn, l_, r_):
        out = fn(
            l_,
            r_,
            group_sizes,
            preferred_element_type=jnp.bfloat16,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )
        return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32))

    dlhs_tl, drhs_tl = jax.jit(lambda l_, r_: jax.grad(loss_active, argnums=(1, 2))(tl_fn, l_, r_))(lhs, rhs)
    dlhs_xla, drhs_xla = jax.jit(lambda l_, r_: jax.grad(loss_active, argnums=(1, 2))(xla_fn, l_, r_))(lhs, rhs)
    assert _max_abs(dlhs_tl, dlhs_xla) < 1.5e-1
    assert _max_abs(drhs_tl, drhs_xla) < 2e-1
    for empty_g in (0, 5):
        assert float(jnp.max(jnp.abs(drhs_tl[empty_g]))) == 0.0
    assert float(jnp.max(jnp.abs(dlhs_tl[1008:]))) == 0.0

    # All-empty groups must produce exact zeros in fwd, dlhs, and drhs.
    def loss_empty(l_, r_):
        out = tl_fn(
            l_,
            r_,
            empty_sizes,
            preferred_element_type=jnp.bfloat16,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )
        return jnp.sum(out.astype(jnp.float32) * cotangent.astype(jnp.float32)), out

    (_, out_empty), (dlhs_empty, drhs_empty) = jax.jit(jax.value_and_grad(loss_empty, argnums=(0, 1), has_aux=True))(
        lhs, rhs
    )
    assert float(jnp.max(jnp.abs(out_empty))) == 0.0
    assert float(jnp.max(jnp.abs(dlhs_empty))) == 0.0
    assert float(jnp.max(jnp.abs(drhs_empty))) == 0.0


def test_grouped_matmul_sm100_emits_tcgen05_cuda():
    """Verify generated CUDA for SM100 TMEM fwd, gated fwd, and drhs emits tcgen05 + TMA at __launch_bounds__(256)."""
    import re

    from ejkernel.kernels._tilelang.grouped_matmul._impl import _is_sm100_blackwell
    from ejkernel.kernels._tilelang.grouped_matmul._kernel import (
        make_fwd_gated_sm100_tmem_prim_func,
        make_fwd_sm100_tmem_prim_func,
        make_rhs_bwd_sm100_tmem_prim_func,
    )

    if not _is_sm100_blackwell():
        pytest.skip("SM100 tcgen05 codegen check requires Blackwell SM100-SM110 GPU.")

    import tilelang

    prims = {
        "fwd": make_fwd_sm100_tmem_prim_func(
            m=2048,
            n=1856,
            k=2688,
            num_groups=8,
            block_m=128,
            block_n=256,
            block_k=64,
            dtype=jnp.bfloat16,
            out_dtype=jnp.bfloat16,
            threads=128,
            num_stages=4,
        ),
        "fwd_swiglu": make_fwd_gated_sm100_tmem_prim_func(
            m=2048,
            n_rhs=4096,
            k=2048,
            num_groups=8,
            block_m=128,
            block_n=128,
            block_k=64,
            dtype=jnp.bfloat16,
            out_dtype=jnp.bfloat16,
            fuse_act="swiglu",
            threads=128,
            num_stages=3,
        ),
        "drhs": make_rhs_bwd_sm100_tmem_prim_func(
            m=2048,
            n=1856,
            k=2688,
            num_groups=8,
            block_m=64,
            block_k=128,
            block_n=256,
            dtype=jnp.bfloat16,
            out_dtype=jnp.bfloat16,
            threads=128,
            num_stages=3,
        ),
    }
    for name, prim in prims.items():
        src = tilelang.compile(
            prim,
            out_idx=None,
            execution_backend="tvm_ffi",
            compile_flags=["-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
        ).get_kernel_source()
        assert "tcgen05" in src, f"Expected tcgen05 instructions in SM100 TMEM {name} CUDA source."
        assert "tma_load" in src, f"Expected hardware TMA loads in SM100 TMEM {name} CUDA source."
        bounds = [int(m.group(1)) for m in re.finditer(r"__launch_bounds__\(\s*(\d+)", src)]
        assert bounds and all(b <= 256 for b in bounds), f"Expected __launch_bounds__ <= 256 in {name}, got {bounds}"


@pytest.mark.parametrize("fuse_act", ["swiglu", "geglu", "clamped_swiglu"])
@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize("with_existing_out", [False, True])
def test_grouped_matmul_dual_gated_tilelang_and_triton_parity(fuse_act, transpose_rhs, with_existing_out):
    """Verify zero-copy dual-RHS gated GMM (TileLang SM100 TMEM and Triton) vs XLA."""
    from ejkernel.kernels._tilelang.grouped_matmul import grouped_matmul_dual_gated_tilelang
    from ejkernel.kernels._triton.grouped_matmul import grouped_matmul_dual_gated_triton_fwd

    M, K, N_out, num_groups = 528, 256, 256, 8
    group_sizes = jnp.array([0, 71, 128, 63, 0, 145, 97, 0], dtype=jnp.int32)  # sum=504 < 528
    act_limit = 7.0 if fuse_act == "clamped_swiglu" else None

    key = jax.random.PRNGKey(_SEED + 577)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    # Use larger scale for clamped_swiglu so gate and up actively cross +/-act_limit.
    scale = 1.2 if fuse_act == "clamped_swiglu" else 0.1
    lhs = (jax.random.normal(k1, (M, K), dtype=jnp.float32) * scale).astype(jnp.bfloat16)
    wg_kn = (jax.random.normal(k2, (num_groups, K, N_out), dtype=jnp.float32) * 0.25).astype(jnp.bfloat16)
    wu_kn = (jax.random.normal(k3, (num_groups, K, N_out), dtype=jnp.float32) * 0.25).astype(jnp.bfloat16)
    rhs_gate = jnp.swapaxes(wg_kn, 1, 2) if transpose_rhs else wg_kn
    rhs_up = jnp.swapaxes(wu_kn, 1, 2) if transpose_rhs else wu_kn
    existing_out = (
        (jax.random.normal(k4, (M, N_out), dtype=jnp.float32) * 0.2).astype(jnp.bfloat16) if with_existing_out else None
    )

    xla_fn = _xla(_ALGORITHM)
    gate_ref = xla_fn(lhs, rhs_gate, group_sizes, preferred_element_type=jnp.float32, transpose_rhs=transpose_rhs)
    up_ref = xla_fn(lhs, rhs_up, group_sizes, preferred_element_type=jnp.float32, transpose_rhs=transpose_rhs)
    if fuse_act == "swiglu":
        act_ref = jax.nn.silu(gate_ref) * up_ref
    elif fuse_act == "geglu":
        act_ref = jax.nn.gelu(gate_ref, approximate=True) * up_ref
    else:
        act_ref = jax.nn.silu(jnp.minimum(gate_ref, act_limit)) * jnp.clip(up_ref, -act_limit, act_limit)
    active_mask = (jnp.arange(M, dtype=jnp.int32) < jnp.sum(group_sizes))[:, None]
    act_ref = jnp.where(active_mask, act_ref, 0.0)
    if existing_out is not None:
        ref = (act_ref + existing_out.astype(jnp.float32)).astype(jnp.bfloat16)
    else:
        ref = act_ref.astype(jnp.bfloat16)

    out_tl = jax.jit(
        lambda l_, rg_, ru_, gs_, eo_: grouped_matmul_dual_gated_tilelang(
            l_,
            rg_,
            ru_,
            gs_,
            preferred_element_type=jnp.bfloat16,
            existing_out=eo_,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
            act_limit=act_limit,
        )
    )(lhs, rhs_gate, rhs_up, group_sizes, existing_out)

    out_tr = jax.jit(
        lambda l_, rg_, ru_, gs_, eo_: grouped_matmul_dual_gated_triton_fwd(
            l_,
            rg_,
            ru_,
            gs_,
            preferred_element_type=jnp.bfloat16,
            existing_out=eo_,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
            act_limit=act_limit,
        )
    )(lhs, rhs_gate, rhs_up, group_sizes, existing_out)

    atol = 0.26 if fuse_act == "clamped_swiglu" else 8e-2
    rtol = 2e-2
    assert bool(jnp.allclose(out_tl.astype(jnp.float32), ref.astype(jnp.float32), atol=atol, rtol=rtol))
    assert bool(jnp.allclose(out_tr.astype(jnp.float32), ref.astype(jnp.float32), atol=atol, rtol=rtol))
    if existing_out is None:
        assert float(jnp.max(jnp.abs(out_tl[504:]))) == 0.0
        assert float(jnp.max(jnp.abs(out_tr[504:]))) == 0.0
    else:
        assert _max_abs(out_tl[504:], existing_out[504:]) == 0.0
        assert _max_abs(out_tr[504:], existing_out[504:]) == 0.0
