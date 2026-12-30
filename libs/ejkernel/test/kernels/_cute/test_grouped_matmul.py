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

# ruff: noqa: E402

"""GPU correctness, gradient, NaN-safety, and auto-routing tests for CuTe grouped matmul."""

import importlib.util

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_has_cutlass = importlib.util.find_spec("cutlass") is not None
if not _has_cutlass:
    pytest.skip("CUTLASS CuTe DSL not installed", allow_module_level=True)
if jax.devices()[0].platform != "gpu":
    pytest.skip("CuTe grouped_matmul tests require a GPU backend", allow_module_level=True)

from ejkernel.callib._cute_ffi import has_cute_ffi_support
from ejkernel.kernels._cute.grouped_matmul import (
    grouped_matmul as cute_grouped_matmul,
)
from ejkernel.kernels._cute.grouped_matmul import (
    has_blackwell_cute_gmm_support,
)
from ejkernel.kernels._cute.grouped_matmul._cute_impl_bwd import grouped_matmul_cute_drhs
from ejkernel.kernels._cute.grouped_matmul._cute_impl_fwd import _apply_fuse_act_jax
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.kernels._xla.grouped_matmul import grouped_matmul as xla_grouped_matmul
from ejkernel.modules.operations.grouped_matmul import GroupedMatmul
from ejkernel.modules.operations.grouped_matmul import grouped_matmul as op_grouped_matmul
from ejkernel.ops import Invocation

if not has_cute_ffi_support():
    pytest.skip("CuTe TVM-FFI support is required for CuTe grouped_matmul tests", allow_module_level=True)


def _has_triton_gpu() -> bool:
    try:
        kernel_registry.get("grouped_matmul", platform=Platform.TRITON, backend=Backend.GPU)
        return True
    except Exception:
        return False


def _xla_ref_with_act(lhs, rhs, group_sizes, *, transpose_rhs=False, fuse_act=None, existing_out=None):
    raw = xla_grouped_matmul(
        lhs.astype(jnp.float32),
        rhs.astype(jnp.float32),
        group_sizes,
        preferred_element_type=jnp.float32,
        transpose_rhs=transpose_rhs,
        precision=jax.lax.Precision.HIGHEST,
    )
    if fuse_act is not None:
        assigned = jnp.minimum(jnp.int32(lhs.shape[0]), jnp.sum(group_sizes[: rhs.shape[0]].astype(jnp.int32)))
        row_mask = jnp.arange(lhs.shape[0], dtype=jnp.int32)[:, None] < assigned
        raw = jnp.where(row_mask, _apply_fuse_act_jax(raw, fuse_act), jnp.float32(0.0))
    if existing_out is not None:
        raw = raw + existing_out.astype(jnp.float32)
    return raw


def _assert_bf16_parity(got: jax.Array, ref: jax.Array, *, rel_l2_tol: float = 1.5e-2, name: str = ""):
    g = np.asarray(got.astype(jnp.float32))
    r = np.asarray(ref.astype(jnp.float32))
    assert not np.isnan(g).any(), f"{name}: NaN detected in output"
    assert not np.isinf(g).any(), f"{name}: Inf detected in output"
    diff = g - r
    rel_l2 = float(np.linalg.norm(diff.ravel())) / (float(np.linalg.norm(r.ravel())) + 1e-12)
    max_abs = float(np.abs(diff).max()) if diff.size > 0 else 0.0
    max_ref = float(np.abs(r).max()) if r.size > 0 else 0.0
    max_tol = max(0.05, 0.03 * max_ref)
    assert rel_l2 <= rel_l2_tol, f"{name}: rel_l2={rel_l2:.6f} > {rel_l2_tol} (max_abs={max_abs:.6f})"
    assert max_abs <= max_tol, f"{name}: max_abs={max_abs:.6f} > {max_tol:.6f} (rel_l2={rel_l2:.6f})"


def _make_perturbed_group_sizes(m: int, num_groups: int, seed: int = 17) -> jax.Array:
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0.75, 1.25, size=(num_groups,))
    raw = np.floor(weights / weights.sum() * m).astype(np.int64)
    diff = m - int(raw.sum())
    if diff > 0:
        raw[:diff] += 1
    elif diff < 0:
        order = np.argsort(-raw)
        for idx in order[:(-diff)]:
            raw[idx] -= 1
    return jnp.asarray(raw.astype(np.int32), dtype=jnp.int32)


def _make_inputs(m: int, k: int, n: int, num_groups: int, *, transpose_rhs: bool = False, seed: int = 0):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    lhs = (jax.random.normal(k1, (m, k), dtype=jnp.float32) * (1.0 / np.sqrt(float(k)))).astype(jnp.bfloat16)
    rhs_shape = (num_groups, n, k) if transpose_rhs else (num_groups, k, n)
    rhs = (jax.random.normal(k2, rhs_shape, dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    dout = (jax.random.normal(k3, (m, n), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    return lhs, rhs, dout


@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize("fuse_act", [None, "relu2", "silu", "gelu"])
def test_grouped_matmul_cute_fwd_and_grad_parity(transpose_rhs: bool, fuse_act: str | None):
    m, k, n, num_groups = 1024, 256, 384, 8
    lhs, rhs, dout = _make_inputs(m, k, n, num_groups, transpose_rhs=transpose_rhs, seed=101 + int(transpose_rhs))
    # Unaligned64 group sizes + empty experts + unassigned trailing rows (sum=920 < 1024).
    group_sizes = jnp.asarray([37, 0, 293, 1, 128, 129, 0, 332], dtype=jnp.int32)

    def cute_loss(a, b):
        y = cute_grouped_matmul(
            a,
            b,
            group_sizes,
            preferred_element_type=jnp.bfloat16,
            tiling=None,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )
        return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32))

    def xla_loss(a, b):
        y = _xla_ref_with_act(a, b, group_sizes, transpose_rhs=transpose_rhs, fuse_act=fuse_act)
        return jnp.sum(y * dout.astype(jnp.float32))

    out_cute = jax.jit(
        lambda a, b: cute_grouped_matmul(
            a,
            b,
            group_sizes,
            preferred_element_type=jnp.bfloat16,
            tiling=None,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )
    )(lhs, rhs)
    out_ref = _xla_ref_with_act(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, fuse_act=fuse_act)
    _assert_bf16_parity(out_cute, out_ref, name=f"fwd(tr={transpose_rhs},act={fuse_act})")
    assert float(jnp.max(jnp.abs(out_cute[920:].astype(jnp.float32)))) == 0.0

    dlhs_cute, drhs_cute = jax.jit(jax.grad(cute_loss, argnums=(0, 1)))(lhs, rhs)
    dlhs_ref, drhs_ref = jax.jit(jax.grad(xla_loss, argnums=(0, 1)))(lhs, rhs)
    _assert_bf16_parity(dlhs_cute, dlhs_ref, rel_l2_tol=2e-2, name=f"dlhs(tr={transpose_rhs},act={fuse_act})")
    _assert_bf16_parity(drhs_cute, drhs_ref, rel_l2_tol=2e-2, name=f"drhs(tr={transpose_rhs},act={fuse_act})")
    assert float(jnp.max(jnp.abs(dlhs_cute[920:].astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(drhs_cute[1].astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(drhs_cute[6].astype(jnp.float32)))) == 0.0

    if _has_triton_gpu():
        triton_impl = kernel_registry.get("grouped_matmul", platform=Platform.TRITON, backend=Backend.GPU)
        out_triton = jax.jit(
            lambda a, b: triton_impl(
                a,
                b,
                group_sizes,
                preferred_element_type=jnp.bfloat16,
                tiling=None,
                transpose_rhs=transpose_rhs,
                fuse_act=fuse_act,
            )
        )(lhs, rhs)
        _assert_bf16_parity(out_cute, out_triton, name=f"fwd_vs_triton(tr={transpose_rhs},act={fuse_act})")


@pytest.mark.parametrize(
    "name,m,k,n,num_groups,transpose_rhs,fuse_act",
    [
        ("nemotron35_up_relu2", 4096, 2688, 1856, 16, False, "relu2"),
        ("nemotron35_down", 4096, 1856, 2688, 16, False, None),
        ("deepseek_v41", 4096, 2048, 2048, 16, False, None),
        ("nemotron35_up_tr1", 4096, 1856, 2688, 16, True, None),
    ],
)
def test_grouped_matmul_cute_moe_shapes_and_multi_shape_reuse(
    name: str,
    m: int,
    k: int,
    n: int,
    num_groups: int,
    transpose_rhs: bool,
    fuse_act: str | None,
):
    lhs, rhs, dout = _make_inputs(m, k, n, num_groups, transpose_rhs=transpose_rhs, seed=303)
    group_sizes = _make_perturbed_group_sizes(m, num_groups, seed=404)

    @jax.jit
    def _run_fwd_and_bwd(a, b, dy):
        def _loss(x, w):
            y = cute_grouped_matmul(
                x,
                w,
                group_sizes,
                preferred_element_type=jnp.bfloat16,
                tiling=None,
                transpose_rhs=transpose_rhs,
                fuse_act=fuse_act,
            )
            return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32))

        y_out = cute_grouped_matmul(
            a,
            b,
            group_sizes,
            preferred_element_type=jnp.bfloat16,
            tiling=None,
            transpose_rhs=transpose_rhs,
            fuse_act=fuse_act,
        )
        gx, gw = jax.grad(_loss, argnums=(0, 1))(a, b)
        return y_out, gx, gw

    y1, gx1, gw1 = _run_fwd_and_bwd(lhs, rhs, dout)
    y2, gx2, gw2 = _run_fwd_and_bwd(lhs, rhs, dout)
    assert float(jnp.max(jnp.abs(y1.astype(jnp.float32) - y2.astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(gx1.astype(jnp.float32) - gx2.astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(gw1.astype(jnp.float32) - gw2.astype(jnp.float32)))) == 0.0

    ref_y = _xla_ref_with_act(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, fuse_act=fuse_act)
    _assert_bf16_parity(y1, ref_y, name=f"{name}_fwd")

    def _ref_loss(x, w):
        return jnp.sum(
            _xla_ref_with_act(x, w, group_sizes, transpose_rhs=transpose_rhs, fuse_act=fuse_act)
            * dout.astype(jnp.float32)
        )

    ref_gx, ref_gw = jax.jit(jax.grad(_ref_loss, argnums=(0, 1)))(lhs, rhs)
    _assert_bf16_parity(gx1, ref_gx, rel_l2_tol=2e-2, name=f"{name}_dlhs")
    _assert_bf16_parity(gw1, ref_gw, rel_l2_tol=2e-2, name=f"{name}_drhs")


@pytest.mark.parametrize(
    "k,n,transpose_rhs",
    [(256, 256, False), (256, 192, False), (256, 128, True), (320, 448, False)],
)
def test_grouped_matmul_cute_drhs_nan_boundary_isolation(k: int, n: int, transpose_rhs: bool):
    if not has_blackwell_cute_gmm_support():
        pytest.skip("Native CuTe drhs NaN-boundary test requires Blackwell SM100+ GPU")

    # Even experts have non-64-aligned sizes; odd experts and trailing rows are poisoned with NaN.
    group_sizes = jnp.asarray([1, 64, 7, 64, 17, 64, 47, 64, 63, 64, 129, 64, 0], dtype=jnp.int32)
    valid_ids = [0, 2, 4, 6, 8, 10]
    poison_ids = {1, 3, 5, 7, 9, 11}
    m = 768
    num_groups = int(group_sizes.shape[0])

    key = jax.random.PRNGKey(777 + k + n + int(transpose_rhs))
    k1, k2 = jax.random.split(key, 2)
    lhs_np = np.array((jax.random.normal(k1, (m, k), dtype=jnp.float32) * 0.12).astype(jnp.bfloat16), copy=True)
    dout_np = np.array((jax.random.normal(k2, (m, n), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16), copy=True)

    cur = 0
    for g_id, sz in enumerate(np.asarray(group_sizes, dtype=np.int64)):
        if g_id in poison_ids:
            lhs_np[cur : cur + sz, :] = np.nan
            dout_np[cur : cur + sz, :] = np.nan
        cur += int(sz)
    lhs_np[cur:, :] = np.nan
    dout_np[cur:, :] = np.nan

    lhs = jnp.asarray(lhs_np, dtype=jnp.bfloat16)
    dout = jnp.asarray(dout_np, dtype=jnp.bfloat16)

    drhs = jax.jit(
        lambda a, dy: grouped_matmul_cute_drhs(a, dy, group_sizes, num_groups=num_groups, transpose_rhs=transpose_rhs)
    )(lhs, dout)

    # Empty expert 12 must be exact zero (no NaN contamination).
    assert not bool(jnp.isnan(drhs[12]).any())
    assert float(jnp.max(jnp.abs(drhs[12].astype(jnp.float32)))) == 0.0

    # Every valid interior expert must match exact FP32 matmul with zero NaN leakage.
    cur = 0
    for g_id, sz in enumerate(np.asarray(group_sizes, dtype=np.int64)):
        if g_id in valid_ids:
            a_seg = lhs[cur : cur + sz].astype(jnp.float32)
            dy_seg = dout[cur : cur + sz].astype(jnp.float32)
            ref_g = dy_seg.T @ a_seg if transpose_rhs else a_seg.T @ dy_seg
            _assert_bf16_parity(drhs[g_id], ref_g, rel_l2_tol=1.5e-2, name=f"nan_expert_{g_id}")
        cur += int(sz)


def test_grouped_matmul_cute_auto_routing_policy():
    kernel = GroupedMatmul(version=1)

    # Large-M Blackwell BF16 shape (avg >= 256) should auto-select CuTe on SM100+.
    lhs_lg = jax.ShapeDtypeStruct((4096, 2688), jnp.bfloat16)
    rhs_lg = jax.ShapeDtypeStruct((16, 2688, 1856), jnp.bfloat16)
    gs_lg = jax.ShapeDtypeStruct((16,), jnp.int32)
    inv_lg = Invocation(
        op_id="grouped_matmul",
        args=(lhs_lg, rhs_lg, gs_lg),
        kwargs={"preferred_element_type": jnp.bfloat16, "fuse_act": "relu2"},
    )
    cfg_lg = kernel.heuristic_cfg_gpu(inv_lg)
    if has_blackwell_cute_gmm_support():
        assert cfg_lg.platform == "cute"
    else:
        assert cfg_lg.platform in ("triton", "tilelang", "auto")

    # Full Nemotron 3.5 131K microbatch shape (avg=768 >= 256) must auto-select CuTe on SM100+.
    lhs_nem = jax.ShapeDtypeStruct((98304, 2688), jnp.bfloat16)
    rhs_nem = jax.ShapeDtypeStruct((128, 2688, 1856), jnp.bfloat16)
    gs_nem = jax.ShapeDtypeStruct((128,), jnp.int32)
    inv_nem = Invocation(
        op_id="grouped_matmul",
        args=(lhs_nem, rhs_nem, gs_nem),
        kwargs={"preferred_element_type": jnp.bfloat16, "fuse_act": "relu2"},
    )
    cfg_nem = kernel.heuristic_cfg_gpu(inv_nem)
    if has_blackwell_cute_gmm_support():
        assert cfg_nem.platform == "cute"

    # Moderate avg_rows=128 (M=16384, E=128) where 2-CTA BM=256 is half-empty must stay on Triton.
    lhs_mid = jax.ShapeDtypeStruct((16384, 2688), jnp.bfloat16)
    rhs_mid = jax.ShapeDtypeStruct((128, 2688, 1856), jnp.bfloat16)
    gs_mid = jax.ShapeDtypeStruct((128,), jnp.int32)
    inv_mid = Invocation(
        op_id="grouped_matmul",
        args=(lhs_mid, rhs_mid, gs_mid),
        kwargs={"preferred_element_type": jnp.bfloat16, "fuse_act": "relu2"},
    )
    cfg_mid = kernel.heuristic_cfg_gpu(inv_mid)
    assert cfg_mid.platform != "cute"

    # Small-M decode shape must stay on Triton (never routed to CuTe).
    lhs_sm = jax.ShapeDtypeStruct((64, 2688), jnp.bfloat16)
    rhs_sm = jax.ShapeDtypeStruct((128, 2688, 1856), jnp.bfloat16)
    gs_sm = jax.ShapeDtypeStruct((128,), jnp.int32)
    inv_sm = Invocation(
        op_id="grouped_matmul",
        args=(lhs_sm, rhs_sm, gs_sm),
        kwargs={"preferred_element_type": jnp.bfloat16},
    )
    cfg_sm = kernel.heuristic_cfg_gpu(inv_sm)
    assert cfg_sm.platform != "cute"


def test_grouped_matmul_cute_graceful_fallbacks():
    # 1. float32 dtype fallback
    key = jax.random.PRNGKey(901)
    k1, k2 = jax.random.split(key, 2)
    lhs_f32 = jax.random.normal(k1, (256, 128), dtype=jnp.float32) * 0.1
    rhs_f32 = jax.random.normal(k2, (4, 128, 128), dtype=jnp.float32) * 0.5
    gs = jnp.asarray([64, 64, 64, 64], dtype=jnp.int32)
    out_f32 = cute_grouped_matmul(lhs_f32, rhs_f32, gs, preferred_element_type=jnp.float32)
    ref_f32 = _xla_ref_with_act(lhs_f32, rhs_f32, gs)
    np.testing.assert_allclose(np.asarray(out_f32), np.asarray(ref_f32), rtol=1e-2, atol=1e-2)

    # 2. Gated swiglu fallback
    lhs_bf = lhs_f32.astype(jnp.bfloat16)
    rhs_bf = jax.random.normal(k2, (4, 128, 256), dtype=jnp.float32).astype(jnp.bfloat16) * 0.5
    out_swi = cute_grouped_matmul(lhs_bf, rhs_bf, gs, preferred_element_type=jnp.bfloat16, fuse_act="swiglu")
    ref_swi = _xla_ref_with_act(lhs_bf, rhs_bf, gs, fuse_act="swiglu")
    assert out_swi.shape == (256, 128)
    _assert_bf16_parity(out_swi, ref_swi, name="fallback_swiglu")

    # 3. existing_out accumulation fallback
    existing = jnp.ones((256, 256), dtype=jnp.bfloat16) * 0.25
    out_acc = cute_grouped_matmul(lhs_bf, rhs_bf, gs, preferred_element_type=jnp.bfloat16, existing_out=existing)
    ref_acc = _xla_ref_with_act(lhs_bf, rhs_bf, gs, existing_out=existing)
    _assert_bf16_parity(out_acc, ref_acc, name="fallback_existing_out")

    # 4. Non-64-aligned K fallback
    lhs_unaligned = jax.random.normal(k1, (256, 96), dtype=jnp.float32).astype(jnp.bfloat16) * 0.1
    rhs_unaligned = jax.random.normal(k2, (4, 96, 128), dtype=jnp.float32).astype(jnp.bfloat16) * 0.5
    out_ua = cute_grouped_matmul(lhs_unaligned, rhs_unaligned, gs, preferred_element_type=jnp.bfloat16)
    ref_ua = _xla_ref_with_act(lhs_unaligned, rhs_unaligned, gs)
    _assert_bf16_parity(out_ua, ref_ua, name="fallback_unaligned_k")

    # 5. Operation wrapper explicit platform="cute" roundtrip
    out_op = op_grouped_matmul(
        lhs_bf,
        rhs_bf,
        gs,
        preferred_element_type=jnp.bfloat16,
        platform="cute",
    )
    ref_op = _xla_ref_with_act(lhs_bf, rhs_bf, gs)
    _assert_bf16_parity(out_op, ref_op, name="op_explicit_cute")


def test_grouped_matmul_cute_vmap_and_all_zero_groups():
    lhs, rhs, _ = _make_inputs(256, 128, 128, 4, seed=555)
    gs_zero = jnp.zeros((4,), dtype=jnp.int32)
    out_zero = jax.jit(
        lambda a, b: cute_grouped_matmul(a, b, gs_zero, preferred_element_type=jnp.bfloat16, tiling=None)
    )(lhs, rhs)
    assert float(jnp.max(jnp.abs(out_zero.astype(jnp.float32)))) == 0.0

    # Batch over 2 independent problems via jax.vmap
    gs_b = jnp.stack([jnp.asarray([64, 64, 64, 64], dtype=jnp.int32), jnp.asarray([100, 0, 56, 100], dtype=jnp.int32)])
    lhs_b = jnp.stack([lhs, lhs * 0.5])
    rhs_b = jnp.stack([rhs, rhs * 0.5])

    vmapped = jax.jit(
        jax.vmap(
            lambda a, b, g: cute_grouped_matmul(a, b, g, preferred_element_type=jnp.bfloat16, tiling=None),
            in_axes=(0, 0, 0),
        )
    )(lhs_b, rhs_b, gs_b)
    ref_0 = _xla_ref_with_act(lhs_b[0], rhs_b[0], gs_b[0])
    ref_1 = _xla_ref_with_act(lhs_b[1], rhs_b[1], gs_b[1])
    _assert_bf16_parity(vmapped[0], ref_0, name="vmap_0")
    _assert_bf16_parity(vmapped[1], ref_1, name="vmap_1")


@pytest.mark.parametrize(
    "case_name,m_local,k,n,num_groups,fuse_act",
    [
        # 1-CTA dRHS (num_groups=128 >= 96) + 2-CTA FWD/dLHS with fused relu2
        ("1cta_drhs_e128_relu2", 1024, 256, 384, 128, "relu2"),
        # 2-CTA dRHS (num_groups=4 < 96, avg_rows=1024 >= 1024) + 2-CTA FWD/dLHS
        ("2cta_drhs_e4_none", 4096, 256, 256, 4, None),
    ],
)
def test_grouped_matmul_cute_multigpu_shard_map_value_and_grad(
    case_name: str,
    m_local: int,
    k: int,
    n: int,
    num_groups: int,
    fuse_act: str | None,
):
    gpu_devs = jax.devices("gpu")
    if len(gpu_devs) < 2:
        pytest.skip("Multi-GPU concurrent shard_map test requires at least 2 GPUs")

    n_dev = len(gpu_devs)
    mesh = jax.sharding.Mesh(np.array(gpu_devs), ("dp",))
    P = jax.sharding.PartitionSpec

    key = jax.random.PRNGKey(2026 + k + n + num_groups)
    k1, k2, k3 = jax.random.split(key, 3)
    lhs_all = (jax.random.normal(k1, (n_dev * m_local, k), dtype=jnp.float32) * (1.0 / np.sqrt(float(k)))).astype(
        jnp.bfloat16
    )
    rhs = (jax.random.normal(k2, (num_groups, k, n), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    dout_all = (jax.random.normal(k3, (n_dev * m_local, n), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    gs_all = jnp.stack([_make_perturbed_group_sizes(m_local, num_groups, seed=800 + d) for d in range(n_dev)], axis=0)

    def _run_sharded(use_cute: bool):
        def _shard_step(lhs_s, rhs_s, gs_s, dy_s):
            gs_1d = gs_s[0]

            def _local_fwd(a, b):
                if use_cute:
                    return cute_grouped_matmul(
                        a,
                        b,
                        gs_1d,
                        preferred_element_type=jnp.bfloat16,
                        tiling=None,
                        transpose_rhs=False,
                        fuse_act=fuse_act,
                    )
                return _xla_ref_with_act(a, b, gs_1d, transpose_rhs=False, fuse_act=fuse_act)

            def _local_loss(a, b):
                y = _local_fwd(a, b)
                return jnp.sum(y.astype(jnp.float32) * dy_s.astype(jnp.float32)), y

            (loc_loss, y_loc), (dlhs_loc, drhs_loc) = jax.value_and_grad(_local_loss, argnums=(0, 1), has_aux=True)(
                lhs_s, rhs_s
            )
            tot_loss = jax.lax.psum(loc_loss, "dp")
            tot_drhs = jax.lax.psum(drhs_loc.astype(jnp.float32), "dp")
            return tot_loss, y_loc, dlhs_loc, tot_drhs

        return jax.jit(
            jax.shard_map(
                _shard_step,
                mesh=mesh,
                in_specs=(P("dp", None), P(None, None, None), P("dp", None), P("dp", None)),
                out_specs=(P(), P("dp", None), P("dp", None), P(None, None, None)),
                check_vma=False,
            )
        )

    cute_fn = _run_sharded(use_cute=True)
    ref_fn = _run_sharded(use_cute=False)

    # Run 3 iterations to verify cold-start multi-thread safety (preinit) + determinism.
    loss0, y0, dlhs0, drhs0 = cute_fn(lhs_all, rhs, gs_all, dout_all)
    jax.block_until_ready((loss0, y0, dlhs0, drhs0))
    for _ in range(2):
        loss_i, y_i, dlhs_i, drhs_i = cute_fn(lhs_all, rhs, gs_all, dout_all)
        jax.block_until_ready((loss_i, y_i, dlhs_i, drhs_i))
        assert float(jnp.abs(loss0 - loss_i)) == 0.0
        assert float(jnp.max(jnp.abs(y0.astype(jnp.float32) - y_i.astype(jnp.float32)))) == 0.0
        assert float(jnp.max(jnp.abs(dlhs0.astype(jnp.float32) - dlhs_i.astype(jnp.float32)))) == 0.0
        assert float(jnp.max(jnp.abs(drhs0 - drhs_i))) == 0.0

    ref_loss, ref_y, ref_dlhs, ref_drhs = ref_fn(lhs_all, rhs, gs_all, dout_all)
    jax.block_until_ready((ref_loss, ref_y, ref_dlhs, ref_drhs))

    assert np.isfinite(float(loss0))
    _assert_bf16_parity(y0, ref_y, rel_l2_tol=2e-2, name=f"{case_name}_shard_y")
    _assert_bf16_parity(dlhs0, ref_dlhs, rel_l2_tol=2e-2, name=f"{case_name}_shard_dlhs")
    _assert_bf16_parity(drhs0, ref_drhs, rel_l2_tol=2e-2, name=f"{case_name}_shard_drhs")


def test_cute_gmm_non_16byte_aligned_group_sizes():
    """Verify CuTe GMM accepts 4-byte-aligned 1-D int32 group_sizes slices without TVM-FFI alignment faults."""
    from ejkernel.kernels._cute.grouped_matmul import grouped_matmul as cute_gmm
    from ejkernel.kernels._xla.grouped_matmul import grouped_matmul as xla_gmm

    k1, k2 = jax.random.split(jax.random.PRNGKey(42))
    lhs = jax.random.normal(k1, (512, 256), dtype=jnp.bfloat16)
    rhs = jax.random.normal(k2, (8, 256, 256), dtype=jnp.bfloat16) * 0.05
    # Offset by 1 int32 element (4 bytes) so the view is not 16-byte aligned.
    gs_padded = jnp.array([999, 64, 64, 64, 64, 64, 64, 64, 64, 999], dtype=jnp.int32)
    gs_sliced = gs_padded[1:9]
    out_cute = cute_gmm(lhs, rhs, gs_sliced, preferred_element_type=jnp.bfloat16)
    out_xla = xla_gmm(lhs, rhs, gs_sliced, preferred_element_type=jnp.bfloat16)
    _assert_bf16_parity(out_cute, out_xla, rel_l2_tol=2e-2, name="sliced_group_sizes_4b")


@pytest.mark.parametrize("transpose_rhs", [True, False])
@pytest.mark.parametrize("w_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("n_cols", [192, 512, 640, 1856])
def test_grouped_matmul_down_bwd_fused_parity(transpose_rhs: bool, w_dtype: jnp.dtype, n_cols: int):
    """Verify fused MoE down-projection backward matches XLA FP32 reference across ragged + tail + all-empty cases."""
    from ejkernel.modules.operations.grouped_matmul import grouped_matmul_down_bwd_fused

    m_buf, k_dim, num_groups = 1536, 256, 8
    # Unaligned group sizes + empty experts (1, 6) + 576 unassigned tail rows (sum=960 < 1536).
    gs = jnp.asarray([37, 0, 293, 1, 128, 129, 0, 372], dtype=jnp.int32)
    key = jax.random.PRNGKey(3100 + n_cols + int(transpose_rhs) * 17 + (1 if w_dtype == jnp.bfloat16 else 0))
    k1, k2, k3, k4 = jax.random.split(key, 4)

    g_sorted = (jax.random.normal(k1, (m_buf, k_dim), dtype=jnp.float32) * (1.0 / np.sqrt(float(k_dim)))).astype(
        jnp.bfloat16
    )
    wd_shape = (num_groups, n_cols, k_dim) if transpose_rhs else (num_groups, k_dim, n_cols)
    wd_kernel = (jax.random.normal(k2, wd_shape, dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    h = (jax.random.normal(k3, (m_buf, n_cols), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    w_sorted = (jax.random.uniform(k4, (m_buf,), dtype=jnp.float32, minval=0.05, maxval=1.5)).astype(w_dtype)

    # Poison tail rows with non-zero values (and NaN in h) to verify strict tail isolation.
    h = h.at[960:, :].set(jnp.bfloat16(np.nan))
    w_sorted = w_sorted.at[960:].set(jnp.asarray(2.0, dtype=w_dtype))

    dh_c, hs_c, dw_c = jax.jit(
        lambda g_in, w_k, gsz, h_in, w_in: grouped_matmul_down_bwd_fused(
            g_in,
            w_k,
            gsz,
            h_in,
            w_in,
            transpose_rhs=transpose_rhs,
            preferred_element_type=jnp.bfloat16,
            platform="cute",
        )
    )(g_sorted, wd_kernel, gs, h, w_sorted)

    # Exact FP32 reference over active rows [0, 960).
    h_clean = jnp.where((jnp.arange(m_buf) < 960)[:, None], h, jnp.bfloat16(0.0))
    u_ref = _xla_ref_with_act(g_sorted, wd_kernel, gs, transpose_rhs=transpose_rhs)
    valid = jnp.arange(m_buf, dtype=jnp.int32) < 960
    w_f32 = jnp.where(valid, w_sorted.astype(jnp.float32), jnp.float32(0.0))
    h_f32 = h_clean.astype(jnp.float32)
    dw_ref = jnp.where(valid, jnp.sum(u_ref * h_f32, axis=-1), jnp.float32(0.0))
    dh_ref = jnp.where(valid[:, None], w_f32[:, None] * u_ref, jnp.float32(0.0))
    hs_ref = jnp.where(valid[:, None], w_f32[:, None] * h_f32, jnp.float32(0.0))

    assert dh_c.dtype == jnp.bfloat16 and hs_c.dtype == jnp.bfloat16 and dw_c.dtype == jnp.float32
    _assert_bf16_parity(dh_c, dh_ref, rel_l2_tol=2e-2, name=f"down_bwd_dh(tr={transpose_rhs},n={n_cols})")
    _assert_bf16_parity(hs_c, hs_ref, rel_l2_tol=1e-2, name=f"down_bwd_hs(tr={transpose_rhs},n={n_cols})")
    _assert_bf16_parity(dw_c, dw_ref, rel_l2_tol=2e-2, name=f"down_bwd_dw(tr={transpose_rhs},n={n_cols})")
    assert float(jnp.max(jnp.abs(dh_c[960:].astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(hs_c[960:].astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(dw_c[960:]))) == 0.0

    # Mandatory XLA fallback parity check.
    dh_x, hs_x, dw_x = jax.jit(
        lambda g_in, w_k, gsz, h_in, w_in: grouped_matmul_down_bwd_fused(
            g_in,
            w_k,
            gsz,
            h_in,
            w_in,
            transpose_rhs=transpose_rhs,
            preferred_element_type=jnp.bfloat16,
            platform="xla",
        )
    )(g_sorted, wd_kernel, gs, h_clean, w_sorted)
    _assert_bf16_parity(dh_c, dh_x, rel_l2_tol=2e-2, name=f"down_bwd_dh_vs_xla(tr={transpose_rhs},n={n_cols})")
    _assert_bf16_parity(hs_c, hs_x, rel_l2_tol=1e-2, name=f"down_bwd_hs_vs_xla(tr={transpose_rhs},n={n_cols})")
    _assert_bf16_parity(dw_c, dw_x, rel_l2_tol=2e-2, name=f"down_bwd_dw_vs_xla(tr={transpose_rhs},n={n_cols})")

    # All-empty groups must produce exact zeros everywhere (even with NaN in h).
    gs_zero = jnp.zeros((num_groups,), dtype=jnp.int32)
    dh_z, hs_z, dw_z = jax.jit(
        lambda g_in, w_k, gsz, h_in, w_in: grouped_matmul_down_bwd_fused(
            g_in,
            w_k,
            gsz,
            h_in,
            w_in,
            transpose_rhs=transpose_rhs,
            preferred_element_type=jnp.bfloat16,
            platform="cute",
        )
    )(g_sorted, wd_kernel, gs_zero, h, w_sorted)
    assert float(jnp.max(jnp.abs(dh_z.astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(hs_z.astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(dw_z))) == 0.0


@pytest.mark.parametrize("n_cols", [192, 640, 1856])
def test_grouped_matmul_down_bwd_fused_relu2_parity(n_cols: int):
    """Verify public ``ejkernel.modules.grouped_matmul_down_bwd_fused(..., dh_act_bwd='relu2')`` parity."""
    from ejkernel.kernels._cute.grouped_matmul._cute_down_bwd_kernel import _select_down_bwd_fused_reg_reconfig
    from ejkernel.modules import grouped_matmul_down_bwd_fused

    assert _select_down_bwd_fused_reg_reconfig(2688, 1856) is True
    assert _select_down_bwd_fused_reg_reconfig(2304, 1024) is False
    assert _select_down_bwd_fused_reg_reconfig(2048, 512) is False

    m_buf, k_dim, num_groups = 1536, 256, 8
    gs = jnp.asarray([37, 0, 293, 1, 128, 129, 0, 372], dtype=jnp.int32)  # sum=960, tail=576
    key = jax.random.PRNGKey(3400 + n_cols)
    k1, k2, k3, k4 = jax.random.split(key, 4)

    g_sorted = (jax.random.normal(k1, (m_buf, k_dim), dtype=jnp.float32) * (1.0 / np.sqrt(float(k_dim)))).astype(
        jnp.bfloat16
    )
    wd_kernel = (jax.random.normal(k2, (num_groups, n_cols, k_dim), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    # Realistic post-relu2 activation h >= 0 with ~50% exact zeros plus a few negative guard probes.
    pre_h = jax.random.normal(k3, (m_buf, n_cols), dtype=jnp.float32)
    h_relu2 = (jnp.maximum(pre_h, 0.0) ** 2).astype(jnp.bfloat16)
    h_relu2 = h_relu2.at[0, :8].set(jnp.bfloat16(-1.0))  # clamp guard: must produce 0, never NaN
    h_poison = h_relu2.at[960:, :].set(jnp.bfloat16(np.nan))
    w_sorted = jax.random.uniform(k4, (m_buf,), dtype=jnp.float32, minval=0.05, maxval=1.5)
    w_poison = w_sorted.at[960:].set(jnp.float32(3.0))

    dh_c, hs_c, dw_c = jax.jit(
        lambda g_in, w_k, gsz, h_in, w_in: grouped_matmul_down_bwd_fused(
            g_in,
            w_k,
            gsz,
            h_in,
            w_in,
            transpose_rhs=True,
            dh_act_bwd="relu2",
            preferred_element_type=jnp.bfloat16,
            platform="cute",
        )
    )(g_sorted, wd_kernel, gs, h_poison, w_poison)

    dh_x, hs_x, dw_x = jax.jit(
        lambda g_in, w_k, gsz, h_in, w_in: grouped_matmul_down_bwd_fused(
            g_in,
            w_k,
            gsz,
            h_in,
            w_in,
            transpose_rhs=True,
            dh_act_bwd="relu2",
            preferred_element_type=jnp.bfloat16,
            platform="xla",
        )
    )(g_sorted, wd_kernel, gs, h_relu2, w_sorted)

    _assert_bf16_parity(dh_c, dh_x, rel_l2_tol=2e-2, name=f"relu2_bwd_dh_n{n_cols}")
    _assert_bf16_parity(hs_c, hs_x, rel_l2_tol=1e-2, name=f"relu2_bwd_hs_n{n_cols}")
    _assert_bf16_parity(dw_c, dw_x, rel_l2_tol=2e-2, name=f"relu2_bwd_dw_n{n_cols}")
    assert float(jnp.max(jnp.abs(dh_c[0, :8].astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(dh_c[960:].astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(hs_c[960:].astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(dw_c[960:]))) == 0.0
