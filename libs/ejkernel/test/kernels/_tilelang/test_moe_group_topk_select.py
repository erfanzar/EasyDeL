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

"""TileLang GPU parity & gradient tests for fused MoE group top-k routing."""

from __future__ import annotations

from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules.operations import moe_group_topk_select

from ._helpers import _SEED, _max_abs, _randn, _tl, _xla

import_module("ejkernel.kernels._xla.moe_group_topk_select")
import_module("ejkernel.kernels._tilelang.moe_group_topk_select")


def test_moe_group_topk_select_registry_signatures():
    assert kernel_registry.validate_signatures("moe_group_topk_select")
    assert kernel_registry.get("moe_group_topk_select", platform=Platform.XLA, backend=Backend.ANY) is not None
    assert kernel_registry.get("moe_group_topk_select", platform=Platform.TILELANG, backend=Backend.GPU) is not None


@pytest.mark.parametrize("tokens", [1, 4, 16, 64, 128, 256, 1024])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("use_bias", [False, True])
def test_moe_group_topk_select_nemotron_shape_parity(tokens, dtype, use_bias):
    """Nemotron 3.5-30B-A3B shape: E=128, k=6, n_group=1, sigmoid + 1D bias."""
    k0, k1 = jax.random.split(jax.random.PRNGKey(_SEED + 4100 + tokens), 2)
    logits = _randn(k0, (tokens, 128), dtype=dtype, scale=1.5)
    bias = _randn(k1, (128,), dtype=jnp.float32, scale=0.5) if use_bias else None

    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    kw = dict(k=6, score_fn="sigmoid", n_group=1, norm_topk_prob=True, routed_scaling_factor=2.5)
    w_tl, i_tl = jax.jit(lambda x, b: tl(x, b, **kw))(logits, bias)
    w_xla, i_xla = xla(logits, bias, **kw)

    assert w_tl.shape == (tokens, 6) and w_tl.dtype == jnp.float32
    assert i_tl.shape == (tokens, 6) and i_tl.dtype == jnp.int32
    assert jnp.array_equal(i_tl, i_xla)
    assert _max_abs(w_tl, w_xla) < 1e-5


@pytest.mark.parametrize("tokens", [1, 16, 128, 300])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_moe_group_topk_select_deepseek_glm5_grouped_parity(tokens, dtype):
    """DeepSeek-V3 / GLM-5 grouped routing: E=256, k=8, n_group=8, topk_group=4."""
    k0, k1 = jax.random.split(jax.random.PRNGKey(_SEED + 4200 + tokens), 2)
    logits = _randn(k0, (tokens, 256), dtype=dtype, scale=1.2)
    bias = _randn(k1, (256,), dtype=jnp.float32, scale=0.4)

    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    kw = dict(
        k=8,
        score_fn="sigmoid",
        n_group=8,
        topk_group=4,
        group_topk_k=2,
        group_score="topk_sum",
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    w_tl, i_tl = jax.jit(lambda x, b: tl(x, b, **kw))(logits, bias)
    w_xla, i_xla = xla(logits, bias, **kw)

    assert jnp.array_equal(i_tl, i_xla)
    assert _max_abs(w_tl, w_xla) < 1e-5


@pytest.mark.parametrize("score_fn", ["softmax", "none", "sigmoid"])
@pytest.mark.parametrize("group_score", ["topk_sum", "max"])
@pytest.mark.parametrize("group_topk_k", [1, 2, 3])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_moe_group_topk_select_kimi_softmax_and_modes_parity(score_fn, group_score, group_topk_k, norm_topk_prob):
    """Kimi softmax, DeepSeek-V2 max-group, DeepSeek-V4 none-score, and general group_topk_k."""
    k0, k1 = jax.random.split(jax.random.PRNGKey(_SEED + 4300 + group_topk_k), 2)
    tokens, experts = 37, 288
    logits = _randn(k0, (tokens, experts), dtype=jnp.float32, scale=1.3)
    bias = _randn(k1, (experts,), dtype=jnp.float32, scale=0.25)

    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    kw = dict(
        k=8,
        score_fn=score_fn,
        n_group=8,
        topk_group=3,
        group_topk_k=group_topk_k,
        group_score=group_score,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=1.75,
        norm_eps=0.0 if not norm_topk_prob else 1e-20,
    )
    w_tl, i_tl = tl(logits, bias, **kw)
    w_xla, i_xla = xla(logits, bias, **kw)

    assert jnp.array_equal(i_tl, i_xla)
    assert _max_abs(w_tl, w_xla) < 2e-5


def test_moe_group_topk_select_max_limits_e512_k16_g32():
    """Verify kernel upper limits: E=512, k=16, n_group=32, topk_group=8."""
    k0, k1 = jax.random.split(jax.random.PRNGKey(_SEED + 4350), 2)
    logits = _randn(k0, (200, 512), dtype=jnp.bfloat16, scale=1.0)
    bias = _randn(k1, (512,), dtype=jnp.float32, scale=0.3)

    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    kw = dict(k=16, score_fn="sigmoid", n_group=32, topk_group=8, group_topk_k=2, routed_scaling_factor=2.0)
    w_tl, i_tl = tl(logits, bias, **kw)
    w_xla, i_xla = xla(logits, bias, **kw)

    assert jnp.array_equal(i_tl, i_xla)
    assert _max_abs(w_tl, w_xla) < 1e-5


def test_moe_group_topk_select_1d_and_2d_bias_steering_only():
    """1D and 2D biases steer selection only; returned weights come strictly from unbiased scores."""
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + 4400), 3)
    tokens, experts = 24, 64
    logits = _randn(k0, (tokens, experts), dtype=jnp.float32, scale=1.0)
    bias_1d = _randn(k1, (experts,), dtype=jnp.float32, scale=2.0)
    bias_2d = _randn(k2, (tokens, experts), dtype=jnp.float32, scale=2.0)
    zero_1d = jnp.zeros((experts,), dtype=jnp.float32)

    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    kw = dict(k=6, score_fn="sigmoid", n_group=4, topk_group=2, group_topk_k=2, routed_scaling_factor=2.5)

    w_none, i_none = tl(logits, None, **kw)
    w_zero, i_zero = tl(logits, zero_1d, **kw)
    assert jnp.array_equal(i_none, i_zero)
    assert jnp.array_equal(w_none, w_zero)

    for bias in (bias_1d, bias_2d):
        w_tl, i_tl = tl(logits, bias, **kw)
        w_xla, i_xla = xla(logits, bias, **kw)
        assert not jnp.array_equal(i_tl, i_none)
        assert jnp.array_equal(i_tl, i_xla)
        assert _max_abs(w_tl, w_xla) < 1e-5


def test_moe_group_topk_select_tie_breaking_and_ineligible_capacity():
    """Exact tie-breaking (lower index wins), -inf clamping, and k > kept-group capacity."""
    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")

    # 1) Ties, signed zeros, repeated FLT_MAX, and -inf entries in flat mode
    rng = np.random.default_rng(99)
    experts = 32
    rows = [
        np.full(experts, 0.5, dtype=np.float32),  # all tied
        np.where(np.arange(experts) % 2 == 0, 0.0, -0.0).astype(np.float32),  # +0 / -0 ties
        np.full(experts, -np.inf, dtype=np.float32),  # all -inf
        np.where(np.arange(experts) < 3, 1.0, -np.inf).astype(np.float32),  # fewer finite than k
        np.where(np.isin(np.arange(experts), [3, 7, 15, 29]), np.finfo(np.float32).max, 0.0).astype(np.float32),
        rng.integers(0, 3, size=experts).astype(np.float32) * 0.25,  # heavy discrete ties
    ]
    logits = jnp.asarray(np.stack(rows), dtype=jnp.float32)
    w_tl, i_tl = tl(logits, None, k=6, score_fn="none", n_group=1, norm_topk_prob=False)
    w_xla, i_xla = xla(logits, None, k=6, score_fn="none", n_group=1, norm_topk_prob=False)
    assert jnp.array_equal(i_tl, i_xla)
    assert jnp.array_equal(w_tl, w_xla)

    # 2) All-negative scores with group masking: excluded group must NOT beat negative eligible scores
    neg_logits = jnp.asarray([[-1.0, -2.0, -3.0, -4.0]], dtype=jnp.float32)
    w_tl, i_tl = tl(
        neg_logits,
        None,
        k=3,
        score_fn="none",
        n_group=2,
        topk_group=1,
        group_score="max",
        norm_topk_prob=False,
    )
    w_xla, i_xla = xla(
        neg_logits,
        None,
        k=3,
        score_fn="none",
        n_group=2,
        topk_group=1,
        group_score="max",
        norm_topk_prob=False,
    )
    assert jnp.array_equal(i_tl, i_xla)
    assert jnp.array_equal(i_tl, jnp.asarray([[0, 1, 2]], dtype=jnp.int32))
    assert jnp.array_equal(w_tl, w_xla)
    assert float(w_tl[0, 2]) == 0.0

    # 3) k > kept-groups capacity (2 of 4 groups of 4 kept => capacity 8, k=10 => slots 8..9 zero weight)
    grp_logits = _randn(jax.random.PRNGKey(_SEED + 4501), (12, 16), dtype=jnp.float32, scale=1.5)
    for norm in (False, True):
        kw = dict(k=10, score_fn="sigmoid", n_group=4, topk_group=2, group_topk_k=2, norm_topk_prob=norm)
        w_tl, i_tl = tl(grp_logits, None, **kw)
        w_xla, i_xla = xla(grp_logits, None, **kw)
        assert jnp.array_equal(i_tl, i_xla)
        assert _max_abs(w_tl, w_xla) < 1e-6
        assert jnp.all(w_tl[:, 8:] == 0.0)

    # 4) Tied group scores: lower group index must win
    tied_grp = jnp.full((4, 16), 0.25, dtype=jnp.float32)
    w_tl, i_tl = tl(tied_grp, None, k=4, score_fn="none", n_group=4, topk_group=2, group_topk_k=2)
    w_xla, i_xla = xla(tied_grp, None, k=4, score_fn="none", n_group=4, topk_group=2, group_topk_k=2)
    assert jnp.array_equal(i_tl, i_xla)
    assert jnp.array_equal(i_tl[0], jnp.asarray([0, 1, 2, 3], dtype=jnp.int32))
    assert _max_abs(w_tl, w_xla) < 1e-6


@pytest.mark.parametrize("score_fn", ["sigmoid", "softmax", "none"])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("grouped_overflow", [False, True])
def test_moe_group_topk_select_grad_parity_vs_xla(score_fn, norm_topk_prob, dtype, grouped_overflow):
    """Exact jax.grad parity vs XLA (including zero bias grad and ineligible-slot zeroing)."""
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + 4600), 3)
    if grouped_overflow:
        tokens, experts, k, n_group, topk_group = 10, 16, 10, 4, 2  # capacity 8 < k=10
    else:
        tokens, experts, k, n_group, topk_group = 180, 128, 6, 4, 2  # exercises WARPS=4 path

    logits = _randn(k0, (tokens, experts), dtype=dtype, scale=1.2)
    bias = _randn(k1, (experts,), dtype=jnp.float32, scale=0.3)
    ct = _randn(k2, (tokens, k), dtype=jnp.float32, scale=1.0)

    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    kw = dict(
        k=k,
        score_fn=score_fn,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=2,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=2.5,
    )

    def loss_tl(lg, b):
        w, _ = tl(lg, b, **kw)
        return jnp.sum(w * ct)

    def loss_xla(lg, b):
        w, _ = xla(lg, b, **kw)
        return jnp.sum(w * ct)

    g_lg_tl, g_b_tl = jax.jit(jax.grad(loss_tl, argnums=(0, 1)))(logits, bias)
    g_lg_xla, g_b_xla = jax.jit(jax.grad(loss_xla, argnums=(0, 1)))(logits, bias)

    assert g_lg_tl.shape == logits.shape and g_lg_tl.dtype == dtype
    assert g_b_tl.shape == bias.shape and g_b_tl.dtype == bias.dtype
    assert jnp.all(jnp.isfinite(g_lg_tl))
    assert jnp.array_equal(g_b_tl, jnp.zeros_like(bias))
    assert jnp.array_equal(g_b_xla, jnp.zeros_like(bias))

    tol = 2e-5 if dtype == jnp.float32 else 2.5e-2
    assert _max_abs(g_lg_tl, g_lg_xla) < tol


def test_moe_group_topk_select_grad_tiny_mass_and_zero_row():
    """Finite-safe normalization gradient stays finite for vanishing mass and all-zero rows."""
    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    ct = jnp.asarray([[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]], dtype=jnp.float32)

    # 1) Tiny selected mass ~3e-21 (naive denom**-2 would overflow fp32)
    tiny = jnp.full((2, 8), 3e-21, dtype=jnp.float32)
    g_tl = jax.jit(jax.grad(lambda x: jnp.sum(tl(x, None, k=3, score_fn="none", norm_eps=1e-20)[0] * ct)))(tiny)
    g_xla = jax.jit(jax.grad(lambda x: jnp.sum(xla(x, None, k=3, score_fn="none", norm_eps=1e-20)[0] * ct)))(tiny)
    assert jnp.all(jnp.isfinite(g_tl))
    assert jnp.allclose(g_tl, g_xla, rtol=1e-5, atol=1e-5)

    # 2) All-zero row with bare sum (norm_eps=0.0): must return ct on selected slots, zero elsewhere
    zeros = jnp.zeros((2, 8), dtype=jnp.float32)
    g_tl_z = jax.jit(jax.grad(lambda x: jnp.sum(tl(x, None, k=3, score_fn="none", norm_eps=0.0)[0] * ct)))(zeros)
    g_xla_z = jax.jit(jax.grad(lambda x: jnp.sum(xla(x, None, k=3, score_fn="none", norm_eps=0.0)[0] * ct)))(zeros)
    assert jnp.all(jnp.isfinite(g_tl_z))
    assert jnp.array_equal(g_tl_z, g_xla_z)


def test_moe_group_topk_select_public_op_and_empty_batch():
    """Public op dispatches cleanly on tilelang/xla/auto and handles T=0 empty batches."""
    k0, k1 = jax.random.split(jax.random.PRNGKey(_SEED + 4700), 2)
    logits = _randn(k0, (16, 128), dtype=jnp.bfloat16, scale=1.0)
    bias = _randn(k1, (128,), dtype=jnp.float32, scale=0.5)

    kw = dict(k=6, score_fn="sigmoid", n_group=1, norm_topk_prob=True, routed_scaling_factor=2.5)
    w_auto, i_auto = jax.jit(lambda x, b: moe_group_topk_select(x, b, **kw))(logits, bias)
    w_tl, i_tl = moe_group_topk_select(logits, bias, platform="tilelang", **kw)
    w_xla, i_xla = moe_group_topk_select(logits, bias, platform="xla", **kw)

    assert jnp.array_equal(i_auto, i_xla)
    assert jnp.array_equal(i_tl, i_xla)
    assert _max_abs(w_auto, w_xla) < 1e-5
    assert _max_abs(w_tl, w_xla) < 1e-5

    empty = jnp.empty((0, 128), dtype=jnp.bfloat16)
    w_e, i_e = moe_group_topk_select(empty, bias, platform="tilelang", **kw)
    assert w_e.shape == (0, 6) and w_e.dtype == jnp.float32
    assert i_e.shape == (0, 6) and i_e.dtype == jnp.int32


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_moe_group_topk_select_deepseek_v3_warps4_alignment(dtype):
    """Regression: WARPS=4 (T=256 > 148) SMEM rows stay 16B-aligned on Blackwell SM100.

    Matches the exact DeepSeek-V3 medium bucket shape (T=256, E=32, K=8,
    n_group=4, topk_group=2, group_topk_k=2, score_fn="sigmoid") that
    previously hit CUDA_ERROR_MISALIGNED_ADDRESS when WARPS=4 used unpadded
    (WARPS, 33) reduction rows, plus a non-4-multiple K=6 softmax check.
    """
    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + 4800), 3)
    logits = _randn(k0, (256, 32), dtype=dtype, scale=1.0)
    bias = _randn(k1, (32,), dtype=jnp.float32, scale=0.3)
    ct = _randn(k2, (256, 8), dtype=jnp.float32, scale=0.5)

    kw = dict(
        k=8,
        score_fn="sigmoid",
        n_group=4,
        topk_group=2,
        group_topk_k=2,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    w_tl, i_tl = jax.jit(lambda x, b: tl(x, b, **kw))(logits, bias)
    w_xla, i_xla = xla(logits, bias, **kw)
    assert jnp.array_equal(i_tl, i_xla)
    assert _max_abs(w_tl, w_xla) < 1e-5

    g_tl = jax.jit(jax.grad(lambda x: jnp.sum(tl(x, bias, **kw)[0] * ct)))(logits)
    g_xla = jax.grad(lambda x: jnp.sum(xla(x, bias, **kw)[0] * ct))(logits)
    tol = 2e-2 if dtype == jnp.bfloat16 else 1e-4
    assert _max_abs(g_tl, g_xla) < tol

    # Non-multiple-of-4 K=6 + softmax at T=256 exercises WARPS=4 K_PAD and s_red alignment in fwd+bwd.
    ct6 = ct[:, :6]
    kw6 = dict(
        k=6,
        score_fn="softmax",
        n_group=4,
        topk_group=2,
        group_topk_k=2,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )
    w6_tl, i6_tl = jax.jit(lambda x, b: tl(x, b, **kw6))(logits, bias)
    w6_xla, i6_xla = xla(logits, bias, **kw6)
    assert jnp.array_equal(i6_tl, i6_xla)
    assert _max_abs(w6_tl, w6_xla) < 1e-5

    g6_tl = jax.jit(jax.grad(lambda x: jnp.sum(tl(x, bias, **kw6)[0] * ct6)))(logits)
    g6_xla = jax.grad(lambda x: jnp.sum(xla(x, bias, **kw6)[0] * ct6))(logits)
    assert _max_abs(g6_tl, g6_xla) < tol


@pytest.mark.parametrize(
    ("experts", "n_group", "topk_group", "k", "num_warps"),
    [
        (32, 4, 2, 8, 2),
        (32, 4, 2, 8, 4),
        (16, 4, 2, 4, 4),
        (32, 8, 4, 8, 4),
        (16, 8, 4, 4, 4),
    ],
)
def test_moe_group_topk_select_nvcc_cse_group_stride_regression(experts, n_group, topk_group, k, num_warps):
    """Regression: NVCC 13.x CSE miscompilation on ``s_grp_elig[w, e // GS]`` when ``NG_PAD == 32 // GS``.

    Covers ``(E=32, NG=4, NW=2/4)`` (``GS=8, 32//GS=4``), ``(E=16, NG=4, NW=4)``
    (``GS=4, 32//GS=8``), ``(E=32, NG=8, NW=4)`` (``GS=4``), and ``(E=16, NG=8, NW=4)``
    (``GS=2, 32//GS=16``) across both forward and backward passes.
    """
    tl, xla = _tl("moe_group_topk_select"), _xla("moe_group_topk_select")
    tokens = 256
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + 4900 + experts * 10 + n_group + num_warps), 3)
    logits = _randn(k0, (tokens, experts), dtype=jnp.bfloat16, scale=1.0)
    bias = _randn(k1, (experts,), dtype=jnp.float32, scale=0.3)
    ct = _randn(k2, (tokens, k), dtype=jnp.float32, scale=0.5)

    kw = dict(
        k=k,
        score_fn="sigmoid",
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=min(2, experts // n_group),
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    w_tl, i_tl = jax.jit(lambda x, b: tl(x, b, num_warps=num_warps, **kw))(logits, bias)
    w_xla, i_xla = xla(logits, bias, **kw)
    assert jnp.array_equal(i_tl, i_xla)
    assert _max_abs(w_tl, w_xla) < 1e-5

    g_tl = jax.jit(jax.grad(lambda x: jnp.sum(tl(x, bias, num_warps=num_warps, **kw)[0] * ct)))(logits)
    g_xla = jax.grad(lambda x: jnp.sum(xla(x, bias, **kw)[0] * ct))(logits)
    assert _max_abs(g_tl, g_xla) < 2e-2
