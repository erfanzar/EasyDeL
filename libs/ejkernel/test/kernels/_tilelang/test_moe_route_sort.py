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

"""TileLang GPU bit-exact parity tests for ``moe_route_sort``."""

from __future__ import annotations

import warnings
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules.operations import (
    MoeRouteSort,
    moe_route_sort,
    moe_route_sort_unsupported_reason,
)
from ejkernel.ops.core import Invocation

from ._helpers import _SEED, _tl, _xla

import_module("ejkernel.kernels._xla.moe_route_sort")
import_module("ejkernel.kernels._tilelang.moe_route_sort")


def _assert_route_sort_invariants(sort_keys_np: np.ndarray, num_experts: int, order, positions, group_sizes):
    pairs = int(sort_keys_np.shape[0])
    assert order.shape == (pairs,) and order.dtype == jnp.int32
    assert positions.shape == (pairs,) and positions.dtype == jnp.int32
    assert group_sizes.shape == (num_experts,) and group_sizes.dtype == jnp.int32

    ord_np = np.asarray(order, dtype=np.int32)
    pos_np = np.asarray(positions, dtype=np.int32)
    gs_np = np.asarray(group_sizes, dtype=np.int32)

    clamped = np.where((sort_keys_np >= 0) & (sort_keys_np < num_experts), sort_keys_np, num_experts).astype(np.int32)
    if pairs > 0:
        # Exact inverse permutation
        ar = np.arange(pairs, dtype=np.int32)
        assert np.array_equal(ord_np[pos_np], ar)
        assert np.array_equal(pos_np[ord_np], ar)
        # Non-decreasing sorted keys and strict ascending tie-breaking
        sorted_keys = clamped[ord_np]
        assert np.all(sorted_keys[:-1] <= sorted_keys[1:])
        same_key = sorted_keys[:-1] == sorted_keys[1:]
        assert np.all(ord_np[:-1][same_key] < ord_np[1:][same_key])
    expected_gs = np.bincount(clamped, minlength=num_experts + 1)[:num_experts].astype(np.int32)
    assert np.array_equal(gs_np, expected_gs)


def test_moe_route_sort_registry_signatures_and_gpu_default():
    """Verify signature parity, registry entries, eligibility checks, and GPU default TileLang selection."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert kernel_registry.validate_signatures("moe_route_sort")

    assert kernel_registry.get("moe_route_sort", platform=Platform.XLA, backend=Backend.ANY) is not None
    assert kernel_registry.get("moe_route_sort", platform=Platform.TILELANG, backend=Backend.GPU) is not None
    assert _tl("moe_route_sort") is not None
    assert _xla("moe_route_sort") is not None

    keys_ok = jax.ShapeDtypeStruct((768,), jnp.int32)
    assert moe_route_sort_unsupported_reason(keys_ok, 128) is None
    assert moe_route_sort_unsupported_reason(keys_ok, 512) is None
    assert moe_route_sort_unsupported_reason(keys_ok, 1024) is None
    assert moe_route_sort_unsupported_reason(keys_ok, 0) is not None
    assert moe_route_sort_unsupported_reason(keys_ok, 1025) is not None
    assert moe_route_sort_unsupported_reason(jax.ShapeDtypeStruct((16, 4), jnp.int32), 128) is not None
    assert moe_route_sort_unsupported_reason(jax.ShapeDtypeStruct((768,), jnp.float32), 128) is not None

    op = MoeRouteSort()
    inv = Invocation(op_id="moe_route_sort", args=(keys_ok, 128), kwargs={})
    cfg_gpu = op.heuristic_cfg_gpu(inv)
    assert cfg_gpu.platform == "tilelang" and cfg_gpu.backend == "gpu"

    inv_unsupported = Invocation(op_id="moe_route_sort", args=(keys_ok, 2048), kwargs={})
    cfg_fallback = op.heuristic_cfg_gpu(inv_unsupported)
    assert cfg_fallback.platform == "xla" and cfg_fallback.backend == "any"

    inv_xla = Invocation(op_id="moe_route_sort", args=(keys_ok, 128), kwargs={"platform": "xla"})
    assert op.heuristic_cfg_gpu(inv_xla).platform == "xla"


@pytest.mark.parametrize("num_experts", [8, 128, 256, 384, 512])
@pytest.mark.parametrize("pairs", [0, 1, 6, 48, 768, 2048, 4096, 12288, 65536])
def test_moe_route_sort_single_and_multi_cta_bit_exact_parity(num_experts, pairs):
    """Single-CTA (<=4096) and Multi-CTA (>4096) TileLang kernels match XLA bit-for-bit."""
    rng = np.random.default_rng(_SEED + num_experts * 100003 + pairs)
    if pairs == 0:
        keys_np = np.empty((0,), dtype=np.int32)
    else:
        # Include valid keys plus sentinel keys (< 0 and >= num_experts)
        keys_np = rng.integers(-2, num_experts + 3, size=(pairs,), dtype=np.int32)
    keys = jnp.asarray(keys_np, jnp.int32)

    tl, xla = _tl("moe_route_sort"), _xla("moe_route_sort")
    ord_tl, pos_tl, gs_tl = jax.jit(lambda k: tl(k, num_experts))(keys)
    ord_xla, pos_xla, gs_xla = jax.jit(lambda k: xla(k, num_experts))(keys)

    _assert_route_sort_invariants(keys_np, num_experts, ord_tl, pos_tl, gs_tl)
    assert jnp.array_equal(ord_tl, ord_xla)
    assert jnp.array_equal(pos_tl, pos_xla)
    assert jnp.array_equal(gs_tl, gs_xla)


@pytest.mark.parametrize("num_experts", [8, 128, 512, 1024])
@pytest.mark.parametrize("pairs", [768, 4096, 12288])
@pytest.mark.parametrize(
    "pattern",
    ["all_same", "all_sentinel", "empty_experts", "skewed_noncontiguous", "mixed_sentinels"],
)
def test_moe_route_sort_edge_distributions_parity(num_experts, pairs, pattern):
    """Test adversarial distributions: all-same, all-sentinel, empty experts, skewed & non-contiguous."""
    rng = np.random.default_rng(_SEED + 9999 + num_experts + pairs)
    if pattern == "all_same":
        keys_np = np.full((pairs,), num_experts // 2, dtype=np.int32)
    elif pattern == "all_sentinel":
        keys_np = np.where(np.arange(pairs) % 2 == 0, -5, num_experts + 7).astype(np.int32)
    elif pattern == "empty_experts":
        # Only 3 active experts (first, middle, last); all others empty.
        active = np.array([0, num_experts // 2, num_experts - 1], dtype=np.int32)
        keys_np = active[rng.integers(0, len(active), size=(pairs,))]
    elif pattern == "skewed_noncontiguous":
        # 80% routed to one hot expert, 15% non-contiguous sparse experts, 5% sentinel.
        u = rng.uniform(size=(pairs,))
        sparse = rng.integers(0, max(1, num_experts // 4), size=(pairs,), dtype=np.int32) * 4
        keys_np = np.where(u < 0.80, num_experts - 1, np.where(u < 0.95, sparse, num_experts)).astype(np.int32)
    else:
        # Mix negative, zero, max valid, exact sentinel, and large OOB values.
        choices = np.array([-100, -1, 0, num_experts - 1, num_experts, num_experts + 42], dtype=np.int32)
        keys_np = choices[rng.integers(0, len(choices), size=(pairs,))]

    keys = jnp.asarray(keys_np, jnp.int32)
    tl, xla = _tl("moe_route_sort"), _xla("moe_route_sort")
    ord_tl, pos_tl, gs_tl = jax.jit(lambda k: tl(k, num_experts))(keys)
    ord_xla, pos_xla, gs_xla = jax.jit(lambda k: xla(k, num_experts))(keys)

    _assert_route_sort_invariants(keys_np, num_experts, ord_tl, pos_tl, gs_tl)
    assert jnp.array_equal(ord_tl, ord_xla)
    assert jnp.array_equal(pos_tl, pos_xla)
    assert jnp.array_equal(gs_tl, gs_xla)


def test_moe_route_sort_module_op_jit_and_grad_safe():
    """Verify public ``moe_route_sort`` default GPU dispatch, ``jax.jit``, and ``jax.grad`` safety."""
    rng = np.random.default_rng(_SEED + 4242)
    num_experts = 128
    tokens, top_k, hidden = 128, 6, 256
    logits = jnp.asarray(rng.standard_normal((tokens, num_experts)), jnp.float32)
    x = jnp.asarray(rng.standard_normal((tokens, hidden)), jnp.bfloat16)

    for pairs in (768, 12288):
        keys = jnp.asarray(rng.integers(-1, num_experts + 2, size=(pairs,)), jnp.int32)
        o_auto, p_auto, g_auto = jax.jit(lambda k: moe_route_sort(k, num_experts))(keys)
        o_tl, p_tl, g_tl = moe_route_sort(keys, num_experts, platform="tilelang")
        o_xla, p_xla, g_xla = moe_route_sort(keys, num_experts, platform="xla")
        assert jnp.array_equal(o_auto, o_xla) and jnp.array_equal(o_tl, o_xla)
        assert jnp.array_equal(p_auto, p_xla) and jnp.array_equal(p_tl, p_xla)
        assert jnp.array_equal(g_auto, g_xla) and jnp.array_equal(g_tl, g_xla)

    # Ensure stop_gradient on integer keys allows jax.grad through routing without hitting FFI JVP guard.
    def loss_fn(a, lg, plat):
        w, idx = jax.lax.top_k(lg, top_k)
        order, positions, _gs = moe_route_sort(jnp.ravel(idx), num_experts, platform=plat)
        sorted_x = a[order // top_k]
        unsorted = sorted_x[positions].reshape(tokens, top_k, hidden)
        out = jnp.sum(unsorted.astype(jnp.float32) * w[..., None], axis=1)
        return jnp.sum(out * out)

    x_f32 = x.astype(jnp.float32)
    gx_tl_f32, gl_tl_f32 = jax.jit(jax.grad(lambda a, lg: loss_fn(a, lg, "tilelang"), argnums=(0, 1)))(x_f32, logits)
    gx_xla_f32, gl_xla_f32 = jax.jit(jax.grad(lambda a, lg: loss_fn(a, lg, "xla"), argnums=(0, 1)))(x_f32, logits)
    assert jnp.allclose(gx_tl_f32, gx_xla_f32, rtol=1e-5, atol=1e-5)
    assert jnp.allclose(gl_tl_f32, gl_xla_f32, rtol=1e-5, atol=1e-5)

    gx_tl, gl_tl = jax.jit(jax.grad(lambda a, lg: loss_fn(a, lg, "tilelang"), argnums=(0, 1)))(x, logits)
    gx_xla, gl_xla = jax.jit(jax.grad(lambda a, lg: loss_fn(a, lg, "xla"), argnums=(0, 1)))(x, logits)
    # BF16 scatter-add ordering across non-fused FFI vs fused XLA differs by at most 1-2 BF16 ULPs (~1.5e-2).
    assert jnp.allclose(gx_tl.astype(jnp.float32), gx_xla.astype(jnp.float32), rtol=2e-2, atol=2e-2)
    assert jnp.allclose(gl_tl, gl_xla, rtol=1e-5, atol=1e-5)
