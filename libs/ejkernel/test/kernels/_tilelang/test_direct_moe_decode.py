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

"""TileLang GPU parity tests for direct_moe_decode (ungated & gated MoE decode)."""

from __future__ import annotations

from importlib import import_module

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules import direct_moe_decode

from ._helpers import _SEED, _max_abs, _randn, _tl, _xla

import_module("ejkernel.kernels._xla.direct_moe_decode")
import_module("ejkernel.kernels._tilelang.direct_moe_decode")


def _make_inputs(
    seed: int,
    *,
    tokens: int,
    hidden: int,
    inter: int,
    experts: int,
    k: int,
    activation: str,
    dtype=jnp.bfloat16,
    weight_dtype=None,
    topk_weight_dtype=jnp.float32,
    use_up_bias: bool = False,
    use_down_bias: bool = False,
    transpose_weights: bool = False,
    include_out_of_range: bool = False,
):
    w_dtype = dtype if weight_dtype is None else weight_dtype
    is_gated = activation in ("swiglu", "geglu", "clamped_swiglu")
    n_up = 2 * inter if is_gated else inter
    keys = jax.random.split(jax.random.PRNGKey(seed), 7)

    x = _randn(keys[0], (tokens, hidden), dtype=dtype, scale=0.4)
    topk_ids = jax.random.randint(keys[1], (tokens, k), 0, experts, dtype=jnp.int32)
    if include_out_of_range and tokens >= 1 and k >= 2:
        topk_ids = topk_ids.at[0, 0].set(-1)
        topk_ids = topk_ids.at[tokens - 1, k - 1].set(experts + 2)

    raw_w = jax.random.normal(keys[2], (tokens, k), dtype=jnp.float32)
    topk_weights = jax.nn.softmax(raw_w, axis=-1).astype(topk_weight_dtype)

    w_up_shape = (experts, n_up, hidden) if transpose_weights else (experts, hidden, n_up)
    w_down_shape = (experts, hidden, inter) if transpose_weights else (experts, inter, hidden)
    w_up = _randn(keys[3], w_up_shape, dtype=w_dtype, scale=0.15)
    w_down = _randn(keys[4], w_down_shape, dtype=w_dtype, scale=0.15)
    w_up_bias = _randn(keys[5], (experts, n_up), dtype=w_dtype, scale=0.1) if use_up_bias else None
    w_down_bias = _randn(keys[6], (experts, hidden), dtype=w_dtype, scale=0.1) if use_down_bias else None
    return x, topk_ids, topk_weights, w_up, w_down, w_up_bias, w_down_bias


def test_direct_moe_decode_registry_signatures():
    assert kernel_registry.validate_signatures("direct_moe_decode")
    assert kernel_registry.get("direct_moe_decode", platform=Platform.XLA, backend=Backend.ANY) is not None
    assert kernel_registry.get("direct_moe_decode", platform=Platform.TILELANG, backend=Backend.GPU) is not None


@pytest.mark.parametrize("activation", ["relu2", "silu", "gelu", "swiglu", "geglu", "clamped_swiglu"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("transpose_weights", [False, True])
def test_direct_moe_decode_activations_and_layouts_parity(activation, dtype, transpose_weights):
    x, topk_ids, topk_weights, w_up, w_down, w_up_bias, w_down_bias = _make_inputs(
        _SEED + 3101,
        tokens=4,
        hidden=256,
        inter=192,
        experts=16,
        k=4,
        activation=activation,
        dtype=dtype,
        use_up_bias=True,
        use_down_bias=True,
        transpose_weights=transpose_weights,
        include_out_of_range=True,
    )
    if activation == "clamped_swiglu":
        # Amplify x so pre-activations actively cross +/-limit (7.0) on both gate and up branches.
        x = (x.astype(jnp.float32) * 12.0).astype(dtype)
    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    kw = dict(
        activation=activation,
        act_limit=7.0 if activation == "clamped_swiglu" else None,
        w_up_bias=w_up_bias,
        w_down_bias=w_down_bias,
        transpose_weights=transpose_weights,
    )
    out_tl = tl(x, topk_ids, topk_weights, w_up, w_down, **kw)
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, **kw)

    assert out_tl.shape == x.shape
    assert out_tl.dtype == dtype
    assert jnp.all(jnp.isfinite(out_tl))
    if dtype == jnp.float32:
        assert _max_abs(out_tl, out_xla) < 3e-4
    else:
        assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=3.5e-2)


@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_direct_moe_decode_nemotron35_shape_parity(tokens):
    """Exact Nemotron 3.5-30B-A3B ungated relu2 decode dimensions (H=2688, I=1856, K=6)."""
    x, topk_ids, topk_weights, w_up, w_down, _, _ = _make_inputs(
        _SEED + 3102 + tokens,
        tokens=tokens,
        hidden=2688,
        inter=1856,
        experts=32,
        k=6,
        activation="relu2",
        dtype=jnp.bfloat16,
    )
    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    out_tl = jax.jit(lambda a, b, c, d, e: tl(a, b, c, d, e, activation="relu2"))(
        x, topk_ids, topk_weights, w_up, w_down
    )
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, activation="relu2")

    assert out_tl.shape == (tokens, 2688)
    assert out_tl.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(out_tl))
    # Outputs reach O(100) at H=2688, I=1856 where 1 BF16 ULP is 0.5; check relative ULP parity.
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=2e-2)


@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_direct_moe_decode_gated_swiglu_public_op_parity(tokens):
    """Gated fused gate_up SwiGLU decode (Qwen4 / DeepSeek / GLM-5 / Kimi pattern)."""
    x, topk_ids, topk_weights, w_up, w_down, _, _ = _make_inputs(
        _SEED + 3120 + tokens,
        tokens=tokens,
        hidden=2048,
        inter=1536,
        experts=24,
        k=8,
        activation="swiglu",
        dtype=jnp.bfloat16,
    )
    out_tl = jax.jit(lambda a, b, c, d, e: direct_moe_decode(a, b, c, d, e, activation="swiglu", platform="tilelang"))(
        x, topk_ids, topk_weights, w_up, w_down
    )
    out_xla = direct_moe_decode(x, topk_ids, topk_weights, w_up, w_down, activation="swiglu", platform="xla")

    assert out_tl.shape == (tokens, 2048)
    assert out_tl.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=2e-2)


@pytest.mark.parametrize("transpose_weights", [False, True])
def test_direct_moe_decode_unaligned_dims_and_all_invalid_routes(transpose_weights):
    """Verify non-tile-divisible H/I remainders and all-masked routes return exact zeros."""
    x, topk_ids, topk_weights, w_up, w_down, w_up_bias, w_down_bias = _make_inputs(
        _SEED + 3140,
        tokens=3,
        hidden=100,
        inter=70,
        experts=7,
        k=3,
        activation="geglu",
        dtype=jnp.float32,
        use_up_bias=True,
        use_down_bias=True,
        transpose_weights=transpose_weights,
        include_out_of_range=True,
    )
    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    kw = dict(
        activation="geglu",
        w_up_bias=w_up_bias,
        w_down_bias=w_down_bias,
        transpose_weights=transpose_weights,
    )
    out_tl = tl(x, topk_ids, topk_weights, w_up, w_down, **kw)
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, **kw)
    assert _max_abs(out_tl, out_xla) < 2e-4

    # All out-of-range expert ids (e.g. EP shard with zero local routes) must yield exact 0.0
    all_invalid = jnp.full_like(topk_ids, -1)
    out_zero = tl(x, all_invalid, topk_weights, w_up, w_down, **kw)
    assert jnp.array_equal(out_zero, jnp.zeros_like(out_zero))


@pytest.mark.parametrize("activation", ["relu2", "swiglu"])
def test_direct_moe_decode_auto_vs_explicit_splitk_parity(activation):
    """Both auto fused/split-K and explicit split-K (including non-divisible splits) match XLA."""
    x, topk_ids, topk_weights, w_up, w_down, w_up_bias, w_down_bias = _make_inputs(
        _SEED + 3180,
        tokens=2,
        hidden=256,
        inter=192,
        experts=12,
        k=4,
        activation=activation,
        dtype=jnp.bfloat16,
        use_up_bias=True,
        use_down_bias=True,
        include_out_of_range=True,
    )
    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    kw = dict(activation=activation, w_up_bias=w_up_bias, w_down_bias=w_down_bias)
    out_auto = tl(x, topk_ids, topk_weights, w_up, w_down, **kw)
    out_sk1 = tl(x, topk_ids, topk_weights, w_up, w_down, split_k_up=1, split_k_down=1, **kw)
    out_splitk = tl(x, topk_ids, topk_weights, w_up, w_down, split_k_up=3, split_k_down=5, **kw)
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, **kw)
    assert jnp.allclose(out_auto.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=3.5e-2)
    assert jnp.allclose(out_sk1.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=3.5e-2)
    assert jnp.allclose(out_splitk.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=3.5e-2)


@pytest.mark.parametrize("tokens", [1, 4, 8])
@pytest.mark.parametrize("use_bias", [False, True])
def test_direct_moe_decode_shared_mlp_fused_single_route_parity(tokens, use_bias):
    """Exact Nemotron 3.5 shared UngatedMLP (E=1, K=1, H=2688, I=3712) 2-launch fused path."""
    x, topk_ids, topk_weights, w_up, w_down, w_up_bias, w_down_bias = _make_inputs(
        _SEED + 3200 + tokens + (100 if use_bias else 0),
        tokens=tokens,
        hidden=2688,
        inter=3712,
        experts=1,
        k=1,
        activation="relu2",
        dtype=jnp.bfloat16,
        use_up_bias=use_bias,
        use_down_bias=use_bias,
    )
    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    kw = dict(activation="relu2", w_up_bias=w_up_bias, w_down_bias=w_down_bias)
    out_tl = jax.jit(lambda a, b, c, d, e: tl(a, b, c, d, e, **kw))(x, topk_ids, topk_weights, w_up, w_down)
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, **kw)

    assert out_tl.shape == (tokens, 2688)
    assert out_tl.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=2e-2)

    # Invalid expert id on K=1 fused down path must return exact zeros.
    out_zero = tl(x, jnp.full_like(topk_ids, -1), topk_weights, w_up, w_down, **kw)
    assert jnp.array_equal(out_zero, jnp.zeros_like(out_zero))


@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
def test_direct_moe_decode_gated_shared_mlp_and_bn64_path_parity(activation):
    """Verify both gated E=1,K=1 fused 2-launch path and BN=64/BK=16 wide-grid path."""
    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")

    # 1. Gated E=1, K=1 shared MLP (2 launches: fused gated up + fused single down).
    x, topk_ids, topk_weights, w_up, w_down, w_up_bias, w_down_bias = _make_inputs(
        _SEED + 3240,
        tokens=4,
        hidden=512,
        inter=768,
        experts=1,
        k=1,
        activation=activation,
        dtype=jnp.bfloat16,
        use_up_bias=True,
        use_down_bias=True,
    )
    kw = dict(activation=activation, w_up_bias=w_up_bias, w_down_bias=w_down_bias)
    out_tl = tl(x, topk_ids, topk_weights, w_up, w_down, **kw)
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, **kw)
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=3.5e-2)

    # 2. Wide static grid triggering BN=64, BK=16 (k * (n // 64) = 16 * 32 = 512 >= 444).
    x2, ids2, w2, wu2, wd2, _, _ = _make_inputs(
        _SEED + 3260,
        tokens=1,
        hidden=2048,
        inter=2048,
        experts=16,
        k=16,
        activation=activation,
        dtype=jnp.bfloat16,
    )
    out_tl2 = tl(x2, ids2, w2, wu2, wd2, activation=activation)
    out_xla2 = xla(x2, ids2, w2, wu2, wd2, activation=activation)
    assert jnp.allclose(out_tl2.astype(jnp.float32), out_xla2.astype(jnp.float32), rtol=1.5e-2, atol=3.5e-2)


def test_direct_moe_decode_splitk_and_tile_selection_policy():
    """Verify B300-saturating split-K policy (>= 592 CTAs) across routed, shared, and int64 shapes."""
    from ejkernel.kernels._tilelang.direct_moe_decode._impl import _resolve_split_k
    from ejkernel.kernels._tilelang.direct_moe_decode._kernel import resolve_direct_moe_tile

    # Nemotron 3.5 Routed MoE (E=128, K=6, H=2688, I=1856): BN=32, BK=32.
    # T=1 has 348 Up / 504 Down tiles (< 592 CTAs) -> SK=2 (696 / 1008 CTAs).
    # T=2 has 696 Up / 1008 Down tiles (>= 592 CTAs) -> SK=1 fused.
    assert resolve_direct_moe_tile(
        k=6,
        k_in=2688,
        n_out=1856,
        experts=128,
        w_dtype=jnp.bfloat16,
        transpose_weights=False,
    ) == (32, 32, 128, True)
    assert (
        _resolve_split_k(
            1, 6, 2688, 1856, transpose_weights=False, requested=None, experts=128, can_fuse=True, n_cta_dim=1856
        )
        == 2
    )
    assert (
        _resolve_split_k(
            1, 6, 1856, 2688, transpose_weights=False, requested=None, experts=128, can_fuse=False, n_cta_dim=2688
        )
        == 2
    )
    assert (
        _resolve_split_k(
            2, 6, 2688, 1856, transpose_weights=False, requested=None, experts=128, can_fuse=True, n_cta_dim=1856
        )
        == 1
    )
    assert (
        _resolve_split_k(
            2, 6, 1856, 2688, transpose_weights=False, requested=None, experts=128, can_fuse=False, n_cta_dim=2688
        )
        == 1
    )

    # Nemotron 3.5 Shared MLP (E=1, K=1, H=2688, I=3712 and I=1856):
    # T=1 has only 116 Up / 84 Down tiles -> SK=6 (696 CTAs) / SK=8 (672 CTAs).
    # T=4 gets SK=2 (928 / 672 CTAs) for I=3712 and SK=3 / SK=2 (696 / 672 CTAs) for I=1856.
    # T=8 has 928 Up / 672 Down tiles (>= 592 CTAs) -> SK=1 fused (2 launches total).
    assert (
        _resolve_split_k(
            1, 1, 2688, 3712, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=3712
        )
        == 6
    )
    assert (
        _resolve_split_k(
            1, 1, 3712, 2688, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=2688
        )
        == 8
    )
    assert (
        _resolve_split_k(
            4, 1, 2688, 3712, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=3712
        )
        == 2
    )
    assert (
        _resolve_split_k(
            4, 1, 3712, 2688, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=2688
        )
        == 2
    )
    assert (
        _resolve_split_k(
            4, 1, 2688, 1856, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=1856
        )
        == 3
    )
    assert (
        _resolve_split_k(
            4, 1, 1856, 2688, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=2688
        )
        == 2
    )
    assert (
        _resolve_split_k(
            8, 1, 2688, 1856, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=1856
        )
        == 2
    )
    assert (
        _resolve_split_k(
            8, 1, 2688, 3712, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=3712
        )
        == 1
    )
    assert (
        _resolve_split_k(
            8, 1, 3712, 2688, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=2688
        )
        == 1
    )

    # DeepSeek-scale wide Down (K=8, H=6144, EP=4 E=64): BN=64, BK=16.
    assert resolve_direct_moe_tile(
        k=8,
        k_in=2048,
        n_out=6144,
        experts=64,
        w_dtype=jnp.bfloat16,
        transpose_weights=False,
    ) == (64, 16, 128, True)

    # DeepSeek V4 int64 shape (E=128, K=8, H=4096, N_up=4096 = 2.15B >= 2B):
    # uses non-vec int64 path (BN=128, BK=64 -> 256 CTAs at T=1 -> SK=3 -> 768 CTAs).
    assert resolve_direct_moe_tile(
        k=8,
        k_in=4096,
        n_out=4096,
        experts=128,
        w_dtype=jnp.bfloat16,
        transpose_weights=False,
    ) == (64, 16, 128, False)
    assert (
        _resolve_split_k(
            1, 8, 4096, 4096, transpose_weights=False, requested=None, experts=128, can_fuse=False, n_cta_dim=2048
        )
        == 3
    )

    # Tiny-N TP-sharded shared MLP (32 CTAs < 592) splits K up to _MAX_SPLIT_K (16).
    assert (
        _resolve_split_k(
            1, 1, 8192, 1024, transpose_weights=False, requested=None, experts=1, can_fuse=True, n_cta_dim=1024
        )
        == 16
    )

    # GLM-5.3-Flash routed MoE (E=288, K=8, H=4096, I=1024) with separate WGate/WUp:
    # fits int32 (288*4096*1024 = 1.21B < 2B); T=1 has 256 Up / 512 Down CTAs -> SK=3 / SK=2.
    assert resolve_direct_moe_tile(
        k=8,
        k_in=4096,
        n_out=1024,
        experts=288,
        w_dtype=jnp.bfloat16,
        transpose_weights=False,
        total_n_dim=1024,
    ) == (32, 32, 128, True)
    assert (
        _resolve_split_k(
            1,
            8,
            4096,
            1024,
            transpose_weights=False,
            requested=None,
            experts=288,
            can_fuse=True,
            n_cta_dim=1024,
            weight_tensors=2,
        )
        == 3
    )
    assert resolve_direct_moe_tile(
        k=8,
        k_in=1024,
        n_out=4096,
        experts=288,
        w_dtype=jnp.bfloat16,
        transpose_weights=False,
    ) == (64, 16, 128, True)
    assert (
        _resolve_split_k(
            1, 8, 1024, 4096, transpose_weights=False, requested=None, experts=288, can_fuse=False, n_cta_dim=4096
        )
        == 2
    )


@pytest.mark.parametrize("hidden", [2048, 4096])
@pytest.mark.parametrize("tokens", [1, 4, 16])
@pytest.mark.parametrize("separate_gate", [False, True])
def test_direct_moe_decode_glm5_clamped_swiglu_parity(hidden, tokens, separate_gate):
    """GLM-5.3-Flash / DeepSeek-V4.1 clamped_swiglu shapes (E=288, H=2048/4096, I=1024, K=8, limit=7.0).

    Uses large inputs so gate pre-activations saturate both > +limit (upper-clamped)
    and < -limit (NOT lower-clamped) and up pre-activations saturate both +limit and -limit.
    """
    experts, inter, k, limit = 288, 1024, 8, 7.0
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 3300 + hidden + tokens + (50 if separate_gate else 0)), 6)

    # Large scale guarantees heavy upper-gate clamping, deep-negative gate SiLU, and two-sided up clamping.
    x = _randn(keys[0], (tokens, hidden), dtype=jnp.bfloat16, scale=3.5)
    topk_ids = jax.random.randint(keys[1], (tokens, k), 0, experts, dtype=jnp.int32)
    topk_weights = jax.nn.softmax(jax.random.normal(keys[2], (tokens, k), dtype=jnp.float32), axis=-1)
    w_down = _randn(keys[4], (experts, inter, hidden), dtype=jnp.bfloat16, scale=0.12)

    if separate_gate:
        w_gate = _randn(keys[3], (experts, hidden, inter), dtype=jnp.bfloat16, scale=0.25)
        w_up = _randn(keys[5], (experts, hidden, inter), dtype=jnp.bfloat16, scale=0.25)
        out_tl = jax.jit(
            lambda a, b, c, wg, wu, wd: direct_moe_decode(
                a,
                b,
                c,
                wu,
                wd,
                activation="clamped_swiglu",
                act_limit=limit,
                w_gate=wg,
                platform="tilelang",
            )
        )(x, topk_ids, topk_weights, w_gate, w_up, w_down)
        out_xla = direct_moe_decode(
            x,
            topk_ids,
            topk_weights,
            w_up,
            w_down,
            activation="clamped_swiglu",
            act_limit=limit,
            w_gate=w_gate,
            platform="xla",
        )
    else:
        # Use 64 experts for fused 2*I layout at H=4096 to also keep test memory modest on single GPU.
        eff_e = 64 if hidden == 4096 else experts
        topk_ids = topk_ids % eff_e
        w_down = w_down[:eff_e]
        w_up = _randn(keys[3], (eff_e, hidden, 2 * inter), dtype=jnp.bfloat16, scale=0.25)
        out_tl = jax.jit(
            lambda a, b, c, wu, wd: direct_moe_decode(
                a,
                b,
                c,
                wu,
                wd,
                activation="clamped_swiglu",
                act_limit=limit,
                platform="tilelang",
            )
        )(x, topk_ids, topk_weights, w_up, w_down)
        out_xla = direct_moe_decode(
            x,
            topk_ids,
            topk_weights,
            w_up,
            w_down,
            activation="clamped_swiglu",
            act_limit=limit,
            platform="xla",
        )

    assert out_tl.shape == (tokens, hidden)
    assert out_tl.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("transpose_weights", [False, True])
@pytest.mark.parametrize("split_k_up", [1, 3])
def test_direct_moe_decode_clamped_swiglu_separate_gate_extreme_inputs(transpose_weights, split_k_up):
    """Verify exact clamping asymmetry (gate upper-only, up two-sided) on extreme inputs + split-K + biases."""
    tokens, hidden, inter, experts, k, limit = 4, 256, 192, 12, 4, 7.0
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 3400 + split_k_up + (10 if transpose_weights else 0)), 8)

    # Extreme +/- scale hits gate >> +7, gate << -7 (must decay to 0 via SiLU, not clamp to -7!), up >> +7, up << -7.
    x = _randn(keys[0], (tokens, hidden), dtype=jnp.float32, scale=8.0)
    topk_ids = jax.random.randint(keys[1], (tokens, k), 0, experts, dtype=jnp.int32).at[0, 0].set(-1)
    topk_weights = jax.nn.softmax(jax.random.normal(keys[2], (tokens, k), dtype=jnp.float32), axis=-1)

    w_shape = (experts, inter, hidden) if transpose_weights else (experts, hidden, inter)
    wd_shape = (experts, hidden, inter) if transpose_weights else (experts, inter, hidden)
    w_gate = _randn(keys[3], w_shape, dtype=jnp.float32, scale=0.4)
    w_up = _randn(keys[4], w_shape, dtype=jnp.float32, scale=0.4)
    w_down = _randn(keys[5], wd_shape, dtype=jnp.float32, scale=0.15)
    w_gate_bias = _randn(keys[6], (experts, inter), dtype=jnp.float32, scale=2.0)
    w_up_bias = _randn(keys[7], (experts, inter), dtype=jnp.float32, scale=2.0)

    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    kw = dict(
        activation="clamped_swiglu",
        act_limit=limit,
        w_gate=w_gate,
        w_gate_bias=w_gate_bias,
        w_up_bias=w_up_bias,
        transpose_weights=transpose_weights,
    )
    out_tl = tl(x, topk_ids, topk_weights, w_up, w_down, split_k_up=split_k_up, split_k_down=2, **kw)
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, **kw)

    # Also verify exact agreement with fused concatenation layout.
    concat_axis = 1 if transpose_weights else 2
    w_fused = jnp.concatenate([w_gate, w_up], axis=concat_axis)
    b_fused = jnp.concatenate([w_gate_bias, w_up_bias], axis=1)
    out_fused = tl(
        x,
        topk_ids,
        topk_weights,
        w_fused,
        w_down,
        activation="clamped_swiglu",
        act_limit=limit,
        w_up_bias=b_fused,
        transpose_weights=transpose_weights,
        split_k_up=split_k_up,
        split_k_down=2,
    )

    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < 5e-4
    assert _max_abs(out_tl, out_fused) < 1e-4


def test_direct_moe_decode_clamped_swiglu_validation():
    """Verify act_limit validation errors on both XLA and TileLang entry points."""
    x = jnp.zeros((1, 64), dtype=jnp.float32)
    ids = jnp.zeros((1, 2), dtype=jnp.int32)
    weights = jnp.ones((1, 2), dtype=jnp.float32)
    w_up = jnp.zeros((4, 64, 64), dtype=jnp.float32)
    w_down = jnp.zeros((4, 32, 64), dtype=jnp.float32)

    for fn in (_xla("direct_moe_decode"), _tl("direct_moe_decode")):
        with pytest.raises(ValueError, match="act_limit"):
            fn(x, ids, weights, w_up, w_down, activation="clamped_swiglu")
        with pytest.raises(ValueError, match="positive and finite"):
            fn(x, ids, weights, w_up, w_down, activation="clamped_swiglu", act_limit=0.0)
        with pytest.raises(ValueError, match="positive and finite"):
            fn(x, ids, weights, w_up, w_down, activation="clamped_swiglu", act_limit=-7.0)
        with pytest.raises(ValueError, match="positive and finite"):
            fn(x, ids, weights, w_up, w_down, activation="clamped_swiglu", act_limit=float("inf"))
        with pytest.raises(ValueError, match="only supported"):
            fn(x, ids, weights, w_up, w_down, activation="swiglu", act_limit=7.0)


@pytest.mark.parametrize("split_k", [1, 2, 3, 4, 5, 6, 7, 8])
def test_direct_moe_decode_triple_ring_splitk_tile_remainders_parity(split_k):
    """Verify 2-buffer ping-pong split-K + vectorized reduce across every eff_tiles remainder (0,1,2,3,4,5,6,8)."""
    # H=256 (8 tiles of BK=32), I=192 (6 tiles of BK=32): sweeping SK=1..8 exercises
    # eff_tiles = 0 (idle splits), 1, 2, 3, 4, 5, 6, 8 (even/odd pair_main + has_odd)!
    x, topk_ids, topk_weights, w_up, w_down, w_up_bias, w_down_bias = _make_inputs(
        _SEED + 3500 + split_k,
        tokens=1,
        hidden=256,
        inter=192,
        experts=8,
        k=4,
        activation="relu2",
        dtype=jnp.bfloat16,
        use_up_bias=True,
        use_down_bias=True,
        include_out_of_range=True,
    )
    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    kw = dict(activation="relu2", w_up_bias=w_up_bias, w_down_bias=w_down_bias)
    out_tl = tl(x, topk_ids, topk_weights, w_up, w_down, split_k_up=split_k, split_k_down=split_k, **kw)
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, **kw)
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=3.5e-2)


def test_direct_moe_decode_deepseek_v4_int64_indexing_parity():
    """Verify >= 2B-element int64 expert indexing on DeepSeek V4 shape (E=128, H=4096, I=2048, swiglu)."""
    # w_up shape (128, 4096, 4096) has 2,147,483,648 elements >= _INT32_ELEM_LIMIT (2B),
    # exercising the int64 path in moe_up_splitk and selecting the high expert index 127.
    tokens, hidden, inter, experts = 1, 4096, 2048, 128
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 3600), 5)
    x = _randn(keys[0], (tokens, hidden), dtype=jnp.bfloat16, scale=0.2)
    # Force expert 127 (offset > 2^31 - 1!) and expert 0 to catch any int32 wraparound.
    topk_ids = jnp.array([[0, experts - 1]], dtype=jnp.int32)
    topk_weights = jnp.array([[0.4, 0.6]], dtype=jnp.float32)
    w_up = _randn(keys[1], (experts, hidden, 2 * inter), dtype=jnp.bfloat16, scale=0.08)
    w_down = _randn(keys[2], (experts, inter, hidden), dtype=jnp.bfloat16, scale=0.08)

    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    out_tl = jax.jit(lambda a, b, c, d, e: tl(a, b, c, d, e, activation="swiglu"))(
        x, topk_ids, topk_weights, w_up, w_down
    )
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, activation="swiglu")

    assert out_tl.shape == (tokens, hidden)
    assert out_tl.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("tokens", [16, 32, 64])
@pytest.mark.parametrize("use_bias", [False, True])
def test_direct_moe_decode_fused_down_combine_qwen_decode_buckets_parity(tokens, use_bias):
    """Verify 2-launch fused multi-K down+combine path on Qwen3-Next / Qwen4 decode buckets (T=16, 32, 64)."""
    # H=2048, BN=32 -> h_tiles_down=64 -> T*64 >= 1024 >= 592 triggers moe_down_fused_combine!
    x, topk_ids, topk_weights, w_up, w_down, w_up_bias, w_down_bias = _make_inputs(
        _SEED + 3700 + tokens + (100 if use_bias else 0),
        tokens=tokens,
        hidden=2048,
        inter=512,
        experts=64,
        k=10,
        activation="swiglu",
        dtype=jnp.bfloat16,
        use_up_bias=use_bias,
        use_down_bias=use_bias,
        include_out_of_range=True,
    )
    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    kw = dict(activation="swiglu", w_up_bias=w_up_bias, w_down_bias=w_down_bias)
    out_tl = jax.jit(lambda a, b, c, d, e: tl(a, b, c, d, e, **kw))(x, topk_ids, topk_weights, w_up, w_down)
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, **kw)

    assert out_tl.shape == (tokens, 2048)
    assert out_tl.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=1.5e-2, atol=3.5e-2)

    # All out-of-range expert ids on the fused multi-K combine path must produce exact zeros.
    out_zero = tl(x, jnp.full_like(topk_ids, -1), topk_weights, w_up, w_down, **kw)
    assert jnp.array_equal(out_zero, jnp.zeros_like(out_zero))


def test_direct_moe_decode_int64_down_vectorized_indexing_parity():
    """Verify 128-bit vectorized int64 indexing on >= 2B-element w_down (DeepSeek-V3 / GLM-5 scale)."""
    # w_down shape (128, 2048, 8192) has 2,147,483,648 elements >= _INT32_ELEM_LIMIT (2B).
    tokens, hidden, inter, experts = 1, 8192, 2048, 128
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 3800), 4)
    x = _randn(keys[0], (tokens, hidden), dtype=jnp.bfloat16, scale=0.15)
    topk_ids = jnp.array([[0, experts - 1]], dtype=jnp.int32)
    topk_weights = jnp.array([[0.35, 0.65]], dtype=jnp.float32)
    w_up = _randn(keys[1], (experts, hidden, inter), dtype=jnp.bfloat16, scale=0.05)
    w_down = _randn(keys[2], (experts, inter, hidden), dtype=jnp.bfloat16, scale=0.05)

    tl, xla = _tl("direct_moe_decode"), _xla("direct_moe_decode")
    out_tl = jax.jit(lambda a, b, c, d, e: tl(a, b, c, d, e, activation="relu2"))(
        x, topk_ids, topk_weights, w_up, w_down
    )
    out_xla = xla(x, topk_ids, topk_weights, w_up, w_down, activation="relu2")

    assert out_tl.shape == (tokens, hidden)
    assert out_tl.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), rtol=2e-2, atol=5e-2)
