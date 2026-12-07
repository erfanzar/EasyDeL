# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Accelerator-only numerical parity tests for shared layer primitives."""

from __future__ import annotations

import math

import numpy as np
import pytest
import spectrax as spx
from easydel.layers.embeddings import create_sinusoidal_positions, sinusoidal_embedding_init
from easydel.layers.indexer import IndexerLayerNorm
from easydel.layers.linear_attention import Mamba1Mixer, Mamba2Mixer
from easydel.layers.mlp import softcapped_swiglu
from easydel.layers.moe import (
    make_sigmoid_bias_select_hook,
    normalize_selected_weights,
)
from easydel.layers.residual import BlockAttentionResidual
from easydel.layers.rotary import (
    AxialVisionRotaryEmbedding,
    apply_basic_rope,
    build_alibi_bias,
    compute_alibi_slopes,
    compute_basic_frequencies,
)
from jax import numpy as jnp
from spectrax.common_types import Replicated


@pytest.mark.parametrize("rotary_dim", [8, 16])
@pytest.mark.parametrize("is_neox_style", [True, False])
def test_apply_basic_rope_supports_none_key(rotary_dim: int, is_neox_style: bool):
    rng = np.random.default_rng(11)
    q = jnp.asarray(rng.standard_normal((2, 6, 4, 16)).astype(np.float32))
    k = jnp.asarray(rng.standard_normal((2, 6, 4, 16)).astype(np.float32))
    pos = jnp.broadcast_to(jnp.arange(6, dtype=jnp.int32)[None, :], (2, 6))
    freqs = compute_basic_frequencies(10000, rotary_dim, 32)

    q_both, k_both = apply_basic_rope(q, k, pos, freqs, rotary_dim=rotary_dim, is_neox_style=is_neox_style)
    q_only, k_only = apply_basic_rope(q, None, pos, freqs, rotary_dim=rotary_dim, is_neox_style=is_neox_style)
    assert k_only is None
    assert k_both is not None
    np.testing.assert_allclose(np.asarray(q_only), np.asarray(q_both), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("up_cap,linear_beta", [(3.5, None), (None, 2.5), (None, 0.0), (None, None)])
def test_softcapped_swiglu_matches_numpy_reference(up_cap: float | None, linear_beta: float | None):
    rng = np.random.default_rng(21)
    gate = rng.standard_normal((2, 5, 16)).astype(np.float32)
    up = rng.standard_normal((2, 5, 16)).astype(np.float32)
    gate_cap = 2.0

    sig = 1.0 / (1.0 + np.exp(-gate))
    expected_act = gate_cap * np.tanh(gate / gate_cap) * sig
    eff_up_cap = up_cap if up_cap is not None else linear_beta
    expected_up = eff_up_cap * np.tanh(up / eff_up_cap) if eff_up_cap else up
    expected = expected_act * expected_up

    actual = softcapped_swiglu(
        jnp.asarray(gate),
        jnp.asarray(up),
        gate_cap=gate_cap,
        up_cap=up_cap,
        linear_beta=linear_beta,
    )
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-5, atol=1e-5)


def test_normalize_selected_weights_and_sigmoid_bias_select_hook():
    weights = np.array([[0.2, 0.6], [0.0, 0.0]], dtype=np.float32)
    expected = weights / np.maximum(weights.sum(axis=-1, keepdims=True), 1e-8)
    actual = normalize_selected_weights(jnp.asarray(weights))
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-6, atol=1e-6)

    rng = np.random.default_rng(31)
    logits = rng.standard_normal((4, 8)).astype(np.float32)
    bias = rng.standard_normal((8,)).astype(np.float32) * 0.5
    hook = make_sigmoid_bias_select_hook(
        n_routed_experts=8,
        e_score_correction_bias=jnp.asarray(bias),
        n_group=2,
        topk_group=1,
        group_topk_k=2,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
    )
    topk_w, topk_idx = hook(jnp.asarray(logits), None, 2)
    assert topk_w.shape == (4, 2)
    assert topk_idx.shape == (4, 2)
    np.testing.assert_allclose(np.asarray(topk_w).sum(axis=-1), np.full((4,), 1.5), rtol=1e-5, atol=1e-5)


def test_block_attention_residual_kimi_weighted_raw_value_mode():
    rng = np.random.default_rng(41)
    hidden = 16
    mod = BlockAttentionResidual(
        hidden,
        num_queries=1,
        eps=1e-6,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        with_norm_scale=True,
        score_scale=1.0,
        normalize_values=False,
        query_param_name="weight",
        preserve_input_dtype=True,
        squeeze_single_query=True,
        candidates_axis=0,
        rngs=spx.Rngs(0),
    )
    assert hasattr(mod, "weight") and not hasattr(mod, "query")
    w = rng.standard_normal((hidden,)).astype(np.float32) * 0.3
    nw = rng.uniform(0.5, 1.5, size=(hidden,)).astype(np.float32)
    mod.weight.value = jnp.asarray(w)
    mod.norm.weight.value = jnp.asarray(nw)

    cands = [rng.standard_normal((2, 5, hidden)).astype(np.float32) for _ in range(3)]
    # Independent NumPy reference: score weighted RMSNorm keys without 1/sqrt(d), sum raw values.
    logits = []
    for c in cands:
        rms = np.sqrt(np.mean(c**2, axis=-1, keepdims=True) + 1e-6)
        k = (c / rms) * nw
        logits.append(np.einsum("d,btd->bt", w, k))
    logits_arr = np.stack(logits, axis=0)
    logits_arr -= np.max(logits_arr, axis=0, keepdims=True)
    alpha = np.exp(logits_arr)
    alpha /= np.sum(alpha, axis=0, keepdims=True)
    expected = sum(alpha[i, ..., None] * cands[i] for i in range(3))

    out_seq = mod([jnp.asarray(c) for c in cands])
    out_stack = mod(jnp.asarray(np.stack(cands, axis=0)))
    np.testing.assert_allclose(np.asarray(out_seq), expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_stack), expected, rtol=1e-5, atol=1e-5)
    # Single candidate returns raw candidate unchanged.
    out_single = mod([jnp.asarray(cands[0])])
    np.testing.assert_allclose(np.asarray(out_single), cands[0], rtol=0.0, atol=0.0)


def test_axial_vision_rotary_matches_all_zoo_conventions():
    # 1. Kimi-VL interleaved complex 2D grid
    kimi = AxialVisionRotaryEmbedding(dim=16, num_axes=2, theta=10000.0, interleave_axes=True, axis_order=("w", "h"))
    cis = np.asarray(kimi.grid_complex([(2, 3)]))
    assert cis.shape == (6, 8)
    assert cis.dtype == np.complex64

    # 2. Pixtral even/odd doubled angles
    pixtral = AxialVisionRotaryEmbedding(dim=16, num_axes=2, theta=10000.0, axis_freq_layout="even_odd")
    angles = np.asarray(pixtral.grid_angles([(1, 3, 3)], double=True))
    assert angles.shape == (9, 16)
    np.testing.assert_allclose(angles[:, :8], angles[:, 8:], rtol=0.0, atol=0.0)

    # 3. Llama4 1-based coords + trailing CLS sentinel (cis == 1 + 0j)
    llama4 = AxialVisionRotaryEmbedding(
        dim=16, num_axes=2, theta=10000.0, axis_order=("w", "h"), coord_offset=1, cls_token="last"
    )
    l4_cis = np.asarray(llama4.grid_complex([(2, 2)]))
    assert l4_cis.shape == (5, 8)
    np.testing.assert_allclose(l4_cis[-1], np.ones((8,), dtype=np.complex64), rtol=0.0, atol=0.0)

    # 4. Gemma4 direct Q/K rotation with precomputed table and partial pass-through
    gemma4 = AxialVisionRotaryEmbedding(dim=18, num_axes=2, theta=100.0, max_position=16, dtype=jnp.float32)
    rng = np.random.default_rng(51)
    q = jnp.asarray(rng.standard_normal((1, 4, 2, 18)).astype(np.float32))
    k = jnp.asarray(rng.standard_normal((1, 4, 2, 18)).astype(np.float32))
    pos = jnp.asarray([[[0, 0], [0, 1], [1, 0], [1, 1]]], dtype=jnp.int32)
    q_rot, k_rot = gemma4(q, k, pos)
    assert q_rot.shape == q.shape and k_rot is not None and k_rot.shape == k.shape
    # Tail channels [16:18] pass through untouched.
    np.testing.assert_allclose(np.asarray(q_rot[..., 16:]), np.asarray(q[..., 16:]), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dim", [16, 18])
def test_axial_vision_rotary_apply_to_qk_neox_parity_across_branches(dim: int):
    rng = np.random.default_rng(52 + dim)
    q = jnp.asarray(rng.standard_normal((2, 6, 3, dim)).astype(np.float32))
    k = jnp.asarray(rng.standard_normal((2, 6, 3, dim)).astype(np.float32))
    pos = jnp.asarray(rng.integers(0, 12, size=(2, 6, 2)), dtype=jnp.int32)

    precomputed = AxialVisionRotaryEmbedding(dim=dim, num_axes=2, theta=100.0, max_position=32, dtype=jnp.float32)
    dynamic = AxialVisionRotaryEmbedding(dim=dim, num_axes=2, theta=100.0, max_position=None, dtype=jnp.float32)

    q_pre, k_pre = precomputed.apply_to_qk(q, k, pos)
    q_dyn, k_dyn = dynamic.apply_to_qk(q, k, pos)
    all_true = jnp.ones((2, 6), dtype=jnp.bool_)
    q_masked, k_masked = precomputed.apply_to_qk(q, k, pos, valid_mask=all_true)

    assert k_pre is not None and k_dyn is not None and k_masked is not None
    np.testing.assert_allclose(np.asarray(q_dyn), np.asarray(q_pre), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(k_dyn), np.asarray(k_pre), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(q_masked), np.asarray(q_pre), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(k_masked), np.asarray(k_pre), rtol=1e-6, atol=1e-6)

    # Sentinel positions (valid_mask=False) leave Q/K unrotated while valid positions match.
    partial_mask = all_true.at[:, 0].set(False)
    q_sentinel, k_sentinel = precomputed.apply_to_qk(q, k, pos, valid_mask=partial_mask)
    assert k_sentinel is not None
    np.testing.assert_allclose(np.asarray(q_sentinel[:, 0]), np.asarray(q[:, 0]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(k_sentinel[:, 0]), np.asarray(k[:, 0]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(q_sentinel[:, 1:]), np.asarray(q_pre[:, 1:]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(k_sentinel[:, 1:]), np.asarray(k_pre[:, 1:]), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("num_heads", [8, 12])
def test_alibi_and_sinusoidal_match_numpy_references(num_heads: int):
    # BLOOM slopes reference
    cp2 = 2 ** math.floor(math.log2(num_heads))
    base = 2 ** (-(2 ** -(math.log2(cp2) - 3)))
    ref_bloom = base ** np.arange(1, 1 + cp2, dtype=np.float32)
    if cp2 != num_heads:
        eb = 2 ** (-(2 ** -(math.log2(2 * cp2) - 3)))
        rem = min(cp2, num_heads - cp2)
        ref_bloom = np.concatenate([ref_bloom, eb ** np.arange(1, 1 + 2 * rem, 2, dtype=np.float32)])
    np.testing.assert_allclose(
        np.asarray(compute_alibi_slopes(num_heads, style="bloom")), ref_bloom, rtol=1e-5, atol=1e-6
    )

    # MPT slopes + bias reference
    p2 = 2 ** math.ceil(math.log2(num_heads))
    ref_mpt = 1.0 / (2.0 ** (np.arange(1, p2 + 1, dtype=np.float32) * (8.0 / p2)))
    if p2 != num_heads:
        ref_mpt = np.concatenate([ref_mpt[1::2], ref_mpt[::2]])[:num_heads]
    np.testing.assert_allclose(np.asarray(compute_alibi_slopes(num_heads, style="mpt")), ref_mpt, rtol=1e-5, atol=1e-6)
    mpt_bias = np.asarray(build_alibi_bias(num_heads, style="mpt", sequence_length=5))
    assert mpt_bias.shape == (1, num_heads, 1, 5)
    np.testing.assert_allclose(
        mpt_bias,
        np.arange(-4, 1, dtype=np.float32)[None, None, None, :] * ref_mpt[None, :, None, None],
        rtol=1e-5,
        atol=1e-6,
    )

    # Sinusoidal positions reference
    sin_pos = np.asarray(create_sinusoidal_positions(6, 8, max_timescale=10000.0))
    init_pos = np.asarray(sinusoidal_embedding_init(None, (6, 8), jnp.float32))
    np.testing.assert_allclose(sin_pos, init_pos, rtol=0.0, atol=0.0)
    inc = math.log(10000.0) / (4 - 1)
    inv_t = np.exp(-inc * np.arange(4, dtype=np.float32))
    scaled = np.arange(6, dtype=np.float32)[:, None] * inv_t[None, :]
    ref_sin = np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1)
    np.testing.assert_allclose(sin_pos, ref_sin, rtol=1e-5, atol=1e-6)


def test_indexer_layer_norm_has_replicated_sharding_and_fp32_parity():
    norm = IndexerLayerNorm(16, eps=1e-6, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
    expected_axes = tuple(None for _ in Replicated.axes)
    assert norm.weight.sharding is not None and norm.weight.sharding.axis_names == expected_axes
    assert norm.bias.sharding is not None and norm.bias.sharding.axis_names == expected_axes

    rng = np.random.default_rng(61)
    x = rng.standard_normal((2, 4, 16)).astype(np.float32)
    out = np.asarray(norm(jnp.asarray(x, dtype=jnp.float32)))
    mean = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    expected = (x - mean) / np.sqrt(var + 1e-6)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_mamba1_and_mamba2_mixers_parameter_layout_and_cached_ops():
    from easydel.modules.mamba import MambaConfig
    from easydel.modules.mamba2 import Mamba2Config

    m1_cfg = MambaConfig(
        vocab_size=64,
        hidden_size=32,
        state_size=8,
        num_hidden_layers=1,
        conv_kernel=4,
        expand=2,
        time_step_rank=4,
    )
    m2_cfg = Mamba2Config(
        vocab_size=64,
        hidden_size=32,
        state_size=8,
        num_hidden_layers=1,
        conv_kernel=4,
        expand=2,
        num_heads=4,
        head_dim=16,
        n_groups=2,
        chunk_size=16,
    )
    with m1_cfg.mesh:
        m1 = Mamba1Mixer(m1_cfg, layer_idx=0, dtype=jnp.float32, param_dtype=jnp.float32, rms_eps=1e-6, rngs=spx.Rngs(0))
        assert m1.ssm_op.get_instance_requirements().cache.requires_cache is True
        assert m1.ragged_conv_op.get_instance_requirements().cache.requires_cache is False
        y1, _ = m1(jnp.ones((1, 4, 32), dtype=jnp.float32))
        assert y1.shape == (1, 4, 32) and bool(jnp.all(jnp.isfinite(y1)))

    with m2_cfg.mesh:
        m2 = Mamba2Mixer(
            m2_cfg,
            layer_idx=0,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            ssm_in_multiplier=1.25,
            ssm_multipliers=(1.0, 1.0, 1.0, 1.0, 1.0),
            rngs=spx.Rngs(1),
        )
        assert m2.ssm_op.get_instance_requirements().cache.requires_cache is True
        assert m2.ragged_conv_op.get_instance_requirements().cache.requires_cache is False
        y2, _ = m2(jnp.ones((1, 4, 32), dtype=jnp.float32))
        assert y2.shape == (1, 4, 32) and bool(jnp.all(jnp.isfinite(y2)))
