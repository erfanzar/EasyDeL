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

"""Accelerator parity tests for O(L) packed vision encoders, Code2Wav, and ALiBi.

Every test here executes JAX numerics and intentionally omits ``cpu_ok`` so
``conftest.py`` enforces running on a real TPU/GPU accelerator.
"""

from __future__ import annotations

import itertools

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.layers.attention import FlexibleAttentionModule, block_diagonal_bias
from easydel.layers.attention._unified import (
    _alibi_blockwise_attention,
    cu_seqlens_to_mask_info,
    cu_seqlens_to_segment_ids,
    run_dense_encoder_attention,
)
from easydel.modules.clip.modeling_clip import CLIPAttention
from easydel.modules.deepseek_v41.modeling_deepseek_v41_vision import DeepseekV41VisionAttention
from easydel.modules.falcon.modeling_falcon import FalconAttention, FalconModel, bloom_alibi_slopes
from easydel.modules.glm4v.modeling_glm4v import Glm4vVisionAttention
from easydel.modules.hunyuan_vl.modeling_hunyuan_vl import HunYuanVLVisionAttention
from easydel.modules.inkling2.modeling_inkling2_vision import Inkling2VisionAttention
from easydel.modules.internvl.modeling_internvl import InternVLVisionAttention
from easydel.modules.kimi_vl.modeling_kimi_vl import MoonVitEncoderLayer
from easydel.modules.mosaic_mpt.modeling_mosaic import MptModel
from easydel.modules.muse_glimmer.modeling_muse_glimmer import MuseGlimmerVisionAttention
from easydel.modules.qwen2_vl.modeling_qwen2_vl import Qwen2VLVisionAttention
from easydel.modules.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioAttention,
    Qwen3OmniMoeCode2WavAttention,
    Qwen3OmniMoeVisionAttention,
)
from easydel.modules.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionAttention
from easydel.modules.siglip.modeling_siglip import SiglipAttention
from ejkernel.types import MaskInfo


@pytest.mark.parametrize(
    ("cu_seqlens", "seq_length"),
    [
        ([0, 3, 7, 10], 10),
        ([0, 2, 2, 5], 5),  # empty interior segment
        ([0, 3, 6], 9),  # trailing padding beyond cu_seqlens[-1]
        ([2, 5, 7], 8),  # leading + trailing padding
    ],
)
def test_cu_seqlens_to_mask_info_matches_block_diagonal_bias(cu_seqlens, seq_length):
    cu = jnp.asarray(cu_seqlens, dtype=jnp.int32)
    mask_info = jax.jit(lambda c: cu_seqlens_to_mask_info(c, seq_length))(cu)
    assert getattr(mask_info, "_attention_mask", None) is None

    seg_ids = np.asarray(jax.jit(lambda c: cu_seqlens_to_segment_ids(c, seq_length))(cu))[0]
    expected_bias = np.asarray(block_diagonal_bias(cu, seq_length, jnp.float32))[0]
    expected_vis = expected_bias == 0.0
    got_vis = (seg_ids[:, None] >= 0) & (seg_ids[None, :] >= 0) & (seg_ids[:, None] == seg_ids[None, :])
    np.testing.assert_array_equal(got_vis, expected_vis)


@pytest.mark.parametrize(
    ("seq_len", "head_dim", "causal", "sliding_window"),
    [
        (197, 64, False, None),
        (577, 72, False, None),
        (197, 64, True, 32),
    ],
)
def test_run_dense_encoder_attention_tpu_padding_and_grad_parity(seq_len, head_dim, causal, sliding_window):
    num_heads = 4
    cfg_ref = ed.LlamaConfig(
        hidden_size=num_heads * head_dim,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        num_hidden_layers=1,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg_ref.attn_dtype = jnp.float32
    cfg_ref.attn_mechanism = "vanilla"

    cfg_cand = ed.LlamaConfig(
        hidden_size=num_heads * head_dim,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        num_hidden_layers=1,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg_cand.attn_dtype = jnp.float32
    cfg_cand.attn_mechanism = "auto"

    rng = np.random.default_rng(7)
    q = jnp.asarray(rng.standard_normal((1, seq_len, num_heads, head_dim)), jnp.float32)
    k = jnp.asarray(rng.standard_normal((1, seq_len, num_heads, head_dim)), jnp.float32)
    v = jnp.asarray(rng.standard_normal((1, seq_len, num_heads, head_dim)), jnp.float32)
    cu = jnp.asarray([0, seq_len // 2, seq_len], dtype=jnp.int32)
    mask_info = cu_seqlens_to_mask_info(cu, seq_len)

    with cfg_ref.mesh:
        ref_perf = FlexibleAttentionModule(
            rngs=spx.Rngs(0),
            base_config=cfg_ref,
            softmax_scale=head_dim**-0.5,
            dropout_prob=0.0,
            requires_cache=False,
        )
        cand_perf = FlexibleAttentionModule(
            rngs=spx.Rngs(0),
            base_config=cfg_cand,
            softmax_scale=head_dim**-0.5,
            dropout_prob=0.0,
            requires_cache=False,
        )

        def _loss(perf, q_, k_, v_):
            out = run_dense_encoder_attention(
                perf,
                query_states=q_,
                key_states=k_,
                value_states=v_,
                mask_info=mask_info,
                causal=causal,
                sliding_window=sliding_window,
                compute_dtype=jnp.float32,
            ).attention_outputs
            return jnp.sum(out * out)

        out_ref = run_dense_encoder_attention(
            ref_perf,
            query_states=q,
            key_states=k,
            value_states=v,
            mask_info=mask_info,
            causal=causal,
            sliding_window=sliding_window,
            compute_dtype=jnp.float32,
        ).attention_outputs
        out_cand = run_dense_encoder_attention(
            cand_perf,
            query_states=q,
            key_states=k,
            value_states=v,
            mask_info=mask_info,
            causal=causal,
            sliding_window=sliding_window,
            compute_dtype=jnp.float32,
        ).attention_outputs
        out_cand_np = np.asarray(out_cand)
        out_ref_np = np.asarray(out_ref)
        # ``attn_mechanism="auto"`` selects TPU SplashAttention with bf16 MXU compute;
        # enforce tight mean-abs accuracy alongside bf16-appropriate peak tolerances.
        is_bf16 = cand_perf.metadata.runtime_dtype == jnp.bfloat16
        fwd_tol = 2.5e-2 if is_bf16 else 2e-3
        bwd_tol = 5e-2 if is_bf16 else 5e-3
        assert float(np.mean(np.abs(out_cand_np - out_ref_np))) < 2e-3
        np.testing.assert_allclose(out_cand_np, out_ref_np, atol=fwd_tol, rtol=fwd_tol)

        grads_ref = jax.grad(lambda q_, k_, v_: _loss(ref_perf, q_, k_, v_), argnums=(0, 1, 2))(q, k, v)
        grads_cand = jax.grad(lambda q_, k_, v_: _loss(cand_perf, q_, k_, v_), argnums=(0, 1, 2))(q, k, v)
        for gr, gc in zip(grads_ref, grads_cand, strict=True):
            gr_np = np.asarray(gr)
            gc_np = np.asarray(gc)
            assert np.all(np.isfinite(gc_np))
            assert float(np.mean(np.abs(gc_np - gr_np))) < 5e-3
            np.testing.assert_allclose(gc_np, gr_np, atol=bwd_tol, rtol=bwd_tol)


def test_hunyuan_vl_vision_attention_matches_segmented_reference():
    cfg = ed.HunYuanVLVisionConfig(
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        num_hidden_layers=1,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg.attn_dtype = jnp.float32
    cfg.attn_mechanism = "auto"

    rng = np.random.default_rng(1)
    hidden = jnp.asarray(rng.standard_normal((1, 12, 64)), jnp.float32)
    cu = jnp.asarray([0, 5, 12], dtype=jnp.int32)

    with jax.default_matmul_precision("highest"), cfg.mesh:
        attn = HunYuanVLVisionAttention(
            config=cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
            layer_idx=0,
        )
        got = jax.jit(attn)(hidden, cu)

        # Independent per-segment reference matching the prior pairwise loop.
        q, k, v = attn._project_qkv(hidden)
        q = jnp.transpose(q.reshape(1, 12, attn.num_heads, attn.head_dim), (0, 2, 1, 3))
        k = jnp.transpose(k.reshape(1, 12, attn.num_key_value_heads, attn.head_dim), (0, 2, 1, 3))
        v = jnp.transpose(v.reshape(1, 12, attn.num_key_value_heads, attn.head_dim), (0, 2, 1, 3))
        chunks = []
        for s, e in itertools.pairwise([0, 5, 12]):
            scores = jnp.matmul(q[:, :, s:e], jnp.swapaxes(k[:, :, s:e], -1, -2)) * (attn.head_dim**-0.5)
            probs = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(q.dtype)
            chunks.append(jnp.swapaxes(jnp.matmul(probs, v[:, :, s:e]), 1, 2))
        ref = attn.output_projection(jnp.concatenate(chunks, axis=1).reshape(1, 12, -1))
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-4, rtol=1e-4)


def test_muse_glimmer_vision_lazy_mask_info_matches_legacy_bias():
    cfg = ed.MuseGlimmerVisionConfig(
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        num_hidden_layers=2,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg.attn_dtype = jnp.float32
    cfg.attn_mechanism = "auto"

    rng = np.random.default_rng(2)
    seq_len, head_dim = 10, 16
    hidden = jnp.asarray(rng.standard_normal((seq_len, 64)), jnp.float32)
    freqs = jnp.asarray(rng.standard_normal((seq_len, head_dim)), jnp.float32)
    pos_emb = (jnp.cos(freqs), jnp.sin(freqs))
    cu = jnp.asarray([0, 4, 10], dtype=jnp.int32)
    legacy_bias = block_diagonal_bias(cu, seq_len, jnp.float32, add_head_axis=True)
    mask_info = cu_seqlens_to_mask_info(cu, seq_len)

    with jax.default_matmul_precision("highest"), cfg.mesh:
        attn = MuseGlimmerVisionAttention(
            config=cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
            layer_idx=0,
        )
        out_legacy = attn(hidden, legacy_bias, pos_emb)
        out_lazy = attn(hidden, None, pos_emb, mask_info=mask_info)
        np.testing.assert_allclose(np.asarray(out_lazy), np.asarray(out_legacy), atol=1e-4, rtol=1e-4)


def test_qwen3_omni_moe_code2wav_sliding_window_matches_dense_reference():
    from easydel.layers.rotary import apply_rope_split_half
    from easydel.modules.qwen3_omni_moe.modeling_qwen3_omni_moe import _code2wav_position_embeddings

    cfg = ed.Qwen3OmniMoeCode2WavConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=4,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg.attn_dtype = jnp.float32
    cfg.attn_mechanism = "blocksparse"

    rng = np.random.default_rng(3)
    b, seq_len = 2, 11
    hidden = jnp.asarray(rng.standard_normal((b, seq_len, 64)), jnp.float32)
    mask_2d = jnp.asarray([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=jnp.bool_)

    with jax.default_matmul_precision("highest"), cfg.mesh:
        attn = Qwen3OmniMoeCode2WavAttention(
            config=cfg,
            layer_idx=0,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
        )
        # Independent fp32 reference with exact causal + sliding-window + key-padding masking.
        qkv = attn.qkv_proj(hidden)
        q_ref, k_ref, v_ref = attn.qkv_proj.split(qkv, config=cfg)
        q_ref = q_ref.reshape(b, seq_len, attn.num_heads, attn.head_dim)
        k_ref = k_ref.reshape(b, seq_len, attn.num_key_value_heads, attn.head_dim)
        v_ref = v_ref.reshape(b, seq_len, attn.num_key_value_heads, attn.head_dim)
        cos, sin = _code2wav_position_embeddings(cfg, hidden, None)
        q_ref = apply_rope_split_half(q_ref, cos, sin)
        k_ref = apply_rope_split_half(k_ref, cos, sin)
        k_exp = jnp.repeat(k_ref, attn.num_heads // attn.num_key_value_heads, axis=2)
        v_exp = jnp.repeat(v_ref, attn.num_heads // attn.num_key_value_heads, axis=2)
        logits_base = jnp.einsum("bqhd,bkhd->bhqk", q_ref, k_exp, precision=jax.lax.Precision.HIGHEST) * (
            attn.head_dim**-0.5
        )
        causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
        win = jnp.triu(jnp.ones((seq_len, seq_len), dtype=jnp.bool_), k=-cfg.sliding_window + 1)

        for am in (None, mask_2d):
            got = attn(hidden, attention_mask=am)
            valid = (causal & win)[None, None, :, :]
            if am is not None:
                valid = valid & am[:, None, None, :]
            masked_logits = jnp.where(valid, logits_base, -jnp.inf)
            row_max = jnp.max(masked_logits, axis=-1, keepdims=True)
            row_max = jnp.where(jnp.isfinite(row_max), row_max, 0.0)
            exp_l = jnp.where(valid, jnp.exp(masked_logits - row_max), 0.0)
            denom = jnp.sum(exp_l, axis=-1, keepdims=True)
            probs = exp_l / jnp.where(denom > 0.0, denom, 1.0)
            ctx = jnp.einsum("bhqk,bkhd->bqhd", probs, v_exp, precision=jax.lax.Precision.HIGHEST).reshape(
                b, seq_len, -1
            )
            ref = attn.o_proj(ctx)
            np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-4, rtol=1e-4)
            if am is not None:
                # Left-padded query rows with zero visible causal keys must produce exact zeros (no NaN / leak).
                np.testing.assert_allclose(np.asarray(got[1, :2]), np.zeros((2, 64), dtype=np.float32), atol=1e-6)


def test_packed_vision_encoders_honor_config_and_survive_paged_retarget():
    rng = np.random.default_rng(4)

    # Qwen3-VL & GLM4V seq_length == 1 regression (previously passed MODE_DECODE without cache_view).
    q3_cfg = ed.Qwen3VLVisionConfig(
        hidden_size=32, num_heads=4, intermediate_size=64, depth=1, sharding_axis_dims=(1, 1, 1, 1, 1, 1)
    )
    q3_cfg.attn_mechanism = "ragged_page_attention_v3"
    q3_cfg.attn_dtype = jnp.float32
    with q3_cfg.mesh:
        q3_attn = Qwen3VLVisionAttention(
            q3_cfg, layer_idx=0, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0)
        )
        out1 = q3_attn(jnp.ones((1, 32), jnp.float32), jnp.asarray([0, 1], jnp.int32), jnp.zeros((1, 8), jnp.float32))
        assert out1.shape == (1, 32)
        assert q3_cfg.attn_dtype == jnp.float32

    g4_cfg = ed.Glm4vVisionConfig(
        hidden_size=32, num_heads=4, intermediate_size=64, depth=1, sharding_axis_dims=(1, 1, 1, 1, 1, 1)
    )
    g4_cfg.attn_mechanism = "ragged_page_attention_v3"
    g4_cfg.attn_dtype = jnp.float32
    with g4_cfg.mesh:
        g4_attn = Glm4vVisionAttention(g4_cfg, layer_idx=0, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
        out1 = g4_attn(jnp.ones((1, 32), jnp.float32), jnp.asarray([0, 1], jnp.int32), jnp.zeros((1, 8), jnp.float32))
        assert out1.shape == (1, 32)

    # Verify other vision towers survive paged retargeting cleanly.
    clip_cfg = ed.CLIPVisionConfig(
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        num_hidden_layers=1,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    clip_cfg.attn_mechanism = "ragged_page_attention_v3"
    with clip_cfg.mesh:
        clip_attn = CLIPAttention(clip_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
        assert clip_attn(jnp.asarray(rng.standard_normal((1, 5, 32)), jnp.float32), None).attention_output.shape == (
            1,
            5,
            32,
        )

    sig_cfg = ed.SiglipVisionConfig(
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        num_hidden_layers=1,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    sig_cfg.attn_mechanism = "ragged_page_attention_v3"
    with sig_cfg.mesh:
        sig_attn = SiglipAttention(sig_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
        assert sig_attn(jnp.asarray(rng.standard_normal((1, 5, 32)), jnp.float32), None).attention_output.shape == (
            1,
            5,
            32,
        )

    ivl_cfg = ed.InternVLVisionConfig(
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        num_hidden_layers=1,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    ivl_cfg.attn_mechanism = "ragged_page_attention_v3"
    with ivl_cfg.mesh:
        ivl_attn = InternVLVisionAttention(ivl_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
        assert ivl_attn(jnp.asarray(rng.standard_normal((1, 5, 32)), jnp.float32), None).attention_output.shape == (
            1,
            5,
            32,
        )

    # Confirm Qwen2VL, KimiVL, Inkling2Vision, DeepseekV41Vision, Qwen3OmniMoe Vision/Audio construct cleanly.
    from easydel.modules.deepseek_v41.deepseek_v41_configuration import DeepseekV41Config
    from easydel.modules.inkling2.inkling2_configuration import Inkling2VisionConfig
    from easydel.modules.kimi_vl.kimi_vl_configuration import MoonViTConfig
    from easydel.modules.qwen2_vl.qwen2_vl_configuration import Qwen2VLVisionConfig
    from easydel.modules.qwen3_omni_moe.qwen3_omni_moe_configuration import (
        Qwen3OmniMoeAudioEncoderConfig,
        Qwen3OmniMoeVisionEncoderConfig,
    )

    q2_cfg = Qwen2VLVisionConfig(embed_dim=32, num_heads=4, depth=1, sharding_axis_dims=(1, 1, 1, 1, 1, 1))
    q2_cfg.attn_mechanism = "ragged_page_attention_v3"
    with q2_cfg.mesh:
        _ = Qwen2VLVisionAttention(
            q2_cfg, layer_idx=0, dim=32, num_heads=4, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0)
        )

    kv_cfg = MoonViTConfig(
        hidden_size=32, num_attention_heads=4, num_hidden_layers=1, sharding_axis_dims=(1, 1, 1, 1, 1, 1)
    )
    kv_cfg.attn_mechanism = "ragged_page_attention_v3"
    with kv_cfg.mesh:
        _ = MoonVitEncoderLayer(
            num_heads=4,
            hidden_dim=32,
            mlp_dim=64,
            activation=jax.nn.gelu,
            base_config=kv_cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            rngs=spx.Rngs(0),
        )

    ink_cfg = Inkling2VisionConfig(
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        num_hidden_layers=1,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    ink_cfg.attn_mechanism = "ragged_page_attention_v3"
    with ink_cfg.mesh:
        _ = Inkling2VisionAttention(ink_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))

    dsv_cfg = DeepseekV41Config(
        hidden_size=64,
        vision_config={"hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 1},
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    dsv_cfg.attn_mechanism = "ragged_page_attention_v3"
    with dsv_cfg.mesh:
        _ = DeepseekV41VisionAttention(dsv_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))

    omni_v_cfg = Qwen3OmniMoeVisionEncoderConfig(
        hidden_size=32, num_heads=4, intermediate_size=64, depth=1, sharding_axis_dims=(1, 1, 1, 1, 1, 1)
    )
    omni_v_cfg.attn_mechanism = "ragged_page_attention_v3"
    with omni_v_cfg.mesh:
        _ = Qwen3OmniMoeVisionAttention(
            omni_v_cfg, layer_idx=0, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0)
        )

    omni_a_cfg = Qwen3OmniMoeAudioEncoderConfig(
        d_model=32,
        encoder_attention_heads=4,
        encoder_ffn_dim=64,
        encoder_layers=1,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    omni_a_cfg.attn_mechanism = "ragged_page_attention_v3"
    with omni_a_cfg.mesh:
        _ = Qwen3OmniMoeAudioAttention(
            omni_a_cfg, layer_idx=0, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0)
        )


def _dense_alibi_reference(
    q,
    k,
    v,
    *,
    alibi_bias=None,
    alibi_slopes=None,
    q_seg=None,
    kv_seg=None,
    q_pos=None,
    kv_pos=None,
    causal=True,
    sliding_window=None,
    logits_soft_cap=None,
    softmax_aux=None,
):
    b, q_len, hq, d = q.shape
    kv_len = k.shape[1]
    hkv = k.shape[2]
    if hq != hkv:
        k = jnp.repeat(k, hq // hkv, axis=2)
        v = jnp.repeat(v, hq // hkv, axis=2)
    scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32)) * (d**-0.5)
    if alibi_bias is not None:
        scores = scores + alibi_bias.astype(jnp.float32)
    elif alibi_slopes is not None:
        rel = (kv_pos[:, None, :] - q_pos[:, :, None]).astype(jnp.float32)
        scores = scores + alibi_slopes[None, :, None, None] * rel[:, None, :, :]
    if logits_soft_cap is not None:
        scores = logits_soft_cap * jnp.tanh(scores / logits_soft_cap)
    valid = jnp.ones((b, 1, q_len, kv_len), dtype=jnp.bool_)
    if q_seg is not None and kv_seg is not None:
        valid = (
            valid
            & ((q_seg[:, :, None] >= 0) & (kv_seg[:, None, :] >= 0) & (q_seg[:, :, None] == kv_seg[:, None, :]))[
                :, None, :, :
            ]
        )
    if causal and not (q_len == 1 and kv_len > 1):
        valid = valid & (kv_pos[:, None, None, :] <= q_pos[:, None, :, None])
    if sliding_window is not None:
        w = sliding_window - 1
        valid = valid & (kv_pos[:, None, None, :] >= q_pos[:, None, :, None] - w)
        valid = valid & (kv_pos[:, None, None, :] <= q_pos[:, None, :, None] + w)
    scores = jnp.where(valid, scores, -jnp.inf)
    if softmax_aux is not None:
        if softmax_aux.ndim == 4:
            aux = softmax_aux.astype(jnp.float32)
            if aux.shape[1] == hkv and hkv != hq:
                aux = jnp.repeat(aux, hq // hkv, axis=1)
            aux = jnp.broadcast_to(aux, (b, hq, q_len, aux.shape[-1]))
        else:
            aux = jnp.broadcast_to(softmax_aux[None, :, None, None], (b, hq, q_len, 1))
        combined = jnp.concatenate([scores, aux], axis=-1)
        probs = jax.nn.softmax(combined, axis=-1)[..., : -aux.shape[-1]]
        probs = jnp.where(valid, probs, 0.0)
    else:
        m = jnp.max(scores, axis=-1, keepdims=True)
        m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
        ex = jnp.where(valid, jnp.exp(scores - m_safe), 0.0)
        denom = jnp.sum(ex, axis=-1, keepdims=True)
        probs = jnp.where(denom > 0.0, ex / jnp.maximum(denom, 1e-30), 0.0)
    return jnp.einsum("bhqk,bkhd->bqhd", probs, v.astype(jnp.float32))


def test_alibi_blockwise_attention_matches_dense_reference_and_grad():
    rng = np.random.default_rng(5)
    b, seq_len, hq, hkv, d = 2, 13, 8, 2, 16
    q = jnp.asarray(rng.standard_normal((b, seq_len, hq, d)), jnp.float32)
    k = jnp.asarray(rng.standard_normal((b, seq_len, hkv, d)), jnp.float32)
    v = jnp.asarray(rng.standard_normal((b, seq_len, hkv, d)), jnp.float32)
    seg = jnp.asarray([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, -1, -1], [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, -1]], jnp.int32)
    pos = jnp.asarray([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 0, 0], [0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0]], jnp.int32)
    slopes = jnp.asarray([2 ** (-8 * (i + 1) / hq) for i in range(hq)], jnp.float32)
    per_key_bias = slopes[None, :, None, None] * pos[:, None, None, :].astype(jnp.float32)
    sinks = jnp.asarray(rng.standard_normal((hq,)), jnp.float32)
    mask_info = MaskInfo.from_segments(q_segment_ids=seg, kv_segment_ids=seg, q_positions=pos, kv_positions=pos)

    with jax.default_matmul_precision("highest"):
        # Case 1: slopes + sliding_window + soft_cap + sinks + packed segments.
        got = _alibi_blockwise_attention(
            q,
            k,
            v,
            alibi_bias=None,
            alibi_slopes=slopes,
            mask_info=mask_info,
            q_positions=pos,
            kv_positions=pos,
            causal=True,
            sliding_window=4,
            softmax_scale=d**-0.5,
            logits_soft_cap=15.0,
            softmax_aux=sinks,
            block_q=4,
            block_k=5,
        )
        ref = _dense_alibi_reference(
            q,
            k,
            v,
            alibi_slopes=slopes,
            q_seg=seg,
            kv_seg=seg,
            q_pos=pos,
            kv_pos=pos,
            causal=True,
            sliding_window=4,
            logits_soft_cap=15.0,
            softmax_aux=sinks,
        )
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=1e-5)

        # Case 2: per-key bias (Falcon/MPT shape) + jax.grad parity.
        got_b = _alibi_blockwise_attention(
            q,
            k,
            v,
            alibi_bias=per_key_bias,
            alibi_slopes=None,
            mask_info=mask_info,
            q_positions=pos,
            kv_positions=pos,
            causal=True,
            sliding_window=None,
            softmax_scale=d**-0.5,
            block_q=4,
            block_k=5,
        )
        ref_b = _dense_alibi_reference(
            q,
            k,
            v,
            alibi_bias=per_key_bias,
            q_seg=seg,
            kv_seg=seg,
            q_pos=pos,
            kv_pos=pos,
            causal=True,
        )
        np.testing.assert_allclose(np.asarray(got_b), np.asarray(ref_b), atol=1e-5, rtol=1e-5)

        g_got = jax.grad(
            lambda q_: jnp.sum(
                _alibi_blockwise_attention(
                    q_,
                    k,
                    v,
                    alibi_bias=per_key_bias,
                    alibi_slopes=None,
                    mask_info=mask_info,
                    q_positions=pos,
                    kv_positions=pos,
                    causal=True,
                    sliding_window=None,
                    softmax_scale=d**-0.5,
                    block_q=4,
                    block_k=5,
                )
            )
        )(q)
        g_ref = jax.grad(
            lambda q_: jnp.sum(
                _dense_alibi_reference(
                    q_, k, v, alibi_bias=per_key_bias, q_seg=seg, kv_seg=seg, q_pos=pos, kv_pos=pos, causal=True
                )
            )
        )(q)
        assert np.all(np.isfinite(np.asarray(g_got)))
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), atol=1e-4, rtol=1e-4)

        # Case 3: single-token decode (q_len=1, kv_len=13) with active prefix mask.
        q_dec = q[:, :1]
        dec_mask = jnp.asarray([[True] * 7 + [False] * 6, [True] * 10 + [False] * 3])
        dec_info = MaskInfo.from_segments(
            q_segment_ids=jnp.zeros((b, 1), jnp.int32),
            kv_segment_ids=jnp.where(dec_mask, 0, -1).astype(jnp.int32),
        )
        got_dec = _alibi_blockwise_attention(
            q_dec,
            k,
            v,
            alibi_bias=per_key_bias,
            alibi_slopes=None,
            mask_info=dec_info,
            q_positions=jnp.asarray([[6], [9]], jnp.int32),
            kv_positions=jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (b, seq_len)),
            causal=True,
            sliding_window=None,
            softmax_scale=d**-0.5,
            block_q=4,
            block_k=5,
        )
        ref_dec = _dense_alibi_reference(
            q_dec,
            k,
            v,
            alibi_bias=per_key_bias,
            q_seg=jnp.zeros((b, 1), jnp.int32),
            kv_seg=jnp.where(dec_mask, 0, -1).astype(jnp.int32),
            q_pos=jnp.asarray([[6], [9]], jnp.int32),
            kv_pos=jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (b, seq_len)),
            causal=True,
        )
        np.testing.assert_allclose(np.asarray(got_dec), np.asarray(ref_dec), atol=1e-5, rtol=1e-5)

        # Case 4: 4-D per-token GQA softmax_aux (B, Hkv, Q, S) with Q > block_q + invalid 3-D guard.
        sinks_4d = jnp.asarray(rng.standard_normal((b, hkv, seq_len, 2)), jnp.float32)
        got_4d = _alibi_blockwise_attention(
            q,
            k,
            v,
            alibi_bias=None,
            alibi_slopes=slopes,
            mask_info=mask_info,
            q_positions=pos,
            kv_positions=pos,
            causal=True,
            sliding_window=None,
            softmax_scale=d**-0.5,
            softmax_aux=sinks_4d,
            block_q=4,
            block_k=5,
        )
        ref_4d = _dense_alibi_reference(
            q,
            k,
            v,
            alibi_slopes=slopes,
            q_seg=seg,
            kv_seg=seg,
            q_pos=pos,
            kv_pos=pos,
            causal=True,
            softmax_aux=sinks_4d,
        )
        np.testing.assert_allclose(np.asarray(got_4d), np.asarray(ref_4d), atol=1e-5, rtol=1e-5)

        with pytest.raises(ValueError, match="1-D, 2-D, or 4-D"):
            _alibi_blockwise_attention(
                q,
                k,
                v,
                alibi_bias=None,
                alibi_slopes=slopes,
                mask_info=mask_info,
                q_positions=pos,
                kv_positions=pos,
                causal=True,
                sliding_window=None,
                softmax_scale=d**-0.5,
                softmax_aux=jnp.zeros((b, hq, seq_len), jnp.float32),
                block_q=4,
                block_k=5,
            )


def test_falcon_attention_blocksparse_alibi_none_uses_falcon_slopes():
    import math

    from spectrax import common_types

    cfg = ed.FalconConfig(
        vocab_size=64,
        hidden_size=96,
        num_hidden_layers=1,
        num_attention_heads=6,  # non-power-of-two to exercise BLOOM slope extension
        num_kv_heads=6,
        ffn_hidden_size=128,
        alibi=True,
        multi_query=False,
        new_decoder_architecture=False,
        parallel_attn=False,
        bias=False,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg.attn_dtype = jnp.float32
    cfg.attn_mechanism = "blocksparse"

    cfg_van = ed.FalconConfig(**{**cfg.to_dict(), "attn_mechanism": "vanilla"})
    cfg_van.attn_dtype = jnp.float32

    rng = np.random.default_rng(9)
    n = 12
    hidden = jnp.asarray(rng.standard_normal((1, n, 96)), jnp.float32)
    mask_info = MaskInfo.dynamic_init(input_ids=jnp.ones((1, n), jnp.int32))
    pos = jnp.arange(n, dtype=jnp.int32)[None, :]
    slopes = bloom_alibi_slopes(6).astype(jnp.bfloat16).astype(jnp.float32) / math.sqrt(16)
    hf_alibi = slopes[None, :, None, None] * jnp.arange(n, dtype=jnp.float32)[None, None, None, :]

    with jax.default_matmul_precision("highest"), cfg.mesh:
        attn_bs = FalconAttention(
            cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
            layer_idx=0,
        )
        attn_van = FalconAttention(
            cfg_van,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
            layer_idx=0,
        )
        out_bs = attn_bs(hidden, mask_info, pos, common_types.MODE_TRAIN, alibi=None).attention_output
        out_van = attn_van(hidden, mask_info, pos, common_types.MODE_TRAIN, alibi=hf_alibi).attention_output
        np.testing.assert_allclose(np.asarray(out_bs), np.asarray(out_van), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("attn_mechanism", ["vanilla", "blocksparse"])
def test_falcon_packed_alibi_isolation_and_blocksparse_parity(attn_mechanism):
    cfg = ed.FalconConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_kv_heads=4,
        ffn_hidden_size=128,
        alibi=True,
        multi_query=False,
        new_decoder_architecture=False,
        parallel_attn=False,
        bias=False,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg.attn_dtype = jnp.float32
    cfg.attn_mechanism = attn_mechanism

    doc1 = jnp.asarray([[1, 5, 9, 13, 17]], jnp.int32)
    doc2 = jnp.asarray([[2, 6, 10, 14, 18, 22]], jnp.int32)
    packed = jnp.concatenate([doc1, doc2], axis=1)
    seg_ids = jnp.asarray([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], jnp.int32)
    packed_mask = MaskInfo.from_segments(q_segment_ids=seg_ids)

    with jax.default_matmul_precision("highest"), cfg.mesh:
        model = FalconModel(
            cfg, dtype=jnp.float32, param_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST, rngs=spx.Rngs(0)
        )
        out_packed = model(input_ids=packed, mask_info=packed_mask).last_hidden_state
        out_doc2 = model(input_ids=doc2).last_hidden_state
        np.testing.assert_allclose(np.asarray(out_packed[:, 5:]), np.asarray(out_doc2), atol=1e-4, rtol=1e-4)

        if attn_mechanism == "blocksparse":
            cfg_van = ed.FalconConfig(**{**cfg.to_dict(), "attn_mechanism": "vanilla"})
            cfg_van.attn_dtype = jnp.float32
            model_van = FalconModel(
                cfg_van,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(0),
            )
            out_van = model_van(input_ids=packed, mask_info=packed_mask).last_hidden_state
            np.testing.assert_allclose(np.asarray(out_packed), np.asarray(out_van), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("attn_mechanism", ["vanilla", "blocksparse"])
def test_mpt_packed_alibi_isolation_and_blocksparse_parity(attn_mechanism):
    cfg = ed.MptConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        expansion_ratio=2,
        max_seq_len=64,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg.attn_dtype = jnp.float32
    cfg.attn_mechanism = attn_mechanism

    doc1 = jnp.asarray([[3, 7, 11, 15, 19]], jnp.int32)
    doc2 = jnp.asarray([[4, 8, 12, 16, 20, 24]], jnp.int32)
    packed = jnp.concatenate([doc1, doc2], axis=1)
    seg_ids = jnp.asarray([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], jnp.int32)
    packed_mask = MaskInfo.from_segments(q_segment_ids=seg_ids)

    with jax.default_matmul_precision("highest"), cfg.mesh:
        model = MptModel(
            cfg, dtype=jnp.float32, param_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST, rngs=spx.Rngs(0)
        )
        out_packed = model(input_ids=packed, mask_info=packed_mask).last_hidden_state
        out_doc2 = model(input_ids=doc2).last_hidden_state
        np.testing.assert_allclose(np.asarray(out_packed[:, 5:]), np.asarray(out_doc2), atol=1e-4, rtol=1e-4)

        if attn_mechanism == "blocksparse":
            cfg_van = ed.MptConfig(**{**cfg.to_dict(), "attn_mechanism": "vanilla"})
            cfg_van.attn_dtype = jnp.float32
            model_van = MptModel(
                cfg_van,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(0),
            )
            out_van = model_van(input_ids=packed, mask_info=packed_mask).last_hidden_state
            np.testing.assert_allclose(np.asarray(out_packed), np.asarray(out_van), atol=1e-4, rtol=1e-4)
