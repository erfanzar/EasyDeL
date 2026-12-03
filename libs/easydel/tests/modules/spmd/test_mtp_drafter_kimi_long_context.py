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

"""Accelerator parity & long-context contract tests for MTP, DraftAttention, Kimi AttnRes, and DeepSeek-V4.1.

These tests execute JAX array computation and must run on TPU/GPU (never marked ``cpu_ok``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.caching import TransformerCache, TransformerCacheConfig, TransformerMetadata
from easydel.layers.attention import AttentionMechanisms
from easydel.modules._drafting import DraftAttention, _draft_mask_info, create_dspark_attention_mask
from easydel.modules.deepseek_v41 import DeepseekV41Config, DeepseekV41ForCausalLM
from easydel.modules.dspark import DSparkConfig
from easydel.modules.glm5_next import Glm5NextMTPHead, Glm5NextTextConfig
from easydel.modules.kimi_linear import KimiLinearConfig
from easydel.modules.kimi_linear.modeling_kimi_linear import KimiAttentionResidual, KimiLinearModel
from easydel.modules.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MTPLayer, Qwen3_5TextConfig
from ejkernel.types import MaskInfo
from spectrax import common_types


def _qwen35_config(**overrides) -> Qwen3_5TextConfig:
    kwargs = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        mtp_num_hidden_layers=1,
        mtp_loss_coef=0.3,
        attn_output_gate=True,
        rms_norm_eps=1e-6,
        partial_rotary_factor=0.25,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    kwargs.update(overrides)
    return Qwen3_5TextConfig(**kwargs)


def _glm5_next_config(**overrides) -> Glm5NextTextConfig:
    kwargs = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=8,
        q_lora_rank=8,
        qk_rope_head_dim=0,
        qk_nope_head_dim=8,
        v_head_dim=8,
        index_topk=64,
        index_head_dim=8,
        index_n_heads=2,
        index_kpool=4,
        layer_types=["linear_attention", "deepseek_sparse_attention"],
        mlp_layer_types=["dense", "dense"],
        linear_head_dim=8,
        linear_num_heads=2,
        linear_conv_kernel_dim=4,
        hc_mult=2,
        max_position_embeddings=128,
        initializer_range=0.2,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    kwargs.update(overrides)
    return Glm5NextTextConfig(**kwargs)


def _kimi_config(**overrides) -> KimiLinearConfig:
    kwargs = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        kv_lora_rank=16,
        q_lora_rank=None,
        mla_use_nope=False,
        linear_attn_config={
            "full_attn_layers": [2, 4],
            "kda_layers": [1, 3],
            "num_heads": 2,
            "head_dim": 8,
            "short_conv_kernel_size": 4,
        },
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    kwargs.update(overrides)
    return KimiLinearConfig(**kwargs)


def _deepseek_v41_config(**overrides) -> DeepseekV41Config:
    kwargs = dict(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=9,
        num_nextn_predict_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=16,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        compress_ratios=[0, 2, 2, 2, 1, 1, 1, 1, 0],
        kv_source_layer_ids=[1, 4],
        index_source_layer_ids=[1, 3, 4, 6, 7],
        candidate_source_layer_id=4,
        candidate_topk_blocks=4,
        candidate_block_size=2,
        index_n_heads=8,
        index_head_dim=16,
        index_topk=5,
        hc_mult=2,
        hc_sinkhorn_iters=6,
        sliding_window=4,
        rms_norm_eps=1e-6,
        engram_layer_ids=[],
        dspark_target_layer_ids=[6, 7, 8],
        dspark_noise_token_id=5,
        image_token_id=7,
        max_position_embeddings=128,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    kwargs.update(overrides)
    cfg = DeepseekV41Config(**kwargs)
    cfg.moe_force_xla_gmm = True
    cfg.attach_custom_arguments()
    return cfg


def test_qwen3_5_mtp_layer_inherits_non_paged_mechanism_and_guards_paged_serving():
    """Qwen3_5MTPLayer preserves non-paged config.attn_mechanism and stays cache-safe when paged."""
    sdpa_cfg = _qwen35_config(attn_mechanism="sdpa")
    with sdpa_cfg.mesh:
        layer = Qwen3_5MTPLayer(sdpa_cfg, layer_idx=0, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
    assert layer.self_attn.config.attn_mechanism == "sdpa"
    assert "sdpa" in str(layer.self_attn.attention_performer.impl.get_impl_name())

    bs_cfg = _qwen35_config(attn_mechanism="blocksparse")
    with bs_cfg.mesh:
        bs_layer = Qwen3_5MTPLayer(bs_cfg, layer_idx=0, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
    assert bs_layer.self_attn.config.attn_mechanism == "blocksparse"

    # Paged serving backbone must still run on a drafter-local TransformerCache without crashing.
    paged_cfg = _qwen35_config(
        attn_mechanism="ragged_page_attention_v3", decode_attn_mechanism="ragged_page_attention_v3"
    )
    with paged_cfg.mesh:
        paged_layer = Qwen3_5MTPLayer(
            paged_cfg, layer_idx=0, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0)
        )
        assert paged_layer.self_attn.config.attn_mechanism == AttentionMechanisms.AUTO
        assert paged_layer.self_attn.config.decode_attn_mechanism is None
        cache_cfg = TransformerCacheConfig.create(
            batch_size=1,
            sequence_length=16,
            num_hidden_layers=1,
            pad_token_id=0,
            num_heads=paged_cfg.num_attention_heads,
            head_dim=paged_cfg.head_dim,
            key_heads=paged_cfg.num_key_value_heads,
            value_heads=paged_cfg.num_key_value_heads,
        )
        cache = TransformerCache.init_cache(mesh=paged_cfg.mesh, config=cache_cfg, dtype=jnp.float32)
        view = cache.views[0]
        h = jax.random.normal(jax.random.PRNGKey(0), (1, 4, paged_cfg.hidden_size), dtype=jnp.float32)
        pos = jnp.arange(4, dtype=jnp.int32)[None, :]
        mask_info = MaskInfo.dynamic_init(mask_info=None, input_ids=None, inputs_embeds=h, attention_mask=None)
        meta = TransformerMetadata(postpadded=False, starts=view.starts, indexes=view.indexes)
        out, updated_view = paged_layer(h, mask_info, pos, common_types.MODE_PREFILL, view, meta, None)
    assert out.shape == h.shape
    assert bool(jnp.all(jnp.isfinite(out)))
    assert updated_view is not None


def test_qwen3_5_mtp_sdpa_matches_vanilla_and_trains_with_packed_mask():
    """Qwen3_5ForCausalLM MTP loss & gradients under sdpa match vanilla on packed MaskInfo."""
    ids = jnp.asarray([[3, 7, 11, 15, 2, 9, 13, 19]], dtype=jnp.int32)
    segments = jnp.asarray([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=jnp.int32)
    packed_mask = MaskInfo.from_segments(segments)

    def _run(mech: str):
        cfg = _qwen35_config(attn_mechanism=mech)
        cfg.attn_dtype = jnp.float32
        with cfg.mesh, jax.default_matmul_precision("highest"):
            model = Qwen3_5ForCausalLM(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(0),
            )
            gdef, gstate, gother = model.split_module()

            def loss_fn(state):
                m = model.merge_module(gdef, state, gother)
                out = m(input_ids=ids, mask_info=packed_mask)
                return out.mtp_loss

            loss, grads = jax.value_and_grad(loss_fn)(gstate)
            return np.asarray(loss), [np.asarray(g) for g in jax.tree_util.tree_leaves(grads)]

    sdpa_loss, sdpa_grads = _run("sdpa")
    vanilla_loss, vanilla_grads = _run("vanilla")
    np.testing.assert_allclose(sdpa_loss, vanilla_loss, rtol=1e-4, atol=1e-4)
    for g_sdpa, g_van in zip(sdpa_grads, vanilla_grads, strict=True):
        np.testing.assert_allclose(g_sdpa, g_van, rtol=1e-4, atol=1e-4)


def test_glm5_next_mtp_head_propagates_packed_mask_info_and_isolates_documents():
    """Glm5NextMTPHead.forward must honor caller mask_info so packed docs match separate runs."""
    cfg = _glm5_next_config(attn_mechanism="sdpa")
    cfg.attn_dtype = jnp.float32
    rng = np.random.default_rng(7)
    h1 = jnp.asarray(rng.standard_normal((1, 4, cfg.hidden_size)), jnp.float32)
    e1 = jnp.asarray(rng.standard_normal((1, 4, cfg.hidden_size)), jnp.float32)
    h2 = jnp.asarray(rng.standard_normal((1, 4, cfg.hidden_size)), jnp.float32)
    e2 = jnp.asarray(rng.standard_normal((1, 4, cfg.hidden_size)), jnp.float32)
    packed_mask = MaskInfo.from_segments(jnp.asarray([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=jnp.int32))

    with cfg.mesh, jax.default_matmul_precision("highest"):
        head = Glm5NextMTPHead(
            cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(3),
            paged_pool=False,
        )
        assert head.config.attn_mechanism == "sdpa"
        out_packed = head(jnp.concatenate([h1, h2], axis=1), jnp.concatenate([e1, e2], axis=1), mask_info=packed_mask)
        out_doc1 = head(h1, e1)
        out_doc2 = head(h2, e2)
        out_unpacked = head(jnp.concatenate([h1, h2], axis=1), jnp.concatenate([e1, e2], axis=1))

    np.testing.assert_allclose(np.asarray(out_packed[:, :4]), np.asarray(out_doc1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out_packed[:, 4:]), np.asarray(out_doc2), rtol=1e-4, atol=1e-4)
    assert not np.allclose(np.asarray(out_packed[:, 4:]), np.asarray(out_unpacked[:, 4:]), atol=1e-4)


def _reference_draft_attention(
    attn: DraftAttention,
    q_in: jax.Array,
    kv_in: jax.Array,
    mask: np.ndarray | None,
    q_pos: jax.Array | None,
    kv_pos: jax.Array | None,
) -> np.ndarray:
    """Independent NumPy fp32 softmax reference matching DraftAttention's math."""
    batch, q_len = q_in.shape[:2]
    kv_len = kv_in.shape[1]
    q = attn.q_norm(attn.q_proj(q_in).reshape(batch, q_len, attn.num_heads, attn.head_dim))
    k = attn.k_norm(attn.k_proj(kv_in).reshape(batch, kv_len, attn.num_kv_heads, attn.head_dim))
    v = attn.v_proj(kv_in).reshape(batch, kv_len, attn.num_kv_heads, attn.head_dim)
    q, k = attn._apply_rotary(q, k, q_pos, kv_pos, None)
    q_np = np.asarray(q, dtype=np.float32)
    k_np = np.repeat(np.asarray(k, dtype=np.float32), attn.num_key_value_groups, axis=2)
    v_np = np.repeat(np.asarray(v, dtype=np.float32), attn.num_key_value_groups, axis=2)
    scores = np.einsum("bqhd,bkhd->bhqk", q_np, k_np) * attn.scaling
    if mask is not None:
        scores = np.where(mask[:, None, :, :], scores, np.finfo(np.float32).min)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    out = np.einsum("bhqk,bkhd->bqhd", probs, v_np).reshape(batch, q_len, -1)
    return np.asarray(attn.o_proj(jnp.asarray(out, dtype=q_in.dtype)), dtype=np.float32)


@pytest.mark.parametrize("attn_mechanism", ["vanilla", "sdpa", "blocksparse", "flash_attn2", "ring"])
def test_draft_attention_matches_reference_cross_2d_and_block_masks(attn_mechanism):
    """DraftAttention routed via FlexibleAttentionModule matches reference across GQA, cross-attn, and masks."""
    cfg = DSparkConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attn_mechanism=attn_mechanism,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    cfg.attn_dtype = jnp.float32
    rng = np.random.default_rng(13)
    q_in = jnp.asarray(rng.standard_normal((2, 6, 32)), jnp.float32)
    kv_in = jnp.asarray(rng.standard_normal((2, 10, 32)), jnp.float32)
    q_pos = jnp.broadcast_to(jnp.arange(4, 10, dtype=jnp.int32)[None, :], (2, 6))
    kv_pos = jnp.broadcast_to(jnp.arange(10, dtype=jnp.int32)[None, :], (2, 10))

    with cfg.mesh, jax.default_matmul_precision("highest"):
        attn = DraftAttention(
            cfg,
            q_input_size=32,
            kv_input_size=32,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
        )
        # Parameter tree stays 100% identical (no extra state from FlexibleAttentionModule).
        _, state = spx.export(attn)
        top_keys = {str(path).split(".")[0] for _c, path, _leaf in state.items()}
        assert top_keys == {"q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"}

        # 1. Unmasked cross-attention (q_len=6, kv_len=10).
        out_none = attn(q_in, kv_in, attention_mask=None, q_position_ids=q_pos, kv_position_ids=kv_pos)
        ref_none = _reference_draft_attention(attn, q_in, kv_in, None, q_pos, kv_pos)
        np.testing.assert_allclose(np.asarray(out_none), ref_none, rtol=1e-4, atol=1e-4)

        # 2. 2-D padding mask builds a lazy MaskInfo (_attention_mask is None) and matches reference.
        mask_2d = jnp.asarray([[1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=jnp.bool_)
        lazy_mi = _draft_mask_info(
            mask_2d,
            mask_info=None,
            batch_size=2,
            q_len=6,
            kv_len=10,
            q_position_ids=q_pos,
            kv_position_ids=kv_pos,
        )
        assert lazy_mi is not None and lazy_mi._attention_mask is None
        out_2d = attn(q_in, kv_in, attention_mask=mask_2d, q_position_ids=q_pos, kv_position_ids=kv_pos)
        ref_2d = _reference_draft_attention(
            attn,
            q_in,
            kv_in,
            np.broadcast_to(np.asarray(mask_2d)[:, None, :], (2, 6, 10)),
            q_pos,
            kv_pos,
        )
        np.testing.assert_allclose(np.asarray(out_2d), ref_2d, rtol=1e-4, atol=1e-4)

        # 3. 3-D DSpark block mask including a dropped all-False block stays finite & matches on kept blocks.
        anchors = jnp.asarray([[1, 2], [1, 0]], dtype=jnp.int32)
        keep = jnp.asarray([[True, True], [True, False]], dtype=jnp.bool_)
        block_mask = create_dspark_attention_mask(
            anchor_positions=anchors, block_keep_mask=keep, seq_len=4, block_size=3
        )
        out_3d = attn(q_in, kv_in, attention_mask=block_mask, q_position_ids=q_pos, kv_position_ids=kv_pos)
        assert bool(jnp.all(jnp.isfinite(out_3d)))
        ref_3d = _reference_draft_attention(attn, q_in, kv_in, np.asarray(block_mask), q_pos, kv_pos)
        np.testing.assert_allclose(np.asarray(out_3d[0]), ref_3d[0], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(out_3d[1, :3]), ref_3d[1, :3], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_kimi_attention_residual_streaming_tuple_matches_stacked_forward_and_backward(dtype):
    """Streaming KimiAttentionResidual on tuple/list matches 4-D stacked & NumPy reference in fwd + bwd."""
    cfg = _kimi_config()
    rng = np.random.default_rng(19)
    n_blocks = 5
    raw = rng.standard_normal((n_blocks, 2, 6, cfg.hidden_size)).astype(np.float32)
    stacked = jnp.asarray(raw, dtype=dtype)
    as_tuple = tuple(stacked[i] for i in range(n_blocks))
    query = np.linspace(-0.3, 0.4, cfg.hidden_size, dtype=np.float32)

    with cfg.mesh, jax.default_matmul_precision("highest"):
        mixer = KimiAttentionResidual(cfg, dtype=dtype, param_dtype=jnp.float32, rngs=spx.Rngs(0))
        mixer.weight.value = jnp.asarray(query, dtype=jnp.float32)

        out_tuple = mixer(as_tuple)
        out_list = mixer(list(as_tuple))
        out_stacked = mixer(stacked)

        # Forward parity across sequence & stacked forms and independent fp32 reference.
        assert out_tuple.dtype == dtype
        np.testing.assert_array_equal(np.asarray(out_tuple), np.asarray(out_list))
        np.testing.assert_array_equal(np.asarray(out_tuple), np.asarray(out_stacked))

        c_f32 = np.asarray(stacked, dtype=np.float32)
        keys = c_f32 / np.sqrt(np.mean(c_f32**2, axis=-1, keepdims=True) + cfg.rms_norm_eps)
        if dtype == jnp.bfloat16:
            keys = np.asarray(jnp.asarray(keys, dtype=jnp.bfloat16), dtype=np.float32)
        logits = np.einsum("d,nbtd->nbt", query, keys)
        weights = np.exp(logits - logits.max(axis=0, keepdims=True))
        weights /= weights.sum(axis=0, keepdims=True)
        expected = np.asarray(jnp.asarray(np.einsum("nbt,nbtd->btd", weights, c_f32), dtype=dtype), dtype=np.float32)
        tol = 1e-2 if dtype == jnp.bfloat16 else 1e-5
        np.testing.assert_allclose(np.asarray(out_tuple, dtype=np.float32), expected, rtol=tol, atol=tol)

        # Backward parity between tuple carry and stacked 4-D input.
        gdef, gstate = spx.export(mixer)

        def loss_tuple(state, xs):
            m = spx.bind(gdef, state)
            return jnp.sum(m(xs).astype(jnp.float32) ** 2)

        def loss_stacked(state, x):
            m = spx.bind(gdef, state)
            return jnp.sum(m(x).astype(jnp.float32) ** 2)

        g_state_t, g_xs_t = jax.grad(loss_tuple, argnums=(0, 1))(gstate, as_tuple)
        g_state_s, g_x_s = jax.grad(loss_stacked, argnums=(0, 1))(gstate, stacked)
        for gt, gs in zip(jax.tree_util.tree_leaves(g_state_t), jax.tree_util.tree_leaves(g_state_s), strict=True):
            np.testing.assert_allclose(np.asarray(gt), np.asarray(gs), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(jnp.stack(g_xs_t, axis=0)), np.asarray(g_x_s), rtol=1e-5, atol=1e-5)


def test_kimi_linear_model_attn_res_tuple_carry_gradients_finite():
    """KimiLinearModel with attn_res_block_size=2 trains cleanly with tuple carry and non-zero mixer grads."""
    cfg = _kimi_config(attn_res_block_size=2)
    ids = jnp.asarray([[1, 5, 9, 13, 2, 6, 10, 14]], dtype=jnp.int32)
    with cfg.mesh:
        model = KimiLinearModel(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
        gdef, gstate = spx.export(model)

        def loss_fn(state):
            out = spx.bind(gdef, state)(input_ids=ids).last_hidden_state
            return jnp.mean(out.astype(jnp.float32) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(gstate)
    assert np.isfinite(float(loss))
    attn_res_grads = [
        np.asarray(leaf)
        for _c, path, leaf in grads.items()
        if "attn_res.weight" in str(path) or "mlp_res.weight" in str(path)
    ]
    assert attn_res_grads
    assert all(np.isfinite(g).all() for g in attn_res_grads)
    assert any(np.any(g != 0) for g in attn_res_grads)


def test_deepseek_v41_cached_prefill_uses_mask_info_positions():
    """DeepSeek-V4.1 cached multi-token prefill must consume mask_info positions when position_ids is None."""
    cfg = _deepseek_v41_config()
    ids = jnp.asarray([[10, 20, 30, 40]], dtype=jnp.int32)
    shifted_pos = jnp.asarray([[12, 13, 14, 15]], dtype=jnp.int32)
    mask_with_pos = MaskInfo(
        _attention_mask=None,
        _q_segment_ids=jnp.zeros((1, 4), dtype=jnp.int32),
        _kv_segment_ids=jnp.zeros((1, 4), dtype=jnp.int32),
        q_positions=shifted_pos,
        kv_positions=shifted_pos,
        padding_only=True,
    )

    with cfg.mesh, jax.default_matmul_precision("highest"):
        model = DeepseekV41ForCausalLM.sequential_init(
            config=cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(5),
        )
        model.eval()
        out_from_mask = model(
            input_ids=ids,
            past_key_values=model.init_cache(batch_size=1, max_length=32),
            mask_info=mask_with_pos,
        ).logits
        out_explicit = model(
            input_ids=ids,
            past_key_values=model.init_cache(batch_size=1, max_length=32),
            position_ids=shifted_pos,
        ).logits
        out_arange = model(
            input_ids=ids,
            past_key_values=model.init_cache(batch_size=1, max_length=32),
        ).logits

    np.testing.assert_allclose(np.asarray(out_from_mask), np.asarray(out_explicit), rtol=1e-5, atol=1e-5)
    assert not np.allclose(np.asarray(out_from_mask), np.asarray(out_arange), atol=1e-4)
