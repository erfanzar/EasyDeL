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

"""Accelerator parity tests for Slice E eSurge P0 fixes (MiniMax & RoBERTa)."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from easydel.caching import (
    HybridCache,
    RaggedPagesCacheConfig,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    RecurrentCacheConfig,
    RecurrentCacheView,
    UnifiedAttentionCacheView,
)
from easydel.inference.esurge.runners.slot_contract import resolve_recurrent_slot_contract
from easydel.modules.minimax.minimax_configuration import MiniMaxConfig
from easydel.modules.minimax.modeling_minimax import MiniMaxForCausalLM, MiniMaxLightningAttention
from easydel.modules.roberta.modeling_roberta import RobertaForCausalLM
from easydel.modules.roberta.roberta_configuration import RobertaConfig
from spectrax import common_types


def _minimax_config(*, attn_mechanism: str = "vanilla") -> MiniMaxConfig:
    return MiniMaxConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        num_local_experts=2,
        num_experts_per_tok=1,
        block_size=4,
        layer_types=["full_attention", "linear_attention"],
        attn_mechanism=attn_mechanism,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )


def _init_recurrent_view(config: MiniMaxConfig, num_slots: int) -> RecurrentCacheView:
    rec_cfg = RecurrentCacheConfig.create(
        num_hidden_layers=config.num_hidden_layers,
        partition_axis=config.partition_axis,
        batch_size=num_slots,
        conv_dim=1,
        conv_kernel_size=1,
        recurrent_state_shape=(config.num_attention_heads, config.head_dim, config.head_dim),
    )
    return RecurrentCacheView.init(rec_cfg, layer_index=1, dtype=jnp.float32)


def test_minimax_lightning_attention_packed_prefill_decode_and_mixed_parity():
    cfg = _minimax_config()
    attn = MiniMaxLightningAttention(
        cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(0),
        layer_idx=1,
    )

    k1, k2 = jax.random.split(jax.random.PRNGKey(42))
    # Request A: 8 tokens total; Request B: 6 tokens total.
    seq_a = jax.random.normal(k1, (1, 8, cfg.hidden_size), dtype=jnp.float32)
    seq_b = jax.random.normal(k2, (1, 6, cfg.hidden_size), dtype=jnp.float32)

    # Dense ground truth for A and B independently.
    dense_a, dense_a_cache = attn(
        seq_a, attention_mask=None, mode=common_types.MODE_TRAIN, cache_view=_init_recurrent_view(cfg, 1)
    )
    dense_b, dense_b_cache = attn(
        seq_b, attention_mask=None, mode=common_types.MODE_TRAIN, cache_view=_init_recurrent_view(cfg, 1)
    )

    # Pool of 4 slots: A -> slot 3, B -> slot 1; sentinels in slots 0 and 2.
    pool_view = _init_recurrent_view(cfg, num_slots=4)
    sentinel_0 = jnp.full((cfg.num_attention_heads, cfg.head_dim, cfg.head_dim), 7.5, dtype=jnp.float32)
    sentinel_2 = jnp.full((cfg.num_attention_heads, cfg.head_dim, cfg.head_dim), -3.25, dtype=jnp.float32)
    pool_state = pool_view.recurrent_state.at[0].set(sentinel_0).at[2].set(sentinel_2)
    pool_view = pool_view.update_recurrent_state(pool_state)

    # Step 1: packed chunk-1 prefill (A[:5], B[:4]) + 3 padding tokens (T=12).
    pad3 = jnp.zeros((1, 3, cfg.hidden_size), dtype=jnp.float32)
    step1_in = jnp.concatenate([seq_a[:, :5], seq_b[:, :4], pad3], axis=1)
    step1_meta = SimpleNamespace(
        query_start_loc=jnp.array([0, 5, 9, 9], dtype=jnp.int32),
        num_seqs=jnp.array([2], dtype=jnp.int32),
        context_lens=jnp.array([5, 4, 0], dtype=jnp.int32),
        recurrent_state_indices=jnp.array([3, 1, 0], dtype=jnp.int32),
    )
    out1, pool_view = attn(
        step1_in,
        attention_mask=None,
        mode=common_types.MODE_TRAIN,
        cache_view=pool_view,
        cache_metadata=step1_meta,
    )
    np.testing.assert_allclose(np.asarray(out1[:, :5]), np.asarray(dense_a[:, :5]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out1[:, 5:9]), np.asarray(dense_b[:, :4]), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.asarray(out1[:, 9:]), 0.0)
    np.testing.assert_array_equal(np.asarray(pool_view.recurrent_state[0]), np.asarray(sentinel_0))
    np.testing.assert_array_equal(np.asarray(pool_view.recurrent_state[2]), np.asarray(sentinel_2))

    # Step 2: mixed chunked prefill (A[5:7], len=2) + single-token decode (B[4:5], len=1) + 1 pad token.
    pad1 = jnp.zeros((1, 1, cfg.hidden_size), dtype=jnp.float32)
    step2_in = jnp.concatenate([seq_a[:, 5:7], seq_b[:, 4:5], pad1], axis=1)
    step2_meta = SimpleNamespace(
        query_start_loc=jnp.array([0, 2, 3, 3], dtype=jnp.int32),
        num_seqs=jnp.array([2], dtype=jnp.int32),
        context_lens=jnp.array([7, 5, 0], dtype=jnp.int32),
        recurrent_state_indices=jnp.array([3, 1, 2], dtype=jnp.int32),
    )
    out2, pool_view = attn(
        step2_in,
        attention_mask=None,
        mode=common_types.MODE_TRAIN,
        cache_view=pool_view,
        cache_metadata=step2_meta,
    )
    np.testing.assert_allclose(np.asarray(out2[:, :2]), np.asarray(dense_a[:, 5:7]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out2[:, 2:3]), np.asarray(dense_b[:, 4:5]), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.asarray(out2[:, 3:]), 0.0)
    np.testing.assert_array_equal(np.asarray(pool_view.recurrent_state[0]), np.asarray(sentinel_0))
    np.testing.assert_array_equal(np.asarray(pool_view.recurrent_state[2]), np.asarray(sentinel_2))

    # Step 3: pure single-token decode with SWAPPED row order [B, A] -> slots [1, 3].
    step3_in = jnp.concatenate([seq_b[:, 5:6], seq_a[:, 7:8], pad1], axis=1)
    step3_meta = SimpleNamespace(
        query_start_loc=jnp.array([0, 1, 2, 2], dtype=jnp.int32),
        num_seqs=jnp.array([2], dtype=jnp.int32),
        context_lens=jnp.array([6, 8, 0], dtype=jnp.int32),
        recurrent_state_indices=jnp.array([1, 3, 0], dtype=jnp.int32),
    )
    out3, pool_view = attn(
        step3_in,
        attention_mask=None,
        mode=common_types.MODE_TRAIN,
        cache_view=pool_view,
        cache_metadata=step3_meta,
    )
    np.testing.assert_allclose(np.asarray(out3[:, 0:1]), np.asarray(dense_b[:, 5:6]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out3[:, 1:2]), np.asarray(dense_a[:, 7:8]), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.asarray(out3[:, 2:]), 0.0)
    np.testing.assert_allclose(
        np.asarray(pool_view.recurrent_state[3]),
        np.asarray(dense_a_cache.recurrent_state[0]),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(pool_view.recurrent_state[1]),
        np.asarray(dense_b_cache.recurrent_state[0]),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_array_equal(np.asarray(pool_view.recurrent_state[0]), np.asarray(sentinel_0))
    np.testing.assert_array_equal(np.asarray(pool_view.recurrent_state[2]), np.asarray(sentinel_2))


def test_minimax_lightning_attention_rank_major_dp_packed_parity():
    cfg = _minimax_config()
    attn = MiniMaxLightningAttention(
        cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(1),
        layer_idx=1,
    )

    k1, k2 = jax.random.split(jax.random.PRNGKey(7))
    x0 = jax.random.normal(k1, (1, 5, cfg.hidden_size), dtype=jnp.float32)
    x1 = jax.random.normal(k2, (1, 5, cfg.hidden_size), dtype=jnp.float32)

    ref0, ref0_cache = attn(
        x0[:, :4], attention_mask=None, mode=common_types.MODE_TRAIN, cache_view=_init_recurrent_view(cfg, 1)
    )
    ref1, ref1_cache = attn(
        x1[:, :3], attention_mask=None, mode=common_types.MODE_TRAIN, cache_view=_init_recurrent_view(cfg, 1)
    )

    dp_view = _init_recurrent_view(cfg, num_slots=4)  # 2 ranks * 2 rows_per_rank
    dp_in = jnp.concatenate([x0, x1], axis=0)  # (dp=2, T=5, H)
    dp_meta = SimpleNamespace(
        query_start_loc=jnp.array([[0, 4, 4], [0, 3, 3]], dtype=jnp.int32),
        request_distribution=jnp.array([[0, 1, 1], [0, 1, 1]], dtype=jnp.int32),
        context_lens=jnp.array([4, 0, 3, 0], dtype=jnp.int32),
        recurrent_state_indices=jnp.array([[1, 0], [0, 1]], dtype=jnp.int32),
    )
    dp_out, dp_view = attn(
        dp_in, attention_mask=None, mode=common_types.MODE_TRAIN, cache_view=dp_view, cache_metadata=dp_meta
    )
    np.testing.assert_allclose(np.asarray(dp_out[0, :4]), np.asarray(ref0[0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dp_out[1, :3]), np.asarray(ref1[0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.asarray(dp_out[0, 4:]), 0.0)
    np.testing.assert_array_equal(np.asarray(dp_out[1, 3:]), 0.0)
    np.testing.assert_allclose(
        np.asarray(dp_view.recurrent_state[1]), np.asarray(ref0_cache.recurrent_state[0]), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(dp_view.recurrent_state[2]), np.asarray(ref1_cache.recurrent_state[0]), rtol=1e-4, atol=1e-4
    )

    # Bucketed rank-major DP: slots_per_rank (4) > rows_per_rank (2), active slots >= rows_per_rank.
    bucket_view = _init_recurrent_view(cfg, num_slots=8)  # 2 ranks * 4 slots_per_rank
    sentinel_r0 = jnp.full((cfg.num_attention_heads, cfg.head_dim, cfg.head_dim), 4.5, dtype=jnp.float32)
    sentinel_r1 = jnp.full((cfg.num_attention_heads, cfg.head_dim, cfg.head_dim), -6.25, dtype=jnp.float32)
    bucket_state = bucket_view.recurrent_state.at[1].set(sentinel_r0).at[5].set(sentinel_r1)
    bucket_view = bucket_view.update_recurrent_state(bucket_state)
    bucket_meta = SimpleNamespace(
        query_start_loc=jnp.array([[0, 4, 4], [0, 3, 3]], dtype=jnp.int32),
        request_distribution=jnp.array([[0, 1, 1], [0, 1, 1]], dtype=jnp.int32),
        context_lens=jnp.array([[4, 0], [3, 0]], dtype=jnp.int32),
        # Rank 0 writes local slot 3 (global 3); Rank 1 writes local slot 2 (global 4 + 2 = 6).
        recurrent_state_indices=jnp.array([[3, 0], [2, 0]], dtype=jnp.int32),
    )
    bucket_out, bucket_view = attn(
        dp_in, attention_mask=None, mode=common_types.MODE_TRAIN, cache_view=bucket_view, cache_metadata=bucket_meta
    )
    np.testing.assert_allclose(np.asarray(bucket_out[0, :4]), np.asarray(ref0[0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(bucket_out[1, :3]), np.asarray(ref1[0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(bucket_view.recurrent_state[3]), np.asarray(ref0_cache.recurrent_state[0]), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(bucket_view.recurrent_state[6]), np.asarray(ref1_cache.recurrent_state[0]), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_array_equal(np.asarray(bucket_view.recurrent_state[1]), np.asarray(sentinel_r0))
    np.testing.assert_array_equal(np.asarray(bucket_view.recurrent_state[5]), np.asarray(sentinel_r1))


def test_minimax_causal_lm_operations_cache_views_and_esurge_forward_parity():
    cfg_rpa = _minimax_config(attn_mechanism="ragged_page_attention_v3")
    model_rpa = MiniMaxForCausalLM(cfg_rpa, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(3))
    assert model_rpa.get_operations_cache_view() == {0: RaggedPagesCacheView, 1: RecurrentCacheView}
    assert resolve_recurrent_slot_contract(model_rpa, num_recurrent_layers=1) == "slots"

    cfg_ua = _minimax_config(attn_mechanism="unified_attention")
    model_ua = MiniMaxForCausalLM(cfg_ua, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(3))
    assert model_ua.get_operations_cache_view() == {0: UnifiedAttentionCacheView, 1: RecurrentCacheView}

    # Dense vanilla reference with identical weights via GraphDef swap.
    _, state = spx.export(model_rpa)
    model_dense = spx.bind(model_rpa.new_graphdef(attn_mechanism="vanilla", recursive_update=True), state)

    ids = jnp.array([[3, 7, 11, 15, 19, 23]], dtype=jnp.int32)
    dense_out = model_dense(input_ids=ids, apply_lm_head=False)

    # eSurge paged prefill (4 tokens) + decode (1 token).
    page_cfg = RaggedPagesCacheConfig.create(
        mesh=cfg_rpa.mesh,
        runtime_sharding_resolver=cfg_rpa.runtime_sharding_resolver,
        kvdtype=jnp.float32,
        num_hidden_layers=1,
        num_kv_heads=cfg_rpa.num_key_value_heads,
        max_model_length=32,
        kv_head_dim_size=cfg_rpa.head_dim,
        k_headdim=cfg_rpa.head_dim,
        v_headdim=cfg_rpa.head_dim,
        page_size=16,
        max_cache_tokens=64,
        version="v3",
    )
    kv_view = RaggedPagesCacheView.init(
        page_cfg,
        layer_index=0,
        mesh=cfg_rpa.mesh,
        runtime_sharding_resolver=cfg_rpa.runtime_sharding_resolver,
    )
    rec_view = _init_recurrent_view(cfg_rpa, num_slots=2)
    hybrid = HybridCache(views=[kv_view, rec_view])

    meta_prefill = RaggedPagesMetadata(
        pages_tables=jnp.array([[1, 0], [0, 0]], dtype=jnp.int32),
        context_lens=jnp.array([4, 0], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 4, 4], dtype=jnp.int32),
        num_seqs=jnp.array([1], dtype=jnp.int32),
        request_distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        recurrent_state_indices=jnp.array([1, 0], dtype=jnp.int32),
        page_size=16,
        version="v3",
    )
    out_p = model_rpa(
        input_ids=ids[:, :4],
        position_ids=jnp.arange(4, dtype=jnp.int32)[None, :],
        past_key_values=hybrid,
        cache_metadata=meta_prefill,
        apply_lm_head=False,
    )
    np.testing.assert_allclose(
        np.asarray(out_p.last_hidden_state),
        np.asarray(dense_out.last_hidden_state[:, :4]),
        rtol=1e-3,
        atol=1e-3,
    )

    meta_decode = RaggedPagesMetadata(
        pages_tables=jnp.array([[1, 0], [0, 0]], dtype=jnp.int32),
        context_lens=jnp.array([5, 0], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 1, 1], dtype=jnp.int32),
        num_seqs=jnp.array([1], dtype=jnp.int32),
        request_distribution=jnp.array([1, 1, 1], dtype=jnp.int32),
        recurrent_state_indices=jnp.array([1, 0], dtype=jnp.int32),
        page_size=16,
        version="v3",
    )
    out_d = model_rpa(
        input_ids=ids[:, 4:5],
        position_ids=jnp.array([[4]], dtype=jnp.int32),
        past_key_values=out_p.past_key_values,
        cache_metadata=meta_decode,
        apply_lm_head=False,
    )
    np.testing.assert_allclose(
        np.asarray(out_d.last_hidden_state),
        np.asarray(dense_out.last_hidden_state[:, 4:5]),
        rtol=1e-3,
        atol=1e-3,
    )


def test_roberta_causal_lm_esurge_ragged_pages_parity():
    cfg = RobertaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=40,
        is_decoder=True,
        attn_mechanism="ragged_page_attention_v3",
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    model_rpa = RobertaForCausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
    model_rpa.eval()
    _, state = spx.export(model_rpa)
    model_dense = spx.bind(model_rpa.new_graphdef(attn_mechanism="vanilla", recursive_update=True), state)
    model_dense.eval()

    ids = jnp.array([[3, 4, 5, 6, 7]], dtype=jnp.int32)
    pos = jnp.array([[2, 3, 4, 5, 6]], dtype=jnp.int32)
    dense_out = model_dense(input_ids=ids, position_ids=pos, apply_lm_head=False)

    page_cfg = RaggedPagesCacheConfig.create(
        mesh=cfg.mesh,
        runtime_sharding_resolver=cfg.runtime_sharding_resolver,
        kvdtype=jnp.float32,
        num_hidden_layers=2,
        num_kv_heads=cfg.num_attention_heads,
        max_model_length=32,
        kv_head_dim_size=cfg.hidden_size // cfg.num_attention_heads,
        k_headdim=cfg.hidden_size // cfg.num_attention_heads,
        v_headdim=cfg.hidden_size // cfg.num_attention_heads,
        page_size=16,
        max_cache_tokens=64,
        version="v3",
    )
    cache = HybridCache(
        views=[
            RaggedPagesCacheView.init(
                page_cfg,
                layer_index=i,
                mesh=cfg.mesh,
                runtime_sharding_resolver=cfg.runtime_sharding_resolver,
            )
            for i in range(2)
        ]
    )

    meta_p = RaggedPagesMetadata(
        pages_tables=jnp.array([[1, 0]], dtype=jnp.int32),
        context_lens=jnp.array([4], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 4], dtype=jnp.int32),
        num_seqs=jnp.array([1], dtype=jnp.int32),
        request_distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        page_size=16,
        version="v3",
    )
    out_p = model_rpa(
        input_ids=ids[:, :4],
        position_ids=pos[:, :4],
        past_key_values=cache,
        cache_metadata=meta_p,
        apply_lm_head=False,
    )
    np.testing.assert_allclose(
        np.asarray(out_p.last_hidden_state),
        np.asarray(dense_out.last_hidden_state[:, :4]),
        rtol=1e-3,
        atol=1e-3,
    )

    meta_d = RaggedPagesMetadata(
        pages_tables=jnp.array([[1, 0]], dtype=jnp.int32),
        context_lens=jnp.array([5], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 1], dtype=jnp.int32),
        num_seqs=jnp.array([1], dtype=jnp.int32),
        request_distribution=jnp.array([1, 1, 1], dtype=jnp.int32),
        page_size=16,
        version="v3",
    )
    out_d = model_rpa(
        input_ids=ids[:, 4:5],
        position_ids=pos[:, 4:5],
        past_key_values=out_p.past_key_values,
        cache_metadata=meta_d,
        apply_lm_head=False,
    )
    np.testing.assert_allclose(
        np.asarray(out_d.last_hidden_state),
        np.asarray(dense_out.last_hidden_state[:, 4:5]),
        rtol=1e-3,
        atol=1e-3,
    )
