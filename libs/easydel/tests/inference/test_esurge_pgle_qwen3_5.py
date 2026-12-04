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

"""Accelerator tests for PGLE Qwen3.5 cache discovery, HybridCache, and eSurge RaggedPagesCache."""

from __future__ import annotations

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.caching import (
    HybridCache,
    RaggedPagesCacheConfig,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    RecurrentCacheView,
)
from easydel.inference.esurge.core.interface import (
    FullAttentionSpec,
    SlidingWindowSpec,
    create_kv_cache_specs_from_config,
)
from easydel.inference.esurge.runners.slot_contract import resolve_recurrent_slot_contract


def _make_pgle_serving_config(
    *,
    head_dim: int = 32,
    attn_mechanism: str = "vanilla",
    loop_kv_cache_mode: str = "hybrid_sliding_window",
    loop_kv_sliding_window: int = 4,
    loop_kv_overlap: bool = True,
) -> ed.Qwen3_5TextConfig:
    return ed.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=256,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_attention_separate_proj=True,
        attn_output_gate=True,
        mtp_num_hidden_layers=0,
        attn_mechanism=attn_mechanism,
        attn_dtype=jnp.float32,
        kvdtype=jnp.float32,
        scan_layers=False,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        loop_mode="expanded",
        loop_insert_layer=4,
        loop_core_num_layers=4,
        num_loop_iterations=3,
        loop_use_iteration_embedding=True,
        loop_gate_type="channel",
        loop_kv_cache_mode=loop_kv_cache_mode,
        loop_kv_sliding_window=loop_kv_sliding_window,
        loop_kv_overlap=loop_kv_overlap,
        loop_zero_init_residual_proj=True,
    )


def _perturb_pgle_core(model: ed.Qwen3_5ForCausalLM, *, scale: float = 0.08, seed: int = 77) -> ed.Qwen3_5ForCausalLM:
    """Give PGLE core non-zero residual projs & gates so all K=3 passes produce distinct KV streams."""
    gdef, params, other = model.split_module(trainable_selector="parameters")
    flat = dict(params.flatten())
    key = jax.random.PRNGKey(seed)
    residual_suffixes = (
        ("self_attn", "o_proj", "weight"),
        ("linear_attn", "out_proj", "weight"),
        ("mlp", "down_proj", "weight"),
    )
    for path, val in list(flat.items()):
        parts = tuple(path.split("/", 1)[-1].split("."))
        if "loop_core_layers" in parts and any(parts[-len(s) :] == s for s in residual_suffixes):
            key, subkey = jax.random.split(key)
            flat[path] = (jax.random.normal(subkey, val.shape, dtype=jnp.float32) * scale).astype(val.dtype)
        elif "loop_gates" in parts and parts[-1] == "bias":
            flat[path] = jnp.full(val.shape, 0.4, dtype=val.dtype)
        elif "loop_gates" in parts and parts[-1] == "weight":
            key, subkey = jax.random.split(key)
            flat[path] = (jax.random.normal(subkey, val.shape, dtype=jnp.float32) * scale).astype(val.dtype)
        elif parts[-1] == "loop_iter_embeddings":
            key, subkey = jax.random.split(key)
            flat[path] = (jax.random.normal(subkey, val.shape, dtype=jnp.float32) * scale).astype(val.dtype)
    return model.merge_module(gdef, spx.State.from_flat(flat), other)


def test_pgle_cache_discovery_slot_contract_and_esurge_specs():
    """Verify 24-slot PGLE operation discovery, physical recurrent slot contract, and eSurge KV groups."""
    cfg = _make_pgle_serving_config(
        head_dim=128,
        attn_mechanism="ragged_page_attention_v3",
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=4,
    )
    model = ed.Qwen3_5ForCausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(5))

    # 1. OperationCacheMixin discovers all 24 virtual slots across base layers + loop_core_layers
    cache_info = model.get_operations_cache_info()
    assert len(cache_info.layers) == 24
    assert [layer.layer_index for layer in cache_info.layers] == list(range(24))

    # 2. Recurrent slot contract uses PHYSICAL recurrent layer count (9 base + 3 core = 12), not 18 virtual slots
    physical_recurrent = sum(1 for i in range(12 + 4) if not cfg.is_full_attention_layer(i))
    virtual_recurrent = cfg.effective_layer_types.count("linear_attention")
    assert physical_recurrent == 12
    assert virtual_recurrent == 18
    assert resolve_recurrent_slot_contract(model, num_recurrent_layers=physical_recurrent) == "slots"
    assert resolve_recurrent_slot_contract(model, num_recurrent_layers=virtual_recurrent) == "none"

    # 3. eSurge KV specs split Group 0 (FULL + LINEAR) from Group 1 (Pass-2 & Pass-3 SLIDING slots 11, 15)
    specs = create_kv_cache_specs_from_config(
        config=cfg,
        page_size=4,
        num_kv_heads=cfg.num_key_value_heads,
        head_size=cfg.head_dim,
        dtype=jnp.float32,
    )
    assert len(specs) == 2
    full_groups = [g for g in specs if isinstance(g.kv_cache_spec, FullAttentionSpec)]
    sliding_groups = [g for g in specs if isinstance(g.kv_cache_spec, SlidingWindowSpec)]
    assert len(full_groups) == 1 and len(sliding_groups) == 1
    assert sliding_groups[0].kv_cache_spec.sliding_window == 4
    assert sliding_groups[0].layer_names == ["layer.11", "layer.15"]
    assert len(full_groups[0].layer_names) == 22

    # 4. Full-scale 64L + 3x8L = 88-slot PGLE 27B config puts Pass-2/3 full slots (43, 47, 51, 55) in Group 1
    pgle_27b_cfg = ed.Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        full_attention_interval=4,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        loop_mode="expanded",
        loop_insert_layer=32,
        loop_core_num_layers=8,
        num_loop_iterations=3,
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=128,
        loop_kv_overlap=True,
    )
    specs_27b = create_kv_cache_specs_from_config(
        config=pgle_27b_cfg,
        page_size=128,
        num_kv_heads=4,
        head_size=256,
        dtype=jnp.bfloat16,
    )
    assert len(specs_27b) == 2
    s_grp_27b = next(g for g in specs_27b if isinstance(g.kv_cache_spec, SlidingWindowSpec))
    f_grp_27b = next(g for g in specs_27b if isinstance(g.kv_cache_spec, FullAttentionSpec))
    assert s_grp_27b.kv_cache_spec.sliding_window == 128
    assert s_grp_27b.layer_names == ["layer.43", "layer.47", "layer.51", "layer.55"]
    assert len(f_grp_27b.layer_names) == 84


@pytest.mark.parametrize(
    ("kv_mode", "overlap"),
    [
        ("separate", True),
        ("hybrid_sliding_window", False),
        ("hybrid_sliding_window", True),
    ],
)
def test_pgle_hybrid_cache_prefill_decode_parity_after_perturbation(kv_mode: str, overlap: bool):
    """24-slot PGLE HybridCache prefill + autoregressive decode matches cacheless forward."""
    window = 4
    max_length = 32
    tokens = jnp.asarray([[3, 14, 27, 8, 55, 19, 42, 6, 71, 22]], dtype=jnp.int32)
    cfg = _make_pgle_serving_config(
        head_dim=32,
        attn_mechanism="vanilla",
        loop_kv_cache_mode=kv_mode,
        loop_kv_sliding_window=window,
        loop_kv_overlap=overlap,
    )
    model = _perturb_pgle_core(
        ed.Qwen3_5ForCausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(11)),
        scale=0.08,
        seed=101,
    )
    cache = model.init_cache(batch_size=1, max_length=max_length)
    assert isinstance(cache, HybridCache)
    assert len(cache.views) == 24

    # Verify sliding-window sizing for Pass-2 (slot 11) and Pass-3 (slot 15) vs full slots (3, 7, 19, 23)
    for slot in (3, 7, 19, 23):
        assert cache.views[slot].key.shape[1] == max_length
    expected_pass23_len = window if kv_mode == "hybrid_sliding_window" else max_length
    for slot in (11, 15):
        assert cache.views[slot].key.shape[1] == expected_pass23_len

    with jax.default_matmul_precision("highest"):
        full_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(model, tokens))

        # Prefill 6 tokens (> window=4 so sliding ring-buffer wraps!)
        prefill_out = spx.jit(lambda m, ids, c: m(input_ids=ids, past_key_values=c))(model, tokens[:, :6], cache)
        cache = prefill_out.past_key_values
        np.testing.assert_allclose(
            np.asarray(prefill_out.logits),
            full_logits[:, :6],
            rtol=1e-3,
            atol=2e-3,
            err_msg=f"PGLE HybridCache prefill mismatch (kv_mode={kv_mode}, overlap={overlap})",
        )

        # Decode remaining 4 tokens one-by-one
        step_fn = spx.jit(lambda m, ids, pos, c: m(input_ids=ids, position_ids=pos, past_key_values=c))
        for pos in range(6, int(tokens.shape[1])):
            step_out = step_fn(
                model,
                tokens[:, pos : pos + 1],
                jnp.asarray([[pos]], dtype=jnp.int32),
                cache,
            )
            cache = step_out.past_key_values
            np.testing.assert_allclose(
                np.asarray(step_out.logits[:, 0]),
                full_logits[:, pos],
                rtol=1e-2,
                atol=1e-2,
                err_msg=f"PGLE HybridCache decode mismatch at pos={pos} (kv_mode={kv_mode}, overlap={overlap})",
            )


@pytest.mark.parametrize("overlap", [False, True])
def test_pgle_ragged_pages_esurge_prefill_decode_parity_with_sliding_eviction(overlap: bool):
    """End-to-end PGLE Qwen3.5 K=3 with RaggedPagesCacheView + RecurrentCacheView matches cacheless forward."""
    window = 4
    page_size = 4
    tokens = jnp.asarray([[3, 14, 27, 8, 55, 19, 42, 6, 71, 22]], dtype=jnp.int32)
    total_len = int(tokens.shape[1])

    ref_cfg = _make_pgle_serving_config(
        head_dim=128,
        attn_mechanism="vanilla",
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=window,
        loop_kv_overlap=overlap,
    )
    paged_cfg = _make_pgle_serving_config(
        head_dim=128,
        attn_mechanism="ragged_page_attention_v3",
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=window,
        loop_kv_overlap=overlap,
    )

    ref_model = _perturb_pgle_core(
        ed.Qwen3_5ForCausalLM(ref_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(29)),
        scale=0.08,
        seed=202,
    )
    paged_model = ed.Qwen3_5ForCausalLM(paged_cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(29))
    _, ref_params, _ = ref_model.split_module(trainable_selector="parameters")
    p_gdef, p_params, p_other = paged_model.split_module(trainable_selector="parameters")
    paged_model = paged_model.merge_module(p_gdef, p_params.overlay(ref_params), p_other)

    ragged_cfg = RaggedPagesCacheConfig(
        num_hidden_layers=paged_cfg.num_cache_layers,
        max_model_length=32,
        num_kv_heads=paged_cfg.num_key_value_heads,
        logical_num_kv_heads=paged_cfg.num_key_value_heads,
        k_headdim=paged_cfg.head_dim,
        v_headdim=paged_cfg.head_dim,
        page_size=page_size,
        num_pages=8,
        max_num_pages_per_req=8,
        version="v3",
        _kvdtype_str="fp32",
    )
    cache = paged_model.init_operations_cache(
        batch_size=1,
        max_length=32,
        page_size=page_size,
        dtype=jnp.float32,
        ragged_config=ragged_cfg,
    )
    assert isinstance(cache, HybridCache)
    assert len(cache.views) == 24
    full_slots = {3, 7, 11, 15, 19, 23}
    for slot in range(24):
        if slot in full_slots:
            assert isinstance(cache.views[slot], RaggedPagesCacheView), f"Slot {slot} should be RaggedPagesCacheView"
        else:
            assert isinstance(cache.views[slot], RecurrentCacheView), f"Slot {slot} should be RecurrentCacheView"

    # Group 0 owns all FULL + LINEAR slots; Group 1 owns Pass-2 (11) & Pass-3 (15) SLIDING slots.
    layer_to_group = tuple(1 if idx in (11, 15) else 0 for idx in range(24))

    with jax.default_matmul_precision("highest"):
        ref_logits = np.asarray(spx.jit(lambda m, ids: m(input_ids=ids).logits)(ref_model, tokens))

        # Prefill 6 tokens (> window=4) + decode 4 tokens one-by-one with Group-1 page eviction at pos >= 8
        steps = [(0, 6), (6, 7), (7, 8), (8, 9), (9, total_len)]
        for s_start, s_end in steps:
            q_len = s_end - s_start
            g_bt = jnp.asarray([[1, 2, 3, 0]], dtype=jnp.int32)
            if s_start >= 8:
                l_len = s_end - page_size
                l_bt = jnp.asarray([[5, 6, 0, 0]], dtype=jnp.int32)
            else:
                l_len = s_end
                l_bt = jnp.asarray([[4, 5, 6, 0]], dtype=jnp.int32)

            qsl = jnp.asarray([0, q_len], dtype=jnp.int32)
            dist = jnp.asarray([1, 1, 1] if q_len == 1 else [0, 0, 1], dtype=jnp.int32)
            pos_1d = jnp.arange(s_start, s_end, dtype=jnp.int32)

            g_meta = RaggedPagesMetadata(
                pages_tables=g_bt,
                context_lens=jnp.asarray([s_end], dtype=jnp.int32),
                query_start_loc=qsl,
                position_ids=pos_1d,
                num_seqs=jnp.asarray([1], dtype=jnp.int32),
                request_distribution=dist,
                page_size=page_size,
                version="v3",
            )
            l_meta = RaggedPagesMetadata(
                pages_tables=l_bt,
                context_lens=jnp.asarray([l_len], dtype=jnp.int32),
                query_start_loc=qsl,
                position_ids=pos_1d,
                num_seqs=jnp.asarray([1], dtype=jnp.int32),
                request_distribution=dist,
                page_size=page_size,
                version="v3",
            )
            grouped_meta = g_meta.replace(cache_groups=(g_meta, l_meta), layer_to_cache_group=layer_to_group)

            out = spx.jit(
                lambda m, ids, pos, c, cm: m(
                    input_ids=ids,
                    position_ids=pos,
                    past_key_values=c,
                    cache_metadata=cm,
                )
            )(paged_model, tokens[:, s_start:s_end], pos_1d[None, :], cache, grouped_meta)
            cache = out.past_key_values
            np.testing.assert_allclose(
                np.asarray(out.logits, dtype=np.float32),
                ref_logits[:, s_start:s_end],
                rtol=1e-2,
                atol=1e-2,
                err_msg=f"PGLE paged Qwen3.5 logits mismatch at step [{s_start}:{s_end}) (overlap={overlap})",
            )
