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

"""Tests for hybrid recurrent/KDA HBM reservation and sharded zero allocation (issue #310)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from easydel.caching import (
    KDACacheConfig,
    KDACacheView,
    PagedQSACacheView,
    RaggedPagesMetadata,
    RecurrentCacheConfig,
    RecurrentCacheView,
)
from easydel.caching.ragged_page.cache import per_device_hbm_budget_bytes
from easydel.modules.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from jax.sharding import Mesh, NamedSharding
from spectrax import common_types


def _make_tp_mesh() -> Mesh:
    devices = jax.devices()
    return Mesh(np.array(devices).reshape((1, 1, 1, 1, len(devices), 1)), ("pp", "dp", "fsdp", "ep", "tp", "sp"))


def test_per_device_hbm_budget_respects_reserved_bytes(monkeypatch):
    """Reserved fixed-state bytes must reduce the paged KV budget before utilization scaling."""

    class _FakeDevice:
        def memory_stats(self):
            return {
                "bytes_limit": 10 * (1024**3),
                "bytes_in_use": 4 * (1024**3),
                "bytes_reserved": 4 * (1024**3),
                "largest_free_block_bytes": 6 * (1024**3),
            }

    monkeypatch.setattr(jax, "local_devices", lambda: [_FakeDevice()])
    safety = 256 << 20
    unreserved = per_device_hbm_budget_bytes(util=0.9, mode="free", safety_margin=safety, reserved_bytes=0)
    reserved = per_device_hbm_budget_bytes(util=0.9, mode="free", safety_margin=safety, reserved_bytes=2 * (1024**3))

    assert unreserved == int(6 * (1024**3) * 0.9) - safety
    assert reserved == int(4 * (1024**3) * 0.9) - safety
    assert reserved < unreserved

    exhausted = per_device_hbm_budget_bytes(util=0.9, mode="free", safety_margin=safety, reserved_bytes=8 * (1024**3))
    assert exhausted == 0


def test_recurrent_and_kda_bytes_per_device_and_sharded_alloc():
    """Recurrent and KDA cache configs account for mesh sharding and allocate directly sharded."""
    mesh = _make_tp_mesh()
    tp_size = int(mesh.shape["tp"])
    paxis = spx.PartitionAxis()

    rec_cfg = RecurrentCacheConfig.create(
        num_hidden_layers=4,
        partition_axis=paxis,
        batch_size=8,
        conv_dim=128 * tp_size,
        conv_kernel_size=4,
        recurrent_state_shape=(4 * tp_size, 32, 32),
    )
    expected_conv = (8 * 128 * tp_size * 4 * 2) // tp_size
    expected_rec = (8 * 4 * tp_size * 32 * 32 * 2) // tp_size
    expected_pos = 8 * 4
    assert rec_cfg.bytes_per_device(dtype=jnp.bfloat16, mesh=mesh) == expected_conv + expected_rec + expected_pos

    kda_cfg = KDACacheConfig.create(
        num_hidden_layers=4,
        partition_axis=paxis,
        batch_size=8,
        key_dim=64 * tp_size,
        value_dim=64 * tp_size,
        d_conv=4,
        recurrent_state_shape=(4 * tp_size, 32, 32),
    )
    expected_kda = 3 * ((8 * 64 * tp_size * 4 * 2) // tp_size) + expected_rec + expected_pos
    assert kda_cfg.bytes_per_device(dtype=jnp.bfloat16, mesh=mesh) == expected_kda

    with mesh:
        rec_view = RecurrentCacheView.init(rec_cfg, layer_index=0, dtype=jnp.bfloat16)
        kda_view = KDACacheView.init(kda_cfg, layer_index=0, dtype=jnp.bfloat16)

    assert isinstance(rec_view.recurrent_state.sharding, NamedSharding)
    assert rec_view.recurrent_state.sharding.mesh == mesh
    if tp_size > 1:
        assert rec_view.recurrent_state.sharding.spec[1] == paxis.head_axis
        assert kda_view.recurrent_state.sharding.spec[1] == paxis.head_axis
        assert kda_view.q_conv_state.sharding.spec[1] == paxis.head_axis


def test_qwen4_moe_reserves_recurrent_hbm_and_handles_paged_qsa_block_rope():
    """Hybrid GDN + paged-QSA model reserves recurrent HBM and runs T>1 paged QSA block RoPE."""
    tp_size = len(jax.devices())
    num_heads = max(4, tp_size * 2)
    num_kv_heads = max(2, tp_size)
    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=4,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=64,
        linear_num_key_heads=num_kv_heads,
        linear_num_value_heads=num_heads,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        full_attention_interval=4,
        max_position_embeddings=512,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=32,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_interleaved": True,
            "mrope_section": [6, 5, 5],
        },
        attn_mechanism="ragged_page_attention_v3",
        sharding_axis_dims=(1, 1, 1, 1, -1, 1),
    )

    with cfg.mesh:
        model = Qwen4MoeForCausalLM(
            config=cfg,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            rngs=spx.Rngs(0),
        )
        reserved = model.estimate_non_paged_cache_bytes_per_device(batch_size=16, serving=True)
        assert reserved > 0

        unreserved_cfg = model.create_ragged_page_cache_config(
            max_length=512,
            page_size=128,
            hbm_utilization=0.2,
            reserved_bytes_per_device=0,
        )
        reserved_cfg = model.create_ragged_page_cache_config(
            max_length=512,
            page_size=128,
            hbm_utilization=0.2,
            reserved_bytes_per_device=reserved,
        )
        assert reserved_cfg.num_pages <= unreserved_cfg.num_pages

        # Init operations cache end-to-end with automatic recurrent reservation & sharded alloc
        cache = model.init_operations_cache(
            batch_size=8,
            max_length=512,
            page_size=128,
            hbm_utilization=0.1,
        )
        assert len(cache.views) == 4
        assert isinstance(cache.views[0], RecurrentCacheView)
        assert isinstance(cache.views[3], PagedQSACacheView)
        assert isinstance(cache.views[3].kv_pages, jax.Array)

        # Verify issue #310 paged QSA block RoPE path works with T = 8 > 1
        max_pages = cache.views[3].metadata.max_num_pages_per_req
        pages_tables = np.zeros((8, max_pages), dtype=np.int32)
        pages_tables[0, 0] = 1
        meta = RaggedPagesMetadata(
            pages_tables=jnp.asarray(pages_tables),
            context_lens=jnp.array([8, 0, 0, 0, 0, 0, 0, 0], dtype=jnp.int32),
            query_start_loc=jnp.array([0, 8, 8, 8, 8, 8, 8, 8, 8], dtype=jnp.int32),
            num_seqs=jnp.array([1], dtype=jnp.int32),
            request_distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
            version="v3",
            page_size=128,
        )
        out = model(
            input_ids=jnp.arange(1, 9, dtype=jnp.int32)[None, :],
            position_ids=jnp.arange(8, dtype=jnp.int32)[None, :],
            past_key_values=cache,
            cache_metadata=meta,
            mode=common_types.MODE_PREFILL,
        )
        assert out.logits.shape == (1, 8, 256)
        assert bool(jnp.all(jnp.isfinite(out.logits)))
