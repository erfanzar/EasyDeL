"""Host-only regression tests for QSA paged cache sidecar HBM budgeting."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import pytest
from easydel.caching.qsa.cache import PagedQSACacheView
from easydel.caching.ragged_page.cache import RaggedPagesCacheConfig, RaggedPagesCacheView

pytestmark = pytest.mark.cpu_ok


def test_qsa_sidecar_page_bytes_matches_allocated_buffers_on_tpu_and_non_tpu():
    cfg = SimpleNamespace(indexer_head_dim=128, indexer_compress_ratio=4)

    # Plain ragged-page view has no replicated sidecar overhead.
    assert RaggedPagesCacheView.extra_replicated_page_bytes_per_layer(cfg, page_size=128, kvdtype=jnp.bfloat16) == 0

    # Non-TPU logical sizes:
    # - indexer_key_pages: (128, 128) bf16 -> 32,768 B
    # - mrope_position_pages: (128, 3) int32 -> 1,536 B
    # - indexer_block_pages: (32, 128) fp32 -> 16,384 B
    non_tpu = PagedQSACacheView.extra_replicated_page_bytes_per_layer(
        cfg, page_size=128, kvdtype=jnp.bfloat16, is_tpu=False
    )
    assert non_tpu == 32_768 + 1_536 + 16_384

    # TPU pads minor 2D dims to (8, 128) tiles -> mrope_position_pages (128, 3) expands to (128, 128) int32 = 65,536 B.
    tpu = PagedQSACacheView.extra_replicated_page_bytes_per_layer(cfg, page_size=128, kvdtype=jnp.bfloat16, is_tpu=True)
    assert tpu == 32_768 + 65_536 + 16_384


def test_ragged_pages_cache_config_budgets_replicated_qsa_sidecars_across_tp(monkeypatch):
    # Mirror the Qwen4-35B-A3B v6e-8 TPU geometry: 10 QSA layers, tp=8,
    # logical_num_kv_heads=2 (padded to 8 for v3 TP sharding), head_dim=256,
    # page_size=128, per-device budget=11,638,863,283 B.
    per_device_budget = 11_638_863_283
    tp_shards = 8

    fake_mesh = SimpleNamespace(shape={"dp": 1, "fsdp": 1, "ep": 1, "tp": tp_shards, "sp": 1})

    resolver = SimpleNamespace(
        paxis=SimpleNamespace(kv_head_axis="tp", batch_axis="dp"),
    )

    monkeypatch.setattr(
        "easydel.caching.ragged_page.cache.resolve_attention_data_parallel_axis",
        lambda *_a, **_kw: "dp",
    )
    monkeypatch.setattr(
        "easydel.caching.ragged_page.cache.per_device_hbm_budget_bytes",
        lambda *_a, **_kw: per_device_budget,
    )

    baseline = RaggedPagesCacheConfig.create(
        mesh=fake_mesh,
        runtime_sharding_resolver=resolver,
        kvdtype=jnp.bfloat16,
        num_hidden_layers=10,
        num_kv_heads=2,
        max_model_length=32768,
        kv_head_dim_size=256,
        hbm_utilization=0.85,
        page_size=128,
        version="v3",
    )
    assert baseline.num_pages == 8879

    sidecar_per_chip = PagedQSACacheView.extra_replicated_page_bytes_per_layer(
        SimpleNamespace(indexer_head_dim=128, indexer_compress_ratio=4),
        page_size=128,
        kvdtype=jnp.bfloat16,
        is_tpu=True,
    )
    qsa_budgeted = RaggedPagesCacheConfig.create(
        mesh=fake_mesh,
        runtime_sharding_resolver=resolver,
        kvdtype=jnp.bfloat16,
        num_hidden_layers=10,
        num_kv_heads=2,
        max_model_length=32768,
        kv_head_dim_size=256,
        hbm_utilization=0.85,
        page_size=128,
        version="v3",
        extra_replicated_page_bytes_per_layer=sidecar_per_chip,
    )

    # Every QSA layer occupies 131,072 B/page (KV sharded by TP=8) + 114,688 B/page (replicated sidecars) per chip.
    per_chip_bytes_per_page_all_layers = 10 * (131_072 + sidecar_per_chip)
    assert qsa_budgeted.num_pages == per_device_budget // per_chip_bytes_per_page_all_layers
    assert qsa_budgeted.num_pages * per_chip_bytes_per_page_all_layers <= per_device_budget
    assert qsa_budgeted.num_pages < baseline.num_pages
