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

"""Pure-Python contract tests for multi-conv ParallelHybridCacheView / RecurrentCacheConfig.

Tests that allocate JAX cache arrays live in
``test_multi_conv_parallel_hybrid_cache_numerics.py`` (accelerator-only).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from easydel.caching import HybridCacheConfig, RecurrentCacheConfig
from easydel.caching.hybrid.cache import HYBRID, HYBRID_SLIDING, PARALLEL_HYBRID
from easydel.infra.mixins.generation import EasyGenerationMixin
from spectrax import PartitionAxis

pytestmark = pytest.mark.cpu_ok


@pytest.mark.cpu_ok
def test_recurrent_cache_config_conv_only_and_slices():
    """Conv-only multi-buffer configs allow ``recurrent_state_shape=None`` and slice metadata."""
    slices = ((0, 1024), (1024, 2048), (2048, 6656), (6656, 11264))
    cfg = RecurrentCacheConfig.create(
        num_hidden_layers=48,
        partition_axis=PartitionAxis(),
        batch_size=4,
        conv_dim=11264,
        conv_kernel_size=4,
        recurrent_state_shape=None,
        conv_shard_head_axis=False,
        conv_slices=slices,
    )
    assert cfg.recurrent_state_shape is None
    assert cfg.conv_shard_head_axis is False
    assert cfg.conv_slices == slices
    assert [cfg.get_conv_slice(i) for i in range(4)] == list(slices)
    with pytest.raises(IndexError):
        cfg.get_conv_slice(4)


@pytest.mark.cpu_ok
def test_recurrent_cache_config_single_buffer_defaults_and_validation():
    """Legacy recurrent configs keep ``conv_shard_head_axis=True`` and strict shape validation."""
    cfg = RecurrentCacheConfig.create(
        num_hidden_layers=4,
        partition_axis=PartitionAxis(),
        batch_size=2,
        conv_dim=128,
        conv_kernel_size=4,
        recurrent_state_shape=(4, 16, 16),
    )
    assert cfg.recurrent_state_shape == (4, 16, 16)
    assert cfg.conv_shard_head_axis is True
    assert cfg.conv_slices is None
    assert cfg.get_conv_slice(0) == (0, 128)
    with pytest.raises(IndexError):
        cfg.get_conv_slice(1)

    with pytest.raises(ValueError, match="recurrent_state_shape"):
        RecurrentCacheConfig.create(
            num_hidden_layers=2,
            partition_axis=PartitionAxis(),
            batch_size=1,
            conv_dim=16,
            conv_kernel_size=4,
            recurrent_state_shape=(),
        )

    with pytest.raises(ValueError, match="recurrent_state_shape"):
        RecurrentCacheConfig.create(
            num_hidden_layers=2,
            partition_axis=PartitionAxis(),
            batch_size=1,
            conv_dim=16,
            conv_kernel_size=4,
            recurrent_state_shape=(4, 0),
        )

    with pytest.raises(ValueError, match="conv_slices"):
        RecurrentCacheConfig.create(
            num_hidden_layers=2,
            partition_axis=PartitionAxis(),
            batch_size=1,
            conv_dim=16,
            conv_kernel_size=4,
            recurrent_state_shape=None,
            conv_slices=[],
        )

    with pytest.raises(ValueError, match="Invalid conv_slices"):
        RecurrentCacheConfig.create(
            num_hidden_layers=2,
            partition_axis=PartitionAxis(),
            batch_size=1,
            conv_dim=16,
            conv_kernel_size=4,
            recurrent_state_shape=None,
            conv_slices=[(0, 8), (8, 20)],
        )


@pytest.mark.cpu_ok
def test_hybrid_cache_config_accepts_hybrid_sliding():
    """``HybridCacheConfig.create`` normalizes both ``hybrid`` and ``hybrid_sliding`` to ``parallel_hybrid``."""
    cfg = HybridCacheConfig.create(
        num_hidden_layers=4,
        partition_axis=PartitionAxis(),
        batch_size=2,
        sequence_length=32,
        num_key_value_heads=4,
        head_dim=16,
        d_inner=64,
        d_conv=4,
        d_state=16,
        layer_types=(HYBRID_SLIDING, HYBRID_SLIDING, HYBRID_SLIDING, HYBRID),
    )
    assert cfg.layer_types == (PARALLEL_HYBRID,) * 4
    assert all(cfg.is_parallel_hybrid(i) for i in range(4))


@pytest.mark.cpu_ok
def test_create_recurrent_cache_config_per_layer_conv_dims_and_legacy_override():
    """``create_recurrent_cache_config`` honors per-layer ``layer_conv_dims`` and keeps legacy overrides working."""

    class _MultiConvConfig:
        num_hidden_layers = 2
        num_cache_layers = 4
        conv_kernel_size = 4
        partition_axis = PartitionAxis()

        def get_text_config(self):
            return self

        def layer_conv_dims(self, layer_idx: int) -> tuple[int, int, int, int]:
            # Sliding slots (0, 2) have narrower KV conv widths than full slots (1, 3).
            kv_dim = 64 if layer_idx % 2 == 0 else 128
            return (kv_dim, kv_dim, 256, 256)

    class _MultiConvModel(EasyGenerationMixin):
        def __init__(self):
            self.config = _MultiConvConfig()

    model = _MultiConvModel()
    cfg_sliding = model._call_create_recurrent_cache_config(batch_size=8, layer_idx=0)
    cfg_full = model._call_create_recurrent_cache_config(batch_size=8, layer_idx=1)

    assert cfg_sliding.num_hidden_layers == 4
    assert cfg_sliding.batch_size == 8
    assert cfg_sliding.conv_dim == 64 + 64 + 256 + 256
    assert cfg_sliding.conv_kernel_size == 4
    assert cfg_sliding.recurrent_state_shape is None
    assert cfg_sliding.conv_shard_head_axis is False
    assert cfg_sliding.conv_slices == ((0, 64), (64, 128), (128, 384), (384, 640))

    assert cfg_full.conv_dim == 128 + 128 + 256 + 256
    assert cfg_full.conv_slices == ((0, 128), (128, 256), (256, 512), (512, 768))

    class _LegacyRecurrentModel(EasyGenerationMixin):
        """Mimics model overrides like MiniMax / NemotronH that only accept ``batch_size``."""

        def create_recurrent_cache_config(self, batch_size: int):
            return SimpleNamespace(batch_size=batch_size, legacy=True)

    legacy = _LegacyRecurrentModel()._call_create_recurrent_cache_config(batch_size=3, layer_idx=2)
    assert legacy.batch_size == 3
    assert legacy.legacy is True


def test_init_operations_cache_config_allows_stateless_none_layers(monkeypatch):
    """Stateless layers (e.g., Nemotron-H MoE/MLP blocks) yield ``None`` slots in ``init_operations_cache_config``."""
    from contextlib import nullcontext

    from easydel.caching import RaggedPagesCacheConfig, RaggedPagesCacheView, RecurrentCacheView
    from easydel.infra.sharding import AxisPolicy, RuntimeShardingResolver

    monkeypatch.setattr(RaggedPagesCacheConfig, "_compute_free_hbm", staticmethod(lambda **_: 1 << 24))

    class _StatelessMixConfig:
        num_hidden_layers = 3
        hidden_size = 512
        num_key_value_heads = 4
        head_dim = 64
        attn_mechanism = "ragged_page_attention_v2"
        kvdtype = "bfloat16"
        conv_kernel_size = 4
        partition_axis = PartitionAxis()
        mesh = SimpleNamespace(shape={})
        runtime_sharding_resolver = RuntimeShardingResolver(AxisPolicy.from_partition_axis(None))

        def get_text_config(self):
            return self

        def layer_conv_dims(self, _layer_idx: int) -> tuple[int, ...]:
            return (64,)

    class _StatelessMixModel(EasyGenerationMixin):
        mesh = nullcontext()

        def __init__(self):
            self.config = _StatelessMixConfig()

        def _standard_ragged_layer_indices_for_cache_budget(self):
            return [0]

        def _pipeline_physical_stage_count(self):
            return 1

        def get_operations_cache_view(self):
            # Layer 1 is a stateless MoE/MLP block with no cache view.
            return {0: RaggedPagesCacheView, 2: RecurrentCacheView}

        def get_operations_cache_view_by_slot(self):
            return {}

    configs = _StatelessMixModel().init_operations_cache_config(batch_size=2, max_length=256, page_size=16)
    assert len(configs) == 3
    assert isinstance(configs[0], RaggedPagesCacheConfig)
    assert configs[1] is None
    assert isinstance(configs[2], RecurrentCacheConfig)
