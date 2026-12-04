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

"""Accelerator tests for conv-only ``RecurrentCacheView`` and ``ParallelHybridCacheView``."""

from __future__ import annotations

import jax.numpy as jnp
from easydel.caching import (
    HybridCache,
    ParallelHybridCacheView,
    RecurrentCacheConfig,
    RecurrentCacheView,
)
from easydel.inference.esurge.runners.execution_manager import (
    _per_slot_state_leaves,
    _recurrent_leaf_entries,
)
from spectrax import PartitionAxis


def test_conv_only_recurrent_view_and_parallel_hybrid_leaf_discovery_on_accelerator():
    """Conv-only ``RecurrentCacheView`` allocates no SSM tensor and plugs into eSurge leaf helpers."""
    cfg = RecurrentCacheConfig.create(
        num_hidden_layers=2,
        partition_axis=PartitionAxis(),
        batch_size=4,
        conv_dim=64,
        conv_kernel_size=4,
        recurrent_state_shape=None,
        conv_shard_head_axis=False,
        conv_slices=((0, 16), (16, 32), (32, 48), (48, 64)),
    )
    rec = RecurrentCacheView.init(config=cfg, layer_index=0, dtype=jnp.float32)
    assert rec.conv_state is not None
    assert rec.conv_state.shape == (4, 64, 4)
    assert rec.conv_state.dtype == jnp.float32
    assert rec.recurrent_state is None

    reset_rec = rec.reset()
    assert reset_rec.recurrent_state is None
    assert reset_rec.conv_state is not None
    assert reset_rec.conv_state.shape == (4, 64, 4)

    hybrid_view = ParallelHybridCacheView(transformer=None, recurrent=rec, layer_index=0)
    assert hybrid_view.conv_state is rec.conv_state
    assert hybrid_view.recurrent_state is None

    cache = HybridCache(views=[hybrid_view])
    entries = _recurrent_leaf_entries(cache.views)
    assert len(entries) == 1
    idx, inner, leaves, n_slots = entries[0]
    assert idx == 0
    assert inner is rec
    assert n_slots == 4
    assert leaves[0][0] == "conv_state"
    assert leaves[0][1] is rec.conv_state
    assert leaves[1] == ("recurrent_state", None)

    slot_leaves = _per_slot_state_leaves(cache.views)
    names = [name for _i, name, _arr in slot_leaves]
    assert names == ["conv_state", "positions"]
