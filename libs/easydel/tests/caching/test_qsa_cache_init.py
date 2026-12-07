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

"""Accelerator regression tests for PagedQSACacheView sidecar mesh and DP sharding."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.caching.qsa import cache as qsa_cache_mod
from easydel.caching.qsa.cache import PagedQSACacheView
from easydel.caching.ragged_page.cache import RaggedPagesCacheConfig
from easydel.infra import EasyDeLBaseConfig
from jax.sharding import Mesh, NamedSharding, PartitionSpec


class _OpaqueQuantizedPages:
    """Mimics a quantized ImplicitArray whose `.sharding` is not a NamedSharding."""

    def __init__(self, arr):
        self.shape = arr.shape
        self.dtype = arr.dtype
        self.sharding = None


def _make_qsa_config(base_config: EasyDeLBaseConfig) -> RaggedPagesCacheConfig:
    cfg = RaggedPagesCacheConfig.create(
        mesh=base_config.mesh,
        runtime_sharding_resolver=base_config.runtime_sharding_resolver,
        kvdtype=jnp.bfloat16,
        num_hidden_layers=2,
        num_kv_heads=4,
        max_model_length=256,
        kv_head_dim_size=128,
        page_size=16,
        max_cache_tokens=64 * 16,
        version="v3",
    )
    object.__setattr__(cfg, "qsa_indexer_head_dim", 32)
    object.__setattr__(cfg, "qsa_indexer_compress_ratio", 4)
    return cfg


@pytest.mark.skipif(len(jax.devices()) < 2, reason="needs >= 2 devices for a dp=2 mesh")
def test_paged_qsa_cache_init_shards_sidecars_across_dp_when_kv_pages_not_named_sharding():
    """When kv_pages lacks NamedSharding (e.g. quantized ImplicitArray), PagedQSACacheView.init must resolve
    DP page-axis sharding from base.runtime_sharding_resolver instead of non-existent config.runtime_sharding_resolver."""
    base_config = EasyDeLBaseConfig(sharding_axis_dims=(1, 2, -1, 1, 1, 1))
    cfg = _make_qsa_config(base_config)
    assert cfg.data_parallel_size == 2

    view = PagedQSACacheView.init(
        cfg,
        layer_index=0,
        mesh=base_config.mesh,
        runtime_sharding_resolver=base_config.runtime_sharding_resolver,
        quantizer=lambda arr: _OpaqueQuantizedPages(arr),
    )

    for sidecar in (view.indexer_key_pages, view.mrope_position_pages, view.indexer_block_pages):
        assert sidecar is not None
        assert isinstance(sidecar.sharding, NamedSharding)
        assert sidecar.sharding.spec == PartitionSpec("dp", None, None)


def test_paged_qsa_cache_init_uses_resolve_stage_cache_mesh_in_fallback(monkeypatch):
    """Fallback sidecar placement must honor resolve_stage_cache_mesh(mesh) (e.g. MPMD stage submesh)."""
    base_config = EasyDeLBaseConfig(sharding_axis_dims=(1, 1, -1, 1, 1, 1))
    cfg = _make_qsa_config(base_config)
    stage_submesh = Mesh(np.asarray([jax.devices()[0]]), ("dp",))

    seen_meshes: list[object] = []

    def _fake_resolve(mesh):
        seen_meshes.append(mesh)
        return stage_submesh

    monkeypatch.setattr(qsa_cache_mod, "resolve_stage_cache_mesh", _fake_resolve)

    view = PagedQSACacheView.init(
        cfg,
        layer_index=0,
        mesh=base_config.mesh,
        runtime_sharding_resolver=base_config.runtime_sharding_resolver,
        quantizer=lambda arr: _OpaqueQuantizedPages(arr),
    )

    assert seen_meshes == [base_config.mesh]
    for sidecar in (view.indexer_key_pages, view.mrope_position_pages, view.indexer_block_pages):
        assert sidecar is not None
        assert isinstance(sidecar.sharding, NamedSharding)
        assert sidecar.sharding.mesh == stage_submesh
        assert sidecar.sharding.spec == PartitionSpec(None, None, None)
