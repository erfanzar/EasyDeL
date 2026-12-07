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

"""Tests for ``resolve_tied_embedding_sharding_layout`` across pure-FSDP and TP meshes."""

from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import pytest
import spectrax as spx
from easydel.layers.embeddings import resolve_tied_embedding_sharding_layout
from spectrax.common_types import RowWise


@pytest.mark.cpu_ok
def test_resolve_tied_embedding_sharding_layout_policy():
    """Tied embeddings use ``RowWise`` only when ``tp > 1``; untied or ``tp == 1`` return ``None``."""
    paxis = types.SimpleNamespace(tensor_parallel_axis="tp")

    def _cfg(tied: bool, tp: int, fsdp: int):
        mesh = types.SimpleNamespace(shape={"pp": 1, "dp": 1, "fsdp": fsdp, "ep": 1, "tp": tp, "sp": 1})
        return types.SimpleNamespace(tie_word_embeddings=tied, mesh=mesh, partition_axis=paxis)

    assert resolve_tied_embedding_sharding_layout(_cfg(False, tp=4, fsdp=2)) is None
    assert resolve_tied_embedding_sharding_layout(_cfg(True, tp=1, fsdp=8)) is None
    assert resolve_tied_embedding_sharding_layout(_cfg(True, tp=2, fsdp=4)) is RowWise
    assert resolve_tied_embedding_sharding_layout(_cfg(True, tp=4, fsdp=2)) is RowWise
    assert resolve_tied_embedding_sharding_layout(_cfg(True, tp=8, fsdp=1)) is RowWise


def test_gemma4_tied_embedding_sharding_adapts_to_tp_on_accelerator():
    """Gemma4 selects ``ColumnWise`` under pure FSDP (``tp=1``) and ``RowWise`` under ``tp>1``."""
    from easydel.modules.gemma4 import Gemma4TextConfig, Gemma4TextModel

    ndevices = jax.device_count()
    if ndevices < 2:
        pytest.skip("Requires >=2 accelerator devices.")

    base_kw = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        hidden_size_per_layer_input=0,
        tie_word_embeddings=True,
    )

    cfg_fsdp = Gemma4TextConfig(**base_kw, sharding_axis_dims=(1, 1, -1, 1, 1, 1))
    with cfg_fsdp.mesh:
        m_fsdp = Gemma4TextModel(cfg_fsdp, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0)).shard_model()
        spec_fsdp = m_fsdp.embed_tokens.weight.value.sharding.spec
        # ColumnWise shards axis 0 (vocab) on FSDP when tp == 1.
        assert spec_fsdp[0] is not None and "fsdp" in str(spec_fsdp[0])
        assert spec_fsdp[1] == "tp"

    cfg_tp = Gemma4TextConfig(**base_kw, sharding_axis_dims=(1, 1, -1, 1, 2, 1))
    with cfg_tp.mesh:
        m_tp = Gemma4TextModel(cfg_tp, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0)).shard_model()
        spec_tp = m_tp.embed_tokens.weight.value.sharding.spec
        # RowWise shards axis 0 (vocab) on TP when tp > 1.
        assert spec_tp[0] == "tp"
        assert spec_tp[1] is not None and "fsdp" in str(spec_tp[1])
