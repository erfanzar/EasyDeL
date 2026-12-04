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

"""Pure-Python contract tests for Slice E eSurge P0 fixes (no array compute)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_ok


def test_xerxes2_causal_lm_is_registered_for_auto_loading():
    import easydel.modules.xerxes2  # noqa: F401
    from easydel.infra.factory import TaskType, registry
    from easydel.modules.xerxes2.modeling_xerxes2 import Xerxes2ForCausalLM
    from easydel.modules.xerxes2.xerxes2_configuration import Xerxes2Config

    reg = registry.get_module_registration(TaskType.CAUSAL_LM, "xerxes2")
    assert reg.config is Xerxes2Config
    assert reg.module is Xerxes2ForCausalLM


def test_glm_moe_dsa_create_unified_attention_cache_config_accepts_runner_kwargs(monkeypatch):
    from easydel.caching import UnifiedAttentionCacheConfig
    from easydel.modules.glm_moe_dsa.glm_moe_dsa_configuration import GlmMoeDsaConfig
    from easydel.modules.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

    sig = inspect.signature(GlmMoeDsaForCausalLM.create_unified_attention_cache_config)
    for param_name in (
        "max_cache_tokens",
        "layer_indices",
        "num_hidden_layers_override",
        "page_size",
        "hbm_utilization",
    ):
        assert param_name in sig.parameters, f"Missing parameter {param_name!r}"

    captured: dict[str, object] = {}

    def _fake_create(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(UnifiedAttentionCacheConfig, "create", staticmethod(_fake_create))

    cfg = GlmMoeDsaConfig(
        num_hidden_layers=6,
        num_attention_heads=8,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
    )
    stub = SimpleNamespace(config=cfg, mesh="dummy_mesh")

    GlmMoeDsaForCausalLM.create_unified_attention_cache_config(
        stub,
        max_length=2048,
        page_size=64,
        hbm_utilization=0.75,
        dtype="bfloat16",
        max_cache_tokens=4096,
        layer_indices=[0, 2, 4],
    )
    assert captured["max_cache_tokens"] == 4096
    assert captured["num_hidden_layers"] == 3
    assert captured["head_dim"] == 96
    assert captured["num_kv_heads"] == 8
    assert captured["page_size"] == 64

    GlmMoeDsaForCausalLM.create_unified_attention_cache_config(
        stub,
        max_length=2048,
        dtype="bfloat16",
        max_cache_tokens=1024,
        num_hidden_layers_override=2,
    )
    assert captured["max_cache_tokens"] == 1024
    assert captured["num_hidden_layers"] == 2


def test_roberta_causal_lm_and_model_accept_cache_metadata_and_update_cache_view():
    from easydel.modules.roberta import modeling_roberta
    from easydel.modules.roberta.modeling_roberta import RobertaForCausalLM, RobertaModel

    for cls in (RobertaModel, RobertaForCausalLM):
        params = inspect.signature(cls.forward).parameters
        assert "cache_metadata" in params
        assert params["cache_metadata"].default is None
        assert "past_key_values" in params
        assert "position_ids" in params

    assert "apply_lm_head" in inspect.signature(RobertaForCausalLM.forward).parameters

    src = Path(modeling_roberta.__file__).read_text()
    tree = ast.parse(src)
    self_attn_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RobertaSelfAttention")
    fwd_fn = next(n for n in self_attn_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    fwd_src = ast.get_source_segment(src, fwd_fn) or ""
    assert "out.cache_view" in fwd_src


def test_minimax_operations_cache_views_and_slot_contract():
    from easydel.caching import (
        RaggedPagesCacheView,
        RecurrentCacheView,
        TransformerCacheView,
        UnifiedAttentionCacheView,
    )
    from easydel.modules.minimax.minimax_configuration import MiniMaxConfig
    from easydel.modules.minimax.modeling_minimax import (
        MiniMaxForCausalLM,
        MiniMaxLightningAttention,
        MiniMaxModel,
        _MiniMaxCacheMixin,
    )

    assert MiniMaxLightningAttention.esurge_recurrent_slot_contract == "slots"
    lightning_params = inspect.signature(MiniMaxLightningAttention.forward).parameters
    assert "cache_metadata" in lightning_params
    assert lightning_params["cache_metadata"].default is None

    rec_sig = inspect.signature(MiniMaxForCausalLM.create_recurrent_cache_config)
    assert "layer_idx" in rec_sig.parameters

    cfg = MiniMaxConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["full_attention", "linear_attention", "full_attention", "linear_attention"],
    )

    for attn_view in (TransformerCacheView, RaggedPagesCacheView, UnifiedAttentionCacheView):

        class _BaseStub:
            def __init__(self, view_cls):
                self._view_cls = view_cls

            def get_operations_cache_view(self):
                return {0: self._view_cls, 2: self._view_cls}

        class _MixedStub(_MiniMaxCacheMixin, _BaseStub):
            def __init__(self, config, view_cls):
                super().__init__(view_cls)
                self.config = config

        views = _MixedStub(cfg, attn_view).get_operations_cache_view()
        assert views == {
            0: attn_view,
            1: RecurrentCacheView,
            2: attn_view,
            3: RecurrentCacheView,
        }

    assert issubclass(MiniMaxModel, _MiniMaxCacheMixin)
    assert issubclass(MiniMaxForCausalLM, _MiniMaxCacheMixin)

    rec_cfg = _MiniMaxCacheMixin.create_recurrent_cache_config(SimpleNamespace(config=cfg), batch_size=8, layer_idx=1)
    assert rec_cfg.batch_size == 8
    assert rec_cfg.recurrent_state_shape == (4, 16, 16)
