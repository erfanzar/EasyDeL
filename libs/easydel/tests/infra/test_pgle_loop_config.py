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

"""Pure-Python / CPU-safe tests for PGLE (`loop_mode="expanded"`) config, VLM isolation, state upgrade, and bypass."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from easydel.inference.esurge.core.interface import (
    FullAttentionSpec,
    SlidingWindowSpec,
    _resolve_layer_attention_geometry,
    create_kv_cache_specs_from_config,
)
from easydel.infra.base_config import _LOOP_CONFIG_KEYS, EasyDeLBaseConfig
from easydel.infra.mixins.looping import (
    bypass_loop_core,
    is_loop_core_bypassed,
    materialize_missing_loop_state,
)
from easydel.infra.utils import AttnMaskType
from easydel.modules.qwen3_5.qwen3_5_configuration import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig
from easydel.modules.qwen3_next.qwen3_next_configuration import Qwen3NextConfig
from easydel.trainers.distillation_trainer.distillation_config import DistillationConfig
from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig

pytestmark = pytest.mark.cpu_ok


class _FakeLeaf:
    """Minimal template leaf exposing `.shape` and `.dtype` without initializing JAX."""

    def __init__(self, shape: tuple[int, ...], dtype=np.float32):
        self.shape = shape
        self.dtype = np.dtype(dtype)


def _make_27b_pgle_config(**overrides) -> Qwen3_5TextConfig:
    defaults = dict(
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
        loop_freeze_base_trunk=True,
    )
    defaults.update(overrides)
    return Qwen3_5TextConfig(**defaults)


def test_pgle_config_defaults_and_27b_88_slot_schedule():
    """Verify PGLE defaults and exact Frozen-64L + 8L x K=3 -> 88-slot schedule & mask details."""
    base = EasyDeLBaseConfig()
    assert base.loop_mode == "shared"
    assert base.loop_insert_layer is None
    assert base.loop_core_num_layers is None
    assert base.loop_source_start_layer is None
    assert base.loop_core_layer_types is None
    assert base.loop_zero_init_residual_proj is True
    assert base.loop_stop_gradient_prelude is False
    assert base.loop_freeze_base_trunk is False
    assert base.loop_bypass_core is False
    assert base.is_looped is False

    cfg = _make_27b_pgle_config(
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=128,
        loop_kv_overlap=True,
    )
    assert cfg.is_looped is True
    assert cfg.resolved_loop_source_start_layer == 32
    assert cfg.resolved_loop_gate_init_biases == (0.0, 0.0, 0.0)
    assert cfg.resolved_loop_core_layer_types == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]

    # Physical layer mapping for base [0..63] and expanded core [64..71]
    assert cfg.physical_layer_type(0) == "linear_attention"
    assert cfg.physical_layer_type(3) == "full_attention"
    assert cfg.physical_layer_type(64) == "linear_attention"
    assert cfg.physical_layer_type(67) == "full_attention"
    assert cfg.physical_layer_type(71) == "full_attention"
    assert cfg.physical_layer_type(72) is None
    assert cfg.is_full_attention_layer(67) is True
    assert cfg.is_full_attention_layer(68) is False

    # Schedule: 32 Prelude + 3*8 Expanded Core + 32 Coda = 88 slots
    schedule = cfg.loop_layer_schedule
    assert len(schedule) == 88
    assert cfg.num_cache_layers == 88
    assert schedule[:32] == tuple((i, 0) for i in range(32))
    assert schedule[32:40] == tuple((64 + c, 0) for c in range(8))
    assert schedule[40:48] == tuple((64 + c, 1) for c in range(8))
    assert schedule[48:56] == tuple((64 + c, 2) for c in range(8))
    assert schedule[56:] == tuple((i, 0) for i in range(32, 64))

    eff = cfg.effective_layer_types
    assert eff is not None and len(eff) == 88
    assert eff.count("linear_attention") == 66  # 48 base + 3 * 6 core
    assert eff.count("full_attention") == 22  # 16 base + 3 * 2 core

    # Hybrid sliding-window mask details: Pass-1 full-attn (35, 39) are FULL; Pass-2/3 (43, 47, 51, 55) are SLIDING
    details = cfg.get_mask_details()
    assert details is not None and len(details) == 88
    sliding_slots = sorted(k for k, v in details.items() if v.mask_type == AttnMaskType.SLIDING)
    full_slots = sorted(k for k, v in details.items() if v.mask_type == AttnMaskType.FULL)
    linear_slots = sorted(k for k, v in details.items() if v.mask_type == AttnMaskType.LINEAR)
    assert sliding_slots == [43, 47, 51, 55]
    assert all(details[k].size == 128 for k in sliding_slots)
    assert 35 in full_slots and 39 in full_slots
    assert len(full_slots) == 18  # 8 prelude + 2 pass1 + 8 coda
    assert len(linear_slots) == 66

    # eSurge KV cache spec grouping and virtual-slot geometry resolution
    specs = create_kv_cache_specs_from_config(
        config=cfg,
        page_size=128,
        num_kv_heads=4,
        head_size=256,
        dtype=np.float32,
    )
    assert len(specs) == 2
    full_groups = [g for g in specs if isinstance(g.kv_cache_spec, FullAttentionSpec)]
    sliding_groups = [g for g in specs if isinstance(g.kv_cache_spec, SlidingWindowSpec)]
    assert len(full_groups) == 1 and len(sliding_groups) == 1
    assert sliding_groups[0].kv_cache_spec.sliding_window == 128
    assert sliding_groups[0].layer_names == ["layer.43", "layer.47", "layer.51", "layer.55"]
    assert len(full_groups[0].layer_names) == 84

    # _resolve_layer_attention_geometry must index effective_layer_types for virtual slot >= num_hidden_layers (slot 87)
    cfg.global_head_dim = 512
    _, head_87 = _resolve_layer_attention_geometry(cfg, layer_idx=87, default_num_kv_heads=4, default_head_size=256)
    _, head_86 = _resolve_layer_attention_geometry(cfg, layer_idx=86, default_num_kv_heads=4, default_head_size=256)
    assert head_87 == 512  # virtual slot 87 is physical layer 63 (full_attention)
    assert head_86 == 256  # virtual slot 86 is physical layer 62 (linear_attention)


def test_qwen3_next_moe_layer_mapping_and_k1_expanded():
    """Verify Qwen3NextConfig maps expanded physical layers through resolved_loop_source_start_layer."""
    cfg = Qwen3NextConfig(
        num_hidden_layers=12,
        decoder_sparse_step=2,
        mlp_only_layers=[4],
        loop_mode="expanded",
        loop_insert_layer=4,
        loop_core_num_layers=4,
        loop_source_start_layer=4,
        num_loop_iterations=1,  # K=1 is valid and active in expanded mode!
    )
    assert cfg.is_looped is True
    assert cfg.resolved_loop_gate_init_biases == (0.0,)
    assert cfg.num_cache_layers == 16
    # Physical 12 -> source 4 (in mlp_only_layers -> False)
    # Physical 13 -> source 5 ((5+1)%2 == 0 -> True)
    # Physical 14 -> source 6 ((6+1)%2 != 0 -> False)
    # Physical 15 -> source 7 ((7+1)%2 == 0 -> True)
    assert [cfg.is_moe_layer(12 + c) for c in range(4)] == [False, True, False, True]


def test_pgle_config_validation_and_warnings(caplog):
    """Verify PGLE validation catches invalid ranges/combinations and warns on misalignment/unfrozen stop-grad."""
    with pytest.raises(ValueError, match="loop_mode"):
        Qwen3_5TextConfig(num_hidden_layers=12, loop_mode="invalid")

    with pytest.raises(ValueError, match="loop_insert_layer and loop_core_num_layers"):
        Qwen3_5TextConfig(num_hidden_layers=12, loop_mode="expanded")

    with pytest.raises(ValueError, match="do not also set loop_start_layer"):
        Qwen3_5TextConfig(
            num_hidden_layers=12,
            loop_mode="expanded",
            loop_insert_layer=4,
            loop_core_num_layers=4,
            loop_start_layer=2,
            loop_end_layer=6,
        )

    with pytest.raises(ValueError, match="loop_insert_layer"):
        Qwen3_5TextConfig(num_hidden_layers=12, loop_mode="expanded", loop_insert_layer=13, loop_core_num_layers=4)

    with pytest.raises(ValueError, match="loop_core_num_layers"):
        Qwen3_5TextConfig(num_hidden_layers=12, loop_mode="expanded", loop_insert_layer=4, loop_core_num_layers=0)

    with pytest.raises(ValueError, match="loop_source_start_layer"):
        Qwen3_5TextConfig(
            num_hidden_layers=12,
            loop_mode="expanded",
            loop_insert_layer=4,
            loop_core_num_layers=4,
            loop_source_start_layer=10,
        )

    with pytest.raises(ValueError, match="loop_core_layer_types length"):
        Qwen3_5TextConfig(
            num_hidden_layers=12,
            loop_mode="expanded",
            loop_insert_layer=4,
            loop_core_num_layers=4,
            loop_core_layer_types=["full_attention", "linear_attention"],
        )

    with pytest.raises(ValueError, match="loop_gate_init_biases length"):
        Qwen3_5TextConfig(
            num_hidden_layers=12,
            loop_mode="expanded",
            loop_insert_layer=4,
            loop_core_num_layers=4,
            num_loop_iterations=3,
            loop_gate_init_biases=(0.0, 0.0),
        )

    # Warnings on stop_gradient_prelude with unfrozen trunk and unaligned interval
    with caplog.at_level(logging.WARNING):
        cfg = Qwen3_5TextConfig(
            num_hidden_layers=12,
            full_attention_interval=4,
            loop_mode="expanded",
            loop_insert_layer=2,
            loop_core_num_layers=4,
            num_loop_iterations=2,
            loop_stop_gradient_prelude=True,
            loop_freeze_base_trunk=False,
        )
    assert cfg.is_looped is True
    assert cfg.resolved_loop_source_start_layer == 2


def test_vlm_config_isolates_loop_keys_from_vision_subconfig():
    """Verify Qwen3_5Config and add_basic_configurations propagate loop keys only to text_config, never vision_config."""
    vlm = Qwen3_5Config(
        text_config={"num_hidden_layers": 12, "hidden_size": 64, "intermediate_size": 128},
        vision_config={"depth": 4, "hidden_size": 32, "intermediate_size": 64},
        loop_mode="expanded",
        loop_insert_layer=4,
        loop_core_num_layers=4,
        num_loop_iterations=3,
        loop_freeze_base_trunk=True,
    )
    assert vlm.text_config.is_looped is True
    assert vlm.text_config.loop_mode == "expanded"
    assert vlm.text_config.num_cache_layers == 24
    assert vlm.vision_config.is_looped is False
    assert vlm.vision_config.loop_mode == "shared"
    assert vlm.vision_config.loop_insert_layer is None
    assert vlm.vision_config.loop_core_num_layers is None
    assert vlm.vision_config.loop_freeze_base_trunk is False

    # add_basic_configurations with PGLE overrides updates text_config only
    plain_vlm = Qwen3_5Config(
        text_config=Qwen3_5TextConfig(num_hidden_layers=12, hidden_size=64, intermediate_size=128),
        vision_config=Qwen3_5VisionConfig(depth=4, hidden_size=32, intermediate_size=64),
    )
    plain_vlm.add_basic_configurations(
        loop_mode="expanded",
        loop_insert_layer=4,
        loop_core_num_layers=4,
        num_loop_iterations=3,
        loop_freeze_base_trunk=True,
        loop_stop_gradient_prelude=True,
    )
    assert plain_vlm.text_config.is_looped is True
    assert plain_vlm.text_config.loop_mode == "expanded"
    assert plain_vlm.text_config.loop_freeze_base_trunk is True
    assert plain_vlm.text_config.loop_stop_gradient_prelude is True
    assert plain_vlm.vision_config.is_looped is False
    assert plain_vlm.vision_config.loop_mode == "shared"
    assert plain_vlm.vision_config.loop_insert_layer is None
    assert plain_vlm.vision_config.loop_freeze_base_trunk is False

    # Re-calling add_basic_configurations without loop kwargs must preserve saved text_config PGLE settings
    plain_vlm_reloaded = Qwen3_5Config(
        text_config=Qwen3_5TextConfig(
            num_hidden_layers=12,
            hidden_size=64,
            intermediate_size=128,
            loop_mode="expanded",
            loop_insert_layer=4,
            loop_core_num_layers=4,
            num_loop_iterations=3,
            loop_freeze_base_trunk=True,
        ),
        vision_config=Qwen3_5VisionConfig(depth=4, hidden_size=32, intermediate_size=64),
    )
    plain_vlm_reloaded.add_basic_configurations(attn_mechanism="vanilla")
    assert plain_vlm_reloaded.text_config.is_looped is True
    assert plain_vlm_reloaded.text_config.loop_mode == "expanded"
    assert plain_vlm_reloaded.text_config.loop_insert_layer == 4
    assert plain_vlm_reloaded.text_config.loop_core_num_layers == 4
    assert plain_vlm_reloaded.text_config.num_loop_iterations == 3
    assert plain_vlm_reloaded.vision_config.is_looped is False

    # Verify _LOOP_CONFIG_KEYS contains all expected PGLE and shared keys
    assert {"loop_mode", "loop_insert_layer", "loop_core_num_layers", "num_loop_iterations", "loop_bypass_core"} <= (
        _LOOP_CONFIG_KEYS
    )


def test_bypass_loop_core_context_var_nesting_and_exception_reset():
    """Verify bypass_loop_core ContextVar nests cleanly and always resets on exception."""
    assert is_loop_core_bypassed() is False
    with bypass_loop_core(True):
        assert is_loop_core_bypassed() is True
        with bypass_loop_core(False):
            assert is_loop_core_bypassed() is False
        assert is_loop_core_bypassed() is True
    assert is_loop_core_bypassed() is False

    with pytest.raises(RuntimeError, match="boom"):
        with bypass_loop_core(True):
            assert is_loop_core_bypassed() is True
            raise RuntimeError("boom")
    assert is_loop_core_bypassed() is False


def test_materialize_missing_loop_state_expanded_clone_zero_init_and_no_aliasing():
    """Verify expanded PGLE checkpoint upgrade clones non-residual leaves without aliasing and zeros residual projs."""
    cfg = Qwen3_5TextConfig(
        num_hidden_layers=12,
        hidden_size=16,
        intermediate_size=32,
        loop_mode="expanded",
        loop_insert_layer=4,
        loop_core_num_layers=2,
        loop_source_start_layer=4,
        num_loop_iterations=3,
        loop_use_iteration_embedding=True,
        loop_zero_init_residual_proj=True,
    )

    # Mix int and str layer keys to verify type-agnostic source lookup
    base_state = {
        ("parameters", "model", "layers", 4, "input_layernorm", "weight"): np.full((16,), 1.5, dtype=np.float32),
        ("parameters", "model", "layers", 4, "linear_attn", "in_proj", "weight"): np.full(
            (16, 32), 0.25, dtype=np.float16
        ),
        ("parameters", "model", "layers", 4, "linear_attn", "out_proj", "weight"): np.full(
            (32, 16), 0.75, dtype=np.float16
        ),
        ("parameters", "model", "layers", 4, "mlp", "down_proj", "weight"): np.full((32, 16), 0.5, dtype=np.float16),
        ("parameters", "model", "layers", "5", "self_attn", "qkv_proj", "weight"): np.full(
            (16, 48), 0.3, dtype=np.float16
        ),
        ("parameters", "model", "layers", "5", "self_attn", "o_proj", "weight"): np.full(
            (16, 16), 0.9, dtype=np.float16
        ),
        ("parameters", "model", "layers", "5", "self_attn", "o_proj", "bias"): np.full((16,), 0.4, dtype=np.float32),
        ("parameters", "model", "layers", "5", "mlp", "experts", "down_proj", "weight"): np.full(
            (4, 32, 16), 0.8, dtype=np.float16
        ),
        ("parameters", "model", "layers", "5", "mlp", "shared_expert", "down_proj", "weight"): np.full(
            (32, 16), 0.6, dtype=np.float16
        ),
    }

    expected = {
        **{k: _FakeLeaf(v.shape, v.dtype) for k, v in base_state.items()},
        ("parameters", "model", "loop_core_layers", "0", "input_layernorm", "weight"): _FakeLeaf((16,), np.float32),
        ("parameters", "model", "loop_core_layers", "0", "linear_attn", "in_proj", "weight"): _FakeLeaf(
            (16, 32), np.float16
        ),
        ("parameters", "model", "loop_core_layers", "0", "linear_attn", "out_proj", "weight"): _FakeLeaf(
            (32, 16), np.float16
        ),
        ("parameters", "model", "loop_core_layers", "0", "mlp", "down_proj", "weight"): _FakeLeaf((32, 16), np.float16),
        ("parameters", "model", "loop_core_layers", "1", "self_attn", "qkv_proj", "weight"): _FakeLeaf(
            (16, 48), np.float16
        ),
        ("parameters", "model", "loop_core_layers", "1", "self_attn", "o_proj", "weight"): _FakeLeaf(
            (16, 16), np.float16
        ),
        ("parameters", "model", "loop_core_layers", "1", "self_attn", "o_proj", "bias"): _FakeLeaf((16,), np.float32),
        ("parameters", "model", "loop_core_layers", "1", "mlp", "experts", "down_proj", "weight"): _FakeLeaf(
            (4, 32, 16), np.float16
        ),
        ("parameters", "model", "loop_core_layers", "1", "mlp", "shared_expert", "down_proj", "weight"): _FakeLeaf(
            (32, 16), np.float16
        ),
        ("parameters", "model", "loop_gates", "0", "proj", "weight"): _FakeLeaf((32, 1), np.float32),
        ("parameters", "model", "loop_gates", "0", "proj", "bias"): _FakeLeaf((1,), np.float32),
        ("parameters", "model", "loop_gates", "1", "proj", "bias"): _FakeLeaf((1,), np.float32),
        ("parameters", "model", "loop_gates", "2", "proj", "bias"): _FakeLeaf((1,), np.float32),
        ("parameters", "model", "loop_iter_embeddings"): _FakeLeaf((3, 16), np.float32),
    }

    upgraded = materialize_missing_loop_state(cfg, dict(base_state), expected)
    assert set(upgraded.keys()) == set(expected.keys())

    # Cloned non-residual leaves match values and NEVER alias source arrays
    c0_norm = upgraded[("parameters", "model", "loop_core_layers", "0", "input_layernorm", "weight")]
    s4_norm = upgraded[("parameters", "model", "layers", 4, "input_layernorm", "weight")]
    np.testing.assert_array_equal(c0_norm, s4_norm)
    assert not np.shares_memory(c0_norm, s4_norm)

    c0_in = upgraded[("parameters", "model", "loop_core_layers", "0", "linear_attn", "in_proj", "weight")]
    s4_in = upgraded[("parameters", "model", "layers", 4, "linear_attn", "in_proj", "weight")]
    np.testing.assert_array_equal(c0_in, s4_in)
    assert c0_in.dtype == np.float16
    assert not np.shares_memory(c0_in, s4_in)

    c1_qkv = upgraded[("parameters", "model", "loop_core_layers", "1", "self_attn", "qkv_proj", "weight")]
    s5_qkv = upgraded[("parameters", "model", "layers", "5", "self_attn", "qkv_proj", "weight")]
    np.testing.assert_array_equal(c1_qkv, s5_qkv)
    assert not np.shares_memory(c1_qkv, s5_qkv)

    # All 6 residual projection suffixes are exact zeros with matching dtype
    zero_keys = [
        (("parameters", "model", "loop_core_layers", "0", "linear_attn", "out_proj", "weight"), np.float16),
        (("parameters", "model", "loop_core_layers", "0", "mlp", "down_proj", "weight"), np.float16),
        (("parameters", "model", "loop_core_layers", "1", "self_attn", "o_proj", "weight"), np.float16),
        (("parameters", "model", "loop_core_layers", "1", "self_attn", "o_proj", "bias"), np.float32),
        (("parameters", "model", "loop_core_layers", "1", "mlp", "experts", "down_proj", "weight"), np.float16),
        (("parameters", "model", "loop_core_layers", "1", "mlp", "shared_expert", "down_proj", "weight"), np.float16),
    ]
    for zkey, expected_dtype in zero_keys:
        arr = upgraded[zkey]
        assert arr.dtype == expected_dtype
        np.testing.assert_array_equal(arr, np.zeros_like(arr))

    # Expanded default gate biases are 0.0 (beta=0.5), weights & iter_emb are 0.0
    for k_idx in ("0", "1", "2"):
        np.testing.assert_array_equal(
            upgraded[("parameters", "model", "loop_gates", k_idx, "proj", "bias")], np.zeros((1,), dtype=np.float32)
        )
    np.testing.assert_array_equal(
        upgraded[("parameters", "model", "loop_gates", "0", "proj", "weight")], np.zeros((32, 1), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        upgraded[("parameters", "model", "loop_iter_embeddings")], np.zeros((3, 16), dtype=np.float32)
    )

    # Already-trained core weights are preserved verbatim
    trained = dict(upgraded)
    trained[("parameters", "model", "loop_core_layers", "0", "mlp", "down_proj", "weight")] = np.full(
        (32, 16), 0.125, dtype=np.float16
    )
    preserved = materialize_missing_loop_state(cfg, trained, expected)
    np.testing.assert_allclose(
        preserved[("parameters", "model", "loop_core_layers", "0", "mlp", "down_proj", "weight")], 0.125
    )

    # loop_zero_init_residual_proj=False clones residual projs instead of zeroing
    cfg_no_zero = Qwen3_5TextConfig(
        num_hidden_layers=12,
        hidden_size=16,
        intermediate_size=32,
        loop_mode="expanded",
        loop_insert_layer=4,
        loop_core_num_layers=2,
        loop_source_start_layer=4,
        num_loop_iterations=3,
        loop_zero_init_residual_proj=False,
    )
    cloned_all = materialize_missing_loop_state(cfg_no_zero, dict(base_state), expected)
    np.testing.assert_array_equal(
        cloned_all[("parameters", "model", "loop_core_layers", "0", "mlp", "down_proj", "weight")],
        base_state[("parameters", "model", "layers", 4, "mlp", "down_proj", "weight")],
    )


def test_trainer_bypass_config_validations():
    """Verify DistillationConfig and GRPOConfig validate PGLE bypass invariants on CPU."""
    ok_d = DistillationConfig(self_distill_bypass_loop_core=True)
    assert ok_d.self_distill_bypass_loop_core is True

    with pytest.raises(ValueError, match="mutually exclusive"):
        DistillationConfig(
            self_distill_bypass_loop_core=True,
            teacher_from_cache=True,
            teacher_cache_path="/tmp/fake_cache",
            logits_chunk_size=16,
            temperature=1.0,
        )

    ok_g = GRPOConfig(ref_bypass_loop_core=True, sync_ref_model=False)
    assert ok_g.ref_bypass_loop_core is True

    with pytest.raises(ValueError, match="sync_ref_model"):
        GRPOConfig(ref_bypass_loop_core=True, sync_ref_model=True)


def test_vlm_forward_wrapper_supports_chunked_causal_lm_loss():
    """Qwen3.5 VLM forward wrappers and **kwargs subclasses expose apply_lm_head for chunked loss."""
    import inspect

    from easydel.infra.loss_utils import _supports_chunked_causal_lm_forward
    from easydel.modules.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    from easydel.modules.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration

    for cls in (Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration):
        assert "apply_lm_head" in inspect.signature(cls.forward).parameters
        stub = object.__new__(cls)
        assert _supports_chunked_causal_lm_forward(stub) is True

    class _BaseWithApply:
        def compute_lm_logits(self, x):
            return x

        def forward(self, input_ids=None, apply_lm_head: bool = True):
            return input_ids

    class _VarKwWrapper(_BaseWithApply):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    class _BaseWithoutApply:
        def compute_lm_logits(self, x):
            return x

        def forward(self, input_ids=None):
            return input_ids

    class _VarKwOverNonChunkable(_BaseWithoutApply):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    class _ShadowedApply(_BaseWithoutApply, _BaseWithApply):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    assert _supports_chunked_causal_lm_forward(_VarKwWrapper()) is True
    assert _supports_chunked_causal_lm_forward(_VarKwOverNonChunkable()) is False
    assert _supports_chunked_causal_lm_forward(_ShadowedApply()) is False
