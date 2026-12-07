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

"""Automatic quantization pattern safety and model-aware resolution."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.layers.quantization import (
    DEFAULT_QUANTIZATION_PATTERN,
    DEFAULT_QUANTIZED_MODULE_PATH,
    EasyQuantizer,
    QuantizationConfig,
    QuantizationType,
    resolve_quantization_pattern,
)

pytestmark = pytest.mark.cpu_ok


class _CustomHybridTextConfig(EasyDeLBaseConfig):
    """Minimal text config overriding ``default_quantization_pattern``."""

    def default_quantization_pattern(self, dtype: str = "w8a8") -> str:
        return rf"(?:\.mlp\.(?:gate_up_proj|down_proj)$)|(?:\.custom_{dtype}_proj$)"


class _CompositeVlmConfig(EasyDeLBaseConfig):
    """Minimal multimodal wrapper exposing ``get_text_config()``."""

    def __init__(self, text_config: EasyDeLBaseConfig):
        self.text_config = text_config
        super().__init__()

    def get_text_config(self, decoder: bool = False) -> EasyDeLBaseConfig:
        del decoder
        return self.text_config


@pytest.mark.parametrize(
    "path",
    [
        # Standard dense & MoE attention/MLP projections
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.experts.0.gate_proj",
        "model.layers.0.mlp.shared_expert.gate_up_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
        "model.layers.0.mlp.shared_experts.up_proj",
        # Qwen3-Next / Qwen3.5 / Qwen4 GatedDeltaNet heavy projections
        "model.language_model.layers.0.linear_attn.in_proj_qkvz",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.out_proj",
        # MLA quantizable projections (q_b_proj and o_b_proj must NOT match segment b_proj)
        "model.layers.3.self_attn.q_a_proj",
        "model.layers.3.self_attn.q_b_proj",
        "model.layers.3.self_attn.kv_a_proj_with_mqa",
        "model.layers.3.self_attn.o_b_proj",
        # Mamba / classic naming / synthetic linear tests
        "model.layers.0.mixer.in_proj",
        "model.layers.0.mixer.out_proj",
        "model.layers.0.mlp.fc1",
        "model.layers.0.mlp.fc2",
        "model.layers.0.mlp.dense_h_to_4h",
        "model.layers.0.mlp.dense_4h_to_h",
        "model.layer.0.linear",
        "model.layers.0.sample_proj",
        # Slash-separated (MaxText / Qwix) convention
        "model/layers/0/mlp/gate_proj",
        "model/layers/0/self_attn/qkv_proj",
    ],
)
def test_default_pattern_selects_heavy_backbone_projections(path):
    assert re.search(DEFAULT_QUANTIZATION_PATTERN, path)
    assert re.match(DEFAULT_QUANTIZATION_PATTERN, path)
    assert re.fullmatch(DEFAULT_QUANTIZATION_PATTERN, path)
    assert re.fullmatch(DEFAULT_QUANTIZED_MODULE_PATH, path)


@pytest.mark.parametrize(
    "path",
    [
        # Embeddings, norms, output heads
        "model.embedding",
        "model.embed_tokens",
        "model.language_model.embed_tokens",
        "model.norm",
        "model.layers.0.input_layernorm",
        "lm_head",
        "value_head",
        "codec_head",
        "classifier",
        # MoE routers & scalar gates
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.router",
        "model.layers.0.block_sparse_moe.gate",
        "model.language_model.layers.0.mlp.shared_expert_gate",
        "model.layers.0.self_attn.output_gate",
        # Sparse attention indexers & compressors
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        "model.layers.3.self_attn.indexer.wq_b",
        "model.layers.3.self_attn.indexer.weights_proj",
        "model.layers.3.self_attn.compressor.kv_proj",
        "model.layers.3.self_attn.compressor.gate_proj",
        # MLA structurally unquantizable absorbed weight
        "model.layers.3.self_attn.kv_b_proj",
        # Hyper-connections & residual-stream mixing gates
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight",
        "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up",
        "model.layers.0.attn_hc.hc_head",
        "model.layers.0.ffn_hc.hc_head",
        "model.layers.0.attention_residual_gate.down_proj",
        "model.layers.0.feedforward_residual_gate.forget_gate_proj",
        "model.layers.0.feedforward_residual_gate.message_gate_proj",
        # Per-layer embeddings & Engram
        "model.language_model.layers.0.ple.key_proj",
        "model.language_model.layers.0.ple.value_proj",
        "model.layers.0.engram.kv_proj",
        "model.layers.0.per_layer_input_gate",
        "model.per_layer_model_projection",
        "model.layers.0.per_layer_projection",
        "model.layers.0.embedding_projection",
        # Linear-attention / KDA / SSM tiny decay, beta, and conv gates
        "model.language_model.layers.0.linear_attn.in_proj_a",
        "model.language_model.layers.0.linear_attn.in_proj_b",
        "model.language_model.layers.0.linear_attn.in_proj_ba",
        "model.layers.0.self_attn.f_a_proj",
        "model.layers.0.self_attn.f_b_proj",
        "model.layers.0.self_attn.b_proj",
        "model.layers.0.self_attn.g_a_proj",
        "model.layers.0.self_attn.g_b_proj",
        "model.layers.0.linear_attn.conv1d",
        "model.layers.0.self_attn.weight_proj",
        "model.layers.0.self_attn.sink_proj",
        "model.layers.0.mixer.dt_proj",
        "model.layers.0.mixer.x_proj",
        # Vision, audio, multimodal projectors, and MTP draft heads
        "model.visual.blocks.0.attn.qkv",
        "model.visual.merger.linear_fc1",
        "model.vision_tower.encoder.layers.0.mlp.fc1",
        "model.vision_model.encoder.layers.0.self_attn.q_proj",
        "model.vision.blocks.0.mlp.w1",
        "model.multi_modal_projector.linear_1",
        "model.aligner.w1",
        "model.audio_tower.layers.0.self_attn.q_proj",
        "mtp.fc_embedding",
        "mtp.fc_hidden",
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "model.mtp.fc",
        # Slash-separated sensitive paths
        "model/layers/0/mlp/gate",
        "model/layers/0/self_attn/kv_b_proj",
        "model/visual/blocks/0/attn/qkv",
    ],
)
def test_default_pattern_excludes_sensitive_and_unquantizable_layers(path):
    assert not re.search(DEFAULT_QUANTIZATION_PATTERN, path)
    assert not re.match(DEFAULT_QUANTIZATION_PATTERN, path)
    assert not re.fullmatch(DEFAULT_QUANTIZATION_PATTERN, path)
    assert not re.fullmatch(DEFAULT_QUANTIZED_MODULE_PATH, path)


def test_training_and_post_training_default_patterns_are_unified():
    assert DEFAULT_QUANTIZED_MODULE_PATH == DEFAULT_QUANTIZATION_PATTERN


def test_quantization_config_normalizes_auto_and_none_patterns():
    omitted = QuantizationConfig(dtype="w8a8")
    auto_str = QuantizationConfig(dtype="w8a8", pattern="auto")
    auto_caps = QuantizationConfig(dtype="w8a8", pattern=" AUTO ")
    none_pat = QuantizationConfig(dtype="w8a8", pattern=None)  # type: ignore[arg-type]
    empty_pat = QuantizationConfig(dtype="w8a8", pattern="")

    for cfg in (omitted, auto_str, auto_caps, none_pat, empty_pat):
        assert cfg.pattern == DEFAULT_QUANTIZATION_PATTERN
        assert cfg.dtype is QuantizationType.CHANNELWISE
        assert cfg.bits == 8
        assert cfg.activation_bits == 8
        assert cfg.activation_policy == "explicit"

    coerced = QuantizationConfig.coerce({"dtype": "w8a8", "pattern": "auto"})
    assert coerced is not None
    assert coerced.pattern == DEFAULT_QUANTIZATION_PATTERN
    restored = QuantizationConfig.from_dict(coerced.to_dict())
    assert restored.pattern == DEFAULT_QUANTIZATION_PATTERN


def test_resolve_quantization_pattern_delegates_to_model_hook_and_preserves_overrides():
    plain_cfg = EasyDeLBaseConfig()
    plain_vlm = _CompositeVlmConfig(plain_cfg)
    custom_text = _CustomHybridTextConfig()
    custom_vlm = _CompositeVlmConfig(custom_text)
    expected_custom = custom_text.default_quantization_pattern("w8a8")

    # Plain configs inherit the safe default pattern on both direct and composite configs.
    qcfg = QuantizationConfig(dtype="w8a8")
    assert plain_cfg.default_quantization_pattern("w8a8") == DEFAULT_QUANTIZATION_PATTERN
    assert plain_vlm.default_quantization_pattern("w8a8") == DEFAULT_QUANTIZATION_PATTERN
    assert resolve_quantization_pattern(qcfg, plain_cfg) == DEFAULT_QUANTIZATION_PATTERN
    assert resolve_quantization_pattern(qcfg, plain_vlm) == DEFAULT_QUANTIZATION_PATTERN
    assert EasyQuantizer(qcfg).resolve_pattern(SimpleNamespace(config=plain_vlm)) == DEFAULT_QUANTIZATION_PATTERN

    # Subclass hooks are honored through both text configs and composite VLM wrappers.
    assert custom_vlm.default_quantization_pattern("w8a8") == expected_custom
    assert resolve_quantization_pattern(qcfg, custom_text) == expected_custom
    assert resolve_quantization_pattern(qcfg, custom_vlm) == expected_custom
    assert resolve_quantization_pattern(qcfg, SimpleNamespace(config=custom_vlm)) == expected_custom
    assert EasyQuantizer(qcfg).resolve_pattern(SimpleNamespace(config=custom_vlm)) == expected_custom

    # Explicit custom patterns (including legacy saved checkpoint patterns) are preserved verbatim.
    custom = QuantizationConfig(dtype="w8a8", pattern=r".*mlp.*")
    assert resolve_quantization_pattern(custom, custom_vlm) == r".*mlp.*"
    assert EasyQuantizer(custom).resolve_pattern(SimpleNamespace(config=custom_vlm)) == r".*mlp.*"

    legacy_saved = QuantizationConfig(dtype="nf4", pattern=r"^(?!.*(?:embedding|norm|lm_head)).*$")
    assert resolve_quantization_pattern(legacy_saved, custom_vlm) == r"^(?!.*(?:embedding|norm|lm_head)).*$"

    # Call-site override takes precedence over config.pattern; "auto" delegates to the model hook.
    assert resolve_quantization_pattern(custom, custom_vlm, pattern=r".*o_proj$") == r".*o_proj$"
    assert resolve_quantization_pattern(custom, custom_vlm, pattern="auto") == expected_custom


def test_resolve_quantization_pattern_passes_canonical_preset_dtype_to_model_hook():
    seen: list[str] = []

    class _RecordingConfig:
        def default_quantization_pattern(self, dtype: str) -> str:
            seen.append(dtype)
            return rf".*for_{dtype}.*"

    assert resolve_quantization_pattern(QuantizationConfig(dtype="w8a8"), _RecordingConfig()) == r".*for_w8a8.*"
    assert resolve_quantization_pattern(QuantizationConfig(dtype="w4a16"), _RecordingConfig()) == r".*for_w4a16.*"
    assert resolve_quantization_pattern(QuantizationConfig(dtype="nf4"), _RecordingConfig()) == r".*for_nf4.*"
    assert seen == ["w8a8", "w4a16", "nf4"]


def test_mapping_quantization_config_is_coerced_by_quantizer_and_resolver():
    custom_text = _CustomHybridTextConfig()
    custom_vlm = _CompositeVlmConfig(custom_text)
    expected_custom = custom_text.default_quantization_pattern("w8a8")

    raw_dict = QuantizationConfig(dtype="w8a8").to_dict()
    assert isinstance(raw_dict, dict)

    assert resolve_quantization_pattern(raw_dict, custom_vlm) == expected_custom
    assert resolve_quantization_pattern({"dtype": "w8a8"}, custom_vlm) == expected_custom
    assert resolve_quantization_pattern({"dtype": "w8a8", "pattern": r".*mlp.*"}, custom_vlm) == r".*mlp.*"

    quantizer = EasyQuantizer(raw_dict)
    assert isinstance(quantizer.config, QuantizationConfig)
    assert quantizer.config.bits == 8
    assert quantizer.config.activation_bits == 8
    assert quantizer.config.activation_policy == "explicit"
    assert quantizer.resolve_pattern(SimpleNamespace(config=custom_vlm)) == expected_custom
