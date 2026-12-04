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

"""EasyDeL config dicts must build the strict transformers>=5 config classes on export."""

from types import SimpleNamespace

import easydel as ed
import pytest
import transformers
from easydel.utils.parameters_transformation import _fit_hf_config_dict

try:
    import torch
except ImportError:
    torch = SimpleNamespace(dtype=object, Tensor=object)

# Config dictionaries only: no array computation.
pytestmark = pytest.mark.cpu_ok


def test_dbrx_nested_sub_configs_and_int_float_fields():
    config = ed.DbrxConfig(
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_config={"moe_normalize_expert_weights": 1, "ffn_hidden_size": 96, "moe_num_experts": 4, "moe_top_k": 2},
        attn_config={"kv_n_heads": 2, "clip_qkv": 8},
    )
    assert config.ffn_config.ffn_hidden_size == 96  # no longer forced to d_model
    config_dict = config.to_dict()
    _fit_hf_config_dict(transformers.DbrxConfig, config_dict, torch)
    hf_config = transformers.DbrxConfig.from_dict(config_dict)
    assert hf_config.ffn_config.moe_normalize_expert_weights == 1.0
    assert hf_config.ffn_config.ffn_hidden_size == 96
    assert hf_config.attn_config.kv_n_heads == 2


def test_int_flag_in_bool_only_field_is_coerced():
    llama4 = ed.Llama4TextConfig(num_hidden_layers=1, attn_temperature_tuning=4).to_dict()
    _fit_hf_config_dict(transformers.Llama4TextConfig, llama4, torch)
    assert transformers.Llama4TextConfig.from_dict(llama4).attn_temperature_tuning is True


def test_none_in_strict_non_optional_int_fields_uses_hf_default():
    ds2 = ed.DeepseekV2Config().to_dict()
    _fit_hf_config_dict(transformers.DeepseekV2Config, ds2, torch)
    hf_ds2 = transformers.DeepseekV2Config.from_dict(ds2)
    assert isinstance(hf_ds2.n_routed_experts, int)


def test_kimi_linear_exports_and_reloads_with_transformers_526_layer_types():
    kimi = ed.KimiLinearConfig(
        num_hidden_layers=4,
        linear_attn_config={"full_attn_layers": [4], "kda_layers": [1, 2, 3], "head_dim": 64, "num_heads": 8},
    )
    kimi_dict = kimi.to_dict()
    _fit_hf_config_dict(transformers.KimiLinearConfig, kimi_dict, torch)
    hf_kimi = transformers.KimiLinearConfig.from_dict(kimi_dict)
    assert hf_kimi.layer_types == ["linear_attention", "linear_attention", "linear_attention", "full_attention"]

    reloaded = ed.KimiLinearConfig.from_dict(hf_kimi.to_dict())
    assert reloaded.layer_types == [
        "kda_linear_attention",
        "kda_linear_attention",
        "kda_linear_attention",
        "full_attention",
    ]
    assert reloaded.linear_attn_config["head_dim"] == hf_kimi.linear_head_dim
    assert reloaded.linear_attn_config["num_heads"] == hf_kimi.linear_num_heads
    assert reloaded.linear_attn_config["short_conv_kernel_size"] == hf_kimi.linear_conv_kernel_dim


def test_gemma4_assistant_export_resolves_subconfig_model_type():
    cfg = ed.Gemma4AssistantConfig().to_dict()
    _fit_hf_config_dict(transformers.Gemma4AssistantConfig, cfg, torch)
    hf_cfg = transformers.Gemma4AssistantConfig.from_dict(cfg)
    assert hf_cfg.text_config.model_type == "gemma4_text"
    assert hf_cfg.text_config.hidden_size_per_layer_input == 0


def test_hf526_gemma4_per_layer_config_and_readonly_kv_properties_reload():
    hf_gemma4 = transformers.Gemma4TextConfig(
        num_hidden_layers=6,
        head_dim=256,
        global_head_dim=128,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        attention_k_eq_v=True,
    )
    ed_gemma4 = ed.Gemma4TextConfig.from_dict(hf_gemma4.to_dict())
    assert ed_gemma4.head_dim == 256
    assert ed_gemma4.global_head_dim == 128
    assert ed_gemma4.num_key_value_heads == 8
    assert ed_gemma4.num_global_key_value_heads == 2

    hf_gemma4_uniform = transformers.Gemma4TextConfig(num_hidden_layers=6, head_dim=256, global_head_dim=256)
    ed_gemma4_uniform = ed.Gemma4TextConfig.from_dict(hf_gemma4_uniform.to_dict())
    assert ed_gemma4_uniform.global_head_dim == 256

    ed_gemma4_asst = ed.Gemma4AssistantTextConfig.from_dict(
        {
            "model_type": "gemma4_assistant_text",
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "head_dim": 64,
            "per_layer_config": {"1": {"head_dim": 128}},
        }
    )
    assert ed_gemma4_asst.global_head_dim == 128

    ed_falcon = ed.FalconConfig.from_dict(transformers.FalconConfig().to_dict())
    assert ed_falcon.num_key_value_heads == 1

    ed_dbrx = ed.DbrxConfig.from_dict(transformers.DbrxConfig().to_dict())
    assert ed_dbrx.num_key_value_heads == ed_dbrx.attn_config.kv_n_heads
