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

import typing as tp

from easydel.infra.factory import register_config
from easydel.layers.rotary._scaling import rope_scaling_from_rope_parameters
from easydel.modules._base.configs import CompositeVLMConfig, MoEDecoderConfig, VisionEncoderConfig
from easydel.modules.glm4v.glm4v_configuration import GLM4V_DEFAULT_ROPE_SCALING


def _patch_hf_glm4v_moe_router_logits_output() -> None:
    """Patch HF Glm4vMoe output/aux-loss shims for parity across transformers releases."""
    try:
        from transformers.utils import is_torch_available

        if not is_torch_available():
            return
        from transformers.models.glm4v_moe import modeling_glm4v_moe as hf_glm4v_moe
    except Exception:
        return

    output_cls = getattr(hf_glm4v_moe, "Glm4vMoeModelOutputWithPast", None)
    if output_cls is not None and not hasattr(output_cls, "router_logits"):
        output_cls.router_logits = None

    causal_lm_cls = getattr(hf_glm4v_moe, "Glm4vMoeForConditionalGeneration", None)
    if causal_lm_cls is not None:
        for attr, cfg_field in (("num_experts", "n_routed_experts"), ("num_experts_per_tok", "num_experts_per_tok")):
            existing = getattr(causal_lm_cls, attr, None)
            if existing is None or (isinstance(existing, property) and existing.fset is None):
                priv = f"_easydel_{attr}"

                def _make_prop(p: str, cf: str) -> property:
                    return property(
                        lambda self: getattr(self, p, getattr(self.config.text_config, cf, 0)),
                        lambda self, val: setattr(self, p, val),
                    )

                setattr(causal_lm_cls, attr, _make_prop(priv, cfg_field))

    load_balancing_loss_func = getattr(hf_glm4v_moe, "load_balancing_loss_func", None)
    if load_balancing_loss_func is not None and not getattr(load_balancing_loss_func, "_easydel_returns_tensor", False):
        import torch

        def _patched_load_balancing_loss_func(*args, **kwargs):
            result = load_balancing_loss_func(*args, **kwargs)
            if isinstance(result, int):
                attention_mask = kwargs.get("attention_mask")
                device = getattr(attention_mask, "device", None)
                if device is None and args:
                    gate_logits = args[0]
                    if isinstance(gate_logits, tuple) and gate_logits:
                        device = getattr(gate_logits[0], "device", None)
                result = torch.tensor(float(result), device=device)
            return result

        _patched_load_balancing_loss_func._easydel_returns_tensor = True  # type: ignore[attr-defined]
        hf_glm4v_moe.load_balancing_loss_func = _patched_load_balancing_loss_func


_patch_hf_glm4v_moe_router_logits_output()


@register_config("glm4v_moe_vision")
class Glm4vMoeVisionConfig(VisionEncoderConfig):
    """Configuration for the GLM-4V-MoE vision encoder."""

    model_type = "glm4v_moe_vision"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=("num_hidden_layers", "num_attention_heads", "num_channels", "layer_norm_eps"),
        depth=24,
        hidden_size=1536,
        hidden_act="silu",
        attention_bias=False,
        num_heads=12,
        in_channels=3,
        image_size=336,
        patch_size=14,
        rms_norm_eps=1e-5,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=4096,
        intermediate_size=13696,
    )

    def _finalize_config(self) -> None:
        self.num_attention_heads = self.num_heads


@register_config("glm4v_moe_text")
class Glm4vMoeTextConfig(MoEDecoderConfig):
    """Configuration for the GLM-4V-MoE text decoder."""

    model_type = "glm4v_moe_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "mlp_bias",
            "sliding_window",
            "layer_types",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "num_experts",
            "output_router_logits",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=151424,
        intermediate_size=10944,
        num_hidden_layers=46,
        num_attention_heads=96,
        num_key_value_heads=8,
        max_position_embeddings=65536,
        rms_norm_eps=1e-5,
        attention_bias=True,
        partial_rotary_factor=0.5,
        rope_theta=None,
        rope_parameters=None,
        moe_intermediate_size=1408,
        num_experts_per_tok=8,
        n_shared_experts=1,
        n_routed_experts=128,
        routed_scaling_factor=1.0,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        norm_topk_prob=True,
        router_aux_loss_coef=0.0001,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = params.pop("rope_parameters")
        rope_theta = params["rope_theta"]
        if rope_theta is None and rope_parameters is not None:
            rope_theta = rope_parameters.get("rope_theta", 10000.0)
        params["rope_theta"] = 10000.0 if rope_theta is None else float(rope_theta)
        params["rope_scaling"] = rope_scaling_from_rope_parameters(
            rope_parameters, params["rope_scaling"], default=GLM4V_DEFAULT_ROPE_SCALING
        )
        self.output_router_logits = kwargs.pop("output_router_logits", False)

    def _finalize_config(self) -> None:
        self._resolve_head_dim()
        self._external_rope_config_kwargs = {"repetition_style": True}


@register_config("glm4v_moe")
class Glm4vMoeConfig(CompositeVLMConfig):
    """Configuration for GLM-4V-MoE multimodal models."""

    model_type = "glm4v_moe"
    esurge_flat_patch_inputs = True
    sub_configs: tp.ClassVar = {"vision_config": Glm4vMoeVisionConfig, "text_config": Glm4vMoeTextConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "image_token_id": 151363,
        "video_token_id": 151364,
        "image_start_token_id": 151339,
        "image_end_token_id": 151340,
        "video_start_token_id": 151341,
        "video_end_token_id": 151342,
        "tie_word_embeddings": False,
    }


__all__ = ["Glm4vMoeConfig", "Glm4vMoeTextConfig", "Glm4vMoeVisionConfig"]
