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

from eformer.loggings import get_logger

from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import CompositeVLMConfig, MoEDecoderConfig, VisionEncoderConfig

logger = get_logger(__name__)


def _patch_hf_llama4_pooler_output() -> None:
    """Wrap HF Llama4's ``get_image_features`` so it always exposes ``pooler_output``."""
    try:
        from transformers.utils import is_torch_available

        if not is_torch_available():
            return
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        from transformers.models.llama4 import modeling_llama4 as hf_llama4
    except Exception:
        return

    llama4_cls = getattr(hf_llama4, "Llama4ForConditionalGeneration", None)
    original = getattr(llama4_cls, "get_image_features", None) if llama4_cls is not None else None
    if original is None or getattr(original, "_easydel_pooler_patch", False):
        return

    def _patched_get_image_features(self, *args, **kwargs):
        outputs = original(self, *args, **kwargs)
        if hasattr(outputs, "pooler_output"):
            return outputs
        last_hidden = getattr(outputs, "last_hidden_state", None)
        if last_hidden is None and isinstance(outputs, tuple) and outputs:
            last_hidden = outputs[0]
        if last_hidden is None:
            return outputs
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden,
            pooler_output=last_hidden,
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )

    _patched_get_image_features._easydel_pooler_patch = True  # type: ignore[attr-defined]
    llama4_cls.get_image_features = _patched_get_image_features


_patch_hf_llama4_pooler_output()


@register_config("llama4_vision_model")
class Llama4VisionConfig(VisionEncoderConfig):
    """Configuration for the Llama 4 vision encoder."""

    model_type = "llama4_vision_model"
    base_config_key = "vision_config"
    _default_values = VisionEncoderConfig.schema(
        _exclude=("layer_norm_eps",),
        num_hidden_layers=34,
        num_attention_heads=16,
        intermediate_size=5632,
        vision_output_dim=None,
        image_size=448,
        patch_size=14,
        norm_eps=1e-5,
        vision_feature_layer=-1,
        vision_feature_select_strategy="default",
        pixel_shuffle_ratio=0.5,
        projector_input_dim=4096,
        projector_output_dim=4096,
        multi_modal_projector_bias=False,
        projector_dropout=0.0,
        rope_theta=10000,
    )

    def _finalize_config(self) -> None:
        if self.vision_output_dim is None:
            self.vision_output_dim = self.projector_output_dim
        if self.vision_output_dim != self.projector_output_dim:
            raise ValueError("vision_output_dim must equal the vision adapter's projector_output_dim")
        if self.pixel_shuffle_ratio <= 0 or not float(self.hidden_size / self.pixel_shuffle_ratio**2).is_integer():
            raise ValueError("pixel_shuffle_ratio must be positive and produce an integral shuffled hidden width")


@register_config("llama4_text")
class Llama4TextConfig(MoEDecoderConfig):
    """Configuration for the Llama 4 chunked-attention MoE text decoder."""

    model_type = "llama4_text"
    _call_super_first = True
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "attention_bias",
            "mlp_bias",
            "sliding_window",
            "num_experts",
            "moe_intermediate_size",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=202048,
        hidden_size=5120,
        intermediate_size=8192,
        intermediate_size_mlp=16384,
        num_hidden_layers=48,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=4096 * 32,
        rms_norm_eps=1e-5,
        rope_theta=500000,
        num_experts_per_tok=1,
        num_local_experts=16,
        moe_layers=None,
        interleave_moe_layer_step=1,
        use_qk_norm=True,
        router_jitter_noise=0.0,
        no_rope_layers=None,
        no_rope_layer_interval=4,
        attention_chunk_size=8192,
        attn_temperature_tuning=True,
        floor_scale=8192,
        attn_scale=0.1,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        self._no_rope_layer_interval = params.pop("no_rope_layer_interval")

    def _finalize_config(self) -> None:
        interval = self._no_rope_layer_interval
        del self._no_rope_layer_interval
        self.attention_bias = False
        self._resolve_num_key_value_heads()
        self._resolve_head_dim()
        default_no_rope = [int((i + 1) % interval != 0) for i in range(self.num_hidden_layers)]
        self.no_rope_layers = self.no_rope_layers if self.no_rope_layers else default_no_rope
        if self.moe_layers is None:
            self.moe_layers = list(
                range(self.interleave_moe_layer_step - 1, self.num_hidden_layers, self.interleave_moe_layer_step)
            )
        if self.layer_types is None:
            self.layer_types = ["chunked_attention" if no_rope else "full_attention" for no_rope in self.no_rope_layers]

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer chunked/full attention mask details."""
        mapping = {
            layer_idx: AttnMaskDetail(
                mask_type=AttnMaskType.from_hf(layer_type),
                size=self.attention_chunk_size if layer_type == "chunked_attention" else self.max_position_embeddings,
                chunks=self.attention_chunk_size if layer_type == "chunked_attention" else None,
            )
            for layer_idx, layer_type in enumerate(self.layer_types)
        }
        return self._apply_loop_mask_details(mapping) or {}


@register_config("llama4")
class Llama4Config(CompositeVLMConfig):
    """Configuration for Llama 4 multimodal models."""

    model_type = "llama4"
    _text_config_cls = Llama4TextConfig
    _vision_config_cls = Llama4VisionConfig
    attribute_map: tp.ClassVar = {
        "image_token_id": "image_token_index",
        "boi_token_id": "boi_token_index",
        "eoi_token_id": "eoi_token_index",
    }
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "boi_token_index": 200080,
        "eoi_token_index": 200081,
        "image_token_index": 200092,
        "tie_word_embeddings": False,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        for key, cls, label in (
            ("vision_config", Llama4VisionConfig, "llama4 vision config"),
            ("text_config", Llama4TextConfig, "llama4 text config"),
        ):
            val = params[key]
            if val is None:
                logger.info(f"{key} is None, using default {label}")
            elif not isinstance(val, (dict, cls)):
                raise TypeError(f"{key} must be a dict, {cls.__name__}, or None; got {type(val).__name__}.")
        super()._prepare_init(params, kwargs)


__all__ = ["Llama4Config", "Llama4TextConfig", "Llama4VisionConfig"]
