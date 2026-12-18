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
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import (
    CompositeVLMConfig,
    MoEDecoderConfig,
    SchemaConfig,
    TextDecoderConfig,
    VisionEncoderConfig,
)


@register_config("qwen3_omni_moe_audio_encoder")
class Qwen3OmniMoeAudioEncoderConfig(SchemaConfig):
    """Configuration for the Qwen3-Omni-MoE audio encoder."""

    model_type = "qwen3_omni_moe_audio_encoder"
    base_config_key = "audio_config"
    _call_super_first = True
    _default_values: tp.ClassVar = {
        "num_mel_bins": 128,
        "encoder_layers": 32,
        "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120,
        "d_model": 1280,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_function": "gelu",
        "activation_dropout": 0.0,
        "scale_embedding": False,
        "initializer_range": 0.02,
        "max_source_positions": 1500,
        "n_window": 100,
        "output_dim": 3584,
        "n_window_infer": 400,
        "conv_chunksize": 500,
        "downsample_hidden_size": 480,
    }

    def _finalize_config(self) -> None:
        self.num_hidden_layers = self.encoder_layers


Qwen3OmniMoeAudioConfig = Qwen3OmniMoeAudioEncoderConfig


@register_config("qwen3_omni_moe_vision_encoder")
class Qwen3OmniMoeVisionEncoderConfig(VisionEncoderConfig):
    """Configuration for the Qwen3-Omni-MoE vision encoder."""

    model_type = "qwen3_omni_moe_vision_encoder"
    default_rope_type = "axial"
    base_config_key = "vision_config"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=(
            "num_hidden_layers",
            "num_attention_heads",
            "num_channels",
            "image_size",
            "layer_norm_eps",
            "attention_dropout",
        ),
        depth=27,
        hidden_size=1152,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=3584,
        num_position_embeddings=2304,
        deepstack_visual_indexes=None,
    )

    def _finalize_config(self) -> None:
        if self.deepstack_visual_indexes is None:
            self.deepstack_visual_indexes = [8, 16, 24]


Qwen3OmniMoeVisionConfig = Qwen3OmniMoeVisionEncoderConfig


@register_config("qwen3_omni_moe_text")
class Qwen3OmniMoeTextConfig(MoEDecoderConfig):
    """Configuration for the Qwen3-Omni-MoE Thinker MoE text decoder."""

    model_type = "qwen3_omni_moe_text"
    base_config_key = "text_config"
    _call_super_first = True
    _default_values = MoEDecoderConfig.schema(
        _exclude=("mlp_bias", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=151936,
        hidden_size=3584,
        intermediate_size=18944,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        max_position_embeddings=32768,
        rope_theta=1000000.0,
        use_sliding_window=False,
        max_window_layers=28,
        moe_intermediate_size=768,
        num_experts_per_tok=8,
        num_experts=128,
        norm_topk_prob=True,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if "num_local_experts" in kwargs:
            params["num_experts"] = kwargs.pop("num_local_experts")
        self._raw_rope_scaling = params["rope_scaling"]

    def _finalize_config(self) -> None:
        raw_rope_scaling = self._raw_rope_scaling
        del self._raw_rope_scaling
        self._resolve_head_dim(falsy_fallback=True)
        self.sliding_window = self.sliding_window if self.use_sliding_window else None
        self.mlp_only_layers = [] if self.mlp_only_layers is None else self.mlp_only_layers
        self._resolve_layer_types(pattern="window_suffix")

        if raw_rope_scaling is None and "mrope_section" not in (self.rope_scaling or {}):
            half_dim = self.head_dim // 2
            spatial = half_dim * 20 // 64
            self.rope_scaling = {
                "type": "mrope",
                "rope_type": "mrope",
                "mrope_section": [half_dim - 2 * spatial, spatial, spatial],
                "mrope_interleaved": True,
            }
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            rtype = self.rope_scaling["type"]
            if rtype == "mrope" or ("mrope_section" in self.rope_scaling and rtype == "default"):
                self.rope_scaling["type"] = "mrope"
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return sliding-window mask details for layers at or above ``max_window_layers``."""
        mapping: dict[int, AttnMaskDetail] = {}
        if self.sliding_window is not None and self.use_sliding_window:
            for layer_idx in range(self.num_hidden_layers):
                if layer_idx >= self.max_window_layers:
                    mapping[layer_idx] = AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=self.sliding_window)
        return self._apply_loop_mask_details(mapping) or {}


@register_config("qwen3_omni_moe_thinker")
class Qwen3OmniMoeThinkerConfig(CompositeVLMConfig):
    """Configuration for the Qwen3-Omni-MoE Thinker multimodal stack."""

    model_type = "qwen3_omni_moe_thinker"
    _call_super_first = True
    sub_configs: tp.ClassVar = {
        "audio_config": Qwen3OmniMoeAudioEncoderConfig,
        "vision_config": Qwen3OmniMoeVisionEncoderConfig,
        "text_config": Qwen3OmniMoeTextConfig,
    }
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "audio_config": None,
        "vision_config": None,
        "text_config": None,
        "audio_token_id": 151646,
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "position_id_per_seconds": 25,
        "audio_start_token_id": 151647,
        "user_token_id": 872,
        "initializer_range": 0.02,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["text_config"] is None:
            params["text_config"] = Qwen3OmniMoeTextConfig(**kwargs)
        super()._prepare_init(params, kwargs)

    def _finalize_config(self) -> None:
        if not hasattr(self, "rope_theta"):
            self.rope_theta = self.text_config.rope_theta
        if not hasattr(self, "rope_scaling"):
            self.rope_scaling = getattr(self.text_config, "rope_scaling", None)

    def get_text_config(self, decoder: bool = True) -> Qwen3OmniMoeTextConfig:
        del decoder
        return getattr(self, "text_config", None) or Qwen3OmniMoeTextConfig()


@register_config("qwen3_omni_moe_talker_code_predictor")
class Qwen3OmniMoeTalkerCodePredictorConfig(TextDecoderConfig):
    """Configuration for the Qwen3-Omni-MoE Talker multi-codebook predictor."""

    model_type = "qwen3_omni_moe_talker_code_predictor"
    base_config_key = "code_predictor_config"
    _call_super_first = True
    _default_values = TextDecoderConfig.schema(
        _exclude=("mlp_bias", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=2048,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=5,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        num_code_groups=32,
    )

    def _finalize_config(self) -> None:
        self._resolve_layer_types(pattern="full")
        self._normalize_rope_scaling_type()


@register_config("qwen3_omni_moe_talker_text")
class Qwen3OmniMoeTalkerTextConfig(MoEDecoderConfig):
    """Configuration for the Qwen3-Omni-MoE Talker MoE text decoder."""

    model_type = "qwen3_omni_moe_talker_text"
    base_config_key = "text_config"
    _call_super_first = True
    _default_values = MoEDecoderConfig.schema(
        _exclude=("mlp_bias", "layer_types", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=3072,
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=20,
        num_attention_heads=16,
        num_key_value_heads=2,
        max_position_embeddings=32768,
        moe_intermediate_size=384,
        num_experts_per_tok=8,
        num_experts=128,
        shared_expert_intermediate_size=2048,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if "num_local_experts" in kwargs:
            params["num_experts"] = kwargs.pop("num_local_experts")

    def _finalize_config(self) -> None:
        self._resolve_head_dim(falsy_fallback=True)
        self.mlp_only_layers = [] if self.mlp_only_layers is None else self.mlp_only_layers
        self._normalize_rope_scaling_type()


@register_config("qwen3_omni_moe_talker")
class Qwen3OmniMoeTalkerConfig(CompositeVLMConfig):
    """Configuration for the Qwen3-Omni-MoE Talker speech synthesis stack."""

    model_type = "qwen3_omni_moe_talker"
    _call_super_first = True
    _subconfig_loop_keys: tp.ClassVar[frozenset[str]] = frozenset({"text_config", "code_predictor_config"})
    sub_configs: tp.ClassVar = {
        "code_predictor_config": Qwen3OmniMoeTalkerCodePredictorConfig,
        "text_config": Qwen3OmniMoeTalkerTextConfig,
    }
    _default_values: tp.ClassVar = {
        "code_predictor_config": None,
        "text_config": None,
        "num_code_groups": 32,
        "thinker_hidden_size": 2048,
        "codec_eos_token_id": 4198,
        "accept_hidden_layer": 18,
        "codec_nothink_id": 4203,
        "codec_think_bos_id": 4204,
        "codec_think_eos_id": 4205,
        "codec_pad_id": 4196,
        "codec_bos_id": 4197,
        "audio_token_id": 151646,
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "position_id_per_seconds": 25,
        "audio_start_token_id": 151669,
        "speaker_id": None,
        "spatial_merge_size": 2,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["code_predictor_config"] is None:
            params["code_predictor_config"] = Qwen3OmniMoeTalkerCodePredictorConfig(**kwargs)
        if params["text_config"] is None:
            params["text_config"] = Qwen3OmniMoeTalkerTextConfig(**kwargs)
        super()._prepare_init(params, kwargs)


@register_config("qwen3_omni_moe_code2wav")
class Qwen3OmniMoeCode2WavConfig(TextDecoderConfig):
    """Configuration for the Qwen3-Omni-MoE Code2Wav vocoder."""

    model_type = "qwen3_omni_moe_code2wav"
    base_config_key = "code2wav_config"
    _call_super_first = True
    _default_values = TextDecoderConfig.schema(
        _exclude=(
            "vocab_size",
            "initializer_range",
            "use_cache",
            "tie_word_embeddings",
            "rope_scaling",
            "mlp_bias",
            "layer_types",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
        ),
        codebook_size=2048,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=8,
        num_attention_heads=16,
        num_key_value_heads=16,
        max_position_embeddings=8000,
        rms_norm_eps=1e-5,
        sliding_window=72,
        layer_scale_initial_scale=0.01,
        num_quantizers=16,
        upsample_rates=(8, 5, 4, 3),
        upsampling_ratios=(2, 2),
        decoder_dim=1536,
    )

    def _finalize_config(self) -> None:
        self._resolve_head_dim(falsy_fallback=True)

    @property
    def layer_types(self) -> list[str]:
        return ["sliding_attention"] * self.num_hidden_layers


@register_config("qwen3_omni_moe")
class Qwen3OmniMoeConfig(CompositeVLMConfig):
    """Top-level configuration for Qwen3-Omni-MoE (Thinker + Talker + Code2Wav)."""

    model_type = "qwen3_omni_moe"
    _call_super_first = True
    _subconfig_loop_keys: tp.ClassVar[frozenset[str]] = frozenset({"thinker_config"})
    sub_configs: tp.ClassVar = {
        "thinker_config": Qwen3OmniMoeThinkerConfig,
        "talker_config": Qwen3OmniMoeTalkerConfig,
        "code2wav_config": Qwen3OmniMoeCode2WavConfig,
    }
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "thinker_config": None,
        "talker_config": None,
        "code2wav_config": None,
        "enable_audio_output": True,
        "im_start_token_id": 151644,
        "im_end_token_id": 151645,
        "tts_pad_token_id": 151671,
        "tts_bos_token_id": 151672,
        "tts_eos_token_id": 151673,
        "system_token_id": 8948,
        "user_token_id": 872,
        "assistant_token_id": 77091,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        for key in ("thinker_config", "talker_config", "code2wav_config"):
            if params[key] is None:
                params[key] = {}
        super()._prepare_init(params, kwargs)

    def get_text_config(self, decoder: bool = True) -> Qwen3OmniMoeTextConfig:
        thinker_config = getattr(self, "thinker_config", None)
        if thinker_config is None:
            return Qwen3OmniMoeTextConfig()
        return thinker_config.get_text_config(decoder)


__all__ = [
    "Qwen3OmniMoeAudioConfig",
    "Qwen3OmniMoeAudioEncoderConfig",
    "Qwen3OmniMoeCode2WavConfig",
    "Qwen3OmniMoeConfig",
    "Qwen3OmniMoeTalkerCodePredictorConfig",
    "Qwen3OmniMoeTalkerConfig",
    "Qwen3OmniMoeTalkerTextConfig",
    "Qwen3OmniMoeTextConfig",
    "Qwen3OmniMoeThinkerConfig",
    "Qwen3OmniMoeVisionConfig",
    "Qwen3OmniMoeVisionEncoderConfig",
]
