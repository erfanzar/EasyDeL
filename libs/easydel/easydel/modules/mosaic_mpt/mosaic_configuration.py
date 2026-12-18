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

from easydel.infra.base_module import EasyDeLBaseConfig
from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import SchemaConfig


class MptAttentionConfig(SchemaConfig):
    """Attention sub-configuration for MosaicML MPT models."""

    _call_super_first = True
    _default_values: tp.ClassVar = {
        "attn_type": "multihead_attention",
        "attn_pdrop": 0,
        "attn_impl": "torch",
        "clip_qkv": None,
        "softmax_scale": None,
        "prefix_lm": False,
        "qk_ln": False,
        "attn_uses_sequence_id": False,
        "alibi": True,
        "alibi_bias_max": 8,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del params
        kwargs.clear()

    def _finalize_config(self) -> None:
        if self.attn_type not in ("multihead_attention", "multiquery_attention"):
            raise ValueError(
                f"`attn_type` has to be either `multihead_attention` or `multiquery_attention`. "
                f"Received: {self.attn_type}"
            )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs) -> EasyDeLBaseConfig:
        """Load attention sub-config from an MPT checkpoint or standalone config."""
        cls._set_token_in_kwargs(kwargs)
        config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
        if config_dict.get("model_type") == "mpt":
            config_dict = config_dict["attn_config"]
        return cls.from_dict(config_dict, **kwargs)


@register_config("mpt")
class MptConfig(SchemaConfig):
    """Configuration for MosaicML MPT models."""

    model_type = "mpt"
    attribute_map: tp.ClassVar = {
        "num_attention_heads": "n_heads",
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layers",
        "max_position_embeddings": "max_seq_len",
        "tie_word_embeddings": "use_lm_head",
    }
    _default_values: tp.ClassVar = {
        "d_model": 2048,
        "n_heads": 16,
        "n_layers": 24,
        "expansion_ratio": 4,
        "max_seq_len": 2048,
        "vocab_size": 50368,
        "resid_prob_drop": 0.0,
        "layer_norm_epsilon": 1e-5,
        "emb_prob_drop": 0.0,
        "learned_pos_emb": True,
        "attn_config": None,
        "init_device": "cpu",
        "logit_scale": None,
        "no_bias": True,
        "verbose": 0,
        "embedding_fraction": 1.0,
        "norm_type": "low_precision_layernorm",
        "use_cache": False,
        "initializer_range": 0.02,
        "alibi": True,
        "use_bias": False,
        "act_fn": "gelu",
        "qk_ln": False,
        "use_lm_head": True,
        "use_norm_bias": False,
        "gradient_checkpointing": EasyDeLGradientCheckPointers.NONE,
        "bits": None,
        "layer_types": None,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        attn_config = params["attn_config"]
        if attn_config is None:
            params["attn_config"] = MptAttentionConfig(**kwargs)
        elif isinstance(attn_config, dict):
            params["attn_config"] = MptAttentionConfig(**(attn_config | kwargs))

    def _finalize_config(self) -> None:
        self.num_key_value_heads = 1 if self.attn_config.attn_type == "multiquery_attention" else self.n_heads
        self.from_pt = False
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.n_layers


__all__ = ["MptAttentionConfig", "MptConfig"]
