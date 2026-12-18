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
import warnings

from easydel.infra.base_module import EasyDeLBaseConfig
from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import SchemaConfig


def _from_pretrained_subconfig(
    cls: type[EasyDeLBaseConfig],
    sub_key: str,
    pretrained_model_name_or_path: str,
    **kwargs: tp.Any,
) -> EasyDeLBaseConfig:
    cls._set_token_in_kwargs(kwargs)
    config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
    if config_dict.get("model_type") == "dbrx":
        config_dict = config_dict[sub_key]
    if "model_type" in config_dict and hasattr(cls, "model_type") and config_dict["model_type"] != cls.model_type:
        warnings.warn(
            f"You are using a model of type {config_dict['model_type']} to instantiate a model of type "
            f"{cls.model_type}. This is not supported for all configurations of models and can yield errors.",
            stacklevel=1,
        )
    return cls.from_dict(config_dict, **kwargs)


class DbrxAttentionConfig(SchemaConfig):
    """Attention sub-configuration for DBRX models."""

    _call_super_first = True
    _default_values: tp.ClassVar = {
        "attn_pdrop": 0,
        "clip_qkv": 8,
        "kv_n_heads": 1,
        "rope_theta": 10000.0,
    }

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: tp.Any) -> EasyDeLBaseConfig:
        """Load attention sub-config from a DBRX checkpoint or standalone config."""
        return _from_pretrained_subconfig(cls, "attn_config", pretrained_model_name_or_path, **kwargs)


class DbrxFFNConfig(SchemaConfig):
    """Feed-forward / MoE sub-configuration for DBRX models."""

    _call_super_first = True
    _default_values: tp.ClassVar = {
        "ffn_act_fn": None,
        "ffn_hidden_size": 3584,
        "moe_num_experts": 4,
        "moe_top_k": 1,
        "moe_jitter_eps": None,
        "moe_loss_weight": 0.01,
        "moe_normalize_expert_weights": 1.0,
        "uniform_expert_assignment": False,
    }

    def _finalize_config(self) -> None:
        if self.ffn_act_fn is None:
            self.ffn_act_fn = {"name": "silu"}

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: tp.Any) -> EasyDeLBaseConfig:
        """Load FFN sub-config from a DBRX checkpoint or standalone config."""
        return _from_pretrained_subconfig(cls, "ffn_config", pretrained_model_name_or_path, **kwargs)


@register_config("dbrx")
class DbrxConfig(SchemaConfig):
    """Configuration for DBRX Mixture-of-Experts models."""

    model_type: str = "dbrx"
    attribute_map: tp.ClassVar = {
        "num_attention_heads": "n_heads",
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layers",
        "max_position_embeddings": "max_seq_len",
    }
    _default_values: tp.ClassVar = {
        "d_model": 2048,
        "n_heads": 16,
        "n_layers": 24,
        "max_seq_len": 2048,
        "vocab_size": 32000,
        "resid_pdrop": 0.0,
        "emb_pdrop": 0.0,
        "attn_config": None,
        "ffn_config": None,
        "use_cache": True,
        "initializer_range": 0.02,
        "output_router_logits": False,
        "router_aux_loss_coef": 0.05,
        "gradient_checkpointing": EasyDeLGradientCheckPointers.NONE,
        "layer_types": None,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        attn_config = params["attn_config"]
        if attn_config is None:
            params["attn_config"] = DbrxAttentionConfig()
        elif isinstance(attn_config, dict):
            params["attn_config"] = DbrxAttentionConfig(**attn_config)

        ffn_config = params["ffn_config"]
        if ffn_config is None:
            params["ffn_config"] = DbrxFFNConfig()
        elif isinstance(ffn_config, dict):
            params["ffn_config"] = DbrxFFNConfig(**ffn_config)

        tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        if tie_word_embeddings:
            raise ValueError("tie_word_embeddings is not supported for Dbrx models.")
        kwargs["tie_word_embeddings"] = tie_word_embeddings
        kwargs.pop("num_key_value_heads", None)

    def _finalize_config(self) -> None:
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.n_layers
        if not hasattr(self.ffn_config, "hidden_size"):
            self.ffn_config.hidden_size = self.d_model
        self.rope_theta = getattr(self.attn_config, "rope_theta", 10000.0)
        self.rope_parameters = {"rope_type": "default", "rope_theta": self.rope_theta}

    @property
    def num_key_value_heads(self) -> int:
        """Number of KV heads delegated to ``attn_config.kv_n_heads``."""
        return self.attn_config.kv_n_heads


__all__ = ["DbrxAttentionConfig", "DbrxConfig", "DbrxFFNConfig"]
