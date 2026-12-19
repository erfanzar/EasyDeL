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

"""Configuration class for the OPT decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("opt")
class OPTConfig(TextDecoderConfig):
    """Configuration for Meta's Open Pre-trained Transformer (OPT) models."""

    model_type: str = "opt"
    attribute_map: tp.ClassVar = {"intermediate_size": "ffn_dim"}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _call_super_first = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _only=(
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "max_position_embeddings",
            "attention_dropout",
            "num_attention_heads",
            "use_cache",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
            "layer_types",
        ),
        vocab_size=50272,
        hidden_size=768,
        num_hidden_layers=12,
        ffn_dim=3072,
        do_layer_norm_before=True,
        _remove_final_layer_norm=False,
        word_embed_proj_dim=None,
        dropout=0.1,
        num_attention_heads=12,
        activation_function="relu",
        layerdrop=0.0,
        init_std=0.02,
        pad_token_id=1,
        bos_token_id=2,
        enable_bias=True,
        layer_norm_elementwise_affine=True,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )

    def _finalize_config(self) -> None:
        if self.word_embed_proj_dim is None:
            self.word_embed_proj_dim = self.hidden_size
        self.from_pt = False
        self._resolve_layer_types(pattern="full")
