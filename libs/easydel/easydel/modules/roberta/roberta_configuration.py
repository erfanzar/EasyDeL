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

"""Configuration class for the RoBERTa encoder language model."""

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("roberta")
class RobertaConfig(TextDecoderConfig):
    """Configuration for RoBERTa bidirectional encoder models."""

    model_type: str = "roberta"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _only=(
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
            "hidden_act",
            "max_position_embeddings",
            "initializer_range",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
            "use_cache",
            "layer_types",
        ),
        vocab_size=50265,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=514,
        type_vocab_size=1,
        layer_norm_eps=1e-5,
        pad_token_id=1,
        bos_token_id=0,
        position_embedding_type="absolute",
        classifier_dropout=None,
        gradient_checkpointing="nothing_saveable",
    )

    def _finalize_config(self) -> None:
        self._resolve_layer_types(pattern="full")
