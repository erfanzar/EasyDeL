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

"""Configuration class for the Falcon decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("falcon")
class FalconConfig(TextDecoderConfig):
    """Configuration for Falcon models with multi-query/grouped-query attention and optional ALiBi."""

    model_type: str = "falcon"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _only=(
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "initializer_range",
            "use_cache",
            "attention_dropout",
            "max_position_embeddings",
            "rope_theta",
            "rope_scaling",
            "bos_token_id",
            "eos_token_id",
            "layer_types",
        ),
        vocab_size=65024,
        hidden_size=4544,
        num_attention_heads=71,
        num_ln_in_parallel_attn=None,
        layer_norm_epsilon=1e-5,
        hidden_dropout=0.0,
        num_kv_heads=None,
        alibi=False,
        new_decoder_architecture=False,
        multi_query=True,
        parallel_attn=True,
        bias=False,
        bos_token_id=11,
        eos_token_id=11,
        ffn_hidden_size=None,
        ff_factor=None,
        activation="gelu",
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        bits=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        n_embed = kwargs.pop("n_embed", None)
        if n_embed is not None:
            params["hidden_size"] = n_embed
        incoming_kv = kwargs.pop("num_key_value_heads", None)
        if params["num_kv_heads"] is None:
            if incoming_kv is not None and (params["new_decoder_architecture"] or not params["multi_query"]):
                params["num_kv_heads"] = incoming_kv
            else:
                params["num_kv_heads"] = params["num_attention_heads"]

    def _finalize_config(self) -> None:
        self.from_pt = False
        self.head_dim = self.hidden_size // self.num_attention_heads
        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = self.hidden_size * (4 if self.ff_factor is None else self.ff_factor)
        if self.ff_factor is None:
            self.ff_factor = self.ffn_hidden_size // self.hidden_size
        self._resolve_layer_types(pattern="full")

    @property
    def rotary(self) -> bool:
        """Whether rotary position embeddings are used (True when ALiBi is disabled)."""
        return not self.alibi

    @property
    def num_key_value_heads(self) -> int:
        """Effective KV-head count accounting for legacy MQA mode."""
        if self.multi_query and not self.new_decoder_architecture:
            return 1
        return self.num_kv_heads
