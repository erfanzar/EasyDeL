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

"""Configuration class for the Phi decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("phi")
class PhiConfig(TextDecoderConfig):
    """Configuration for Phi-1/1.5/2 decoder models with partial RoPE and parallel attention/MLP."""

    model_type: str = "phi"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("head_dim", "rms_norm_eps", "attention_bias", "mlp_bias", "sliding_window", "pad_token_id"),
        vocab_size=51200,
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=24,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        hidden_act="gelu_new",
        layer_norm_eps=1e-5,
        partial_rotary_factor=0.5,
        qk_layernorm=False,
        bits=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self.head_dim = self.hidden_size // self.num_attention_heads
        self._resolve_layer_types(pattern="full")
