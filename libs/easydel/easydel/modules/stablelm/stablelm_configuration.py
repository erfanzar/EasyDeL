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

"""Configuration class for the StableLM decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("stablelm")
class StableLmConfig(TextDecoderConfig):
    """Configuration for StableLM models with partial RoPE and optional parallel residuals."""

    model_type: str = "stablelm"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("head_dim", "rms_norm_eps", "attention_bias", "mlp_bias", "sliding_window", "pad_token_id"),
        vocab_size=50304,
        intermediate_size=6912,
        hidden_size=2560,
        num_key_value_heads=32,
        max_position_embeddings=4096,
        layer_norm_eps=1.0e-5,
        rope_theta=10_000,
        use_qkv_bias=False,
        qk_layernorm=False,
        use_parallel_residual=False,
        hidden_dropout=0.0,
        partial_rotary_factor=0.25,
        bos_token_id=0,
        eos_token_id=0,
        bits=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_layer_types(pattern="full")
