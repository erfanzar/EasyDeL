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

"""Configuration class for the Cohere2 decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("cohere2")
class Cohere2Config(TextDecoderConfig):
    """Configuration for Cohere2 with interleaved sliding-window and global attention."""

    model_type: str = "cohere2"
    _empty_mask_details_when_unset = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("head_dim", "rms_norm_eps", "mlp_bias"),
        vocab_size=256000,
        hidden_size=8192,
        intermediate_size=22528,
        logit_scale=0.0625,
        num_hidden_layers=40,
        num_attention_heads=64,
        max_position_embeddings=8192,
        layer_norm_eps=1e-5,
        pad_token_id=0,
        bos_token_id=5,
        eos_token_id=255001,
        tie_word_embeddings=True,
        sliding_window=4096,
        sliding_window_pattern=4,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        bits=None,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self.head_dim = self.hidden_size // self.num_attention_heads
        self._resolve_layer_types(pattern="every_n", sliding_pattern=self.sliding_window_pattern)
