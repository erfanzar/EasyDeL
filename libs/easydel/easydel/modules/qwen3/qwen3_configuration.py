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

"""Configuration class for the Qwen3 decoder-only language model."""

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("qwen3")
class Qwen3Config(TextDecoderConfig):
    """Configuration for the Qwen3 architecture with GQA, QK-norm, and optional sliding window."""

    model_type = "qwen3"
    _empty_mask_details_when_unset = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("mlp_bias", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=151936,
        intermediate_size=22016,
        num_key_value_heads=32,
        head_dim=128,
        max_position_embeddings=32768,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=28,
    )

    def _finalize_config(self) -> None:
        if not self.use_sliding_window:
            self.sliding_window = None
        self._resolve_num_key_value_heads()
        self._resolve_layer_types(
            pattern="window_suffix",
            use_sliding_window=self.use_sliding_window,
            max_window_layers=self.max_window_layers,
        )
        self._normalize_rope_scaling_type()


__all__ = ["Qwen3Config"]
