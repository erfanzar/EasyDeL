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

"""Configuration class for the Qwen2 decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("qwen2")
class Qwen2Config(TextDecoderConfig):
    """Configuration for Qwen2 / Qwen2.5 decoder models."""

    model_type: str = "qwen2"
    _empty_mask_details_when_unset = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("head_dim", "mlp_bias", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=151936,
        intermediate_size=22016,
        num_key_value_heads=32,
        max_position_embeddings=32768,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=28,
        attention_bias=True,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        fcm_min_ratio=0.0,
        fcm_max_ratio=0.0,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        number_rep_kv=1,
        bits=None,
        scan_layers=False,
    )

    def _finalize_config(self) -> None:
        if not self.use_sliding_window:
            self.sliding_window = None
        self._resolve_num_key_value_heads()
        self.head_dim = self.hidden_size // self.num_attention_heads
        self._resolve_layer_types(
            pattern="window_suffix",
            use_sliding_window=self.use_sliding_window,
            max_window_layers=self.max_window_layers,
        )
        self._normalize_rope_scaling_type()
