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

"""Configuration class for the SmolLM3 hybrid NoPE/RoPE language model."""

import math
import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig, validate_rope_scaling_dict

_HF_DEFAULT_KV_HEADS = 4
_DEFAULT_KV_HEADS = object()


@register_config("smollm3")
class SmolLM3Config(TextDecoderConfig):
    """Configuration for SmolLM3 with NoPE layer intervals and RoPE scaling."""

    model_type = "smollm3"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("head_dim",),
        vocab_size=128256,
        hidden_size=2048,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=_DEFAULT_KV_HEADS,
        max_position_embeddings=32768,
        pad_token_id=128004,
        bos_token_id=128000,
        eos_token_id=128001,
        tie_word_embeddings=True,
        rope_theta=2000000.0,
        use_sliding_window=False,
        no_rope_layers=None,
        no_rope_layer_interval=4,
    )

    def _finalize_config(self) -> None:
        self._rope_scaling_validation()
        kv = self.num_key_value_heads
        if kv is _DEFAULT_KV_HEADS:
            kv = math.gcd(_HF_DEFAULT_KV_HEADS, self.num_attention_heads)
        elif kv is None:
            kv = self.num_attention_heads
        elif kv <= 0 or self.num_attention_heads % kv != 0:
            raise ValueError(
                f"num_key_value_heads ({kv}) must be positive and divide "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        self.num_key_value_heads = kv
        self.head_dim = self.hidden_size // self.num_attention_heads

        if self.no_rope_layers is None:
            self.no_rope_layers = [
                int((i + 1) % self.no_rope_layer_interval != 0) for i in range(self.num_hidden_layers)
            ]
        if self.layer_types is None:
            self.layer_types = [
                (
                    "sliding_attention"
                    if (self.use_sliding_window and self.sliding_window is not None and not self.no_rope_layers[i])
                    else "full_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        self._validate_no_rope_layers()
        self._validate_layer_types()

    def _rope_scaling_validation(self) -> None:
        """Validate and normalize ``rope_scaling`` for SmolLM3."""
        self.rope_scaling = validate_rope_scaling_dict(
            self.rope_scaling,
            allowed_types=("linear", "dynamic", "yarn", "llama3"),
            strict_gt=False,
            default_factor=1.0,
            normalize_keys=True,
        )

    def _validate_no_rope_layers(self) -> None:
        if len(self.no_rope_layers) != self.num_hidden_layers:
            raise ValueError(
                f"`no_rope_layers` must have length equal to `num_hidden_layers` ({self.num_hidden_layers}), "
                f"got {len(self.no_rope_layers)}"
            )
        for idx, use_rope in enumerate(self.no_rope_layers):
            if use_rope not in {0, 1}:
                raise ValueError(f"`no_rope_layers[{idx}]` must be 0 or 1, got {use_rope}")

    def _validate_layer_types(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`layer_types` must have length equal to `num_hidden_layers` ({self.num_hidden_layers}), "
                f"got {len(self.layer_types)}"
            )
        valid_types = {"sliding_attention", "full_attention"}
        for idx, layer_type in enumerate(self.layer_types):
            if layer_type not in valid_types:
                raise ValueError(f"`layer_types[{idx}]` must be one of {valid_types}, got '{layer_type}'")
