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

"""Configuration class for the EXAONE-4 hybrid attention language model."""

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig, validate_rope_scaling_dict


@register_config("exaone4")
class Exaone4Config(TextDecoderConfig):
    """Configuration for EXAONE-4 with sliding/full hybrid attention and RoPE scaling."""

    model_type = "exaone4"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("head_dim", "attention_bias", "mlp_bias"),
        vocab_size=102400,
        intermediate_size=16384,
        rms_norm_eps=1e-5,
        pad_token_id=1,
        bos_token_id=0,
        sliding_window=4096,
        sliding_window_pattern=4,
    )

    def _finalize_config(self) -> None:
        self._rope_scaling_validation()
        self._resolve_num_key_value_heads()
        self.head_dim = self.hidden_size // self.num_attention_heads
        pattern = 0 if self.sliding_window is None else self.sliding_window_pattern
        if self.layer_types is None:
            if pattern == 0:
                self.layer_types = ["full_attention"] * self.num_hidden_layers
            else:
                self._resolve_layer_types(pattern="every_n", sliding_pattern=pattern)
        self._validate_layer_types()

    def _rope_scaling_validation(self) -> None:
        """Validate and normalize ``rope_scaling`` for EXAONE-4."""
        self.rope_scaling = validate_rope_scaling_dict(
            self.rope_scaling,
            allowed_types=("linear", "dynamic", "yarn", "llama3"),
            strict_gt=False,
            default_factor=1.0,
            normalize_keys=True,
        )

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
