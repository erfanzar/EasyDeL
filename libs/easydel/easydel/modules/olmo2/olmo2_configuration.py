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

"""Configuration class for the OLMo-2 decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig, validate_rope_scaling_dict


@register_config("olmo2")
class Olmo2Config(TextDecoderConfig):
    """Configuration for OLMo-2 with QK-norm, post-layer RMSNorm, and RoPE scaling validation."""

    model_type = "olmo2"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _call_super_first = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("mlp_bias", "sliding_window"),
        vocab_size=50304,
        pad_token_id=1,
        bos_token_id=None,
        eos_token_id=50279,
        rms_norm_eps=1e-5,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        bits=None,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim(falsy_fallback=True)
        self._rope_scaling_validation()
        self._resolve_layer_types(pattern="full")
        self.validate_loop_config()

    def _rope_scaling_validation(self) -> None:
        """Validate ``rope_scaling`` against OLMo-2's allowed scaling types."""
        validated = validate_rope_scaling_dict(
            self.rope_scaling,
            allowed_types=("linear", "dynamic"),
            strict_gt=True,
            require_float=True,
            default_factor=None,
            normalize_keys=False,
        )
        if validated is None and self.rope_scaling is not None:
            self.rope_scaling = None
