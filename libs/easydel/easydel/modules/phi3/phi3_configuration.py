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

"""Configuration class for the Phi-3 decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("phi3")
class Phi3Config(TextDecoderConfig):
    """Configuration for Phi-3 decoder models with LongRoPE and optional sliding window."""

    model_type: str = "phi3"
    _empty_mask_details_when_unset = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("head_dim", "attention_bias", "mlp_bias"),
        vocab_size=32064,
        hidden_size=3072,
        intermediate_size=8192,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        max_position_embeddings=4096,
        original_max_position_embeddings=4096,
        rms_norm_eps=1e-5,
        partial_rotary_factor=1.0,
        eos_token_id=32000,
        pad_token_id=32000,
        bits=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._rope_scaling_validation()
        self.head_dim = self.hidden_size // self.num_attention_heads
        self._resolve_layer_types(pattern="sliding")

    def _rope_scaling_validation(self) -> None:
        """Normalize legacy ``"su"`` / ``"yarn"`` scaling aliases to ``"longrope"``."""
        if self.rope_scaling is None:
            return
        if self.rope_scaling.get("type") in ("su", "yarn"):
            self.rope_scaling["type"] = "longrope"
            self.rope_scaling["rope_type"] = "longrope"
