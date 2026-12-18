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

"""Configuration class for the InternLM2 decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("internlm2")
class InternLM2Config(TextDecoderConfig):
    """Configuration for InternLM2 decoder models."""

    model_type: str = "internlm2"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("attention_bias", "mlp_bias", "sliding_window"),
        vocab_size=103168,
        pad_token_id=0,
        pretraining_tp=1,
        bias=True,
        rope_theta=10000,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        fcm_min_ratio=-1,
        fcm_max_ratio=-1,
        scan_mlp_chunk_size=1024,
        bits=None,
        scan_layers=False,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        self._orig_rope_scaling = params["rope_scaling"]

    def _finalize_config(self) -> None:
        self.num_key_value_heads = self.num_key_value_heads or self.num_attention_heads
        self._resolve_head_dim(falsy_fallback=True)
        self.attn_implementation = "eager"
        self._resolve_layer_types(pattern="full")

    def _post_super_init(self) -> None:
        rope_scaling = self._orig_rope_scaling
        del self._orig_rope_scaling
        if rope_scaling is None:
            object.__setattr__(self, "rope_parameters", None)
        elif isinstance(rope_scaling, dict):
            legacy = dict(rope_scaling)
            if "rope_type" in legacy and "type" not in legacy:
                legacy["type"] = legacy["rope_type"]
            object.__setattr__(self, "rope_parameters", legacy)
