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

"""Configuration class for the OLMo decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("olmo")
class OlmoConfig(TextDecoderConfig):
    """Configuration for the OLMo-1 decoder architecture."""

    model_type = "olmo"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("rms_norm_eps", "mlp_bias", "sliding_window"),
        vocab_size=50304,
        pad_token_id=1,
        bos_token_id=None,
        eos_token_id=50279,
        clip_qkv=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        bits=None,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim(falsy_fallback=True)
        self._resolve_layer_types(pattern="full")
