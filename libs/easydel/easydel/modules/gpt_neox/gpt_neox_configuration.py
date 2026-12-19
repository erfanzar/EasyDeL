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

"""Configuration class for the GPT-NeoX decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("gpt_neox")
class GPTNeoXConfig(TextDecoderConfig):
    """Configuration for GPT-NeoX models with parallel residuals and fractional RoPE."""

    model_type: str = "gpt_neox"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=(
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "rope_theta",
            "mlp_bias",
            "sliding_window",
            "pad_token_id",
        ),
        vocab_size=50432,
        hidden_size=6144,
        num_hidden_layers=44,
        num_attention_heads=64,
        intermediate_size=24576,
        hidden_act="gelu",
        rotary_pct=0.25,
        rotary_emb_base=10000,
        hidden_dropout=0.0,
        classifier_dropout=0.1,
        layer_norm_eps=1e-5,
        bos_token_id=0,
        use_parallel_residual=True,
        attention_bias=True,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = kwargs.get("rope_parameters")
        if isinstance(rope_parameters, dict):
            params["rotary_emb_base"] = rope_parameters.get("rope_theta", params["rotary_emb_base"])
            params["rotary_pct"] = rope_parameters.get("partial_rotary_factor", params["rotary_pct"])

    def _finalize_config(self) -> None:
        self.rope_theta = self.rotary_emb_base
        self.from_pt = False
        self._resolve_layer_types(pattern="full")
