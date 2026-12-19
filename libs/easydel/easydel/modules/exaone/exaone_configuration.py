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

"""Configuration class for the EXAONE decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("exaone")
class ExaoneConfig(TextDecoderConfig):
    """Configuration for the EXAONE-3.x decoder architecture."""

    model_type: str = "exaone"
    attribute_map: tp.ClassVar = {"num_hidden_layers": "num_layers"}
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=(
            "num_hidden_layers",
            "head_dim",
            "hidden_act",
            "rms_norm_eps",
            "attention_bias",
            "mlp_bias",
            "sliding_window",
        ),
        vocab_size=102400,
        hidden_size=2048,
        intermediate_size=14336,
        num_layers=32,
        num_key_value_heads=8,
        activation_function="silu",
        layer_norm_epsilon=1e-5,
        embed_dropout=0.0,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        bits=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        num_hidden_layers = kwargs.pop("num_hidden_layers", None)
        if num_hidden_layers is not None:
            params["num_layers"] = num_hidden_layers

    def _finalize_config(self) -> None:
        self.num_hidden_layers = self.num_layers
        self._resolve_num_key_value_heads()
        if not self.intermediate_size:
            self.intermediate_size = self.hidden_size * 4
        self._resolve_layer_types(pattern="full")
