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

"""Configuration class for the EAGLE-3 speculative drafter."""

from __future__ import annotations

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig
from easydel.modules._drafting import validate_target_layer_ids


@register_config("eagle3")
class Eagle3Config(TextDecoderConfig):
    """Configuration for EAGLE-3 speculative decoding drafters."""

    model_type = "eagle3"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=(
            "use_cache",
            "mlp_bias",
            "sliding_window",
            "layer_types",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
        ),
        vocab_size=151936,
        target_hidden_size=None,
        intermediate_size=22016,
        num_hidden_layers=1,
        draft_num_hidden_layers=None,
        num_key_value_heads=32,
        head_dim=128,
        max_position_embeddings=32768,
        target_layer_ids=(1, 9, 17, 25, 33),
        ttt_length=7,
        step_loss_decay=0.8,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        draft_layers = params.pop("draft_num_hidden_layers")
        if draft_layers is not None:
            params["num_hidden_layers"] = int(draft_layers)

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("`num_attention_heads` must be divisible by `num_key_value_heads`.")
        if self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError("`num_attention_heads * head_dim` must equal `hidden_size`.")
        if int(self.ttt_length) < 1:
            raise ValueError("`ttt_length` must be >= 1.")
        if float(self.step_loss_decay) <= 0.0:
            raise ValueError("`step_loss_decay` must be > 0.")

        for int_attr in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "ttt_length",
        ):
            setattr(self, int_attr, int(getattr(self, int_attr)))
        for float_attr in ("initializer_range", "rms_norm_eps", "attention_dropout", "rope_theta", "step_loss_decay"):
            setattr(self, float_attr, float(getattr(self, float_attr)))
        self.attention_bias = bool(self.attention_bias)
        self.target_hidden_size = int(self.target_hidden_size or self.hidden_size)
        self.target_layer_ids = validate_target_layer_ids(self.target_layer_ids, allow_embedding=False, expected_count=5)


__all__ = ("Eagle3Config",)
