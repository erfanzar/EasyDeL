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

"""Configuration class for the DSpark speculative drafter."""

from __future__ import annotations

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig
from easydel.modules._drafting import validate_target_layer_ids


@register_config("dspark")
class DSparkConfig(TextDecoderConfig):
    """Configuration for DSpark block-diffusion speculative decoding drafters."""

    model_type = "dspark"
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
        num_hidden_layers=5,
        num_draft_layers=None,
        num_key_value_heads=32,
        head_dim=128,
        max_position_embeddings=32768,
        target_layer_ids=(1, 9, 17, 25, 33),
        target_num_hidden_layers=None,
        block_size=7,
        mask_token_id=None,
        num_anchors=512,
        markov_rank=256,
        markov_head_type="vanilla",
        confidence_head_alpha=1.0,
        confidence_head_with_markov=True,
        loss_decay_gamma=4.0,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        freeze_embeddings_and_lm_head=False,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        num_draft = params.pop("num_draft_layers")
        if num_draft is not None:
            params["num_hidden_layers"] = int(num_draft)

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("`num_attention_heads` must be divisible by `num_key_value_heads`.")
        if self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError("`num_attention_heads * head_dim` must equal `hidden_size`.")
        if int(self.block_size) < 1:
            raise ValueError("`block_size` must be >= 1.")
        if int(self.num_anchors) < 1:
            raise ValueError("`num_anchors` must be >= 1.")
        if int(self.markov_rank) < 0:
            raise ValueError("`markov_rank` must be >= 0.")
        self.markov_head_type = str(self.markov_head_type).lower()
        if int(self.markov_rank) > 0 and self.markov_head_type not in {"vanilla", "gated", "rnn"}:
            raise ValueError("`markov_head_type` must be one of 'vanilla', 'gated', or 'rnn'.")
        if float(self.confidence_head_alpha) > 0.0 and self.confidence_head_with_markov and int(self.markov_rank) <= 0:
            raise ValueError("`confidence_head_with_markov=True` requires `markov_rank > 0`.")

        for int_attr in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "block_size",
            "num_anchors",
            "markov_rank",
        ):
            setattr(self, int_attr, int(getattr(self, int_attr)))
        for float_attr in (
            "initializer_range",
            "rms_norm_eps",
            "attention_dropout",
            "rope_theta",
            "confidence_head_alpha",
            "loss_decay_gamma",
            "ce_loss_alpha",
            "l1_loss_alpha",
        ):
            setattr(self, float_attr, float(getattr(self, float_attr)))
        self.attention_bias = bool(self.attention_bias)
        self.confidence_head_with_markov = bool(self.confidence_head_with_markov)
        self.freeze_embeddings_and_lm_head = bool(self.freeze_embeddings_and_lm_head)
        self.target_hidden_size = int(self.target_hidden_size or self.hidden_size)
        self.target_layer_ids = validate_target_layer_ids(self.target_layer_ids, allow_embedding=True)
        self.target_num_hidden_layers = (
            int(self.target_num_hidden_layers) if self.target_num_hidden_layers is not None else None
        )
        self.mask_token_id = int(self.mask_token_id) if self.mask_token_id is not None else self.vocab_size - 1
        self.enable_confidence_head = self.confidence_head_alpha > 0.0


__all__ = ("DSparkConfig",)
