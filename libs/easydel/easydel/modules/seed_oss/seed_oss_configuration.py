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

"""Configuration class for the Seed-OSS decoder-only language model."""

from __future__ import annotations

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("seed_oss")
class SeedOssConfig(TextDecoderConfig):
    """Configuration for Seed-OSS decoder models with configurable output bias and residual dropout."""

    model_type = "seed_oss"
    _keyword_only_init = True
    _empty_mask_details_when_unset = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=200704,
        hidden_size=7168,
        intermediate_size=20480,
        num_hidden_layers=36,
        num_attention_heads=56,
        head_dim=128,
        max_position_embeddings=131072,
        rms_norm_eps=1.0e-5,
        rope_theta=1_000_000.0,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        use_sliding_window=False,
        sliding_window=None,
        max_window_layers=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        gradient_checkpointing_targets=None,
        scan_layers=False,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        bits=None,
        attention_bias=True,
        attention_out_bias=False,
        residual_dropout=0.1,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim()
        if self.max_window_layers is None:
            self.max_window_layers = self.num_hidden_layers
        if self.rope_scaling is not None:
            self.rope_scaling = dict(self.rope_scaling)
            self._normalize_rope_scaling_type()
        self.gradient_checkpointing_targets = self.gradient_checkpointing_targets or ()
        self._resolve_layer_types(
            pattern="window_prefix",
            use_sliding_window=self.use_sliding_window and self.sliding_window is not None,
            max_window_layers=self.max_window_layers,
        )


__all__ = ["SeedOssConfig"]
