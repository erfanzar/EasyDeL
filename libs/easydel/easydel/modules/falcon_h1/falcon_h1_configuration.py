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

"""Configuration class for the Falcon-H1 parallel Transformer + Mamba2 hybrid model."""

from __future__ import annotations

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("falcon_h1")
class FalconH1Config(TextDecoderConfig):
    """Configuration for Falcon-H1 combining parallel Mamba2 SSM and GQA with MuP multipliers."""

    model_type: str = "falcon_h1"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("attention_bias", "mlp_bias", "sliding_window", "layer_types"),
        vocab_size=128_000,
        intermediate_size=14336,
        num_key_value_heads=8,
        rms_norm_eps=1e-5,
        num_logits_to_keep=1,
        pad_token_id=0,
        max_position_embeddings=8192,
        mamba_d_ssm=1024,
        mamba_n_heads=128,
        mamba_d_head="auto",
        mamba_n_groups=1,
        mamba_d_state=256,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_chunk_size=256,
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        mamba_norm_before_gate=True,
        mamba_rms_norm=False,
        time_step_min=0.001,
        time_step_max=0.1,
        time_step_limit=(0.0, float("inf")),
        projectors_bias=False,
        rope_parameters=None,
        rope_theta=100_000.0,
        lm_head_multiplier=1.0,
        embedding_multiplier=1.0,
        mlp_multipliers=None,
        key_multiplier=None,
        attention_out_multiplier=None,
        attention_in_multiplier=None,
        ssm_multipliers=None,
        ssm_in_multiplier=None,
        ssm_out_multiplier=None,
    )

    def _finalize_config(self) -> None:
        self.attention_bias = False
        self.mlp_bias = False
        self._resolve_num_key_value_heads()
        mamba_intermediate = self.mamba_expand * self.hidden_size if self.mamba_d_ssm is None else self.mamba_d_ssm
        if mamba_intermediate % self.mamba_n_heads != 0:
            raise ValueError("`mamba_n_heads` must divide `mamba_expand * hidden_size` (or `mamba_d_ssm`).")
        d_head = mamba_intermediate // self.mamba_n_heads if self.mamba_d_head == "auto" else self.mamba_d_head
        if int(d_head) * self.mamba_n_heads != mamba_intermediate:
            raise ValueError("The dimensions for the Mamba head state do not match the model intermediate size.")
        self.mamba_d_head = int(d_head)
        self.time_step_limit = tuple(self.time_step_limit) if self.time_step_limit is not None else None
        if self.mlp_multipliers is None:
            self.mlp_multipliers = [1.0, 1.0]
        if self.attention_out_multiplier is None:
            self.attention_out_multiplier = 1.0
        if self.attention_in_multiplier is None:
            self.attention_in_multiplier = 1.0
        if self.key_multiplier is None:
            self.key_multiplier = 1.0
        if self.ssm_multipliers is None:
            self.ssm_multipliers = [1.0, 1.0, 1.0, 1.0, 1.0]
        if self.ssm_in_multiplier is None:
            self.ssm_in_multiplier = 1.0
        if self.ssm_out_multiplier is None:
            self.ssm_out_multiplier = 1.0
        self._resolve_head_dim()

    @property
    def layers_block_type(self) -> list[str]:
        """Per-layer block types for HF hybrid cache compatibility."""
        return ["attention" for _ in range(self.num_hidden_layers)]

    @property
    def layer_types(self) -> list[str]:
        """Per-layer types (every layer runs parallel attention + Mamba2)."""
        return ["hybrid" for _ in range(self.num_hidden_layers)]

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Every Falcon-H1 layer runs full self-attention alongside Mamba2."""
        del layer_idx
        return True

    @property
    def mamba_intermediate_size(self) -> int:
        """Effective SSM intermediate width."""
        return self.mamba_d_ssm if self.mamba_d_ssm is not None else self.mamba_expand * self.hidden_size
