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

"""Configuration class for the Gidd diffusion language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("gidd")
class GiddConfig(TextDecoderConfig):
    """Configuration for Gidd with QK-norm, residual scaling, and custom init scales."""

    model_type: str = "gidd"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=(
            "num_key_value_heads",
            "hidden_act",
            "initializer_range",
            "use_cache",
            "attention_dropout",
            "sliding_window",
            "pad_token_id",
        ),
        vocab_size=131072,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        max_position_embeddings=1024,
        resid_scale=4.0,
        use_qk_norm=True,
        qk_norm_eps=1e-6,
        init_scale=0.4,
        emb_init_scale=0.1,
        head_init_scale=0.0,
        bos_token_id=0,
        eos_token_id=1,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        scan_mlp_chunk_size=1024,
        bits=None,
        pretraining_tp=1,
        scan_layers=False,
    )

    def _finalize_config(self) -> None:
        self._resolve_head_dim()
        self._resolve_layer_types(pattern="full")

    def attach_custom_arguments(
        self,
        tie_word_embeddings: bool = False,
        gradient_checkpointing: EasyDeLGradientCheckPointers = EasyDeLGradientCheckPointers.NONE,
        bits: int | None = None,
        rope_theta: float = 10000.0,
        attention_bias: bool = False,
        mlp_bias: bool = False,
        scan_layers: bool = False,
        **kwargs,
    ):
        """Attach custom EasyDeL arguments to this Gidd config."""
        del kwargs
        self.scan_layers = scan_layers
        self.rope_theta = rope_theta
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.tie_word_embeddings = tie_word_embeddings
        self.gradient_checkpointing = gradient_checkpointing
        self.bits = bits

    @staticmethod
    def get_weight_decay_exclusions() -> tuple[str, ...]:
        """Return parameter names excluded from weight decay."""
        return ()

    @staticmethod
    def rng_keys() -> str:
        """Return RNG stream key used by Gidd."""
        return "parameters"
