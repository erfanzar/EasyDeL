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

"""Configuration class for the OpenELM layer-wise scaled decoder model."""

import typing as tp
from numbers import Number

from jax import numpy as jnp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import SchemaConfig


def make_divisible(v: float | int, divisor: int | None = 8, min_value: float | int | None = None) -> float | int:
    """Round ``v`` to the nearest multiple of ``divisor`` without shrinking by more than 10%."""
    if divisor is None:
        divisor = 8
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def compute_heads(model_dim: int, head_dim: int) -> int:
    """Return ``model_dim // head_dim`` after checking exact divisibility."""
    if model_dim % head_dim == 0:
        return model_dim // head_dim
    raise ValueError(f"Model dimension should be divisible by head dimension. Got: {model_dim} and {head_dim}.")


@register_config("openelm")
class OpenELMConfig(SchemaConfig):
    """Configuration for Apple's OpenELM with per-layer QKV and FFN width scaling."""

    model_type: str = "openelm"
    attribute_map: tp.ClassVar = {
        "hidden_size": "model_dim",
        "num_hidden_layers": "num_transformer_layers",
        "max_position_embeddings": "max_context_length",
        "tie_word_embeddings": "share_input_output_layers",
    }
    _default_values: tp.ClassVar[dict[str, tp.Any]] = {
        "vocab_size": 32000,
        "max_context_length": 2048,
        "num_transformer_layers": 12,
        "model_dim": 2048,
        "head_dim": 128,
        "qkv_multipliers": 1.0,
        "num_query_heads": None,
        "num_gqa_groups": 1,
        "ffn_multipliers": 4.0,
        "ffn_with_glu": True,
        "ffn_dim_divisor": 256,
        "activation_fn_name": "swish",
        "normalization_layer_name": "rms_norm",
        "normalize_qk_projections": False,
        "share_input_output_layers": False,
        "rope_freq_constant": 10000,
        "rope_max_length": 4096,
        "initializer_range": 0.02,
        "use_cache": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "rope_scaling": None,
        "gradient_checkpointing": EasyDeLGradientCheckPointers.NONE,
        "use_scan_mlp": False,
        "scan_mlp_chunk_size": 1024,
        "bits": None,
        "layer_types": None,
    }
    _super_init_keys: tp.ClassVar[tuple[str, ...]] = ()

    def _finalize_config(self) -> None:
        if self.num_query_heads is None:
            self.num_query_heads = compute_heads(model_dim=self.model_dim, head_dim=self.head_dim)
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.num_transformer_layers

    def _post_super_init(self) -> None:
        self.__post_init__()

    def __post_init__(self, **_kwargs) -> None:
        """Compute per-layer head counts and FFN multipliers."""
        if self.num_gqa_groups is None:
            self.num_gqa_groups = 1
        if not isinstance(self.num_gqa_groups, int) or self.num_gqa_groups < 1:
            raise ValueError("num_gqa_groups must be a positive integer or None")
        head_multiple_of = self.num_gqa_groups

        qkv_multipliers = self.qkv_multipliers
        if isinstance(qkv_multipliers, Number):
            qkv_dim = make_divisible(self.model_dim * qkv_multipliers, divisor=self.head_dim * head_multiple_of)
            query_dims = [int(qkv_dim)] * self.num_transformer_layers
        elif isinstance(qkv_multipliers, (tuple, list)) and len(qkv_multipliers) == 2:
            scaled = [
                round(v, 2)
                for v in jnp.linspace(
                    qkv_multipliers[0], qkv_multipliers[1], num=self.num_transformer_layers, dtype=float
                )
            ]
            query_dims = [
                int(make_divisible(self.model_dim * m, divisor=self.head_dim * head_multiple_of)) for m in scaled
            ]
        else:
            raise NotImplementedError(
                f"QKV multipliers should be a single number or a list containing exactly two numbers. Got: {qkv_multipliers}."
            )
        if isinstance(self.qkv_multipliers, (list, tuple)):
            self.qkv_multipliers = [float(m) for m in self.qkv_multipliers]

        self.num_query_heads = [int(compute_heads(q_dim, self.head_dim)) for q_dim in query_dims]
        self.num_kv_heads = [q_heads // self.num_gqa_groups for q_heads in self.num_query_heads]

        if isinstance(self.ffn_multipliers, Number):
            self.ffn_multipliers = [self.ffn_multipliers] * self.num_transformer_layers
        elif isinstance(self.ffn_multipliers, (tuple, list)):
            if len(self.ffn_multipliers) == 2:
                self.ffn_multipliers = [
                    round(v, 2)
                    for v in jnp.linspace(
                        self.ffn_multipliers[0], self.ffn_multipliers[1], num=self.num_transformer_layers, dtype=float
                    )
                ]
            else:
                assert len(self.ffn_multipliers) == self.num_transformer_layers, (
                    f"{len(self.ffn_multipliers)=}!={self.num_transformer_layers=}"
                )
        else:
            raise NotImplementedError(
                f"FFN multipliers should be a single number or a list containing exactly two numbers. "
                f"Got: {self.ffn_multipliers}."
            )
        self.ffn_multipliers = [float(m) for m in self.ffn_multipliers]
        for layer_idx in range(len(query_dims)):
            assert self.num_query_heads[layer_idx] % self.num_kv_heads[layer_idx] == 0

    @property
    def granted_freq_max_position_embedding(self) -> int:
        """Maximum RoPE cache length (falls back to ``max_context_length``)."""
        return getattr(self, "freq_max_position_embeddings", self.max_context_length)

    @property
    def granted_mask_max_position_embedding(self) -> int:
        """Maximum mask cache length (falls back to ``max_context_length``)."""
        return getattr(self, "mask_max_position_embeddings", self.max_context_length)
