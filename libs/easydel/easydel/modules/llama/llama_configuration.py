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

"""Configuration classes for the Llama family of decoder-only language models."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("llama")
class LlamaConfig(TextDecoderConfig):
    """Configuration for Llama-1/2/3 decoder-only language models."""

    model_type: str = "llama"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("sliding_window", "pad_token_id"),
        number_rep_kv=1,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        fcm_min_ratio=-1,
        fcm_max_ratio=-1,
        scan_mlp_chunk_size=1024,
        bits=None,
        pretraining_tp=1,
        scan_layers=False,
    )
    _super_init_keys: tp.ClassVar[tuple[str, ...]] = (
        "bos_token_id",
        "scan_layers",
        "eos_token_id",
        "tie_word_embeddings",
        "scan_mlp_chunk_size",
        "bits",
    )
    _direct_assign_keys: tp.ClassVar[frozenset[str]] = frozenset({"bits"})

    def _finalize_config(self) -> None:
        self.num_key_value_heads = self.num_key_value_heads or self.number_rep_kv * self.num_attention_heads
        self._resolve_head_dim()
        self._resolve_layer_types(pattern="full")


@register_config("vision_llama")
class VisionLlamaConfig(LlamaConfig):
    """Llama configuration extended with a discrete vision token vocabulary."""

    model_type = "vision_llama"

    def __init__(
        self,
        vision_vocab_size: int = 8448,
        tie_vision_embeddings: bool = False,
        sample_mode: str = "all",
        **kwargs,
    ):
        """Initialize :class:`VisionLlamaConfig`."""
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)
        if vision_vocab_size <= 0:
            raise ValueError("vision_vocab_size must be positive")
        self.validate_sample_mode(sample_mode)
        self.vision_vocab_size = vision_vocab_size
        self.tie_vision_embeddings = tie_vision_embeddings
        self.sample_mode = sample_mode

    @staticmethod
    def validate_sample_mode(sample_mode: str) -> None:
        """Validate the supported joint-vocabulary generation strategies."""
        if sample_mode not in ("all", "random", "text", "vision"):
            raise ValueError(f"Unsupported sample_mode {sample_mode!r}; expected all, random, text or vision")

    @property
    def vision_token_offset(self) -> int:
        """Offset converting local vision codebook IDs into joint token IDs."""
        return self.vocab_size

    @property
    def total_vocab_size(self) -> int:
        """Total joint text + vision vocabulary size."""
        return self.vocab_size + self.vision_vocab_size
