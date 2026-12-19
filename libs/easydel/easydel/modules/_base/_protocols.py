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

"""Runtime-checkable structural protocols for EasyDeL base model backbones."""

from typing import Any, Protocol, runtime_checkable

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.modeling_outputs import BaseModelOutput


@runtime_checkable
class BaseModelProtocol(Protocol):
    """Structural protocol for decoder-only transformer backbones."""

    config: Any
    dtype: jnp.dtype
    param_dtype: jnp.dtype
    precision: jax.lax.PrecisionLike

    def __call__(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> BaseModelOutput:
        """Forward pass returning hidden states and optional cache/attentions."""
        ...

    def get_embedding(self) -> spx.Module:
        """Return the token embedding layer."""
        ...

    def get_decoder(self) -> spx.Module:
        """Return the decoder stack."""
        ...


@runtime_checkable
class EncoderDecoderProtocol(BaseModelProtocol, Protocol):
    """Structural protocol for encoder-decoder backbones."""

    def get_encoder(self) -> spx.Module:
        """Return the encoder component."""
        ...


@runtime_checkable
class VisionModelProtocol(Protocol):
    """Structural protocol for vision encoder backbones."""

    config: Any
    dtype: jnp.dtype
    param_dtype: jnp.dtype
    precision: jax.lax.PrecisionLike

    def __call__(
        self,
        pixel_values: Float[Array, "batch channels height width"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> BaseModelOutput:
        """Forward pass over ``pixel_values`` returning visual hidden states."""
        ...

    def get_embedding(self) -> spx.Module:
        """Return the patch embedding layer."""
        ...


@runtime_checkable
class VisionLanguageProtocol(Protocol):
    """Structural protocol for multimodal vision-language backbones."""

    config: Any
    dtype: jnp.dtype
    param_dtype: jnp.dtype
    precision: jax.lax.PrecisionLike

    def __call__(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Float[Array, "batch channels height width"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> BaseModelOutput:
        """Forward pass over combined text and image inputs."""
        ...

    def get_vision_tower(self) -> spx.Module:
        """Return the vision encoder component."""
        ...

    def get_language_model(self) -> spx.Module:
        """Return the language model component."""
        ...
