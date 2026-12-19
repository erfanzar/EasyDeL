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

"""Generic base class for Embedding tasks."""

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
from easydel.infra.modeling_outputs import EmbeddingOutput

from ._base_task_module import BaseTaskModule, ConfigT, ModelT


class BaseEmbeddingModule(BaseTaskModule[ModelT, ConfigT]):
    """Generic base class for dense text embedding models with pooling, truncation, and L2 normalization."""

    _pooling_strategy: str = "last"
    _normalize_embeddings: bool = True
    _embedding_dim: int | None = None

    def __init__(
        self,
        config: ConfigT,
        base_model: ModelT | None = None,
        base_model_class: type[ModelT] | None = None,
        base_model_name: str | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        pooling_strategy: str | None = None,
        router_aux_loss_coef: float | None = None,
        normalize_embeddings: bool | None = None,
        embedding_dim: int | None = None,
    ):
        """Initialize the embedding module with pooling, truncation, and L2 normalization settings."""
        if pooling_strategy is None:
            pooling_strategy = self._pooling_strategy
        if normalize_embeddings is None:
            normalize_embeddings = self._normalize_embeddings
        if embedding_dim is None:
            embedding_dim = self._embedding_dim

        super().__init__(
            config=config,
            base_model=base_model,
            base_model_class=base_model_class,
            base_model_name=base_model_name,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            pooling_strategy=pooling_strategy,
            router_aux_loss_coef=router_aux_loss_coef,
        )
        self._normalize_embeddings = normalize_embeddings
        self._embedding_dim = embedding_dim

    def forward(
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
    ) -> EmbeddingOutput:
        """Run the base model, pool hidden states, optionally truncate, and optionally L2-normalize."""
        outputs = self.base_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        hidden_states = outputs.last_hidden_state
        embeddings = self.pool_sequence(
            hidden_states,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        if self._embedding_dim is not None:
            embeddings = embeddings[:, : self._embedding_dim]

        if self._normalize_embeddings:
            embeddings = embeddings / jnp.clip(
                jnp.linalg.norm(embeddings, axis=-1, keepdims=True),
                min=1e-12,
            )

        return EmbeddingOutput(
            embeddings=embeddings,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )

    def get_task_head(self):
        """Return ``None`` — embedding models have no learned task head."""
        return None

    def get_lm_head(self):
        """Raise NotImplementedError — embedding models have no LM head."""
        raise NotImplementedError("Embedding models do not have a language modeling head.")

    def encode(
        self,
        texts: list[str] | str,
        tokenizer=None,
        max_length: int | None = None,
        batch_size: int = 32,
        normalize: bool | None = None,
        embedding_dim: int | None = None,
    ) -> Array:
        """Tokenize, batch, and encode raw text strings into dense embeddings."""
        if isinstance(texts, str):
            texts = [texts]

        if tokenizer is None:
            tokenizer = getattr(self, "processing_class", None)
        if tokenizer is None:
            raise ValueError(
                "No tokenizer available. Pass one explicitly or load the model "
                "with AutoEasyDeLModelForEmbedding.from_pretrained() which sets "
                "processing_class automatically."
            )

        if max_length is None:
            max_length = getattr(self.config, "max_position_embeddings", 8192)

        orig_normalize = self._normalize_embeddings
        orig_dim = self._embedding_dim
        try:
            if normalize is not None:
                self._normalize_embeddings = normalize
            if embedding_dim is not None:
                self._embedding_dim = embedding_dim

            all_embeddings = []
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="np",
                )
                input_ids = jnp.array(encoded["input_ids"])
                attention_mask = jnp.array(encoded["attention_mask"])

                outputs = self(input_ids=input_ids, attention_mask=attention_mask)
                all_embeddings.append(outputs.embeddings)

            return jnp.concatenate(all_embeddings, axis=0)
        finally:
            self._normalize_embeddings = orig_normalize
            self._embedding_dim = orig_dim

    @staticmethod
    def cosine_similarity(
        a: Float[Array, "n dim"],
        b: Float[Array, "m dim"],
    ) -> Float[Array, "n m"]:
        """Compute pairwise cosine similarity matrix ``(n, m)`` between two embedding sets."""
        a_norm = a / jnp.clip(jnp.linalg.norm(a, axis=-1, keepdims=True), min=1e-12)
        b_norm = b / jnp.clip(jnp.linalg.norm(b, axis=-1, keepdims=True), min=1e-12)
        return a_norm @ b_norm.T

    @staticmethod
    def dot_product_similarity(
        a: Float[Array, "n dim"],
        b: Float[Array, "m dim"],
    ) -> Float[Array, "n m"]:
        """Compute pairwise dot-product similarity matrix ``(n, m)`` between two embedding sets."""
        return a @ b.T
