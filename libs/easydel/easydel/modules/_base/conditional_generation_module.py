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

"""Generic base class for Conditional Generation (Seq2Seq / VLM) tasks."""

from collections.abc import Callable

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.modeling_outputs import Seq2SeqLMOutput
from easydel.infra.utils import auto_remat as auto_remat
from easydel.layers import ColumnParallelLinear

from ._base_task_module import BaseTaskModule, ConfigT, ModelT


class BaseConditionalGenerationModule(BaseTaskModule[ModelT, ConfigT]):
    """Generic base class for encoder-decoder and multimodal conditional-generation models."""

    def __init__(
        self,
        config: ConfigT,
        base_model: ModelT | None = None,
        base_model_class: type[ModelT] | None = None,
        base_model_name: str = "model",
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        tie_word_embeddings: bool = False,
        logit_cap: float | None = None,
        lm_head_name: str = "lm_head",
        lm_head_bias: bool = False,
        lm_head_kernel_init: Callable | None = None,
        lm_head_class: spx.Module = ColumnParallelLinear,
        create_lm_head: bool = True,
        router_aux_loss_coef: float | None = None,
    ):
        """Initialize the conditional-generation module and optional LM head on the final PP stage."""
        super().__init__(
            config=config,
            base_model=base_model,
            base_model_class=base_model_class,
            base_model_name=base_model_name,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            tie_word_embeddings=tie_word_embeddings,
            logit_cap=logit_cap,
            router_aux_loss_coef=router_aux_loss_coef,
            head_bias=lm_head_bias,
            head_kernel_init=lm_head_kernel_init,
        )

        self._lm_head_name = lm_head_name

        if create_lm_head:
            head_block = lm_head_class
            if self._gradient_checkpointing_feature.should_checkpoint():
                head_block = auto_remat(
                    head_block,
                    **self._gradient_checkpointing_feature.get_config(),
                )

            text_config = config.get_text_config()

            def _build_lm_head():
                """Construct the LM head module on the active PP/sharding stage."""
                return head_block(
                    text_config.hidden_size,
                    text_config.vocab_size,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    use_bias=self._head_bias,
                    kernel_init=self._head_kernel_init,
                    precision=precision,
                    rngs=rngs,
                )

            lm_head = self._create_task_head_on_last_stage(_build_lm_head)
            setattr(self, lm_head_name, lm_head)

            if tie_word_embeddings:
                self._tie_embeddings_feature.setup(self.get_embedding(), lm_head)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        # Decoder inputs for encoder-decoder models
        decoder_input_ids: Int[Array, "batch dec_seq_len"] | None = None,
        decoder_attention_mask: Bool[Array, "batch dec_seq_len"] | None = None,
        # Vision inputs for multimodal models
        pixel_values: Float[Array, "batch channels height width"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> Seq2SeqLMOutput:
        """Run the base encoder-decoder/VLM model and optionally project vocabulary logits."""
        # Forward through base model
        # The base model handles encoder-decoder or vision-language logic
        outputs = self.base_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            pixel_values=pixel_values,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        lm_logits = None
        if apply_lm_head:
            lm_logits = self.compute_lm_logits(hidden_states)

        return Seq2SeqLMOutput(
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            decoder_hidden_states=outputs.hidden_states,
            decoder_attentions=outputs.attentions,
            cross_attentions=getattr(outputs, "cross_attentions", None),
            encoder_last_hidden_state=getattr(outputs, "encoder_last_hidden_state", None),
            encoder_hidden_states=getattr(outputs, "encoder_hidden_states", None),
            encoder_attentions=getattr(outputs, "encoder_attentions", None),
            last_hidden_state=hidden_states,
        )

    def get_task_head(self):
        """Return the LM head module from this wrapper or its base model."""
        if hasattr(self, self._lm_head_name):
            return getattr(self, self._lm_head_name)
        if hasattr(self.base_model, "get_lm_head"):
            return self.base_model.get_lm_head()

        raise AttributeError(f"{self.__class__.__name__} has no LM head named '{self._lm_head_name}'.")

    def get_lm_head(self):
        """Alias for :meth:`get_task_head`."""
        return self.get_task_head()

    def get_encoder(self):
        """Return the encoder component if the base model defines one."""
        if hasattr(self.base_model, "get_encoder"):
            return self.base_model.get_encoder()
        raise NotImplementedError("This model does not have an encoder.")
