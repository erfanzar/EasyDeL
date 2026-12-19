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

"""Generic base class for Sequence Classification tasks."""

from collections.abc import Callable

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
from easydel.infra.modeling_outputs import SequenceClassifierOutput
from easydel.infra.utils import auto_remat
from easydel.layers import ColumnParallelLinear

from ._base_task_module import BaseTaskModule, ConfigT, ModelT


class BaseSequenceClassificationModule(BaseTaskModule[ModelT, ConfigT]):
    """Generic base class for sequence-level classification wrappers with configurable pooling."""

    _pooling_strategy: str = "last"
    _score_head_name: str = "score"
    _score_head_bias: bool = False
    _score_head_input_dim_attr: str | None = None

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
        score_head_name: str | None = None,
        score_head_bias: bool | None = None,
        score_head_kernel_init: Callable | None = None,
        # Backward-compatible aliases used by older model wrappers
        classifier_name: str | None = None,
        classifier_bias: bool | None = None,
        classifier_kernel_init: Callable | None = None,
    ):
        """Initialize the sequence classification module and its ``score`` head."""
        assert hasattr(config, "num_labels"), (
            "in order to use `SequenceClassification` Models in `EasyDeL` "
            "you first need to attach `num_labels` to model `config`"
        )

        if pooling_strategy is None:
            pooling_strategy = self._pooling_strategy
        if score_head_name is None:
            score_head_name = self._score_head_name
        if score_head_bias is None:
            score_head_bias = self._score_head_bias
        if classifier_name is not None:
            score_head_name = classifier_name
        if classifier_bias is not None:
            score_head_bias = classifier_bias
        if classifier_kernel_init is not None:
            score_head_kernel_init = classifier_kernel_init

        super().__init__(
            config=config,
            base_model=base_model,
            base_model_class=base_model_class,
            base_model_name=base_model_name,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            router_aux_loss_coef=router_aux_loss_coef,
            pooling_strategy=pooling_strategy,
            head_bias=score_head_bias,
            head_kernel_init=score_head_kernel_init,
        )

        self._score_head_name = score_head_name

        score_head_block = ColumnParallelLinear

        if self._gradient_checkpointing_feature.should_checkpoint():
            score_head_block = auto_remat(
                score_head_block,
                **self._gradient_checkpointing_feature.get_config(),
            )

        score_in_dim = (
            getattr(config, self._score_head_input_dim_attr)
            if self._score_head_input_dim_attr is not None
            else config.hidden_size
        )
        score_head = score_head_block(
            score_in_dim,
            config.num_labels,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=self._head_bias,
            kernel_init=self._head_kernel_init,
            precision=precision,
            rngs=rngs,
        )
        setattr(self, score_head_name, score_head)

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
    ) -> SequenceClassifierOutput:
        """Run the base model, pool hidden states, and project class logits."""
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

        score_head = getattr(self, self._score_head_name)

        if input_ids is not None:
            batch_size = input_ids.shape[0]
        else:
            batch_size = inputs_embeds.shape[0]

        if self.config.pad_token_id is None and attention_mask is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")

        pooled_hidden = self.pool_sequence(hidden_states, input_ids=input_ids, attention_mask=attention_mask)
        pooled_logits = score_head(pooled_hidden)

        aux_loss = self.compute_aux_loss(outputs, attention_mask=attention_mask)

        return SequenceClassifierOutput(
            logits=pooled_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            aux_loss=aux_loss,
        )

    def get_task_head(self):
        """Return the sequence classification head module."""
        return getattr(self, self._score_head_name)

    def get_lm_head(self):
        """Raise NotImplementedError — sequence classification models have no LM head."""
        raise NotImplementedError(
            f"SequenceClassification models use a classification head ({self._score_head_name}), not an lm_head."
        )
