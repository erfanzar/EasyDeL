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

"""Generic base class for Causal Language Modeling tasks."""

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
from easydel.infra.modeling_outputs import CausalLMOutput, MoeCausalLMOutput
from easydel.infra.utils import auto_remat as auto_remat
from easydel.layers import ColumnParallelLinear, resolve_tied_embedding_sharding_layout

from ._base_task_module import BaseTaskModule, ConfigT, ModelT


class BaseCausalLMModule(BaseTaskModule[ModelT, ConfigT]):
    """Generic base class for autoregressive Causal Language Modeling wrappers.

    Supports declarative class-level wiring (``_base_model_class``, ``_lm_head_*``,
    ``_tie_word_embeddings*``, ``_logit_scale_attr``, ``_use_final_logit_softcapping``,
    ``_router_aux_loss_coef_attr``), optional gradient checkpointing, and MoE auxiliary losses.

    Note:
        ``_ce_only_forward`` is read from a concrete subclass's own ``__dict__`` (not inherited)
        as an explicit opt-in for reviewed custom ``forward`` overrides whose objective is pure CE.
    """

    _ce_only_forward: bool = False
    _lm_head_name: str = "lm_head"
    _lm_head_class: type | None = None
    _lm_head_bias: bool = False
    _lm_head_bias_config_attr: str | None = None
    _lm_head_input_dim_attr: str | None = None
    _use_tied_lm_head_sharding_layout: bool = False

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
        tie_word_embeddings: bool | None = None,
        logit_cap: float | None = None,
        router_aux_loss_coef: float | None = None,
        lm_head_name: str | None = None,
        lm_head_bias: bool | None = None,
        lm_head_kernel_init: Callable | None = None,
        lm_head_class: spx.Module | None = None,
        lm_head_sharding_layout: object | None = None,
        lm_head_bias_sharding_layout: object | None = None,
        lm_head_input_dim: int | None = None,
        lm_head_kwargs: dict[str, object] | None = None,
    ):
        """Initialize the Causal LM module and construct its LM head on the final PP stage."""
        if lm_head_name is None:
            lm_head_name = self._lm_head_name
        if lm_head_class is None:
            lm_head_class = self._lm_head_class or ColumnParallelLinear
        if lm_head_bias is None:
            if self._lm_head_bias_config_attr is not None:
                lm_head_bias = bool(getattr(config, self._lm_head_bias_config_attr, self._lm_head_bias))
            else:
                lm_head_bias = self._lm_head_bias
        if lm_head_input_dim is None and self._lm_head_input_dim_attr is not None:
            lm_head_input_dim = getattr(config, self._lm_head_input_dim_attr)
        if lm_head_sharding_layout is None and self._use_tied_lm_head_sharding_layout:
            lm_head_sharding_layout = resolve_tied_embedding_sharding_layout(config)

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

        # Create LM head with optional gradient checkpointing.
        #
        # NOTE: nn.remat on the lm_head is important for large-vocab models
        # (e.g. [B, 8192, 260k] → ~34 GB in bf16).  However, nn.remat's
        # split/merge protocol mutates SpecTrax Variables (update_from_state),
        # which triggers SpecTrax.errors.TraceContextError when trainer chunked
        # paths call lm_head.__call__ from inside jax.lax.scan / fori_loop.
        #
        # The model's make_lm_head_fn() provides a trace-safe bypass that
        # calls native_forward directly (reads-only, no nn.remat wrapper),
        # so trainers should use that contract inside traced loops.

        if self._gradient_checkpointing_feature.should_checkpoint():
            lm_head_class = auto_remat(
                lm_head_class,
                **self._gradient_checkpointing_feature.get_config(),
            )

        def _build_lm_head():
            """Construct the LM head module on the active PP/sharding stage."""
            head_kwargs = {
                "dtype": dtype,
                "param_dtype": param_dtype,
                "use_bias": self._head_bias,
                "kernel_init": self._head_kernel_init,
                "precision": precision,
                "rngs": rngs,
            }
            if lm_head_sharding_layout is not None:
                head_kwargs["sharding_layout"] = lm_head_sharding_layout
            if lm_head_bias_sharding_layout is not None:
                head_kwargs["bias_sharding_layout"] = lm_head_bias_sharding_layout
            if lm_head_kwargs:
                head_kwargs.update(lm_head_kwargs)
            return lm_head_class(
                config.hidden_size if lm_head_input_dim is None else lm_head_input_dim,
                config.vocab_size,
                **head_kwargs,
            )

        lm_head = self._create_task_head_on_last_stage(_build_lm_head)
        setattr(self, lm_head_name, lm_head)
        if self._tie_embeddings_feature.tie:
            self._tie_embeddings_feature.setup(self.get_embedding(), lm_head)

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
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> CausalLMOutput:
        """Run the base model, optionally project vocabulary logits, and compute any auxiliary losses."""
        # Forward through base model
        # Build kwargs conditionally to support models that don't accept inputs_embeds
        base_model_kwargs = {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "mask_info": mask_info,
            "mode": mode,
            "past_key_values": past_key_values,
            "cache_metadata": cache_metadata,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
        }

        # Only pass input_ids or inputs_embeds (not both)
        if inputs_embeds is not None:
            base_model_kwargs["inputs_embeds"] = inputs_embeds
        else:
            base_model_kwargs["input_ids"] = input_ids

        base_model = getattr(self, "base_model", None)
        if base_model is None:
            base_model = getattr(self, getattr(self, "_base_model_name", "model"))
        outputs = base_model(**base_model_kwargs)

        lm_logits = None
        if apply_lm_head:
            prepare_fn = getattr(self, "prepare_lm_head_inputs", None)
            hidden_states = (
                prepare_fn(outputs.last_hidden_state) if prepare_fn is not None else outputs.last_hidden_state
            )
            lm_logits = self.compute_lm_logits(hidden_states)

        compute_aux = getattr(self, "compute_aux_loss", None)
        aux_loss = compute_aux(outputs, attention_mask=attention_mask) if compute_aux is not None else None

        # Return MoeCausalLMOutput for MoE models, CausalLMOutput otherwise
        if aux_loss is not None or hasattr(outputs, "all_router_losses"):
            return MoeCausalLMOutput(  # pyright: ignore[reportReturnType]
                logits=lm_logits,
                hidden_states=outputs.hidden_states,
                last_hidden_state=outputs.last_hidden_state,
                attentions=outputs.attentions,
                past_key_values=outputs.past_key_values,
                aux_loss=aux_loss,
                router_logits=getattr(outputs, "router_logits", None),
                all_router_losses=getattr(outputs, "all_router_losses", None),
                indexer_aux_loss=getattr(outputs, "indexer_aux_loss", None),
                loop_aux_hidden_states=getattr(outputs, "loop_aux_hidden_states", None),
            )
        else:
            return CausalLMOutput(
                logits=lm_logits,
                hidden_states=outputs.hidden_states,
                last_hidden_state=outputs.last_hidden_state,
                attentions=outputs.attentions,
                past_key_values=outputs.past_key_values,
                loop_aux_hidden_states=getattr(outputs, "loop_aux_hidden_states", None),
            )

    def forward_moe(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values=None,
        cache_metadata=None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        aux_loss_fn: Callable | None = None,
    ) -> MoeCausalLMOutput:
        """Forward pass for MoE models returning :class:`MoeCausalLMOutput` with router/indexer aux loss."""
        if output_router_logits is None:
            output_router_logits = getattr(self.config, "output_router_logits", False)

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
            output_router_logits=output_router_logits,
        )

        logits = None
        if apply_lm_head:
            logits = self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state))

        aux_loss = None
        if aux_loss_fn is not None and mode not in [
            common_types.MODE_DECODE,
            common_types.MODE_PREFILL,
            common_types.MODE_INSERT,
        ]:
            aux_loss = aux_loss_fn(outputs, attention_mask)
            indexer_aux = self.compute_indexer_aux_loss(outputs)
            if indexer_aux is not None:
                aux_loss = indexer_aux if aux_loss is None else aux_loss + indexer_aux
        else:
            aux_loss = self.compute_aux_loss(outputs, attention_mask=attention_mask)

        return MoeCausalLMOutput(
            aux_loss=aux_loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
            past_key_values=outputs.past_key_values,
            indexer_aux_loss=getattr(outputs, "indexer_aux_loss", None),
            loop_aux_hidden_states=getattr(outputs, "loop_aux_hidden_states", None),
        )

    def get_task_head(self):
        """Return the language modeling head module."""
        return getattr(self, self._lm_head_name)

    def get_lm_head(self):
        """Alias for :meth:`get_task_head`."""
        return self.get_task_head()
