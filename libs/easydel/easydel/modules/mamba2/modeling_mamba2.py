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

"""Spectrax implementation of the Mamba-2 (SSD) language model."""

import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from jax import lax
from jaxtyping import Array
from spectrax import PartitionAxis

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesMetadata,
    RecurrentCache,
    RecurrentCacheConfig,
    RecurrentCacheView,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput
from easydel.layers import RMSNorm as Mamba2RMSNorm  # noqa: F401
from easydel.layers import RMSNormGated
from easydel.layers.attention import MaskInfo
from easydel.layers.linear_attention import Mamba2Mixer as _SharedMamba2Mixer
from easydel.modules.mamba.modeling_mamba import _MambaBlockBase, _MambaForCausalLMBase, _MambaModelBase

from .mamba2_configuration import Mamba2Config as Mamba2Config


@auto_pytree
class Mamba2Output(BaseModelOutput):
    """Output container for :class:`Mamba2Model`."""

    last_hidden_state: Array = None
    cache_params: HybridCache | RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None
    past_key_values: HybridCache | RecurrentCache | None = None


@auto_pytree
class Mamba2CausalLMOutput(BaseModelOutput):
    """Output container for :class:`Mamba2ForCausalLM`."""

    logits: Array = None
    cache_params: HybridCache | RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None
    past_key_values: HybridCache | RecurrentCache | None = None


class MambaRMSNormGated(RMSNormGated):
    """Mamba-2 gated normalization defaulting to gate-then-RMSNorm."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.float32,
        norm_before_gate: bool = False,
        rms_norm: bool = True,
        *,
        rngs: spx.Rngs | None = None,
    ):
        super().__init__(
            hidden_size=hidden_size,
            eps=eps,
            dtype=dtype,
            param_dtype=dtype,
            norm_before_gate=norm_before_gate,
            rms_norm=rms_norm,
            rngs=rngs,
        )


class Mamba2Mixer(_SharedMamba2Mixer):
    """State-space-dual ("SSD") mixer — Mamba-2's per-layer attention substitute."""

    def __init__(
        self,
        config: Mamba2Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            intermediate_size=int(config.expand * config.hidden_size),
            ssm_state_size=config.state_size,
            n_groups=config.n_groups,
            conv_kernel_size=config.conv_kernel,
            chunk_size=config.chunk_size,
            use_conv_bias=config.use_conv_bias,
            use_bias=config.use_bias,
            out_proj_bias=config.use_bias,
            hidden_act=config.hidden_act,
            layer_norm_epsilon=config.layer_norm_epsilon,
            use_gated_rmsnorm=True,
            norm_before_gate=False,
            norm_n_groups=1,
            norm_rms_norm=True,
            norm_dtype=param_dtype,
            a_log_init="s4d_real",
            time_step_min=config.time_step_min,
            time_step_max=config.time_step_max,
            time_step_floor=config.time_step_floor,
            time_step_limit=config.time_step_limit,
            rescale_prenorm_residual=config.rescale_prenorm_residual,
            rngs=rngs,
        )
        self.time_step_rank = int(config.time_step_rank)
        self.rms_norm = config.rms_norm

    def forward(
        self,
        input_states: Array,
        cache_params: RecurrentCacheView | None = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
    ):
        """Run the SSD mixer over a chunk of tokens."""
        del cache_position
        return super().forward(
            hidden_states=input_states,
            mask_info=None,
            cache_view=cache_params,
            cache_metadata=cache_metadata,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
        )


class Mamba2Block(_MambaBlockBase):
    """Pre-norm wrapper around a :class:`Mamba2Mixer`."""

    _mixer_class = Mamba2Mixer

    def forward(
        self,
        hidden_states: Array,
        cache_params: RecurrentCacheView | None = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
    ) -> Array:
        """Apply Mamba2 block with pre-normalization and residual connection."""
        return self._run_block(hidden_states, cache_params, cache_position, attention_mask, segment_ids, cache_metadata)  # pyright: ignore[reportReturnType]


@register_module(TaskType.BASE_MODULE, config=Mamba2Config, model_type="mamba2")
class Mamba2Model(_MambaModelBase):
    """Mamba-2 base trunk: embeddings + :class:`Mamba2Block` stack + final RMSNorm."""

    _block_class = Mamba2Block
    _output_class = Mamba2Output
    _cache_output_field = "cache_params"
    _record_hidden_before_layer = False

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        cache_params: HybridCache | RecurrentCache | None = None,
        past_key_values: HybridCache | RecurrentCache | None = None,
        output_hidden_states: bool | None = None,
        cache_position: Array | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
        **kwargs,
    ) -> tuple | Mamba2Output:
        """Forward pass through Mamba2 model."""
        del kwargs
        pos = position_ids if cache_position is None else cache_position
        return self._run_mamba(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache_params,
            past_key_values=past_key_values,
            pos=pos,
            attention_mask=attention_mask,
            mask_info=mask_info,
            cache_metadata=cache_metadata,
            output_hidden_states=output_hidden_states,
        )


@register_module(TaskType.CAUSAL_LM, config=Mamba2Config, model_type="mamba2")
class Mamba2ForCausalLM(_MambaForCausalLMBase):
    """Causal LM head wrapper around :class:`Mamba2Model`."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "mamba2"
    _config_class = Mamba2Config
    _backbone_class = Mamba2Model

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        cache_params: HybridCache | RecurrentCache | None = None,
        past_key_values: HybridCache | RecurrentCache | None = None,
        output_hidden_states: bool | None = None,
        apply_lm_head: bool = True,
        cache_position: Array | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
        **kwargs,
    ) -> tuple | Mamba2CausalLMOutput:
        """Forward pass for causal language modeling."""
        del kwargs
        mamba_outputs = self.backbone(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            cache_params=cache_params,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_ids=position_ids,
            cache_metadata=cache_metadata,
            output_hidden_states=output_hidden_states,
        )
        logits = self.compute_lm_logits(mamba_outputs.last_hidden_state) if apply_lm_head else None
        return Mamba2CausalLMOutput(
            logits=logits,
            cache_params=mamba_outputs.cache_params,
            past_key_values=getattr(mamba_outputs, "past_key_values", mamba_outputs.cache_params),
            hidden_states=mamba_outputs.hidden_states,
            last_hidden_state=mamba_outputs.last_hidden_state,
        )

    def prepare_inputs_for_generation(
        self, input_ids, max_length: int, pad_token_id: int, starts: int | None = None, **kwargs
    ):
        """Prepare model inputs and allocate Mamba2 recurrent cache for generation."""
        del max_length, pad_token_id, starts
        cache_params = kwargs.get("cache_params", None)
        cache_position = kwargs.get("cache_position", None)
        attention_mask = kwargs.get("attention_mask", None)
        if cache_params is None:
            partition_axis = getattr(self.config, "partition_axis", None) or PartitionAxis()
            cache_config = RecurrentCacheConfig.create_for_mamba2(
                num_hidden_layers=int(self.config.num_cache_layers),
                partition_axis=partition_axis,
                batch_size=int(input_ids.shape[0]),
                intermediate_size=int(self.config.intermediate_size),
                num_heads=int(self.config.num_heads),
                head_dim=int(self.config.head_dim),
                state_size=int(self.config.state_size),
                conv_kernel_size=int(self.config.conv_kernel),
                n_groups=int(self.config.n_groups),
            )
            cache_params = RecurrentCache.init_cache(cache_config, dtype=self.dtype)
        if attention_mask is None:
            attention_mask = jnp.ones(input_ids.shape, dtype="i4")
        return self.prepare_inputs_for_call(
            attention_mask=attention_mask, cache_params=cache_params, cache_position=cache_position
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Update model inputs with the latest recurrent cache state."""
        if model_outputs.cache_params is not None and hasattr(model_outputs.cache_params, "update_seq"):
            model_outputs.cache_params.update_seq(1)
        model_kwargs["cache_params"] = model_outputs.cache_params
        return model_kwargs
