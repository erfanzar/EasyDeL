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

"""Spectrax implementation of FalconMamba — pure-Mamba decoder-only LLM."""

import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from jax import lax
from jaxtyping import Array
from spectrax import PartitionAxis

from easydel.caching import OperationsMetadata, RecurrentCache, RecurrentCacheConfig, RecurrentCacheView
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput
from easydel.layers import RMSNorm as FalconMambaRMSNorm  # noqa: F401
from easydel.layers.attention import MaskInfo
from easydel.layers.linear_attention import ChannelMajorConv1D, Mamba1Mixer
from easydel.modules.mamba.modeling_mamba import _MambaBlockBase, _MambaForCausalLMBase, _MambaModelBase

from .falcon_mamba_configuration import FalconMambaConfig


@auto_pytree
class FalconMambaOutput(BaseModelOutput):
    """Output container for the base FalconMamba model with cached state."""

    last_hidden_state: Array = None
    past_key_values: RecurrentCache | None = None
    cache_params: RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None


@auto_pytree
class FalconMambaCausalLMOutput(BaseModelOutput):
    """Causal LM output including logits and cache for FalconMamba decoding."""

    last_hidden_state: Array = None
    past_key_values: RecurrentCache | None = None
    logits: Array = None
    cache_params: RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None


Conv1D = ChannelMajorConv1D


class FalconMambaMixer(Mamba1Mixer):
    """Selective state space model (SSM) mixer used by FalconMamba blocks."""

    def __init__(
        self,
        config: FalconMambaConfig,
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
            rms_eps=config.mixer_rms_eps,
            use_row_parallel_out_proj=True,
            rescale_prenorm_residual=False,
            ssm_state_float32=True,
            rngs=rngs,
        )

    def forward(
        self,
        input_states: Array,
        cache_params: RecurrentCacheView | None = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        cache_metadata: OperationsMetadata | None = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        """Apply selective SSM transformation to input hidden states."""
        return super().forward(
            input_states=input_states,
            cache_params=cache_params,
            cache_position=cache_position,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            cache_metadata=cache_metadata,
        )


class FalconMambaBlock(_MambaBlockBase):
    """Single FalconMamba layer applying normalization, mixer, and residual connection."""

    _mixer_class = FalconMambaMixer

    def _call_mixer(self, hidden_states, cache_view, pos, attention_mask, segment_ids, cache_metadata):
        return self.mixer(
            hidden_states,
            cache_view,
            pos,
            attention_mask,
            cache_metadata=cache_metadata,
            segment_ids=segment_ids,
        )

    def forward(
        self,
        hidden_states: Array,
        cache_params: RecurrentCacheView | None = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        cache_metadata: OperationsMetadata | None = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        """Process hidden states through the FalconMamba block."""
        return self._run_block(hidden_states, cache_params, cache_position, attention_mask, segment_ids, cache_metadata)


@register_module(TaskType.BASE_MODULE, config=FalconMambaConfig, model_type="falcon_mamba")
class FalconMambaModel(_MambaModelBase):
    """FalconMamba backbone model with token embeddings and stacked mixer blocks."""

    _block_class = FalconMambaBlock
    _output_class = FalconMambaOutput
    _cache_output_field = "cache_params"
    _record_hidden_before_layer = True

    def _default_attention_mask(self, input_ids, inputs_embeds, attention_mask, cache_metadata):
        if attention_mask is not None:
            return attention_mask
        ragged_meta = getattr(cache_metadata, "ragged", None) if cache_metadata is not None else None
        if ragged_meta is None:
            ragged_meta = cache_metadata
        has_packed = ragged_meta is not None and getattr(ragged_meta, "query_start_loc", None) is not None
        if not has_packed and input_ids is not None and input_ids.shape[1] > 1:
            pad_id = getattr(self.config, "pad_token_id", None)
            if pad_id is None:
                eos_id = getattr(self.config, "eos_token_id", None)
                pad_id = eos_id[0] if isinstance(eos_id, (list, tuple)) and eos_id else eos_id
            if pad_id is not None:
                valid = input_ids != int(pad_id)
                starts = jnp.sum(jnp.cumsum(valid, axis=-1) == 0, axis=-1)
                positions = jnp.arange(input_ids.shape[1], dtype=jnp.int32)[None, :]
                return (positions >= starts[:, None]).astype("i4")
        return jnp.ones(inputs_embeds.shape[:2], dtype="i4")

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        cache_params: RecurrentCache | None = None,
        past_key_values=None,
        output_hidden_states: bool | None = None,
        cache_position: Array | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | None = None,
        **kwargs,
    ) -> tuple | FalconMambaOutput:
        """Process input through the FalconMamba backbone."""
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


@register_module(TaskType.CAUSAL_LM, config=FalconMambaConfig, model_type="falcon_mamba")
class FalconMambaForCausalLM(_MambaForCausalLMBase):
    """FalconMamba model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "falcon_mamba"
    _config_class = FalconMambaConfig
    _backbone_class = FalconMambaModel

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        cache_params: RecurrentCache | None = None,
        past_key_values=None,
        output_hidden_states: bool | None = None,
        apply_lm_head: bool = True,
        cache_position: Array | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        cache_metadata: OperationsMetadata | None = None,
        mask_info: MaskInfo | None = None,
        **kwargs,
    ) -> tuple | FalconMambaCausalLMOutput:
        """Process input and compute language modeling logits."""
        del kwargs
        outputs = self.backbone(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            cache_params=cache_params,
            past_key_values=past_key_values,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            position_ids=position_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            cache_metadata=cache_metadata,
        )
        logits = self.compute_lm_logits(outputs.last_hidden_state) if apply_lm_head else None
        return FalconMambaCausalLMOutput(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            logits=logits,
            cache_params=outputs.cache_params,
            hidden_states=outputs.hidden_states,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Update model kwargs for the next generation step."""
        model_kwargs["cache_params"] = model_outputs.cache_params
        return model_kwargs

    def prepare_inputs_for_generation(
        self, input_ids, max_length: int, pad_token_id: int, starts: int | None = None, **kwargs
    ):
        """Prepare inputs for autoregressive text generation."""
        del max_length, pad_token_id, starts
        cache_params = kwargs.get("cache_params", None)
        attention_mask = kwargs.get("attention_mask", None)
        cache_position = kwargs.get("cache_position", None)
        if cache_params is None:
            partition_axis = getattr(self.config, "partition_axis", None) or PartitionAxis()
            cache_config = RecurrentCacheConfig.create_for_mamba(
                num_hidden_layers=int(self.config.num_cache_layers),
                partition_axis=partition_axis,
                batch_size=int(input_ids.shape[0]),
                intermediate_size=int(self.config.intermediate_size),
                ssm_state_size=int(self.config.state_size),
                conv_kernel_size=int(self.config.conv_kernel),
            )
            cache_params = RecurrentCache.init_cache(cache_config, dtype=self.dtype)
        return self.prepare_inputs_for_call(
            cache_params=cache_params, attention_mask=attention_mask, cache_position=cache_position
        )
