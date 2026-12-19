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

"""Spectrax implementation of Mamba (S6) and shared Mamba/SSM backbone bases."""

import typing as tp
from typing import ClassVar

import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jaxtyping import Array
from spectrax import PartitionAxis, apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesMetadata,
    RecurrentCache,
    RecurrentCacheConfig,
    RecurrentCacheView,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput, DecoderLayerOutput
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info
from easydel.infra.utils import auto_remat
from easydel.layers import Embed
from easydel.layers import RMSNorm as MambaRMSNorm
from easydel.layers.linear_attention import ChannelMajorConv1D, Mamba1Mixer
from easydel.modules._base import BaseCausalLMModule

from .mamba_configuration import MambaConfig as MambaConfig


@auto_pytree
class MambaOutput(BaseModelOutput):
    """Output container for :class:`MambaModel`."""

    last_hidden_state: Array = None
    cache: HybridCache | RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None
    past_key_values: HybridCache | RecurrentCache | None = None


@auto_pytree
class MambaCausalLMOutput(BaseModelOutput):
    """Output container for :class:`MambaForCausalLM`."""

    logits: Array = None
    cache: HybridCache | RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None
    last_hidden_state: Array | None = None
    past_key_values: HybridCache | RecurrentCache | None = None


MambaConv1D = ChannelMajorConv1D


class _MambaBlockBase(spx.Module):
    """Shared pre-norm residual wrapper around a rematted Mamba/SSD mixer."""

    _mixer_class: ClassVar[type[spx.Module]]

    def __init__(
        self,
        config: tp.Any,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = MambaRMSNorm(
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        block = auto_remat(
            self._mixer_class,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.mixer = block(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )

    def _run_block(
        self,
        hidden_states: Array,
        cache_view: RecurrentCacheView | None,
        pos: Array | None,
        attention_mask: Array | None,
        segment_ids: Array | None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        if self.residual_in_fp32:
            residual = residual.astype(jnp.float32)
        hidden_states, cache_view = self._call_mixer(
            hidden_states, cache_view, pos, attention_mask, segment_ids, cache_metadata
        )
        hidden_states = apply_logical_sharding(
            residual + hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return hidden_states, cache_view

    def _call_mixer(self, hidden_states, cache_view, pos, attention_mask, segment_ids, cache_metadata):
        return self.mixer(hidden_states, cache_view, pos, attention_mask, segment_ids, cache_metadata)


class _MambaModelBase(EasyDeLBaseModule):
    """Shared recurrent Mamba/SSD trunk: embeddings + Mamba blocks + final RMSNorm."""

    _block_class: ClassVar[type[_MambaBlockBase]]
    _output_class: ClassVar[type[BaseModelOutput]]
    _cache_output_field: ClassVar[str] = "cache_params"
    _record_hidden_before_layer: ClassVar[bool] = False

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embeddings = Embed(
                num_embeddings=config.vocab_size,
                features=config.hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        self.layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    self._block_class(
                        config=config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        self._init_loop_modules(rngs=rngs)
        with self.assign_layer_stage(config.num_hidden_layers - 1, total_layers=config.num_hidden_layers):
            self.norm_f = MambaRMSNorm(
                config.hidden_size,
                eps=config.layer_norm_epsilon,
                dtype=dtype,
                param_dtype=param_dtype,
            )

    def _default_attention_mask(
        self,
        input_ids: Array | None,
        inputs_embeds: Array,
        attention_mask: Array | None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None,
    ) -> Array:
        del input_ids, cache_metadata
        return jnp.ones(inputs_embeds.shape[:2], dtype="i4") if attention_mask is None else attention_mask

    def _call_block(self, block, hidden_states, cache_view, pos, attention_mask, segment_ids, cache_metadata):
        return block(
            hidden_states=hidden_states,
            cache_params=cache_view,
            cache_position=pos,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            cache_metadata=cache_metadata,
        )

    def _run_mamba(
        self,
        *,
        input_ids: Array | None,
        inputs_embeds: Array | None,
        cache: HybridCache | RecurrentCache | None,
        past_key_values: HybridCache | RecurrentCache | None,
        pos: Array | None,
        attention_mask: Array | None,
        mask_info: MaskInfo | None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None,
        output_hidden_states: bool | None,
        fill_pos_from_mask_info: bool = False,
    ):
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)

        sequence_length = inputs_embeds.shape[1]
        attention_mask = self._default_attention_mask(input_ids, inputs_embeds, attention_mask, cache_metadata)
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        segment_ids = packed_segment_ids_from_mask_info(mask_info, sequence_length)
        if fill_pos_from_mask_info and pos is None:
            pos = mask_info.q_position_ids
        if cache is None and past_key_values is not None:
            cache = past_key_values
        if cache is None:
            cache = RecurrentCache.init_empty(self.config.num_cache_layers)

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        views = cache.views if cache is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        trace_layers = self._layer_scan_trace(
            False, output_hidden_states=output_hidden_states, cache_views=views, extra=self.config.is_looped
        )
        cache_views = views if trace_layers else None

        if self.config.is_looped:

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                if shared_global_kv is not None or return_shared_kv:
                    raise NotImplementedError(
                        f"{type(self).__name__} does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                h_out, updated_view = self._call_block(
                    block, h, cache_view, pos, attention_mask, segment_ids, cache_metadata
                )
                return DecoderLayerOutput(hidden_states=h_out, cache_view=updated_view)

            hidden_states, all_hidden_states, _, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=cache,
                trace_layers=trace_layers,
                can_scan=(
                    not has_cache_views and not (self.config.residual_in_fp32 and hidden_states.dtype != jnp.float32)
                ),
                scan_scope="text",
                output_hidden_states=output_hidden_states,
            )
        else:
            record_before = self._record_hidden_before_layer

            def _layer_loop(block, carry):
                hs, ah, idx = carry
                if output_hidden_states and record_before:
                    assert ah is not None
                    ah = (*ah, hs)
                with self._layer_stage_context(idx, layers=self.layers):
                    hs, cache_view = self._call_block(
                        block,
                        hs,
                        cache.views[idx] if trace_layers else None,
                        pos,
                        attention_mask,
                        segment_ids,
                        cache_metadata,
                    )
                hs = self._mark_layer_stage_boundary(hs, idx, layers=self.layers)
                if trace_layers:
                    cache[idx] = cache_view
                if output_hidden_states and not record_before:
                    assert ah is not None
                    ah = (*ah, hs)
                return hs, ah, idx + 1

            hidden_states, all_hidden_states, _ = self.layers.scan(
                _layer_loop, (hidden_states, all_hidden_states, 0), trace=trace_layers, **self._layer_scan_kwargs("text")
            )

        hidden_states = self.norm_f(hidden_states)
        if output_hidden_states:
            assert all_hidden_states is not None
            all_hidden_states = (*all_hidden_states, hidden_states)

        out_kwargs: dict[str, tp.Any] = {
            "last_hidden_state": hidden_states,
            "past_key_values": cache,
            "hidden_states": all_hidden_states,
            self._cache_output_field: cache,
        }
        return self._output_class(**out_kwargs)

    def get_encoder(self):
        """Decoder-only models do not have an encoder."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return ``self`` as the decoder module."""
        return self

    def get_lm_head(self):
        """Base model does not include an LM head."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the token embedding layer."""
        return self.embeddings


class _MambaForCausalLMBase(BaseCausalLMModule):  # type: ignore
    """Shared causal-LM wrapper over :class:`_MambaModelBase`."""

    _backbone_class: ClassVar[type[_MambaModelBase]]

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__(
            config=config,
            base_model_class=self._backbone_class,
            base_model_name="backbone",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
        )

    def get_encoder(self):
        """Decoder-only models do not have an encoder."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return the backbone decoder."""
        return self.backbone.get_decoder()

    def get_lm_head(self):
        """Return the language modeling head."""
        return self.lm_head

    def get_embedding(self):
        """Return the token embedding layer."""
        return self.backbone.get_embedding()


class MambaMixer(Mamba1Mixer):
    """Selective state-space mixer ("S6") block — Mamba's attention replacement."""

    def __init__(
        self,
        config: MambaConfig,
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
            rms_eps=None,
            use_row_parallel_out_proj=False,
            rescale_prenorm_residual=bool(config.rescale_prenorm_residual),
            ssm_state_float32=False,
            rngs=rngs,
        )

    def forward(
        self,
        input_states: Array,
        cache: RecurrentCacheView | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        """Run the gated selective-scan over a chunk of tokens."""
        return Mamba1Mixer.forward(
            self,
            input_states=input_states,
            cache_params=cache,
            cache_position=position_ids,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            cache_metadata=cache_metadata,
        )


class MambaBlock(_MambaBlockBase):
    """Pre-norm wrapper around a :class:`MambaMixer`."""

    _mixer_class = MambaMixer

    def forward(
        self,
        hidden_states: Array,
        cache: RecurrentCacheView | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        """Apply pre-norm Mamba block ``x = x + mixer(RMSNorm(x))``."""
        return self._run_block(hidden_states, cache, position_ids, attention_mask, segment_ids, cache_metadata)


@register_module(TaskType.BASE_MODULE, config=MambaConfig, model_type="mamba")
class MambaModel(_MambaModelBase):
    """Mamba (S6) base trunk: token embedding + :class:`MambaBlock` stack + final RMSNorm."""

    _block_class = MambaBlock
    _output_class = MambaOutput
    _cache_output_field = "cache"
    _record_hidden_before_layer = False

    def _default_attention_mask(self, input_ids, inputs_embeds, attention_mask, cache_metadata):
        del input_ids, cache_metadata
        if attention_mask is None:
            return jnp.ones((inputs_embeds.shape[0], inputs_embeds.shape[1]), "b1")
        if attention_mask.dtype != jnp.bool:
            return jnp.astype(attention_mask == 1, "b1")
        return attention_mask

    def _call_block(self, block, hidden_states, cache_view, pos, attention_mask, segment_ids, cache_metadata):
        return block(
            hidden_states=hidden_states,
            cache=cache_view,
            attention_mask=attention_mask,
            position_ids=pos,
            segment_ids=segment_ids,
            cache_metadata=cache_metadata,
        )

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        cache: HybridCache | RecurrentCache | None = None,
        past_key_values: HybridCache | RecurrentCache | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> tuple | MambaOutput:
        """Embed tokens and run them through every Mamba layer."""
        del kwargs
        return self._run_mamba(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            past_key_values=past_key_values,
            pos=position_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            cache_metadata=cache_metadata,
            output_hidden_states=output_hidden_states,
            fill_pos_from_mask_info=True,
        )


@register_module(TaskType.CAUSAL_LM, config=MambaConfig, model_type="mamba")
class MambaForCausalLM(_MambaForCausalLMBase):
    """Causal language model wrapper around :class:`MambaModel`."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "mamba"
    _config_class = MambaConfig
    _backbone_class = MambaModel

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        cache: HybridCache | RecurrentCache | None = None,
        past_key_values: HybridCache | RecurrentCache | None = None,
        position_ids: Array | None = None,
        apply_lm_head: bool = True,
        attention_mask: Array | None = None,
        output_hidden_states: bool | None = None,
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
        **kwargs,
    ) -> tuple | MambaCausalLMOutput:
        """Run the SSM trunk and optionally project to vocab logits."""
        del kwargs
        mamba_outputs = self.backbone(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            cache=cache,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_hidden_states=output_hidden_states,
        )
        logits = self.compute_lm_logits(mamba_outputs.last_hidden_state) if apply_lm_head else None
        return MambaCausalLMOutput(
            logits=logits,
            cache=mamba_outputs.cache,
            past_key_values=getattr(mamba_outputs, "past_key_values", mamba_outputs.cache),
            hidden_states=mamba_outputs.hidden_states,
            last_hidden_state=mamba_outputs.last_hidden_state,
        )

    def update_inputs_for_generation(
        self, outputs: MambaOutput, model_kwargs: dict[str, tp.Any], **kwargs
    ) -> dict[str, tp.Any]:
        """Forward the updated recurrent cache into the next generation step."""
        del kwargs
        model_kwargs["cache"] = outputs.get("cache", None)
        return model_kwargs

    def prepare_inputs_for_generation(
        self, input_ids, max_length: int, pad_token_id: int, starts: int | None = None, **kwargs
    ):
        """Allocate the per-layer recurrent cache for a new generation run."""
        del max_length, pad_token_id, starts
        cache = kwargs.get("cache", None)
        attention_mask = kwargs.get("attention_mask", None)
        position_ids = kwargs.get("position_ids", None)
        if cache is None:
            partition_axis = getattr(self.config, "partition_axis", None) or PartitionAxis()
            cache_config = RecurrentCacheConfig.create_for_mamba(
                num_hidden_layers=int(self.config.num_cache_layers),
                partition_axis=partition_axis,
                batch_size=int(input_ids.shape[0]),
                intermediate_size=int(self.config.intermediate_size),
                ssm_state_size=int(self.config.state_size),
                conv_kernel_size=int(self.config.conv_kernel),
            )
            cache = RecurrentCache.init_cache(cache_config, dtype=self.dtype)
        return self.prepare_inputs_for_call(cache=cache, attention_mask=attention_mask, position_ids=position_ids)
