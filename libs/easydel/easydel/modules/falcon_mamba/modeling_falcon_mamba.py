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
"""Spectrax implementation of FalconMamba — pure-Mamba decoder-only LLM.

FalconMamba replaces attention entirely with Mamba selective state-space
mixers (SSMs). Each layer is a single SSM mixer + residual; there is no
attention, no RoPE, and no KV cache. Decoding uses EasyDeL's
:class:`RecurrentCache` to thread the SSM hidden state across steps.

The mixer's scale-free RMS norms on dt/B/C use the shared
:func:`easydel.layers.norms.rms_norm` (``upcast=True``).

Building blocks:

- :class:`Conv1D` — depthwise causal convolution used at the front of the
  Mamba mixer.
- :class:`FalconMambaMixer` — full Mamba mixer (in-proj, conv, dt/B/C
  projections, SSM scan, gated norm, out-proj).
- :class:`FalconMambaBlock` — single decoder layer (RMSNorm + mixer +
  residual).

Output dataclasses :class:`FalconMambaOutput` and
:class:`FalconMambaCausalLMOutput` extend the base output to carry the
recurrent cache through the call chain.

Public model classes (registered with the factory):

- :class:`FalconMambaModel` — base recurrent decoder.
- :class:`FalconMambaForCausalLM` — causal LM head.

HuggingFace reference:
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/falcon_mamba/modeling_falcon_mamba.py
"""

import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from jax import lax
from jaxtyping import Array
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import OperationsMetadata, RecurrentCache, RecurrentCacheConfig, RecurrentCacheView
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput, DecoderLayerOutput
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info
from easydel.infra.utils import auto_remat
from easydel.layers import Embed
from easydel.layers import RMSNorm as FalconMambaRMSNorm
from easydel.layers.attention import MaskInfo
from easydel.layers.linear_attention import ChannelMajorConv1D, Mamba1Mixer
from easydel.modules._base import BaseCausalLMModule

from .falcon_mamba_configuration import FalconMambaConfig


@auto_pytree
class FalconMambaOutput(BaseModelOutput):
    """Output container for the base FalconMamba model with cached state.

    This class encapsulates the outputs from the FalconMamba backbone model,
    including the final hidden states and optional intermediate layer outputs.

    Attributes:
        last_hidden_state: The final hidden state tensor of shape
            (batch_size, sequence_length, hidden_size) after the last layer
            and final normalization.
        past_key_values: Alias for cache_params, for eSurge compatibility.
        cache_params: Recurrent cache containing the SSM states and convolution
            states for each layer, used during autoregressive generation.
        hidden_states: Optional tuple of hidden states at each layer when
            output_hidden_states=True, including the final normalized output.
    """

    last_hidden_state: Array = None
    past_key_values: RecurrentCache | None = None
    cache_params: RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None


@auto_pytree
class FalconMambaCausalLMOutput(BaseModelOutput):
    """Causal LM output including logits and cache for FalconMamba decoding.

    This class encapsulates the outputs from the FalconMamba causal language model,
    including vocabulary logits for next token prediction.

    Attributes:
        last_hidden_state: The final hidden state from the backbone before the LM
            head, shape (batch_size, sequence_length, hidden_size).
        logits: The language model logits of shape (batch_size, sequence_length,
            vocab_size) for next token prediction. None if apply_lm_head=False.
        cache_params: Recurrent cache containing the SSM states and convolution
            states for each layer, used during autoregressive generation.
        hidden_states: Optional tuple of hidden states at each layer when
            output_hidden_states=True, including the final normalized output.
    """

    last_hidden_state: Array = None
    past_key_values: RecurrentCache | None = None
    logits: Array = None
    cache_params: RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None


# FalconMamba mixer front-end convolution: the shared channel-major layer (same parameter names/layout).
Conv1D = ChannelMajorConv1D


class FalconMambaMixer(Mamba1Mixer):
    """Selective state space model (SSM) mixer used by FalconMamba blocks.

    Thin :class:`~easydel.layers.linear_attention.Mamba1Mixer` specialization
    enabling Falcon-Mamba's per-parameter RMS normalization on ``(dt, B, C)``,
    row-parallel ``out_proj``, float32 recurrent state promotion, and preserving
    its exact ``forward`` parameter ordering.
    """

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
        """Initialize the FalconMamba selective SSM mixer.

        Args:
            config: FalconMamba model configuration containing SSM parameters.
            layer_idx: Index of this layer in the model stack.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: Numerical precision for matrix operations. Defaults to None.
            rngs: Random number generator state for parameter initialization.
        """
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
        """Apply selective SSM transformation to input hidden states.

        Args:
            input_states: Input hidden states ``(batch, seq_len, hidden_size)``.
            cache_params: Optional cache view with SSM + conv state per slot.
            cache_position: Optional position indices (unused).
            attention_mask: Optional mask ``(batch, seq_len)``.
            cache_metadata: eSurge packed metadata (query_start_loc, num_seqs).
            segment_ids: Optional packed document segment IDs.

        Returns:
            ``(output, updated_cache_view)``
        """
        return super().forward(
            input_states=input_states,
            cache_params=cache_params,
            cache_position=cache_position,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            cache_metadata=cache_metadata,
        )


class FalconMambaBlock(spx.Module):
    """Single FalconMamba layer applying normalization, mixer, and residual connection.

    This block constitutes one layer of the FalconMamba model, combining:
    - Pre-normalization with RMSNorm.
    - Selective SSM mixer for sequence modeling.
    - Residual connection for gradient flow.

    Attributes:
        config: FalconMamba model configuration.
        layer_idx: Index of this layer in the model stack.
        dtype: Data type for computation.
        param_dtype: Data type for parameters.
        precision: Numerical precision for operations.
        residual_in_fp32: Whether to compute residual in float32 for stability.
        norm: RMSNorm layer for pre-normalization.
        mixer: FalconMamba selective SSM mixer module.
    """

    def __init__(
        self,
        config: FalconMambaConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize a FalconMamba block.

        Args:
            config: FalconMamba model configuration.
            layer_idx: Index of this layer in the model stack.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: Numerical precision for operations. Defaults to None.
            rngs: Random number generator state for parameter initialization.
        """
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = FalconMambaRMSNorm(
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        block = auto_remat(
            FalconMambaMixer,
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

    def forward(
        self,
        hidden_states: Array,
        cache_params: RecurrentCacheView | None = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        cache_metadata: "OperationsMetadata | None" = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        """Process hidden states through the FalconMamba block.

        Applies pre-normalization, selective SSM mixing, and residual connection.

        Args:
            hidden_states: Input hidden states of shape
                (batch_size, sequence_length, hidden_size).
            cache_params: Optional cache view containing SSM state and convolution
                state from previous steps for autoregressive generation.
            cache_position: Optional position indices for cache update.
            attention_mask: Optional attention mask of shape (batch_size, sequence_length)
                to mask padded positions.
            cache_metadata: eSurge packed metadata (query_start_loc, num_seqs).

        Returns:
            A tuple containing:
                - hidden_states: Output hidden states of shape
                    (batch_size, sequence_length, hidden_size) with residual added.
                - cache_params: Updated cache view with new SSM and convolution states.
        """
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        if self.residual_in_fp32:
            residual = residual.astype(jnp.float32)
        hidden_states, cache_params = self.mixer(
            hidden_states,
            cache_params,
            cache_position,
            attention_mask,
            cache_metadata=cache_metadata,
            segment_ids=segment_ids,
        )
        hidden_states = residual + hidden_states
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return hidden_states, cache_params


@register_module(TaskType.BASE_MODULE, config=FalconMambaConfig, model_type="falcon_mamba")
class FalconMambaModel(EasyDeLBaseModule):
    """FalconMamba backbone model with token embeddings and stacked mixer blocks.

    This is the base FalconMamba model that outputs raw hidden states without
    a language modeling head. It combines the Falcon architecture with the
    Mamba selective state space model for efficient sequence modeling.

    The model consists of:
    - Token embedding layer.
    - Stack of FalconMamba blocks with selective SSM mixers.
    - Final RMSNorm layer.

    Attributes:
        config: FalconMamba model configuration.
        embeddings: Token embedding layer.
        layers: List of FalconMamba blocks.
        norm_f: Final RMSNorm layer applied to the output.

    Example:
        ```python
        from easydel.modules.falcon_mamba import FalconMambaConfig, FalconMambaModel
        import spectrax as spx
        from spectrax import nn

        config = FalconMambaConfig(
            vocab_size=32000,
            hidden_size=2560,
            num_hidden_layers=64,
        )
        model = FalconMambaModel(config, rngs=spx.Rngs(0))
        ```
    """

    def __init__(
        self,
        config: FalconMambaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the FalconMamba base model.

        Args:
            config: FalconMamba model configuration specifying architecture parameters.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: Numerical precision for matrix operations. Defaults to None.
            rngs: Random number generator state for parameter initialization.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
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
                    FalconMambaBlock(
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
            self.norm_f = FalconMambaRMSNorm(
                config.hidden_size,
                eps=config.layer_norm_epsilon,
                dtype=dtype,
                param_dtype=param_dtype,
            )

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
        cache_metadata: "OperationsMetadata | None" = None,
        **kwargs,
    ) -> tuple | FalconMambaOutput:
        """Process input through the FalconMamba backbone.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
                Mutually exclusive with inputs_embeds.
            inputs_embeds: Pre-computed input embeddings of shape
                (batch_size, sequence_length, hidden_size). Mutually exclusive
                with input_ids.
            cache_params: Optional recurrent cache containing SSM and convolution
                states from previous generation steps.
            past_key_values: Alternative cache input (e.g. HybridCache from eSurge).
                Used when cache_params is None.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to config.output_hidden_states.
            cache_position: Optional position indices for cache update (unused).
            position_ids: Optional token position indices (aliased to
                ``cache_position`` for eSurge serving parity).
            attention_mask: Optional attention mask of shape (batch_size, sequence_length).
                If not provided, will be inferred from pad_token_id in input_ids.
            cache_metadata: eSurge packed metadata (query_start_loc, num_seqs).
            **kwargs: Additional keyword arguments (unused).

        Returns:
            FalconMambaOutput containing:
                - last_hidden_state: Final hidden states after all layers and normalization.
                - cache_params: Updated recurrent cache for autoregressive generation.
                - hidden_states: Optional tuple of per-layer hidden states.

        Raises:
            ValueError: If both or neither of input_ids and inputs_embeds are provided.
        """
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        all_hidden_states = () if output_hidden_states else None

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)
        if cache_params is None and past_key_values is not None:
            cache_params = past_key_values
        if cache_position is None and position_ids is not None:
            cache_position = position_ids
        if cache_params is None:
            cache_params = RecurrentCache.init_empty(self.config.num_cache_layers)
        if attention_mask is None:
            ragged_meta = getattr(cache_metadata, "ragged", None) if cache_metadata is not None else None
            if ragged_meta is None:
                ragged_meta = cache_metadata
            has_packed_metadata = ragged_meta is not None and getattr(ragged_meta, "query_start_loc", None) is not None
            if not has_packed_metadata and input_ids is not None and input_ids.shape[1] > 1:
                pad_id = getattr(self.config, "pad_token_id", None)
                if pad_id is None:
                    eos_id = getattr(self.config, "eos_token_id", None)
                    if isinstance(eos_id, (list, tuple)) and eos_id:
                        eos_id = eos_id[0]
                    pad_id = eos_id

                if pad_id is not None:
                    pad_id = int(pad_id)
                    valid = input_ids != pad_id
                    starts = jnp.sum(jnp.cumsum(valid, axis=-1) == 0, axis=-1)
                    positions = jnp.arange(input_ids.shape[1], dtype=jnp.int32)[None, :]
                    attention_mask = (positions >= starts[:, None]).astype("i4")
                else:
                    attention_mask = jnp.ones(inputs_embeds.shape[:2], dtype="i4")
            else:
                attention_mask = jnp.ones(inputs_embeds.shape[:2], dtype="i4")

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        segment_ids = packed_segment_ids_from_mask_info(mask_info, inputs_embeds.shape[1])
        hidden_states = inputs_embeds

        # Live recurrent-cache views are read/written by python index — any
        # allocated cache forces the trace path; the fresh ``init_empty``
        # placeholder (all-``None`` views) can ride the lax.scan path.
        views = cache_params.views if cache_params is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            cache_views=views,
            extra=self.config.is_looped,
        )
        cache_views = views if trace_layers else None

        if self.config.is_looped:

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                if shared_global_kv is not None or return_shared_kv:
                    raise NotImplementedError(
                        "FalconMambaModel does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                h_out, updated_view = block(
                    hidden_states=h,
                    cache_params=cache_view,
                    cache_position=cache_position,
                    attention_mask=attention_mask,
                    cache_metadata=cache_metadata,
                    segment_ids=segment_ids,
                )
                return DecoderLayerOutput(hidden_states=h_out, cache_view=updated_view)

            hidden_states, all_hidden_states, _, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=cache_params,
                trace_layers=trace_layers,
                can_scan=(
                    not has_cache_views and not (self.config.residual_in_fp32 and hidden_states.dtype != jnp.float32)
                ),
                scan_scope="text",
                output_hidden_states=output_hidden_states,
            )
        else:

            def _layer_loop(block, carry):
                """Per-layer step body for :meth:`nn.ModuleList.scan`.

                Threads ``(hidden_states, all_hidden_states, idx)`` through one
                FalconMamba :class:`FalconMambaBlock` (RMSNorm + Mamba mixer with
                residual). Optionally records the pre-layer hidden state and
                propagates the recurrent SSM cache view in-place on
                ``cache_params`` on the trace path.
                """
                hidden_states, all_hidden_states, idx = carry
                if output_hidden_states:
                    assert all_hidden_states is not None
                    all_hidden_states = (*all_hidden_states, hidden_states)
                with self._layer_stage_context(idx, layers=self.layers):
                    hidden_states, cache_view = block(
                        hidden_states=hidden_states,
                        cache_params=cache_params.views[idx] if trace_layers else None,
                        cache_position=cache_position,
                        attention_mask=attention_mask,
                        cache_metadata=cache_metadata,
                        segment_ids=segment_ids,
                    )
                hidden_states = self._mark_layer_stage_boundary(hidden_states, idx, layers=self.layers)
                if trace_layers:
                    cache_params[idx] = cache_view

                return hidden_states, all_hidden_states, idx + 1

            hidden_states, all_hidden_states, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, all_hidden_states, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )
        hidden_states = self.norm_f(hidden_states)
        if output_hidden_states:
            assert all_hidden_states is not None
            all_hidden_states = (*all_hidden_states, hidden_states)

        return FalconMambaOutput(
            last_hidden_state=hidden_states,
            past_key_values=cache_params,
            cache_params=cache_params,
            hidden_states=all_hidden_states,
        )

    def get_encoder(self):
        """Returns the encoder part of the model.

        Raises:
            NotImplementedError: FalconMamba is a decoder-only model without an encoder.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Returns the decoder part of the model.

        Returns:
            The model itself, as FalconMamba is a decoder-only architecture.
        """
        return self

    def get_lm_head(self):
        """Returns the language model head.

        Raises:
            NotImplementedError: The base model does not have a language model head.
        """
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Returns the token embedding layer.

        Returns:
            The token embedding module used by this model.
        """
        return self.embeddings


@register_module(TaskType.CAUSAL_LM, config=FalconMambaConfig, model_type="falcon_mamba")
class FalconMambaForCausalLM(BaseCausalLMModule[FalconMambaModel, FalconMambaConfig]):  # type: ignore
    """FalconMamba model with a causal language modeling head.

    This model combines the FalconMamba backbone with a language modeling head
    for next token prediction. It is suitable for text generation tasks and
    can be used with autoregressive decoding.

    The model uses the Mamba selective state space architecture for efficient
    sequence modeling with linear complexity in sequence length.

    Attributes:
        backbone: The FalconMamba base model.
        lm_head: Linear layer projecting hidden states to vocabulary logits.

    Example:
        ```python
        from easydel.modules.falcon_mamba import FalconMambaConfig, FalconMambaForCausalLM
        import spectrax as spx
        from spectrax import nn

        config = FalconMambaConfig(
            vocab_size=32000,
            hidden_size=2560,
            num_hidden_layers=64,
        )
        model = FalconMambaForCausalLM(config, rngs=spx.Rngs(0))

        # Generate text
        output = model(input_ids)
        logits = output.logits
        ```
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "falcon_mamba"
    _config_class = FalconMambaConfig

    def __init__(
        self,
        config: FalconMambaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the FalconMamba causal language model.

        Args:
            config: FalconMamba model configuration specifying architecture parameters.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: Numerical precision for matrix operations. Defaults to None.
            rngs: Random number generator state for parameter initialization.
        """
        super().__init__(
            config=config,
            base_model_class=FalconMambaModel,
            base_model_name="backbone",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
        )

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
        cache_metadata: "OperationsMetadata | None" = None,
        mask_info: MaskInfo | None = None,
        **kwargs,
    ) -> tuple | FalconMambaCausalLMOutput:
        """Process input and compute language modeling logits.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
                Mutually exclusive with inputs_embeds.
            inputs_embeds: Pre-computed input embeddings of shape
                (batch_size, sequence_length, hidden_size). Mutually exclusive
                with input_ids.
            cache_params: Optional recurrent cache containing SSM and convolution
                states from previous generation steps.
            past_key_values: Alternative cache input (e.g. HybridCache from eSurge).
                Used when cache_params is None.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to config.output_hidden_states.
            apply_lm_head: Whether to apply the language model head to compute
                vocabulary logits. Set to False to get only hidden states.
                Defaults to True.
            cache_position: Optional position indices for cache update (unused).
            position_ids: Optional token position indices (aliased to
                ``cache_position`` for eSurge serving parity).
            attention_mask: Optional attention mask of shape (batch_size, sequence_length).
            mask_info: Optional mask information; packed segment ids derived from it
                keep the conv and SSM state from leaking across packed documents.
            cache_metadata: eSurge packed metadata (query_start_loc, num_seqs).

        Returns:
            FalconMambaCausalLMOutput containing:
                - logits: Vocabulary logits for next token prediction, or None if
                    apply_lm_head=False.
                - cache_params: Updated recurrent cache for autoregressive generation.
                - hidden_states: Optional tuple of per-layer hidden states.
        """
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

        logits = None
        if apply_lm_head:
            logits = self.compute_lm_logits(outputs.last_hidden_state)

        return FalconMambaCausalLMOutput(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            logits=logits,
            cache_params=outputs.cache_params,
            hidden_states=outputs.hidden_states,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Update model kwargs for the next generation step.

        Extracts and updates the cache from model outputs for autoregressive
        generation.

        Args:
            model_outputs: Output from the previous generation step.
            model_kwargs: Current model keyword arguments.

        Returns:
            Updated model_kwargs with the new cache_params.
        """
        model_kwargs["cache_params"] = model_outputs.cache_params
        return model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        **kwargs,
    ):
        """Prepare inputs for autoregressive text generation.

        Initializes the recurrent cache if not provided and prepares all
        required inputs for the generation loop.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
            max_length: Maximum length of the generated sequence.
            pad_token_id: Token ID used for padding.
            starts: Optional starting position for generation.
            **kwargs: Additional arguments including cache_params, attention_mask,
                and cache_position.

        Returns:
            Dictionary of prepared inputs for the model call.
        """
        from spectrax import PartitionAxis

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
            cache_params=cache_params,
            attention_mask=attention_mask,
            cache_position=cache_position,
        )

    def get_encoder(self):
        """Returns the encoder part of the model.

        Raises:
            NotImplementedError: FalconMamba is a decoder-only model without an encoder.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Returns the decoder part of the model.

        Returns:
            The backbone decoder module.
        """
        return self.backbone.get_decoder()

    def get_lm_head(self):
        """Returns the language model head.

        Returns:
            The linear layer used to project hidden states to vocabulary logits.
        """
        return self.lm_head

    def get_embedding(self):
        """Returns the token embedding layer.

        Returns:
            The token embedding module from the backbone model.
        """
        return self.backbone.get_embedding()
