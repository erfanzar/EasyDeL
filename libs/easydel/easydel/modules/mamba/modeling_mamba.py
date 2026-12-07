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

"""Spectrax implementation of the Mamba (selective SSM) language model.

Mamba is an attention-free sequence model: each block runs an input-
dependent linear-time recurrence ``h_t = A_t h_{t-1} + B_t x_t`` whose
``A_t`` / ``B_t`` / ``C_t`` are produced by content-dependent projections
(``selective`` SSM). The KV cache is replaced by a fixed-size SSM state
plus a small 1-D conv state, exposed via :class:`RecurrentCache` /
:class:`RecurrentCacheView`. This file contains:

- :class:`MambaMixer`: the selective SSM block (input projection, depth-wise
  conv, ``A``/``B``/``C``/``D`` projections, output projection).
- :class:`MambaBlock`: pre-norm wrapper around the mixer.
- :class:`MambaModel` / :class:`MambaForCausalLM`: backbone and LM head.
"""

import typing as tp

import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jaxtyping import Array
from spectrax import apply_logical_sharding, common_types, nn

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
    """Output container for :class:`MambaModel`.

    Mirrors :class:`BaseModelOutput` but swaps the transformer KV cache for a
    :class:`RecurrentCache` or :class:`HybridCache` carrying the per-layer SSM
    state and rolling conv window. ``last_hidden_state`` is the model trunk
    output after final RMSNorm of shape ``(batch, seq_len, hidden_size)``;
    ``hidden_states`` is the optional per-layer trace.
    """

    last_hidden_state: Array = None
    cache: HybridCache | RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None
    past_key_values: HybridCache | RecurrentCache | None = None


@auto_pytree
class MambaCausalLMOutput(BaseModelOutput):
    """Output container for :class:`MambaForCausalLM`.

    Adds the LM-head logits ``(batch, seq_len, vocab_size)`` on top of
    :class:`MambaOutput`. The ``cache`` / ``past_key_values`` field must be
    threaded back into the next call during streaming generation — without it
    the SSM recurrence restarts from zero state.
    """

    logits: Array = None
    cache: HybridCache | RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None
    last_hidden_state: Array | None = None
    past_key_values: HybridCache | RecurrentCache | None = None


# Mamba mixer front-end convolution: the shared channel-major layer (same parameter names/layout).
MambaConv1D = ChannelMajorConv1D


class MambaMixer(Mamba1Mixer):
    """Selective state-space mixer ("S6") block — Mamba's attention replacement.

    Thin :class:`~easydel.layers.linear_attention.Mamba1Mixer` specialization
    preserving Mamba's exact HF parameter layout (``conv1d``, ``in_proj``,
    ``x_proj``, ``dt_proj``, ``out_proj``, ``A_log``, ``D``) and ``forward``
    signature (``cache``, ``position_ids``, ``attention_mask``,
    ``segment_ids``, ``cache_metadata``).
    """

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
        """Initialize Mamba selective state space mixer.

        Args:
            config (MambaConfig): Model configuration with SSM parameters.
            layer_idx (int): Index of this layer in the model.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (str | lax.Precision | None, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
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
        """Run the gated selective-scan over a chunk of tokens.

        Args:
            input_states: ``(batch, seq_len, hidden_size)`` block input.
            cache: Per-layer recurrent cache view. ``None`` skips state
                threading entirely (training-only).
            position_ids: Unused by the recurrence; accepted for signature
                compatibility with attention layers.
            attention_mask: ``(batch, seq_len)`` boolean/0-1 mask.
            segment_ids: Optional packed document segment IDs.
            cache_metadata: Optional eSurge packed metadata carrying
                ``query_start_loc``, ``num_seqs`` / ``request_distribution``,
                and optional ``recurrent_state_indices``.

        Returns:
            tuple: ``(contextualized_states, cache_view)``.
        """
        return Mamba1Mixer.forward(
            self,
            input_states=input_states,
            cache_params=cache,
            cache_position=position_ids,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            cache_metadata=cache_metadata,
        )


class MambaBlock(spx.Module):
    """Pre-norm wrapper around a :class:`MambaMixer`.

    A Mamba layer is just ``residual + mixer(RMSNorm(x))`` — there is no
    second feed-forward, the mixer's gated MLP-on-channels already plays
    that role. When ``config.residual_in_fp32`` is set, the residual stream
    is upcast to fp32 to bound numerical drift across many recurrent steps
    (Mamba accumulates information through the SSM rather than re-attending,
    so error in the residual compounds layer-to-layer).

    Attributes:
        norm (RMSNorm): Pre-mixer RMS normalization at ``layer_norm_epsilon``.
        mixer (MambaMixer): The selective-scan block, optionally rematerialized
            via :func:`auto_remat` according to the config's checkpointing policy.
        residual_in_fp32 (bool): Whether the residual is kept in float32.
    """

    def __init__(
        self,
        config: MambaConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Mamba block.

        Args:
            config (MambaConfig): Model configuration.
            layer_idx (int): Index of this layer in the model.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (str | lax.Precision | None, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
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
            MambaMixer,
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
        cache: RecurrentCacheView | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        """Apply the pre-norm Mamba block ``x = x + mixer(RMSNorm(x))``.

        Args:
            hidden_states: ``(batch, seq_len, hidden_size)`` block input.
            cache: Per-layer recurrent state (``conv_state`` + ``ssm_state``)
                threaded through during streaming decode; ``None`` for the
                training/non-cached path.
            position_ids: Forwarded to the mixer for signature parity; unused
                by the SSM recurrence itself.
            attention_mask: ``(batch, seq_len)`` mask used inside the mixer to
                zero out padding tokens before they enter the conv/SSM state.
            segment_ids: Optional packed document segment IDs.
            cache_metadata: Optional eSurge packed metadata forwarded to the mixer.

        Returns:
            tuple: ``(hidden_states, cache_view)``. The output keeps the input
            shape; ``cache_view`` is the mixer's updated cache view (or ``None``).
        """
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        if self.residual_in_fp32:
            residual = residual.astype(jnp.float32)
        hidden_states, cache = self.mixer(
            hidden_states,
            cache,
            position_ids,
            attention_mask,
            segment_ids,
            cache_metadata,
        )
        hidden_states = residual + hidden_states
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return hidden_states, cache


@register_module(TaskType.BASE_MODULE, config=MambaConfig, model_type="mamba")
class MambaModel(EasyDeLBaseModule):
    """Mamba (S6) base trunk: token embedding + stack of :class:`MambaBlock` + final RMSNorm.

    There is no positional embedding and no attention — sequence ordering is
    encoded entirely by the causal SSM recurrence. Each block contributes a
    :class:`RecurrentCacheView` to the trunk's :class:`RecurrentCache` so that
    autoregressive decode runs in O(1) time per token by stepping the cached
    SSM/conv state instead of replaying the prefix.

    Attributes:
        embeddings (Embed): Token embedding ``(vocab_size, hidden_size)``.
        layers (nn.ModuleList[MambaBlock]): ``num_hidden_layers`` mixer blocks,
            assigned to pipeline stages via :func:`spx.assign_stage`.
        norm_f (RMSNorm): Final RMSNorm applied to the trunk output.
    """

    def __init__(
        self,
        config: MambaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize Mamba base model.

        Args:
            config (MambaConfig): Model configuration with SSM parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (str | lax.Precision | None, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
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
                    MambaBlock(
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
        """Embed tokens and run them through every Mamba layer, threading the cache.

        The trunk is executed via :meth:`nn.ModuleList.scan`; the trace-vs-scan
        decision follows ``config.scan_layers`` and is forced to the python
        trace path whenever live cache views are present.
        At each step the per-layer :class:`RecurrentCacheView` is read from
        ``cache.views[idx]`` and the updated view is written back in-place;
        passing ``cache=None`` causes a fresh empty cache to be allocated, which
        is what training and one-shot prefill rely on.

        Args:
            input_ids: ``(batch, seq_len)`` int32 token ids. Mutually exclusive
                with ``inputs_embeds``.
            inputs_embeds: Pre-embedded ``(batch, seq_len, hidden_size)`` input
                used when token embeddings come from elsewhere.
            cache: Recurrent or hybrid cache with one slot per layer; updated in
                place and returned on the output.
            past_key_values: Alternative cache input (e.g. :class:`HybridCache`
                from eSurge), used when ``cache`` is ``None``.
            position_ids: Forwarded to layers for signature compatibility but
                ignored by the recurrence. Reconstructed from the
                ``MaskInfo``'s ``q_position_ids`` when not provided.
            attention_mask: ``(batch, seq_len)`` 0/1 padding mask. Used by the
                mixer to gate out padding contributions to the SSM state.
            mask_info: Optional mask information for packed sequences.
            cache_metadata: Optional eSurge packed metadata carrying
                ``query_start_loc``, ``num_seqs`` / ``request_distribution``,
                and ``recurrent_state_indices``.
            output_hidden_states: When true, return the per-layer trace
                including the post-final-norm output. Defaults to
                ``config.output_hidden_states``.
            **kwargs: Ignored (retained for cross-model call-site parity).

        Returns:
            MambaOutput: ``last_hidden_state`` of shape ``(batch, seq_len,
            hidden_size)``, the (possibly mutated) ``cache`` / ``past_key_values``,
            and an optional tuple of per-layer hidden states.

        Raises:
            ValueError: If exactly one of ``input_ids`` and ``inputs_embeds``
                is not provided.
        """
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
        if attention_mask is None:
            attention_mask = jnp.ones((inputs_embeds.shape[0], sequence_length), "b1")
        else:
            if attention_mask.dtype != jnp.bool:
                attention_mask = jnp.astype(attention_mask == 1, "b1")

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        segment_ids = packed_segment_ids_from_mask_info(mask_info, sequence_length)

        if position_ids is None:
            position_ids = mask_info.q_position_ids
        if cache is None and past_key_values is not None:
            cache = past_key_values
        if cache is None:
            cache = RecurrentCache.init_empty(self.config.num_cache_layers)

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None

        # Live recurrent-cache views are read/written by python index — any
        # allocated cache forces the trace path; the fresh ``init_empty``
        # placeholder (all-``None`` views) can ride the lax.scan path.
        views = cache.views if cache is not None else None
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
                        "MambaModel does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                h_out, updated_view = block(
                    hidden_states=h,
                    cache=cache_view,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    segment_ids=segment_ids,
                    cache_metadata=cache_metadata,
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

            def _layer_loop(block, carry):
                """Run a single :class:`MambaBlock` and update the SSM cache.

                Carry: ``(hidden_states, all_hidden_states, layer_index)``. Reads
                the layer's :class:`RecurrentCacheView` from ``cache.views[idx]``
                and writes the updated view back into ``cache[idx]`` on the
                trace path.
                """
                hidden_states, all_hidden_states, idx = carry
                with self._layer_stage_context(idx, layers=self.layers):
                    hidden_states, cache_view = block(
                        hidden_states=hidden_states,
                        cache=cache.views[idx] if trace_layers else None,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        segment_ids=segment_ids,
                        cache_metadata=cache_metadata,
                    )
                hidden_states = self._mark_layer_stage_boundary(hidden_states, idx, layers=self.layers)
                if trace_layers:
                    cache[idx] = cache_view
                if output_hidden_states:
                    assert all_hidden_states is not None
                    all_hidden_states = (*all_hidden_states, hidden_states)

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

        return MambaOutput(
            last_hidden_state=hidden_states,
            cache=cache,
            past_key_values=cache,
            hidden_states=all_hidden_states,
        )

    def get_encoder(self):
        """
        Returns the encoder part of the model's graph definition.
        Decoder-Only models don't have an encoder.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        """
        return self

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        Base Models don't have a Language Model Head.
        """
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """
        Returns the embedding layer of the module.
        """
        return self.embeddings


@register_module(TaskType.CAUSAL_LM, config=MambaConfig, model_type="mamba")
class MambaForCausalLM(BaseCausalLMModule[MambaModel, MambaConfig]):  # type: ignore
    """Causal language model wrapper around :class:`MambaModel`.

    Adds an LM head on top of the SSM trunk. Because every layer is recurrent,
    autoregressive sampling is O(1) per token in sequence length once the cache
    is primed (cf. transformers, which still need to attend to a growing KV
    cache). The :class:`RecurrentCache` returned alongside the logits MUST be
    threaded into the next call — there is no recoverable state otherwise.

    Attributes:
        backbone (MambaModel): The SSM trunk; stored under the name
            ``"backbone"`` (not ``"model"``) to match the upstream Mamba
            checkpoint layout.
        lm_head: Tied or independent vocab projection produced by
            :class:`BaseCausalLMModule`.
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "mamba"
    _config_class = MambaConfig

    def __init__(
        self,
        config: MambaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Mamba model for causal language modeling.

        Args:
            config (MambaConfig): Model configuration with SSM parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (str | lax.Precision | None, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            base_model_class=MambaModel,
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
        """Run the SSM trunk and (optionally) project to vocab logits.

        Args:
            input_ids: ``(batch, seq_len)`` int32 token ids. Mutually exclusive
                with ``inputs_embeds``.
            inputs_embeds: Pre-embedded ``(batch, seq_len, hidden_size)`` inputs.
            cache: Recurrent or hybrid cache (per-layer ``conv_state`` +
                ``ssm_state``) threaded across decoding steps.
            past_key_values: Alternative cache input (e.g. :class:`HybridCache`
                from eSurge), used when ``cache`` is ``None``.
            position_ids: Accepted for signature parity; unused by the SSM.
            apply_lm_head: When ``False`` the LM projection is skipped and
                ``logits`` is left ``None`` — useful for distillation, value
                heads, or trace-only calls.
            attention_mask: ``(batch, seq_len)`` padding mask forwarded to the
                trunk.
            output_hidden_states: Optional per-layer hidden state trace.
            mask_info: Packed document boundaries forwarded unchanged to the trunk.
            cache_metadata: Optional eSurge packed metadata forwarded to the trunk.
            **kwargs: Ignored (consumed for cross-model call-site parity).

        Returns:
            MambaCausalLMOutput: ``logits`` of shape ``(batch, seq_len, vocab)``
            when ``apply_lm_head`` is true, the trunk's ``last_hidden_state``,
            the updated ``cache`` / ``past_key_values``, and the optional
            per-layer hidden states.
        """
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

        logits = None
        if apply_lm_head:
            logits = self.compute_lm_logits(mamba_outputs.last_hidden_state)

        return MambaCausalLMOutput(
            logits=logits,
            cache=mamba_outputs.cache,
            past_key_values=mamba_outputs.past_key_values,
            hidden_states=mamba_outputs.hidden_states,
            last_hidden_state=mamba_outputs.last_hidden_state,
        )

    def update_inputs_for_generation(
        self,
        outputs: MambaOutput,
        model_kwargs: dict[str, tp.Any],
        **kwargs,
    ) -> dict[str, tp.Any]:
        """Forward the updated recurrent cache into the next generation step.

        Unlike transformers, Mamba's ``cache`` is the only carrier of
        sequence context across decoding steps — token ids do *not* need to be
        re-prefilled. This hook simply lifts ``outputs.cache`` into
        ``model_kwargs`` so the generation loop's next ``forward`` keeps
        evolving the same SSM/conv state.

        Args:
            outputs: The :class:`MambaCausalLMOutput`/``MambaOutput`` returned
                by the previous step.
            model_kwargs: Mutable kwargs dict for the next call.
            **kwargs: Ignored.

        Returns:
            dict: ``model_kwargs`` with ``"cache"`` set to the latest state.
        """
        model_kwargs["cache"] = outputs.get("cache", None)
        return model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        **kwargs,
    ):
        """Allocate the per-layer recurrent cache for a new generation run.

        Builds a :class:`RecurrentCache` shaped for this model's
        ``intermediate_size``, ``state_size`` and ``conv_kernel`` if one was
        not supplied, then defers to :meth:`prepare_inputs_for_call` to wire
        up ``attention_mask`` / ``position_ids`` defaults. Unlike transformer
        models, ``max_length`` does not affect cache allocation: the cache
        size is constant per batch element regardless of generated length.

        Args:
            input_ids: Prompt tokens; only the batch dimension is read here.
            max_length: Generation budget; accepted for API parity but not
                used for cache shaping.
            pad_token_id: Padding id used to construct the default attention
                mask in the parent helper.
            starts: Optional starting offset, forwarded to
                :meth:`prepare_inputs_for_call`.
            **kwargs: May carry an existing ``cache``, ``attention_mask`` or
                ``position_ids`` to override the defaults.

        Returns:
            dict: Kwargs dict consumable by :meth:`forward`, containing the
            (possibly fresh) ``cache``, ``attention_mask`` and ``position_ids``.
        """
        from spectrax import PartitionAxis

        from easydel.caching import RecurrentCache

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

        return self.prepare_inputs_for_call(
            cache=cache,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )

    def get_encoder(self):
        """
        Returns the encoder part of the model's graph definition.
        Decoder-Only models don't have an encoder.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        """
        return self.backbone.get_decoder()

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        """
        return self.lm_head

    def get_embedding(self):
        """
        Returns the embedding layer of the module.
        """
        return self.backbone.get_embedding()
