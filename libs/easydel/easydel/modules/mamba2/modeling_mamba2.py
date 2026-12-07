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
"""Spectrax implementation of the Mamba-2 (SSD) language model.

Mamba-2 generalises Mamba's selective recurrence to a *grouped* structured
state-space dual (SSD) form: heads are arranged as ``num_heads`` x
``head_dim``, ``B``/``C`` are shared across ``n_groups`` head-groups, and
the recurrence is computed in chunks of ``chunk_size``, which makes the
update mathematically equivalent to a structured masked attention. The
fixed-size SSM state is exposed via :class:`RecurrentCache` /
:class:`RecurrentCacheView`. Module exports include the SSD mixer
(:class:`Mamba2Mixer`), the pre-norm decoder block, and the
:class:`Mamba2Model` / :class:`Mamba2ForCausalLM` task heads.
"""

import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from jax import lax
from jaxtyping import Array
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesMetadata,
    RecurrentCache,
    RecurrentCacheView,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput, DecoderLayerOutput
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info
from easydel.infra.utils import auto_remat
from easydel.layers import Embed, RMSNormGated
from easydel.layers import RMSNorm as Mamba2RMSNorm
from easydel.layers.attention import MaskInfo
from easydel.layers.linear_attention import Mamba2Mixer as _SharedMamba2Mixer
from easydel.modules._base import BaseCausalLMModule

from .mamba2_configuration import Mamba2Config as Mamba2Config


@auto_pytree
class Mamba2Output(BaseModelOutput):
    """Output container for :class:`Mamba2Model`.

    Carries ``last_hidden_state`` of shape ``(batch, seq_len, hidden_size)``
    after the final RMSNorm and the per-layer recurrent state under
    ``cache_params`` / ``past_key_values``.
    """

    last_hidden_state: Array = None
    cache_params: HybridCache | RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None
    past_key_values: HybridCache | RecurrentCache | None = None


@auto_pytree
class Mamba2CausalLMOutput(BaseModelOutput):
    """Output container for :class:`Mamba2ForCausalLM`.

    Adds vocab logits ``(batch, seq_len, vocab_size)`` on top of
    :class:`Mamba2Output`. ``cache_params`` / ``past_key_values`` MUST be
    threaded through the generation loop — without it the SSD recurrence
    restarts from zero state on every step.
    """

    logits: Array = None
    cache_params: HybridCache | RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None
    past_key_values: HybridCache | RecurrentCache | None = None


class MambaRMSNormGated(RMSNormGated):
    """Mamba-2 gated normalization defaulting to gate-then-RMSNorm.

    Thin :class:`RMSNormGated` specialization that preserves Mamba-2's
    default ``norm_before_gate=False`` and single-dtype ``dtype`` constructor
    signature (forwarding it to both ``dtype`` and ``param_dtype``) as well as
    optional mean-centered LayerNorm via ``rms_norm=False``.
    """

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
        """Initialize Mamba-2 gated normalization without changing checkpoint paths.

        Args:
            hidden_size: Dimensionality of the hidden states.
            eps: Small constant for numerical stability. Defaults to ``1e-6``.
            dtype: Parameter and compute dtype. Defaults to ``jnp.float32``.
            norm_before_gate: Normalize before SiLU gating. Defaults to ``False``.
            rms_norm: Use RMSNorm, or mean-centered LayerNorm when ``False``.
                Defaults to ``True``.
            rngs: Optional RNG state. Defaults to ``None`` (seed 0).
        """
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
    """State-space-dual ("SSD") mixer — Mamba-2's per-layer attention substitute.

    Thin :class:`~easydel.layers.linear_attention.Mamba2Mixer` specialization
    preserving Mamba-2's ungrouped gate-then-RMSNorm checkpoint contract,
    HF parameter paths, and positional ``forward`` signature.
    """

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
        """Initialize Mamba2Mixer.

        Args:
            config (Mamba2Config): Model configuration.
            layer_idx (int): Index of this layer in the model.
            dtype (jnp.dtype, optional): Computation dtype. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Parameter dtype. Defaults to jnp.bfloat16.
            precision (str | lax.Precision | None, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        # HF Mamba2 checkpoints use ungrouped gate-then-RMSNorm regardless of
        # the legacy config flags. Keep that checkpoint computation as the mixer contract.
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
        """Run the SSD mixer over a chunk of tokens.

        Args:
            input_states: ``(batch, seq_len, hidden_size)`` block input.
            cache_params: Per-layer cache view (rolling ``conv_state`` plus
                ``recurrent_state``). ``None`` skips state threading.
            cache_position: Accepted for signature parity with attention layers.
            attention_mask: Optional ``(batch, seq_len)`` 0/1 padding mask.
            segment_ids: Optional packed document segment IDs.
            cache_metadata: Optional eSurge packed metadata.

        Returns:
            tuple: ``(contextualized_states, cache_view)``.
        """
        del cache_position
        return super().forward(
            hidden_states=input_states,
            mask_info=None,
            cache_view=cache_params,
            cache_metadata=cache_metadata,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
        )


class Mamba2Block(spx.Module):
    """Pre-norm wrapper around a :class:`Mamba2Mixer`.

    A Mamba-2 layer is just ``residual + mixer(RMSNorm(x))``; there is no
    separate FFN — the gated channel projection inside the mixer plays the
    feed-forward role. With ``residual_in_fp32`` enabled the residual stream
    is upcast to fp32 to bound numerical drift across many recurrent steps,
    which matters more for SSMs than for transformers because each layer's
    output flows through a long sequential recurrence rather than a fresh
    softmax.

    Attributes:
        norm (RMSNorm): Pre-mixer RMSNorm at ``layer_norm_epsilon``.
        mixer (Mamba2Mixer): The SSD mixer, optionally rematerialized via
            :func:`auto_remat` per the config's checkpointing policy.
        residual_in_fp32 (bool): Cast the residual to fp32 before adding.
    """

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
        """Initialize Mamba2Block.

        Args:
            config (Mamba2Config): Model configuration.
            layer_idx (int): Index of this layer in the model.
            dtype (jnp.dtype, optional): Computation dtype. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Parameter dtype. Defaults to jnp.bfloat16.
            precision (str | lax.Precision | None, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = Mamba2RMSNorm(
            dim=config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        block = Mamba2Mixer
        block = auto_remat(
            block,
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
        segment_ids: Array | None = None,
        cache_metadata: OperationsMetadata | RaggedPagesMetadata | None = None,
    ) -> Array:
        """Apply Mamba2 block with pre-normalization and residual connection.

        Args:
            hidden_states (Array): Input tensor of shape [batch, seq_len, hidden_size].
            cache_params (RecurrentCacheView | None, optional): Cache for generation. Defaults to None.
            cache_position (Array | None, optional): Position indices for cache. Defaults to None.
            attention_mask (Array | None, optional): Attention mask of shape [batch, seq_len]. Defaults to None.
            segment_ids (Array | None, optional): Optional packed document segment IDs.
            cache_metadata (OperationsMetadata | RaggedPagesMetadata | None, optional):
                Optional eSurge packed metadata forwarded to the mixer.

        Returns:
            tuple: A tuple containing:
                - hidden_states (Array): Output tensor of shape [batch, seq_len, hidden_size].
                - cache_params (RecurrentCacheView | None): Updated cache state.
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
            segment_ids,
            cache_metadata,
        )
        hidden_states = residual + hidden_states
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return hidden_states, cache_params  # pyright: ignore[reportReturnType]


@register_module(TaskType.BASE_MODULE, config=Mamba2Config, model_type="mamba2")
class Mamba2Model(EasyDeLBaseModule):
    """Mamba-2 base trunk: embeddings + stack of :class:`Mamba2Block` + final RMSNorm.

    No positional embedding and no attention — sequence ordering is encoded
    entirely by the SSD recurrence. Each block contributes a per-layer
    :class:`RecurrentCacheView` to the trunk's :class:`RecurrentCache` so
    that streaming decode runs in O(1) time per token by stepping the
    rolling conv buffer and the per-head SSM state.

    Attributes:
        embeddings (Embed): Token embedding ``(vocab_size, hidden_size)``.
        layers (nn.ModuleList[Mamba2Block]): ``num_hidden_layers`` SSD blocks
            assigned to pipeline stages via :func:`spx.assign_stage`.
        norm_f (RMSNorm): Final RMS normalization applied to trunk output.
    """

    def __init__(
        self,
        config: Mamba2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize Mamba2Model.

        Args:
            config (Mamba2Config): Model configuration.
            dtype (jnp.dtype, optional): Computation dtype. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Parameter dtype. Defaults to jnp.bfloat16.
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
                config.vocab_size,
                config.hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        self.layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    Mamba2Block(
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
            self.norm_f = Mamba2RMSNorm(
                config.hidden_size,
                eps=config.layer_norm_epsilon,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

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
        """Forward pass through Mamba2 model.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape [batch, seq_len].
                Mutually exclusive with inputs_embeds. Defaults to None.
            inputs_embeds (Array | None, optional): Pre-computed input embeddings of shape
                [batch, seq_len, hidden_size]. Mutually exclusive with input_ids. Defaults to None.
            cache_params (HybridCache | RecurrentCache | None, optional): Cache containing states
                for all layers. Used for efficient autoregressive generation. Defaults to None.
            past_key_values (HybridCache | RecurrentCache | None, optional): Alternative cache input
                (e.g. :class:`HybridCache` from eSurge), used when ``cache_params`` is ``None``.
            output_hidden_states (bool | None, optional): Whether to return hidden states from all layers.
                Defaults to None (uses config value).
            cache_position (Array | None, optional): Position indices for cache updates. Defaults to None.
            position_ids (Array | None, optional): Token position indices aliased to ``cache_position``
                for eSurge serving parity.
            attention_mask (Array | None, optional): Mask of shape [batch, seq_len] where 1 indicates
                valid tokens and 0 indicates padding. Defaults to None.
            mask_info (MaskInfo | None, optional): Optional mask information for packed sequences.
            cache_metadata (OperationsMetadata | RaggedPagesMetadata | None, optional):
                Optional eSurge packed metadata carrying ``query_start_loc``, ``num_seqs`` /
                ``request_distribution``, and ``recurrent_state_indices``.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            Mamba2Output: Object containing:
                - last_hidden_state (Array): Final hidden states of shape [batch, seq_len, hidden_size].
                - cache_params (HybridCache | RecurrentCache | None): Updated cache for next iteration.
                - past_key_values (HybridCache | RecurrentCache | None): Alias of ``cache_params``.
                - hidden_states (tuple[Array] | None): Hidden states from all layers if output_hidden_states=True.

        Raises:
            ValueError: If both input_ids and inputs_embeds are specified or both are None.
        """
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        all_hidden_states = () if output_hidden_states else None

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)
        if cache_params is None and past_key_values is not None:
            cache_params = past_key_values
        if cache_position is None and position_ids is not None:
            cache_position = position_ids
        if cache_params is None:
            cache_params = RecurrentCache.init_empty(self.config.num_cache_layers)
        if attention_mask is None:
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
                        "Mamba2Model does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                h_out, updated_view = block(
                    hidden_states=h,
                    cache_params=cache_view,
                    cache_position=cache_position,
                    attention_mask=attention_mask,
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
                """Run a single Mamba-2 SSD block and update its recurrent cache.

                Carry: ``(hidden_states, all_hidden_states, layer_index)``. The
                per-layer :class:`RecurrentCacheView` is read from
                ``cache_params.views[idx]`` and the updated view is written back
                into ``cache_params[idx]`` on the trace path.
                """
                hidden_states, all_hidden_states, idx = carry
                with self._layer_stage_context(idx, layers=self.layers):
                    hidden_states, cache_view = block(
                        hidden_states=hidden_states,
                        cache_params=cache_params.views[idx] if trace_layers else None,
                        cache_position=cache_position,
                        attention_mask=attention_mask,
                        segment_ids=segment_ids,
                        cache_metadata=cache_metadata,
                    )
                hidden_states = self._mark_layer_stage_boundary(hidden_states, idx, layers=self.layers)
                if trace_layers:
                    cache_params[idx] = cache_view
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

        return Mamba2Output(
            last_hidden_state=hidden_states,
            cache_params=cache_params,
            past_key_values=cache_params,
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


@register_module(TaskType.CAUSAL_LM, config=Mamba2Config, model_type="mamba2")
class Mamba2ForCausalLM(BaseCausalLMModule[Mamba2Model, Mamba2Config]):  # type: ignore
    """Causal LM head wrapper around :class:`Mamba2Model`.

    Stacks an LM projection on the SSD trunk. Decoding cost per token is
    independent of generated length once the cache is primed because the
    SSD recurrence advances in O(num_heads * head_dim * state_size) per
    step rather than the O(seq_len) of a transformer attending to a
    growing KV cache. The :class:`RecurrentCache` returned alongside the
    logits MUST be threaded back into the next call.

    Attributes:
        backbone (Mamba2Model): SSM trunk; named ``"backbone"`` (not
            ``"model"``) to match upstream Mamba checkpoint layouts.
        lm_head: Vocab projection produced by :class:`BaseCausalLMModule`.
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "mamba2"
    _config_class = Mamba2Config

    def __init__(
        self,
        config: Mamba2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize Mamba2ForCausalLM.

        Args:
            config (Mamba2Config): Model configuration.
            dtype (jnp.dtype, optional): Computation dtype. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Parameter dtype. Defaults to jnp.bfloat16.
            precision (str | lax.Precision | None, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            base_model_class=Mamba2Model,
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
        """Forward pass for causal language modeling.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape [batch, seq_len].
                Mutually exclusive with inputs_embeds. Defaults to None.
            inputs_embeds (Array | None, optional): Pre-computed input embeddings of shape
                [batch, seq_len, hidden_size]. Mutually exclusive with input_ids. Defaults to None.
            cache_params (HybridCache | RecurrentCache | None, optional): Cache containing states
                for all layers. Used for efficient autoregressive generation. Defaults to None.
            past_key_values (HybridCache | RecurrentCache | None, optional): Alternative cache input
                (e.g. :class:`HybridCache` from eSurge), used when ``cache_params`` is ``None``.
            output_hidden_states (bool | None, optional): Whether to return hidden states from all layers.
                Defaults to None (uses config value).
            apply_lm_head (bool, optional): Whether to apply language modeling head to produce logits.
                Set to False to get only hidden states. Defaults to True.
            cache_position (Array | None, optional): Position indices for cache updates. Defaults to None.
            position_ids (Array | None, optional): Token position indices aliased to ``cache_position``
                for eSurge serving parity.
            attention_mask (Array | None, optional): Mask of shape [batch, seq_len] where 1 indicates
                valid tokens and 0 indicates padding. Defaults to None.
            mask_info: Packed document boundaries forwarded unchanged to the trunk.
            cache_metadata (OperationsMetadata | RaggedPagesMetadata | None, optional):
                Optional eSurge packed metadata forwarded to the trunk.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            Mamba2CausalLMOutput: Object containing:
                - logits (Array | None): Next-token prediction logits of shape [batch, seq_len, vocab_size]
                  if apply_lm_head=True, otherwise None.
                - cache_params (HybridCache | RecurrentCache | None): Updated cache for next iteration.
                - past_key_values (HybridCache | RecurrentCache | None): Alias of ``cache_params``.
                - hidden_states (tuple[Array] | None): Hidden states from all layers if output_hidden_states=True.
        """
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

        logits = None
        if apply_lm_head:
            logits = self.compute_lm_logits(mamba_outputs.last_hidden_state)

        return Mamba2CausalLMOutput(
            logits=logits,
            cache_params=mamba_outputs.cache_params,
            past_key_values=mamba_outputs.past_key_values,
            hidden_states=mamba_outputs.hidden_states,
            last_hidden_state=mamba_outputs.last_hidden_state,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        **kwargs,
    ):
        """Prepare model inputs for text generation.

        Initializes or retrieves the recurrent cache and prepares all
        necessary inputs for the generation loop. Creates a Mamba2-specific
        cache configuration with multi-head SSM states.

        Args:
            input_ids: Input token IDs to start generation from.
            max_length (int): Maximum sequence length for generation.
            pad_token_id (int): Token ID used for padding.
            starts (int | None, optional): Starting position for generation.
                Defaults to None.
            **kwargs: Additional keyword arguments including cache_params,
                cache_position, and attention_mask.

        Returns:
            dict: Prepared inputs including cache_params, attention_mask,
                and cache_position for the generation loop.
        """
        from spectrax import PartitionAxis

        from easydel.caching import RecurrentCache, RecurrentCacheConfig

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
            attention_mask=attention_mask,
            cache_params=cache_params,
            cache_position=cache_position,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Update model inputs for the next generation step.

        Extracts the updated cache from model outputs and adds it to the
        model kwargs for the next forward pass during autoregressive generation.
        Also updates the sequence position in the cache.

        Args:
            model_outputs (Mamba2CausalLMOutput): Model outputs from the current
                generation step containing the updated cache_params.
            model_kwargs (dict): Current model keyword arguments to be updated.

        Returns:
            dict: Updated model kwargs with the new cache state for the next
                generation step.
        """
        if model_outputs.cache_params is not None and hasattr(model_outputs.cache_params, "update_seq"):
            model_outputs.cache_params.update_seq(1)
        model_kwargs["cache_params"] = model_outputs.cache_params
        return model_kwargs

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
