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

"""Spectrax implementation of the GIDD diffusion language model."""

import typing as tp
import warnings

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import AttentionLayerOutput, BaseModelOutput, CausalLMOutput, DecoderLayerOutput
from easydel.infra.sequence_packing import pairwise_attention_mask_from_mask_info
from easydel.infra.utils import ArrayParam
from easydel.layers import ColumnParallelLinear, RowParallelLinear, dense_qkv_layout
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule
from easydel.layers.mlp import UngatedMLP
from easydel.layers.norms import RMSNorm
from easydel.modules._base import BaseDecoderModel, TransformerDecoderLayer

from .gidd_configuration import GiddConfig


def _squared_relu(x: jax.Array) -> jax.Array:
    """Elementwise squared ReLU activation ``ReLU(x) ** 2``."""
    return jax.nn.relu(x) ** 2


class GiddMLP(UngatedMLP):
    """Two-layer fan-in scaled squared-ReLU feed-forward block for GIDD."""

    _use_bias_attr = "mlp_bias"
    _initializer_range_attr = "init_scale"
    _scale = "fan_in"
    _checkpoint_names = ("mlp_up", None, "mlp_down", None)

    def __init__(
        self,
        config: GiddConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GIDD squared-ReLU MLP block."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            act_fn=_squared_relu,
        )


class GiddAttention(AttentionModule):
    """Bidirectional attention with noise masking and log-init QK-norm scale."""

    def __init__(
        self,
        config: GiddConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GIDD bidirectional attention layer."""
        super().__init__(config=config)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.hidden_size = config.hidden_size
        head_dim = config.hidden_size // config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", head_dim)
        self.use_qk_norm = config.use_qk_norm
        self.qk_norm_eps = config.qk_norm_eps

        if self.use_qk_norm:
            qk_scale_value = jnp.full(
                (1, 1, config.num_attention_heads, 1),
                2 * jnp.log(config.max_position_embeddings),
                dtype=param_dtype,
            )
            self.qk_scale = ArrayParam.bound(
                shape=(1, 1, config.num_attention_heads, 1),
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.parameters,
                value=qk_scale_value,
            )
        else:
            self.qk_scale = 1.0

        qkv_dim = config.num_attention_heads * self.head_dim
        qkv_layout = dense_qkv_layout(qkv_dim, qkv_dim)
        self.qkv_proj = ColumnParallelLinear(
            config.hidden_size,
            qkv_layout.segment_sizes,
            scale="fan_in",
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=config.attention_bias,
            kernel_init=jax.nn.initializers.normal(config.init_scale),
            precision=precision,
            rngs=rngs,
            layout=qkv_layout,
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            scale="fan_in",
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=config.attention_bias,
            kernel_init=jax.nn.initializers.normal(config.init_scale),
            precision=precision,
            rngs=rngs,
        )
        self.rotary = config.get_basic_rope(dtype, self.head_dim, self.head_dim, True)
        self.attention_performer = FlexibleAttentionModule(
            base_config=config,
            softmax_scale=1.0 if self.use_qk_norm else 1.0 / self.head_dim**0.5,
            dropout_prob=0.0,
        )

    @property
    def reform_param(self):
        """Checkpoint fusion rules for ``qkv_proj``."""
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config)

    @jax.named_scope("gidd-SpecTrax-attention-concatenate")
    def concatenate(
        self,
        *,
        query: Array,
        key: Array,
        value: Array,
        mask_info: MaskInfo,
        noise_mask: Array | None,
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> tuple[Array, Array, Array, tp.Callable[[], Array]]:
        """Combine pairwise attention mask with diffusion ``noise_mask`` and build additive bias."""
        del cache_metadata
        assert query.shape[1] == key.shape[1], "Query and Key lengths must match for GIDD attention."
        attention_mask = pairwise_attention_mask_from_mask_info(mask_info, query.shape[1], key.shape[1])
        if attention_mask is not None and attention_mask.dtype != jnp.bool:
            warnings.warn("attention_mask should be a boolean array", stacklevel=1)
            attention_mask = (attention_mask == 1).astype("b1")

        assert attention_mask is not None, "attention_mask must not be None for GIDD attention"
        if attention_mask.ndim == 2:
            attention_mask = jnp.repeat(jnp.expand_dims(attention_mask, axis=(-3, -2)), query.shape[1], -2)
        elif attention_mask.ndim == 3:
            attention_mask = attention_mask[:, None, :, :]

        if noise_mask is not None:
            if noise_mask.dtype != jnp.bool:
                warnings.warn("noise_mask should be a boolean array", stacklevel=1)
                noise_mask = (noise_mask == 1).astype("b1")
            noise_attn_mask = jnp.expand_dims(
                jnp.expand_dims(noise_mask, axis=-1) >= jnp.expand_dims(noise_mask, axis=-2),
                axis=-3,
            )
            attention_mask = jnp.logical_and(attention_mask, noise_attn_mask)

        def init_attention_bias():
            bias = jax.lax.select(
                attention_mask > 0,
                jnp.full(attention_mask.shape, 0.0).astype(self.dtype),
                jnp.full(attention_mask.shape, jnp.finfo(self.dtype).min).astype(self.dtype),
            )
            return jnp.broadcast_to(bias, (bias.shape[0], self.config.num_attention_heads, *bias.shape[2:]))

        return key, value, attention_mask, init_attention_bias, cache_view  # pyright: ignore[reportReturnType]

    def _norm(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply per-head L2 normalization."""
        return x * jax.lax.rsqrt(jnp.square(x).sum(-1, keepdims=True) + self.qk_norm_eps)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        noise_mask: Array,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ) -> tuple[Array, Array]:
        """Run bidirectional diffusion attention with optional QK L2-norm and noise masking."""
        batch_size, sequence_length = hidden_states.shape[:2]
        qkv = checkpoint_name(self.qkv_proj(hidden_states), name="attn_qkv")
        query_states, key_states, value_states = self.qkv_proj.split(qkv, config=self.config)
        shape = (batch_size, sequence_length, self.config.num_attention_heads, self.head_dim)
        query_states = query_states.reshape(shape)
        key_states = key_states.reshape(shape)
        value_states = value_states.reshape(shape)

        if self.use_qk_norm:
            query_states = self._norm(query_states)
            key_states = self._norm(key_states)

        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)
        query_states, key_states = self.rotary(
            positions=position_ids,
            query=query_states,
            key=key_states,
            frequencies=frequencies,
        )

        key_states, value_states, _, init_attention_bias, cache_view = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
            noise_mask=noise_mask,
        )

        attentions = self.attention_performer.forward(
            query_states=query_states * self.qk_scale,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            bias=None,
            cache_metadata=cache_metadata,
            cache_view=cache_view,
            init_bias=init_attention_bias,
            mask_info=None,
            causal=False,
            precision=self.precision,
        )
        attn_output = checkpoint_name(
            self.o_proj(self.shard_attention_prod(self._merge_heads(attentions.attention_outputs))),
            name="attn_output",
        )
        attn_output = self.shard_attention_prod(attn_output)
        return AttentionLayerOutput(  # pyright: ignore[reportReturnType]
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )


class GiddRMSNorm(RMSNorm):
    """Zero-init ``(1 + weight)`` float32-variance RMSNorm for GIDD."""

    kernel_init = staticmethod(jax.nn.initializers.zeros)

    def __init__(
        self,
        config: GiddConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ):
        """Initialize GIDD RMSNorm layer."""
        super().__init__(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            scale_offset=1.0,
            fp32_scale=True,
            output_dtype=dtype,
        )
        self.config = config
        self.epsilon = config.rms_norm_eps

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> Array:
        """Normalize and return ``self.dtype``."""
        return super().forward(hidden_states).astype(self.dtype)


class GiddLayer(TransformerDecoderLayer):
    """Pre-norm bidirectional transformer block with scalar residual scaling."""

    _attn_class = GiddAttention
    _mlp_class = GiddMLP
    _norm_class = GiddRMSNorm
    _attn_takes_layer_idx = False
    _resid_scale_attr = "resid_scale"
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def __init__(
        self,
        config: GiddConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        resid_scale: float = 1.0,
    ):
        """Initialize GIDD layer with configurable ``resid_scale``."""
        self.resid_scale = resid_scale
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        noise_mask: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ) -> DecoderLayerOutput:
        """Apply residual-scaled bidirectional attention and squared-ReLU MLP."""
        attn_outputs = self.self_attn(
            self.input_layernorm(hidden_states),
            mask_info,
            noise_mask,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
        )
        hidden_states = hidden_states + self.resid_scale * attn_outputs.attention_output
        mlp_out, _ = self._call_mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = self._apply_hidden_sharding(hidden_states + self.resid_scale * mlp_out)
        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
        )


@register_module(TaskType.BASE_MODULE, config=GiddConfig, model_type="gidd")
class GiddModel(BaseDecoderModel):
    """GIDD diffusion decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = GiddLayer
    _norm_class = GiddRMSNorm
    _initializer_range_attr = "emb_init_scale"
    _layer_takes_layer_idx = False
    _init_loop_modules_enabled = False
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    def _build_layer(self, layer_block, config, layer_idx, dtype, param_dtype, precision, rngs):
        """Instantiate ``GiddLayer`` with per-layer scaled ``resid_scale``."""
        del layer_idx
        self.resid_scale = config.resid_scale / config.num_hidden_layers
        return layer_block(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            resid_scale=self.resid_scale,
        )

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        """Ensure ``resid_scale`` is set even if ``num_hidden_layers == 0``."""
        del dtype, param_dtype, precision, rngs
        self.resid_scale = config.resid_scale / config.num_hidden_layers

    def _condition_log_snr(self, hidden_states: Array, log_snr: Array) -> Array:
        """Add fixed Fourier noise-level conditioning from ``log_snr``."""
        noise_level = jax.nn.sigmoid(-jnp.asarray(log_snr, dtype=jnp.float32)) - 0.5
        if noise_level.ndim == 1 and noise_level.shape[0] == hidden_states.shape[0]:
            noise_level = noise_level[:, None]
        try:
            noise_level = jnp.broadcast_to(noise_level, hidden_states.shape[:2])
        except ValueError as exc:
            raise ValueError("log_snr must be scalar, per-example [batch], or per-token [batch, seq_len]") from exc
        half_dim = (self.config.hidden_size + 1) // 2
        inv_freq = jnp.exp(-jnp.log(10000.0) * jnp.arange(half_dim, dtype=jnp.float32) / max(half_dim - 1, 1))
        phase = noise_level[..., None] * inv_freq
        conditioning = jnp.concatenate((jnp.sin(phase), jnp.cos(phase) - 1.0), axis=-1)
        return hidden_states + conditioning[..., : self.config.hidden_size].astype(hidden_states.dtype)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        log_snr: Array | None = None,
        noise_mask: Array | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> BaseModelOutput:
        """Forward pass through GIDD with optional ``log_snr`` Fourier conditioning and ``noise_mask``."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_tokens(input_ids.astype("i4"))
        if log_snr is not None:
            inputs_embeds = self._condition_log_snr(inputs_embeds, log_snr)
        return self._run_decoder(  # pyright: ignore[reportReturnType]
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            extra_layer_kwargs={"noise_mask": noise_mask},
            force_trace_layers=True,
        )


@register_module(TaskType.DIFFUSION_LM, config=GiddConfig, model_type="gidd")
class GiddForDiffusionLM(EasyDeLBaseModule):
    """GIDD backbone + diffusion LM head (registered as ``DIFFUSION_LM``)."""

    def __init__(
        self,
        config: GiddConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GIDD diffusion language model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.model = GiddModel(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.lm_head = ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(stddev=config.head_init_scale),
            precision=self.precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        log_snr: Array | None = None,
        noise_mask: Array | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> CausalLMOutput:
        """Forward pass through GIDD backbone and diffusion LM head."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            log_snr=log_snr,
            noise_mask=noise_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
        )
        hidden_states = apply_logical_sharding(
            outputs.last_hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        lm_logits = self.compute_lm_logits(hidden_states) if apply_lm_head else None
        return CausalLMOutput(
            logits=lm_logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )

    def compute_lm_logits(self, hidden_states: Array) -> Array:
        """Project hidden states to vocabulary logits (respecting ``tie_word_embeddings``)."""
        tie_embeddings = bool(getattr(self.config, "tie_word_embeddings", False))
        w = self.get_embedding().weight.value.T if tie_embeddings else None
        return self.lm_head(hidden_states, w=w)

    def get_lm_logit_postprocess(self):
        """Declare that diffusion logits have no post-projection transform."""
        return None

    def get_encoder(self):
        """GIDD is decoder-only and has no encoder."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return the underlying ``GiddModel``."""
        return self.model

    def get_lm_head(self):
        """Return the language modeling head."""
        return self.lm_head

    def get_embedding(self):
        """Return the token embedding layer."""
        return self.model.embed_tokens
