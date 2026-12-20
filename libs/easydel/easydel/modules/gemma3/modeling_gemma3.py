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

"""Spectrax implementation of Google's Gemma3 multimodal language model."""

import typing as tp
from functools import cached_property

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types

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
from easydel.infra.modeling_outputs import (
    BaseModelOutput,
    CausalLMOutput,
    ModelOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ArrayParam
from easydel.layers.attention import SoftCappedAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import RMSNorm
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    BaseVisionLanguageModule,
    TransformerDecoderLayer,
    apply_logit_softcapping,
    has_concrete_no_tokens,
    make_softcap_logit_postprocess,
    resolve_final_logit_softcapping,
)
from easydel.modules.auto.auto_modeling import AutoEasyDeLVisionModel

from .gemma3_configuration import Gemma3Config, Gemma3TextConfig

logger = get_logger(__name__)

# Public alias for the shared soft-capped attention module; avoids importing the Gemma2 model family.
Gemma2SoftCappedAttentionModule = SoftCappedAttentionModule


def _gemma3_embed_scale(embed_tokens: tp.Any, hidden_size: int, inputs_embeds: Array) -> Array:
    """Return ``sqrt(hidden_size)`` rounded through the embedding weight dtype (matching HF Gemma3)."""
    weight_dtype = getattr(embed_tokens, "param_dtype", None) or inputs_embeds.dtype
    return jnp.asarray(hidden_size**0.5, dtype=weight_dtype).astype(inputs_embeds.dtype)


@auto_pytree
class Gemma3ModelOutputWithPast(ModelOutput):
    """Outputs for :class:`Gemma3Model`, bundling text hidden states, projected image features, and cache."""

    last_hidden_state: Array | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None


@auto_pytree
class Gemma3CausalLMOutputWithPast(VLMCausalLMOutput):
    """Gemma3 conditional-generation outputs, including projected vision features.

    Shares the standard VLM fields while preserving the family output's positional constructor.
    Returned by :class:`Gemma3ForConditionalGeneration` with vocabulary logits, final hidden states,
    updated cache, optional per-layer hidden states/attentions, and projected ``image_hidden_states``.
    ``loss`` is populated by the inherited training loss interface when labels are supplied.
    """

    def __init__(
        self,
        loss: Array | None = None,
        logits: Array | None = None,
        last_hidden_state: Array | None = None,
        past_key_values: TransformerCache | None = None,
        hidden_states: tuple[Array] | None = None,
        attentions: tuple[Array] | None = None,
        image_hidden_states: Array | None = None,
        **kwargs,
    ):
        """Build the family output; additional standard VLM fields may be passed by keyword."""
        super().__init__(
            loss=loss,
            logits=logits,
            last_hidden_state=last_hidden_state,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions,
            image_hidden_states=image_hidden_states,
            **kwargs,
        )


class Gemma3RMSNorm(RMSNorm):
    """Gemma-3 RMSNorm (HF ``Gemma3RMSNorm``): ``(1 + w)`` scale, statistics and scale in float32, one cast.

    Zero-initialised ``weight`` (HF init, so the effective scale ``1 + w`` starts at 1) of size ``dim`` (default
    ``hidden_size``) stored in ``param_dtype``; the output is cast to ``param_dtype`` (bfloat16 for a low-precision
    float). :class:`easydel.layers.norms.RMSNorm` with ``fp32_scale=True``.
    """

    kernel_init = staticmethod(jax.nn.initializers.zeros)

    def __init__(
        self,
        config: Gemma3TextConfig,
        param_dtype: jnp.dtype = jnp.float32,
        dim: int | None = None,
        epsilon: float | None = None,
    ):
        super().__init__(
            config.hidden_size if dim is None else dim,
            eps=config.rms_norm_eps if epsilon is None else epsilon,
            dtype=param_dtype,
            param_dtype=param_dtype,
            scale_offset=1.0,
            fp32_scale=True,
            output_dtype=param_dtype,
        )


class Gemma3Attention(UnifiedAttention):
    """Gemma3 multi-head attention with per-head Q/K RMSNorm, sliding window, and custom softmax scale."""

    def __init__(
        self,
        config: Gemma3TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        causal: bool = True,
        is_cross_attention: bool = False,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 attention layer."""
        self.is_sliding = config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"
        # EmbeddingGemma (``use_bidirectional_attention``) attends in both directions; its
        # sliding layers then use a symmetric window (HF ``_bidirectional_window_overlay``).
        causal = causal and not getattr(config, "use_bidirectional_attention", False)

        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=causal,
            sliding_window=config.sliding_window if self.is_sliding else None,
            use_qk_norm=True,
        )

        self.layer_idx = layer_idx
        self.is_cross_attention = is_cross_attention
        self.causal = causal

    def _create_q_norm(self, config, dtype, param_dtype, rngs):
        """Build per-head :class:`Gemma3RMSNorm` for queries."""
        return Gemma3RMSNorm(config, param_dtype=param_dtype, dim=self.head_dim)

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        """Build per-head :class:`Gemma3RMSNorm` for keys."""
        return Gemma3RMSNorm(config, param_dtype=param_dtype, dim=self.head_dim)

    def _create_attention_performer(self, config, rngs):
        """Build soft-capped attention performer with ``1 / sqrt(query_pre_attn_scalar)`` scale."""
        return SoftCappedAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=config.query_pre_attn_scalar**-0.5,
            dropout_prob=config.attention_dropout,
            logits_soft_cap=getattr(config, "attn_logit_softcapping", None),
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply per-head Q/K RMSNorm before RoPE."""
        return self.q_norm(query_states), self.k_norm(key_states), value_states

    def concatenate(
        self,
        *,
        query: Array,
        key: Array,
        value: Array,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | common_types.EMPTY_VAL = common_types.NOT_GIVEN,  # type:ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        causal: bool = True,
    ):
        """Respect pre-baked multimodal masks so sliding cache alignment keeps bidirectional image blocks."""
        if mask_info is not None and getattr(mask_info, "_causal_baked", False):
            causal = False
        return super().concatenate(
            query=query,
            key=key,
            value=value,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            sliding_window=sliding_window,
            causal=causal,
        )


class Gemma3MLP(GatedMLP):
    """Gated MLP for Gemma3 using ``config.hidden_activation``."""

    def __init__(
        self,
        config: Gemma3TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 MLP block."""
        inner_dim = config.intermediate_size if config.intermediate_size is not None else 4 * config.hidden_size
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=inner_dim,
            hidden_act=config.hidden_activation,
        )


class Gemma3DecoderLayer(TransformerDecoderLayer):
    """Four-norm sandwich decoder block for Gemma3 models."""

    _norm_topology = "sandwich_4norm"
    _attn_class = Gemma3Attention
    _mlp_class = Gemma3MLP
    _attn_pre_norm_attr = "input_layernorm"
    _attn_post_norm_attr = "post_attention_layernorm"
    _mlp_pre_norm_attr = "pre_feedforward_layernorm"
    _mlp_post_norm_attr = "post_feedforward_layernorm"
    _apply_norm_sharding = True
    _apply_mid_sharding = True

    def _build_norm(self, config, dtype, param_dtype, rngs, *, role):
        del dtype, rngs, role
        return Gemma3RMSNorm(config, param_dtype=param_dtype)

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        del layer_idx, dtype, param_dtype, precision, rngs
        self.is_sliding = self.self_attn.is_sliding
        self.sliding_window = config.sliding_window

    def _resolve_frequencies(self, frequencies, default_frequencies=None):
        return default_frequencies if self.is_sliding else frequencies


@register_module(TaskType.BASE_MODULE, config=Gemma3TextConfig, model_type="gemma3_text")
class Gemma3TextModel(BaseDecoderModel):
    """Gemma3 text decoder backbone with hybrid sliding/full attention and local/global RoPE."""

    _layer_class = Gemma3DecoderLayer
    _use_tied_embedding_sharding_layout = True
    _has_default_frequencies = True

    def _build_norm(self, config, dtype, param_dtype, rngs):
        del param_dtype, rngs
        return Gemma3RMSNorm(config, param_dtype=dtype)

    @cached_property
    def default_frequencies(self):
        """Compute cached RoPE frequencies for sliding window attention layers."""
        from easydel.infra.utils import ModuleCaches
        from easydel.layers import get_frequencies

        frequencies = get_frequencies(
            head_size=self.config.head_dim,
            rotary_dim=self.config.head_dim,
            max_position=self.config.granted_freq_max_position_embedding,
            base=self.config.rope_local_base_freq,
            rope_scaling=None,
        )
        return ModuleCaches(frequencies)

    def _postprocess_embeddings(self, hidden_states, *, input_ids, inputs_embeds_provided, position_ids, mask_info):
        del input_ids, position_ids, mask_info
        if not inputs_embeds_provided:
            hidden_states = hidden_states * _gemma3_embed_scale(
                self.embed_tokens, self.config.hidden_size, hidden_states
            )
        return hidden_states

    def _select_layer_call_kwargs(self, block, layer_kwargs):
        mask_sliding = layer_kwargs.get("_mask_info_sliding")
        mask_full = layer_kwargs.get("_mask_info_full")
        if mask_sliding is None or mask_full is None:
            return layer_kwargs
        out = {k: v for k, v in layer_kwargs.items() if k not in ("_mask_info_sliding", "_mask_info_full")}
        out["mask_info"] = mask_sliding if block.is_sliding else mask_full
        return out

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> BaseModelOutput:
        """Forward pass through the Gemma3 text backbone (including multimodal image-block masking)."""
        extra_layer_kwargs = None
        if (
            token_type_ids is not None
            and not getattr(self.config, "use_bidirectional_attention", False)
            and not has_concrete_no_tokens(token_type_ids, (1,))
        ):
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError(
                    "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
                )
            base_mask_info = MaskInfo.dynamic_init(
                mask_info=mask_info,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )
            token_type_ids = jnp.asarray(token_type_ids, dtype=jnp.int32)
            q_seg, _ = base_mask_info.get_or_compute_segment_ids()
            if q_seg.ndim == 3:
                q_seg = q_seg[:, 0, :]
            is_image = (token_type_ids == 1) & (q_seg >= 0)
            prev_is_image = jnp.pad(is_image, ((0, 0), (1, 0)), constant_values=False)[:, :-1]
            prev_seg = jnp.pad(q_seg, ((0, 0), (1, 0)), constant_values=-2)[:, :-1]
            new_image_start = is_image & (~(prev_is_image & (q_seg == prev_seg)))
            image_group_ids = jnp.cumsum(new_image_start.astype(jnp.int32), axis=1) - 1
            grouped_token_types = jnp.where(is_image, image_group_ids + 1, 0).astype(jnp.int32)

            visibility = base_mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
            q_len, kv_len = visibility.shape[-2], visibility.shape[-1]
            kv_types = (
                grouped_token_types
                if kv_len == q_len
                else jnp.pad(grouped_token_types, ((0, 0), (0, max(kv_len - q_len, 0))), constant_values=0)[:, :kv_len]
            )
            causal_2d = jnp.arange(kv_len, dtype=jnp.int32)[None, :] <= jnp.arange(q_len, dtype=jnp.int32)[:, None]
            vision_2d = (grouped_token_types[:, :, None] == kv_types[:, None, :]) & (grouped_token_types[:, :, None] > 0)
            allowed = visibility & (causal_2d[None, None, :, :] | vision_2d[:, None, :, :])
            mask_info_full = base_mask_info.replace(
                attention_mask=allowed,
                causal_mask_baked_in=True,
                token_type_ids_baked_in=True,
            )
            object.__setattr__(mask_info_full, "_causal_baked", True)
            mask_info = mask_info_full
            extra_layer_kwargs = {"_mask_info_full": mask_info_full, "_mask_info_sliding": mask_info_full}

        return self._run_decoder(  # pyright: ignore[reportReturnType]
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
            extra_layer_kwargs=extra_layer_kwargs,
        )


@register_module(TaskType.CAUSAL_LM, config=Gemma3TextConfig, model_type="gemma3_text")
class Gemma3ForCausalLM(BaseCausalLMModule[Gemma3TextModel, Gemma3TextConfig]):  # type: ignore
    """Gemma3 causal language model with optional final logit soft-capping."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gemma3_text"
    _config_class = Gemma3TextConfig
    _base_model_class = Gemma3TextModel
    _use_final_logit_softcapping = True

    def __init__(
        self,
        config: Gemma3TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 causal LM (warns if float16 is requested)."""
        if param_dtype == jnp.float16 or param_dtype == "f2":
            logger.error(
                "Gemma-3's recommended dtype is bfloat16, but you are using float16. "
                "This may result in junk responses or incorrect predictions."
            )
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> CausalLMOutput:
        """Forward pass forwarding optional multimodal ``token_type_ids``."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            token_type_ids=token_type_ids,
        )
        lm_logits = None
        if apply_lm_head:
            lm_logits = self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state))
        return CausalLMOutput(
            logits=lm_logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Gemma3TextConfig, model_type="gemma3_text")
class Gemma3ForSequenceClassification(BaseSequenceClassificationModule[Gemma3TextModel, Gemma3TextConfig]):  # type: ignore
    """Gemma3 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "gemma3_text"
    _config_class = Gemma3TextConfig
    _base_model_class = Gemma3TextModel


class Gemma3MultiModalProjector(spx.Module):
    """SigLIP vision-to-text projector: spatial average pooling, vision RMSNorm, and linear projection."""

    def __init__(
        self,
        config: Gemma3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Gemma3 multimodal projector."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs

        self.mm_input_projection_weight = ArrayParam.bound(
            shape=(
                config.get_text_config().hidden_size,
                config.vision_config.hidden_size,
            ),
            dtype=param_dtype,
            init_method="zeros",
            key=None,
        )
        self.mm_soft_emb_norm = Gemma3RMSNorm(
            config.vision_config,
            param_dtype=param_dtype,
            dim=config.vision_config.hidden_size,
            epsilon=config.vision_config.layer_norm_eps,
        )
        self.patches_per_image = int(config.vision_config.image_size // config.vision_config.patch_size)
        self.tokens_per_side = int(config.mm_tokens_per_image**0.5)
        kernel_size = self.patches_per_image // self.tokens_per_side
        self.kernel_size = kernel_size
        self.avg_pool = lambda x: (
            jax.lax.reduce_window(
                x,
                init_value=0.0,
                computation=jax.lax.add,
                window_dimensions=(1, 1, kernel_size, kernel_size),
                window_strides=(1, 1, kernel_size, kernel_size),
                padding="VALID",
            )
            / (kernel_size * kernel_size)
        )

    def forward(self, vision_outputs: Float[Array, "batch hidden_dim num_patches"]) -> Array:
        """Average-pool, normalize, and project vision patch features into text embedding space."""
        batch_size, _, seq_length = vision_outputs.shape

        reshaped_vision_outputs = jnp.transpose(vision_outputs, (0, 2, 1))

        reshaped_vision_outputs = reshaped_vision_outputs.reshape(
            batch_size,
            seq_length,
            self.patches_per_image,
            self.patches_per_image,
        )
        pooled_vision_outputs = self.avg_pool(reshaped_vision_outputs)
        pooled_vision_outputs = pooled_vision_outputs.reshape(batch_size, seq_length, -1)
        pooled_vision_outputs = jnp.transpose(pooled_vision_outputs, (0, 2, 1))
        normed_vision_outputs = self.mm_soft_emb_norm(pooled_vision_outputs)

        projected_vision_outputs = jax.lax.dot_general(
            normed_vision_outputs,
            self.mm_input_projection_weight.T,
            (((normed_vision_outputs.ndim - 1), (0,)), ((), ())),
        )
        return projected_vision_outputs.astype(vision_outputs.dtype)


@register_module(TaskType.BASE_MODULE, config=Gemma3Config, model_type="gemma3")
class Gemma3Model(EasyDeLBaseModule):
    """Multimodal Gemma3 backbone combining vision tower, multimodal projector, and text decoder."""

    def __init__(
        self,
        config: Gemma3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Gemma3 multimodal base model."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.vision_tower = AutoEasyDeLVisionModel.from_config(
            config=config.vision_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.multi_modal_projector = Gemma3MultiModalProjector(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.vocab_size = config.get_text_config().vocab_size
        self.language_model = Gemma3TextModel(
            config=config.get_text_config(),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1

    def get_image_features(self, pixel_values: Array) -> Array:
        """Encode ``pixel_values`` with the vision tower and project into text embedding space."""
        vision_outputs = self.vision_tower(pixel_values=pixel_values).last_hidden_state
        image_features = tp.cast(Array, self.multi_modal_projector(vision_outputs))
        return image_features

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        pixel_values: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute scaled text embeddings and merge optional image features at ``image_token_id`` positions."""
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")

        image_token_id = self.config.image_token_id
        if image_token_id >= self.vocab_size:
            llm_input_ids = jnp.where(input_ids == image_token_id, 0, input_ids)
        else:
            llm_input_ids = input_ids

        hidden_size = self.config.get_text_config().hidden_size
        inputs_embeds = super().compute_embedding(llm_input_ids)
        inputs_embeds = inputs_embeds * _gemma3_embed_scale(self.get_embedding(), hidden_size, inputs_embeds)

        if image_features is None and pixel_values is not None:
            image_features = self.get_image_features(pixel_values)

        if image_features is not None:
            multimodal_embeddings = image_features.reshape(-1, image_features.shape[-1]).astype(inputs_embeds.dtype)
            inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=multimodal_embeddings,
                placeholder_token_id=image_token_id,
            )

        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        token_type_ids: Array | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ) -> Gemma3ModelOutputWithPast:
        """Forward pass through the Gemma3 multimodal backbone."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        image_features = None
        if pixel_values is not None:
            image_features = self.get_image_features(pixel_values)

        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids,
                image_features=image_features,
            )
        elif image_features is not None:
            if input_ids is None:
                special_image_mask = inputs_embeds == self.get_embedding()(
                    jnp.array(self.config.image_token_id, dtype="i4")
                )
            else:
                special_image_mask = jnp.expand_dims(input_ids == self.config.image_token_id, axis=-1)
                special_image_mask = jnp.broadcast_to(special_image_mask, inputs_embeds.shape)
            inputs_embeds = jnp.place(
                inputs_embeds,
                special_image_mask,
                image_features.astype(inputs_embeds.dtype),
                inplace=False,
            )

        outputs = self.language_model(
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            token_type_ids=token_type_ids,
            **lm_kwargs,
        )
        return Gemma3ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
        )

    def init_cache(
        self,
        batch_size: int,
        max_length: int,
        starts: int | None = None,
        shardings: dict | None = None,
        pad_token_id: int | None = None,
    ) -> TransformerCache:
        """Initialize the KV cache for the language model."""
        return self.language_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)  # pyright: ignore[reportReturnType]

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
    ) -> dict:
        """Prepare language-model generation inputs plus ``pixel_values``."""
        model_inputs = self.language_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        model_inputs["pixel_values"] = pixel_values
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs: dict) -> dict:
        """Advance generation kwargs and drop single-step ``pixel_values`` / ``token_type_ids``."""
        model_kwargs = super().update_inputs_for_generation(model_outputs, model_kwargs)
        model_kwargs.pop("pixel_values", None)  # only effect first iter
        model_kwargs.pop("token_type_ids", None)  # only effect first iter
        return model_kwargs

    def get_encoder(self):
        """Return the vision tower."""
        return self.vision_tower

    def get_decoder(self):
        """Return the text decoder backbone."""
        return self.language_model.get_decoder()

    def get_lm_head(self):
        """Raise NotImplementedError - the base multimodal backbone has no LM head."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the text token embedding layer."""
        return self.language_model.get_embedding()


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Gemma3Config, model_type="gemma3")
class Gemma3ForConditionalGeneration(BaseVisionLanguageModule[Gemma3Model, Gemma3Config]):  # type: ignore
    """Gemma3 multimodal conditional-generation model with optional final logit soft-capping."""

    # Class attributes for registration and capabilities
    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "gemma3"
    _config_class = Gemma3Config
    _auto_register = False  # Already registered via decorator
    _supports_video = False
    _uses_mrope = False

    _vision_tower_name = "vision_tower"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"

    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: Gemma3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 for conditional generation."""
        super().__init__(
            config=config,
            base_model_class=Gemma3Model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            vision_feature_layer=getattr(config, "vision_feature_layer", -1),
            vision_feature_select_strategy=getattr(config, "vision_feature_select_strategy", "default"),
            image_token_index=getattr(config, "image_token_id", None),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            lm_head_bias=False,
        )

    def get_image_features(
        self,
        pixel_values: Float[Array, "batch channels height width"],
        **kwargs,
    ) -> Float[Array, "batch num_patches hidden"]:
        """Extract and project image features via ``self.base_model``."""
        return self.base_model.get_image_features(pixel_values)

    def compute_embedding(self, input_ids: Int[Array, "batch seq_len"], *args, **kwargs) -> Array:
        """Compute multimodal embeddings via ``self.base_model``."""
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        token_type_ids: Array | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ) -> VLMCausalLMOutput:
        """Forward pass for Gemma3 conditional generation."""
        outputs = self.base_model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            token_type_ids=token_type_ids,
            **lm_kwargs,
        )
        hidden_states = outputs.last_hidden_state

        lm_logits = None
        if apply_lm_head:
            lm_logits = self.compute_lm_logits(hidden_states)

        return Gemma3CausalLMOutputWithPast(
            logits=lm_logits,
            last_hidden_state=hidden_states,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states if pixel_values is not None else None,
        )

    def apply_lm_head(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> Array:
        """Apply LM head followed by optional ``final_logit_softcapping``."""
        return apply_logit_softcapping(
            super().apply_lm_head(hidden_states),
            resolve_final_logit_softcapping(self.config),
        )

    def get_lm_logit_postprocess(self):
        """Capture soft-cap followed by base clipping (matching :meth:`apply_lm_head`)."""
        return make_softcap_logit_postprocess(
            resolve_final_logit_softcapping(self.config),
            clip_fn=self.get_base_lm_logit_postprocess(),
            softcap_first=True,
        )

    def init_cache(
        self,
        batch_size: int,
        max_length: int,
        starts: int | None = None,
        shardings: dict | None = None,
        pad_token_id: int | None = None,
    ) -> TransformerCache:
        """Initialize the KV cache via ``self.base_model``."""
        return self.base_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)

    def get_vision_tower(self) -> spx.Module:
        """Return the SigLIP vision tower component."""
        return self.base_model.vision_tower

    def get_projector(self) -> spx.Module:
        """Return the multimodal vision-to-text projector."""
        return self.base_model.multi_modal_projector

    def get_language_model(self) -> spx.Module:
        """Return the text decoder language model component."""
        return self.base_model.language_model
