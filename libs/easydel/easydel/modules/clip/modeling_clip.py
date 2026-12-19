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
"""Spectrax implementation of OpenAI CLIP (Contrastive Language-Image Pre-training)."""

import inspect
import typing as tp
from functools import cached_property, partial

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Int
from spectrax import nn

from easydel.infra.base_module import EasyDeLBaseModule, EasyDeLLayerStackMixin
from easydel.infra.factory import TaskType, register_module
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.modeling_outputs import (
    BaseModelOutputWithPooling,
    CLIPOutput,
    CLIPTextModelOutput,
    ImageClassifierOutput,
)
from easydel.infra.utils import ArrayParam
from easydel.layers import ColumnParallelLinear, Embed
from easydel.layers.mlp import UngatedMLP
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseImageClassificationModule
from easydel.modules._base.vision_module import BaseViTEncoder, ViTAttention, ViTEncoderLayer

from .clip_configuration import CLIPConfig, CLIPTextConfig, CLIPVisionConfig


def contrastive_loss(logits: jax.Array) -> jax.Array:
    """Compute one-direction InfoNCE softmax cross-entropy with diagonal targets."""
    labels = jnp.arange(len(logits))
    return jnp.mean(-jnp.sum(jax.nn.log_softmax(logits) * jax.nn.one_hot(labels, len(logits)), axis=-1))


def clip_loss(similarity: jax.Array) -> jax.Array:
    """Compute symmetric image/text contrastive InfoNCE loss."""
    return (contrastive_loss(similarity) + contrastive_loss(similarity.T)) / 2.0


def _prepare_clip_text_inputs(
    input_ids: Int[Array, "batch seq_len"],
    attention_mask: Bool[Array, "batch seq_len"] | None,
    mask_info: MaskInfo | None,
    position_ids: Int[Array, "batch seq_len"] | None,
    *,
    cast_mask_bool: bool = False,
) -> tuple[MaskInfo, Int[Array, "batch seq_len"]]:
    """Build ``(mask_info, position_ids)`` with HF CLIP arange-position semantics."""
    batch_size, seq_len = input_ids.shape
    if position_ids is None:
        position_ids = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch_size, seq_len))
    if mask_info is None:
        if attention_mask is None:
            attention_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
        elif cast_mask_bool:
            attention_mask = attention_mask.astype(jnp.bool_)
        mask_info = MaskInfo.from_attention_mask(attention_mask)
    return mask_info, position_ids


class CLIPVisionEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """Patch + CLS + learned position embedding for the CLIP ViT tower."""

    def __init__(
        self,
        config: CLIPVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP patch conv, learnable class token, and position embeddings."""
        self.config = config
        embed_dim = config.hidden_size
        patch_size = config.patch_size

        self.class_embedding = ArrayParam.bound(
            shape=(embed_dim,),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": 0.02},
            key=rngs.parameters,
        )
        self.patch_embedding = nn.Conv2d(
            config.num_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding="VALID",
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )
        self.num_patches = (config.image_size // patch_size) ** 2
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.position_embedding = Embed(
                self.num_patches + 1,
                embed_dim,
                embedding_init=jax.nn.initializers.normal(),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

    def forward(self, pixel_values):
        """Embed NHWC pixel values into ``(batch, num_patches + 1, hidden_size)``."""
        patch_embeds = self.patch_embedding(pixel_values)
        batch_size, height, width, channels = patch_embeds.shape
        patch_embeds = jnp.reshape(patch_embeds, (batch_size, height * width, channels))
        class_embeds = jnp.tile(jnp.expand_dims(self.class_embedding.value, axis=(0, 1)), (batch_size, 1, 1))
        embeddings = jnp.concatenate([class_embeds, patch_embeds], axis=1)
        pos_ids = jnp.expand_dims(
            jnp.arange(0, ((self.config.image_size // self.config.patch_size) ** 2) + 1, dtype="i4"),
            axis=0,
        )
        return checkpoint_name(embeddings + self.position_embedding(pos_ids), name="embeddings")


class CLIPTextEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """Token + learned absolute position embedding for the CLIP text encoder."""

    def __init__(
        self,
        config: CLIPVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP token and learned position embeddings."""
        self.config = config
        embed_dim = config.hidden_size
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.token_embedding = Embed(
                config.vocab_size,
                embed_dim,
                embedding_init=jax.nn.initializers.normal(),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.position_embedding = Embed(
                config.max_position_embeddings,
                embed_dim,
                embedding_init=jax.nn.initializers.normal(),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

    def forward(self, input_ids, position_ids):
        """Combine token and position embeddings."""
        embeddings = self.token_embedding(input_ids.astype("i4")) + self.position_embedding(position_ids.astype("i4"))
        return checkpoint_name(embeddings, name="embeddings")


class CLIPAttention(ViTAttention):
    """Multi-head self-attention shared by CLIP text (causal) and vision (bidirectional) encoders."""

    def _resolve_causal(self, config: CLIPTextConfig | CLIPVisionConfig) -> bool:
        return isinstance(config, CLIPTextConfig)


class CLIPMLP(UngatedMLP):
    """Two-layer feed-forward block for CLIP encoder layers."""

    _up_proj_name = "fc1"
    _down_proj_name = "fc2"
    _up_proj_class = ColumnParallelLinear
    _down_proj_class = ColumnParallelLinear
    _use_bias = True
    _act_attr_name = "activation_fn"
    _checkpoint_names = ("mlp_up", None, "mlp_down", "mlp_output")

    def __init__(
        self,
        config: CLIPTextConfig | CLIPVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP MLP block."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.01),
        )


class CLIPEncoderLayer(ViTEncoderLayer):
    """Pre-norm CLIP encoder block shared by text and vision towers."""

    _attn_class = CLIPAttention
    _mlp_class = CLIPMLP


class CLIPEncoder(BaseViTEncoder):
    """Scan-friendly stack of :class:`CLIPEncoderLayer` blocks."""

    _layer_class = CLIPEncoderLayer

    @cached_property
    def causal_mask(self):
        """Return causal attention mask for the text encoder, or ``None`` for vision."""
        if isinstance(self.config, CLIPTextConfig):
            return self.config.get_basic_causal_mask()
        return None


class CLIPTextTransformer(EasyDeLBaseModule):
    """Causal text encoder for CLIP with EOS-token pooling."""

    def __init__(
        self,
        config: CLIPTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP text transformer."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.embeddings = CLIPTextEmbeddings(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.encoder = CLIPEncoder(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.final_layer_norm = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.eos_token_id = self.config.eos_token_id

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        output_attentions: bool | None = False,
        output_hidden_states: bool | None = False,
    ):
        """Encode text tokens and pool the hidden state at the EOS position."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        hidden_states = self.embeddings(input_ids=input_ids, position_ids=position_ids)
        mask_info = MaskInfo.dynamic_init(mask_info=mask_info, input_ids=input_ids)
        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            mask_info=mask_info,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        last_hidden_state = checkpoint_name(
            self.final_layer_norm(encoder_outputs.last_hidden_state), name="model_output"
        )
        eos_pos = (
            input_ids.argmax(axis=-1) if self.eos_token_id == 2 else (input_ids == self.eos_token_id).argmax(axis=-1)
        )
        pooled_output = last_hidden_state[jnp.arange(last_hidden_state.shape[0]), eos_pos]
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """Return ``self`` as the encoder module."""
        return self

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this model has no LM head."""
        raise NotImplementedError("This model has a projection head, not a language model head.")

    def get_embedding(self):
        """Return the text embedding module."""
        return self.embeddings


class CLIPVisionTransformer(EasyDeLBaseModule):
    """Bidirectional ViT image encoder used by CLIP."""

    def __init__(
        self,
        config: CLIPVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP vision transformer."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.embeddings = CLIPVisionEmbeddings(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.pre_layrnorm = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.encoder = CLIPEncoder(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.post_layernorm = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def forward(
        self,
        pixel_values: Array | None = None,
        output_attentions=None,
        output_hidden_states=None,
    ):
        """Encode an NCHW or NHWC image batch and return CLS-pooled features."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if pixel_values is None or pixel_values.ndim != 4:
            raise ValueError("pixel_values must be a rank-four NCHW or NHWC image batch")
        channels_first = pixel_values.shape[1] == self.config.num_channels
        channels_last = pixel_values.shape[-1] == self.config.num_channels
        if channels_first == channels_last:
            raise ValueError(
                f"Cannot determine an unambiguous channel axis for pixel_values shape {pixel_values.shape} "
                f"with num_channels={self.config.num_channels}"
            )
        if channels_first:
            pixel_values = jnp.transpose(pixel_values, (0, 2, 3, 1))
        hidden_states = self.pre_layrnorm(self.embeddings(pixel_values))
        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        last_hidden_state = checkpoint_name(encoder_outputs.last_hidden_state, name="model_output")
        pooled_output = self.post_layernorm(last_hidden_state[:, 0, :])
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """Return ``self`` as the encoder module."""
        return self

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this vision model has no LM head."""
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """Return the vision patch embedding module."""
        return self.embeddings


@register_module(config=CLIPTextConfig, model_type="clip_text_model", task_type=TaskType.BASE_MODULE)
class CLIPTextModel(EasyDeLBaseModule):
    """Registered CLIP text encoder wrapping :class:`CLIPTextTransformer`."""

    # transformers >= 5.13 flattened ``text_model`` out of standalone HF classes.
    _hf_flattened_wrapper = "text_model"

    def __init__(
        self,
        config: CLIPTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP text model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.text_model = CLIPTextTransformer(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        mask_info: MaskInfo | None = None,
        attention_mask: Array | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Run the CLIP text encoder and return :class:`BaseModelOutputWithPooling`."""
        mask_info, position_ids = _prepare_clip_text_inputs(input_ids, attention_mask, mask_info, position_ids)
        return self.text_model(
            input_ids=input_ids,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

    def get_encoder(self):
        """Return the wrapped text transformer."""
        return self.text_model

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since the base model has no LM head."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the text embedding module."""
        return self.text_model.embeddings


@register_module(config=CLIPTextConfig, model_type="clip_text_model", task_type=TaskType.EMBEDDING)
class CLIPTextModelWithProjection(EasyDeLBaseModule):
    """CLIP text encoder with linear projection into the shared embedding space."""

    def __init__(
        self,
        config: CLIPTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP text model with projection head."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.text_model = CLIPTextTransformer(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.text_projection = ColumnParallelLinear(
            config.hidden_size,
            config.projection_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        attention_mask: Array | None = None,
    ) -> CLIPTextModelOutput:
        """Encode text tokens and project the EOS-pooled state."""
        mask_info, position_ids = _prepare_clip_text_inputs(input_ids, attention_mask, mask_info, position_ids)
        text_outputs = self.text_model(
            input_ids=input_ids,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        text_embeds = checkpoint_name(self.text_projection(text_outputs[1]), name="text_projection_output")
        return CLIPTextModelOutput(
            text_embeds=text_embeds,
            last_hidden_state=text_outputs.last_hidden_state,
            hidden_states=text_outputs.hidden_states,
            attentions=text_outputs.attentions,
        )

    def get_encoder(self):
        """Return the wrapped text transformer."""
        return self.text_model

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this model has a projection head."""
        raise NotImplementedError("This model has a projection head, not a language model head.")

    def get_embedding(self):
        """Return the text embedding module."""
        return self.text_model.embeddings

    @classmethod
    def get_torch_loader(cls):
        """Resolve an isolated HF auto-loader for projected text imports and exports."""
        if cls.hf_torch_auto_loader is not None:
            return cls.hf_torch_auto_loader
        from collections import OrderedDict

        from transformers import AutoModel
        from transformers.models.auto.auto_factory import _LazyAutoMapping
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

        class AutoCLIPTextModelWithProjection(AutoModel):
            """HF auto-model registry scoped to the projected CLIP text encoder."""

            _model_mapping = _LazyAutoMapping(
                CONFIG_MAPPING_NAMES, OrderedDict(clip_text_model="CLIPTextModelWithProjection")
            )

        return AutoCLIPTextModelWithProjection


@register_module(config=CLIPVisionConfig, model_type="clip_vision_model", task_type=TaskType.BASE_VISION)
@register_module(config=CLIPVisionConfig, model_type="clip_vision_model", task_type=TaskType.BASE_MODULE)
class CLIPVisionModel(EasyDeLBaseModule):
    """Registered CLIP vision encoder wrapping :class:`CLIPVisionTransformer`."""

    # transformers >= 5.13 flattened ``vision_model`` out of standalone HF classes.
    _hf_flattened_wrapper = "vision_model"

    def __init__(
        self,
        config: CLIPVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP vision model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.vision_model = CLIPVisionTransformer(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(
        self,
        pixel_values: Array,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Run the CLIP vision encoder and return :class:`BaseModelOutputWithPooling`."""
        return self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

    def get_encoder(self):
        """Return the wrapped vision transformer."""
        return self.vision_model

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this vision model has no LM head."""
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """Return the vision patch embedding module."""
        return self.vision_model.embeddings


@register_module(config=CLIPVisionConfig, model_type="clip_vision_model", task_type=TaskType.IMAGE_CLASSIFICATION)
@register_module(config=CLIPConfig, model_type="clip", task_type=TaskType.IMAGE_CLASSIFICATION)
class CLIPForImageClassification(BaseImageClassificationModule[CLIPVisionTransformer, CLIPVisionConfig]):  # type: ignore
    """CLIP vision tower with mean-pooled patch features and a linear classifier head."""

    def __init__(
        self,
        config: CLIPVisionConfig | CLIPConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP for supervised image classification."""
        if isinstance(config, CLIPConfig):
            values = config.to_dict()
            values.update(config.vision_config.to_dict())
            for name in ("id2label", "label2id", "problem_type", "sharding_axis_dims", "sharding_axis_names"):
                values[name] = getattr(config, name)
            values["num_labels"] = config.num_labels
            config = CLIPVisionConfig.from_dict(values)
        super().__init__(
            config=config,
            base_model_class=CLIPVisionTransformer,
            base_model_name="vision_model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            pooling_strategy="mean",
        )

    def forward(
        self,
        pixel_values: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> tuple | ImageClassifierOutput:
        """Encode images, mean-pool patch tokens (excluding CLS), and classify."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        outputs = self.vision_model(
            pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        sequence_output = jnp.mean(outputs[0][:, 1:, :], axis=1)
        logits = self.classifier(sequence_output) if self.config.num_labels > 0 else sequence_output
        return ImageClassifierOutput(
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_encoder(self):
        """Return the vision encoder backbone."""
        return self.vision_model

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this model has a classification head."""
        raise NotImplementedError("This model has an image classification head, not a language model head.")

    def get_embedding(self):
        """Return the vision patch embedding module."""
        return self.vision_model.embeddings

    def get_task_head(self):
        """Return the image classification head."""
        return self.classifier


@register_module(config=CLIPConfig, model_type="clip", task_type=TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION)
class CLIPModel(EasyDeLBaseModule):
    """Joint dual-encoder CLIP model for contrastive training and zero-shot classification."""

    def __init__(
        self,
        config: CLIPConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLIP dual-encoder model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        text_config = self.config.get_text_config()
        vision_config = self.config.vision_config
        self.projection_dim = self.config.projection_dim
        self.text_embed_dim = text_config.hidden_size
        self.vision_embed_dim = vision_config.hidden_size

        self.text_model = CLIPTextTransformer(
            text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.vision_model = CLIPVisionTransformer(
            vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        linear_class = partial(
            ColumnParallelLinear,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(0.02),
            use_bias=False,
            rngs=rngs,
        )
        self.visual_projection = linear_class(config.vision_config.hidden_size, self.projection_dim)
        self.text_projection = linear_class(config.get_text_config().hidden_size, self.projection_dim)
        self.logit_scale = ArrayParam.bound(
            shape=(),
            dtype=jnp.float32,
            init_method="ones",
            key=None,
            value=jnp.ones((), dtype=jnp.float32) * self.config.logit_scale_init_value,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        pixel_values: Array,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions=None,
        output_hidden_states=None,
    ) -> CLIPOutput:
        """Encode images and text into the shared normalized embedding space and score pairs."""
        mask_info, position_ids = self._prepare_text_inputs(input_ids, attention_mask, mask_info, position_ids)
        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        text_outputs = self.text_model(
            input_ids=input_ids,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        image_embeds = checkpoint_name(self.visual_projection(vision_outputs[1]), name="visual_projection_output")
        text_embeds = checkpoint_name(self.text_projection(text_outputs[1]), name="text_projection_output")
        image_embeds = image_embeds / jnp.linalg.norm(image_embeds, axis=-1, keepdims=True)
        text_embeds = text_embeds / jnp.linalg.norm(text_embeds, axis=-1, keepdims=True)

        logits_per_text = jnp.matmul(text_embeds, image_embeds.T) * jnp.exp(self.logit_scale)
        return CLIPOutput(
            logits_per_image=logits_per_text.T,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )

    @staticmethod
    def _prepare_text_inputs(
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None,
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"] | None,
    ) -> tuple[MaskInfo, Int[Array, "batch seq_len"]]:
        """Build the text tower's ``mask_info`` and ``position_ids``."""
        return _prepare_clip_text_inputs(input_ids, attention_mask, mask_info, position_ids, cast_mask_bool=True)

    def get_text_features(
        self,
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
    ):
        """Extract projected text features."""
        mask_info, position_ids = self._prepare_text_inputs(input_ids, attention_mask, mask_info, position_ids)
        text_outputs = self.text_model(input_ids=input_ids, mask_info=mask_info, position_ids=position_ids)
        return checkpoint_name(self.text_projection(text_outputs[1]), name="text_projection_output")

    def get_image_features(self, pixel_values: Array):
        """Extract projected image features."""
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        return checkpoint_name(self.visual_projection(vision_outputs[1]), name="visual_projection_output")

    def compute_loss(
        self,
        *,
        labels=None,
        loss_config=None,
        loss_kwargs=None,
        **batch,
    ) -> tuple[tp.Any, CLIPOutput]:
        """Compute symmetric contrastive CLIP loss on an image-text batch."""
        forward_batch = batch
        try:
            call_signature = inspect.signature(self.forward)
        except (TypeError, ValueError):
            call_signature = None
        if call_signature is not None:
            call_parameters = call_signature.parameters
            if not any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in call_parameters.values()):
                accepted_keys = set(call_parameters.keys())
                forward_batch = {key: value for key, value in batch.items() if key in accepted_keys}
        if forward_batch.get("input_ids", None) is not None and forward_batch.get("inputs_embeds", None) is not None:
            forward_batch = dict(forward_batch)
            forward_batch.pop("inputs_embeds", None)
        outputs = self(**forward_batch)
        loss = LossMetrics(loss=clip_loss(outputs.logits_per_text))
        outputs = outputs.replace(loss=loss.loss)
        return outputs, loss  # pyright: ignore[reportReturnType]

    def get_encoder(self):
        """Return the vision encoder tower."""
        return self.vision_model

    def get_decoder(self):
        """Return the text encoder tower."""
        return self.text_model

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since CLIP has projection heads only."""
        raise NotImplementedError("This model does not have a language model head.")

    def get_embedding(self):
        """Return the text model embedding layer."""
        return self.text_model.embeddings
