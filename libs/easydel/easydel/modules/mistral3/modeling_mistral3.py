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

"""Mistral3 (Pixtral) vision-language model implementation."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput, VLMCausalLMOutput
from easydel.layers import ParallelLinear, RMSNorm
from easydel.modules._base import BaseVisionLanguageModule
from easydel.modules._base.vision_module import (
    BaseCompositeVLMModel,
    BaseVLMForConditionalGeneration,
    TwoLayerProjector,
    run_vlm_forward,
)

from .mistral3_configuration import Mistral3Config


@auto_pytree
class Mistral3ModelOutput(BaseModelOutput):
    """Model output carrying text hidden states and optional projected image embeddings."""

    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None


@dataclass
class _Mistral3LegacyOutputFields:
    """Seed dataclass field order for the public loss-first output contract."""

    loss: Array | None = None
    logits: Array | None = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None
    image_hidden_states: Array | None = None


@auto_pytree
class Mistral3CausalLMOutputWithPast(VLMCausalLMOutput, _Mistral3LegacyOutputFields):
    """Mistral3 autoregressive output retaining loss-first positional construction."""


class Mistral3PatchMerger(spx.Module):
    """Aspect-ratio-aware spatial patch merger (channel-major unfold + linear projection)."""

    def __init__(
        self,
        config: Mistral3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Mistral3 spatial patch merger."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        num_feature_layers = 1 if isinstance(config.vision_feature_layer, int) else len(config.vision_feature_layer)
        hidden_size = config.vision_config.hidden_size * num_feature_layers
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.vision_config.patch_size
        self.merging_layer = ParallelLinear(
            hidden_size * self.spatial_merge_size**2,
            hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.02),
        )

    def forward(
        self,
        image_features: jax.Array,
        image_sizes: jax.Array,
        *,
        patch_lengths: jax.Array | None = None,
        patch_grid_sizes: jax.Array | None = None,
        patch_attention_mask: jax.Array | None = None,
        return_attention_mask: bool = False,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """Merge complete spatial ``k x k`` patch blocks in a packed or padded patch stream."""
        k = self.spatial_merge_size
        capacity, d = image_features.shape
        concrete_sizes = image_sizes is not None and not any(
            isinstance(value, jax.core.Tracer) for value in jax.tree.leaves(image_sizes)
        )
        if concrete_sizes:
            merged_capacity = sum(
                (int(height) // self.patch_size // k) * (int(width) // self.patch_size // k)
                for height, width in jax.device_get(image_sizes)
            )
        else:
            merged_capacity = capacity // (k * k)
        grids = jnp.asarray(patch_grid_sizes if patch_grid_sizes is not None else image_sizes, dtype=jnp.int32)
        if patch_grid_sizes is None:
            grids = grids // self.patch_size
        lengths = jnp.asarray(patch_lengths, dtype=jnp.int32) if patch_lengths is not None else jnp.prod(grids, -1)
        if grids.ndim != 2 or grids.shape[-1] != 2 or lengths.shape != grids.shape[:1]:
            raise ValueError("Patch geometry must have shapes (num_images, 2) and (num_images,)")
        if grids.shape[0] == 0 or capacity == 0 or merged_capacity == 0:
            merged = jnp.zeros((merged_capacity, d * k * k), dtype=image_features.dtype)
            valid = jnp.zeros((merged_capacity,), dtype=jnp.bool_)
        else:
            merged_lengths = jnp.prod(grids // k, axis=-1)
            merged_ends = jnp.cumsum(merged_lengths)
            rows = jnp.arange(merged_capacity, dtype=jnp.int32)
            image_index = jnp.minimum(jnp.sum(rows[:, None] >= merged_ends[None, :], axis=-1), grids.shape[0] - 1)
            merged_starts = merged_ends - merged_lengths
            patch_starts = jnp.cumsum(lengths) - lengths
            local_rows = rows - merged_starts[image_index]
            merged_width = jnp.maximum(grids[image_index, 1] // k, 1)
            top = (local_rows // merged_width) * k
            left = (local_rows % merged_width) * k
            offsets = jnp.arange(k * k, dtype=jnp.int32)
            indices = (
                patch_starts[image_index, None]
                + (top[:, None] + offsets[None, :] // k) * grids[image_index, 1, None]
                + left[:, None]
                + offsets[None, :] % k
            )
            valid = (rows < merged_ends[-1]) & jnp.all(
                (indices >= patch_starts[image_index, None])
                & (indices < (patch_starts + lengths)[image_index, None])
                & (indices < capacity),
                axis=-1,
            )
            if patch_attention_mask is not None:
                patch_mask = jnp.asarray(patch_attention_mask, dtype=jnp.bool_).reshape(-1)
                if patch_mask.shape != (capacity,):
                    raise ValueError("patch_attention_mask must have one entry per patch capacity row")
                valid &= jnp.all(jnp.take(patch_mask, indices, axis=0, mode="clip"), axis=-1)
            patches = jnp.take(image_features, indices, axis=0, mode="clip")
            merged = jnp.where(valid[:, None], patches.transpose(0, 2, 1).reshape(merged_capacity, d * k * k), 0)
        image_features = jnp.where(valid[:, None], self.merging_layer(merged), 0)
        return (image_features, valid) if return_attention_mask else image_features


class Mistral3MultiModalProjector(TwoLayerProjector):
    """RMSNorm + :class:`Mistral3PatchMerger` + two-layer MLP vision-to-text projector."""

    def __init__(
        self,
        config: Mistral3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize pre-norm, patch merger, and two-layer MLP."""
        self.config = config
        num_feature_layers = 1 if isinstance(config.vision_feature_layer, int) else len(config.vision_feature_layer)
        in_dim = config.vision_config.hidden_size * num_feature_layers
        text_hidden = config.get_text_config().hidden_size
        self.norm = RMSNorm(
            in_dim, eps=config.get_text_config().rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.patch_merger = Mistral3PatchMerger(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        super().__init__(
            in_dim,
            text_hidden,
            text_hidden,
            use_bias=config.multimodal_projector_bias,
            act_fn=config.projector_hidden_act,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        image_features: jax.Array,
        image_sizes: jax.Array,
        *,
        patch_lengths: jax.Array | None = None,
        patch_grid_sizes: jax.Array | None = None,
        patch_attention_mask: jax.Array | None = None,
        return_attention_mask: bool = False,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """Normalize, spatially merge, project into text hidden space, and zero invalid rows."""
        image_features, valid = self.patch_merger(
            self.norm(image_features),
            image_sizes,
            patch_lengths=patch_lengths,
            patch_grid_sizes=patch_grid_sizes,
            patch_attention_mask=patch_attention_mask,
            return_attention_mask=True,
        )
        hidden_states = checkpoint_name(self.linear_1(image_features), name="projector_linear1")
        hidden_states = checkpoint_name(self.linear_2(self.act(hidden_states)), name="projector_linear2")
        hidden_states = jnp.where(valid[:, None], hidden_states, 0)
        return (hidden_states, valid) if return_attention_mask else hidden_states


@register_module(TaskType.BASE_MODULE, config=Mistral3Config, model_type="mistral3")
class Mistral3Model(BaseCompositeVLMModel):
    """Mistral3 composite trunk: Pixtral vision tower + patch-merging projector + Mistral LM."""

    _projector_class = Mistral3MultiModalProjector
    _output_class = Mistral3ModelOutput
    _image_token_id_attr = "image_token_index"

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        del dtype, param_dtype, precision, rngs
        self.vocab_size = config.get_text_config().vocab_size

    def get_image_features(
        self, pixel_values: Array, image_sizes: Array, *, return_valid_length: bool = False
    ) -> Array | tuple[Array, Array]:
        """Extract Pixtral features, apply spatial patch merging, and project into LM space."""
        image_features = self.vision_tower(pixel_values, output_hidden_states=True, image_sizes=image_sizes)
        if isinstance(self.vision_feature_layer, int):
            selected = image_features.hidden_states[self.vision_feature_layer]
        else:
            selected = jnp.concatenate([image_features.hidden_states[i] for i in self.vision_feature_layer], axis=-1)
        projected = self.multi_modal_projector(
            selected.squeeze(0),
            image_sizes,
            patch_lengths=getattr(image_features, "patch_lengths", None),
            patch_grid_sizes=getattr(image_features, "patch_grid_sizes", None),
            patch_attention_mask=getattr(image_features, "patch_attention_mask", None),
            return_attention_mask=return_valid_length,
        )
        if return_valid_length:
            features, valid = projected
            return features, jnp.sum(valid, dtype=jnp.int32)
        return projected

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        image_features_valid_length: Array | int | None = None,
        pixel_values: Array | None = None,
        image_sizes: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute text embeddings and merge variable-size projected image features."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        image_token_id = self.config.image_token_index
        llm_input_ids = (
            jnp.where(input_ids == image_token_id, 0, input_ids) if image_token_id >= self.vocab_size else input_ids
        )
        inputs_embeds = super(BaseCompositeVLMModel, self).compute_embedding(llm_input_ids)
        if image_features is None and pixel_values is not None:
            if image_sizes is None:
                raise ValueError("`image_sizes` must be provided when `pixel_values` is not None.")
            image_features, image_features_valid_length = self.get_image_features(
                pixel_values, image_sizes, return_valid_length=True
            )
        if image_features is not None:
            inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=image_features.reshape(-1, image_features.shape[-1]).astype(inputs_embeds.dtype),
                placeholder_token_id=image_token_id,
                multimodal_embeddings_valid_length=image_features_valid_length,
            )
        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        image_sizes: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ):
        """Encode optional images with ``image_sizes``, merge embeddings, and run ``language_model``."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if pixel_values is not None and input_ids is None:
            raise ValueError("`input_ids` must be provided when `pixel_values` is not None.")
        image_features = image_features_valid_length = None
        if pixel_values is not None:
            if image_sizes is None:
                raise ValueError("`image_sizes` must be provided when `pixel_values` is not None.")
            image_features, image_features_valid_length = self.get_image_features(
                pixel_values, image_sizes, return_valid_length=True
            )
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids, image_features=image_features, image_features_valid_length=image_features_valid_length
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
            **lm_kwargs,
        )
        return self._build_output(outputs, image_features if pixel_values is not None else None)

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        image_sizes: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
    ):
        """Prepare generation inputs including ``pixel_values`` and ``image_sizes``."""
        model_inputs = super().prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        model_inputs["image_sizes"] = image_sizes
        return model_inputs

    def get_decoder(self):
        """Return the language model decoder."""
        return self.language_model

    def get_embedding(self):
        """Return the text token embedding layer."""
        return self.language_model.embed_tokens


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Mistral3Config, model_type="mistral3")
class Mistral3ForConditionalGeneration(BaseVLMForConditionalGeneration[Mistral3Model, Mistral3Config]):  # type: ignore
    """Mistral3 / Pixtral conditional-generation VLM with LM head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "mistral3"
    _config_class = Mistral3Config
    _base_model_class = Mistral3Model
    _output_class = Mistral3CausalLMOutputWithPast
    _image_token_id_attr = "image_token_index"
    _supports_video = False
    _uses_mrope = False
    _vision_tower_name = "vision_tower"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"

    def get_image_features(
        self,
        pixel_values: Float[Array, "batch channels height width"],
        image_sizes: Array | None = None,
        *,
        return_valid_length: bool = False,
        **kwargs,
    ) -> Array | tuple[Array, Array]:
        """Extract and project image features preserving optional ``return_valid_length``."""
        del kwargs
        return self.base_model.get_image_features(
            pixel_values=pixel_values, image_sizes=image_sizes, return_valid_length=return_valid_length
        )

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Delegate multimodal embedding computation to ``base_model``."""
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        image_sizes: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ) -> Mistral3CausalLMOutputWithPast:
        """Run Mistral3 multimodal forward pass and return :class:`Mistral3CausalLMOutputWithPast`."""
        return run_vlm_forward(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            apply_lm_head=apply_lm_head,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            pixel_values=pixel_values,
            extra_base_kwargs={"image_sizes": image_sizes, **lm_kwargs},
            output_class=Mistral3CausalLMOutputWithPast,
            validate_input_ids_or_embeds=True,
            sharding_fn=apply_logical_sharding,
        )
