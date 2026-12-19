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

"""Generic base class for Vision-Language Models (VLMs)."""

import inspect
from abc import abstractmethod
from collections.abc import Callable

import jax
import numpy as np
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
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
from easydel.infra.modeling_outputs import VLMCausalLMOutput
from easydel.layers.rotary import MultiModalRotaryEmbedding

from ._base_task_module import ConfigT, ModelT
from ._vlm_features import (
    MultiDimensionalRoPEFeature,
    MultiModalMergeFeature,
    VideoProcessingFeature,
    VisionEncoderFeature,
)
from .conditional_generation_module import BaseConditionalGenerationModule


class BaseVisionLanguageModule(BaseConditionalGenerationModule[ModelT, ConfigT]):
    """Generic base class for multimodal Vision-Language Models (image, optional video, optional mRoPE)."""

    # Class attributes for VLM capabilities
    _supports_video: bool = False
    _uses_mrope: bool = False

    # Component name mapping (override if model uses different names)
    _vision_tower_name: str = "vision_tower"
    _projector_name: str = "multi_modal_projector"
    _language_model_name: str = "language_model"

    # Keys injected by the offline trainers (SFT / preference family) purely for
    # loss masking. They are consumed by the trainer before the forward call and
    # are not model inputs; the inner text decoder signature does not accept them.
    # A VLM head that carries ``**kwargs`` bypasses ``compute_loss``'s signature
    # filter, so these keys would otherwise be threaded into the text model and
    # raise ``TypeError``. Subclasses may extend the tuple if they surface extra
    # trainer-only fields.
    _trainer_only_call_keys: tuple[str, ...] = ("completion_mask", "assistant_masks")

    def __init__(
        self,
        config: ConfigT,
        base_model: ModelT | None = None,
        base_model_class: type[ModelT] | None = None,
        base_model_name: str = "model",
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        vision_feature_layer: int | list[int] = -1,
        vision_feature_select_strategy: str = "default",
        image_token_index: int | None = None,
        video_token_index: int | None = None,
        temporal_patch_size: int = 2,
        tokens_per_second: float = 1.0,
        spatial_merge_size: int = 2,
        mrope_section: tuple[int, int, int] = (24, 20, 20),
        tie_word_embeddings: bool = False,
        logit_cap: float | None = None,
        router_aux_loss_coef: float | None = None,
        lm_head_name: str = "lm_head",
        create_lm_head: bool = True,
        lm_head_bias: bool = False,
        lm_head_kernel_init: Callable | None = None,
    ):
        """Initialize the VLM wrapper and vision/merge/video/mRoPE helper features."""
        super().__init__(
            config=config,
            base_model=base_model,
            base_model_class=base_model_class,
            base_model_name=base_model_name,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            tie_word_embeddings=tie_word_embeddings,
            logit_cap=logit_cap,
            router_aux_loss_coef=router_aux_loss_coef,
            lm_head_name=lm_head_name,
            lm_head_bias=lm_head_bias,
            lm_head_kernel_init=lm_head_kernel_init,
            create_lm_head=create_lm_head,
        )
        self._clear_dynamic_language_stage_hints()

        image_token_index = image_token_index or getattr(config, "image_token_id", None)
        video_token_index = video_token_index or getattr(config, "video_token_id", None)

        self._vision_encoder_feature = VisionEncoderFeature(
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
        )

        self._multimodal_merge_feature = MultiModalMergeFeature(
            strategy="placeholder",
            image_token_id=image_token_index,
            video_token_id=video_token_index,
        )

        if self._supports_video:
            self._video_feature = VideoProcessingFeature(
                temporal_patch_size=temporal_patch_size,
                tokens_per_second=tokens_per_second,
            )
        else:
            self._video_feature = None

        if self._uses_mrope:
            rotary_modules = tuple(spx.iter_modules(self.base_model, with_path=False, select=MultiModalRotaryEmbedding))
            # Families configure their own allocation, sometimes with different
            # head widths. Keep it for the default section; a custom constructor
            # allocation must reach the actual attention modules, not just this
            # wrapper's position helper.
            effective_section = mrope_section
            if tuple(mrope_section) == (24, 20, 20) and rotary_modules:
                effective_section = rotary_modules[0].mrope_section
            self._mrope_feature = MultiDimensionalRoPEFeature(
                spatial_merge_size=spatial_merge_size,
                mrope_section=effective_section,
            )
            if tuple(mrope_section) != (24, 20, 20):
                for rotary in rotary_modules:
                    self._mrope_feature.configure_rotary(rotary)
        else:
            self._mrope_feature = None

    def _clear_dynamic_language_stage_hints(self) -> None:
        """Let MPMD infer language-model ownership in multimodal schedules.

        In VLMs, the language decoder can be the first active scheduled region
        for text-only inputs, or it can run after the vision path for multimodal
        inputs. Static construction-time stage hints from the standalone text
        model are therefore not a reliable owner for the composite VLM graph.
        """
        if not self._pipeline_stage_regions_enabled():
            return
        try:
            language_model = self.get_language_model()
        except AttributeError:
            return
        for _path, var in spx.live_variables(language_model):
            metadata = getattr(var, "metadata", None)
            if isinstance(metadata, dict):
                metadata.pop("pipeline_stage", None)
        for module in (self, self.base_model, language_model):
            if hasattr(module, "_spx_export_cache"):
                object.__setattr__(module, "_spx_export_cache", None)

    @abstractmethod
    def get_image_features(
        self,
        pixel_values: Float[Array, "batch channels height width"],
        **kwargs,
    ) -> Float[Array, "batch num_patches hidden"]:
        """Extract and project image features from ``pixel_values``."""
        raise NotImplementedError(f"{self.__class__.__name__} must implement get_image_features()")

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Delegate multimodal embedding computation to ``self.base_model``."""
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def compute_embedding_with_info(self, input_ids, *args, **kwargs):
        """Compute multimodal embeddings and auxiliary info (e.g., mRoPE positions/DeepStack)."""
        # When a wrapper overrides `compute_embedding`, we still want to expose
        # any auxiliary embedding info (e.g. position_ids / rope_deltas /
        # deepstack tensors) produced by the underlying base model. Some VLMs
        # require this info when calling the forward with `inputs_embeds`.
        if self.__class__.compute_embedding is BaseVisionLanguageModule.compute_embedding:
            return self.base_model.compute_embedding_with_info(input_ids, *args, **kwargs)

        inputs_embeds = self.compute_embedding(input_ids, *args, **kwargs)
        embed_info = None

        base_fn = getattr(self.base_model, "compute_embedding_with_info", None)
        if callable(base_fn):
            try:
                _, embed_info = base_fn(input_ids, *args, **kwargs)
            except TypeError:
                # Some base models may not accept wrapper-specific kwargs
                # (e.g. pixel_values). Fall back to passing only parameters that
                # exist in the base signature.
                import inspect

                sig = inspect.signature(base_fn)
                if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    raise
                filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
                _, embed_info = base_fn(input_ids, *args, **filtered_kwargs)

        return inputs_embeds, embed_info

    def get_video_features(
        self,
        pixel_values_videos: Float[Array, "batch temporal channels height width"],
        video_grid_thw: tuple | None = None,
        **kwargs,
    ) -> Float[Array, "batch num_tokens hidden"]:
        """Extract and project video features (override in video-capable VLMs)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support video input. "
            "Override get_video_features() to add video support."
        )

    def compute_video_grid(
        self, num_frames: int, height: int, width: int, patch_size: int, spatial_merge_size: int | None = None
    ) -> tuple[int, int, int]:
        """Compute post-merge ``(T, H, W)`` video token grid dimensions."""
        if self._video_feature is None:
            raise NotImplementedError(f"{type(self).__name__} does not support video input.")
        if spatial_merge_size is None:
            spatial_merge_size = self._mrope_feature.spatial_merge_size if self._mrope_feature is not None else 1
        return self._video_feature.compute_video_grid(num_frames, height, width, patch_size, spatial_merge_size)

    def get_temporal_positions(self, video_grid_thw: Array, second_per_grid_ts: list[float] | None = None) -> Array:
        """Return flattened temporal positions scaled by ``tokens_per_second``."""
        if self._video_feature is None:
            raise NotImplementedError(f"{type(self).__name__} does not support video input.")
        return self._video_feature.get_temporal_positions(video_grid_thw, second_per_grid_ts)

    def compute_vision_positions(self, grid_thw: tuple[int, int, int], start_position: int = 0):
        """Return ``(t, h, w)`` mRoPE positions for a raw vision grid after spatial merging."""
        if self._mrope_feature is None:
            raise NotImplementedError(f"{type(self).__name__} does not use multi-dimensional RoPE.")
        t, h, w = grid_thw
        merge = self._mrope_feature.spatial_merge_size
        return self._mrope_feature.compute_vision_positions((t, h // merge, w // merge), start_position)

    @staticmethod
    def merge_multimodal_embeddings(
        input_ids: Int[Array, "batch seq_len"],
        inputs_embeds: Float[Array, "batch seq_len hidden"],
        multimodal_embeddings: Float[Array, "num_tokens hidden"],
        placeholder_token_id: int | list[int],
        *,
        multimodal_embeddings_valid_length: int | Int[Array, ""] | None = None,
    ) -> Float[Array, "batch seq_len hidden"]:
        """Replace placeholder tokens in ``inputs_embeds`` with ``multimodal_embeddings`` via cumsum gather.

        Validates concrete placeholder/feature counts eagerly (and optional ``multimodal_embeddings_valid_length``
        for capacity-padded arrays); under JIT, collators must enforce count equality prior to tracing.
        """
        batch_size, seq_len, hidden = inputs_embeds.shape
        if isinstance(placeholder_token_id, list):
            placeholder_token_id = jnp.array(placeholder_token_id)
            is_multimodal = jnp.isin(input_ids, placeholder_token_id)
        else:
            is_multimodal = input_ids == placeholder_token_id

        flat_mask = is_multimodal.reshape(-1)
        flat_embeds = inputs_embeds.reshape(-1, hidden)

        # Validate concrete host/eager inputs at the public merge boundary.
        # Under JIT the placeholder count is data-dependent, so collators must
        # enforce the same contract before tracing rather than forcing a host
        # callback into every training step.
        capacity = int(multimodal_embeddings.shape[0])
        provided = capacity
        if multimodal_embeddings_valid_length is not None:
            valid_length = multimodal_embeddings_valid_length
            # Inspect concrete metadata before any JAX conversion: otherwise a
            # static invalid value can become a tracer and evade the range check.
            if not isinstance(valid_length, jax.core.Tracer):
                valid_length = np.asarray(valid_length)
            if valid_length.ndim != 0 or not np.issubdtype(valid_length.dtype, np.integer):
                raise ValueError("`multimodal_embeddings_valid_length` must be a scalar integer.")
            provided = None
            if not isinstance(valid_length, jax.core.Tracer):
                provided = int(valid_length)
                if not 0 <= provided <= capacity:
                    raise ValueError(
                        f"`multimodal_embeddings_valid_length` must be between 0 and capacity {capacity}; "
                        f"got {provided}."
                    )

        placeholder_count = jnp.sum(flat_mask, dtype=jnp.int32)
        if provided is not None and not isinstance(placeholder_count, jax.core.Tracer):
            expected = int(placeholder_count)
            if expected != provided:
                raise ValueError(f"Expected {expected} placeholder tokens but got {provided} multimodal embeddings.")

        # The pad row is built at an explicit ``(1, hidden)`` shape rather than
        # with ``zeros_like(multimodal_embeddings[0:1])``. When a batch carries
        # no images the collator hands in a literal ``(0, hidden)`` tensor, and
        # the ``zeros_like`` form would then produce a ``(0, hidden)`` pad --
        # leaving ``flattened_padded`` empty and turning the cumsum gather below
        # into an out-of-bounds read. With a real row present the zero-image
        # case degrades correctly to "every gather lands on the zero pad, and
        # the mask discards it", so an empty batch is a true no-op.
        dummy_row = jnp.zeros((1, hidden), dtype=multimodal_embeddings.dtype)
        flattened_padded = jnp.concatenate([dummy_row, multimodal_embeddings], axis=0)
        gather_indices = jnp.cumsum(flat_mask)
        update_values = flattened_padded[gather_indices]

        merged = jnp.where(flat_mask[:, None], update_values, flat_embeds)
        return merged.reshape(batch_size, seq_len, hidden)

    def _select_vision_features(
        self,
        hidden_states: tuple[Array, ...],
        feature_layer: int | list[int] | None = None,
        select_strategy: str | None = None,
    ) -> Array:
        """Select vision encoder features using ``_vision_encoder_feature``."""
        return self._vision_encoder_feature.extract_features(
            hidden_states, feature_layer=feature_layer, select_strategy=select_strategy
        )

    def _get_multimodal_mask(self, input_ids: Int[Array, "batch seq_len"]) -> Array:
        """Return boolean mask of image/video placeholder positions."""
        return self._multimodal_merge_feature.create_multimodal_mask(input_ids)

    def get_vision_tower(self) -> spx.Module:
        """Return the vision encoder component from ``self.base_model``."""
        if hasattr(self.base_model, self._vision_tower_name):
            return getattr(self.base_model, self._vision_tower_name)
        for name in ["visual", "vision_model", "image_encoder"]:
            if hasattr(self.base_model, name):
                return getattr(self.base_model, name)
        raise AttributeError(
            f"Cannot find vision tower. Tried: {self._vision_tower_name}, visual, vision_model, image_encoder"
        )

    def get_projector(self) -> spx.Module:
        """Return the multimodal projector component from ``self.base_model``."""
        if hasattr(self.base_model, self._projector_name):
            return getattr(self.base_model, self._projector_name)
        for name in ["projector", "mm_projector", "vision_projector"]:
            if hasattr(self.base_model, name):
                return getattr(self.base_model, name)
        raise AttributeError(
            f"Cannot find projector. Tried: {self._projector_name}, projector, mm_projector, vision_projector"
        )

    def get_language_model(self) -> spx.Module:
        """Return the language model component from ``self.base_model``."""
        if hasattr(self.base_model, self._language_model_name):
            return getattr(self.base_model, self._language_model_name)
        for name in ["text_model", "llm", "decoder", "language_model"]:
            if hasattr(self.base_model, name):
                return getattr(self.base_model, name)
        raise AttributeError(f"Cannot find language model. Tried: {self._language_model_name}, text_model, llm, decoder")

    def get_encoder(self) -> spx.Module:
        """Return the vision tower encoder."""
        return self.get_vision_tower()

    def get_decoder(self) -> spx.Module:
        """Return the language model decoder."""
        return self.get_language_model()

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Float[Array, "batch channels height width"] | None = None,
        pixel_values_videos: Float[Array, "..."] | None = None,
        image_grid_thw: tuple | None = None,
        video_grid_thw: tuple | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        """Run the VLM base model, optionally project vocabulary logits, and compute any auxiliary losses."""
        outputs = self.base_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        lm_logits = None
        if apply_lm_head:
            lm_logits = self.compute_lm_logits(hidden_states)

        rope_deltas = getattr(outputs, "rope_deltas", None)
        router_logits = getattr(outputs, "router_logits", None)
        image_hidden_states = getattr(outputs, "image_hidden_states", None)
        video_hidden_states = getattr(outputs, "video_hidden_states", None)

        router_attention_mask = attention_mask
        if router_attention_mask is None and mask_info is not None:
            q_seg = getattr(mask_info, "_q_segment_ids", None)
            if q_seg is not None:
                router_attention_mask = (q_seg[:, 0, :] if q_seg.ndim == 3 else q_seg) >= 0

        aux_loss = self.compute_aux_loss(outputs, attention_mask=router_attention_mask)

        return VLMCausalLMOutput(
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            last_stream_state=getattr(outputs, "last_stream_state", None),
            attentions=outputs.attentions,
            image_hidden_states=image_hidden_states,
            video_hidden_states=video_hidden_states,
            rope_deltas=rope_deltas,
            router_logits=router_logits,
            aux_loss=aux_loss,
            indexer_aux_loss=getattr(outputs, "indexer_aux_loss", None),
            loop_aux_hidden_states=getattr(outputs, "loop_aux_hidden_states", None),
        )

    def _drop_trainer_only_kwargs(self, kwargs: dict) -> dict:
        """Pop trainer-only loss-masking keys (e.g. ``completion_mask``) from ``kwargs`` in place."""
        for key in self._trainer_only_call_keys:
            kwargs.pop(key, None)
        return kwargs

    def prepare_inputs_for_call(self, **kwargs):
        """Strip trainer-only keys before forwarding variadic VLM kwargs into the inner decoder."""
        return self._drop_trainer_only_kwargs(kwargs)

    def prepare_inputs_for_generation(
        self,
        input_ids: Array,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        attention_mask: Array | None = None,
        **kwargs,
    ) -> dict:
        """Prepare generation inputs including ``pixel_values`` and optional 3D mRoPE positions."""
        try:
            signature = inspect.signature(self.base_model.prepare_inputs_for_generation)
            accepts_var_kwargs = any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()
            )
            forwarded_kwargs = {
                key: value
                for key, value in kwargs.items()
                if value is not None and (accepts_var_kwargs or key in signature.parameters)
            }
        except (TypeError, ValueError):
            forwarded_kwargs = {}
        model_inputs = self.base_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
            **forwarded_kwargs,
        )
        model_inputs["pixel_values"] = pixel_values
        for key, value in kwargs.items():
            if value is not None:
                model_inputs[key] = value

        if self._uses_mrope:
            explicit_position_ids = kwargs["position_ids"] if "position_ids" in kwargs else None
            position_ids = model_inputs["position_ids"] if "position_ids" in model_inputs else None
            rope_deltas = model_inputs["rope_deltas"] if "rope_deltas" in model_inputs else None
            image_grid_thw = model_inputs["image_grid_thw"] if "image_grid_thw" in model_inputs else None
            video_grid_thw = model_inputs["video_grid_thw"] if "video_grid_thw" in model_inputs else None

            if explicit_position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
                position_ids, rope_deltas = self.base_model.get_rope_index(
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                )
                model_inputs["position_ids"] = position_ids
                model_inputs["rope_deltas"] = rope_deltas
            elif position_ids is None:
                model_inputs["position_ids"] = self._mrope_feature.get_default_position_ids(
                    sequence_length=input_ids.shape[1], batch_size=input_ids.shape[0]
                )
                if rope_deltas is None:
                    model_inputs["rope_deltas"] = jnp.zeros((input_ids.shape[0], 1), dtype=jnp.int32)
            elif position_ids is not None and hasattr(position_ids, "ndim") and position_ids.ndim == 2:
                batch_size, sequence_length = position_ids.shape
                position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, batch_size, sequence_length))
                model_inputs["position_ids"] = position_ids
                if rope_deltas is None:
                    max_pos = jnp.max(position_ids)
                    model_inputs["rope_deltas"] = jnp.full(
                        (batch_size, 1),
                        max_pos + 1 - sequence_length,
                        dtype=jnp.int32,
                    )
        return model_inputs

    def update_inputs_for_generation(
        self,
        model_outputs,
        model_kwargs: dict,
    ) -> dict:
        """Advance generation kwargs and drop single-step visual inputs once cached."""
        model_kwargs = self.base_model.update_inputs_for_generation(
            model_outputs,
            model_kwargs,
        )
        # Vision inputs only needed on first iteration
        model_kwargs.pop("pixel_values", None)
        model_kwargs.pop("pixel_values_videos", None)
        model_kwargs.pop("image_grid_thw", None)
        model_kwargs.pop("video_grid_thw", None)
        model_kwargs.pop("image_grid_hws", None)
        model_kwargs.pop("image_sizes", None)
        model_kwargs.pop("image_max_grid_size", None)
        model_kwargs.pop("video_max_grid_size", None)
        model_kwargs.pop("image_embeds", None)
        model_kwargs.pop("video_embeds", None)
        model_kwargs.pop("visual_embeds", None)
        model_kwargs.pop("image_hidden_states", None)
        model_kwargs.pop("video_hidden_states", None)
        model_kwargs.pop("image_features", None)
        model_kwargs.pop("video_features", None)
        return model_kwargs
