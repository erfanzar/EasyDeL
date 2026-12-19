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

"""Spectrax implementation of THUDM's GLM-4V vision-language model."""

import math
from functools import partial
from itertools import groupby

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import EmbeddingInfo, ModelOutput, VLMCausalLMOutput
from easydel.infra.utils import ACT2FN
from easydel.layers import (
    ColumnParallelLinear,
    Embed,
    RMSNorm,
    RowParallelLinear,
    VisionPatchEmbed,
    dense_gate_up_layout,
    split_fused_gate_up_projection,
    split_interleaved_pair_last_axis,
)
from easydel.layers.attention import block_diagonal_bias
from easydel.layers.attention._decoder_base import TransformerDecoderLayer
from easydel.layers.norms import LayerNorm
from easydel.layers.rotary import vision_grid_rotary_embeddings
from easydel.modules._base import BaseVisionLanguageModule
from easydel.modules._base._vlm_features import _torch_bicubic_resize_weights
from easydel.modules._base.decoder_model import BaseDecoderModel
from easydel.modules._base.vision_module import (
    BaseVLMForConditionalGeneration,
    PackedVisionAttention,
    PackedVisionBlock,
    run_vlm_forward,
)
from easydel.modules.glm.modeling_glm import GlmAttention, GlmMLP

from .glm4v_configuration import Glm4vConfig, Glm4vTextConfig, Glm4vVisionConfig


@auto_pytree
class Glm4vModelOutputWithPast(ModelOutput):
    """Base model output for GLM4V multimodal model."""

    last_hidden_state: Array | None = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    rope_deltas: Array | None = None


def bicubic_border_resample_matrix(num_out: int, num_in: int) -> np.ndarray:
    """1-D resampling matrix reproducing HF GLM-4V's bicubic position-embedding interpolation."""
    return _torch_bicubic_resize_weights(num_in, num_out, dtype=np.float32)


create_attention_mask = block_diagonal_bias


class Glm4vVisionMLP(spx.Module):
    """SwiGLU MLP for the GLM-4V vision encoder sized by ``out_hidden_size``."""

    def __init__(
        self,
        config: Glm4vVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize fused ``gate_up_proj`` and ``down_proj`` for vision blocks."""
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.out_hidden_size
        self.act = ACT2FN[config.hidden_act]
        self.gate_up_proj = ColumnParallelLinear(
            config.hidden_size,
            (self.intermediate_size, self.intermediate_size),
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layout=dense_gate_up_layout(self.intermediate_size),
        )
        self.down_proj = RowParallelLinear(
            self.intermediate_size,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    @property
    def reform_param(self):
        """Return checkpoint reform rules for the fused ``gate_up_proj``."""
        return self.gate_up_proj.build_reform_param("gate_up_proj", config=self.config)

    def forward(self, x: Array) -> Array:
        """Apply SwiGLU transformation to vision patch features."""
        gate, up = split_fused_gate_up_projection(self.gate_up_proj(x), config=self.config)
        return self.down_proj(self.act(gate) * up)


class Glm4vVisionAttention(PackedVisionAttention):
    """Bidirectional packed vision MHA with fused QKV and 2D split-half RoPE."""

    _qkv_bias = False
    _qkv_bias_config_attr = "attention_bias"
    _proj_bias = False
    _rope_compute_dtype = None


class Glm4vVisionBlock(PackedVisionBlock):
    """Pre-RMSNorm bidirectional vision transformer block."""

    _attn_class = Glm4vVisionAttention
    _mlp_class = Glm4vVisionMLP
    _norm_class = RMSNorm
    _norm_eps_attr = "rms_norm_eps"


class Glm4vVisionPatchMerger(spx.Module):
    """Cross-modal vision-to-language connector with LayerNorm + SwiGLU."""

    def __init__(
        self,
        dim: int,
        context_dim: int,
        hidden_act: str,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        partition_manager=None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize projection, norm, and gated MLP connector."""
        self.partition_manager = partition_manager
        self.proj = ColumnParallelLinear(
            dim, dim, use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.norm = LayerNorm(dim, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.act1 = partial(jax.nn.gelu, approximate=False)
        self.act = ACT2FN[hidden_act]
        self.gate_up_proj = ColumnParallelLinear(
            dim,
            (context_dim, context_dim),
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layout=dense_gate_up_layout(context_dim),
        )
        self.down_proj = RowParallelLinear(
            context_dim, dim, use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    @property
    def reform_param(self):
        """Return HF checkpoint mappings for ``post_projection_norm`` and ``gate_up_proj``."""
        return {
            "post_projection_norm": {
                "splits": [{"name": "norm", "spliter": lambda x: x}],
                "inverse_spliter": lambda x: x,
            },
            **self.gate_up_proj.build_reform_param("gate_up_proj"),
        }

    def forward(self, hidden_state: Array) -> Array:
        """Project, normalize, and apply SwiGLU to downsampled patch features."""
        hidden_state = apply_logical_sharding(
            self.proj(hidden_state),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.partition_manager,
        )
        gate, up = split_interleaved_pair_last_axis(self.gate_up_proj(self.act1(self.norm(hidden_state))))
        return apply_logical_sharding(
            self.down_proj(self.act(gate) * up),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.partition_manager,
        )


@register_module(TaskType.BASE_VISION, config=Glm4vConfig, model_type="glm4v")
class Glm4vVisionModel(EasyDeLBaseModule):
    """GLM-4V vision encoder with bicubic 2D position interpolation, 2D RoPE, and spatial downsample."""

    config_class = Glm4vVisionConfig

    def __init__(
        self,
        config: Glm4vVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize patch embedding, bicubic pos embedding, vision blocks, downsample, and merger."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = VisionPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.hidden_size,
            precision=precision,
            dtype=dtype,
            param_dtype=param_dtype,
            partition_manager=config.runtime_sharding_resolver,
            rngs=rngs,
            use_bias=True,
        )
        self.post_conv_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.post_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        num_positions = int((config.image_size // config.patch_size) ** 2)
        with self.assign_layer_stage(0, total_layers=config.depth):
            self.pos_embed = Embed(
                num_embeddings=num_positions,
                features=config.hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        self.num_grid_per_side = int(math.sqrt(num_positions))
        self._head_dim_ro = ((config.hidden_size // config.num_heads) // 2) // 2

        self.blocks = nn.ModuleList([])
        for idx in range(config.depth):
            with self.assign_layer_stage(idx, total_layers=config.depth):
                self.blocks.append(
                    Glm4vVisionBlock(
                        config, layer_idx=idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
                    )
                )
        self.downsample = nn.Conv2d(
            in_channels=config.hidden_size,
            out_channels=config.out_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
            use_bias=True,
            dtype=dtype,
            rngs=rngs,
            precision=precision,
        )
        self.merger = Glm4vVisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.intermediate_size,
            hidden_act=config.hidden_act,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            partition_manager=config.runtime_sharding_resolver,
            rngs=rngs,
        )

    @property
    def reform_param(self):
        """Map HF ``embeddings.position_embedding`` to ``pos_embed``."""
        return {
            "embeddings.position_embedding": {
                "splits": [{"name": "pos_embed", "spliter": lambda x: x}],
                "inverse_spliter": lambda x: x,
            }
        }

    def get_dtype(self) -> jnp.dtype:
        """Return position-embedding parameter dtype."""
        return self.pos_embed.weight.value.dtype

    def fast_pos_embed_interpolate(self, grid_thw: Array) -> Array:
        """Bicubic-interpolate 2D position embeddings and permute into spatial-merge blocks."""
        merge_size = self.spatial_merge_size
        side = self.num_grid_per_side
        pos_weight = self.pos_embed.weight.value
        pos_grid = pos_weight.astype(jnp.float32).reshape(side, side, pos_weight.shape[-1])
        highest = jax.lax.Precision.HIGHEST
        patch_pos_embeds_permute = []
        for t, h, w in np.asarray(grid_thw).tolist():
            t, h, w = int(t), int(h), int(w)
            rows = jnp.asarray(bicubic_border_resample_matrix(h, side))
            cols = jnp.asarray(bicubic_border_resample_matrix(w, side))
            pos_embed = jnp.einsum("hs,swd->hwd", rows, pos_grid, precision=highest)
            pos_embed = jnp.einsum("hwd,xw->hxd", pos_embed, cols, precision=highest)
            pos_embed = pos_embed.astype(pos_weight.dtype).reshape(h * w, -1)
            if t > 1:
                pos_embed = jnp.tile(pos_embed, (t, 1))
            pos_embed = pos_embed.reshape(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            patch_pos_embeds_permute.append(
                jnp.transpose(pos_embed, (0, 1, 3, 2, 4, 5)).reshape(-1, pos_embed.shape[-1])
            )
        return jnp.concatenate(patch_pos_embeds_permute, axis=0)

    def rot_pos_emb(self, grid_thw: Array, max_grid_size: int) -> Array:
        """Compute 2D rotary embeddings for vision patches."""
        return vision_grid_rotary_embeddings(grid_thw, max_grid_size, 2 * self._head_dim_ro, self.spatial_merge_size)

    def forward(self, hidden_states: Array, *, grid_thw: Array) -> Array:
        """Encode patches through ViT blocks, spatial downsample conv, and patch merger."""
        hidden_states = self.post_conv_layernorm(self.patch_embed(hidden_states))
        hidden_states = hidden_states + self.fast_pos_embed_interpolate(grid_thw).astype(hidden_states.dtype)

        grid_lens = grid_thw[:, 1] * grid_thw[:, 2]
        cu_seqlens = jnp.pad(jnp.cumsum(jnp.repeat(grid_lens, grid_thw[:, 0]), dtype="i4"), (1, 0), constant_values=0)
        rotary_pos_emb = self.rot_pos_emb(grid_thw, max_grid_size=int(np.array(grid_thw)[:, 1:].max()))
        rotary_pos_emb = jnp.concatenate([rotary_pos_emb, rotary_pos_emb], axis=-1)

        def _layer_loop(block, carry):
            hs, idx = carry
            with self._layer_stage_context(idx, layers=self.blocks):
                hs = block(hs, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb)
            return self._mark_layer_stage_boundary(hs, idx, layers=self.blocks), idx + 1

        hidden_states, _ = self.blocks.scan(
            _layer_loop,
            (hidden_states, 0),
            trace=not self.config.scan_layers or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("vision"),
        )
        hidden_states = self.post_layernorm(hidden_states)
        m = self.spatial_merge_size
        hidden_states = self.downsample(hidden_states.reshape(-1, m, m, hidden_states.shape[-1]))
        return self.merger(hidden_states.reshape(-1, self.config.out_hidden_size))

    def get_encoder(self):
        """Return this vision encoder."""
        return self

    def get_decoder(self):
        """Raise NotImplementedError — vision tower has no decoder."""
        raise NotImplementedError("Vision model does not have a decoder.")

    def get_lm_head(self):
        """Raise NotImplementedError — vision tower has no LM head."""
        raise NotImplementedError("Vision model does not have a language model head.")

    def get_embedding(self):
        """Return the patch embedding layer."""
        return self.patch_embed


class Glm4vTextMLP(GlmMLP):
    """SwiGLU feed-forward network for GLM4V text decoder."""


class Glm4vTextAttention(GlmAttention):
    """GLM4V text attention with GPT-J interleaved partial RoPE and bias-free ``o_proj``."""


class Glm4vTextDecoderLayer(TransformerDecoderLayer):
    """GLM4V sandwich 4-norm text decoder block."""

    _attn_class = Glm4vTextAttention
    _mlp_class = Glm4vTextMLP
    _norm_topology = "sandwich_4norm"
    _attn_pre_norm_attr = "input_layernorm"
    _attn_post_norm_attr = "post_self_attn_layernorm"
    _mlp_pre_norm_attr = "post_attention_layernorm"
    _mlp_post_norm_attr = "post_mlp_layernorm"
    _checkpoint_residual = False
    _checkpoint_layer_output = False


@register_module(TaskType.BASE_MODULE, config=Glm4vTextConfig, model_type="glm4v")
class Glm4vTextModel(BaseDecoderModel):
    """GLM4V text decoder backbone."""

    config_class = Glm4vTextConfig
    _layer_class = Glm4vTextDecoderLayer
    _checkpoint_embeddings = False
    _checkpoint_model_output = False
    _validate_sequence_length = False

    def get_encoder(self):
        """Raise NotImplementedError — text model has no encoder."""
        raise NotImplementedError("Text model does not have an encoder.")

    def get_lm_head(self):
        """Raise NotImplementedError — base text model has no LM head."""
        raise NotImplementedError("Text model does not have a language model head.")


@register_module(TaskType.VISION_LM, config=Glm4vConfig, model_type="glm4v")
class Glm4vModel(EasyDeLBaseModule):
    """GLM4V multimodal model integrating ``visual`` encoder and ``language_model`` decoder."""

    def __init__(
        self,
        config: Glm4vConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GLM4V vision tower and text decoder."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.visual = Glm4vVisionModel(
            config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.language_model = Glm4vTextModel(
            config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def get_input_embeddings(self):
        """Return the text token embedding layer."""
        return self.language_model.get_embedding()

    def set_input_embeddings(self, value):
        """Replace the text token embedding layer."""
        self.language_model.embed_tokens = value

    def get_decoder(self):
        """Return the text decoder backbone."""
        return self.language_model

    def get_rope_index(
        self,
        *,
        input_ids: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        attention_mask: Array | None = None,
    ) -> tuple[Array, Array]:
        """Compute 3D M-RoPE position IDs and deltas for text, image, and video tokens."""
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        image_token_id = self.config.image_token_id
        video_start_token_id = self.config.video_start_token_id
        video_end_token_id = self.config.video_end_token_id
        if input_ids is None:
            raise ValueError("`input_ids` must be provided to compute RoPE indices.")

        batch_size, seq_length = input_ids.shape
        attention_mask = (
            jnp.ones_like(input_ids, dtype=jnp.int32) if attention_mask is None else attention_mask.astype(jnp.int32)
        )
        if image_grid_thw is None and video_grid_thw is None:
            pos = jnp.where(attention_mask == 0, 1, jnp.cumsum(attention_mask, axis=-1) - 1).astype(jnp.int32)
            position_ids = jnp.broadcast_to(pos[None, ...], (3, batch_size, seq_length))
            deltas = (position_ids.max(axis=(0, 2), keepdims=True) + 1 - seq_length).reshape(-1, 1).astype(jnp.int32)
            return position_ids, deltas

        position_ids = np.ones((3, batch_size, seq_length), dtype=np.int32)
        mrope_position_deltas: list[int] = []
        image_index = video_index = video_group_index = 0
        total_input_ids = np.array(input_ids)
        total_attention_mask = np.array(attention_mask)
        image_grid = np.array(image_grid_thw) if image_grid_thw is not None else None
        video_grid = np.array(video_grid_thw) if video_grid_thw is not None else None

        for i in range(batch_size):
            valid = total_attention_mask[i] == 1
            tokens = total_input_ids[i][valid].tolist()
            token_types: list[str] = []
            video_check_flg = False
            for token in tokens:
                if token == video_start_token_id:
                    video_check_flg = True
                elif token == video_end_token_id:
                    video_check_flg = False
                if token == image_token_id:
                    token_types.append("video" if video_check_flg else "image")
                else:
                    token_types.append("text")

            llm_pos_ids_list: list[np.ndarray] = []
            for modality_type, group_iter in groupby(enumerate(token_types), key=lambda x: x[1]):
                group = list(group_iter)
                start_idx, end_idx = group[0][0], group[-1][0] + 1
                st_idx = int(llm_pos_ids_list[-1].max() + 1) if llm_pos_ids_list else 0
                if modality_type == "image":
                    assert image_grid is not None, "`image_grid_thw` must be provided for image tokens."
                    t, h, w = image_grid[image_index]
                    gt, gh, gw = int(t), int(h) // spatial_merge_size, int(w) // spatial_merge_size
                    ti = np.arange(gt)[:, None].repeat(gh * gw, axis=1).reshape(-1)
                    hi = np.arange(gh)[None, :, None].repeat(gt, axis=0).repeat(gw, axis=2).reshape(-1)
                    wi = np.arange(gw)[None, None, :].repeat(gt, axis=0).repeat(gh, axis=1).reshape(-1)
                    llm_pos_ids_list.append(np.stack([ti, hi, wi], axis=0) + st_idx)
                    image_index += 1
                elif modality_type == "video":
                    assert video_grid is not None, "`video_grid_thw` must be provided for video tokens."
                    gh = int(video_grid[video_index][1]) // spatial_merge_size
                    gw = int(video_grid[video_index][2]) // spatial_merge_size
                    ti = np.zeros((gh * gw,), dtype=np.int32)
                    hi = np.arange(gh)[None, :, None].repeat(gw, axis=2).reshape(-1)
                    wi = np.arange(gw)[None, None, :].repeat(gh, axis=1).reshape(-1)
                    llm_pos_ids_list.append(np.stack([ti, hi, wi], axis=0) + st_idx)
                    video_group_index += 1
                    if video_group_index >= int(video_grid[video_index][0]):
                        video_index += 1
                        video_group_index = 0
                else:
                    llm_pos_ids_list.append(
                        np.arange(end_idx - start_idx, dtype=np.int32)[None, :].repeat(3, axis=0) + st_idx
                    )

            llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
            position_ids[:, i, valid] = llm_positions
            mrope_position_deltas.append(int(llm_positions.max() + 1 - seq_length))

        return jnp.asarray(position_ids), jnp.asarray(np.array(mrope_position_deltas, dtype=np.int32).reshape(-1, 1))

    def get_video_features(self, pixel_values_videos: Array, video_grid_thw: Array | None = None):
        """Encode video frames through the vision encoder and split per video."""
        pixel_values_videos = pixel_values_videos.astype(self.visual.get_dtype())
        if video_grid_thw is None:
            raise ValueError("`video_grid_thw` must be provided when `pixel_values_videos` is not None.")
        try:
            video_grid = np.asarray(video_grid_thw)
        except jax.errors.TracerArrayConversionError:
            return self.visual(pixel_values_videos, grid_thw=video_grid_thw)
        flattened_video_grid_thw = np.concatenate(
            [np.tile(np.array([1, int(h), int(w)], dtype=video_grid.dtype), (int(t), 1)) for t, h, w in video_grid],
            axis=0,
        )
        video_embeds = self.visual(pixel_values_videos, grid_thw=jnp.asarray(flattened_video_grid_thw))
        indices = np.cumsum((video_grid.prod(-1) // self.visual.spatial_merge_size**2).tolist())[:-1]
        return jnp.split(video_embeds, indices) if len(indices) > 0 else (video_embeds,)

    def get_image_features(self, pixel_values: Array, image_grid_thw: Array | None = None):
        """Encode image patches through the vision encoder and split per image."""
        pixel_values = pixel_values.astype(self.visual.get_dtype())
        if image_grid_thw is None:
            raise ValueError("`image_grid_thw` must be provided when `pixel_values` is not None.")
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        try:
            image_grid = np.asarray(image_grid_thw)
        except jax.errors.TracerArrayConversionError:
            return image_embeds
        indices = np.cumsum((image_grid.prod(-1) // self.visual.spatial_merge_size**2).tolist())[:-1]
        return jnp.split(image_embeds, indices) if len(indices) > 0 else (image_embeds,)

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        image_embeds: Array | None = None,
        video_embeds: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute multimodal embeddings by merging vision features into text placeholders."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        if pixel_values is not None and pixel_values_videos is not None:
            raise ValueError("Passing both `pixel_values` and `pixel_values_videos` is not supported.")
        if inputs_embeds is None:
            inputs_embeds = super().compute_embedding(input_ids)

        if image_embeds is None and pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            if isinstance(image_embeds, (list, tuple)):
                image_embeds = jnp.concatenate(image_embeds, axis=0)
        if image_embeds is not None:
            inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=image_embeds.astype(inputs_embeds.dtype),
                placeholder_token_id=self.config.image_token_id,
            )

        if video_embeds is None and pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            if isinstance(video_embeds, (list, tuple)):
                video_embeds = jnp.concatenate(video_embeds, axis=0)
        if video_embeds is not None:
            video_placeholders = [self.config.image_token_id]
            if self.config.video_token_id is not None:
                video_placeholders.append(self.config.video_token_id)
            inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=video_embeds.astype(inputs_embeds.dtype),
                placeholder_token_id=video_placeholders,
            )
        return inputs_embeds

    def compute_embedding_with_info(
        self,
        input_ids: Int[Array, "batch seq_len"],
        *,
        attention_mask: Array | None = None,
        **kwargs,
    ) -> tuple[Array, EmbeddingInfo]:
        """Compute multimodal embeddings along with 3D mRoPE positions and rope deltas."""
        inputs_embeds = self.compute_embedding(input_ids, **kwargs)
        has_image = kwargs.get("pixel_values") is not None or kwargs.get("image_embeds") is not None
        has_video = kwargs.get("pixel_values_videos") is not None or kwargs.get("video_embeds") is not None
        position_ids, rope_deltas = self.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=kwargs.get("image_grid_thw") if has_image else None,
            video_grid_thw=kwargs.get("video_grid_thw") if has_video else None,
            attention_mask=attention_mask,
        )
        return inputs_embeds, EmbeddingInfo(position_ids=position_ids, rope_deltas=rope_deltas)

    def _prepare_glm4v_inputs(
        self,
        *,
        input_ids,
        inputs_embeds,
        attention_mask,
        position_ids,
        pixel_values,
        pixel_values_videos,
        image_grid_thw,
        video_grid_thw,
        rope_deltas,
    ):
        """Prepare merged embeddings and 3D mRoPE ``position_ids``/``rope_deltas``."""
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
            )
        if position_ids is None:
            position_ids, rope_deltas = self.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw if pixel_values is not None else None,
                video_grid_thw=video_grid_thw if pixel_values_videos is not None else None,
                attention_mask=attention_mask,
            )
        elif position_ids.ndim == 2:
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, *position_ids.shape))
        return inputs_embeds, position_ids, rope_deltas

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        rope_deltas: Array | None = None,
        cache_position: Array | None = None,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        **kwargs,
    ) -> Glm4vModelOutputWithPast:
        """Fuse vision and text inputs and run ``language_model`` with 3D M-RoPE."""
        del cache_position, kwargs
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        inputs_embeds, position_ids, rope_deltas = self._prepare_glm4v_inputs(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            rope_deltas=rope_deltas,
        )
        outputs = self.language_model(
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
        )
        return Glm4vModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=rope_deltas,
        )

    def get_encoder(self):
        """Return the vision encoder."""
        return self.visual

    def get_lm_head(self):
        """Raise NotImplementedError — base model has no LM head."""
        raise NotImplementedError("Glm4vModel does not have a language model head.")

    def get_embedding(self):
        """Return the token embedding layer."""
        return self.language_model.embed_tokens


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Glm4vConfig, model_type="glm4v")
class Glm4vForConditionalGeneration(BaseVLMForConditionalGeneration[Glm4vModel, Glm4vConfig]):  # type: ignore
    """GLM4V multimodal conditional-generation model."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "glm4v"
    _config_class = Glm4vConfig
    _base_model_class = Glm4vModel
    _supports_video = True
    _uses_mrope = True
    _vision_tower_name = "visual"
    _projector_name = "merger"
    _language_model_name = "language_model"
    _pass_spatial_merge_size = True
    _set_vocab_size = True

    @property
    def visual(self):
        """Return the vision encoder from the base model."""
        return self.base_model.visual

    @property
    def language_model(self):
        """Return the text decoder from the base model."""
        return self.base_model.language_model

    def get_image_features(self, pixel_values: Array, image_grid_thw: Array | None = None, **kwargs):
        """Extract image features using the vision encoder."""
        del kwargs
        return self.base_model.get_image_features(pixel_values, image_grid_thw)

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Delegate multimodal embedding computation to ``base_model``."""
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        rope_deltas: Array | None = None,
        cache_position: Array | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        """Run multimodal forward pass and apply the LM head with optional logit soft-capping."""
        del kwargs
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
            extra_base_kwargs={
                "pixel_values_videos": pixel_values_videos,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "rope_deltas": rope_deltas,
                "cache_position": cache_position,
            },
            output_class=VLMCausalLMOutput,
            return_image_hidden_states=False,
            include_rope_deltas=True,
            sharding_fn=apply_logical_sharding,
        )


__all__ = [
    "Glm4vConfig",
    "Glm4vForConditionalGeneration",
    "Glm4vModel",
    "Glm4vModelOutputWithPast",
    "Glm4vTextConfig",
    "Glm4vTextModel",
    "Glm4vVisionConfig",
    "Glm4vVisionModel",
]
