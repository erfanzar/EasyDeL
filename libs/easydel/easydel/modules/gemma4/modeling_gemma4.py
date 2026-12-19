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
"""Gemma4 multimodal model implementation (mixed sliding/global attention, PLE, KV sharing, MoE, ViT)."""

import typing
from functools import cached_property

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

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
from easydel.infra.factory import TaskType, register_module, registry
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutput,
    CausalLMOutput,
    DecoderLayerOutput,
    EmbeddingInfo,
    EncoderLayerOutput,
    VLMCausalLMOutput,
)
from easydel.infra.sharding import TensorLayout, mesh_axis_size
from easydel.infra.utils import ACT2FN, ArrayParam, auto_remat, blockwise_ffn
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    Embed,
    FusedColumnLayout,
    GatedMoEExperts,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    ParallelLinear,
    RowParallelLinear,
    dense_gate_up_layout,
    dense_qkv_layout,
    resolve_tied_embedding_sharding_layout,
    split_fused_gate_up_projection,
)
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP, gated_mlp_forward, moe_gated_expert_forward
from easydel.layers.norms import lowfloats, rms_norm
from easydel.layers.rotary import AxialVisionRotaryEmbedding
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseVisionLanguageModule,
    apply_logit_softcapping,
    has_concrete_no_tokens,
    make_softcap_logit_postprocess,
    resolve_final_logit_softcapping,
)
from easydel.modules._base.vision_module import BaseViTEncoder, merge_multimodal_embeddings
from easydel.modules.auto.auto_modeling import AutoEasyDeLVisionModel
from easydel.utils.inference_mode import is_inference_mode

from .gemma4_configuration import Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig


def _has_registered_gemma4_vision_backend(config: Gemma4VisionConfig | None) -> bool:
    """Return ``True`` when a ``BASE_VISION`` backend is registered for ``config.model_type``."""
    if config is None:
        return False
    try:
        registry.get_module_registration(TaskType.BASE_VISION, config.model_type)
        return True
    except KeyError:
        return False


def _gemma4_vision_pixel_values_to_nhwc(pixel_values: Array) -> Array:
    """Normalize rank-4 NCHW or NHWC image tensors to NHWC layout."""
    if pixel_values.ndim != 4:
        raise ValueError("Gemma4 vision inputs must be rank-4 tensors.")
    if pixel_values.shape[-1] in (1, 3, 4):
        return pixel_values
    if pixel_values.shape[1] in (1, 3, 4):
        return jnp.transpose(pixel_values, (0, 2, 3, 1))
    return pixel_values


class Gemma4RMSNorm(spx.Module):
    """Gemma4 RMSNorm with optional learnable scale, fp32 statistics, and lowfloat promotion."""

    if typing.TYPE_CHECKING:

        def __call__(self, hidden_states: Array) -> Array: ...

    kernel_init = staticmethod(jax.nn.initializers.ones)

    def __init__(
        self,
        config: Gemma4TextConfig | Gemma4VisionConfig | None = None,
        param_dtype: jnp.dtype = jnp.float32,
        dim: int | None = None,
        epsilon: float | None = None,
        with_scale: bool = True,
    ):
        """Initialize Gemma4 RMSNorm."""
        self.epsilon = (config.rms_norm_eps if config is not None else 1e-6) if epsilon is None else epsilon
        self.param_dtype = param_dtype
        self.with_scale = with_scale
        if with_scale:
            dim = (config.hidden_size if config is not None else dim) if dim is None else dim
            self.weight = ArrayParam.bound(shape=(dim,), dtype=param_dtype, init_method="ones", key=None)

    def forward(self, hidden_states: Array) -> jax.Array:
        """Apply RMS normalization with optional learned scale."""
        target_dtype = jnp.bfloat16 if hidden_states.dtype in lowfloats else hidden_states.dtype
        if (
            is_inference_mode()
            and jnp.dtype(hidden_states.dtype) == jnp.bfloat16
            and (not self.with_scale or jnp.dtype(self.weight.value.dtype) == jnp.bfloat16)
        ):
            out = rms_norm(hidden_states, self.epsilon)
            return out * self.weight.value if self.with_scale else out
        out = rms_norm(hidden_states.astype(jnp.float32), self.epsilon)
        if self.with_scale:
            out = self.weight.value.astype(jnp.float32) * out
        return out.astype(target_dtype)


def _gemma4_vision_patchify(pixel_values: Array, patch_size: int) -> tuple[Array, Array]:
    """Convert raw images into flat patches and ``(x, y)`` patch position IDs."""
    pixel_values = _gemma4_vision_pixel_values_to_nhwc(pixel_values)
    batch_size, height, width, channels = pixel_values.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Gemma4 vision inputs must be divisible by the patch size ({patch_size}), got {(height, width)}."
        )
    grid_h, grid_w = height // patch_size, width // patch_size
    patches = pixel_values.reshape(batch_size, grid_h, patch_size, grid_w, patch_size, channels)
    patches = jnp.transpose(patches, (0, 1, 3, 2, 4, 5)).reshape(
        batch_size, grid_h * grid_w, patch_size * patch_size * channels
    )
    grid_x, grid_y = jnp.meshgrid(
        jnp.arange(grid_w, dtype=jnp.int32), jnp.arange(grid_h, dtype=jnp.int32), indexing="xy"
    )
    pos_ids = jnp.broadcast_to(
        jnp.stack((grid_x, grid_y), axis=-1).reshape(1, grid_h * grid_w, 2), (batch_size, grid_h * grid_w, 2)
    )
    return patches, pos_ids


def _gemma4_vision_prepare_inputs(
    pixel_values: Array,
    patch_size: int,
    pixel_position_ids: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Normalize rank-4 images or rank-3 pre-patchified tensors into ``(patches, pos_ids, padding_mask)``."""
    if pixel_values.ndim == 4:
        patches, inferred_pos = _gemma4_vision_patchify(pixel_values, patch_size)
        pos_ids = inferred_pos if pixel_position_ids is None else pixel_position_ids.astype(jnp.int32)
        return patches, pos_ids, jnp.zeros(patches.shape[:2], dtype=jnp.bool_)
    if pixel_values.ndim != 3:
        raise ValueError(
            "Gemma4 vision inputs must be either raw images `[batch, channels, height, width]` "
            "or flat patches `[batch, num_patches, patch_dim]`."
        )
    patches = pixel_values
    if pixel_position_ids is None:
        num_patches = patches.shape[1]
        grid_size = int(num_patches**0.5)
        if grid_size * grid_size != num_patches:
            raise ValueError(
                "Flat patch inputs require `pixel_position_ids` unless the patch count forms a perfect square."
            )
        grid_x, grid_y = jnp.meshgrid(
            jnp.arange(grid_size, dtype=jnp.int32), jnp.arange(grid_size, dtype=jnp.int32), indexing="xy"
        )
        pixel_position_ids = jnp.broadcast_to(
            jnp.stack((grid_x, grid_y), axis=-1).reshape(1, num_patches, 2), (patches.shape[0], num_patches, 2)
        )
    else:
        pixel_position_ids = pixel_position_ids.astype(jnp.int32)
    return patches, pixel_position_ids, jnp.all(pixel_position_ids == -1, axis=-1)


class Gemma4VisionPatchEmbedder(spx.Module):
    """Linear patch embedder plus factorized 2-D learned position embedding table."""

    def __init__(
        self,
        config: Gemma4VisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 vision patch embedder."""
        self.config = config
        self.input_proj = ColumnParallelLinear(
            3 * config.patch_size * config.patch_size,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.position_embedding_table = ArrayParam.bound(
            shape=(2, config.position_embedding_size, config.hidden_size),
            dtype=param_dtype,
            init_method="ones",
            key=None,
        )

    def _position_embeddings(self, pixel_position_ids: Array, padding_positions: Array) -> Array:
        """Gather per-axis 2-D position embeddings and zero padded slots."""
        clamped = jnp.clip(pixel_position_ids.astype(jnp.int32), min=0, max=self.config.position_embedding_size - 1)
        if clamped.shape[-1] != 2:
            raise ValueError(
                f"Gemma4 vision position ids must have shape `[batch, num_patches, 2]`, got {clamped.shape}."
            )
        table = self.position_embedding_table.value
        pos_emb = jnp.take(table[0], clamped[..., 0], axis=0) + jnp.take(table[1], clamped[..., 1], axis=0)
        return jnp.where(padding_positions[..., None], 0.0, pos_emb)

    def forward(self, pixel_values: Array, pixel_position_ids: Array, padding_positions: Array) -> Array:
        """Rescale ``[0, 1] -> [-1, 1]``, project patches, and add 2-D position embeddings."""
        pixel_values = 2.0 * (pixel_values.astype(jnp.float32) - 0.5)
        hidden_states = self.input_proj(pixel_values.astype(self.input_proj.weight.dtype))
        pos_emb = self._position_embeddings(pixel_position_ids, padding_positions)
        return checkpoint_name(hidden_states + pos_emb.astype(hidden_states.dtype), "vision_embeddings")


class Gemma4VisionClippableLinear(spx.Module):
    """Linear wrapper preserving HF ``*.linear.weight`` paths and optional activation clamping."""

    def __init__(
        self,
        config: Gemma4VisionConfig,
        in_features: int,
        out_features: int | tuple[int, ...],
        *,
        parallel_mode: str,
        use_bias: bool,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        layout: FusedColumnLayout | None = None,
        rngs: spx.Rngs,
    ):
        """Initialize clippable linear wrapper."""
        linear_cls = RowParallelLinear if parallel_mode == "row" else ColumnParallelLinear
        self.linear = linear_cls(
            in_features,
            out_features,
            use_bias=use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
            layout=layout,
        )
        self.use_clipped_linears = bool(getattr(config, "use_clipped_linears", False))
        if self.use_clipped_linears:
            if layout is not None:
                raise ValueError("Clipped Gemma4 linears carry per-projection bounds and cannot be fused.")
            for name, bound in (
                ("input_min", -float("inf")),
                ("input_max", float("inf")),
                ("output_min", -float("inf")),
                ("output_max", float("inf")),
            ):
                setattr(
                    self,
                    name,
                    ArrayParam.bound(
                        shape=(),
                        dtype=param_dtype,
                        init_method="constant",
                        init_kwargs={"value": bound},
                        key=None,
                        value=jnp.full((), bound, dtype=param_dtype),
                    ),
                )

    def forward(self, hidden_states: Array) -> Array:
        """Apply linear projection with optional input/output clamping."""
        if self.use_clipped_linears:
            hidden_states = jnp.clip(
                hidden_states,
                self.input_min.value.astype(hidden_states.dtype),
                self.input_max.value.astype(hidden_states.dtype),
            )
        hidden_states = self.linear(hidden_states)
        if self.use_clipped_linears:
            hidden_states = jnp.clip(
                hidden_states,
                self.output_min.value.astype(hidden_states.dtype),
                self.output_max.value.astype(hidden_states.dtype),
            )
        return hidden_states


class Gemma4VisionRotaryEmbedding(AxialVisionRotaryEmbedding):
    """2-D axial NeoX-style rotary embedding shared across Gemma4 vision layers."""

    def __init__(self, config: Gemma4VisionConfig, dtype: jnp.dtype = jnp.bfloat16):
        """Initialize 2-D vision RoPE."""
        self.head_dim = config.head_dim
        self.base = config.rope_parameters.get("rope_theta", 100.0)
        super().__init__(
            dim=self.head_dim,
            num_axes=2,
            theta=self.base,
            max_position=config.max_position_embeddings,
            is_neox_style=True,
            dtype=dtype,
        )

    def forward(self, query: Array, key: Array, pixel_position_ids: Array | None) -> tuple[Array, Array]:
        """Apply independent x/y RoPE rotations to ``query`` and ``key``."""
        return self.apply_to_qk(query, key, pixel_position_ids)


class Gemma4VisionAttention(spx.Module):
    """Bidirectional Gemma4 vision attention with Q/K/V RMSNorm and 2-D RoPE."""

    def __init__(
        self,
        config: Gemma4VisionConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 vision attention."""
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads

        q_size = self.num_attention_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        self.use_clipped_linears = bool(config.use_clipped_linears)
        common_kw = dict(
            use_bias=bool(config.attention_bias),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        if self.use_clipped_linears:
            for name, out_size in (("q_proj", q_size), ("k_proj", kv_size), ("v_proj", kv_size)):
                setattr(
                    self,
                    name,
                    Gemma4VisionClippableLinear(
                        config, config.hidden_size, out_size, parallel_mode="column", **common_kw
                    ),
                )
        else:
            qkv_layout = dense_qkv_layout(
                q_size, kv_size, query_prefix="q_proj.linear", key_prefix="k_proj.linear", value_prefix="v_proj.linear"
            )
            self.qkv_proj = Gemma4VisionClippableLinear(
                config,
                config.hidden_size,
                qkv_layout.segment_sizes,
                parallel_mode="column",
                layout=qkv_layout,
                **common_kw,
            )
        self.o_proj = Gemma4VisionClippableLinear(config, q_size, config.hidden_size, parallel_mode="row", **common_kw)
        self.q_norm = Gemma4RMSNorm(param_dtype=param_dtype, dim=self.head_dim, epsilon=config.rms_norm_eps)
        self.k_norm = Gemma4RMSNorm(param_dtype=param_dtype, dim=self.head_dim, epsilon=config.rms_norm_eps)
        self.v_norm = Gemma4RMSNorm(
            config=None, param_dtype=param_dtype, dim=self.head_dim, epsilon=config.rms_norm_eps, with_scale=False
        )
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=1.0,
            dropout_prob=config.attention_dropout,
            requires_cache=False,
        )

    @property
    def reform_param(self):
        """Return HF split/fuse checkpoint rules for fused ``qkv_proj.linear``."""
        if self.use_clipped_linears:
            return {}
        return self.qkv_proj.linear.build_reform_param("qkv_proj.linear", config=self.config)

    def forward(
        self,
        hidden_states: Array,
        rotary_emb: Gemma4VisionRotaryEmbedding,
        pixel_position_ids: Array | None = None,
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
    ) -> EncoderLayerOutput:
        """Apply bidirectional multi-head self-attention with 2-D patch RoPE."""
        pm = self.config.runtime_sharding_resolver
        hidden_states = apply_logical_sharding(
            hidden_states, dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        batch_size, sequence_length, _ = hidden_states.shape
        if self.use_clipped_linears:
            q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        else:
            q, k, v = self.qkv_proj.linear.split(self.qkv_proj(hidden_states), config=self.config)
        q = self.q_norm(q.reshape(batch_size, sequence_length, self.num_attention_heads, self.head_dim))
        k = self.k_norm(k.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim))
        v = self.v_norm(v.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim))
        q, k = rotary_emb(q, k, pixel_position_ids)
        attentions = self.attention_performer.forward(
            query_states=q, key_states=k, value_states=v, mode=common_types.MODE_TRAIN, mask_info=mask_info, causal=False
        )
        out = apply_logical_sharding(
            attentions.attention_outputs.reshape(batch_size, sequence_length, -1),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=pm,
        )
        out = apply_logical_sharding(
            self.o_proj(out), dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        return EncoderLayerOutput(
            hidden_states=checkpoint_name(out, "vision_attn_output"),
            attention_weight=attentions.attention_weights if output_attentions else None,
        )


class Gemma4VisionMLP(spx.Module):
    """Gated Gemma4 vision MLP using :class:`Gemma4VisionClippableLinear` wrappers."""

    def __init__(
        self,
        config: Gemma4VisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 vision MLP."""
        self.config = config
        self.act = ACT2FN[config.hidden_activation]
        self.use_clipped_linears = bool(config.use_clipped_linears)
        common_kw = dict(use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        if self.use_clipped_linears:
            for name in ("gate_proj", "up_proj"):
                setattr(
                    self,
                    name,
                    Gemma4VisionClippableLinear(
                        config, config.hidden_size, config.intermediate_size, parallel_mode="column", **common_kw
                    ),
                )
        else:
            self.gate_up_proj = Gemma4VisionClippableLinear(
                config,
                config.hidden_size,
                (config.intermediate_size, config.intermediate_size),
                parallel_mode="column",
                layout=dense_gate_up_layout(
                    config.intermediate_size, gate_prefix="gate_proj.linear", up_prefix="up_proj.linear"
                ),
                **common_kw,
            )
        self.down_proj = Gemma4VisionClippableLinear(
            config, config.intermediate_size, config.hidden_size, parallel_mode="row", **common_kw
        )

    @property
    def reform_param(self):
        """Return HF split/fuse checkpoint rules for fused ``gate_up_proj.linear``."""
        if self.use_clipped_linears:
            return {}
        return self.gate_up_proj.linear.build_reform_param("gate_up_proj.linear", config=self.config)

    def forward(self, hidden_states: Array) -> Array:
        """Apply gated vision MLP."""
        pm = self.config.runtime_sharding_resolver
        hidden_states = apply_logical_sharding(
            hidden_states, dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        if self.use_clipped_linears:
            gate_raw = checkpoint_name(self.gate_proj(hidden_states), "vision_mlp_gate_up")
            up = checkpoint_name(self.up_proj(hidden_states), "vision_mlp_gate_up")
        else:
            gate_raw, up = split_fused_gate_up_projection(
                checkpoint_name(self.gate_up_proj(hidden_states), "vision_mlp_gate_up"), config=self.config
            )
        gate = checkpoint_name(self.act(gate_raw), "vision_mlp_gate")
        out = apply_logical_sharding(
            checkpoint_name(self.down_proj(gate * up), "vision_mlp_down"),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=pm,
        )
        return checkpoint_name(out, "vision_mlp_output")


class Gemma4VisionEncoderLayer(spx.Module):
    """Sandwich-RMSNorm Gemma4 vision encoder block."""

    def __init__(
        self,
        config: Gemma4VisionConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 vision encoder layer."""
        self.config = config
        self.layer_idx = layer_idx
        self.input_layernorm = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.self_attn = Gemma4VisionAttention(
            config=config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.post_attention_layernorm = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.pre_feedforward_layernorm = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.post_feedforward_layernorm = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.mlp = Gemma4VisionMLP(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        hidden_states: Array,
        rotary_emb: Gemma4VisionRotaryEmbedding,
        pixel_position_ids: Array | None = None,
        mask_info: MaskInfo | None = None,
        attention_mask: Array | None = None,
        output_attentions: bool = False,
    ) -> EncoderLayerOutput:
        """Apply sandwich-norm attention and MLP residuals, zeroing padded tokens."""
        attn_out = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            rotary_emb=rotary_emb,
            pixel_position_ids=pixel_position_ids,
            mask_info=mask_info,
            output_attentions=output_attentions,
        )
        hidden_states = checkpoint_name(
            hidden_states + self.post_attention_layernorm(attn_out.hidden_states), "residual"
        )
        hidden_states = checkpoint_name(
            hidden_states + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(hidden_states))),
            "residual",
        )
        if attention_mask is not None:
            hidden_states = jnp.where(attention_mask[..., None], hidden_states, 0.0)
        return EncoderLayerOutput(
            hidden_states=checkpoint_name(hidden_states, "vision_layer_output"),
            attention_weight=attn_out.attention_weight,
        )


class Gemma4VisionEncoder(BaseViTEncoder):
    """Shared 2-D RoPE plus scan-friendly stack of :class:`Gemma4VisionEncoderLayer` blocks."""

    _layer_class = Gemma4VisionEncoderLayer
    _layer_takes_layer_idx = True
    _scan_scope = "vision"

    def __init__(
        self,
        config: Gemma4VisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize shared 2-D rotary embedding and encoder stack."""
        self.config = config
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.rotary_emb = Gemma4VisionRotaryEmbedding(config=config, dtype=dtype)
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        inputs_embeds: Array,
        attention_mask: Array | None,
        pixel_position_ids: Array | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> BaseModelOutput:
        """Encode patch embeddings with bidirectional masking and 2-D RoPE."""
        mask_info = None
        if attention_mask is not None:
            attention_mask = attention_mask.astype(jnp.bool_)
            mask_info = MaskInfo(_attention_mask=attention_mask[:, None, :, None] & attention_mask[:, None, None, :])
        return super().forward(
            inputs_embeds=inputs_embeds,
            mask_info=mask_info,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            rotary_emb=self.rotary_emb,
            pixel_position_ids=pixel_position_ids,
            attention_mask=attention_mask,
        )


class Gemma4VisionPooler(spx.Module):
    """Position-indexed spatial average pooler with ``sqrt(hidden_size)`` float32 scaling."""

    def __init__(self, config: Gemma4VisionConfig):
        """Initialize Gemma4 vision pooler."""
        self.hidden_size = config.hidden_size
        self.root_hidden_size = config.hidden_size**0.5

    def _avg_pool_by_positions(
        self, hidden_states: Array, pixel_position_ids: Array, length: int
    ) -> tuple[Array, Array]:
        input_seq_len = hidden_states.shape[1]
        kernel_size = int((input_seq_len // length) ** 0.5)
        kernel_size_squared = kernel_size**2
        if kernel_size_squared * length != input_seq_len:
            raise ValueError(
                f"Cannot pool hidden states of shape {hidden_states.shape} to length {length}: "
                f"{kernel_size=}^2 times {length=} must equal {input_seq_len}."
            )
        clamped = jnp.clip(pixel_position_ids.astype(jnp.int32), min=0)
        max_x = jnp.max(clamped[..., 0], axis=-1, keepdims=True) + 1
        k_idx = clamped // kernel_size
        weights = (
            jax.nn.one_hot(k_idx[..., 0] + (max_x // kernel_size) * k_idx[..., 1], length, dtype=jnp.float32)
            / kernel_size_squared
        )
        output = jnp.einsum("bnl,bnh->blh", weights, hidden_states.astype(jnp.float32)).astype(hidden_states.dtype)
        return output, jnp.any(weights != 0, axis=1)

    def forward(
        self,
        hidden_states: Array,
        pixel_position_ids: Array,
        padding_positions: Array,
        output_length: int | None = None,
    ) -> tuple[Array, Array]:
        """Pool encoder outputs to ``output_length`` soft tokens and scale in float32."""
        output_length = hidden_states.shape[1] if output_length is None else output_length
        if output_length > hidden_states.shape[1]:
            raise ValueError(
                f"Cannot output more soft tokens ({output_length}) than there are patches ({hidden_states.shape[1]})."
            )
        hidden_states = jnp.where(padding_positions[..., None], 0.0, hidden_states)
        valid_mask = ~padding_positions
        if hidden_states.shape[1] != output_length:
            hidden_states, valid_mask = self._avg_pool_by_positions(hidden_states, pixel_position_ids, output_length)
        return hidden_states.astype(jnp.float32) * self.root_hidden_size, valid_mask


@register_module(TaskType.BASE_VISION, config=Gemma4VisionConfig, model_type="gemma4_vision")
@register_module(TaskType.BASE_MODULE, config=Gemma4VisionConfig, model_type="gemma4_vision")
class Gemma4VisionModel(EasyDeLBaseModule):
    """End-to-end Gemma4 vision tower: patch embedder, 2-D RoPE encoder, pooler, optional standardization."""

    config_class = Gemma4VisionConfig

    def __init__(
        self,
        config: Gemma4VisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 vision model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.patch_embedder = Gemma4VisionPatchEmbedder(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.encoder = Gemma4VisionEncoder(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.pooler = Gemma4VisionPooler(config)
        if config.standardize:
            self.std_bias = ArrayParam.bound(
                shape=(config.hidden_size,), dtype=param_dtype, init_method="zeros", key=None
            )
            self.std_scale = ArrayParam.bound(
                shape=(config.hidden_size,), dtype=param_dtype, init_method="ones", key=None
            )

    def forward(
        self,
        pixel_values: Array,
        pixel_position_ids: Array | None = None,
        image_position_ids: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> BaseModelOutput:
        """Encode images or flat patches into stably compacted soft tokens."""
        output_attentions = bool(output_attentions)
        output_hidden_states = bool(output_hidden_states)
        pixel_position_ids = pixel_position_ids if pixel_position_ids is not None else image_position_ids
        patches, pixel_position_ids, padding_positions = _gemma4_vision_prepare_inputs(
            pixel_values=pixel_values, patch_size=self.config.patch_size, pixel_position_ids=pixel_position_ids
        )
        output_length = patches.shape[-2] // max(int(self.config.pooling_kernel_size), 1) ** 2
        inputs_embeds = self.patch_embedder(patches, pixel_position_ids, padding_positions)
        encoder_outputs = self.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=~padding_positions,
            pixel_position_ids=pixel_position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states, pooler_mask = self.pooler(
            encoder_outputs.last_hidden_state, pixel_position_ids, padding_positions, output_length=output_length
        )
        if self.config.standardize:
            hidden_states = (hidden_states - self.std_bias.value.astype(jnp.float32)) * self.std_scale.value.astype(
                jnp.float32
            )
        hidden_states = hidden_states.astype(inputs_embeds.dtype)
        flat_valid = pooler_mask.reshape(-1)
        hidden_states = jnp.where(flat_valid[:, None], hidden_states.reshape(-1, hidden_states.shape[-1]), 0)
        hidden_states = hidden_states[jnp.argsort(jnp.logical_not(flat_valid).astype(jnp.int32), stable=True)]
        return BaseModelOutput(
            last_hidden_state=checkpoint_name(hidden_states, "vision_model_output"),
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """Return the vision encoder stack."""
        return self.encoder

    def get_decoder(self):
        """Raise ``NotImplementedError`` since Gemma4 vision is encoder-only."""
        raise NotImplementedError("Gemma4 vision is an encoder-only model.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since Gemma4 vision has no LM head."""
        raise NotImplementedError("Gemma4 vision does not define an LM head.")

    def get_embedding(self):
        """Return the patch projection stem."""
        return self.patch_embedder.input_proj


class Gemma4Attention(UnifiedAttention):
    """Gemma4 text attention with sliding/global geometry, Q/K/V norms, ``k_eq_v``, and KV sharing."""

    def __init__(
        self,
        config: Gemma4TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        causal: bool = True,
        is_cross_attention: bool = False,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 attention layer."""
        self.layer_type = config.layer_types[layer_idx] if config.layer_types else None
        self.is_sliding = self.layer_type == "sliding_attention"
        self.use_alternative_attention = config.attention_k_eq_v and not self.is_sliding
        self._head_dim = self._resolve_head_dim(config)
        self._num_kv_heads = self._resolve_num_kv_heads(config)

        first_kv_shared = config.num_hidden_layers - getattr(config, "num_kv_shared_layers", 0)
        self.is_kv_shared_layer = layer_idx >= first_kv_shared > 0
        self.kv_shared_layer_index = (
            config.get_kv_shared_layer_mapping().get(layer_idx) if self.is_kv_shared_layer else None
        )
        if self.kv_shared_layer_index is None:
            self.is_kv_shared_layer = False

        causal = causal and config.use_bidirectional_attention != "all"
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
        self._head_dim = self._resolve_head_dim(config)
        self._num_kv_heads = self._resolve_num_kv_heads(config)
        self.v_norm = Gemma4RMSNorm(config=config, param_dtype=param_dtype, dim=self._head_dim, with_scale=False)

    def _kernel_sliding_window(self) -> int | None:
        return self.sliding_window

    @property
    def head_dim(self):
        """Per-head dimension (``global_head_dim`` on full layers, ``head_dim`` on sliding layers)."""
        return self._head_dim

    @head_dim.setter
    def head_dim(self, value):
        self._head_dim = value

    def _resolve_head_dim(self, config: Gemma4TextConfig) -> int:
        return config.global_head_dim if (not self.is_sliding and config.global_head_dim) else config.head_dim

    def _resolve_num_kv_heads(self, config: Gemma4TextConfig) -> int:
        if self.use_alternative_attention and config.num_global_key_value_heads is not None:
            return config.num_global_key_value_heads
        return config.num_key_value_heads

    def define_network(self, config, dtype, param_dtype, precision, rngs):
        """Construct fused or separate Q/K/V projections, ``o_proj``, RoPE, performer, and Q/K norms."""
        resolved_head_dim = self._resolve_head_dim(config)
        resolved_num_kv_heads = self._resolve_num_kv_heads(config)
        self._head_dim = self.head_dim = resolved_head_dim
        self._num_kv_heads = self.num_key_value_heads = resolved_num_kv_heads
        self.num_key_value_groups = config.num_attention_heads // resolved_num_kv_heads

        kernel_init = jax.nn.initializers.normal(config.initializer_range)
        q_size = config.num_attention_heads * resolved_head_dim
        kv_size = resolved_num_kv_heads * resolved_head_dim
        self.use_tp_interleaved_qkv = False
        if not self.use_alternative_attention and not self.is_kv_shared_layer:
            qkv_layout = dense_qkv_layout(q_size, kv_size)
            self.qkv_proj = ColumnParallelLinear(
                config.hidden_size,
                qkv_layout.segment_sizes,
                use_bias=config.attention_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=kernel_init,
                rngs=rngs,
                layout=qkv_layout,
            )
            self.use_tp_interleaved_qkv = True
        else:
            kv_sharding_layout = None
            raw_mesh = getattr(config, "mesh", None)
            jax_mesh = getattr(raw_mesh, "jax_mesh", raw_mesh)
            if jax_mesh is not None and hasattr(jax_mesh, "shape"):
                tp_axis = getattr(getattr(config, "partition_axis", None), "tensor_parallel_axis", "tp")
                tp_size = mesh_axis_size(jax_mesh, tp_axis)
                if tp_size > 1 and resolved_num_kv_heads % tp_size != 0:
                    kv_sharding_layout = TensorLayout((common_types.FSDP, common_types.EMPTY))
            proj_kw = dict(
                use_bias=config.attention_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=kernel_init,
                rngs=rngs,
            )
            self.q_proj = ColumnParallelLinear(config.hidden_size, q_size, **proj_kw)
            self.k_proj = ColumnParallelLinear(
                config.hidden_size, kv_size, sharding_layout=kv_sharding_layout, **proj_kw
            )
            self.v_proj = (
                self.k_proj
                if self.use_alternative_attention
                else ColumnParallelLinear(config.hidden_size, kv_size, sharding_layout=kv_sharding_layout, **proj_kw)
            )
        self.o_proj = RowParallelLinear(
            q_size,
            config.hidden_size,
            use_bias=config.attention_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.rotary = self._create_rotary(config, dtype)
        self.attention_performer = self._create_attention_performer(config, rngs)
        if self.use_qk_norm:
            self.q_norm = self._create_q_norm(config, dtype, param_dtype, rngs)
            self.k_norm = self._create_k_norm(config, dtype, param_dtype, rngs)

    @property
    def reform_param(self):
        """Return HF split/fuse rules when fused ``qkv_proj`` is present."""
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config) if hasattr(self, "qkv_proj") else {}

    def _create_q_norm(self, config, dtype, param_dtype, rngs):
        del dtype, rngs
        return Gemma4RMSNorm(config, param_dtype=param_dtype, dim=self._head_dim)

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        del dtype, rngs
        return Gemma4RMSNorm(config, param_dtype=param_dtype, dim=self._head_dim)

    def _create_attention_performer(self, config, rngs):
        return FlexibleAttentionModule(
            rngs=rngs, base_config=config, softmax_scale=1.0, dropout_prob=config.attention_dropout
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        query_states = self.q_norm(query_states)
        if self.use_alternative_attention:
            value_states = self.v_norm(value_states)
            key_states = self.k_norm(key_states)
        else:
            key_states = self.k_norm(key_states)
            value_states = self.v_norm(value_states)
        return query_states, key_states, value_states

    def _preprocess_qkv(self, query_states, key_states, value_states):
        return (
            (query_states, key_states, key_states)
            if self.use_alternative_attention
            else (query_states, key_states, value_states)
        )

    def _project_qkv_states(self, hidden_states):
        if hasattr(self, self._projection_attr("query_key_value_projection")):
            qkv = checkpoint_name(self.query_key_value_projection(hidden_states), "attn_qkv")
            return self.query_key_value_projection.split(qkv, config=self.config)
        q = checkpoint_name(self.query_projection(hidden_states), "attn_query")
        k = checkpoint_name(self.key_projection(hidden_states), "attn_key")
        if self.use_alternative_attention:
            return q, k, k
        return self._preprocess_qkv(q, k, checkpoint_name(self.value_projection(hidden_states), "attn_value"))

    def _forward_with_kv_capture(
        self,
        hidden_states,
        mask_info,
        position_ids,
        mode,
        cache_view,
        cache_metadata,
        output_attentions,
        frequencies,
        shared_global_kv=None,
        return_shared_kv=False,
    ):
        bsz, seq_len = hidden_states.shape[:2]
        q, k, v = self._project_qkv_states(hidden_states)
        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim)
        k = k.reshape(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        v = v.reshape(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        q, k, v = self.apply_qkv_shardings(*self._postprocess_qkv(q, k, v))
        q, k = self._apply_rotary(q, k, position_ids, frequencies)
        if not getattr(self.config, "is_looped", False):
            object.__setattr__(self, "_captured_kv", (k, v))
        return self._attend_and_project(
            q,
            k,
            v,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            use_cache=True,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )

    def _project_attn_output(self, attn_raw):
        attn_output = self.shard_attention_prod(self._merge_heads(attn_raw), pre_projection=True)
        attn_output = self.shard_attention_prod(checkpoint_name(self.output_projection(attn_output), "attn_output"))
        return self.resid_dropout(attn_output) if hasattr(self, "resid_dropout") else attn_output

    def _attend_and_project(
        self,
        query_states,
        key_states,
        value_states,
        *,
        mask_info,
        mode,
        cache_view,
        cache_metadata,
        output_attentions,
        use_cache,
        shared_attention_context=None,
        shared_global_kv=None,
        return_shared_kv=False,
    ):
        if shared_global_kv is not None or return_shared_kv:
            attn_raw, attn_weights_out, cache_view, captured_kv = self._run_attention_with_shared_kv(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mask_info=mask_info,
                mode=mode,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                output_attentions=output_attentions,
                causal=self.causal,
                sliding_window=self._kernel_sliding_window(),
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
            layer_out = AttentionLayerOutput(
                attention_output=self._project_attn_output(attn_raw),
                attention_weight=attn_weights_out,
                cache_view=cache_view,
            )
            return (layer_out, captured_kv) if return_shared_kv else layer_out

        causal_for_kernel = (
            False if (mask_info is not None and getattr(mask_info, "_causal_baked", False)) else self.causal
        )
        sliding_for_kernel = (
            None
            if (mask_info is not None and getattr(mask_info, "sliding_window_baked_in", False))
            else self._kernel_sliding_window()
        )
        init_attention_bias = None
        if use_cache:
            key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
                query=query_states,
                key=key_states,
                value=value_states,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                mask_info=mask_info,
                sliding_window=sliding_for_kernel,
                causal=causal_for_kernel,
            )
            if mask_info is not None and getattr(mask_info, "causal_mask_baked_in", False):
                causal_for_kernel = False
            if mask_info is not None and getattr(mask_info, "sliding_window_baked_in", False):
                sliding_for_kernel = None

        if shared_attention_context is not None:
            (
                key_states,
                value_states,
                mask_info,
                init_attention_bias,
                cache_metadata,
                causal_for_kernel,
                sliding_for_kernel,
            ) = shared_attention_context
        elif not self.is_kv_shared_layer and not getattr(self.config, "is_looped", False):
            object.__setattr__(
                self,
                "_captured_attention_context",
                (
                    key_states,
                    value_states,
                    mask_info,
                    init_attention_bias,
                    cache_metadata,
                    causal_for_kernel,
                    sliding_for_kernel,
                ),
            )

        attentions = self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            bias=None,
            cache_metadata=cache_metadata,
            cache_view=cache_view,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            causal=causal_for_kernel,
            sliding_window=sliding_for_kernel,
            softmax_aux=self._softmax_aux(),
            output_attentions=output_attentions,
            precision=self.precision,
        )
        if attentions.cache_view is not None:
            cache_view = attentions.cache_view
        return AttentionLayerOutput(
            attention_output=self._project_attn_output(attentions.attention_outputs),
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )

    def forward(
        self,
        hidden_states,
        mask_info,
        position_ids,
        mode,
        cache_view=None,
        cache_metadata=None,
        output_attentions=False,
        frequencies=None,
        alibi=None,
        shared_key_value=None,
        shared_attention_context=None,
        shared_global_kv=None,
        return_shared_kv=False,
    ):
        """Run Gemma4 attention with optional cross-layer KV sharing."""
        del alibi
        if shared_key_value is None:
            return self._forward_with_kv_capture(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
        if shared_global_kv is not None or return_shared_kv:
            raise ValueError("Looped hybrid_sliding_window shared_global_kv cannot be combined with KV sharing.")
        bsz, seq_len = hidden_states.shape[:2]
        q = self.q_norm(
            checkpoint_name(self.query_projection(hidden_states), "attn_query").reshape(
                bsz, seq_len, self.num_heads, self.head_dim
            )
        )
        k, v = shared_key_value
        q, k, v = self.apply_qkv_shardings(q, k, v)
        q, _ = self._apply_rotary(q, k, position_ids, frequencies)
        return self._attend_and_project(
            q,
            k,
            v,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            use_cache=cache_view is not None and shared_attention_context is None,
            shared_attention_context=shared_attention_context,
        )


class Gemma4MLP(GatedMLP):
    """Gated Gemma4 MLP with double-wide sizing on KV-shared layers and optional fp32 activation."""

    def __init__(
        self,
        config: Gemma4TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 gated MLP."""
        first_kv_shared = config.num_hidden_layers - config.num_kv_shared_layers
        use_double_wide = config.use_double_wide_mlp and (layer_idx >= first_kv_shared > 0)
        super().__init__(
            config=config,
            intermediate_size=config.intermediate_size * (2 if use_double_wide else 1),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            hidden_act=config.hidden_activation,
            layer_idx=layer_idx,
            rngs=rngs,
        )

    def forward(self, hidden_states: Array) -> Array:
        """Apply gated MLP honoring ``config.activations_in_float32``."""
        return gated_mlp_forward(self, hidden_states, activations_in_float32=bool(self.config.activations_in_float32))


class Gemma4TextMLPStack(GatedMoEExperts):
    """Gemma4 MoE expert MLP stack."""

    def __init__(
        self,
        config: Gemma4TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 expert bank."""
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            intermediate_size=config.moe_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            act_fn=ACT2FN[config.hidden_activation],
            rngs=rngs,
        )

    def forward(self, hidden_states: Array, group_sizes: Array, sorted_experts: Array | None = None) -> Array:
        """Run grouped gated experts honoring ``config.activations_in_float32``."""
        return moe_gated_expert_forward(
            self,
            hidden_states,
            group_sizes,
            sorted_experts,
            activations_in_float32=bool(self.config.activations_in_float32),
        )


class Gemma4TextRouter(BaseMoeModule):
    """Gemma4 MoE router with pre-routing RMSNorm, per-dim scale, and per-expert scale."""

    def __init__(
        self,
        config: Gemma4TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 MoE router."""
        super().__init__(
            config=config,
            n_routed_experts=config.num_experts,
            num_experts_per_tok=config.top_k_experts,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=MoeRoutingStrategy.TOP_K,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.norm = Gemma4RMSNorm(config=config, param_dtype=param_dtype, dim=config.hidden_size, with_scale=False)
        self.scale = ArrayParam.bound(shape=(config.hidden_size,), dtype=param_dtype, init_method="ones", key=None)
        self.router_scalar_root_size = config.hidden_size**-0.5
        self.per_expert_scale = ArrayParam.bound(
            shape=(config.num_experts,), dtype=param_dtype, init_method="ones", key=None
        )
        self.proj = ColumnParallelLinear(
            config.hidden_size,
            config.num_experts,
            use_bias=False,
            dtype=jnp.float32 if config.float32_gate_logits else dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            sharding_layout=TensorLayout((common_types.FSDP, common_types.EMPTY)),
        )

    @staticmethod
    def preserve_router_scores(router_scores: Array) -> Array:
        """Pass raw router logits through unchanged for custom top-k selection."""
        return router_scores

    def reform_router_probs(self, hidden_states: Array) -> Array:
        """Apply Gemma4 pre-routing RMSNorm and per-dimension scaling."""
        hidden_states = self.norm(hidden_states)
        if self.config.float32_gate_logits:
            hidden_states = hidden_states.astype(jnp.float32)
        dt = hidden_states.dtype
        return hidden_states * self.scale.value.astype(dt) * jnp.asarray(self.router_scalar_root_size, dtype=dt)

    @staticmethod
    def _select_experts_from_logits(
        router_logits: Array, _pre_bias_logits: Array | None, num_experts_per_tok: int
    ) -> tuple[Array, Array]:
        probs = jax.nn.softmax(router_logits.astype(jnp.float32), axis=-1)
        weights, indices = jax.lax.top_k(probs, num_experts_per_tok)
        if num_experts_per_tok > 1:
            weights = weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), jnp.finfo(weights.dtype).eps)
        return weights, indices

    def forward(
        self,
        router_hidden_states: Array,
        expert_hidden_states: Array,
        expert_layer: Gemma4TextMLPStack,
    ) -> tuple[Array, Array]:
        """Route tokens to experts and return ``(aggregated_output, router_logits)``."""
        hooks = self.moe_hooks.replace(
            before_gate=self.reform_router_probs,
            normalize_gate_logits=self.preserve_router_scores,
            select_hook=self._select_experts_from_logits,
        )
        out, router_logits = self.moe_call(
            hidden_state=expert_hidden_states,
            gate_hidden_state=router_hidden_states,
            gate_layer=self.proj,
            expert_layer=expert_layer,
            gate_up_kernel=expert_layer.gate_up_proj.kernel_view(),
            wd_kernel=expert_layer.down_proj.kernel_view(),
            hooks=hooks,
            act_fn=expert_layer.act_fn,
            per_expert_scale=self.per_expert_scale.value,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class Gemma4DecoderLayer(spx.Module):
    """Gemma4 text decoder layer with sandwich norms, optional parallel MoE, PLE gate, and ``layer_scalar``."""

    def __init__(
        self,
        config: Gemma4TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 decoder layer."""
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.self_attn = Gemma4Attention(
            config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.mlp = Gemma4MLP(
            config=config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.input_layernorm = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.post_attention_layernorm = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.pre_feedforward_layernorm = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.post_feedforward_layernorm = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.layer_scalar = ArrayParam.bound(shape=(1,), dtype=param_dtype, init_method="ones", key=None)

        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            self.per_layer_input_gate = ParallelLinear(
                config.hidden_size,
                self.hidden_size_per_layer_input,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.per_layer_projection = ParallelLinear(
                self.hidden_size_per_layer_input,
                config.hidden_size,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.post_per_layer_input_norm = Gemma4RMSNorm(config, param_dtype=param_dtype)
            self.per_layer_act = ACT2FN[config.hidden_activation]

        self.enable_moe_block = config.enable_moe_block
        if self.enable_moe_block:
            self.router = Gemma4TextRouter(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
            self.experts = Gemma4TextMLPStack(
                config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
            self.post_feedforward_layernorm_1 = Gemma4RMSNorm(config, param_dtype=param_dtype)
            self.post_feedforward_layernorm_2 = Gemma4RMSNorm(config, param_dtype=param_dtype)
            self.pre_feedforward_layernorm_2 = Gemma4RMSNorm(config, param_dtype=param_dtype)
        self.is_sliding = self.self_attn.is_sliding

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Array | None = None,
        default_frequencies: Array | None = None,
        per_layer_input: Array | None = None,
        shared_key_value: tuple[Array, Array] | None = None,
        shared_attention_context: tuple | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run one Gemma4 decoder layer."""
        pm = self.config.runtime_sharding_resolver
        frequencies = default_frequencies if self.is_sliding else frequencies
        residual = hidden_states
        normed = apply_logical_sharding(
            self.input_layernorm(hidden_states), dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        attn_res = self.self_attn(
            normed,
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            shared_key_value=shared_key_value,
            shared_attention_context=shared_attention_context,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        attn_outputs, captured_kv = attn_res if return_shared_kv else (attn_res, None)
        hidden_states = apply_logical_sharding(
            checkpoint_name(residual + self.post_attention_layernorm(attn_outputs.attention_output), "residual"),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=pm,
        )

        residual = hidden_states
        mlp_in = self.pre_feedforward_layernorm(hidden_states)
        ffn_out = (
            blockwise_ffn(self.mlp, mlp_in, self.config.scan_mlp_chunk_size)
            if self.config.use_scan_mlp
            else self.mlp(mlp_in)
        )
        if self.enable_moe_block:
            h1 = self.post_feedforward_layernorm_1(ffn_out)
            h2, _ = self.router(residual, self.pre_feedforward_layernorm_2(residual), self.experts)
            ffn_out = h1 + self.post_feedforward_layernorm_2(h2)
        hidden_states = checkpoint_name(residual + self.post_feedforward_layernorm(ffn_out), "residual")

        if self.hidden_size_per_layer_input and per_layer_input is not None:
            gated = self.per_layer_act(self.per_layer_input_gate(hidden_states)) * per_layer_input
            hidden_states = hidden_states + self.post_per_layer_input_norm(self.per_layer_projection(gated))

        hidden_states = apply_logical_sharding(
            checkpoint_name(hidden_states * self.layer_scalar.value, "layer_output"),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=pm,
        )
        decoder_out = DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


@register_module(TaskType.BASE_MODULE, config=Gemma4TextConfig, model_type="gemma4_text")
class Gemma4TextModel(EasyDeLBaseModule):
    """Gemma4 text decoder with sliding/global attention, per-layer embeddings, KV sharing, and MoE."""

    def __init__(
        self,
        config: Gemma4TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 text decoder."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.hidden_size = config.hidden_size
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embed_tokens = Embed(
                config.vocab_size,
                self.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
                dtype=dtype,
                param_dtype=param_dtype,
                sharding_layout=resolve_tied_embedding_sharding_layout(config),
                rngs=rngs,
            )
        remat_layer_block = auto_remat(
            Gemma4DecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for i in range(config.num_hidden_layers):
            with self.assign_layer_stage(i, total_layers=config.num_hidden_layers):
                self.layers.append(
                    remat_layer_block(
                        config, layer_idx=i, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
                    )
                )
        if self.config.is_looped and self.config.get_kv_shared_layer_mapping():
            raise ValueError("Looped execution cannot be combined with num_kv_shared_layers > 0.")
        self._init_loop_modules(rngs=rngs)
        with self.assign_layer_stage(max(0, config.num_hidden_layers - 1), total_layers=config.num_hidden_layers):
            self.norm = Gemma4RMSNorm(config, param_dtype=param_dtype)

        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
                self.embed_tokens_per_layer = Embed(
                    config.vocab_size_per_layer_input,
                    config.num_hidden_layers * config.hidden_size_per_layer_input,
                    embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                self.per_layer_model_projection = ParallelLinear(
                    config.hidden_size,
                    config.num_hidden_layers * config.hidden_size_per_layer_input,
                    use_bias=False,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                self.per_layer_projection_norm = Gemma4RMSNorm(
                    config, param_dtype=param_dtype, dim=config.hidden_size_per_layer_input
                )
            self.per_layer_input_scale = 2.0**-0.5
            self.per_layer_model_projection_scale = config.hidden_size**-0.5

    def get_per_layer_inputs(self, input_ids: Array) -> Array:
        """Look up scaled per-layer embeddings ``(B, S, num_layers, hidden_size_per_layer_input)``."""
        embs = self.embed_tokens_per_layer(input_ids.astype("i4")) * (self.hidden_size_per_layer_input**0.5)
        return embs.reshape(*input_ids.shape, self.config.num_hidden_layers, self.hidden_size_per_layer_input)

    def project_per_layer_inputs(self, inputs_embeds: Array, per_layer_inputs: Array | None = None) -> Array:
        """Project main embeddings into per-layer space and optionally combine with per-layer token embeddings."""
        proj = self.per_layer_model_projection(inputs_embeds) * self.per_layer_model_projection_scale
        proj = self.per_layer_projection_norm(
            proj.reshape(*inputs_embeds.shape[:-1], self.config.num_hidden_layers, self.hidden_size_per_layer_input)
        )
        return proj if per_layer_inputs is None else (proj + per_layer_inputs) * self.per_layer_input_scale

    @cached_property
    def default_frequencies(self):
        """Precomputed RoPE frequencies for sliding-window layers."""
        from easydel.infra.utils import ModuleCaches
        from easydel.layers import get_frequencies

        local_params = self.config.rope_parameters.get("sliding_attention", {})
        return ModuleCaches(
            get_frequencies(
                head_size=self.config.head_dim,
                rotary_dim=self.config.head_dim,
                max_position=self.config.granted_freq_max_position_embedding,
                base=local_params.get("rope_theta", 10_000.0),
                rope_scaling=None,
            )
        )

    @cached_property
    def global_frequencies(self):
        """Precomputed proportional/partial RoPE frequencies for full-attention layers."""
        from easydel.infra.utils import ModuleCaches
        from easydel.layers.rotary import partial_rope_frequencies

        global_params = self.config.rope_parameters.get("full_attention", {})
        head_dim = self.config.global_head_dim or self.config.head_dim
        return ModuleCaches(
            partial_rope_frequencies(
                head_dim=head_dim,
                max_position=self.config.granted_freq_max_position_embedding,
                base=global_params.get("rope_theta", 1_000_000.0),
                partial_rotary_factor=global_params.get("partial_rotary_factor", 1.0),
                rope_type=global_params.get("rope_type", "default"),
                factor=global_params.get("factor", 1.0),
            )
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
        per_layer_inputs: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> BaseModelOutput:
        """Run Gemma4 text decoder forward pass."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embed_tokens(input_ids.astype("i4")), "embeddings") * (
                self.config.hidden_size**0.5
            )
        if self.hidden_size_per_layer_input:
            if per_layer_inputs is None and input_ids is not None:
                per_layer_inputs = self.get_per_layer_inputs(input_ids)
            per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

        sequence_length = inputs_embeds.shape[1]
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        mask_info_full = mask_info_sliding = mask_info

        if (
            token_type_ids is not None
            and self.config.use_bidirectional_attention == "vision"
            and not has_concrete_no_tokens(token_type_ids, (1, 2))
        ):
            token_type_ids = jnp.asarray(token_type_ids, dtype=jnp.int32)
            q_seg, _ = mask_info.get_or_compute_segment_ids()
            if q_seg.ndim == 3:
                q_seg = q_seg[:, 0, :]
            is_vision = ((token_type_ids == 1) | (token_type_ids == 2)) & (q_seg >= 0)
            prev_is_vision = jnp.pad(is_vision, ((0, 0), (1, 0)), constant_values=False)[:, :-1]
            prev_seg = jnp.pad(q_seg, ((0, 0), (1, 0)), constant_values=-2)[:, :-1]
            vision_groups = (
                jnp.cumsum((is_vision & (~(prev_is_vision & (q_seg == prev_seg)))).astype(jnp.int32), axis=1) - 1
            )
            grouped_types = jnp.where(is_vision, vision_groups + 1, 0).astype(jnp.int32)
            visibility = mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
            q_len, kv_len = visibility.shape[-2], visibility.shape[-1]
            kv_types = (
                grouped_types
                if kv_len == q_len
                else jnp.pad(grouped_types, ((0, 0), (0, max(kv_len - q_len, 0))), constant_values=0)[:, :kv_len]
            )
            causal_2d = jnp.arange(kv_len, dtype=jnp.int32)[None, :] <= jnp.arange(q_len, dtype=jnp.int32)[:, None]
            vision_2d = (grouped_types[:, :, None] == kv_types[:, None, :]) & (grouped_types[:, :, None] > 0)
            mask_info_full = mask_info.replace(
                attention_mask=visibility & (causal_2d[None, None, :, :] | vision_2d[:, None, :, :]),
                causal_mask_baked_in=True,
                token_type_ids_baked_in=True,
            )
            object.__setattr__(mask_info_full, "_causal_baked", True)
            mask_info_sliding = mask_info_full

        if position_ids is None:
            position_ids = mask_info.q_position_ids
        assert sequence_length <= self.config.max_position_embeddings

        hidden_states = apply_logical_sharding(
            inputs_embeds,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if sequence_length == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(self.config.num_cache_layers)

        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=bool(output_hidden_states),
            output_attentions=bool(output_attentions),
            cache_views=views,
            extra=needs_trace_cache or self.config.is_looped,
        )
        cache_views = views if trace_layers else None

        if self.config.is_looped:
            global_frequencies, default_frequencies = self.global_frequencies, self.default_frequencies
            use_hybrid_kv = getattr(self.config, "loop_kv_cache_mode", "separate") == "hybrid_sliding_window"
            global_head_dim = self.config.global_head_dim or self.config.head_dim
            global_kv_heads = (
                self.config.num_global_key_value_heads
                if (self.config.attention_k_eq_v and self.config.num_global_key_value_heads is not None)
                else self.config.num_key_value_heads
            )
            hybrid_scan_ok = not use_hybrid_kv or (
                global_head_dim == self.config.head_dim and global_kv_heads == self.config.num_key_value_heads
            )

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                return block(
                    hidden_states=h,
                    mask_info=mask_info_sliding if block.is_sliding else mask_info_full,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    frequencies=global_frequencies,
                    default_frequencies=default_frequencies,
                    per_layer_input=per_layer_inputs[:, :, block.layer_idx, :] if per_layer_inputs is not None else None,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                )

            hidden_states, all_hidden_states, all_attentions, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info_full,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=not needs_trace_cache and per_layer_inputs is None and hybrid_scan_ok,
                scan_scope="text",
                output_hidden_states=bool(output_hidden_states),
                output_attentions=bool(output_attentions),
            )
        else:
            shared_kv: dict[int, tuple[Array, Array]] = {}
            shared_attention_contexts: dict[int, tuple] = {}
            donor_cache_views: dict[int, typing.Any] = {}

            def _layer_loop(block, carry):
                hs, ah, aa, idx = carry
                if output_hidden_states:
                    ah += (hs,)
                attn = block.self_attn
                cache_view = self._layer_cache_view_at(None, idx, enabled=True, cache=past_key_values)
                if cache_view is None and attn.is_kv_shared_layer:
                    cache_view = donor_cache_views.get(attn.kv_shared_layer_index)
                with self._layer_stage_context(idx, layers=self.layers):
                    layer_outputs = block(
                        hidden_states=hs,
                        mask_info=(
                            mask_info_sliding if self.config.layer_types[idx] == "sliding_attention" else mask_info_full
                        ),
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=cache_view,
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                        frequencies=self.global_frequencies,
                        default_frequencies=self.default_frequencies,
                        per_layer_input=per_layer_inputs[:, :, idx, :] if per_layer_inputs is not None else None,
                        shared_key_value=shared_kv.get(attn.kv_shared_layer_index) if attn.is_kv_shared_layer else None,
                        shared_attention_context=shared_attention_contexts.get(attn.kv_shared_layer_index),
                    )
                hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
                captured = getattr(attn, "_captured_kv", None)
                if captured is not None and not attn.is_kv_shared_layer:
                    shared_kv[idx] = captured
                    object.__setattr__(attn, "_captured_kv", None)
                    context = getattr(attn, "_captured_attention_context", None)
                    if context is not None:
                        shared_attention_contexts[idx] = context
                        object.__setattr__(attn, "_captured_attention_context", None)
                    self._layer_cache_view_update(donor_cache_views, idx, layer_outputs.cache_view, enabled=True)
                if output_attentions:
                    aa += (layer_outputs.attention_weight,)
                if not attn.is_kv_shared_layer:
                    self._layer_cache_view_update(
                        None, idx, layer_outputs.cache_view, enabled=True, cache=past_key_values
                    )
                return hs, ah, aa, idx + 1

            hidden_states, all_hidden_states, all_attentions, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, all_hidden_states, all_attentions, 0),
                trace=True,
                **self._layer_scan_kwargs("text"),
            )

        hidden_states = checkpoint_name(self.norm(hidden_states), "model_output")
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
        )

    def get_encoder(self):
        """Raise ``NotImplementedError`` since this is a decoder-only model."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return ``self`` as the decoder."""
        return self

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since the base model has no LM head."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the token embedding layer."""
        return self.embed_tokens


def _project_tied_text_embedding(embedding, hidden_states, precision):
    """Preserve embedding dtype promotion while honoring the owning head's matmul precision."""
    query, weight = embedding.promote_dtype((hidden_states, embedding.weight.value), dtype=embedding.dtype)
    return jnp.dot(query, weight.T, precision=precision)


class _Gemma4TextLMHeadProjection(spx.Module):
    """Exportable projection preserving Gemma4 tied-embedding precision and ordered soft-capping."""

    def __init__(self, projection, *, tied, precision, postprocess):
        """Capture projection module, tied flag, precision, and logit postprocess."""
        self.projection = projection
        self.tied = tied
        self.precision = precision
        self.postprocess = postprocess

    def forward(self, hidden_states):
        """Project hidden rows and apply optional soft-cap/postprocess."""
        logits = (
            _project_tied_text_embedding(self.projection, hidden_states, self.precision)
            if self.tied
            else self.projection.native_forward(hidden_states)
        )
        return logits if self.postprocess is None else self.postprocess(logits)


class _Gemma4TiedHeadMixin:
    """Shared tied-embedding precision, soft-capping, and split-serving head export for Gemma4."""

    def _uses_tied_text_embeddings(self) -> bool:
        return bool(getattr(self.config, "tie_word_embeddings", False))

    def _make_tied_lm_head_fn(self):
        """Capture native embedding attend with this head's explicit matmul precision."""
        embedding = self.get_embedding()
        precision = self.precision
        return lambda hidden_states: _project_tied_text_embedding(embedding, hidden_states, precision)

    def apply_lm_head(self, hidden_states: Array) -> Array:
        """Project hidden states to vocabulary logits with Gemma4 soft-capping."""
        lm_logits = (
            self._make_tied_lm_head_fn()(hidden_states)
            if self._uses_tied_text_embeddings()
            else super().apply_lm_head(hidden_states)
        )
        return apply_logit_softcapping(lm_logits, resolve_final_logit_softcapping(self.config))

    def get_lm_head_projection(self) -> spx.Module:
        """Export complete head projection for split serving."""
        tied = self._uses_tied_text_embeddings()
        return _Gemma4TextLMHeadProjection(
            self.get_embedding() if tied else self.get_lm_head(),
            tied=tied,
            precision=self.precision,
            postprocess=self.get_lm_logit_postprocess(),
        )

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Return trace-safe projection preserving tied embedding precision and postprocessing."""
        base_fn = (
            self._make_tied_lm_head_fn()
            if self._uses_tied_text_embeddings()
            else EasyDeLBaseModule.make_lm_head_fn(self, vocab_shard_stage=vocab_shard_stage)
        )
        postprocess = self.get_lm_logit_postprocess()
        return base_fn if postprocess is None else (lambda hidden_states: postprocess(base_fn(hidden_states)))


@register_module(TaskType.CAUSAL_LM, config=Gemma4TextConfig, model_type="gemma4_text")
class Gemma4ForCausalLM(_Gemma4TiedHeadMixin, BaseCausalLMModule[Gemma4TextModel, Gemma4TextConfig]):
    """Gemma4 text decoder with tied/untied LM head and optional final logit soft-capping."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gemma4_text"
    _config_class = Gemma4TextConfig

    def __init__(
        self,
        config: Gemma4TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 causal LM."""
        super().__init__(
            config=config,
            base_model_class=Gemma4TextModel,
            base_model_name="model",
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
        per_layer_inputs: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> CausalLMOutput:
        """Run Gemma4 text model and optionally project hidden states to logits."""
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
            per_layer_inputs=per_layer_inputs,
        )
        lm_logits = (
            self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state)) if apply_lm_head else None
        )
        return CausalLMOutput(
            logits=lm_logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )

    def compute_lm_logits(self, hidden_states: Array) -> Array:
        """Project hidden states with soft-capping and logical sharding (without base clipping)."""
        return self._constrain_lm_logits(self.apply_lm_head(hidden_states))

    def get_lm_logit_postprocess(self):
        """Return text-head soft-capping postprocessor."""
        return make_softcap_logit_postprocess(resolve_final_logit_softcapping(self.config))

    def get_encoder(self):
        """Raise ``NotImplementedError`` since this is a decoder-only model."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return the text decoder."""
        return self.model.get_decoder()

    def get_lm_head(self):
        """Return the language modeling head."""
        return self.lm_head

    def get_embedding(self):
        """Return the token embedding layer."""
        return self.model.get_embedding()


class Gemma4MultimodalEmbedder(spx.Module):
    """Scale-free RMSNorm followed by linear projection from vision space to text space."""

    def __init__(
        self,
        multimodal_hidden_size: int,
        text_hidden_size: int,
        rms_norm_eps: float = 1e-6,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize multimodal embedder."""
        self.embedding_pre_projection_norm = Gemma4RMSNorm(
            dim=multimodal_hidden_size, epsilon=rms_norm_eps, param_dtype=param_dtype, with_scale=False
        )
        self.embedding_projection = ParallelLinear(
            multimodal_hidden_size,
            text_hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(0.02),
            rngs=rngs,
        )

    def forward(self, inputs_embeds: Array) -> Array:
        """Normalize and project multimodal features."""
        return self.embedding_projection(self.embedding_pre_projection_norm(inputs_embeds))


@register_module(TaskType.BASE_MODULE, config=Gemma4Config, model_type="gemma4")
class Gemma4Model(EasyDeLBaseModule):
    """Gemma4 multimodal backbone combining optional vision tower, embedder, and text decoder."""

    def __init__(
        self,
        config: Gemma4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 multimodal backbone."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.language_model = Gemma4TextModel(
            config=config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self._missing_vision_backend_model_type: str | None = None
        if config.vision_config is not None and _has_registered_gemma4_vision_backend(config.vision_config):
            self.vision_tower = AutoEasyDeLVisionModel.from_config(
                config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
            self.embed_vision = Gemma4MultimodalEmbedder(
                multimodal_hidden_size=config.vision_config.hidden_size,
                text_hidden_size=config.text_config.hidden_size,
                rms_norm_eps=config.vision_config.rms_norm_eps,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        else:
            if config.vision_config is not None:
                self._missing_vision_backend_model_type = config.vision_config.model_type
            self.vision_tower = None
            self.embed_vision = None

    def _require_vision_tower(self) -> None:
        if self.vision_tower is not None:
            return
        if self.config.vision_config is None:
            raise ValueError("Model was initialized without a vision config.")
        raise NotImplementedError(
            "Gemma4 image inputs require a registered BASE_VISION backend for "
            f"`{self._missing_vision_backend_model_type or self.config.vision_config.model_type}`."
        )

    def compute_embedding(
        self,
        input_ids: Array,
        pixel_values: Array | None = None,
        image_position_ids: Array | None = None,
    ) -> Array:
        """Compute scaled text embeddings and scatter projected vision features at ``image_token_id``."""
        embed_tokens = self.language_model.embed_tokens
        inputs_embeds = embed_tokens(input_ids.astype("i4"))
        embed_scale = jnp.asarray(
            self.config.text_config.hidden_size**0.5,
            dtype=getattr(embed_tokens, "param_dtype", None) or inputs_embeds.dtype,
        )
        inputs_embeds = inputs_embeds * embed_scale.astype(inputs_embeds.dtype)
        if pixel_values is not None:
            self._require_vision_tower()
            vision_outputs = self.vision_tower(pixel_values=pixel_values, pixel_position_ids=image_position_ids)
            image_features = self.embed_vision(vision_outputs.last_hidden_state).astype(inputs_embeds.dtype)
            inputs_embeds = merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=image_features.reshape(-1, image_features.shape[-1]),
                placeholder_token_id=self.config.image_token_id,
            )
        return inputs_embeds

    def _compute_per_layer_inputs(self, input_ids: Array | None) -> Array | None:
        if not self.language_model.hidden_size_per_layer_input or input_ids is None:
            return None
        multimodal_mask = input_ids == self.config.image_token_id
        if self.config.video_token_id is not None:
            multimodal_mask = multimodal_mask | (input_ids == self.config.video_token_id)
        safe_ids = jnp.where(multimodal_mask, self.config.text_config.pad_token_id, input_ids)
        return self.language_model.get_per_layer_inputs(safe_ids)

    def compute_embedding_with_info(
        self,
        input_ids: Array,
        pixel_values: Array | None = None,
        image_position_ids: Array | None = None,
        **_kwargs,
    ) -> tuple[Array, EmbeddingInfo | None]:
        """Compute multimodal embeddings and auxiliary per-layer input metadata."""
        inputs_embeds = self.compute_embedding(input_ids, pixel_values, image_position_ids=image_position_ids)
        per_layer_inputs = self._compute_per_layer_inputs(input_ids)
        return inputs_embeds, (None if per_layer_inputs is None else EmbeddingInfo(per_layer_inputs=per_layer_inputs))

    def forward(
        self,
        input_ids: Array | None = None,
        pixel_values: Array | None = None,
        image_position_ids: Array | None = None,
        attention_mask: Array | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Array | None = None,
        token_type_ids: Array | None = None,
        per_layer_inputs: Array | None = None,
        inputs_embeds: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> BaseModelOutput:
        """Run Gemma4 multimodal backbone."""
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(input_ids, pixel_values, image_position_ids=image_position_ids)
        if per_layer_inputs is None:
            per_layer_inputs = self._compute_per_layer_inputs(input_ids)
        return self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            per_layer_inputs=per_layer_inputs,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
        )

    def get_encoder(self):
        """Raise ``NotImplementedError``."""
        raise NotImplementedError()

    def get_decoder(self):
        """Return the language model decoder."""
        return self.language_model

    def get_lm_head(self):
        """Raise ``NotImplementedError``."""
        raise NotImplementedError()

    def get_embedding(self):
        """Return the language model token embedding layer."""
        return self.language_model.get_embedding()


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Gemma4Config, model_type="gemma4")
class Gemma4ForConditionalGeneration(_Gemma4TiedHeadMixin, BaseVisionLanguageModule[Gemma4Model, Gemma4Config]):
    """Gemma4 vision-language model with LM head and soft-capping."""

    _supports_video = False
    _uses_mrope = False
    _vision_tower_name = "vision_tower"
    _projector_name = "embed_vision"
    _language_model_name = "language_model"
    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: Gemma4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma4 multimodal conditional generation model."""
        super().__init__(
            config=config,
            base_model_class=Gemma4Model,
            base_model_name="model",
            tie_word_embeddings=getattr(config.text_config, "tie_word_embeddings", False),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def _uses_tied_text_embeddings(self) -> bool:
        return bool(getattr(self.config.text_config, "tie_word_embeddings", False))

    def get_image_features(self, pixel_values: Array, image_position_ids: Array | None = None) -> Array:
        """Extract and project vision features into text embedding space."""
        self.base_model._require_vision_tower()
        vision_outputs = self.base_model.vision_tower(pixel_values=pixel_values, pixel_position_ids=image_position_ids)
        return typing.cast(Array, self.base_model.embed_vision(vision_outputs.last_hidden_state))

    def compute_embedding(
        self,
        input_ids: Array,
        pixel_values: Array | None = None,
        image_position_ids: Array | None = None,
    ) -> Array:
        """Compute merged text+vision embeddings via the base model."""
        return self.base_model.compute_embedding(input_ids, pixel_values, image_position_ids=image_position_ids)

    def compute_embedding_with_info(
        self,
        input_ids: Array,
        pixel_values: Array | None = None,
        image_position_ids: Array | None = None,
        **kwargs,
    ) -> tuple[Array, EmbeddingInfo | None]:
        """Compute multimodal embeddings and auxiliary per-layer input metadata."""
        return self.base_model.compute_embedding_with_info(
            input_ids=input_ids, pixel_values=pixel_values, image_position_ids=image_position_ids, **kwargs
        )

    def get_lm_logit_postprocess(self):
        """Return VLM soft-capping followed by base clipping postprocessor."""
        return make_softcap_logit_postprocess(
            resolve_final_logit_softcapping(self.config),
            clip_fn=self.get_base_lm_logit_postprocess(),
            softcap_first=True,
        )

    def forward(
        self,
        input_ids: Array | None = None,
        pixel_values: Array | None = None,
        image_position_ids: Array | None = None,
        attention_mask: Array | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Array | None = None,
        token_type_ids: Array | None = None,
        per_layer_inputs: Array | None = None,
        inputs_embeds: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> VLMCausalLMOutput:
        """Run Gemma4 VLM backbone and optionally project final hidden states to logits."""
        outputs = self.base_model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_position_ids=image_position_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            per_layer_inputs=per_layer_inputs,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
        )
        lm_logits = (
            self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state)) if apply_lm_head else None
        )
        return VLMCausalLMOutput(
            logits=lm_logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Strip one-shot vision and per-layer prompt inputs after the first decode step."""
        model_kwargs = super().update_inputs_for_generation(model_outputs, model_kwargs)
        for key in ("pixel_values", "image_position_ids", "token_type_ids", "per_layer_inputs"):
            model_kwargs.pop(key, None)
        return model_kwargs
