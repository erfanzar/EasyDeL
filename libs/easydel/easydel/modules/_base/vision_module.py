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

"""Shared Vision, ViT, Packed-Vision, DeepStack, and Multimodal VLM base primitives.

Provides composable, checkpoint-path-preserving building blocks imported directly
by Vision, Vision-Language, and Multimodal model families under ``easydel.modules``:

- **ViT / Dual-Encoder**: :class:`ViTAttention`, :class:`ViTEncoderLayer`,
  :class:`BaseViTEncoder`, :class:`TwoLayerProjector`.
- **Packed 2D-RoPE Vision (Qwen-VL / GLM-4V / Qwen3-Omni)**:
  :class:`PackedVisionAttention`, :class:`PackedVisionBlock`,
  :class:`VisionPatchMerger`, :class:`BaseQwen3VisionTransformer`.
- **mRoPE & DeepStack Decoders**: :func:`compute_mrope_position_ids`,
  :class:`QKNormCausalAttention`, :class:`BaseDeepStackDecoderModel`.
- **Composite VLM & Conditional Generation Wrappers**:
  :class:`BaseCompositeVLMModel`, :class:`BaseQwenVLModel`,
  :class:`BaseVLMForConditionalGeneration`, :class:`LegacyVLMOutputMixin`,
  :func:`run_vlm_forward`, :data:`merge_multimodal_embeddings`.
"""

from __future__ import annotations

import inspect
import math
import typing as tp
from collections.abc import Mapping
from functools import cached_property

import jax
import numpy as np
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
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
from easydel.infra.base_module import EasyDeLBaseModule, EasyDeLLayerStackMixin
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutput,
    DecoderLayerOutput,
    EmbeddingInfo,
    EncoderLayerOutput,
    MoeModelOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ACT2FN, auto_remat, blockwise_ffn
from easydel.layers import (
    ColumnParallelLinear,
    Embed,
    RMSNorm,
    RowParallelLinear,
    VisionPatchEmbed,
    dense_qkv_layout,
)
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule, UnifiedAttention
from easydel.layers.attention._unified import (
    cu_seqlens_to_mask_info,
    resolve_dense_encoder_attn_mechanism,
    run_dense_encoder_attention,
)
from easydel.layers.norms import LayerNorm
from easydel.layers.rotary import (
    apply_rope_split_half,
    vision_grid_pos_embed_interpolate,
    vision_grid_rotary_embeddings,
)

from ._base_task_module import ConfigT, ModelT
from .decoder_model import BaseDecoderModel
from .qwen_vl import DeepStackVisualMixin, QwenVLMultimodalMixin
from .vision_language_module import BaseVisionLanguageModule

merge_multimodal_embeddings = BaseVisionLanguageModule.merge_multimodal_embeddings


def _call_with_filtered_kwargs(fn: tp.Callable[..., tp.Any], *args, **kwargs) -> tp.Any:
    """Invoke ``fn(*args, **kwargs)``, dropping kwargs not accepted when ``fn`` lacks ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return fn(*args, **kwargs)
        return fn(*args, **{k: v for k, v in kwargs.items() if k in sig.parameters})
    except (TypeError, ValueError):
        return fn(*args, **kwargs)


def compute_mrope_position_ids(
    input_ids: np.ndarray | Array,
    image_grid_thw: np.ndarray | Array | None = None,
    video_grid_thw: np.ndarray | Array | None = None,
    attention_mask: np.ndarray | Array | None = None,
    spatial_merge_size: int = 1,
    image_token_id: int = -1,
    video_token_id: int = -1,
    vision_start_token_id: int = -1,
    tokens_per_second: float = 1.0,
    second_per_grid_ts: list[float] | None = None,
    context_len: int = 0,
    seq_len: int | None = None,
    *,
    split_video_frames: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Calculate 3D mRoPE ``(position_ids, mrope_position_deltas)`` for Qwen2-VL / Qwen3-VL families.

    Args:
        input_ids: Token IDs of shape ``(batch_size, sequence_length)``.
        image_grid_thw: Per-image ``(T, H, W)`` grid triples.
        video_grid_thw: Per-video ``(T, H, W)`` grid triples.
        attention_mask: Optional attention mask of shape ``(batch_size, sequence_length)``.
        spatial_merge_size: Spatial merge factor for vision patches.
        image_token_id: Placeholder token ID for image tokens.
        video_token_id: Placeholder token ID for video tokens.
        vision_start_token_id: Token ID delimiting the start of each vision span.
        tokens_per_second: Temporal scaling applied to video tokens.
        second_per_grid_ts: Optional per-video seconds per temporal grid step.
        context_len: Existing KV context length offset.
        seq_len: Optional target sequence length slice bound.
        split_video_frames: Split each ``(T, H, W)`` video grid into ``T`` single-frame ``(1, H, W)`` rows.

    Returns:
        Tuple ``(position_ids, mrope_position_deltas)`` with shapes
        ``(3, batch_size, seq_len)`` and ``(batch_size, 1)``.
    """
    if split_video_frames and video_grid_thw is not None:
        video_grid_thw = np.asarray(video_grid_thw).copy()
        video_grid_thw = np.repeat(video_grid_thw, video_grid_thw[:, 0].astype(int), axis=0)
        video_grid_thw[:, 0] = 1

    second_per_grid_ts = second_per_grid_ts or []
    if input_ids.shape[-1] != 1 and attention_mask is not None:
        attention_mask = attention_mask[:, : input_ids.shape[-1]]

    batch_size, seq_length = input_ids.shape[:2]
    position_ids = np.zeros((3, batch_size, seq_length), dtype=np.int32)
    mrope_position_deltas: list[int] | Array = []
    image_index, video_index = 0, 0

    if image_grid_thw is not None or video_grid_thw is not None:
        for i in range(batch_size):
            valid_mask = attention_mask[i] == 1 if attention_mask is not None else np.ones(seq_length, dtype=bool)
            input_tokens = input_ids[i][valid_mask].tolist()
            tok_arr = np.array(input_tokens)
            vision_tokens = tok_arr[np.where(tok_arr == vision_start_token_id)[0] + 1]
            remain_images = int(np.sum(vision_tokens == image_token_id))
            remain_videos = int(np.sum(vision_tokens == video_token_id))

            llm_pos_ids_list: list[np.ndarray] = []
            st = 0
            sentinel = len(input_tokens) + 1

            for _ in range(remain_images + remain_videos):
                try:
                    ed_image = input_tokens.index(image_token_id, st) if remain_images > 0 else sentinel
                except ValueError:
                    ed_image = sentinel
                try:
                    ed_video = input_tokens.index(video_token_id, st) if remain_videos > 0 else sentinel
                except ValueError:
                    ed_video = sentinel

                if ed_image < ed_video:
                    assert image_grid_thw is not None
                    t, h, w = image_grid_thw[image_index]
                    video_second_per_grid_t = 0.0
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    assert video_grid_thw is not None
                    t, h, w = video_grid_thw[video_index]
                    video_second_per_grid_t = second_per_grid_ts[video_index] if second_per_grid_ts else 1.0
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video

                grid_t, grid_h, grid_w = int(t), int(h) // spatial_merge_size, int(w) // spatial_merge_size
                text_len = ed - st
                st_idx = llm_pos_ids_list[-1].max().item() + 1 if llm_pos_ids_list else 0
                llm_pos_ids_list.append(
                    np.broadcast_to(np.arange(text_len, dtype=np.int32).reshape(1, -1), (3, text_len)) + st_idx
                )

                t_index = (
                    (
                        np.broadcast_to(np.arange(grid_t, dtype=np.int32).reshape(-1, 1), (grid_t, grid_h * grid_w))
                        * video_second_per_grid_t
                        * tokens_per_second
                    )
                    .astype(np.int32)
                    .flatten()
                )
                h_index = np.broadcast_to(
                    np.arange(grid_h, dtype=np.int32).reshape(1, -1, 1), (grid_t, grid_h, grid_w)
                ).flatten()
                w_index = np.broadcast_to(
                    np.arange(grid_w, dtype=np.int32).reshape(1, 1, -1), (grid_t, grid_h, grid_w)
                ).flatten()

                llm_pos_ids_list.append(np.stack([t_index, h_index, w_index], axis=0) + text_len + st_idx)
                st = ed + grid_t * grid_h * grid_w

            if st < len(input_tokens):
                st_idx = llm_pos_ids_list[-1].max().item() + 1 if llm_pos_ids_list else 0
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(
                    np.broadcast_to(np.arange(text_len, dtype=np.int32).reshape(1, -1), (3, text_len)) + st_idx
                )

            llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
            target_seq_len = seq_len if seq_len is not None else llm_positions.shape[-1]
            llm_positions = llm_positions[:, context_len:target_seq_len]
            position_ids[:, i, valid_mask] = llm_positions
            mrope_position_deltas.append(int(llm_positions.max() + 1 - len(input_tokens)))
    elif attention_mask is not None:
        position_ids = jnp.where(attention_mask == 0, 1, jnp.cumsum(attention_mask, axis=-1) - 1)
        position_ids = jnp.expand_dims(position_ids, axis=0).repeat(3, axis=0)
        mrope_position_deltas = (
            jnp.max(position_ids, axis=(0, 2), keepdims=True) + 1 - attention_mask.shape[-1]
        ).reshape(-1)
    else:
        position_ids = jnp.arange(seq_length).reshape(1, 1, -1).repeat(3, axis=0).repeat(batch_size, axis=1)
        mrope_position_deltas = jnp.zeros((batch_size,), dtype=input_ids.dtype)

    return jnp.asarray(position_ids), jnp.asarray(mrope_position_deltas).reshape(-1, 1)


class LegacyVLMOutputMixin:
    """Preserve legacy positional ordering and pickle round-trip on :class:`VLMCausalLMOutput` subclasses."""

    _legacy_field_order: tuple[str, ...] = ()

    def __reduce__(self):
        """Restore fields via pickle state rather than inherited dataclass positional order."""
        constructor, _args, *state = super().__reduce__()  # type: ignore[misc]
        return constructor, (), *state

    def __post_init__(self):
        """Place legacy mapping/tuple fields ahead of newly inherited VLM fields."""
        super().__post_init__()  # type: ignore[misc]
        self._restore_legacy_order()

    def _sync_output_field(self, name, value):
        """Preserve legacy field ordering across mutation and pickle/deepcopy reconstruction."""
        super()._sync_output_field(name, value)  # type: ignore[misc]
        self._restore_legacy_order()

    def _restore_legacy_order(self):
        """Move historical fields to the front of the ordered mapping."""
        for name in reversed(self._legacy_field_order):
            if name in self:  # type: ignore[operator]
                self.move_to_end(name, last=False)  # type: ignore[attr-defined]


class TwoLayerProjector(spx.Module):
    """Generic two-layer multimodal projection MLP (``linear_2(act(linear_1(x)))``)."""

    _linear1_attr: str = "linear_1"
    _linear2_attr: str = "linear_2"
    _act_attr: str = "act"
    _linear_class: type = RowParallelLinear
    _kernel_init_std: float = 0.02
    _checkpoint_names: tuple[str | None, str | None] = ("projector_linear1", "projector_linear2")

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        use_bias: bool = True,
        act_fn: tp.Callable[[Array], Array] | str = "gelu",
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        rngs: spx.Rngs,
        linear1_class: type | None = None,
        linear2_class: type | None = None,
    ):
        """Initialize the two-layer vision-to-text projector under configured attribute names."""
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs

        l1_cls = linear1_class or self._linear_class
        l2_cls = linear2_class or self._linear_class
        common = {
            "use_bias": use_bias,
            "kernel_init": jax.nn.initializers.normal(self._kernel_init_std),
            "param_dtype": param_dtype,
            "dtype": dtype,
            "precision": precision,
            "rngs": rngs,
        }
        setattr(self, self._linear1_attr, l1_cls(in_features, hidden_features, **common))
        setattr(self, self._act_attr, ACT2FN[act_fn] if isinstance(act_fn, str) else act_fn)
        setattr(self, self._linear2_attr, l2_cls(hidden_features, out_features, **common))

    def forward(self, image_features: Array) -> Array:
        """Project vision features through linear-1, activation, and linear-2."""
        ckpt1, ckpt2 = self._checkpoint_names
        hidden_states = getattr(self, self._linear1_attr)(image_features)
        if ckpt1:
            hidden_states = checkpoint_name(hidden_states, name=ckpt1)
        hidden_states = getattr(self, self._linear2_attr)(getattr(self, self._act_attr)(hidden_states))
        return checkpoint_name(hidden_states, name=ckpt2) if ckpt2 else hidden_states


class ViTAttention(AttentionModule):
    """Dense multi-head self-attention for ViT and dual-encoder (CLIP/SigLIP) transformers."""

    _qkv_proj_attr: str = "qkv_proj"
    _out_proj_attr: str = "out_proj"
    _out_proj_class: type = ColumnParallelLinear
    _kernel_init_std: float = 0.01
    _pass_precision: bool = False
    _default_causal: bool = False

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        causal: bool | None = None,
    ):
        """Initialize fused-QKV encoder self-attention and cache-free dense attention performer."""
        super().__init__(config=config)
        self.dtype, self.param_dtype, self.precision, self.rngs = dtype, param_dtype, precision, rngs
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`: {self.num_heads})."
            )

        self.dropout = getattr(config, "attention_dropout", 0.0)
        kernel_init = jax.nn.initializers.normal(self._kernel_init_std)
        qkv_layout = dense_qkv_layout(self.embed_dim, self.embed_dim)
        common = {
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
            "kernel_init": kernel_init,
        }
        setattr(
            self,
            self._qkv_proj_attr,
            ColumnParallelLinear(self.embed_dim, qkv_layout.segment_sizes, layout=qkv_layout, **common),
        )
        setattr(self, self._out_proj_attr, self._out_proj_class(self.embed_dim, self.embed_dim, **common))

        self.causal = self._resolve_causal(config) if causal is None else causal
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=self.dropout,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,
        )

    def _resolve_causal(self, config: tp.Any) -> bool:
        """Return whether this attention instance applies causal masking."""
        del config
        return self._default_causal

    @property
    def reform_param(self):
        """Return HF split/fuse checkpoint rules for the fused QKV projection."""
        return getattr(self, self._qkv_proj_attr).build_reform_param(self._qkv_proj_attr, config=self.config)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
    ) -> AttentionLayerOutput:
        """Run multi-head self-attention and return :class:`AttentionLayerOutput`."""
        qkv_proj = getattr(self, self._qkv_proj_attr)
        out_proj = getattr(self, self._out_proj_attr)
        query, key, value = qkv_proj.split(checkpoint_name(qkv_proj(hidden_states), name="attn_qkv"), config=self.config)

        attn_kwargs: dict[str, tp.Any] = {
            "query_states": self._split_heads(query),
            "key_states": self._split_heads(key),
            "value_states": self._split_heads(value),
            "mask_info": mask_info,
            "causal": self.causal,
            "output_attentions": output_attentions,
        }
        if self._pass_precision:
            attn_kwargs["precision"] = self.precision
        attentions = run_dense_encoder_attention(self.attention_performer, **attn_kwargs)

        attn_output = self.shard_attention_prod(self._merge_heads(attentions.attention_outputs))
        attn_output = self.shard_attention_prod(checkpoint_name(out_proj(attn_output), name="attn_output"))
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=None,
        )


class ViTEncoderLayer(spx.Module):
    """Declarative pre-norm ViT / dual-encoder transformer block."""

    _attn_class: type[spx.Module] | None = None
    _mlp_class: type[spx.Module] | None = None
    _norm_class: type[spx.Module] = LayerNorm
    _attn_attr: str = "self_attn"
    _mlp_attr: str = "mlp"
    _norm1_attr: str = "layer_norm1"
    _norm2_attr: str = "layer_norm2"
    _norm_eps_attr: str = "layer_norm_eps"

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int | None = None,
    ):
        """Initialize pre-norm attention, MLP, and normalization layers under configured attribute names."""
        self.config, self.dtype, self.param_dtype, self.precision, self.rngs = (
            config,
            dtype,
            param_dtype,
            precision,
            rngs,
        )
        if layer_idx is not None:
            self.layer_idx = layer_idx
        assert self._attn_class is not None and self._mlp_class is not None
        sub_kwargs = {"config": config, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
        setattr(self, self._attn_attr, self._attn_class(**sub_kwargs))
        setattr(self, self._norm1_attr, self._build_norm(config, dtype, param_dtype, rngs))
        setattr(self, self._mlp_attr, self._mlp_class(**sub_kwargs))
        setattr(self, self._norm2_attr, self._build_norm(config, dtype, param_dtype, rngs))

    def _build_norm(self, config: tp.Any, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs) -> spx.Module:
        """Construct one normalization layer according to ``_norm_class``."""
        dim = config.hidden_size
        eps = getattr(config, self._norm_eps_attr, 1e-5)
        if self._norm_class is RMSNorm:
            return RMSNorm(dim=dim, eps=eps, dtype=dtype, param_dtype=param_dtype)
        return self._norm_class(dim, epsilon=eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
    ) -> EncoderLayerOutput:
        """Apply pre-norm self-attention and MLP with residual connections."""
        attn_outputs = getattr(self, self._attn_attr)(
            hidden_states=getattr(self, self._norm1_attr)(hidden_states),
            mask_info=mask_info,
            output_attentions=output_attentions,
        )
        hidden_states = checkpoint_name(hidden_states + attn_outputs.attention_output, name="residual")

        mlp = getattr(self, self._mlp_attr)
        mlp_in = getattr(self, self._norm2_attr)(hidden_states)
        mlp_out = (
            blockwise_ffn(mlp, mlp_in, self.config.scan_mlp_chunk_size)
            if getattr(self.config, "use_scan_mlp", False)
            else mlp(mlp_in)
        )
        hidden_states = checkpoint_name(checkpoint_name(hidden_states + mlp_out, name="residual"), name="layer_output")
        return EncoderLayerOutput(hidden_states=hidden_states, attention_weight=attn_outputs.attention_weight)


class BaseViTEncoder(EasyDeLLayerStackMixin, spx.Module):
    """Declarative rematted stack of ViT / encoder layers executed with ``ModuleList.scan``."""

    _layer_class: type[spx.Module] | None = None
    _layers_attr: str = "layers"
    _num_layers_attr: str = "num_hidden_layers"
    _layer_takes_layer_idx: bool = False
    _use_auto_remat: bool = True
    _scan_scope: str | None = None

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the encoder layer stack with stage assignments and optional remat."""
        self.config, self.dtype, self.param_dtype, self.precision, self.rngs = (
            config,
            dtype,
            param_dtype,
            precision,
            rngs,
        )
        assert self._layer_class is not None
        layer_block = (
            auto_remat(
                self._layer_class,
                policy=config.gradient_checkpointing,
                save_names=config.gradient_checkpointing_targets,
                exclude_names=config.gradient_checkpointing_targets,
            )
            if self._use_auto_remat
            else self._layer_class
        )
        total_layers = int(getattr(config, self._num_layers_attr))
        layers = nn.ModuleList([])
        for idx in range(total_layers):
            with self.assign_layer_stage(idx, total_layers=total_layers):
                kwargs: dict[str, tp.Any] = {
                    "config": config,
                    "dtype": dtype,
                    "param_dtype": param_dtype,
                    "precision": precision,
                    "rngs": rngs,
                }
                if self._layer_takes_layer_idx:
                    kwargs["layer_idx"] = idx
                layers.append(layer_block(**kwargs))
        setattr(self, self._layers_attr, layers)

    def forward(
        self,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        **extra_layer_kwargs,
    ) -> BaseModelOutput:
        """Run all encoder layers via ``ModuleList.scan`` and return :class:`BaseModelOutput`."""
        layers = getattr(self, self._layers_attr)

        def _layer_loop(layer, carry):
            hs, ah, aa, idx = carry
            if output_hidden_states:
                ah = (*ah, hs)
            with self._layer_stage_context(idx, layers=layers):
                out = layer(
                    hidden_states=hs, mask_info=mask_info, output_attentions=output_attentions, **extra_layer_kwargs
                )
            layer_hs, layer_attn = out if isinstance(out, tuple) else (out.hidden_states, out.attention_weight)
            hs = self._mark_layer_stage_boundary(layer_hs, idx, layers=layers)
            if output_attentions:
                aa = (*aa, layer_attn)
            return hs, ah, aa, idx + 1

        scan_kwargs = self._layer_scan_kwargs(self._scan_scope) if self._scan_scope else self._layer_scan_kwargs()
        hidden_states, all_hidden_states, all_attentions, _ = layers.scan(
            _layer_loop,
            (inputs_embeds, () if output_hidden_states else None, () if output_attentions else None, 0),
            trace=(
                output_hidden_states
                or output_attentions
                or not getattr(self.config, "scan_layers", False)
                or self._pipeline_stage_count() > 1
            ),
            **scan_kwargs,
        )
        if output_hidden_states:
            all_hidden_states = (*all_hidden_states, hidden_states)
        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=all_hidden_states, attentions=all_attentions
        )


class PackedVisionAttention(UnifiedAttention):
    """Packed-sequence 2D-RoPE bidirectional vision self-attention (Qwen-VL / GLM-4V / Qwen3-Omni)."""

    _qkv_bias: bool = True
    _qkv_bias_config_attr: str | None = None
    _proj_bias: bool = True
    _rope_compute_dtype: tp.Any = jnp.float32
    _checkpoint_proj: bool = True
    _pass_compute_dtype_and_precision: bool = False
    _attention_attr: str = "attention_performer"

    def __init__(
        self,
        config: tp.Any,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        dim: int | None = None,
        num_heads: int | None = None,
    ):
        """Initialize packed vision attention with ``qkv`` and ``proj`` projections."""
        self.hidden_size = dim if dim is not None else config.hidden_size
        self.embed_dim = self.hidden_size
        self.num_heads = num_heads if num_heads is not None else config.num_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.layer_idx = layer_idx
        if hasattr(config, "num_attention_heads"):
            super().__init__(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
                attention_type="standard",
                causal=False,
                use_gqa=False,
            )
        else:
            self.config, self.dtype, self.param_dtype, self.precision = config, dtype, param_dtype, precision
            self.define_network(config, dtype, param_dtype, precision, rngs)

    def define_network(
        self,
        config: tp.Any,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        """Create fused ``qkv``, output ``proj``, and cache-free dense encoder attention."""
        qkv_bias = (
            bool(getattr(config, self._qkv_bias_config_attr, self._qkv_bias))
            if self._qkv_bias_config_attr
            else self._qkv_bias
        )
        common = {"dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
        self.qkv = ColumnParallelLinear(self.hidden_size, self.hidden_size * 3, use_bias=qkv_bias, **common)
        self.proj = RowParallelLinear(self.hidden_size, self.hidden_size, use_bias=self._proj_bias, **common)
        performer = self._create_attention_performer(config, rngs)
        setattr(self, self._attention_attr, performer)
        if self._attention_attr != "attention_performer":
            self.attention_performer = performer

    def _create_attention_performer(self, config: tp.Any, rngs: spx.Rngs) -> FlexibleAttentionModule:
        """Create a cache-free :class:`FlexibleAttentionModule` honoring ``config.attn_mechanism``."""
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,
        )

    def _run_packed_attention(
        self,
        hidden_states: Array,
        cu_seqlens: Array,
        *,
        rotary_pos_emb: Array | None = None,
        position_embeddings: tuple[Array, Array] | None = None,
    ) -> Array:
        """Execute packed 2D-RoPE self-attention on ``[seq_len, hidden_size]``."""
        seq_length = hidden_states.shape[0]
        q, k, v = (
            x.squeeze(0)
            for x in jnp.split(
                self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3), 3, 0
            )
        )
        cos, sin = (
            position_embeddings
            if position_embeddings is not None
            else (jnp.cos(rotary_pos_emb), jnp.sin(rotary_pos_emb))
        )
        rope_kwargs: dict[str, tp.Any] = {"compute_dtype": None} if self._rope_compute_dtype is None else {}
        q = apply_rope_split_half(q, cos, sin, **rope_kwargs)
        k = apply_rope_split_half(k, cos, sin, **rope_kwargs)

        attn_kwargs: dict[str, tp.Any] = {
            "query_states": jnp.expand_dims(q, 0),
            "key_states": jnp.expand_dims(k, 0),
            "value_states": jnp.expand_dims(v, 0),
            "mask_info": cu_seqlens_to_mask_info(cu_seqlens, seq_length),
            "causal": False,
        }
        if self._pass_compute_dtype_and_precision:
            attn_kwargs["compute_dtype"] = q.dtype
            attn_kwargs["precision"] = self.precision

        attn_output = run_dense_encoder_attention(getattr(self, self._attention_attr), **attn_kwargs).attention_outputs
        attn_output = self.shard_attention_prod(attn_output.squeeze(0).reshape(seq_length, -1))
        proj_out = self.proj(attn_output)
        if self._checkpoint_proj:
            proj_out = checkpoint_name(proj_out, "vision_attn_output")
        return self.shard_attention_prod(proj_out)

    def forward(
        self,
        hidden_states: Array,
        cu_seqlens: Array,
        rotary_pos_emb: Array | None = None,
        position_embeddings: tuple[Array, Array] | None = None,
    ) -> Array:
        """Apply packed self-attention with 2D rotary embeddings."""
        return self._run_packed_attention(
            hidden_states, cu_seqlens, rotary_pos_emb=rotary_pos_emb, position_embeddings=position_embeddings
        )


class PackedVisionBlock(spx.Module):
    """Pre-norm transformer block for packed-sequence 2D-RoPE vision encoders."""

    _attn_class: type[spx.Module] | None = None
    _mlp_class: type[spx.Module] | None = None
    _norm_class: type[spx.Module] = LayerNorm
    _norm_eps: float = 1e-6
    _norm_eps_attr: str | None = None
    _hidden_size_attr: str = "hidden_size"
    _mlp_takes_layer_idx: bool = False

    def __init__(
        self,
        config: tp.Any,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize ``norm1``, ``norm2``, ``attn``, and ``mlp``."""
        super().__init__()
        self.layer_idx = layer_idx
        dim = getattr(config, self._hidden_size_attr)
        eps = getattr(config, self._norm_eps_attr, self._norm_eps) if self._norm_eps_attr else self._norm_eps
        self.norm1 = self._build_norm(dim, eps, dtype, param_dtype, rngs)
        self.norm2 = self._build_norm(dim, eps, dtype, param_dtype, rngs)
        assert self._attn_class is not None and self._mlp_class is not None
        sub = {"config": config, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
        self.attn = self._attn_class(layer_idx=layer_idx, **sub)
        self.mlp = self._mlp_class(layer_idx=layer_idx, **sub) if self._mlp_takes_layer_idx else self._mlp_class(**sub)

    def _build_norm(self, dim: int, eps: float, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs) -> spx.Module:
        if self._norm_class is RMSNorm:
            return RMSNorm(dim, eps=eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        return self._norm_class(dim, epsilon=eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def forward(self, hidden_states: Array, cu_seqlens: Array, rotary_pos_emb: Array | None = None) -> Array:
        """Apply pre-norm packed attention and MLP residuals."""
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class VisionPatchMerger(spx.Module):
    """Spatial patch merger (norm -> linear1 -> exact GELU -> linear2) with configurable attribute names."""

    _norm_attr: str = "norm"
    _fc1_attr: str = "linear_fc1"
    _fc2_attr: str = "linear_fc2"

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        use_postshuffle_norm: bool = False,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the spatial patch merger under configured norm/linear attribute names."""
        super().__init__()
        self.dtype = dtype
        self.spatial_merge_size = config.spatial_merge_size
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm

        norm_dim = self.hidden_size if use_postshuffle_norm else config.hidden_size
        setattr(
            self, self._norm_attr, LayerNorm(norm_dim, epsilon=1e-6, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        )
        lin = {"use_bias": True, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
        setattr(self, self._fc1_attr, ColumnParallelLinear(self.hidden_size, self.hidden_size, **lin))
        setattr(self, self._fc2_attr, RowParallelLinear(self.hidden_size, config.out_hidden_size, **lin))

    def forward(self, x: Array) -> Array:
        """Normalize, merge spatial neighbors, and project to ``out_hidden_size``."""
        x = getattr(self, self._norm_attr)(x.reshape(-1, self.hidden_size) if self.use_postshuffle_norm else x).reshape(
            -1, self.hidden_size
        )
        return getattr(self, self._fc2_attr)(jax.nn.gelu(getattr(self, self._fc1_attr)(x), approximate=False))


class BaseQwen3VisionTransformer(EasyDeLBaseModule):
    """Shared Qwen3-VL / Qwen3-VL-MoE / Qwen3-Omni vision transformer backbone with DeepStack mergers."""

    _block_class: type[spx.Module] | None = None
    _merger_class: type[spx.Module] | None = None
    _patch_embed_class: type[spx.Module] | None = None
    _deepstack_merger_list_attr: str = "deepstack_merger_list"
    _cast_pos_embed_to_hidden_dtype: bool = False

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize patch embed, learned pos embed, vision blocks, merger, and DeepStack mergers."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        sub = {"config": config, "dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
        if self._patch_embed_class is not None:
            self.patch_embed = self._patch_embed_class(**sub)
        else:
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

        with self.assign_layer_stage(layer_idx=0, total_layers=config.depth):
            self.pos_embed = Embed(
                num_embeddings=config.num_position_embeddings,
                features=config.hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

        self._head_dim_ro = (config.hidden_size // config.num_heads) // 2
        self.num_grid_per_side = int(math.sqrt(config.num_position_embeddings))
        self.deepstack_visual_indexes = config.deepstack_visual_indexes

        assert self._block_class is not None and self._merger_class is not None
        self.blocks = nn.ModuleList([])
        for idx in range(config.depth):
            with self.assign_layer_stage(idx, total_layers=config.depth):
                self.blocks.append(self._block_class(layer_idx=idx, **sub))

        self.merger = self._merger_class(**sub)
        setattr(
            self,
            self._deepstack_merger_list_attr,
            nn.ModuleList(
                [self._merger_class(use_postshuffle_norm=True, **sub) for _ in config.deepstack_visual_indexes]
            ),
        )

    def get_dtype(self) -> jnp.dtype:
        """Return parameter dtype for casting incoming pixel tensors."""
        probe = self.blocks[0].mlp.linear_fc2
        weight = getattr(probe, "weight", None)
        if weight is not None:
            return weight.value.dtype
        param_dtype = getattr(probe, "param_dtype", None)
        return jnp.dtype(param_dtype) if param_dtype is not None else self.patch_embed.proj.weight.value.dtype

    def fast_pos_embed_interpolate(self, grid_thw: Array) -> Array:
        """Interpolate learned 2D position embeddings to match ``grid_thw``."""
        return vision_grid_pos_embed_interpolate(
            self.pos_embed, grid_thw, self.num_grid_per_side, self.spatial_merge_size
        )

    def rot_pos_emb(self, grid_thw: Array, max_grid_size: int) -> Array:
        """Compute 2D rotary frequencies for packed vision tokens."""
        rope_params = getattr(self.config, "rope_parameters", None)
        rope_theta = (
            float(rope_params["rope_theta"])
            if isinstance(rope_params, Mapping) and rope_params.get("rope_theta") is not None
            else 10000.0
        )
        return vision_grid_rotary_embeddings(
            grid_thw, max_grid_size, self._head_dim_ro, self.spatial_merge_size, theta=rope_theta
        )

    def forward(self, hidden_states: Array, grid_thw: Array, max_grid_size: int) -> tuple[Array, list[Array]]:
        """Encode vision patches and return ``(merged_features, deepstack_features)``."""
        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        if self._cast_pos_embed_to_hidden_dtype:
            pos_embeds = pos_embeds.astype(hidden_states.dtype)
        hidden_states = hidden_states + pos_embeds
        rotary_pos_emb = self.rot_pos_emb(grid_thw, max_grid_size)
        rotary_pos_emb = jnp.concatenate([rotary_pos_emb, rotary_pos_emb], axis=-1)

        repeated = jnp.repeat(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
        cu_seqlens = jnp.pad(jnp.cumsum(repeated, dtype="i4"), (1, 0), constant_values=0)

        deepstack_indexes = self.config.deepstack_visual_indexes
        deepstack_mergers = getattr(self, self._deepstack_merger_list_attr)
        deepstack_feature_lists: list[Array] = []

        def _layer_loop(block, carry):
            hs, layer_num = carry
            with self._layer_stage_context(layer_num, layers=self.blocks):
                hs = block(hs, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb)
            hs = self._mark_layer_stage_boundary(hs, layer_num, layers=self.blocks)
            if layer_num in deepstack_indexes:
                deepstack_feature_lists.append(deepstack_mergers[deepstack_indexes.index(layer_num)](hs))
            return hs, layer_num + 1

        hidden_states, _ = self.blocks.scan(
            _layer_loop,
            (hidden_states, 0),
            trace=(not self.config.scan_layers or self._pipeline_stage_count() > 1 or bool(deepstack_indexes)),
            **self._layer_scan_kwargs("vision"),
        )
        return tp.cast(Array, self.merger(hidden_states)), deepstack_feature_lists

    def get_encoder(self):
        return self

    def get_decoder(self):
        raise NotImplementedError("Vision model does not have a decoder.")

    def get_lm_head(self):
        raise NotImplementedError("Vision model does not have a language model head.")

    def get_embedding(self):
        return self.patch_embed


class QKNormCausalAttention(UnifiedAttention):
    """Standard Qwen3-style causal attention with per-head Q/K RMSNorm and optional sliding window."""

    _sliding_window_mode: tp.Literal["layer_types", "config", "none"] = "layer_types"

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize QK-norm causal attention."""
        sliding_window = None
        if self._sliding_window_mode == "layer_types":
            layer_types = getattr(config, "layer_types", None)
            if (
                getattr(config, "use_sliding_window", False)
                and layer_types
                and layer_types[layer_idx] == "sliding_attention"
            ):
                sliding_window = config.sliding_window
        elif self._sliding_window_mode == "config":
            sliding_window = getattr(config, "sliding_window", None)
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=sliding_window,
            use_qk_norm=True,
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply per-head Q/K RMSNorm before rotary embeddings."""
        return self.query_normalization(query_states), self.key_normalization(key_states), value_states


class BaseDeepStackDecoderModel(DeepStackVisualMixin, BaseDecoderModel):
    """Decoder backbone extending :class:`BaseDecoderModel` with 3D mRoPE positions and DeepStack visual injection."""

    _broadcast_3d_position_ids: bool = True
    _use_qk_rope_head_dim: bool = True

    @cached_property
    def frequencies(self):
        """Compute cached RoPE frequencies using ``qk_rope_head_dim`` or ``head_dim``."""
        if not self._use_qk_rope_head_dim:
            return super().frequencies
        head_dim = getattr(self.config, "qk_rope_head_dim", None) or self.config.head_dim
        return self.config.get_basic_frequencies(head_size=head_dim, rotary_dim=head_dim, base=self.config.rope_theta)

    def _run_deepstack_decoder(
        self,
        *,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        visual_pos_masks: Bool[Array, "batch seq_len"] | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
        trace: bool = False,
    ) -> BaseModelOutput | MoeModelOutput:
        """Run the decoder stack, optionally broadcasting 3D mRoPE positions and injecting DeepStack residuals."""
        if not deepstack_visual_embeds:
            if position_ids is None and self._broadcast_3d_position_ids:
                if (input_ids is None) ^ (inputs_embeds is not None):
                    raise ValueError("You must specify either input_ids or inputs_embeds, but not both.")
                mask_info = MaskInfo.dynamic_init(
                    mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
                )
                pos_2d = mask_info.q_position_ids
                position_ids = jnp.broadcast_to(pos_2d[None, :, :], (3, *pos_2d.shape[:2]))
            return self._run_decoder(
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
                output_router_logits=output_router_logits,
                trace=trace,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify either input_ids or inputs_embeds, but not both.")
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self._embed_tokens(input_ids)

        seq_len = inputs_embeds.shape[1]
        if self._validate_sequence_length:
            max_pos = getattr(self.config, self._max_position_embeddings_attr, None)
            if max_pos is not None:
                assert seq_len <= max_pos, f"Maximum Position Embedding Reached! (Expected <= {max_pos} got {seq_len})"

        out_attn = (
            bool(getattr(self.config, "output_attentions", False)) if output_attentions is None else output_attentions
        )
        out_hs = (
            bool(getattr(self.config, "output_hidden_states", False))
            if output_hidden_states is None
            else output_hidden_states
        )
        out_router = (
            (
                bool(getattr(self.config, "output_router_logits", False))
                if output_router_logits is None
                else output_router_logits
            )
            if self._output_router_logits_supported
            else False
        )

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            pos_2d = mask_info.q_position_ids
            position_ids = (
                jnp.broadcast_to(pos_2d[None, :, :], (3, inputs_embeds.shape[0], seq_len))
                if self._broadcast_3d_position_ids
                else pos_2d
            )

        if mode is None:
            mode = common_types.MODE_DECODE if seq_len == 1 and past_key_values is not None else common_types.MODE_TRAIN

        layers = getattr(self, self._layers_attr)
        if past_key_values is None:
            num_cache_layers = getattr(self.config, "num_cache_layers", None) or len(layers)
            cache_type = RaggedPagesCache if isinstance(cache_metadata, RaggedPagesMetadata) else TransformerCache
            past_key_values = cache_type.init_empty(num_cache_layers)

        hidden_states = (
            apply_logical_sharding(
                inputs_embeds,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            if self._apply_input_sharding
            else inputs_embeds
        )

        views = past_key_values.views if past_key_values is not None else None
        trace_layers = self._layer_scan_trace(
            trace, output_hidden_states=out_hs, output_attentions=out_attn, cache_views=views, extra=True
        )
        cache_views = views if trace_layers else None
        layer_kwargs: dict[str, tp.Any] = {
            "mask_info": mask_info,
            "position_ids": position_ids,
            "mode": mode,
            "cache_metadata": cache_metadata,
            "output_attentions": out_attn,
            "frequencies": self._resolve_frequencies(),
        }
        if self._output_router_logits_supported:
            layer_kwargs["output_router_logits"] = bool(out_router)

        assert visual_pos_masks is not None
        if getattr(self.config, "is_looped", False):
            applied: set[int] = set()

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                res = block(
                    hidden_states=h,
                    cache_view=cache_view,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                    **layer_kwargs,
                )
                idx = block.layer_idx
                if idx < len(deepstack_visual_embeds) and idx not in applied:
                    applied.add(idx)
                    out, cap = res if return_shared_kv else (res, None)
                    out = DecoderLayerOutput(
                        hidden_states=self._deepstack_process(
                            out.hidden_states, visual_pos_masks, deepstack_visual_embeds[idx]
                        ),
                        attention_weight=out.attention_weight,
                        router_logits=getattr(out, "router_logits", None),
                        cache_view=out.cache_view,
                    )
                    return (out, cap) if return_shared_kv else out
                return res

            loop_kw: dict[str, tp.Any] = {
                "layers": layers,
                "hidden_states": hidden_states,
                "step_fn": _loop_step,
                "mask_info": mask_info,
                "cache_views": cache_views,
                "past_key_values": past_key_values,
                "trace_layers": trace_layers,
                "can_scan": False,
                "scan_scope": "text",
                "output_hidden_states": bool(out_hs),
                "output_attentions": bool(out_attn),
            }
            if self._output_router_logits_supported:
                loop_kw["output_router_logits"] = bool(out_router)
            hidden_states, all_hs, all_attn, all_router = self._run_looped_layers(**loop_kw)
        else:
            collect_router = self._output_router_logits_supported and bool(out_router)

            def _run_layer(block, carry):
                hs, cv, ah, aa, ar, idx = carry
                if out_hs:
                    ah = (*ah, hs)
                with self._layer_stage_context(idx, layers=layers):
                    out = block(
                        hidden_states=hs,
                        cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                        **layer_kwargs,
                    )
                hs = out.hidden_states
                if idx < len(deepstack_visual_embeds):
                    hs = self._deepstack_process(hs, visual_pos_masks, deepstack_visual_embeds[idx])
                hs = self._mark_layer_stage_boundary(hs, idx, layers=layers)
                cv = self._layer_cache_view_update(cv, idx, out.cache_view, enabled=trace_layers, cache=past_key_values)
                if out_attn:
                    aa = (*aa, out.attention_weight)
                if collect_router and getattr(out, "router_logits", None) is not None:
                    ar = (*ar, out.router_logits)
                return hs, cv, ah, aa, ar, idx + 1

            hidden_states, _, all_hs, all_attn, all_router, _ = layers.scan(
                _run_layer,
                (
                    hidden_states,
                    cache_views,
                    () if out_hs else None,
                    () if out_attn else None,
                    () if collect_router else None,
                    0,
                ),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )

        norm = getattr(self, self._norm_attr, None) if self._norm_attr else None
        if norm is not None:
            hidden_states = norm(hidden_states)
        if self._checkpoint_model_output:
            hidden_states = checkpoint_name(hidden_states, "model_output")
        if out_hs:
            all_hs = (*all_hs, hidden_states)

        if self._output_router_logits_supported:
            return MoeModelOutput(
                last_hidden_state=hidden_states,
                hidden_states=all_hs,
                attentions=all_attn,
                past_key_values=past_key_values,
                router_logits=all_router,
            )
        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=all_hs, attentions=all_attn, past_key_values=past_key_values
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        visual_pos_masks: Bool[Array, "batch seq_len"] | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
        trace: bool = False,
    ) -> BaseModelOutput:
        """Forward pass with optional 3D mRoPE positions and DeepStack visual injection."""
        return self._run_deepstack_decoder(  # pyright: ignore[reportReturnType]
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
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            trace=trace,
        )


class BaseCompositeVLMModel(EasyDeLBaseModule):
    """Declarative composite VLM backbone (``vision_tower`` + ``multi_modal_projector`` + ``language_model``)."""

    _vision_tower_attr: str = "vision_tower"
    _projector_attr: str = "multi_modal_projector"
    _language_model_attr: str = "language_model"
    _vision_tower_class: type[spx.Module] | None = None
    _projector_class: type[spx.Module] | None = None
    _language_model_class: type[spx.Module] | None = None
    _output_class: type | None = None
    _image_token_id_attr: str = "image_token_id"
    _require_input_ids_with_pixels: bool = True
    _drop_gen_keys: tuple[str, ...] = ("pixel_values", "image_sizes")

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize vision tower, multimodal projector, and language model under configured attribute names."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        setattr(self, self._vision_tower_attr, self._build_vision_tower(config, dtype, param_dtype, precision, rngs))
        if self._projector_attr is not None:
            setattr(self, self._projector_attr, self._build_projector(config, dtype, param_dtype, precision, rngs))
        setattr(self, self._language_model_attr, self._build_language_model(config, dtype, param_dtype, precision, rngs))
        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1
        self.vision_feature_layer = getattr(config, "vision_feature_layer", -1)
        self.vision_feature_select_strategy = getattr(config, "vision_feature_select_strategy", "default")
        self._post_init(config, dtype, param_dtype, precision, rngs)

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        """Optional hook called at the end of ``__init__``."""

    def _build_vision_tower(self, config, dtype, param_dtype, precision, rngs) -> spx.Module:
        kw = {
            "config": config.vision_config,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
        }
        if self._vision_tower_class is not None:
            return self._vision_tower_class(**kw)
        from easydel.modules.auto.auto_modeling import AutoEasyDeLVisionModel

        return AutoEasyDeLVisionModel.from_config(**kw)

    def _build_projector(self, config, dtype, param_dtype, precision, rngs) -> spx.Module:
        assert self._projector_class is not None
        return self._projector_class(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _build_language_model(self, config, dtype, param_dtype, precision, rngs) -> spx.Module:
        kw = {
            "config": config.get_text_config(),
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
        }
        if self._language_model_class is not None:
            return self._language_model_class(**kw)
        from easydel.modules.auto.auto_modeling import AutoEasyDeLModel

        return AutoEasyDeLModel.from_config(**kw)

    def _get_image_token_id(self) -> int:
        return int(getattr(self.config, self._image_token_id_attr))

    def _select_vision_hidden_states(
        self,
        vision_outputs: tp.Any,
        vision_feature_layer: int | list[int] | None = None,
        vision_feature_select_strategy: str | None = None,
    ) -> Array:
        """Select vision hidden states from one or multiple layers applying the selection strategy."""
        layer = self.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        strategy = (
            self.vision_feature_select_strategy
            if vision_feature_select_strategy is None
            else vision_feature_select_strategy
        )
        if isinstance(layer, int):
            selected = vision_outputs.hidden_states[layer]
            return selected[:, 1:] if strategy == "default" else selected
        hs_pool = [vision_outputs.hidden_states[idx] for idx in layer]
        return jnp.concatenate([hs[:, 1:] for hs in hs_pool] if strategy == "default" else hs_pool, axis=-1)

    def get_image_features(self, pixel_values: Array, image_sizes: Array | None = None, **kwargs) -> Array:
        """Extract hidden features from the vision tower and project into text space."""
        vision_tower = getattr(self, self._vision_tower_attr)
        vision_kwargs = (
            {"image_sizes": image_sizes}
            if image_sizes is not None and "image_sizes" in inspect.signature(vision_tower.forward).parameters
            else {}
        )
        vision_outputs = vision_tower(pixel_values, output_hidden_states=True, **vision_kwargs)
        selected = self._select_vision_hidden_states(
            vision_outputs,
            vision_feature_layer=kwargs.get("vision_feature_layer"),
            vision_feature_select_strategy=kwargs.get("vision_feature_select_strategy"),
        )
        return tp.cast(Array, getattr(self, self._projector_attr)(selected))

    def _scale_text_embeddings(self, inputs_embeds: Array) -> Array:
        """Optional hook to scale raw text embeddings before multimodal merging."""
        return inputs_embeds

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        pixel_values: Array | None = None,
        image_sizes: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute text embeddings and merge image features at placeholder token positions."""
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        vocab_size = self.config.get_text_config().vocab_size
        image_token_id = self._get_image_token_id()
        llm_input_ids = (
            jnp.where(input_ids == image_token_id, 0, input_ids) if image_token_id >= vocab_size else input_ids
        )
        inputs_embeds = self._scale_text_embeddings(super().compute_embedding(llm_input_ids))

        if image_features is None and pixel_values is not None:
            image_features = self.get_image_features(pixel_values, image_sizes=image_sizes, **kwargs)
        if image_features is not None:
            inputs_embeds = merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=image_features.reshape(-1, image_features.shape[-1]).astype(inputs_embeds.dtype),
                placeholder_token_id=image_token_id,
            )
        return inputs_embeds

    def _build_output(self, lm_outputs: tp.Any, image_features: Array | None) -> tp.Any:
        """Wrap language-model outputs and optional ``image_hidden_states`` into ``_output_class``."""
        assert self._output_class is not None
        kwargs: dict[str, tp.Any] = {
            "past_key_values": lm_outputs.past_key_values,
            "last_hidden_state": lm_outputs.last_hidden_state,
            "hidden_states": lm_outputs.hidden_states,
            "attentions": lm_outputs.attentions,
            "image_hidden_states": image_features,
        }
        sig_fields = getattr(self._output_class, "__dataclass_fields__", {})
        for opt in ("loss", "logits"):
            if opt in sig_fields:
                kwargs[opt] = None
        return self._output_class(**kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        image_sizes: Array | None = None,
        **lm_kwargs,
    ):
        """Encode optional pixels, merge into text embeddings, and run ``language_model``."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        if self._require_input_ids_with_pixels and pixel_values is not None and input_ids is None:
            raise ValueError("`input_ids` must be provided when `pixel_values` is not None.")

        image_features = (
            self.get_image_features(pixel_values, image_sizes=image_sizes) if pixel_values is not None else None
        )
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(input_ids, image_features=image_features)

        outputs = getattr(self, self._language_model_attr)(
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

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        """Delegate KV-cache initialization to ``language_model``."""
        return getattr(self, self._language_model_attr).init_cache(
            batch_size, max_length, starts, shardings, pad_token_id
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
    ):
        """Prepare generation inputs from ``language_model`` and attach ``pixel_values``."""
        model_inputs = getattr(self, self._language_model_attr).prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
        )
        model_inputs["pixel_values"] = pixel_values
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Advance generation kwargs and drop prefill-only visual inputs."""
        model_kwargs = getattr(self, self._language_model_attr).update_inputs_for_generation(model_outputs, model_kwargs)
        for key in self._drop_gen_keys:
            model_kwargs.pop(key, None)
        return model_kwargs

    def get_encoder(self):
        return getattr(self, self._vision_tower_attr)

    def get_decoder(self):
        return getattr(self, self._language_model_attr).get_decoder()

    def get_lm_head(self):
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        return getattr(self, self._language_model_attr).get_embedding()


class BaseQwenVLModel(QwenVLMultimodalMixin, EasyDeLBaseModule):
    """Shared multimodal trunk for Qwen3-VL / Qwen3-VL-MoE combining ``visual`` and ``language_model``."""

    _visual_class: type[spx.Module] | None = None
    _language_model_class: type[spx.Module] | None = None
    _output_class: type | None = None
    _supports_router_logits: bool = False

    def __init__(
        self,
        config: tp.Any,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize ``visual`` encoder and ``language_model`` decoder."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        assert self._visual_class is not None and self._language_model_class is not None
        sub = {"dtype": dtype, "param_dtype": param_dtype, "precision": precision, "rngs": rngs}
        self.visual = self._visual_class(config.vision_config, **sub)
        self.language_model = self._language_model_class(config.text_config, **sub)

    def get_input_embeddings(self):
        return self.language_model.get_embedding()

    def set_input_embeddings(self, value):
        self.language_model.embed_tokens = value

    def set_decoder(self, decoder):
        self.language_model = decoder

    def get_decoder(self):
        return self.language_model

    def get_rope_index(
        self,
        input_ids: Array,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        attention_mask: Array | None = None,
    ) -> tuple[Array, Array]:
        """Compute 3D mRoPE ``(position_ids, rope_deltas)`` for interleaved image/video/text inputs."""
        return compute_mrope_position_ids(
            input_ids=input_ids,
            image_grid_thw=np.array(image_grid_thw) if image_grid_thw is not None else None,
            video_grid_thw=np.array(video_grid_thw) if video_grid_thw is not None else None,
            attention_mask=attention_mask,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
            image_token_id=self.config.image_token_id,
            video_token_id=self.config.video_token_id,
            vision_start_token_id=self.config.vision_start_token_id,
            tokens_per_second=getattr(self.config.vision_config, "tokens_per_second", 2.0),
            split_video_frames=True,
        )

    def compute_embedding_with_info(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        image_max_grid_size: int | None = None,
        video_max_grid_size: int | None = None,
        image_embeds: Array | None = None,
        video_embeds: Array | None = None,
        attention_mask: Array | None = None,
        deepstack_image_embeds: list[Array] | None = None,
        deepstack_video_embeds: list[Array] | None = None,
        **kwargs,
    ) -> tuple[Array, EmbeddingInfo]:
        """Prepare fused embeddings, mRoPE positions, and validated cached/native DeepStack metadata."""
        for name, feats, residuals in (
            ("image", image_embeds, deepstack_image_embeds),
            ("video", video_embeds, deepstack_video_embeds),
        ):
            if residuals is not None and (feats is None or any(r.shape != feats.shape for r in residuals)):
                raise ValueError(f"Cached {name} DeepStack residuals require matching `{name}_embeds` shapes.")
        embeddings, info = super().compute_embedding_with_info(
            input_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            image_max_grid_size=image_max_grid_size,
            video_max_grid_size=video_max_grid_size,
            image_embeds=image_embeds,
            video_embeds=video_embeds,
            attention_mask=attention_mask,
            **kwargs,
        )
        if deepstack_image_embeds is not None or deepstack_video_embeds is not None:
            images = info.deepstack_image_embeds if deepstack_image_embeds is None else deepstack_image_embeds
            videos = info.deepstack_video_embeds if deepstack_video_embeds is None else deepstack_video_embeds
            if images and videos and len(images) != len(videos):
                raise ValueError("Image and video DeepStack residuals must have the same number of layers.")
            image_mask, video_mask = self.get_placeholder_mask(input_ids, embeddings)
            info.visual_pos_masks, info.deepstack_visual_embeds = self.merge_deepstack_features(
                image_mask if images else None, video_mask if videos else None, images, videos
            )
            info.deepstack_image_embeds, info.deepstack_video_embeds = images, videos
        return embeddings, info

    def _run_qwen_vl_forward(
        self,
        *,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        visual_pos_masks: Bool[Array, "batch seq_len"] | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: tuple | None = None,
        video_grid_thw: tuple | None = None,
        image_max_grid_size: int | None = None,
        video_max_grid_size: int | None = None,
        cache_position: Array | None = None,
    ):
        """Shared multimodal forward pass for Qwen3-VL dense and MoE trunks."""
        del cache_position
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        inputs_embeds, emb_info = self.prepare_multimodal_embeddings(
            input_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            image_max_grid_size=image_max_grid_size,
            video_max_grid_size=video_max_grid_size,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
        rope_deltas = None
        if position_ids is None and input_ids is not None:
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw if pixel_values is not None else None,
                video_grid_thw if pixel_values_videos is not None else None,
                attention_mask=attention_mask,
            )

        lm_kwargs: dict[str, tp.Any] = {
            "input_ids": None,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "mask_info": mask_info,
            "position_ids": position_ids,
            "mode": mode,
            "past_key_values": past_key_values,
            "cache_metadata": cache_metadata,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
            "visual_pos_masks": emb_info.visual_pos_masks,
            "deepstack_visual_embeds": emb_info.deepstack_visual_embeds,
        }
        if self._supports_router_logits:
            lm_kwargs["output_router_logits"] = output_router_logits
        outputs = self.language_model(**lm_kwargs)

        assert self._output_class is not None
        out_kwargs: dict[str, tp.Any] = {
            "last_hidden_state": outputs.last_hidden_state,
            "past_key_values": outputs.past_key_values,
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions,
            "rope_deltas": rope_deltas,
        }
        if self._supports_router_logits:
            out_kwargs["router_logits"] = getattr(outputs, "router_logits", None)
        return self._output_class(**out_kwargs)

    def get_encoder(self):
        return self.visual

    def get_lm_head(self):
        raise NotImplementedError(f"{type(self).__name__} does not have a language model head.")

    def get_embedding(self):
        return self.language_model.embed_tokens


def run_vlm_forward(
    self: tp.Any,
    *,
    input_ids: Int[Array, "batch seq_len"] | None = None,
    inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
    attention_mask: Bool[Array, "batch seq_len"] | None = None,
    mask_info: MaskInfo | None = None,
    position_ids: Int[Array, "batch seq_len"] | None = None,
    mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
    past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
    cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    apply_lm_head: bool = True,
    output_attentions: bool | None = None,
    output_hidden_states: bool | None = None,
    pixel_values: Array | None = None,
    extra_base_kwargs: dict[str, tp.Any] | None = None,
    output_class: type = VLMCausalLMOutput,
    validate_input_ids_or_embeds: bool = False,
    return_image_hidden_states: bool = True,
    include_rope_deltas: bool = False,
    include_router_outputs: bool = False,
    apply_logit_cap: bool = False,
    sharding_fn: tp.Callable[..., tp.Any] = apply_logical_sharding,
):
    """Execute the standard VLM conditional-generation forward pipeline.

    Works on both full :class:`BaseVLMForConditionalGeneration` instances and
    lightweight duck-typed harnesses (e.g. ``SimpleNamespace`` unit tests).
    """
    if validate_input_ids_or_embeds and ((input_ids is None) ^ (inputs_embeds is not None)):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    base_kwargs: dict[str, tp.Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mask_info": mask_info,
        "position_ids": position_ids,
        "mode": mode,
        "past_key_values": past_key_values,
        "cache_metadata": cache_metadata,
        "inputs_embeds": inputs_embeds,
        "output_attentions": self.config.output_attentions if output_attentions is None else output_attentions,
        "output_hidden_states": self.config.output_hidden_states
        if output_hidden_states is None
        else output_hidden_states,
        "pixel_values": pixel_values,
    }
    if extra_base_kwargs:
        base_kwargs.update(extra_base_kwargs)

    base_model = getattr(self, "base_model", None) or self.model
    outputs = base_model(**base_kwargs)
    hidden_states = sharding_fn(
        outputs.last_hidden_state,
        dynamic_axes=common_types.HiddenStateSharding,
        partition_manager=self.config.runtime_sharding_resolver,
    )

    lm_logits = None
    if apply_lm_head:
        lm_logits = self.compute_lm_logits(hidden_states)
        if apply_logit_cap and hasattr(self, "apply_logit_cap"):
            lm_logits = self.apply_logit_cap(lm_logits)

    aux_loss = None
    router_logits = getattr(outputs, "router_logits", None)
    if include_router_outputs:
        compute_aux = getattr(self, "compute_aux_loss", None)
        compute_router_aux = getattr(self, "compute_router_aux_loss", None)
        if callable(compute_aux):
            router_mask = attention_mask
            if router_mask is None and mask_info is not None:
                q_seg = getattr(mask_info, "_q_segment_ids", None)
                if q_seg is not None:
                    router_mask = (q_seg[:, 0, :] if q_seg.ndim == 3 else q_seg) >= 0
            aux_loss = _call_with_filtered_kwargs(compute_aux, outputs, attention_mask=router_mask)
        elif callable(compute_router_aux):
            aux_loss = _call_with_filtered_kwargs(compute_router_aux, outputs, attention_mask=attention_mask)

    out_kwargs: dict[str, tp.Any] = {
        "logits": lm_logits,
        "past_key_values": outputs.past_key_values,
        "hidden_states": outputs.hidden_states,
        "last_hidden_state": hidden_states,
        "attentions": outputs.attentions,
        "image_hidden_states": (
            getattr(outputs, "image_hidden_states", None)
            if (return_image_hidden_states and pixel_values is not None)
            else None
        ),
    }
    rope_deltas = getattr(outputs, "rope_deltas", None)
    if include_rope_deltas or rope_deltas is not None:
        out_kwargs["rope_deltas"] = rope_deltas
    if include_router_outputs:
        out_kwargs["router_logits"] = router_logits
        out_kwargs["aux_loss"] = aux_loss
    return output_class(**out_kwargs)


class BaseVLMForConditionalGeneration(BaseVisionLanguageModule[ModelT, ConfigT]):
    """Declarative conditional-generation wrapper over :class:`BaseVisionLanguageModule`."""

    _auto_register: bool = False
    _base_model_class: type[ModelT] | None = None
    _base_model_name: str = "model"
    _output_class: type = VLMCausalLMOutput
    _image_token_id_attr: str = "image_token_id"
    _video_token_id_attr: str | None = "video_token_id"
    _pass_vision_feature_config: bool = True
    _pass_spatial_merge_size: bool = False
    _pass_router_aux_loss_coef: bool = False
    _lm_head_bias: bool = False
    _set_vocab_size: bool = False
    loss_type: str = "ForCausalLM"

    def __init__(
        self,
        config: ConfigT,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the VLM conditional-generation wrapper declaratively from class attributes."""
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        init_kwargs: dict[str, tp.Any] = {
            "config": config,
            "base_model_class": self._base_model_class,
            "base_model_name": self._base_model_name,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
            "image_token_index": getattr(config, self._image_token_id_attr, None),
            "tie_word_embeddings": getattr(config, "tie_word_embeddings", False),
            "lm_head_bias": self._lm_head_bias,
        }
        if self._pass_vision_feature_config:
            init_kwargs["vision_feature_layer"] = getattr(config, "vision_feature_layer", -1)
            init_kwargs["vision_feature_select_strategy"] = getattr(config, "vision_feature_select_strategy", "default")
        if self._supports_video and self._video_token_id_attr:
            init_kwargs["video_token_index"] = getattr(config, self._video_token_id_attr, None)
        if self._pass_spatial_merge_size:
            vision_cfg = getattr(config, "vision_config", None)
            if vision_cfg is not None and hasattr(vision_cfg, "spatial_merge_size"):
                init_kwargs["spatial_merge_size"] = vision_cfg.spatial_merge_size
        if self._pass_router_aux_loss_coef:
            init_kwargs["router_aux_loss_coef"] = getattr(text_cfg, "router_aux_loss_coef", None)

        super().__init__(**init_kwargs)
        if self._set_vocab_size:
            self.vocab_size = text_cfg.vocab_size

    def get_image_features(self, pixel_values: Float[Array, "batch channels height width"], **kwargs) -> tp.Any:
        """Delegate image feature extraction to ``self.base_model``."""
        return _call_with_filtered_kwargs(self.base_model.get_image_features, pixel_values, **kwargs)

    def get_video_features(self, pixel_values_videos: Array, video_grid_thw: Array | None = None, **kwargs) -> tp.Any:
        """Delegate video feature extraction to ``self.base_model`` when supported."""
        if not self._supports_video:
            return super().get_video_features(pixel_values_videos, video_grid_thw, **kwargs)
        return _call_with_filtered_kwargs(
            self.base_model.get_video_features, pixel_values_videos, video_grid_thw, **kwargs
        )

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        """Delegate KV-cache initialization to ``self.base_model``."""
        return self.base_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)

    def get_input_embeddings(self):
        return self.base_model.get_embedding()

    def set_input_embeddings(self, value):
        if hasattr(self.base_model, "set_input_embeddings"):
            self.base_model.set_input_embeddings(value)
        else:
            self.get_language_model().embed_tokens = value

    def set_decoder(self, decoder):
        if hasattr(self.base_model, "set_decoder"):
            self.base_model.set_decoder(decoder)
        else:
            setattr(self.base_model, self._language_model_name, decoder)


__all__ = (
    "BaseCompositeVLMModel",
    "BaseDeepStackDecoderModel",
    "BaseQwen3VisionTransformer",
    "BaseQwenVLModel",
    "BaseVLMForConditionalGeneration",
    "BaseViTEncoder",
    "LegacyVLMOutputMixin",
    "PackedVisionAttention",
    "PackedVisionBlock",
    "QKNormCausalAttention",
    "TwoLayerProjector",
    "ViTAttention",
    "ViTEncoderLayer",
    "VisionPatchMerger",
    "compute_mrope_position_ids",
    "merge_multimodal_embeddings",
    "run_vlm_forward",
)
