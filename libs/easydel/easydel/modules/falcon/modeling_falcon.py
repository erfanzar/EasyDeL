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

"""Spectrax implementation of the Falcon decoder-only LLM family."""

import math
import typing
from functools import partial

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array, Float, Int
from spectrax import common_types, nn

from easydel.caching import (
    OperationsMetadata,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput
from easydel.infra.utils import blockwise_ffn
from easydel.layers import ColumnParallelLinear, RowParallelLinear, dense_qkv_layout
from easydel.layers.attention import UnifiedAttention
from easydel.layers.attention._unified import (
    _has_packed_segments,
    _op_supports_alibi_slopes,
    _segment_local_positions,
)
from easydel.layers.mlp import UngatedMLP
from easydel.layers.norms import LayerNorm
from easydel.layers.rotary import build_alibi_bias, compute_alibi_slopes
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel

from .falcon_configuration import FalconConfig


def bloom_alibi_slopes(num_attention_heads):
    """Per-head BLOOM/Falcon ALiBi slopes."""
    return compute_alibi_slopes(num_attention_heads, style="bloom")


def built_bloom_alibi(attention_mask, num_attention_heads, *, kv_positions=None):
    """Construct BLOOM-style ALiBi attention biases."""
    return build_alibi_bias(
        num_attention_heads,
        style="bloom",
        attention_mask=attention_mask,
        kv_positions=kv_positions,
    )


def dropout_add(nn_drop: nn.Dropout, x: Array, residual: Array) -> Array:
    """Apply dropout to ``x`` and add it to ``residual``."""
    return residual + nn_drop(inputs=x)


class FalconAttention(UnifiedAttention):
    """Causal attention with pre-fused ``query_key_value``, MQA/GQA, and ALiBi/RoPE."""

    projection_mapping: typing.ClassVar = dict(UnifiedAttention.projection_mapping)
    projection_mapping.update(
        {
            "query_key_value_projection": "query_key_value",
            "output_projection": "dense",
        }
    )

    def __init__(
        self,
        config: FalconConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Falcon attention with MQA/GQA and ALiBi or RoPE."""
        use_gqa = config.multi_query or (
            config.num_attention_heads != getattr(config, "num_kv_heads", config.num_attention_heads)
        )
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="alibi" if config.alibi else "standard",
            causal=True,
            use_gqa=use_gqa,
        )

    def _get_alibi_slopes(self) -> Float[Array, "num_heads"]:
        """Return Falcon's bf16-rounded, head-dim-scaled BLOOM ALiBi slopes."""
        return bloom_alibi_slopes(self.num_heads).astype(jnp.bfloat16).astype(jnp.float32) / math.sqrt(self.head_dim)

    def _create_fused_qkv_proj(
        self,
        config: FalconConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> ColumnParallelLinear:
        """Create the pre-fused ``query_key_value`` projection layer."""
        qkv_layout = dense_qkv_layout(
            self.num_heads * self.head_dim,
            self.num_key_value_heads * self.head_dim,
            source_is_fused=True,
        )
        return ColumnParallelLinear(
            config.hidden_size,
            qkv_layout.segment_sizes,
            rngs=rngs,
            use_bias=config.bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(getattr(config, "initializer_range", 0.02)),
            precision=precision,
            layout=qkv_layout,
        )

    @property
    def reform_param(self):
        """Reorder HF Falcon's fused ``query_key_value`` into contiguous ``[Q | K | V]``."""
        qkv_attr = self._projection_attr("query_key_value_projection")
        rules = self.query_key_value_projection.build_reform_param(
            qkv_attr,
            config=self.config,
            include_bias=bool(self.config.bias),
        )
        heads, kv_heads, head_dim = self.num_heads, self.num_key_value_heads, self.head_dim

        if self.config.new_decoder_architecture:
            groups = heads // kv_heads

            def _to_contiguous(tensor):
                import torch

                rest = tensor.shape[1:]
                grouped = tensor.reshape(kv_heads, groups + 2, head_dim, *rest)
                return torch.cat(
                    [
                        grouped[:, :groups].reshape(heads * head_dim, *rest),
                        grouped[:, groups].reshape(kv_heads * head_dim, *rest),
                        grouped[:, groups + 1].reshape(kv_heads * head_dim, *rest),
                    ],
                    dim=0,
                )

            def _from_contiguous(torch, tensor):
                rest = tensor.shape[1:]
                query, key, value = torch.split(tensor, [heads * head_dim, kv_heads * head_dim, kv_heads * head_dim])
                return torch.cat(
                    [
                        query.reshape(kv_heads, groups, head_dim, *rest),
                        key.reshape(kv_heads, 1, head_dim, *rest),
                        value.reshape(kv_heads, 1, head_dim, *rest),
                    ],
                    dim=1,
                ).reshape(tensor.shape)

        elif not self.config.multi_query:

            def _to_contiguous(tensor):
                rest = tensor.shape[1:]
                return tensor.reshape(heads, 3, head_dim, *rest).transpose(0, 1).reshape(tensor.shape)

            def _from_contiguous(torch, tensor):
                rest = tensor.shape[1:]
                return tensor.reshape(3, heads, head_dim, *rest).transpose(0, 1).reshape(tensor.shape)

        else:
            return rules

        for rule in rules.values():
            split, inverse = rule["splits"][0]["spliter"], rule["inverse_spliter"]
            rule["splits"][0]["spliter"] = lambda tensor, split=split: split(_to_contiguous(tensor))
            rule["inverse_spliter"] = lambda torch, tensor, inverse=inverse: _from_contiguous(
                torch, inverse(torch, tensor)
            ).contiguous()
        return rules

    def _create_o_proj(
        self,
        config: FalconConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> RowParallelLinear:
        """Create the attention output projection (``dense``)."""
        return RowParallelLinear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=config.bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(getattr(config, "initializer_range", 0.02)),
            precision=precision,
        )


class FalconMlp(UngatedMLP):
    """Two-layer exact-GELU feed-forward block for Falcon decoder layers."""

    _up_proj_name = "dense_h_to_4h"
    _down_proj_name = "dense_4h_to_h"
    _down_proj_class = ColumnParallelLinear
    _use_bias_attr = "bias"
    _intermediate_size_attr = "ffn_hidden_size"
    _checkpoint_names = ("mlp_up", None, "mlp_down", None)

    def __init__(
        self,
        config: FalconConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int | None = None,
    ):
        """Initialize Falcon exact-GELU MLP block."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            act_fn=partial(jax.nn.gelu, approximate=False),
        )


class FalconBlock(spx.Module):
    """Single Falcon decoder layer supporting sequential, single-LN, and dual-LN parallel modes."""

    def __init__(
        self,
        config: FalconConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Falcon decoder layer matching HF norm/dropout conventions."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs

        if config.num_ln_in_parallel_attn is None and config.new_decoder_architecture:
            config.num_ln_in_parallel_attn = 2

        ln = partial(
            LayerNorm,
            config.hidden_size,
            epsilon=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        if not config.parallel_attn and not config.new_decoder_architecture:
            self.post_attention_layernorm = ln(rngs=rngs)
            self.input_layernorm = ln(rngs=rngs)
        elif config.num_ln_in_parallel_attn == 2:
            self.ln_attn = ln(rngs=rngs)
            self.ln_mlp = ln(rngs=rngs)
        else:
            self.input_layernorm = ln(rngs=rngs)

        self.mlp = FalconMlp(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )
        self.self_attention = FalconAttention(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )
        self.dropout = nn.Dropout(self.config.attention_dropout, rngs=rngs)
        self.dropout_mlp = nn.Dropout(self.config.hidden_dropout, rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Array | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run Falcon attention + MLP block in parallel or sequential mode."""
        residual = hidden_states
        if self.config.new_decoder_architecture and self.config.num_ln_in_parallel_attn == 2:
            attention_layernorm_out = self.ln_attn(hidden_states)
            mlp_layernorm_out = self.ln_mlp(hidden_states)
        else:
            attention_layernorm_out = self.input_layernorm(hidden_states)
            mlp_layernorm_out = attention_layernorm_out

        attn_res = self.self_attention(
            attention_layernorm_out,
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            alibi,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        if return_shared_kv:
            attn_outputs, captured_kv = attn_res
        else:
            attn_outputs, captured_kv = attn_res, None

        if not self.config.new_decoder_architecture:
            if self.config.parallel_attn:
                mlp_layernorm_out = attention_layernorm_out
            else:
                residual = dropout_add(self.dropout, attn_outputs.attention_output, residual)
                mlp_layernorm_out = self.post_attention_layernorm(residual)

        if (
            self.config.new_decoder_architecture
            and self.config.parallel_attn
            and self.config.num_ln_in_parallel_attn == 1
        ):
            mlp_layernorm_out = attention_layernorm_out

        if self.config.use_scan_mlp:
            mlp_output = blockwise_ffn(self.mlp, mlp_layernorm_out, self.config.scan_mlp_chunk_size)
        else:
            mlp_output = self.mlp(mlp_layernorm_out)

        if self.config.new_decoder_architecture or self.config.parallel_attn:
            mlp_output += attn_outputs.attention_output

        output = dropout_add(self.dropout_mlp, mlp_output, residual)
        decoder_out = DecoderLayerOutput(
            hidden_states=output,
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
        )
        if return_shared_kv:
            return decoder_out, captured_kv
        return decoder_out


@register_module(TaskType.BASE_MODULE, config=FalconConfig, model_type="falcon")
class FalconModel(BaseDecoderModel):
    """Falcon decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = FalconBlock
    _embed_attr = "word_embeddings"
    _layers_attr = "h"
    _norm_attr = "ln_f"
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_epsilon"
    _validate_sequence_length = False
    _apply_input_sharding = False
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    def _get_supports_hybrid_loop_kv(self) -> bool:
        """Disable hybrid looped KV sharing when ALiBi biases are active."""
        return not self.config.alibi

    def _make_extra_layer_kwargs(
        self,
        *,
        hidden_states,
        attention_mask,
        mask_info,
        position_ids,
        mode,
        past_key_values,
        views,
        has_cache_views,
        output_attentions,
        output_router_logits,
        frequencies,
        default_frequencies,
    ):
        """Compute BLOOM-style ALiBi bias tensor when ``config.alibi`` is enabled."""
        del position_ids, mode, past_key_values, output_attentions, output_router_logits
        del frequencies, default_frequencies
        sequence_length = hidden_states.shape[1]
        alibi = None
        first_impl = self.h[0].self_attention.attention_performer.impl if len(self.h) > 0 else None
        ragged_serving = (bool(views) and isinstance(views[0], RaggedPagesCacheView)) or (
            first_impl is not None and _op_supports_alibi_slopes(first_impl)
        )
        if self.config.alibi and not ragged_serving:
            raw_kv_pos = getattr(mask_info, "kv_positions", None)
            if not has_cache_views and (_has_packed_segments(mask_info) or raw_kv_pos is not None):
                kv_seg = getattr(mask_info, "_kv_segment_ids", None)
                if kv_seg is None:
                    kv_seg = getattr(mask_info, "_q_segment_ids", None)
                if raw_kv_pos is not None and raw_kv_pos.shape[-1] >= sequence_length:
                    alibi_kv_positions = jnp.asarray(raw_kv_pos, dtype=jnp.int32)[:, :sequence_length]
                else:
                    alibi_kv_positions = _segment_local_positions(kv_seg)[:, :sequence_length]
                if kv_seg is not None:
                    kv_seg_2d = kv_seg[:, 0, :] if kv_seg.ndim == 3 else kv_seg
                    valid_mask = (kv_seg_2d[:, :sequence_length] >= 0).astype(jnp.int32)
                elif attention_mask is not None:
                    valid_mask = jnp.asarray(attention_mask, dtype=jnp.int32)[:, :sequence_length]
                else:
                    valid_mask = None
                alibi = built_bloom_alibi(
                    valid_mask,
                    self.config.num_attention_heads,
                    kv_positions=alibi_kv_positions,
                ).astype(hidden_states.dtype) / jnp.asarray(math.sqrt(self.config.head_dim), dtype=hidden_states.dtype)
            else:
                alibi_mask = attention_mask if attention_mask is not None else mask_info.q_attention_mask
                if views and isinstance(views[0], TransformerCacheView):
                    view = views[0]
                    if view.key is not None:
                        kv_len = view.key.shape[1]
                        if alibi_mask is not None and alibi_mask.shape[-1] > sequence_length:
                            alibi_mask = jnp.pad(
                                jnp.asarray(alibi_mask, dtype=jnp.bool_)[:, :kv_len],
                                ((0, 0), (0, max(0, kv_len - alibi_mask.shape[-1]))),
                            )
                        else:
                            kv_positions = jnp.arange(kv_len)[None, :]
                            cached = (kv_positions >= view.starts[:, None]) & (kv_positions < view.indexes[:, None])
                            rel = kv_positions - view.indexes[:, None]
                            in_new = (rel >= 0) & (rel < sequence_length)
                            if alibi_mask is not None and alibi_mask.shape[-1] == sequence_length:
                                new_valid = jnp.take_along_axis(
                                    jnp.asarray(alibi_mask, dtype=jnp.bool_),
                                    jnp.clip(rel, 0, sequence_length - 1),
                                    axis=1,
                                )
                                in_new = in_new & new_valid
                            alibi_mask = cached | in_new
                alibi = built_bloom_alibi(
                    jnp.asarray(alibi_mask, dtype=jnp.int32),
                    self.config.num_attention_heads,
                ).astype(hidden_states.dtype) / jnp.asarray(math.sqrt(self.config.head_dim), dtype=hidden_states.dtype)
        return {"alibi": alibi}


@register_module(TaskType.CAUSAL_LM, config=FalconConfig, model_type="falcon")
class FalconForCausalLM(BaseCausalLMModule[FalconModel, FalconConfig]):
    """Falcon backbone + LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "falcon"
    _config_class = FalconConfig
    _base_model_class = FalconModel
    _base_model_name = "transformer"
