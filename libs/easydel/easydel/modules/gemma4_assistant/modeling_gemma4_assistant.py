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
"""Gemma4 Assistant (MTP speculative drafter) modeling for EasyDeL."""

from __future__ import annotations

from functools import cached_property, partial

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput
from easydel.infra.utils import ACT2FN, blockwise_ffn
from easydel.layers import ColumnParallelLinear, Embed, RowParallelLinear, get_frequencies
from easydel.layers.attention import AttentionMechanisms, FlexibleAttentionModule
from easydel.layers.mlp import GatedMLP
from easydel.layers.rotary import apply_basic_rope, partial_rope_frequencies
from easydel.modules.gemma4.modeling_gemma4 import Gemma4RMSNorm

from .configuration_gemma4_assistant import Gemma4AssistantConfig, Gemma4AssistantTextConfig


@auto_pytree
class Gemma4AssistantOutput:
    """Output bundle returned by :class:`Gemma4AssistantForCausalLM`."""

    last_hidden_state: Float[Array, "batch seq_len hidden"]
    backbone_hidden_state: Float[Array, "batch seq_len backbone_hidden"]
    logits: Float[Array, "batch seq_len vocab"] | None = None
    top_logits: Float[Array, "batch seq_len candidates"] | None = None
    top_token_ids: Int[Array, "batch seq_len candidates"] | None = None


class Gemma4AssistantCentroidHead(spx.Module):
    """Two-stage centroid-clustered sparse output head over ordered vocab clusters."""

    def __init__(
        self,
        config: Gemma4AssistantConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize centroid prototypes and vocabulary ordering table."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.num_centroids = int(config.num_centroids)
        self.top_k = int(config.centroid_intermediate_top_k)
        vocab = int(config.text_config.vocab_size)
        if self.num_centroids == 0:
            raise ValueError("Gemma4AssistantCentroidHead requires num_centroids > 0.")
        if vocab % self.num_centroids != 0:
            raise ValueError(f"vocab_size ({vocab}) must be divisible by num_centroids ({self.num_centroids}).")
        self.tokens_per_centroid = vocab // self.num_centroids
        self.centroids = ColumnParallelLinear(
            config.text_config.hidden_size,
            self.num_centroids,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(0.02),
            rngs=rngs,
        )
        self.token_ordering = spx.Parameter(jnp.arange(vocab, dtype=jnp.int32))

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden"],
        embed_weight: Float[Array, "vocab hidden"],
        return_dense_logits: bool = False,
    ) -> tuple[
        Float[Array, "batch seq_len candidates"],
        Int[Array, "batch seq_len candidates"],
        Float[Array, "batch seq_len vocab"] | None,
    ]:
        """Select top-k centroids, score candidate tokens, and optionally scatter dense logits."""
        _, top_centroids = jax.lax.top_k(self.centroids(hidden_states).astype(jnp.float32), self.top_k)
        clusters = self.token_ordering.value.reshape(self.num_centroids, self.tokens_per_centroid)
        b, s = top_centroids.shape[:2]
        candidate_ids = clusters[top_centroids].reshape(b, s, self.top_k * self.tokens_per_centroid).astype(jnp.int32)
        top_logits = jnp.einsum(
            "bsh,bskh->bsk",
            hidden_states.astype(jnp.float32),
            embed_weight[candidate_ids].astype(jnp.float32),
        )
        dense_logits = None
        if return_dense_logits:
            vocab = int(self.config.text_config.vocab_size)
            dense_logits = (
                jnp.full((b, s, vocab), -jnp.inf, dtype=jnp.float32)
                .at[jnp.arange(b)[:, None, None], jnp.arange(s)[None, :, None], candidate_ids]
                .set(top_logits)
            )
        return top_logits, candidate_ids, dense_logits


class Gemma4AssistantMLP(GatedMLP):
    """Gemma4-style GeGLU MLP for assistant drafter layers."""

    def __init__(
        self,
        config: Gemma4AssistantTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize assistant GeGLU MLP."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.02),
            act_fn=ACT2FN.get("gelu_pytorch_tanh", ACT2FN["gelu"]),
        )


class Gemma4AssistantQOnlyAttention(spx.Module):
    """Q-only drafter attention cross-attending to target-model KV tensors."""

    def __init__(
        self,
        config: Gemma4AssistantTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Q-only attention with per-layer-type head geometry."""
        self.config = config
        self.layer_idx = layer_idx
        self.precision = precision
        self.layer_type = config.layer_types[layer_idx]
        self.head_dim = config.global_head_dim if self.layer_type == "full_attention" else config.head_dim
        self.num_heads = config.num_attention_heads

        q_out = self.num_heads * self.head_dim
        kernel_init = jax.nn.initializers.normal(0.02)
        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            q_out,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=kernel_init,
        )
        self.o_proj = RowParallelLinear(
            q_out,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=kernel_init,
        )
        self.q_norm = Gemma4RMSNorm(dim=self.head_dim, epsilon=config.rms_norm_eps, param_dtype=param_dtype)
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=1.0,
            attn_mechanism=AttentionMechanisms.VANILLA,
            requires_cache=False,
        )

    @cached_property
    def rope_frequencies(self) -> Array:
        """Precompute Gemma4 sliding or proportional full-attention RoPE frequencies."""
        max_position = int(
            getattr(self.config, "granted_freq_max_position_embedding", None) or self.config.max_position_embeddings
        )
        if self.layer_type == "full_attention":
            global_params = self.config.rope_parameters.get("full_attention", {})
            return partial_rope_frequencies(
                head_dim=self.head_dim,
                max_position=max_position,
                base=global_params.get("rope_theta", 1_000_000.0),
                partial_rotary_factor=global_params.get("partial_rotary_factor", 1.0),
                rope_type=global_params.get("rope_type", "default"),
                factor=global_params.get("factor", 1.0),
            )
        local_params = self.config.rope_parameters.get("sliding_attention", {})
        return get_frequencies(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=local_params.get("rope_theta", 10_000.0),
            rope_scaling=None,
        )

    def _apply_query_rope(
        self,
        query_states: Float[Array, "batch seq_len num_heads head_dim"],
        position_ids: Int[Array, "batch seq_len"],
    ) -> Float[Array, "batch seq_len num_heads head_dim"]:
        """Apply NeoX-style RoPE to drafter query states only."""
        query_states, _ = apply_basic_rope(
            query=query_states,
            key=None,
            positions=position_ids.astype(jnp.int32),
            frequencies=self.rope_frequencies,
            rotary_dim=self.head_dim,
            is_neox_style=True,
            dtype=query_states.dtype,
        )
        return query_states

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden"],
        key_states: Float[Array, "batch kv_len num_kv head_dim"] | None = None,
        value_states: Float[Array, "batch kv_len num_kv head_dim"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Float[Array, "batch 1 q_len kv_len"] | None = None,
    ) -> Float[Array, "batch seq_len hidden"]:
        """Apply Q-only cross-attention over target K/V (or self-K/V fallback)."""
        b, s, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).reshape(b, s, self.num_heads, self.head_dim))
        if position_ids is None:
            position_ids = jnp.arange(s, dtype=jnp.int32)[None, :]
        q = self._apply_query_rope(q, position_ids)
        if key_states is None or value_states is None:
            key_states, value_states = q, q
        bias = (
            jnp.broadcast_to(attention_mask.astype(jnp.float32), (b, self.num_heads, s, key_states.shape[1]))
            if attention_mask is not None
            else None
        )
        out = (
            self.attention_performer.forward(
                query_states=q,
                key_states=key_states,
                value_states=value_states,
                mode=common_types.MODE_TRAIN,
                bias=bias,
                causal=False,
                compute_dtype=jnp.float32,
                precision=self.precision,
            )
            .attention_outputs.astype(hidden_states.dtype)
            .reshape(b, s, self.num_heads * self.head_dim)
        )
        return self.o_proj(out)


class Gemma4AssistantDecoderLayer(spx.Module):
    """Sandwich-norm assistant decoder block with Q-only attention, GeGLU MLP, and ``layer_scalar``."""

    def __init__(
        self,
        config: Gemma4AssistantTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize assistant decoder layer."""
        self.config = config
        self.layer_idx = layer_idx
        norm = partial(Gemma4RMSNorm, dim=config.hidden_size, epsilon=config.rms_norm_eps, param_dtype=param_dtype)
        self.input_layernorm = norm()
        self.post_attention_layernorm = norm()
        self.pre_feedforward_layernorm = norm()
        self.post_feedforward_layernorm = norm()
        self.self_attn = Gemma4AssistantQOnlyAttention(
            config=config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.mlp = Gemma4AssistantMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.layer_scalar = spx.Parameter(jnp.ones((1,), dtype=param_dtype))

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden"],
        key_states: Float[Array, "batch kv_len num_kv head_dim"] | None = None,
        value_states: Float[Array, "batch kv_len num_kv head_dim"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Float[Array, "batch 1 q_len kv_len"] | None = None,
    ) -> Float[Array, "batch seq_len hidden"]:
        """Apply attention, GeGLU FFN, sandwich norms, and ``layer_scalar``."""
        h = self.self_attn(self.input_layernorm(hidden_states), key_states, value_states, position_ids, attention_mask)
        hidden_states = hidden_states + self.post_attention_layernorm(h)
        mlp_in = self.pre_feedforward_layernorm(hidden_states)
        h = (
            blockwise_ffn(self.mlp, mlp_in, self.config.scan_mlp_chunk_size)
            if self.config.use_scan_mlp
            else self.mlp(mlp_in)
        )
        return (hidden_states + self.post_feedforward_layernorm(h)) * self.layer_scalar.value


@register_module(TaskType.BASE_MODULE, config=Gemma4AssistantConfig, model_type="gemma4_assistant")
class Gemma4AssistantModel(EasyDeLBaseModule):
    """Drafter trunk: tied embedding table, Q-only layer stack, and final RMSNorm."""

    def __init__(
        self,
        config: Gemma4AssistantConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize assistant base model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        text_cfg: Gemma4AssistantTextConfig = config.text_config
        self.embed_tokens = Embed(
            text_cfg.vocab_size,
            text_cfg.hidden_size,
            embedding_init=jax.nn.initializers.normal(stddev=getattr(text_cfg, "initializer_range", 0.02)),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.layers = nn.ModuleList(
            [
                Gemma4AssistantDecoderLayer(
                    config=text_cfg, layer_idx=i, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
                )
                for i in range(text_cfg.num_hidden_layers)
            ]
        )
        self.norm = Gemma4RMSNorm(dim=text_cfg.hidden_size, epsilon=text_cfg.rms_norm_eps, param_dtype=param_dtype)

    def get_embedding(self) -> Embed:
        """Return the drafter token embedding table."""
        return self.embed_tokens

    def forward(
        self,
        backbone_hidden_states: Float[Array, "batch seq_len backbone_hidden"],
        target_token_embeds: Float[Array, "batch seq_len backbone_hidden"],
        pre_projection: ColumnParallelLinear,
        target_key_value_pairs: list[tuple[Array, Array] | None] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Float[Array, "batch 1 q_len kv_len"] | dict[str, Array] | None = None,
    ) -> BaseModelOutput:
        """Fuse target hidden/token embeddings via ``pre_projection`` and run drafter layers."""
        h = apply_logical_sharding(
            pre_projection(jnp.concatenate([target_token_embeds, backbone_hidden_states], axis=-1)),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        for i, layer in enumerate(self.layers):
            kv = target_key_value_pairs[i] if target_key_value_pairs else None
            k_in, v_in = kv if kv is not None else (None, None)
            layer_mask = (
                attention_mask.get(layer.self_attn.layer_type) if isinstance(attention_mask, dict) else attention_mask
            )
            h = checkpoint_name(layer(h, k_in, v_in, position_ids, layer_mask), f"gemma4_assistant_layer_{i}")
        return BaseModelOutput(last_hidden_state=self.norm(h))


@register_module(TaskType.CAUSAL_LM, config=Gemma4AssistantConfig, model_type="gemma4_assistant")
class Gemma4AssistantForCausalLM(EasyDeLBaseModule):
    """Standalone Gemma4 Assistant drafter with pre/post projections and centroid LM head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gemma4_assistant"
    _config_class = Gemma4AssistantConfig
    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: Gemma4AssistantConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize standalone drafter model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.config = config
        self.model = Gemma4AssistantModel(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        text_cfg = config.text_config
        kernel_init = jax.nn.initializers.normal(0.02)
        self.pre_projection = ColumnParallelLinear(
            2 * config.backbone_hidden_size,
            text_cfg.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=kernel_init,
        )
        self.post_projection = ColumnParallelLinear(
            text_cfg.hidden_size,
            config.backbone_hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=kernel_init,
        )
        self.masked_embedding = (
            Gemma4AssistantCentroidHead(
                config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
            if config.use_ordered_embeddings and int(config.num_centroids) > 0
            else None
        )

    def get_input_embeddings(self) -> Embed:
        """Return the tied embedding/LM-head matrix."""
        return self.model.get_embedding()

    def forward(
        self,
        backbone_hidden_states: Float[Array, "batch seq_len backbone_hidden"],
        target_token_embeds: Float[Array, "batch seq_len backbone_hidden"],
        target_key_value_pairs: list[tuple[Array, Array] | None] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Float[Array, "batch 1 q_len kv_len"] | dict[str, Array] | None = None,
        return_dense_logits: bool = False,
    ) -> Gemma4AssistantOutput:
        """Run the drafter end-to-end and return hidden states plus centroid/dense logits."""
        h = self.model(
            backbone_hidden_states=backbone_hidden_states,
            target_token_embeds=target_token_embeds,
            pre_projection=self.pre_projection,
            target_key_value_pairs=target_key_value_pairs,
            position_ids=position_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        next_backbone = self.post_projection(h)
        embed_w = self.model.embed_tokens.weight.value
        if self.masked_embedding is not None:
            top_logits, top_ids, dense = self.masked_embedding(h, embed_w, return_dense_logits=return_dense_logits)
        else:
            dense = jnp.einsum("bsh,vh->bsv", h.astype(jnp.float32), embed_w.astype(jnp.float32))
            top_logits, top_ids = None, None
        return Gemma4AssistantOutput(
            last_hidden_state=h,
            backbone_hidden_state=next_backbone,
            logits=dense,
            top_logits=top_logits,
            top_token_ids=top_ids,
        )


__all__ = [
    "Gemma4AssistantCentroidHead",
    "Gemma4AssistantForCausalLM",
    "Gemma4AssistantModel",
    "Gemma4AssistantOutput",
]
