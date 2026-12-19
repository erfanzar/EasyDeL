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

"""Xerxes model implementation for EasyDeL."""

import functools
import typing as tp

import jax
import spectrax as spx
from eformer.loggings import get_logger
from jax import numpy as jnp
from jaxtyping import Array, Float
from spectrax import apply_logical_sharding, common_types, nn

from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import AttentionLayerOutput
from easydel.infra.utils import blockwise_ffn
from easydel.layers import BaseMoeModule, ColumnParallelLinear, MoeRoutingStrategy, RMSNorm
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.moe import MoeFusedHooks
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .xerxes_configuration import XerxesConfig as XerxesConfig

logger = get_logger(__name__)


class PostCross(spx.Module):
    """Parameter-free bounded tanh soft-capping ``30 * tanh(x / 30)``."""

    def __init__(self):
        """Initialize PostCross (no parameters)."""

    def forward(self, x):
        """Apply bounded tanh soft-capping."""
        return jax.nn.tanh(x / 30.0) * 30.0


class XerxesMLP(GatedMLP):
    """Gated SwiGLU or GeGLU feed-forward block for Xerxes."""

    def __init__(
        self,
        config: XerxesConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Xerxes MLP block."""
        self.rngs = rngs
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            act_fn=jax.nn.silu if config.swish_run else functools.partial(jax.nn.gelu, approximate=True),
        )


class XerxesAttention(UnifiedAttention):
    """Causal GQA attention with conditional QK RMSNorm, sliding window, and optional cross-attention."""

    def __init__(
        self,
        config: XerxesConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        causal: bool = True,
        is_cross_attention: bool = False,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Xerxes attention with conditional QK-norm and sliding window."""
        self.is_local_attn = config.window_pattern is not None and bool((layer_idx + 1) % config.window_pattern)
        sliding_window = config.layer_sliding_window(layer_idx)
        self.xe_kvnorm = config.xe_kvnorm
        self.is_cross_attention = is_cross_attention

        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=causal and not is_cross_attention,
            sliding_window=None if is_cross_attention else sliding_window,
            use_qk_norm=True,
        )
        self.layer_idx = layer_idx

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
        key_value_states=None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ):
        """Attend to the residual stream or explicitly supplied encoder states."""
        if not self.is_cross_attention and key_value_states is None:
            return super().forward(
                hidden_states,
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
        if shared_global_kv is not None or return_shared_kv:
            raise NotImplementedError(
                "XerxesAttention cross-attention does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                "use loop_kv_cache_mode='separate'."
            )
        if key_value_states is None:
            raise ValueError("Cross-attention requires key_value_states.")
        batch, query_length = hidden_states.shape[:2]
        key_length = key_value_states.shape[1]
        query, _, _ = self._project_qkv(hidden_states)
        _, key, value = self._project_qkv(key_value_states)
        query = query.reshape(batch, query_length, self.num_heads, self.head_dim)
        key = key.reshape(batch, key_length, self.num_key_value_heads, self.head_dim)
        value = value.reshape(batch, key_length, self.num_key_value_heads, self.head_dim)
        query, key, value = self._postprocess_qkv(query, key, value)
        query, key, value = self.apply_qkv_shardings(query, key, value)
        attentions = self.attention_performer.forward(
            query_states=query,
            key_states=key,
            value_states=value,
            mode=mode,
            mask_info=mask_info,
            causal=False,
            output_attentions=output_attentions,
            precision=self.precision,
        )
        output = self.shard_attention_prod(self._merge_heads(attentions.attention_outputs), pre_projection=True)
        output = self.shard_attention_prod(self.output_projection(output))
        if hasattr(self, "resid_dropout"):
            output = self.resid_dropout(output)
        return AttentionLayerOutput(
            attention_output=output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )

    def _create_q_norm(self, config, dtype, param_dtype, rngs):
        """Conditionally build per-head query RMSNorm when ``xe_kvnorm`` is set."""
        if not self.xe_kvnorm:
            return None
        return RMSNorm(dim=self.head_dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        """Conditionally build per-head key RMSNorm when ``xe_kvnorm`` is set."""
        if not self.xe_kvnorm:
            return None
        return RMSNorm(dim=self.head_dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def _create_attention_performer(self, config, rngs):
        """Build dropout-free attention performer for Xerxes."""
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            requires_cache=not self.is_cross_attention,
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply optional Q/K RMSNorm when ``xe_kvnorm`` is enabled."""
        if not self.xe_kvnorm:
            return query_states, key_states, value_states
        return self.query_normalization(query_states), self.key_normalization(key_states), value_states


class XerxesSparseMoeBlock(BaseMoeModule):
    """Sparse Mixture-of-Experts block for Xerxes models."""

    def __init__(
        self,
        config: XerxesConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: None | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Xerxes Sparse MoE block."""
        assert config.swish_run is False
        super().__init__(
            config=config,
            n_routed_experts=config.num_local_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            routing_strategy=MoeRoutingStrategy.TOP_K,
            moe_hooks=MoeFusedHooks(
                normalize_gate_logits=self._routing_logits,
                refine_weights_hook=self._selected_expert_weights,
            ),
        )
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.gate = ColumnParallelLinear(
            config.hidden_size,
            config.num_local_experts,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.experts = nn.ModuleList(
            [
                XerxesMLP(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
                for _ in range(config.num_local_experts)
            ]
        )

    @staticmethod
    def _routing_logits(logits):
        """Select experts using float32 logits before softmax."""
        return logits.astype(jnp.float32)

    @staticmethod
    def _selected_expert_weights(logits):
        """Compute float32 softmax over selected top-k logits."""
        return jax.nn.softmax(logits.astype(jnp.float32), axis=-1)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> tuple[Array, Array]:
        """Apply sparse top-k MoE routing over ``self.experts``."""
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        needs_module_experts = self.config.use_scan_mlp or any(
            not hasattr(projection, "weight") or spx.quantization.rule_for(projection, "dot_general") is not None
            for expert in self.experts
            for projection in (expert.gate_up_proj, expert.down_proj)
        )
        if needs_module_experts:
            out, router_logits = self._moe_call_standard(
                hidden_state=hidden_states,
                gate_layer=self.gate,
                expert_layer=self._routed_experts,
                apply_capacity_constraint=False,
            )
        else:
            gate_up_parts = [
                expert.gate_up_proj.layout.split(
                    expert.gate_up_proj.weight.value, config=self.config, apply_sharding=False
                )
                for expert in self.experts
            ]
            out, router_logits = self.moe_call(
                hidden_state=hidden_states,
                gate_layer=self.gate,
                expert_layer=self._routed_experts,
                wi_kernel=jnp.stack([parts[0] for parts in gate_up_parts]),
                wu_kernel=jnp.stack([parts[1] for parts in gate_up_parts]),
                wd_kernel=jnp.stack([expert.down_proj.weight.value for expert in self.experts]),
                act_fn=self.experts[0].act_fn,
            )
        return out, router_logits.reshape(*hidden_states.shape[:2], self.config.num_local_experts)

    def _routed_experts(self, hidden_states, group_sizes, sorted_experts):
        """Evaluate only the selected legacy expert per token via ``lax.switch``."""
        del group_sizes
        branches = []
        for expert in self.experts:

            def run_expert(token, expert=expert):
                inputs = token[None, None, :]
                outputs = (
                    blockwise_ffn(expert, inputs, self.config.scan_mlp_chunk_size)
                    if self.config.use_scan_mlp
                    else expert(inputs)
                )
                return outputs[0, 0]

            branches.append(run_expert)

        return jax.lax.map(lambda args: jax.lax.switch(args[1], branches, args[0]), (hidden_states, sorted_experts))


class XerxesDecoderLayer(TransformerDecoderLayer):
    """Single Xerxes decoder layer supporting dense/MoE and dynamic pre vs 4-norm sandwich layouts."""

    _attn_pre_norm_attr = "input_layernorm"
    _attn_post_norm_attr = "post_attention_layernorm"
    _mlp_pre_norm_attr = "pre_feedforward_layernorm"
    _mlp_post_norm_attr = "post_feedforward_layernorm"
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _build_attention(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        """Resolve ``XerxesAttention`` dynamically from module globals."""
        return XerxesAttention(
            config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        """Resolve ``XerxesSparseMoeBlock`` or ``XerxesMLP`` dynamically from module globals."""
        del layer_idx
        mlp_block = XerxesSparseMoeBlock if config.xe_moe else XerxesMLP
        return mlp_block(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _build_norm(self, config, dtype, param_dtype, rngs, *, role):
        """Build RMSNorm or ``nn.Identity`` for pre/post FFN norms in kvnorm-dense mode."""
        del rngs
        identity = bool(config.xe_kvnorm and not config.xe_moe and not config.xe_mlpnorm)
        self.identity = identity
        if identity and role in ("mlp_pre", "mlp_post"):
            return nn.Identity()
        return RMSNorm(dim=config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype)

    def _get_norm_topology(self):
        """Select standard pre-norm when ``self.identity`` else 4-norm sandwich."""
        return "pre" if self.identity else "sandwich_4norm"

    def _resolve_norms(self):
        """Route ``post_attention_layernorm`` as pre-MLP norm in identity mode."""
        if self.identity:
            return self.input_layernorm, None, self.post_attention_layernorm, None
        return (
            self.input_layernorm,
            self.post_attention_layernorm,
            self.pre_feedforward_layernorm,
            self.post_feedforward_layernorm,
        )

    def _resolve_frequencies(self, frequencies, default_frequencies=None):
        """Use ``default_frequencies`` for local sliding-window layers."""
        return default_frequencies if self.self_attn.is_local_attn else frequencies

    def _should_scan_mlp(self) -> bool:
        """Disable ``blockwise_ffn`` on MoE layers."""
        return bool(self.config.use_scan_mlp and not self.config.xe_moe)


@register_module(TaskType.BASE_MODULE, config=XerxesConfig, model_type="xerxes")
class XerxesModel(BaseDecoderModel):
    """Xerxes decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = XerxesDecoderLayer
    _has_default_frequencies = True
    _apply_post_layer_sharding = True
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        """Compute Xerxes embedding scale factor."""
        del dtype, param_dtype, precision, rngs
        self.embedding_scale = float(1 if config.xe_kvnorm and not config.xe_mlpnorm else config.hidden_size**0.5)

    def _postprocess_embeddings(self, hidden_states, *, input_ids, inputs_embeds_provided, position_ids, mask_info):
        """Scale embeddings by ``self.embedding_scale``."""
        del input_ids, inputs_embeds_provided, position_ids, mask_info
        return hidden_states * self.embedding_scale

    @functools.cached_property
    def default_frequencies(self):
        """Compute and cache base-10000 RoPE frequencies for local sliding-window layers."""
        from easydel.infra.utils import ModuleCaches
        from easydel.layers import get_frequencies

        return ModuleCaches(
            get_frequencies(
                head_size=self.config.head_dim,
                rotary_dim=self.config.head_dim,
                max_position=self.config.granted_freq_max_position_embedding,
                base=10000,
                rope_scaling=None,
            )
        )


@register_module(TaskType.CAUSAL_LM, config=XerxesConfig, model_type="xerxes")
class XerxesForCausalLM(BaseCausalLMModule[XerxesModel, XerxesConfig]):  # type: ignore
    """Xerxes backbone + LM head with optional ``PostCross`` tanh soft-capping."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "xerxes"
    _config_class = XerxesConfig
    _base_model_class = XerxesModel

    def __init__(
        self,
        config: XerxesConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Xerxes causal LM and ``post_pross`` transform."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        identity = config.xe_kvnorm and not config.xe_moe
        self.post_pross = nn.Identity() if identity else PostCross()

    def get_lm_logit_postprocess(self) -> tp.Callable[[Array], Array] | None:
        """Capture base clipping followed by ``post_pross`` without retaining the model."""
        clip_feature = self._logit_cap_feature
        clip_cap = None if clip_feature is None else clip_feature.cap_value
        postprocess = self.post_pross
        if clip_cap is None and isinstance(postprocess, nn.Identity):
            return None

        def process_logits(logits: Array) -> Array:
            if clip_cap is not None:
                logits = jnp.clip(logits, -clip_cap, clip_cap)
            return postprocess(logits)

        return process_logits

    def compute_lm_logits(self, hidden_states: Array) -> Array:
        """Project to vocabulary logits and apply ``post_pross``."""
        return self.post_pross(super().compute_lm_logits(hidden_states))

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Trace-safe LM-head projection with ``post_pross`` soft-capping."""
        base_fn = super().make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        if isinstance(self.post_pross, nn.Identity):
            return base_fn

        def _project(hidden_states):
            return 30 * jnp.tanh(base_fn(hidden_states) / 30)

        return _project
