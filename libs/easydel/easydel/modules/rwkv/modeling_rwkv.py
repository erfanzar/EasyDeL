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

"""RWKV (Receptance-Weighted Key-Value) recurrent language model implementation."""

import math
import typing as tp
from functools import partial

import jax
import jax.lax
import spectrax as spx
from eformer.pytree import auto_pytree
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, ModelOutput
from easydel.infra.utils import ArrayParam
from easydel.layers import ColumnParallelLinear, Embed, RowParallelLinear
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel
from easydel.operations import resolve_operation

from .rwkv_configuration import RwkvConfig as RwkvConfig


@auto_pytree
class RwkvOutput(ModelOutput):
    """Output container for the base RWKV model with recurrent state."""

    last_hidden_state: Array = None
    state: tuple[Array, ...] | None = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None


@auto_pytree
class RwkvCausalLMOutput(ModelOutput):
    """Causal LM output including logits and recurrent state for RWKV."""

    loss: Array | None = None
    logits: Array | None = None
    state: list[Array] | None = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None
    last_hidden_state: Array | None = None


def init_state(hidden_size: int, batch_size: int | None = None, attention_hidden_size: int | None = None):
    """Create zeroed RWKV recurrent state tensors ``(time_mix_state, channel_mix_state)``."""
    attention_hidden_size = hidden_size if attention_hidden_size is None else attention_hidden_size
    leading_shape = () if batch_size is None else (batch_size,)
    zeros = jnp.zeros((*leading_shape, hidden_size))
    accumulators = jnp.zeros((*leading_shape, attention_hidden_size), dtype=jnp.float32)
    min_values = jnp.full((*leading_shape, attention_hidden_size), -1e38, dtype=jnp.float32)
    return (zeros, accumulators, accumulators, min_values), zeros


def _init_global_state(config, batch_size, dtype=jnp.float32):
    """Allocate per-layer previous-hidden states and fp32 WKV accumulators."""
    num_layers = int(getattr(config, "num_cache_layers", config.num_hidden_layers))
    state = [
        jnp.zeros(
            (batch_size, config.hidden_size if i < 2 else config.attention_hidden_size, num_layers),
            dtype=dtype if i < 2 else jnp.float32,
        )
        for i in range(5)
    ]
    state[4] = state[4] - 1e30
    return state


def rwkv_linear_attention(time_decay, time_first, key, value, state=None, return_state=False):
    """RWKV-4 WKV linear-attention recurrence backed by the registered ``"rwkv4"`` operation."""
    rwkv4_op = resolve_operation("rwkv4", runtime_dtype=key.dtype)
    packed_state = None if state is None else jnp.stack(tuple(state), axis=1)
    output, final_state = rwkv4_op(
        jnp.asarray(time_decay).reshape(-1),
        jnp.asarray(time_first).reshape(-1),
        key,
        value,
        packed_state,
        return_state=True,
    )
    out_state = (
        [final_state[:, 0, :], final_state[:, 1, :], final_state[:, 2, :]]
        if (return_state or state is not None)
        else None
    )
    return output.astype(key.dtype), out_state


def _bound_param(value: Array, dtype: jnp.dtype) -> ArrayParam:
    return ArrayParam.bound(shape=value.shape, dtype=dtype, init_method="zeros", key=None, value=value.astype(dtype))


class RwkvSelfAttention(spx.Module):
    """RWKV time-mixing block with per-channel exponential decay."""

    def __init__(
        self,
        config: RwkvConfig,
        layer_id: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        self.config = config
        self.layer_id = layer_id
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        num_hidden_layers = config.num_hidden_layers
        hidden_size = config.hidden_size
        attention_hidden_size = config.attention_hidden_size if config.attention_hidden_size is not None else hidden_size
        self.attention_hidden_size = attention_hidden_size

        ratio_0_to_1 = layer_id / (num_hidden_layers - 1)
        ratio_1_to_almost_0 = 1.0 - (layer_id / num_hidden_layers)
        zigzag = 0.5 * (jnp.arange(1, attention_hidden_size + 1) % 3 - 1)
        time_first = jnp.full((attention_hidden_size,), math.log(0.3), dtype=jnp.float32) + zigzag.astype(jnp.float32)
        h = jnp.arange(attention_hidden_size, dtype=jnp.float32)
        time_decay = -5 + 8 * (h / (attention_hidden_size - 1)) ** (0.7 + 1.3 * ratio_0_to_1)
        x = jnp.arange(hidden_size) / hidden_size

        time_mix_key = jnp.power(x, ratio_1_to_almost_0)
        self.time_decay = _bound_param(time_decay, jnp.float32)
        self.time_first = _bound_param(time_first, jnp.float32)
        self.time_mix_key = _bound_param(time_mix_key, self.param_dtype)
        self.time_mix_value = _bound_param(time_mix_key + 0.3 * ratio_0_to_1, self.param_dtype)
        self.time_mix_receptance = _bound_param(jnp.power(x, 0.5 * ratio_1_to_almost_0), self.param_dtype)

        common = dict(use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.key = ColumnParallelLinear(hidden_size, attention_hidden_size, **common)
        self.value = ColumnParallelLinear(hidden_size, attention_hidden_size, **common)
        self.receptance = RowParallelLinear(hidden_size, attention_hidden_size, **common)
        self.output = RowParallelLinear(attention_hidden_size, hidden_size, **common)

    def forward(self, hidden: Array, state: tuple[Array, Array, Array, Array]):
        """Apply RWKV time mixing and WKV recurrence."""
        sx, aa, bb, pp = state
        c_x = jnp.concatenate((jnp.expand_dims(sx, 1), hidden[:, :-1, :]), axis=1)
        tmk = self.time_mix_key.value.reshape(1, 1, -1)
        tmv = self.time_mix_value.value.reshape(1, 1, -1)
        tmr = self.time_mix_receptance.value.reshape(1, 1, -1)
        receptance_state = checkpoint_name(
            jax.nn.sigmoid(self.receptance(hidden * tmr + c_x * (1 - tmr))), "attn_receptance"
        )
        key_states = checkpoint_name(self.key(hidden * tmk + c_x * (1 - tmk)), "attn_key")
        value_states = checkpoint_name(self.value(hidden * tmv + c_x * (1 - tmv)), "attn_value")

        rwkv4_op = resolve_operation("rwkv4", self.config, runtime_dtype=self.dtype)
        c_x, next_packed = rwkv4_op(
            self.time_decay.value.reshape(-1),
            self.time_first.value.reshape(-1),
            key_states,
            value_states,
            jnp.stack((aa, bb, pp), axis=1),
            return_state=True,
        )
        attn_prod = receptance_state * c_x.astype(receptance_state.dtype)
        if self.config.use_sharding_constraint:
            attn_prod = apply_logical_sharding(
                attn_prod,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        out = checkpoint_name(self.output(attn_prod), "attn_output")
        return out, (hidden[:, -1, :], next_packed[:, 0, :], next_packed[:, 1, :], next_packed[:, 2, :])


class RwkvFeedForward(spx.Module):
    """RWKV channel-mixing feedforward block with receptance gating and squared ReLU."""

    def __init__(
        self,
        config: RwkvConfig,
        layer_id: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        self.config = config
        self.layer_id = layer_id
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size if config.intermediate_size is not None else 4 * hidden_size

        time_mix = jnp.power(jnp.arange(hidden_size) / hidden_size, 1.0 - (layer_id / config.num_hidden_layers))
        self.time_mix_key = _bound_param(time_mix, self.param_dtype)
        self.time_mix_receptance = _bound_param(time_mix, self.param_dtype)

        common = dict(use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.key = ColumnParallelLinear(hidden_size, intermediate_size, **common)
        self.receptance = RowParallelLinear(hidden_size, hidden_size, **common)
        self.value = ColumnParallelLinear(intermediate_size, hidden_size, **common)

    def forward(self, hidden, state):
        """Apply channel mixing and return ``(output, last_hidden)``."""
        sx = jnp.concatenate((jnp.expand_dims(state, 1), hidden[:, :-1, :]), axis=1)
        tmk = self.time_mix_key.value.reshape(1, 1, -1)
        tmr = self.time_mix_receptance.value.reshape(1, 1, -1)
        r = checkpoint_name(jax.nn.sigmoid(self.receptance(hidden * tmr + sx * (1 - tmr))), "mlp_gate")
        k = checkpoint_name(jnp.square(jax.nn.relu(self.key(hidden * tmk + sx * (1 - tmk)))), "mlp_up")
        output = checkpoint_name(r * self.value(k), "mlp_output")
        if self.config.use_sharding_constraint:
            output = apply_logical_sharding(
                output,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        return output, hidden[:, -1, :]


class SingleStandRwkvBlock(spx.Module):
    """Single pre-norm RWKV block combining time mixing and channel mixing."""

    def __init__(
        self,
        config: RwkvConfig,
        layer_id: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        rngs: spx.Rngs = None,
    ) -> None:
        self.config = config
        self.layer_id = layer_id
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs

        ln_kwargs = dict(epsilon=config.layer_norm_epsilon, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        if layer_id == 0:
            self.pre_ln = LayerNorm(config.hidden_size, **ln_kwargs)
        self.ln1 = LayerNorm(config.hidden_size, **ln_kwargs)
        self.ln2 = LayerNorm(config.hidden_size, **ln_kwargs)
        common = dict(
            config=config, layer_id=layer_id, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.attention = RwkvSelfAttention(**common)
        self.feed_forward = RwkvFeedForward(**common)

    def forward(self, hidden, state=None, use_cache: bool = False, output_attentions: bool = False, rescale_factor=1.0):
        """Run pre-norm time mixing and channel mixing with optional inference rescaling."""
        del use_cache
        uses_global_state = isinstance(state, list)
        if state is None:
            state = init_state(
                self.config.hidden_size,
                batch_size=hidden.shape[0],
                attention_hidden_size=self.config.attention_hidden_size,
            )

        if uses_global_state:
            ffd_state = state[0][:, :, self.layer_id]
            self_state = tuple(state[i][:, :, self.layer_id] for i in range(1, 5))
        else:
            self_state, ffd_state = state

        if self.layer_id == 0:
            hidden = self.pre_ln(hidden)

        attention, self_state = self.attention(self.ln1(hidden), state=self_state)
        attention = attention / rescale_factor
        hidden = checkpoint_name(hidden + attention, "residual")

        feed_forward, ffd_state = self.feed_forward(self.ln2(hidden), state=ffd_state)
        hidden = checkpoint_name(hidden + feed_forward / rescale_factor, "layer_output")
        if self.config.use_sharding_constraint:
            hidden = apply_logical_sharding(
                hidden,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )

        next_state = (
            [
                previous.at[:, :, self.layer_id].set(current)
                for previous, current in zip(state, (ffd_state, *self_state), strict=True)
            ]
            if uses_global_state
            else (self_state, ffd_state)
        )
        return hidden, next_state, (attention if output_attentions else None)


RwkvBlock = SingleStandRwkvBlock


@register_module(TaskType.BASE_MODULE, config=RwkvConfig, model_type="rwkv")
class RwkvModel(BaseDecoderModel):
    """RWKV recurrent base model (always initialized in float32 for WKV stability)."""

    _layer_class = RwkvBlock
    _embed_attr = "embeddings"
    _layers_attr = "blocks"
    _norm_attr = "ln_out"

    def __init__(
        self,
        config: RwkvConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        del dtype, param_dtype
        super().__init__(config=config, dtype=jnp.float32, param_dtype=jnp.float32, precision=precision, rngs=rngs)

    def _build_embedding(self, config, dtype, param_dtype, rngs):
        return Embed(config.vocab_size, config.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def _build_layer(self, layer_block, config, layer_idx, dtype, param_dtype, precision, rngs):
        return layer_block(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, layer_id=layer_idx, rngs=rngs
        )

    def _build_norm(self, config, dtype, param_dtype, rngs):
        return LayerNorm(config.hidden_size, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        del config, dtype, param_dtype, precision, rngs
        self.layers_are_rescaled = False
        self.deterministic = True

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        state: list[Array] | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> tuple | RwkvOutput:
        """Forward pass through the RWKV block stack."""
        del attention_mask
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else (self.config.use_cache if self.deterministic else False)

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embeddings(input_ids), "embeddings")
        if use_cache and state is None:
            state = _init_global_state(self.config, inputs_embeds.shape[0], inputs_embeds.dtype)

        hidden_states = inputs_embeds
        all_hidden_states = ()
        all_self_attentions = ()
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            extra=self.config.is_looped,
        )

        if self.config.is_looped:
            slot_states = (
                [
                    (tuple(state[i][:, :, slot] for i in range(1, 5)), state[0][:, :, slot])
                    for slot in range(self.config.num_cache_layers)
                ]
                if state is not None
                else None
            )

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                if shared_global_kv is not None or return_shared_kv:
                    raise NotImplementedError(
                        "RwkvModel does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                h_out, next_state, attentions = block(
                    h, state=cache_view, use_cache=use_cache, output_attentions=output_attentions, rescale_factor=1.0
                )
                return DecoderLayerOutput(
                    hidden_states=h_out,
                    attention_weight=attentions,
                    cache_view=next_state if cache_view is not None else None,
                )

            hidden_states, all_hidden_states, all_self_attentions, _ = self._run_looped_layers(
                layers=self.blocks,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                cache_views=slot_states,
                past_key_values=None,
                trace_layers=trace_layers,
                can_scan=slot_states is None,
                scan_scope="text",
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
            )
            if slot_states is not None:
                state = [
                    jnp.stack([s[1] for s in slot_states], axis=-1),
                    *(jnp.stack([s[0][i] for s in slot_states], axis=-1) for i in range(4)),
                ]
        else:

            def _layer_loop(block, carry):
                hs, layer_state, all_hs, all_attn, idx = carry
                rescale_factor = (
                    jnp.exp2(jnp.asarray(idx // self.config.rescale_every, dtype=hs.dtype))
                    if self.layers_are_rescaled and self.config.rescale_every > 0
                    else 1.0
                )
                with self._layer_stage_context(idx, layers=self.blocks):
                    hs, next_state, attentions = block(
                        hs,
                        state=layer_state,
                        use_cache=use_cache,
                        output_attentions=output_attentions,
                        rescale_factor=rescale_factor,
                    )
                if self.layers_are_rescaled and self.config.rescale_every > 0:
                    hs = jnp.where((idx + 1) % self.config.rescale_every == 0, hs / 2, hs)
                hs = self._mark_layer_stage_boundary(hs, idx, layers=self.blocks)
                if output_hidden_states:
                    all_hs = (*all_hs, hs)
                if output_attentions:
                    all_attn = (*all_attn, attentions)
                return hs, (next_state if layer_state is not None else None), all_hs, all_attn, idx + 1

            hidden_states, state, all_hidden_states, all_self_attentions, _ = self.blocks.scan(
                _layer_loop,
                (hidden_states, state, all_hidden_states, all_self_attentions, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )

        hidden_states = checkpoint_name(self.ln_out(hidden_states), "model_output")
        if output_hidden_states:
            all_hidden_states = (*all_hidden_states, hidden_states)

        return RwkvOutput(
            last_hidden_state=hidden_states,
            state=state,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
        )

    def train(self, mode: bool = True):
        self.rescale_layers(not mode)
        return super().train(mode)

    def rescale_layers(self, rescaled: bool = True) -> None:
        """Toggle inference activation rescaling without mutating checkpoint weights."""
        self.layers_are_rescaled = bool(rescaled) and self.config.rescale_every > 0


@register_module(TaskType.CAUSAL_LM, config=RwkvConfig, model_type="rwkv")
class RwkvForCausalLM(BaseCausalLMModule[RwkvModel, RwkvConfig]):  # type: ignore
    """RWKV model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "rwkv"
    _config_class = RwkvConfig

    def __init__(
        self,
        config: RwkvConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        del dtype, param_dtype
        super().__init__(
            config=config,
            base_model_class=RwkvModel,
            base_model_name="rwkv",
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=precision,
            rngs=rngs,
            lm_head_name="head",
            lm_head_bias=False,
        )

    @property
    def transform_fn(self):
        """State-dict conversion keeping ``time_decay`` and ``time_first`` in float32."""
        from easydel.layers import BaseMoeModule, ParallelMoELinear
        from easydel.utils import traversals
        from easydel.utils.parameters_transformation import StateDictConverter

        embedding_path = [".".join(tuple(map(str, pa))) for pa, _ in traversals.iter_module_search(self, Embed)]
        layernorm_path = [".".join(tuple(map(str, pa))) for pa, _ in traversals.iter_module_search(self, LayerNorm)]
        moe_path = [".".join(tuple(map(str, pa))) for pa, _ in traversals.iter_module_search(self, ParallelMoELinear)]
        moe_block_path = [".".join(tuple(map(str, pa))) for pa, _ in traversals.iter_module_search(self, BaseMoeModule)]

        def _keep_fp32(array: Array, key: tuple):
            return array.astype(jnp.float32) if key and key[-1] in {"time_decay", "time_first"} else array

        return partial(
            StateDictConverter.huggingface_to_easydel,
            embedding_layer_names=embedding_path,
            layernorm_names=layernorm_path,
            moe_names=list({n.split(".")[-1] for n in moe_path}),
            moe_block_names=list({n.split(".")[-1] for n in moe_block_path}),
            moe_block_path=moe_block_path,
            moe_path=moe_path,
            dtype=self.param_dtype,
            shard_fns=self._shard_fns,
            reform_param=self._get_reform_param(),
            callback=_keep_fp32,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        shardings: int | None = None,
        attention_mask: Array | None = None,
        token_type_ids: Array | None = None,
        mask_info=None,
        state: list[Array] | None = None,
        inputs_embeds: Array | None = None,
        **kwargs,
    ) -> dict[str, tp.Any]:
        del max_length, pad_token_id, starts, shardings, token_type_ids, mask_info, inputs_embeds, kwargs
        if state is None:
            state = _init_global_state(self.config, input_ids.shape[0], self.dtype)
        model_inputs: dict[str, tp.Any] = {"state": state}
        if attention_mask is not None:
            model_inputs["attention_mask"] = attention_mask
        return model_inputs

    def update_inputs_for_generation(
        self, model_outputs: RwkvCausalLMOutput, model_kwargs: dict[str, tp.Any]
    ) -> dict[str, tp.Any]:
        model_kwargs["state"] = model_outputs.state
        return model_kwargs

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        state: list[Array] | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        apply_lm_head: bool = True,
    ) -> tuple | RwkvCausalLMOutput:
        """Forward pass for causal language modeling."""
        del attention_mask, output_router_logits
        rwkv_outputs = self.rwkv(
            input_ids,
            inputs_embeds=inputs_embeds,
            state=state,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = rwkv_outputs[0]
        return RwkvCausalLMOutput(
            logits=self.compute_lm_logits(hidden_states) if apply_lm_head else None,
            state=rwkv_outputs.state,
            hidden_states=rwkv_outputs.hidden_states,
            attentions=rwkv_outputs.attentions,
            last_hidden_state=hidden_states,
        )

    def get_lm_head(self):
        return self.head

    def get_embedding(self):
        return self.rwkv.get_embedding()

    def get_decoder(self):
        return self.rwkv
