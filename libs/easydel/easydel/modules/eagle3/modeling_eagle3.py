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

"""EAGLE3 drafter modules (mixed token/target attention over projected target hidden states)."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from jaxtyping import Array, Bool, Float, Int
from spectrax import nn

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.spec_decode import SpecDecodeBase
from easydel.layers import ColumnParallelLinear, Embed, RMSNorm
from easydel.modules._drafting import (
    DraftAttention,
    DraftMLP,
    DraftModelOutput,
    causal_attention_mask,
    expand_attention_mask,
    extract_context_feature,
    make_position_ids,
)

from .eagle3_configuration import Eagle3Config

Eagle3ForwardOutput = DraftModelOutput


class Eagle3Attention(DraftAttention):
    """Attention for EAGLE3's concatenated token + projected-target representation (width ``2 * hidden_size``)."""

    def __init__(
        self,
        config: Eagle3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config,
            q_input_size=2 * config.hidden_size,
            kv_input_size=2 * config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )


class Eagle3DecoderLayer(spx.Module):
    """EAGLE3 refinement block: separate token/target RMSNorms, mixed self-attention, and residual SwiGLU MLP."""

    def __init__(
        self,
        config: Eagle3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        norm_kw = dict(eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.hidden_norm = RMSNorm(config.hidden_size, **norm_kw)
        self.input_layernorm = RMSNorm(config.hidden_size, **norm_kw)
        self.self_attn = Eagle3Attention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.post_attention_layernorm = RMSNorm(config.hidden_size, **norm_kw)
        self.mlp = DraftMLP(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        input_embeds: Float[Array, "batch seq hidden"],
        hidden_states: Float[Array, "batch seq hidden"],
        attention_mask: Bool[Array, "batch seq seq"] | None,
        position_ids: Int[Array, "batch seq"],
        frequencies: Float[Array, "seq head_dim"] | None = None,
    ) -> Float[Array, "batch seq hidden"]:
        """Refine projected target features under a causal EAGLE3 mask."""
        mixed_states = jnp.concatenate((self.input_layernorm(input_embeds), self.hidden_norm(hidden_states)), axis=-1)
        hidden_states = hidden_states + self.self_attn(
            mixed_states,
            mixed_states,
            attention_mask,
            q_position_ids=position_ids,
            kv_position_ids=position_ids,
            frequencies=frequencies,
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


@register_module(TaskType.BASE_MODULE, config=Eagle3Config, model_type="eagle3")
class Eagle3Model(EasyDeLBaseModule, SpecDecodeBase):
    """DeepSpec-compatible EAGLE3 draft model."""

    _task_type = TaskType.BASE_MODULE
    _model_type = "eagle3"
    _config_class = Eagle3Config
    supports_prefix_draft = True

    def _draft_logits(
        self,
        input_ids: Int[Array, "batch seq"],
        *,
        target_hidden_states: tp.Any | None,
        position_ids: Int[Array, "batch seq"] | None = None,
        target_kv_cache: tp.Any | None = None,
        attention_mask: tp.Any | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Produce EAGLE3 draft logits and hidden rows for :meth:`SpecDecodeBase.draft`."""
        del target_kv_cache
        out = self.forward(
            input_ids=input_ids,
            target_hidden_states=target_hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            return_logits=True,
        )
        return out.logits, out.hidden_states

    def __init__(
        self,
        config: Eagle3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        init = jax.nn.initializers.normal(config.initializer_range)
        linear_kw = dict(
            use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, kernel_init=init, rngs=rngs
        )
        num_layers = self.config.num_hidden_layers
        with self.assign_layer_stage(0, total_layers=num_layers):
            self.embed_tokens = Embed(
                config.vocab_size,
                config.hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                embedding_init=init,
                rngs=rngs,
            )
            self.fc = ColumnParallelLinear(
                len(config.target_layer_ids) * config.target_hidden_size, config.hidden_size, **linear_kw
            )
        self.layers = nn.ModuleList([])
        for layer_idx in range(num_layers):
            with self.assign_layer_stage(layer_idx, total_layers=num_layers):
                self.layers.append(
                    Eagle3DecoderLayer(
                        config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
                    )
                )
        with self.assign_layer_stage(num_layers - 1, total_layers=num_layers):
            self.norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
            if not bool(config.tie_word_embeddings):
                self.lm_head = ColumnParallelLinear(config.hidden_size, config.vocab_size, **linear_kw)

    def project_hidden_states(self, hidden_states: jax.Array) -> jax.Array:
        """Project pre-concatenated target features when they are not already in drafter space."""
        if int(hidden_states.shape[-1]) == len(self.config.target_layer_ids) * int(self.config.target_hidden_size):
            return self.fc(hidden_states)
        return hidden_states

    def project_target_hidden_states(self, target_hidden_states: tp.Any) -> jax.Array:
        """Extract configured target layers and project them to drafter width."""
        context = extract_context_feature(
            target_hidden_states,
            self.config.target_layer_ids,
            target_hidden_size=self.config.target_hidden_size,
            allow_embedding=False,
        )
        return self.fc(context)

    def compute_logits(self, hidden_states: jax.Array) -> jax.Array:
        """Normalize drafter states and project them to vocabulary logits."""
        hidden_states = self.norm(hidden_states)
        return (
            self.embed_tokens.attend(hidden_states)
            if bool(self.config.tie_word_embeddings)
            else self.lm_head(hidden_states)
        )

    def target_logits_only(self, target_last_hidden_states: jax.Array) -> jax.Array:
        """Project target final hidden states through the drafter vocabulary head."""
        if int(target_last_hidden_states.shape[-1]) != int(self.config.hidden_size):
            raise ValueError("EAGLE3 target logits require target hidden width to match `hidden_size`.")
        return (
            self.embed_tokens.attend(target_last_hidden_states)
            if bool(self.config.tie_word_embeddings)
            else self.lm_head(target_last_hidden_states)
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"] | None = None,
        input_ids: Int[Array, "batch seq"] | None = None,
        input_embeds: Float[Array, "batch seq hidden"] | None = None,
        target_hidden_states: tp.Any | None = None,
        position_ids: Int[Array, "batch seq"] | None = None,
        attention_mask: Bool[Array, "batch seq"] | Bool[Array, "batch seq seq"] | None = None,
        target_last_hidden_states: Float[Array, "batch seq hidden"] | None = None,
        target_last_hidden_state: Float[Array, "batch seq hidden"] | None = None,
        target_logits_only: bool = False,
        return_logits: bool = False,
        **kwargs,
    ) -> Float[Array, "batch seq hidden"] | Eagle3ForwardOutput | jax.Array:
        """Run an EAGLE3 forward pass returning drafter hidden states or :class:`Eagle3ForwardOutput`."""
        del kwargs
        target_last = target_last_hidden_states if target_last_hidden_states is not None else target_last_hidden_state
        if target_logits_only:
            if target_last is None:
                raise ValueError("`target_last_hidden_states` is required when `target_logits_only=True`.")
            return self.target_logits_only(target_last)
        if hidden_states is None:
            if target_hidden_states is None:
                raise ValueError("Eagle3Model requires `hidden_states` or `target_hidden_states`.")
            hidden_states = self.project_target_hidden_states(target_hidden_states)
        else:
            hidden_states = self.project_hidden_states(hidden_states)
        if input_embeds is None:
            if input_ids is None:
                raise ValueError("Eagle3Model requires `input_ids` or `input_embeds`.")
            input_embeds = self.embed_tokens(input_ids.astype(jnp.int32))
        if position_ids is None:
            position_ids = make_position_ids(input_ids=input_ids, inputs_embeds=input_embeds)

        batch_size, seq_len = hidden_states.shape[:2]
        mask = causal_attention_mask(batch_size, seq_len, seq_len)
        pad_mask = expand_attention_mask(attention_mask, q_len=seq_len, kv_len=seq_len)
        if pad_mask is not None:
            mask = mask & pad_mask
        frequencies = self.config.get_basic_frequencies()
        for layer in self.layers:
            hidden_states = tp.cast(jax.Array, layer(input_embeds, hidden_states, mask, position_ids, frequencies))
        if not return_logits:
            return hidden_states
        draft_logits = self.compute_logits(hidden_states)
        return Eagle3ForwardOutput(
            hidden_states=hidden_states,
            draft_logits=draft_logits,
            logits=draft_logits,
            target_logits=self.target_logits_only(target_last) if target_last is not None else None,
        )

    def compute_mtp_chain(
        self, outputs: Eagle3ForwardOutput, input_ids: jax.Array, n_steps: int, attention_mask: jax.Array | None = None
    ) -> jax.Array:
        """Build a teacher-forced multi-token draft-logit chain shaped ``[n_steps, batch, seq, vocab]``."""
        del input_ids, attention_mask
        logits = outputs.draft_logits if outputs.draft_logits is not None else outputs.logits
        if logits is None:
            raise ValueError("`outputs` must contain draft logits.")
        return jnp.stack(
            [
                logits
                if offset == 0
                else jnp.concatenate(
                    (
                        logits[:, offset:, :],
                        jnp.broadcast_to(logits[:, -1:, :], (logits.shape[0], offset, logits.shape[-1])),
                    ),
                    axis=1,
                )
                for offset in range(int(n_steps))
            ],
            axis=0,
        )


__all__ = ("Eagle3Attention", "Eagle3DecoderLayer", "Eagle3ForwardOutput", "Eagle3Model")
