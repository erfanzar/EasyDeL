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

"""DSpark block-drafter modules with optional low-rank Markov and acceptance-confidence heads."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from jaxtyping import Array, Bool, Float, Int
from spectrax import nn

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info
from easydel.infra.spec_decode import SpecDecodeBase
from easydel.layers import ColumnParallelLinear, Embed, RMSNorm
from easydel.modules._drafting import (
    AcceptRatePredictor,
    DraftAttention,
    DraftMLP,
    DraftModelOutput,
    build_eval_mask,
    build_markov_head,
    causal_attention_mask,
    create_dspark_attention_mask,
    create_noise_ids,
    expand_attention_mask,
    extract_context_feature,
    gather_sequence,
    make_position_ids,
    sample_anchor_positions,
)

from .dspark_configuration import DSparkConfig

DSparkForwardOutput = DraftModelOutput


class DSparkAttention(DraftAttention):
    """Cross/block attention used by DSpark and DFlash block drafters."""

    def __init__(
        self,
        config: DSparkConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config,
            q_input_size=config.hidden_size,
            kv_input_size=config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )


class DSparkDecoderLayer(spx.Module):
    """DSpark block-refinement layer: target-context cross/block self-attention + residual SwiGLU MLP."""

    def __init__(
        self,
        config: DSparkConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        norm_kw = dict(eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.input_layernorm = RMSNorm(config.hidden_size, **norm_kw)
        self.self_attn = DSparkAttention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.post_attention_layernorm = RMSNorm(config.hidden_size, **norm_kw)
        self.mlp = DraftMLP(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        target_hidden_states: Float[Array, "batch ctx hidden"],
        attention_mask: Bool[Array, "batch seq ctx_seq"] | None,
        q_position_ids: Int[Array, "batch seq"],
        kv_position_ids: Int[Array, "batch ctx_seq"],
        frequencies: Float[Array, "seq head_dim"] | None = None,
    ) -> Float[Array, "batch seq hidden"]:
        """Refine draft-block states against projected target context."""
        normed = self.input_layernorm(hidden_states)
        hidden_states = hidden_states + self.self_attn(
            normed,
            jnp.concatenate((target_hidden_states, normed), axis=1),
            attention_mask,
            q_position_ids=q_position_ids,
            kv_position_ids=kv_position_ids,
            frequencies=frequencies,
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


def _copy_array_value(dst: tp.Any, src_value: tp.Any, *, name: str) -> None:
    """Copy an array into a SpectraX parameter with an early shape check (no aliasing on same dtype)."""
    if not hasattr(dst, "value"):
        raise TypeError(f"{name} must be a SpectraX-style parameter with a `.value` attribute.")
    if tuple(dst.value.shape) != tuple(src_value.shape):
        raise ValueError(
            f"{name} shape mismatch: DSpark has {tuple(dst.value.shape)}, target has {tuple(src_value.shape)}."
        )
    new_value = src_value.astype(dst.value.dtype)
    dst.value = jax.jit(lambda a: a)(src_value) if new_value is src_value else new_value


def _target_vocab_io(target_model: tp.Any) -> tuple[tp.Any, tp.Any]:
    """Return ``(embeddings, lm_head)`` from ``target_model`` (``lm_head`` is ``None`` when headless)."""
    get_embeddings = getattr(target_model, "get_input_embeddings", None)
    if not callable(get_embeddings):
        get_embeddings = getattr(target_model, "get_embedding", None)
    get_lm_head = getattr(target_model, "get_lm_head", None)
    if not callable(get_embeddings) or not callable(get_lm_head):
        raise TypeError("Target model must expose `get_input_embeddings`/`get_embedding` and `get_lm_head`.")
    try:
        target_lm_head = get_lm_head()
    except NotImplementedError:
        target_lm_head = None
    return get_embeddings(), target_lm_head


def _config_tie_flag(config: tp.Any) -> bool | None:
    if config is None:
        return None
    for key in ("tie_word_embeddings", "use_lm_head", "share_input_output_layers"):
        if hasattr(config, key):
            return bool(getattr(config, key))
    return None


def _target_ties_word_embeddings(target_model: tp.Any, target_embeddings: tp.Any, target_lm_head: tp.Any) -> bool:
    """Return whether ``target_model`` projects logits with ``embed_tokens.T`` instead of its ``lm_head``."""
    head_weight = getattr(target_lm_head, "weight", None) if target_lm_head is not None else None
    if head_weight is None or head_weight is target_embeddings.weight:
        return True
    resolver = getattr(target_model, "_tie_embeddings_enabled", None)
    if callable(resolver):
        return bool(resolver())
    config = getattr(target_model, "config", None)
    flag = _config_tie_flag(config)
    return bool(_config_tie_flag(getattr(config, "text_config", None)) if flag is None else flag)


def _assert_exact_cast(got: tp.Any, want: tp.Any, *, what: str) -> None:
    want = want.astype(got.dtype)
    if tuple(got.shape) != tuple(want.shape) or not bool(jnp.array_equal(got, want)):
        raise RuntimeError(f"DSpark vocab IO mismatch: {what} is not an exact cast of the target's.")


def _check_vocab_io_against_target(drafter: tp.Any, target_model: tp.Any) -> None:
    """Verify the drafter's embedding and (untied) LM head match the target's vocab IO."""
    target_embeddings, target_lm_head = _target_vocab_io(target_model)
    embed_value = target_embeddings.weight.value
    _assert_exact_cast(drafter.embed_tokens.weight.value, embed_value, what="embed_tokens")
    if bool(drafter.config.tie_word_embeddings):
        return
    head = drafter.lm_head.weight.value
    if _target_ties_word_embeddings(target_model, target_embeddings, target_lm_head):
        _assert_exact_cast(head, embed_value.T, what="lm_head (vs target embed_tokens.T)")
    else:
        _assert_exact_cast(head, target_lm_head.weight.value, what="lm_head")


@register_module(TaskType.BASE_MODULE, config=DSparkConfig, model_type="dspark")
class DSparkModel(EasyDeLBaseModule, SpecDecodeBase):
    """DeepSpec-compatible DSpark block drafter (also base for :class:`DFlashModel`)."""

    _task_type = TaskType.BASE_MODULE
    _model_type = "dspark"
    _config_class = DSparkConfig
    block_draft = True

    def _draft_logits(
        self,
        input_ids: Int[Array, "batch seq"],
        *,
        target_hidden_states: tp.Any | None,
        position_ids: Int[Array, "batch seq"] | None = None,
        target_kv_cache: tp.Any | None = None,
        attention_mask: tp.Any | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Produce DSpark single-anchor block-draft logits and hidden rows for :meth:`SpecDecodeBase.draft`."""
        del position_ids, target_kv_cache, attention_mask
        context = self.project_target_hidden_states(target_hidden_states)
        batch_size, num_context = context.shape[:2]
        input_ids = jnp.asarray(input_ids, dtype=jnp.int32)
        num_prev = int(input_ids.shape[1])
        num_rows = max(int(self.config.block_size), num_prev)
        noise_ids = (
            jnp.full((batch_size, num_rows), int(self.config.mask_token_id), dtype=jnp.int32)
            .at[:, 0]
            .set(input_ids[:, 0])
        )
        context_position_ids = make_position_ids(inputs_embeds=context)
        draft_position_ids = jnp.broadcast_to(
            num_context + jnp.arange(num_rows, dtype=jnp.int32)[None, :], (batch_size, num_rows)
        )
        hidden_states = self._forward_backbone(
            noise_embedding=self.embed_tokens(noise_ids),
            target_hidden_states=context,
            attention_mask=None,
            q_position_ids=draft_position_ids,
            kv_position_ids=jnp.concatenate((context_position_ids, draft_position_ids), axis=1),
        )[:, :num_prev]
        logits = self.compute_logits(hidden_states)
        if self.markov_head is not None:
            logits = self.markov_head.apply_logits(
                logits[:, None], token_ids=input_ids[:, None], hidden_states=hidden_states[:, None]
            )[:, 0]
        return logits, hidden_states

    def __init__(
        self,
        config: DSparkConfig,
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
            self.hidden_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
        self.layers = nn.ModuleList([])
        for layer_idx in range(num_layers):
            with self.assign_layer_stage(layer_idx, total_layers=num_layers):
                self.layers.append(
                    DSparkDecoderLayer(
                        config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
                    )
                )
        with self.assign_layer_stage(num_layers - 1, total_layers=num_layers):
            self.norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
            if not bool(config.tie_word_embeddings):
                self.lm_head = ColumnParallelLinear(config.hidden_size, config.vocab_size, **linear_kw)
        self.markov_head = build_markov_head(config, dtype, param_dtype, precision, rngs)
        self.confidence_head = (
            AcceptRatePredictor(
                config.hidden_size + (config.markov_rank if config.confidence_head_with_markov else 0),
                config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
            if bool(config.enable_confidence_head)
            else None
        )

    @property
    def trainable_selector(self) -> spx.SelectorSugar:
        """Return the DSpark trainable selector, optionally freezing copied IO weights."""
        selector = spx.select().variables("parameters")
        if bool(getattr(self.config, "freeze_embeddings_and_lm_head", False)):
            selector = selector - spx.select().variables("parameters").at_path("embed_tokens.**", "lm_head.**")
        return selector

    @staticmethod
    def _copy_parameter_value(dst: tp.Any, src: tp.Any, *, name: str) -> None:
        if not hasattr(dst, "value") or not hasattr(src, "value"):
            raise TypeError(f"{name} must be a SpectraX-style parameter with a `.value` attribute.")
        _copy_array_value(dst, src.value, name=name)

    def initialize_embeddings_and_head_from_target(self, target_model: tp.Any) -> None:
        """Initialize DSpark token embeddings and LM head from a frozen target model and verify."""
        target_embeddings, target_lm_head = _target_vocab_io(target_model)
        _copy_array_value(self.embed_tokens.weight, target_embeddings.weight.value, name="embed_tokens.weight")
        if not bool(self.config.tie_word_embeddings):
            src_head = (
                target_embeddings.weight.value.T
                if _target_ties_word_embeddings(target_model, target_embeddings, target_lm_head)
                else target_lm_head.weight.value
            )
            _copy_array_value(self.lm_head.weight, src_head, name="lm_head.weight")
        _check_vocab_io_against_target(self, target_model)

    def check_embeddings_and_head_against_target(self, target_model: tp.Any) -> None:
        """Verify the drafter's vocab IO is an exact cast of the target's."""
        _check_vocab_io_against_target(self, target_model)

    def project_target_hidden_states(self, target_hidden_states: tp.Any) -> jax.Array:
        """Extract configured target layers and project them into DSpark hidden space."""
        context = extract_context_feature(
            target_hidden_states,
            self.config.target_layer_ids,
            target_hidden_size=self.config.target_hidden_size,
            allow_embedding=True,
        )
        return self.hidden_norm(self.fc(context))

    def compute_logits(self, hidden_states: jax.Array) -> jax.Array:
        """Project drafter hidden states to vocabulary logits."""
        return (
            self.embed_tokens.attend(hidden_states)
            if bool(self.config.tie_word_embeddings)
            else self.lm_head(hidden_states)
        )

    def _target_logits(self, target_last_hidden_states: jax.Array) -> jax.Array:
        if int(target_last_hidden_states.shape[-1]) != int(self.config.hidden_size):
            raise ValueError("DSpark target logits require target hidden width to match `hidden_size`.")
        return self.compute_logits(target_last_hidden_states)

    def predict_confidence_step(
        self, hidden_states: jax.Array, prev_token_ids: jax.Array | None = None
    ) -> jax.Array | None:
        """Predict per-position acceptance confidence logits when enabled."""
        if self.confidence_head is None:
            return None
        features = hidden_states
        if self.config.confidence_head_with_markov:
            if self.markov_head is None or prev_token_ids is None:
                raise ValueError("confidence_head_with_markov requires markov_head and prev_token_ids.")
            features = jnp.concatenate(
                (hidden_states, self.markov_head.get_prev_embeddings(prev_token_ids).astype(hidden_states.dtype)),
                axis=-1,
            )
        return tp.cast(jax.Array, self.confidence_head(features))

    def _forward_backbone(
        self,
        *,
        noise_embedding: jax.Array,
        target_hidden_states: jax.Array,
        attention_mask: jax.Array | None,
        q_position_ids: jax.Array,
        kv_position_ids: jax.Array,
    ) -> jax.Array:
        hidden_states = noise_embedding
        frequencies = self.config.get_basic_frequencies()
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden_states=target_hidden_states,
                attention_mask=attention_mask,
                q_position_ids=q_position_ids,
                kv_position_ids=kv_position_ids,
                frequencies=frequencies,
            )
        return self.norm(hidden_states)

    def _full_sequence_forward(
        self, input_ids: jax.Array, target_hidden_states: jax.Array, attention_mask: jax.Array | None
    ) -> DSparkForwardOutput:
        hidden_states = self.embed_tokens(input_ids.astype(jnp.int32))
        batch_size, seq_len = input_ids.shape
        context_position_ids = make_position_ids(inputs_embeds=target_hidden_states)
        draft_position_ids = make_position_ids(input_ids=input_ids)
        kv_position_ids = jnp.concatenate((context_position_ids, draft_position_ids), axis=1)
        mask = jnp.concatenate(
            (
                causal_attention_mask(batch_size, seq_len, target_hidden_states.shape[1]),
                causal_attention_mask(batch_size, seq_len, seq_len),
            ),
            axis=-1,
        )
        if attention_mask is not None:
            mask = mask & jnp.concatenate(
                (
                    expand_attention_mask(attention_mask, q_len=seq_len, kv_len=target_hidden_states.shape[1]),
                    expand_attention_mask(attention_mask, q_len=seq_len, kv_len=seq_len),
                ),
                axis=-1,
            )
        hidden_states = self._forward_backbone(
            noise_embedding=hidden_states,
            target_hidden_states=target_hidden_states,
            attention_mask=mask,
            q_position_ids=draft_position_ids,
            kv_position_ids=kv_position_ids,
        )
        draft_logits = self.compute_logits(hidden_states)
        if self.markov_head is not None:
            draft_logits = self.markov_head.apply_logits(draft_logits, token_ids=input_ids, hidden_states=hidden_states)
        return DSparkForwardOutput(
            hidden_states=hidden_states,
            draft_logits=draft_logits,
            logits=draft_logits,
            confidence_logits=self.predict_confidence_step(hidden_states, input_ids),
        )

    def _block_forward(
        self,
        input_ids: jax.Array,
        target_hidden_states: jax.Array,
        loss_mask: jax.Array,
        target_last_hidden_states: jax.Array | None,
        target_logits: jax.Array | None,
        anchor_positions: jax.Array | None,
        block_keep_mask: jax.Array | None,
        segment_ids: jax.Array | None = None,
    ) -> DSparkForwardOutput:
        if anchor_positions is None:
            anchor_positions, sampled_keep = sample_anchor_positions(loss_mask, num_anchors=self.config.num_anchors)
            block_keep_mask = sampled_keep if block_keep_mask is None else block_keep_mask
        if block_keep_mask is None:
            block_keep_mask = anchor_positions < (input_ids.shape[1] - 1)
        noise_ids = create_noise_ids(
            input_ids,
            anchor_positions,
            block_keep_mask,
            mask_token_id=self.config.mask_token_id,
            block_size=self.config.block_size,
        )
        batch_size, seq_len = input_ids.shape
        context_position_ids = make_position_ids(inputs_embeds=target_hidden_states)
        draft_position_ids = (
            anchor_positions[:, :, None] + jnp.arange(self.config.block_size, dtype=jnp.int32).reshape(1, 1, -1)
        ).reshape(batch_size, -1)
        mask = create_dspark_attention_mask(
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            seq_len=seq_len,
            block_size=self.config.block_size,
            segment_ids=segment_ids,
        )
        output_hidden = self._forward_backbone(
            noise_embedding=self.embed_tokens(noise_ids),
            target_hidden_states=target_hidden_states,
            attention_mask=mask,
            q_position_ids=draft_position_ids,
            kv_position_ids=jnp.concatenate((context_position_ids, draft_position_ids), axis=1),
        )
        num_blocks = anchor_positions.shape[1]
        output_hidden_4d = output_hidden.reshape(batch_size, num_blocks, self.config.block_size, -1)
        label_indices = anchor_positions[:, :, None] + jnp.arange(
            1, self.config.block_size + 1, dtype=jnp.int32
        ).reshape(1, 1, -1)
        safe_label_indices = jnp.clip(label_indices, 0, seq_len - 1)
        target_ids = jnp.take_along_axis(
            jnp.broadcast_to(input_ids[:, None, :], (batch_size, num_blocks, seq_len)), safe_label_indices, axis=2
        )
        eval_mask = build_eval_mask(
            input_ids=input_ids,
            loss_mask=loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_label_indices,
            block_keep_mask=block_keep_mask,
        )
        prev_token_ids = jnp.concatenate(
            (jnp.take_along_axis(input_ids, anchor_positions, axis=1)[:, :, None], target_ids[:, :, :-1]), axis=-1
        )
        draft_logits = self.compute_logits(output_hidden).reshape(batch_size, num_blocks, self.config.block_size, -1)
        if self.markov_head is not None:
            draft_logits = self.markov_head.apply_logits(
                draft_logits, token_ids=prev_token_ids, hidden_states=output_hidden_4d
            )
        aligned_target_logits = None
        target_pred_indices = jnp.clip(safe_label_indices - 1, 0, seq_len - 1)
        if target_logits is not None:
            aligned_target_logits = gather_sequence(target_logits, target_pred_indices)
        elif target_last_hidden_states is not None and int(target_last_hidden_states.shape[-1]) == int(
            self.config.hidden_size
        ):
            aligned_target_logits = self._target_logits(gather_sequence(target_last_hidden_states, target_pred_indices))
        return DSparkForwardOutput(
            hidden_states=output_hidden,
            draft_logits=draft_logits,
            block_logits=draft_logits,
            target_ids=target_ids,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            anchor_positions=anchor_positions,
            confidence_logits=self.predict_confidence_step(output_hidden_4d, prev_token_ids),
            aligned_target_logits=aligned_target_logits,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq"],
        target_hidden_states: tp.Any,
        loss_mask: Float[Array, "batch seq"] | None = None,
        target_last_hidden_states: Float[Array, "batch seq hidden"] | None = None,
        target_last_hidden_state: Float[Array, "batch seq hidden"] | None = None,
        target_logits: Float[Array, "batch seq vocab"] | None = None,
        attention_mask: Bool[Array, "batch seq"] | None = None,
        anchor_positions: Int[Array, "batch anchors"] | None = None,
        block_keep_mask: Bool[Array, "batch anchors"] | None = None,
        return_block_outputs: bool = False,
        segment_ids: Int[Array, "batch seq"] | None = None,
        mask_info: tp.Any = None,
        **kwargs,
    ) -> DSparkForwardOutput:
        """Run DSpark in sequence mode or DeepSpec block mode."""
        del kwargs
        target_context = self.project_target_hidden_states(target_hidden_states)
        target_last = target_last_hidden_states if target_last_hidden_states is not None else target_last_hidden_state
        if segment_ids is None and mask_info is not None:
            segment_ids = packed_segment_ids_from_mask_info(mask_info, int(input_ids.shape[1]))
        if return_block_outputs or loss_mask is not None or anchor_positions is not None:
            return self._block_forward(
                input_ids,
                target_context,
                jnp.ones_like(input_ids, dtype=jnp.float32) if loss_mask is None else loss_mask,
                target_last,
                target_logits,
                anchor_positions,
                block_keep_mask,
                segment_ids=segment_ids,
            )
        output = self._full_sequence_forward(input_ids, target_context, attention_mask)
        resolved_target_logits = (
            target_logits
            if target_logits is not None
            else (
                self._target_logits(target_last)
                if target_last is not None and int(target_last.shape[-1]) == int(self.config.hidden_size)
                else None
            )
        )
        return DSparkForwardOutput(
            hidden_states=output.hidden_states,
            draft_logits=output.draft_logits,
            logits=output.logits,
            target_logits=resolved_target_logits,
            confidence_logits=output.confidence_logits,
        )


__all__ = ("DSparkAttention", "DSparkDecoderLayer", "DSparkForwardOutput", "DSparkModel")
