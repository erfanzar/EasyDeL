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
"""Shared forward, objective, step, precomputation, and online-rollout building blocks for preference trainers.

Centralizes the common mechanics across DPO, ORPO, CPO/SimPO/AlphaPO, KTO, BCO,
TPO, OnlineDPO, Nash-MD, XPO, BEMA, and model-merge callbacks while keeping
each concrete trainer's public API, objective math, and MPMD scheduled-VJP
contracts exact.
"""

from __future__ import annotations

import collections.abc
import sys
import typing as tp

import jax
import jax.nn as jnn
import numpy as np
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jax.nn import log_sigmoid, relu, sigmoid
from jax.sharding import PartitionSpec
from jaxtyping import Array
from spectrax import with_sharding_constraint
from tqdm.autonotebook import tqdm

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics
from easydel.infra.sharding import replicated_named_sharding
from easydel.utils.helpers import get_logger

from ._logprob_utils import (
    compute_sequence_scores_from_hidden_states,
    compute_token_logps_and_entropies_chunked,
    resolve_lmhead_chunksize,
    resolve_lmhead_projection_module,
    sum_logits_vocab_chunked,
)
from ._shared import (
    apply_paired_truncation,
    concatenated_inputs,
    copy_frozen_policy,
    drop_optimizer_state,
    gather_multimodal_kwargs,
)
from ._shared.preference_forward_helpers import preference_rewards
from ._shared.reward_scores import reward_scores
from ._shared.rollout_consistency import check_reward_rows
from .group_relative_policy_optimization._fn import get_per_token_logps
from .model_loading import disable_state_dropout, reject_string_model_id
from .trainer_protocol import TrainerConfigureFunctionOutput
from .training_utils import (
    _scheduled_terminal_stage_rank,
    bind_scheduled_module,
    compile_trainer_auxiliary,
    compile_trainer_step,
    constrain_scheduled_batch,
    filter_kwargs_for_callable,
    make_assertions_and_get_sizes,
    make_scheduled_module_binder,
    minibatch_call,
    resolve_straight_through_emulator,
    sanitize_model_call_kwargs,
    update_metrics,
    update_state_respectfully,
)
from .utils import DataCollatorForPreferenceGrain, DataCollatorForPreferenceTFDS

if tp.TYPE_CHECKING:
    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# 1. Shared Pytree & Leaf Utilities (BEMA / MergeCallback)
# ---------------------------------------------------------------------------


def is_concrete_floating_array(leaf: object) -> bool:
    """Return True when ``leaf`` is a concrete floating-point array (not ShapeDtypeStruct)."""
    return (
        hasattr(leaf, "shape")
        and hasattr(leaf, "dtype")
        and not isinstance(leaf, jax.ShapeDtypeStruct)
        and bool(jnp.issubdtype(leaf.dtype, jnp.floating))
    )


def copy_array_leaves(tree: tp.Any) -> tp.Any:
    """Materialize independent JAX array copies for concrete array leaves while preserving metadata."""
    return jax.tree_util.tree_map(
        lambda leaf: jnp.array(leaf) if hasattr(leaf, "shape") and not isinstance(leaf, jax.ShapeDtypeStruct) else leaf,
        tree,
    )


def resolve_hook(module: tp.Any | None, name: str, default: tp.Any) -> tp.Any:
    """Look up an overridable helper from ``module`` so module-level monkeypatches stay effective."""
    return default if module is None else getattr(module, name, default)


def strip_encoder_decoder_prefix_labels(row: dict[str, tp.Any], label_pad_token_id: int) -> dict[str, tp.Any]:
    """Trim leading prompt-pad tokens from unary completion fields for encoder-decoder trainers."""
    labels = row["completion_labels"]
    start = 0
    while start < len(labels) and labels[start] == label_pad_token_id:
        start += 1
    out = dict(row)
    for key in (
        "completion_input_ids",
        "completion_attention_mask",
        "completion_labels",
        "completion_decoder_input_ids",
    ):
        if key in out:
            out[key] = out[key][start:]
    return out


# ---------------------------------------------------------------------------
# 2. PreferenceForward - Unified Forward & Logprob Scoring Helpers
# ---------------------------------------------------------------------------


def compute_wpo_log_denom(logits: Array, chunk_size: int | None) -> Array:
    """Compute ``log(sum_v p_v^2)`` stably in float32, optionally streaming across vocabulary chunks."""
    vocab_size = logits.shape[-1]
    if chunk_size is None or chunk_size <= 0 or chunk_size >= vocab_size:
        logits_f32 = logits.astype(jnp.float32)
        exp_shifted = jnp.exp(logits_f32 - jnp.max(logits_f32, axis=-1, keepdims=True))
        return jnp.log(jnp.sum(jnp.square(exp_shifted), axis=-1)) - 2.0 * jnp.log(jnp.sum(exp_shifted, axis=-1))

    chunk_size = int(chunk_size)
    num_full_chunks, tail = divmod(vocab_size, chunk_size)

    def _max_step(start: int, size: int, running_max: Array) -> Array:
        chunk = lax.dynamic_slice_in_dim(logits, start, size, axis=-1).astype(jnp.float32)
        return jnp.maximum(running_max, jnp.max(chunk, axis=-1))

    _max_step = jax.checkpoint(_max_step, prevent_cse=False, static_argnums=(1,))
    logit_max = jnp.full(logits.shape[:-1], -jnp.inf, dtype=jnp.float32)
    if num_full_chunks > 0:
        logit_max = lax.fori_loop(0, num_full_chunks, lambda i, m: _max_step(i * chunk_size, chunk_size, m), logit_max)
    if tail:
        logit_max = _max_step(num_full_chunks * chunk_size, tail, logit_max)

    def _sum_step(start: int, size: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        exp_s = jnp.exp(
            lax.dynamic_slice_in_dim(logits, start, size, axis=-1).astype(jnp.float32) - logit_max[..., None]
        )
        return carry[0] + jnp.sum(exp_s, axis=-1), carry[1] + jnp.sum(jnp.square(exp_s), axis=-1)

    _sum_step = jax.checkpoint(_sum_step, prevent_cse=False, static_argnums=(1,))
    carry = (jnp.zeros_like(logit_max), jnp.zeros_like(logit_max))
    if num_full_chunks > 0:
        carry = lax.fori_loop(0, num_full_chunks, lambda i, c: _sum_step(i * chunk_size, chunk_size, c), carry)
    if tail:
        carry = _sum_step(num_full_chunks * chunk_size, tail, carry)
    return jnp.log(carry[1]) - 2.0 * jnp.log(carry[0])


def compute_token_logps_chunked(logits: Array, targets: Array, *, chunk_size: int | None) -> Array:
    """Compute per-token target log-probabilities with optional vocabulary chunking."""
    log_probs, _ = compute_token_logps_and_entropies_chunked(
        logits, targets, return_entropy=False, chunk_size=chunk_size
    )
    return log_probs


def ld_logp_weights(loss_mask: Array, num_examples: int, ld_alpha: float | None) -> Array:
    """Return per-token LD-DPO weights for concatenated chosen/rejected rows."""
    if ld_alpha is None:
        return jnp.ones_like(loss_mask, dtype=jnp.float32)
    completion_pos = jnp.cumsum(loss_mask.astype(jnp.int32), axis=1)
    lengths = loss_mask.sum(axis=1).astype(jnp.int32)
    shared = jnp.minimum(lengths[:num_examples], lengths[num_examples:])
    shared = jnp.concatenate([shared, shared], axis=0)[:, None]
    return (loss_mask & (completion_pos > 0) & (completion_pos <= shared)).astype(jnp.float32) + float(ld_alpha) * (
        loss_mask & (completion_pos > shared)
    ).astype(jnp.float32)


def compute_dpo_outputs_from_hidden_states(
    model: tp.Any,
    hidden_states: Array,
    labels: Array,
    loss_mask: Array,
    *,
    num_examples: int,
    chunk_size: int,
    logprob_vocab_chunk_size: int | None,
    loss_type: tp.Any,
    use_weighting: bool = False,
    ld_alpha: float | None = None,
    vocab_shard_stage: int | None = None,
    return_mean_logits: bool = True,
) -> dict[str, Array]:
    """Project DPO hidden states chunk-by-chunk through the LM head and accumulate DPO statistics."""
    del loss_type
    batch_size, seq_len = labels.shape
    chunk_size = max(1, min(int(chunk_size), int(seq_len)))

    projection_model = resolve_lmhead_projection_module(model)
    if projection_model is None:
        raise TypeError(f"{type(model).__name__} does not expose `compute_lm_logits` for headless scoring.")

    lm_head_fn = (
        projection_model.make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        if hasattr(projection_model, "make_lm_head_fn")
        else projection_model.compute_lm_logits
    )
    has_prepare = hasattr(projection_model, "prepare_lm_head_inputs")

    def _project_chunk(chunk_hs: Array) -> Array:
        if has_prepare:
            chunk_hs = projection_model.prepare_lm_head_inputs(chunk_hs)
        return lm_head_fn(chunk_hs)

    _project_chunk = jax.checkpoint(_project_chunk, prevent_cse=False)

    def _chunk_contributions(c_hs: Array, c_labels: Array, c_mask: Array, c_weights: Array) -> tuple[Array, ...]:
        c_logits = _project_chunk(c_hs)
        c_logps = compute_token_logps_chunked(c_logits, c_labels, chunk_size=logprob_vocab_chunk_size)
        mask_bool = c_mask.astype(bool)
        masked_logps = jnp.where(mask_bool, c_logps * c_weights, 0.0)
        if use_weighting:
            wpo_logps = jnp.where(mask_bool, c_logps - compute_wpo_log_denom(c_logits, logprob_vocab_chunk_size), 0.0)
        else:
            wpo_logps = jnp.zeros_like(masked_logps)
        if return_mean_logits:
            token_means = sum_logits_vocab_chunked(c_logits, chunk_size=logprob_vocab_chunk_size) / float(
                c_logits.shape[-1]
            )
            cm, rm = mask_bool[:num_examples], mask_bool[num_examples:]
            c_sum = jnp.sum(jnp.where(cm, token_means[:num_examples], 0.0))
            r_sum = jnp.sum(jnp.where(rm, token_means[num_examples:], 0.0))
            c_cnt, r_cnt = jnp.sum(cm.astype(jnp.float32)), jnp.sum(rm.astype(jnp.float32))
        else:
            c_sum = r_sum = c_cnt = r_cnt = jnp.array(0.0, dtype=jnp.float32)
        return masked_logps.sum(axis=-1), wpo_logps.sum(axis=-1), c_sum, r_sum, c_cnt, r_cnt

    _chunk_contributions = jax.checkpoint(_chunk_contributions, prevent_cse=False)
    logp_weights = ld_logp_weights(loss_mask, num_examples, ld_alpha).astype(jnp.float32)

    def _accumulate_chunk(start: int, size: int, carry: tuple[Array, ...]) -> tuple[Array, ...]:
        contribs = _chunk_contributions(
            lax.dynamic_slice_in_dim(hidden_states, start, size, axis=1),
            lax.dynamic_slice_in_dim(labels, start, size, axis=1),
            lax.dynamic_slice_in_dim(loss_mask, start, size, axis=1),
            lax.dynamic_slice_in_dim(logp_weights, start, size, axis=1),
        )
        return tuple(c + dc for c, dc in zip(carry, contribs, strict=True))

    num_full, tail = divmod(seq_len, chunk_size)
    z_vec = jnp.zeros((batch_size,), dtype=jnp.float32)
    z_scl = jnp.array(0.0, dtype=jnp.float32)
    carry: tuple[Array, ...] = (z_vec, z_vec, z_scl, z_scl, z_scl, z_scl)
    if num_full > 0:
        carry = lax.fori_loop(0, num_full, lambda i, c: _accumulate_chunk(i * chunk_size, chunk_size, c), carry)
    if tail:
        carry = _accumulate_chunk(num_full * chunk_size, tail, carry)

    all_logps, all_wpo_logps, c_sum, r_sum, c_denom, r_denom = carry
    lengths = jnp.maximum(loss_mask.sum(axis=-1).astype(jnp.float32), 1.0)
    wpo_w = jnp.exp(all_wpo_logps / lengths)
    result = {
        "chosen_logps": all_logps[:num_examples],
        "rejected_logps": all_logps[num_examples:],
        "chosen_lengths": lengths[:num_examples],
        "rejected_lengths": lengths[num_examples:],
        "wpo_weights": wpo_w[:num_examples] * wpo_w[num_examples:],
    }
    if return_mean_logits:
        result["mean_chosen_logits"] = c_sum / jnp.maximum(c_denom, 1.0)
        result["mean_rejected_logits"] = r_sum / jnp.maximum(r_denom, 1.0)
    return result


def _call_model_filtered(
    model: tp.Any, call_kwargs: dict[str, tp.Any], *, allow_headless: bool
) -> tuple[tp.Any, int | None]:
    """Filter/sanitize model kwargs, enable headless chunking when supported, and run forward."""
    lmhead_chunksize = resolve_lmhead_chunksize(model) if allow_headless else None
    if lmhead_chunksize is not None:
        call_kwargs["apply_lm_head"] = False
    filtered = sanitize_model_call_kwargs(filter_kwargs_for_callable(getattr(model, "forward", model), call_kwargs))
    call_kwargs.clear()
    call_kwargs.update(filtered)
    return model(**call_kwargs), lmhead_chunksize


def _require_hidden_states(model: tp.Any, outputs: tp.Any) -> Array:
    hidden_states = outputs.last_hidden_state
    if hidden_states is None:
        raise TypeError(
            f"{type(model).__name__} was called with `apply_lm_head=False` but did not return `last_hidden_state`."
        )
    return hidden_states


def tpo_concatenated_inputs(batch: dict[str, Array], padding_value: int, include_reference: bool) -> dict[str, Array]:
    """Stack chosen, rejected, and optional gold reference completions for a single TPO forward."""
    prompt_parts = [batch["prompt_input_ids"], batch["prompt_input_ids"]]
    prompt_mask_parts = [batch["prompt_attention_mask"], batch["prompt_attention_mask"]]
    comp_parts = [batch["chosen_input_ids"], batch["rejected_input_ids"]]
    comp_mask_parts = [batch["chosen_attention_mask"], batch["rejected_attention_mask"]]
    if include_reference:
        prompt_parts.append(batch["prompt_input_ids"])
        prompt_mask_parts.append(batch["prompt_attention_mask"])
        comp_parts.append(batch["reference_input_ids"])
        comp_mask_parts.append(batch["reference_attention_mask"])

    max_comp_len = max(int(p.shape[1]) for p in comp_parts)
    num_branches = 3 if include_reference else 2
    output: dict[str, Array] = {
        "prompt_input_ids": jnp.concatenate(prompt_parts, axis=0),
        "prompt_attention_mask": jnp.concatenate(prompt_mask_parts, axis=0),
        "completion_input_ids": jnp.concatenate(
            [jnp.pad(p, ((0, 0), (0, max_comp_len - p.shape[1])), constant_values=padding_value) for p in comp_parts],
            axis=0,
        ),
        "completion_attention_mask": jnp.concatenate(
            [jnp.pad(m, ((0, 0), (0, max_comp_len - m.shape[1])), constant_values=0) for m in comp_mask_parts],
            axis=0,
        ),
    }
    for key in ("pixel_values", "pixel_attention_mask", "image_sizes"):
        if key in batch:
            output[key] = jnp.concatenate([batch[key]] * num_branches, axis=0)
    return output


def require_tpo_gold(batch: dict) -> None:
    """Validate that gold reference completion tensors are present when ``tpo_alpha != 0``."""
    if not {"reference_input_ids", "reference_attention_mask"}.issubset(batch):
        raise ValueError("Nonzero tpo_alpha requires gold reference_input_ids and reference_attention_mask.")


def run_pair_preference_forward(
    model: tp.Any,
    batch: dict[str, tp.Any],
    *,
    is_encoder_decoder: bool,
    label_pad_token_id: int,
    padding_value: int,
    max_length: int | None = None,
    truncation_mode: str = "keep_end",
    aux_loss_enabled: bool = False,
    loss_type: str = "sigmoid",
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
    variant: tp.Literal["dpo", "cpo", "tpo"] = "dpo",
    use_weighting: bool = False,
    ld_alpha: float | None = None,
    return_mean_logits: bool = True,
    tpo_alpha: float = 1.0,
) -> dict[str, Array]:
    """Unified multi-branch concatenated forward pass for DPO, CPO/SimPO, and TPO."""
    include_reference = variant == "tpo" and tpo_alpha != 0.0
    if include_reference:
        require_tpo_gold(batch)

    num_examples = batch["prompt_input_ids"].shape[0]
    concat_batch = (
        tpo_concatenated_inputs(batch, padding_value, include_reference)
        if variant == "tpo"
        else concatenated_inputs(batch=batch, padding_value=padding_value)
    )
    model_kwargs = gather_multimodal_kwargs(concat_batch, aux_loss_enabled=aux_loss_enabled)
    prompt_ids, prompt_mask = concat_batch["prompt_input_ids"], concat_batch["prompt_attention_mask"]
    comp_ids, comp_mask = concat_batch["completion_input_ids"], concat_batch["completion_attention_mask"]
    comp_loss_mask = concat_batch.get("completion_loss_mask") if variant == "dpo" else None
    comp_scoring_mask = comp_mask if comp_loss_mask is None else comp_mask * comp_loss_mask.astype(comp_mask.dtype)

    if is_encoder_decoder:
        labels = jnp.where(comp_mask == 0, label_pad_token_id, comp_ids)
        outputs, lmhead_chunksize = _call_model_filtered(
            model,
            {"input_ids": prompt_ids, "attention_mask": prompt_mask, "labels": labels, **model_kwargs},
            allow_headless=False,
        )
        logits, loss_mask = outputs.logits, comp_scoring_mask.astype(bool)
    else:
        input_ids = jnp.concatenate([prompt_ids, comp_ids], axis=1)
        attention_mask = jnp.concatenate([prompt_mask, comp_mask], axis=1)
        loss_mask = jnp.concatenate([jnp.zeros_like(prompt_mask), comp_scoring_mask], axis=1)
        input_ids, attention_mask, loss_mask = apply_paired_truncation(
            input_ids, attention_mask, loss_mask, max_length=max_length, truncation_mode=truncation_mode
        )
        outputs, lmhead_chunksize = _call_model_filtered(
            model,
            {"input_ids": input_ids, "attention_mask": attention_mask, **model_kwargs},
            allow_headless=True,
        )
        logits = outputs.logits
        labels = jnp.roll(input_ids, shift=-1, axis=1)
        loss_mask = jnp.roll(loss_mask, shift=-1, axis=1).astype(bool).at[:, -1].set(False)

    if logits is not None and logits.shape[:2] != loss_mask.shape:
        logits = logits[:, -loss_mask.shape[1] :]
    if variant in ("dpo", "tpo"):
        labels = labels.astype(jnp.int32)
    labels = jnp.where(loss_mask, labels, 0)

    is_headless = (not is_encoder_decoder) and logits is None and lmhead_chunksize is not None
    if is_headless:
        hidden_states = _require_hidden_states(model, outputs)
        if hidden_states.shape[:2] != labels.shape[:2]:
            hidden_states = hidden_states[:, -labels.shape[1] :, :]

    if variant == "dpo":
        if is_headless:
            output = compute_dpo_outputs_from_hidden_states(
                model=model,
                hidden_states=hidden_states,
                labels=labels,
                loss_mask=loss_mask,
                num_examples=num_examples,
                chunk_size=lmhead_chunksize,
                logprob_vocab_chunk_size=logprob_vocab_chunk_size,
                loss_type=loss_type,
                use_weighting=use_weighting,
                ld_alpha=ld_alpha,
                vocab_shard_stage=vocab_shard_stage,
                return_mean_logits=return_mean_logits,
            )
        else:
            if logits is None:
                raise TypeError(f"{type(model).__name__} did not return logits.")
            per_token_logps = compute_token_logps_chunked(logits, labels, chunk_size=logprob_vocab_chunk_size)
            logp_weights = ld_logp_weights(loss_mask, num_examples, ld_alpha).astype(per_token_logps.dtype)
            all_logps = jnp.where(loss_mask, per_token_logps * logp_weights, 0.0).sum(-1)
            lengths = jnp.maximum(loss_mask.sum(-1).astype(jnp.float32), 1.0)
            if use_weighting:
                wpo_logps = jnp.where(
                    loss_mask, per_token_logps - compute_wpo_log_denom(logits, logprob_vocab_chunk_size), 0.0
                ).sum(-1)
                wpo_w = jnp.exp(wpo_logps / lengths)
                wpo_weights = wpo_w[:num_examples] * wpo_w[num_examples:]
            else:
                wpo_weights = jnp.ones((num_examples,), dtype=jnp.float32)
            output = {
                "chosen_logps": all_logps[:num_examples],
                "rejected_logps": all_logps[num_examples:],
                "chosen_lengths": lengths[:num_examples],
                "rejected_lengths": lengths[num_examples:],
                "wpo_weights": wpo_weights,
            }
            if return_mean_logits:
                token_means = sum_logits_vocab_chunked(logits, chunk_size=logprob_vocab_chunk_size) / float(
                    logits.shape[-1]
                )
                cm, rm = loss_mask[:num_examples], loss_mask[num_examples:]
                output["mean_chosen_logits"] = jnp.sum(jnp.where(cm, token_means[:num_examples], 0.0)) / jnp.maximum(
                    cm.astype(jnp.float32).sum(), 1.0
                )
                output["mean_rejected_logits"] = jnp.sum(jnp.where(rm, token_means[num_examples:], 0.0)) / jnp.maximum(
                    rm.astype(jnp.float32).sum(), 1.0
                )
        if comp_loss_mask is not None:
            has_tokens = loss_mask.sum(-1) > 0
            output["pair_valid"] = has_tokens[:num_examples] & has_tokens[num_examples:]
    else:
        if is_headless:
            sum_logps, token_logit_sums, token_counts = compute_sequence_scores_from_hidden_states(
                model=model,
                hidden_states=hidden_states,
                labels=labels,
                loss_mask=loss_mask,
                token_chunk_size=lmhead_chunksize,
                vocab_chunk_size=logprob_vocab_chunk_size,
                vocab_shard_stage=vocab_shard_stage,
            )
        else:
            if logits is None:
                raise TypeError(f"{type(model).__name__} did not return logits.")
            per_token_logps = jnp.where(
                loss_mask, compute_token_logps_chunked(logits, labels, chunk_size=logprob_vocab_chunk_size), 0.0
            )
            if variant == "cpo" and not is_encoder_decoder:
                per_token_logps = jnp.roll(per_token_logps, shift=1, axis=1)
            sum_logps = per_token_logps.sum(axis=-1)
            token_counts = jnp.sum(loss_mask.astype(jnp.float32), axis=-1)
            token_logit_sums = (
                jnp.sum(jnp.where(loss_mask, logits.astype(jnp.float32).sum(axis=-1), 0.0), axis=1)
                if variant == "cpo"
                else None
            )

        lengths = jnp.maximum(token_counts, 1.0)
        if variant == "cpo":
            scaled = (
                jnp.where(token_counts > 0, sum_logps / lengths, 0.0) if loss_type in ("ipo", "simpo") else sum_logps
            )
            chosen_lengths, rejected_lengths = token_counts[:num_examples], token_counts[num_examples:]
            output = {
                "chosen_logps": scaled[:num_examples],
                "rejected_logps": scaled[num_examples:],
                "chosen_logps_raw": sum_logps[:num_examples],
                "rejected_logps_raw": sum_logps[num_examples:],
                "chosen_lengths": chosen_lengths,
                "rejected_lengths": rejected_lengths,
                "mean_chosen_logits": token_logit_sums[:num_examples].sum() / jnp.maximum(chosen_lengths.sum(), 1.0),
                "mean_rejected_logits": token_logit_sums[num_examples:].sum() / jnp.maximum(rejected_lengths.sum(), 1.0),
            }
        else:  # tpo
            scaled = sum_logps / lengths if loss_type in {"ipo", "tpo-l"} else sum_logps
            output = {
                "chosen_logps": scaled[:num_examples],
                "rejected_logps": scaled[num_examples : 2 * num_examples],
                "chosen_lengths": lengths[:num_examples],
                "rejected_lengths": lengths[num_examples : 2 * num_examples],
            }
            if include_reference:
                output["reference_nll"] = -jnp.sum(sum_logps[2 * num_examples :]) / jnp.maximum(
                    jnp.sum(token_counts[2 * num_examples :]), 1.0
                )

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss_enabled and aux_loss is not None:
        output["aux_loss"] = aux_loss
    return output


def _score_unary_dense_logits(
    logits: Array,
    labels_safe: Array,
    loss_mask: Array,
    *,
    chunk_size: int | None,
    sum_logits_fn: tp.Callable[..., jax.Array],
) -> tuple[Array, Array, Array]:
    gathered = compute_token_logps_chunked(logits, labels_safe, chunk_size=chunk_size)
    return (
        jnp.where(loss_mask, gathered, 0.0).sum(axis=1),
        jnp.sum(jnp.where(loss_mask, sum_logits_fn(logits, chunk_size=chunk_size), 0.0), axis=1),
        jnp.sum(loss_mask.astype(jnp.float32), axis=1),
    )


def run_unary_preference_forward(
    model: EasyDeLBaseModule,
    batch: dict[str, jax.Array],
    *,
    is_encoder_decoder: bool,
    label_pad_token_id: int,
    padding_value: int,
    max_length: int | None = None,
    truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    aux_loss_enabled: bool = False,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
    sum_logits_fn: tp.Callable[..., jax.Array] = sum_logits_vocab_chunked,
) -> dict[str, jax.Array]:
    """Run a single-stream (BCO/KTO) model forward and return summed completion logps + mean logits."""
    del padding_value
    model_kwargs = gather_multimodal_kwargs(batch, aux_loss_enabled=aux_loss_enabled)
    comp_ids, comp_mask, comp_labels = (
        batch["completion_input_ids"],
        batch["completion_attention_mask"],
        batch["completion_labels"],
    )

    if is_encoder_decoder:
        call_kwargs = {
            "input_ids": batch["prompt_input_ids"],
            "attention_mask": batch["prompt_attention_mask"],
            "decoder_input_ids": batch.get("completion_decoder_input_ids"),
            "labels": comp_labels,
            **model_kwargs,
        }
        outputs, _ = _call_model_filtered(model, call_kwargs, allow_headless=False)
        loss_mask = comp_mask.astype(bool) & (comp_labels != label_pad_token_id)
        completion_logps, token_logit_sums, token_counts = _score_unary_dense_logits(
            outputs.logits,
            jnp.where(loss_mask, comp_labels, 0),
            loss_mask,
            chunk_size=logprob_vocab_chunk_size,
            sum_logits_fn=sum_logits_fn,
        )
    else:
        input_ids, attention_mask, comp_labels = apply_paired_truncation(
            comp_ids, comp_mask, comp_labels, max_length=max_length, truncation_mode=truncation_mode
        )
        outputs, lmhead_chunksize = _call_model_filtered(
            model, {"input_ids": input_ids, "attention_mask": attention_mask, **model_kwargs}, allow_headless=True
        )
        logits = outputs.logits
        labels_shifted = comp_labels[:, 1:]
        loss_mask = labels_shifted != label_pad_token_id
        labels_safe = jnp.where(loss_mask, labels_shifted, 0)
        if logits is None and lmhead_chunksize is not None:
            completion_logps, token_logit_sums, token_counts = compute_sequence_scores_from_hidden_states(
                model=model,
                hidden_states=_require_hidden_states(model, outputs)[:, :-1, :],
                labels=labels_safe,
                loss_mask=loss_mask,
                token_chunk_size=lmhead_chunksize,
                vocab_chunk_size=logprob_vocab_chunk_size,
                vocab_shard_stage=vocab_shard_stage,
            )
        else:
            if logits is None:
                raise TypeError(f"{type(model).__name__} did not return logits.")
            completion_logps, token_logit_sums, token_counts = _score_unary_dense_logits(
                logits[:, :-1, :],
                labels_safe,
                loss_mask,
                chunk_size=logprob_vocab_chunk_size,
                sum_logits_fn=sum_logits_fn,
            )

    output: dict[str, jax.Array] = {
        "completion_logps": completion_logps,
        "mean_completion_logits": token_logit_sums.sum() / jnp.maximum(token_counts.sum(), 1.0),
    }
    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss_enabled and aux_loss is not None:
        output["aux_loss"] = aux_loss
    return output


def orpo_log1mexp(x: Array) -> Array:
    """Compute ``log(1 - exp(x))`` stably for non-positive log-probabilities."""
    orig_dtype = x.dtype
    calc_dtype = jnp.result_type(orig_dtype, jnp.float32)
    x_f = jnp.asarray(x, dtype=calc_dtype)
    eps_dtype = orig_dtype if jnp.issubdtype(orig_dtype, jnp.floating) else jnp.float32
    safe_x = jnp.minimum(x_f, -jnp.asarray(jnp.finfo(eps_dtype).eps, dtype=calc_dtype))
    cutoff = jnp.asarray(-0.6931471805599453, dtype=calc_dtype)
    res = jnp.where(
        safe_x < cutoff,
        jnp.log1p(-jnp.exp(jnp.where(safe_x < cutoff, safe_x, cutoff))),
        jnp.log(-jnp.expm1(jnp.where(safe_x < cutoff, cutoff, safe_x))),
    )
    return res.astype(orig_dtype) if jnp.issubdtype(orig_dtype, jnp.floating) else res


def as_numeric_array(value: tp.Any) -> Array | None:
    """Convert numeric JAX/NumPy/sequence batch leaves to JAX arrays, skipping non-numeric metadata."""
    if isinstance(value, jax.Array):
        return value
    if isinstance(value, np.ndarray):
        return None if value.dtype.kind in ("U", "S", "O") else jnp.asarray(value)
    if isinstance(value, (list, tuple)):
        try:
            arr = np.asarray(value)
        except ValueError:
            return None
        return None if arr.dtype.kind in ("U", "S", "O") else jnp.asarray(arr)
    return None


def require_scoreable_labels(labels: Array, label_pad_token_id: int) -> None:
    """Reject undefined per-sequence ORPO odds, including under JIT."""
    invalid = jnp.any(jnp.sum(labels != label_pad_token_id, axis=-1) == 0)
    message = "ORPO requires at least one causally scoreable completion label in every chosen/rejected sequence."

    def reject():
        raise ValueError(message)

    if isinstance(invalid, jax.core.Tracer):
        jax.lax.cond(invalid, lambda _: (jax.debug.callback(reject, ordered=False), ())[1], lambda _: (), operand=None)
    elif bool(invalid):
        reject()


def orpo_concatenated_inputs(
    batch: collections.abc.Mapping[str, list | Array],
    is_encoder_decoder: bool = False,
    label_pad_token_id: int = -100,
    padding_value: int = 0,
    max_length: int | None = None,
) -> dict[str, Array]:
    """Concatenate packed ORPO chosen/rejected tensors along the batch axis."""
    out: dict[str, Array] = {}

    def _pad_val_for(key: str) -> int:
        if key.endswith("_labels"):
            return label_pad_token_id
        if key.endswith("_input_ids") or "decoder_input_ids" in key:
            return padding_value
        return 0

    def _fit_2d(arr: Array, target_len: int, pad_val: int) -> Array:
        if arr.shape[1] > target_len:
            return arr[:, :target_len]
        if arr.shape[1] < target_len:
            return jnp.pad(arr, ((0, 0), (0, target_len - arr.shape[1])), constant_values=pad_val)
        return arr

    for k, raw_val in batch.items():
        if not k.startswith("chosen") or (chosen_arr := as_numeric_array(raw_val)) is None:
            continue
        concat_key = k.replace("chosen", "concatenated", 1)
        rej_key = k.replace("chosen", "rejected", 1)
        rejected_arr = as_numeric_array(batch[rej_key]) if rej_key in batch else None
        if rejected_arr is None:
            out[concat_key] = (
                chosen_arr[:, :max_length]
                if (max_length is not None and chosen_arr.ndim == 2 and chosen_arr.shape[1] > max_length)
                else chosen_arr
            )
            continue
        if chosen_arr.ndim == 2 and rejected_arr.ndim == 2:
            if max_length is not None:
                chosen_arr, rejected_arr = chosen_arr[:, :max_length], rejected_arr[:, :max_length]
            target_len = max(int(chosen_arr.shape[1]), int(rejected_arr.shape[1]))
            pad_val = _pad_val_for(concat_key)
            chosen_arr, rejected_arr = (
                _fit_2d(chosen_arr, target_len, pad_val),
                _fit_2d(rejected_arr, target_len, pad_val),
            )
        out[concat_key] = jnp.concatenate((chosen_arr, rejected_arr), axis=0)

    for key in ("pixel_values", "pixel_attention_mask", "image_sizes"):
        if key in batch and (arr := as_numeric_array(batch[key])) is not None:
            out[key] = jnp.concatenate([arr, arr], axis=0)

    if is_encoder_decoder:
        prompt_ids, prompt_mask = jnp.asarray(batch["prompt_input_ids"]), jnp.asarray(batch["prompt_attention_mask"])
        out["concatenated_input_ids"] = jnp.concatenate([prompt_ids, prompt_ids], axis=0)
        out["concatenated_attention_mask"] = jnp.concatenate([prompt_mask, prompt_mask], axis=0)
    return out


def run_packed_orpo_forward(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, list | Array],
    is_encoder_decoder: bool,
    label_pad_token_id: int,
    padding_value: tp.Any,
    max_length: int | None = None,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Run ORPO packed chosen/rejected forward and return 6-tuple of logps, logits, NLL, accuracy."""
    if padding_value is None:
        raise ValueError("`padding_value` can not be set as `None` it must be an integer.")
    model = (
        state.model if (isinstance(state, EasyDeLState) or (not callable(state) and hasattr(state, "model"))) else state
    )
    concat_batch = orpo_concatenated_inputs(
        batch,
        is_encoder_decoder=is_encoder_decoder,
        label_pad_token_id=label_pad_token_id,
        padding_value=padding_value,
        max_length=max_length,
    )
    len_chosen = concat_batch["concatenated_labels"].shape[0] // 2
    model_kwargs: dict[str, tp.Any] = gather_multimodal_kwargs(concat_batch)
    if is_encoder_decoder:
        model_kwargs["labels"] = concat_batch["concatenated_labels"]
        model_kwargs["decoder_input_ids"] = concat_batch.pop("concatenated_decoder_input_ids", None)

    call_kwargs = {
        "input_ids": concat_batch["concatenated_input_ids"],
        "attention_mask": concat_batch["concatenated_attention_mask"],
        **model_kwargs,
    }
    outputs, lmhead_chunksize = _call_model_filtered(model, call_kwargs, allow_headless=not is_encoder_decoder)
    all_logits = getattr(outputs, "logits", None)

    effective_labels = concat_batch["concatenated_labels"]
    if is_encoder_decoder and all_logits is not None and effective_labels.shape != all_logits.shape[:-1]:
        cand = call_kwargs.get("labels")
        if cand is None:
            cand = call_kwargs.get("decoder_input_ids")
        if cand is None:
            cand = call_kwargs.get("input_ids")
        if cand is not None and cand.shape == all_logits.shape[:-1]:
            effective_labels = cand
        else:
            t_len, c_len = all_logits.shape[1], effective_labels.shape[1]
            effective_labels = (
                effective_labels[:, :t_len]
                if c_len >= t_len
                else jnp.concatenate(
                    (
                        effective_labels,
                        jnp.full((effective_labels.shape[0], t_len - c_len), label_pad_token_id, effective_labels.dtype),
                    ),
                    axis=1,
                )
            )

    labels = (
        effective_labels
        if is_encoder_decoder
        else jnp.where(
            concat_batch["concatenated_attention_mask"] == 1, concat_batch["concatenated_labels"], label_pad_token_id
        )
    )
    require_scoreable_labels(labels if is_encoder_decoder else labels[:, 1:], label_pad_token_id)

    if not is_encoder_decoder and all_logits is None and lmhead_chunksize is not None:
        shifted_labels = labels[:, 1:]
        loss_mask = shifted_labels != label_pad_token_id
        sum_logps, token_logit_sums, token_counts, correct_counts = compute_sequence_scores_from_hidden_states(
            model=model,
            hidden_states=_require_hidden_states(model, outputs)[:, :-1, :],
            labels=jnp.where(loss_mask, shifted_labels, 0),
            loss_mask=loss_mask,
            token_chunk_size=lmhead_chunksize,
            vocab_chunk_size=logprob_vocab_chunk_size,
            return_correct_counts=True,
            vocab_shard_stage=vocab_shard_stage,
        )
        safe_counts = jnp.maximum(token_counts, 1.0)
        all_log_probs = sum_logps / safe_counts
        all_logits_mean = jnp.where(token_counts > 0, token_logit_sums / safe_counts, 0.0)
        chosen_denom = jnp.maximum(token_counts[:len_chosen].sum(), 1.0)
        chosen_nll_loss = -sum_logps[:len_chosen].sum() / chosen_denom
        chosen_accuracy = correct_counts[:len_chosen].sum() / chosen_denom
    else:
        if all_logits is None:
            raise TypeError(f"{type(model).__name__} did not return logits.")
        shifted_logits = all_logits if is_encoder_decoder else all_logits[:, :-1, :]
        shifted_labels = labels if is_encoder_decoder else labels[:, 1:]
        loss_mask = shifted_labels != label_pad_token_id
        safe_labels = jnp.where(loss_mask, shifted_labels, 0)
        masked_logps = jnp.where(
            loss_mask, compute_token_logps_chunked(shifted_logits, safe_labels, chunk_size=logprob_vocab_chunk_size), 0.0
        )
        token_counts = loss_mask.astype(jnp.float32).sum(axis=-1)
        safe_counts = jnp.maximum(token_counts, 1.0)
        all_log_probs = masked_logps.sum(axis=-1) / safe_counts
        chosen_denom = jnp.maximum(token_counts[:len_chosen].sum(), 1.0)
        chosen_nll_loss = -masked_logps[:len_chosen].sum() / chosen_denom
        chosen_accuracy = (
            jnp.sum(
                jnp.where(
                    loss_mask[:len_chosen],
                    (jnp.argmax(shifted_logits[:len_chosen], axis=-1) == safe_labels[:len_chosen]).astype(jnp.float32),
                    0.0,
                )
            )
            / chosen_denom
        )
        token_logit_sums = sum_logits_vocab_chunked(shifted_logits, chunk_size=logprob_vocab_chunk_size)
        all_logits_mean = jnp.where(loss_mask, token_logit_sums, 0.0).sum(axis=-1) / safe_counts

    return (
        all_log_probs[:len_chosen],
        all_log_probs[len_chosen:],
        all_logits_mean[:len_chosen],
        all_logits_mean[len_chosen:],
        chosen_nll_loss,
        chosen_accuracy,
    )


def _validate_and_shift_orpo(logits: Array, labels: Array, is_encoder_decoder: bool) -> tuple[Array, Array]:
    if logits.shape[:-1] != labels.shape:
        raise ValueError("Logits (batch and sequence length dim) and labels must have the same shape.")
    return (logits, labels) if is_encoder_decoder else (logits[:, :-1, :], labels[:, 1:])


def orpo_get_batch_logps(
    logits: Array,
    labels: Array,
    average_log_prob: bool = False,
    label_pad_token_id: int = -100,
    is_encoder_decoder: bool = False,
    logprob_vocab_chunk_size: int | None = None,
) -> Array:
    """Compute per-sequence log probabilities from logits and labels (ORPO convention)."""
    logits, labels = _validate_and_shift_orpo(logits, labels, is_encoder_decoder)
    loss_mask = labels != label_pad_token_id
    if average_log_prob:
        require_scoreable_labels(labels, label_pad_token_id)
    per_token = compute_token_logps_chunked(
        logits, jnp.where(labels == label_pad_token_id, 0, labels), chunk_size=logprob_vocab_chunk_size
    )
    summed = (per_token * loss_mask).sum(-1)
    return summed / loss_mask.sum(-1) if average_log_prob else summed


def orpo_get_batch_mean_logit_summaries(
    logits: Array,
    labels: Array,
    label_pad_token_id: int = -100,
    is_encoder_decoder: bool = False,
) -> Array:
    """Compute per-example mean vocab-summed logits over loss-bearing positions."""
    logits, labels = _validate_and_shift_orpo(logits, labels, is_encoder_decoder)
    loss_mask = labels != label_pad_token_id
    token_counts = jnp.maximum(loss_mask.astype(jnp.float32).sum(axis=-1), 1.0)
    return jnp.where(loss_mask, logits.astype(jnp.float32).sum(axis=-1), 0.0).sum(axis=-1) / token_counts


def compute_prompt_completion_logps(
    module: spx.Module,
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    completion_ids: jax.Array,
    completion_mask: jax.Array,
    logprob_vocab_chunk_size: int | None,
    vocab_shard_stage: int | None = None,
) -> jax.Array:
    """Compute per-token completion log probabilities for concatenated prompt+completion sequences."""
    return get_per_token_logps(
        module,
        jnp.concatenate([prompt_ids, completion_ids], axis=1),
        jnp.concatenate([prompt_mask, completion_mask], axis=1),
        prompt_ids.shape[-1],
        logprob_vocab_chunk_size=logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
    )


def compute_pair_completion_logps(
    module: spx.Module,
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    first_completion_ids: jax.Array,
    first_completion_mask: jax.Array,
    second_completion_ids: jax.Array,
    second_completion_mask: jax.Array,
    logprob_vocab_chunk_size: int | None,
    vocab_shard_stage: int | None = None,
    *,
    logps_fn: tp.Callable[..., jax.Array] = compute_prompt_completion_logps,
) -> tuple[jax.Array, jax.Array]:
    """Score two completion sets sharing ``prompt_ids`` in a single concatenated forward pass."""
    len_a, len_b = first_completion_ids.shape[1], second_completion_ids.shape[1]
    max_len = max(len_a, len_b)
    if len_a < max_len:
        pw = max_len - len_a
        first_completion_ids = jnp.pad(first_completion_ids, ((0, 0), (0, pw)), constant_values=0)
        first_completion_mask = jnp.pad(first_completion_mask, ((0, 0), (0, pw)), constant_values=0)
    if len_b < max_len:
        pw = max_len - len_b
        second_completion_ids = jnp.pad(second_completion_ids, ((0, 0), (0, pw)), constant_values=0)
        second_completion_mask = jnp.pad(second_completion_mask, ((0, 0), (0, pw)), constant_values=0)

    token_logps = logps_fn(
        module,
        jnp.concatenate([prompt_ids, prompt_ids], axis=0),
        jnp.concatenate([prompt_mask, prompt_mask], axis=0),
        jnp.concatenate([first_completion_ids, second_completion_ids], axis=0),
        jnp.concatenate([first_completion_mask, second_completion_mask], axis=0),
        logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
    )
    split = first_completion_ids.shape[0]
    return token_logps[:split, :len_a], token_logps[split:, :len_b]


def sum_masked_logps(token_logps: jax.Array, completion_mask: jax.Array) -> jax.Array:
    """Sum per-token log probabilities masked by ``completion_mask``."""
    return (token_logps * completion_mask.astype(token_logps.dtype)).sum(axis=1)


# ---------------------------------------------------------------------------
# 3. PreferenceObjective - Registry & Canonical Loss Formulations
# ---------------------------------------------------------------------------

PREFERENCE_OBJECTIVES: dict[str, tp.Callable[..., tp.Any]] = {}


def register_preference_objective(name: str, fn: tp.Callable[..., tp.Any]) -> None:
    """Register a named preference objective function."""
    PREFERENCE_OBJECTIVES[name] = fn


def get_preference_objective(name: str) -> tp.Callable[..., tp.Any]:
    """Look up a registered preference objective by name."""
    try:
        return PREFERENCE_OBJECTIVES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown preference objective {name!r}. Known: {sorted(PREFERENCE_OBJECTIVES)}") from exc


VALID_DPO_LOSS_TYPES: frozenset[str] = frozenset(
    {
        "sigmoid",
        "hinge",
        "ipo",
        "exo_pair",
        "nca_pair",
        "robust",
        "bco_pair",
        "sppo_hard",
        "aot",
        "aot_pair",
        "aot_unpaired",
        "apo_zero",
        "apo_down",
        "discopop",
        "sft",
        "sigmoid_norm",
    }
)


def as_loss_type_tuple(loss_type: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Normalize one or more DPO loss names to an immutable tuple."""
    return (loss_type,) if isinstance(loss_type, str) else tuple(loss_type)


def as_loss_weight_tuple(loss_weights: tuple[float, ...] | list[float] | None, loss_count: int) -> tuple[float, ...]:
    """Normalize optional per-loss weights and validate their count."""
    if loss_weights is None:
        return (1.0,) * loss_count
    weights = tuple(float(w) for w in loss_weights)
    if len(weights) != loss_count:
        raise ValueError(
            "`loss_weights` must have the same length as `loss_type`; "
            f"got {len(weights)} weights for {loss_count} loss types."
        )
    return weights


def compute_f_divergence_scores(
    chosen_logratios: Array,
    rejected_logratios: Array,
    *,
    f_divergence_type: str,
    f_alpha_divergence_coef: float,
) -> tuple[Array, Array]:
    """Apply the shifted f-DPO score transform ``f'(r) - f'(1)`` to chosen/rejected log ratios."""
    if f_divergence_type == "reverse_kl":
        return chosen_logratios, rejected_logratios
    if f_divergence_type == "forward_kl":
        return -jnp.expm1(jnp.minimum(-chosen_logratios, 80.0)), -jnp.expm1(jnp.minimum(-rejected_logratios, 80.0))
    if f_divergence_type == "js_divergence":
        log2 = jnp.log(jnp.asarray(2.0, dtype=chosen_logratios.dtype))
        return log_sigmoid(chosen_logratios) + log2, log_sigmoid(rejected_logratios) + log2
    if f_divergence_type == "alpha_divergence":
        if abs(float(f_alpha_divergence_coef) - 1.0) < 1e-6:
            return chosen_logratios, rejected_logratios
        scale = float(f_alpha_divergence_coef) - 1.0
        coef = 1.0 / scale
        return (
            jnp.expm1(jnp.minimum(scale * chosen_logratios, 80.0)) * coef,
            jnp.expm1(jnp.minimum(scale * rejected_logratios, 80.0)) * coef,
        )
    raise ValueError(f"Unknown f_divergence_type: {f_divergence_type}")


def sort_valid_prefix(values: Array, valid: Array) -> Array:
    """Sort valid rows ascending into ``[0, num_valid)`` without injecting ``inf`` into differentiated values."""
    sort_keys = jnp.where(valid, jax.lax.stop_gradient(values), jnp.inf)
    return jnp.take_along_axis(values, jnp.argsort(sort_keys, axis=0), axis=0)


def _smoothed_sigmoid_loss(delta: Array, beta: float, label_smoothing: float) -> Array:
    return -(log_sigmoid(beta * delta) * (1 - label_smoothing) + log_sigmoid(-beta * delta) * label_smoothing)


def _aot_loss(a: Array, b: Array, *, beta: float, label_smoothing: float, valid_mask: Array | None) -> Array:
    if valid_mask is None:
        return _smoothed_sigmoid_loss(jnp.sort(a, axis=0) - jnp.sort(b, axis=0), beta, label_smoothing)
    num_valid = jnp.sum(valid_mask.astype(jnp.int32))
    sorted_valid = jnp.arange(a.shape[0]) < num_valid
    delta = jnp.where(sorted_valid, sort_valid_prefix(a, valid_mask) - sort_valid_prefix(b, valid_mask), 0.0)
    sorted_loss = jnp.where(sorted_valid, _smoothed_sigmoid_loss(delta, beta, label_smoothing), 0.0)
    valid_slot = jnp.clip(jnp.cumsum(valid_mask.astype(jnp.int32), axis=0) - 1, 0, max(a.shape[0] - 1, 0))
    return jnp.where(valid_mask, jnp.take_along_axis(sorted_loss, valid_slot, axis=0), 0.0)


def compute_dpo_losses(
    chosen_logps: Array,
    rejected_logps: Array,
    ref_chosen_logps: Array,
    ref_rejected_logps: Array,
    *,
    beta: float,
    label_smoothing: float,
    loss_type: str | tuple[str, ...] | list[str],
    loss_weights: tuple[float, ...] | list[float] | None = None,
    f_divergence_type: str = "reverse_kl",
    f_alpha_divergence_coef: float = 0.5,
    discopop_tau: float = 0.05,
    chosen_lengths: Array | None = None,
    rejected_lengths: Array | None = None,
    wpo_weights: Array | None = None,
    rpo_alpha: float | None = None,
    pair_valid: Array | None = None,
    sft_scale: Array | None = None,
) -> Array:
    """Compute weighted single- or multi-objective DPO losses (all 16 DPO variants)."""
    loss_types = as_loss_type_tuple(loss_type)
    weights = as_loss_weight_tuple(loss_weights, len(loss_types))
    chosen_lengths = jnp.ones_like(chosen_logps) if chosen_lengths is None else jnp.maximum(chosen_lengths, 1.0)
    rejected_lengths = jnp.ones_like(rejected_logps) if rejected_lengths is None else jnp.maximum(rejected_lengths, 1.0)
    valid_mask = None if pair_valid is None else (pair_valid > 0)

    chosen_scores, rejected_scores = compute_f_divergence_scores(
        chosen_logps - ref_chosen_logps,
        rejected_logps - ref_rejected_logps,
        f_divergence_type=f_divergence_type,
        f_alpha_divergence_coef=f_alpha_divergence_coef,
    )
    delta_score = chosen_scores - rejected_scores
    losses = jnp.zeros_like(chosen_logps)

    for single_type, weight in zip(loss_types, weights, strict=True):
        if single_type == "sigmoid":
            per_seq = _smoothed_sigmoid_loss(delta_score, beta, label_smoothing)
        elif single_type == "hinge":
            per_seq = relu(1 - beta * delta_score)
        elif single_type == "ipo":
            per_seq = (chosen_scores / chosen_lengths - rejected_scores / rejected_lengths - 1 / (2 * beta)) ** 2
        elif single_type == "exo_pair":
            eps = jnp.asarray(label_smoothing, dtype=chosen_logps.dtype)
            per_seq = sigmoid(beta * delta_score) * (log_sigmoid(beta * delta_score) - jnp.log1p(-eps)) + sigmoid(
                -beta * delta_score
            ) * (log_sigmoid(-beta * delta_score) - jnp.log(eps))
        elif single_type == "nca_pair":
            cr, rr = beta * chosen_scores, beta * rejected_scores
            per_seq = -(log_sigmoid(cr) + 0.5 * log_sigmoid(-cr) + 0.5 * log_sigmoid(-rr))
        elif single_type == "robust":
            per_seq = (
                -(1 - label_smoothing) * log_sigmoid(beta * delta_score)
                + label_smoothing * log_sigmoid(-beta * delta_score)
            ) / (1 - 2 * label_smoothing)
        elif single_type == "bco_pair":
            per_seq = -log_sigmoid(beta * chosen_scores) - log_sigmoid(-beta * rejected_scores)
        elif single_type == "sppo_hard":
            per_seq = (chosen_scores - 0.5 / beta) ** 2 + (rejected_scores + 0.5 / beta) ** 2
        elif single_type == "aot":
            a, b = (
                (chosen_logps - rejected_logps, ref_chosen_logps - ref_rejected_logps)
                if f_divergence_type == "reverse_kl"
                else (chosen_scores, rejected_scores)
            )
            per_seq = _aot_loss(a, b, beta=beta, label_smoothing=label_smoothing, valid_mask=valid_mask)
        elif single_type in {"aot_pair", "aot_unpaired"}:
            per_seq = _aot_loss(
                chosen_scores, rejected_scores, beta=beta, label_smoothing=label_smoothing, valid_mask=valid_mask
            )
        elif single_type == "apo_zero":
            per_seq = 1 - sigmoid(beta * chosen_scores) + sigmoid(beta * rejected_scores)
        elif single_type == "apo_down":
            per_seq = sigmoid(beta * chosen_scores) + (1 - sigmoid(beta * delta_score))
        elif single_type == "discopop":
            logits, inv_tau = beta * delta_score, 1.0 / discopop_tau
            per_seq = -log_sigmoid(logits) * sigmoid(-logits * inv_tau) + jnp.exp(
                jnp.minimum(-logits + log_sigmoid(logits * inv_tau), 80.0)
            )
        elif single_type == "sft":
            valid = jnp.ones_like(chosen_lengths, dtype=bool) if valid_mask is None else valid_mask
            scale = (
                valid.sum() / jnp.maximum(jnp.where(valid, chosen_lengths, 0.0).sum(), 1.0)
                if sft_scale is None
                else sft_scale
            )
            per_seq = jnp.where(valid, -chosen_logps * scale, 0.0)
        elif single_type == "sigmoid_norm":
            per_seq = -log_sigmoid(beta * (chosen_scores / chosen_lengths - rejected_scores / rejected_lengths))
        else:
            raise ValueError(f"given loss_type({single_type}) is not valid")

        if wpo_weights is not None:
            per_seq = per_seq * jax.lax.stop_gradient(wpo_weights)
        losses = losses + per_seq * float(weight)

    if rpo_alpha is not None and rpo_alpha > 0.0:
        rpo_term = float(rpo_alpha) * (-chosen_logps / chosen_lengths)
        losses = losses + (jnp.where(valid_mask, rpo_term, 0.0) if valid_mask is not None else rpo_term)
    return losses


def get_dpo_loss_function(loss_type: tp.Any, beta: float, label_smoothing: float | int):
    """Validate DPO loss variant(s) and return the canonical closure."""
    del beta, label_smoothing
    loss_types = as_loss_type_tuple(loss_type)
    if not loss_types:
        raise ValueError("`loss_type` must contain at least one DPO loss variant.")
    for single in loss_types:
        if single not in VALID_DPO_LOSS_TYPES:
            raise ValueError(f"given loss_type({single}) is not valid")

    def _combined_loss(chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps, beta, label_smoothing, **kw):
        return compute_dpo_losses(
            chosen_logps,
            rejected_logps,
            ref_chosen_logps,
            ref_rejected_logps,
            beta=beta,
            label_smoothing=label_smoothing,
            loss_type=loss_types,
            **{
                k: kw[k]
                for k in (
                    "loss_weights",
                    "f_divergence_type",
                    "f_alpha_divergence_coef",
                    "discopop_tau",
                    "chosen_lengths",
                    "rejected_lengths",
                    "wpo_weights",
                    "rpo_alpha",
                    "pair_valid",
                )
                if k in kw
            },
        )

    return _combined_loss


def compute_cpo_loss(
    policy_chosen_logps: jax.Array,
    policy_rejected_logps: jax.Array,
    *,
    beta: float,
    label_smoothing: float,
    loss_type: str,
    simpo_gamma: float,
    alpha: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute the CPO / SimPO / AlphaPO contrastive loss and beta-scaled rewards."""
    if alpha != 0.0:
        chosen_r = -jnp.expm1(jnp.minimum(-alpha * policy_chosen_logps.astype(jnp.float32), 80.0)) / alpha
        rejected_r = -jnp.expm1(jnp.minimum(-alpha * policy_rejected_logps.astype(jnp.float32), 80.0)) / alpha
    else:
        chosen_r, rejected_r = policy_chosen_logps, policy_rejected_logps
    logits = chosen_r - rejected_r

    if loss_type == "simpo":
        losses = _smoothed_sigmoid_loss(logits - simpo_gamma / beta, beta, label_smoothing)
    elif loss_type == "sigmoid":
        losses = _smoothed_sigmoid_loss(logits, beta, label_smoothing)
    elif loss_type == "hinge":
        losses = relu(1.0 - beta * logits)
    elif loss_type == "ipo":
        losses = jnp.square(logits - (1.0 / (2.0 * beta)))
    else:
        raise ValueError(f"Unknown loss type '{loss_type}'. Expected one of ['sigmoid', 'hinge', 'ipo', 'simpo'].")

    return losses, beta * jnp.asarray(chosen_r), beta * jnp.asarray(rejected_r)


def policy_nll_loss(chosen_logps_raw: jax.Array, chosen_lengths: jax.Array) -> jax.Array:
    """Compute token-weighted negative log-likelihood on chosen completions."""
    return -jnp.sum(chosen_logps_raw) / jnp.maximum(jnp.sum(chosen_lengths), 1)


def compute_odds_ratio_loss(
    beta: float, policy_chosen_logps: Array, policy_rejected_logps: Array
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute the ORPO log-odds ratio loss and diagnostics."""
    log_odds = (policy_chosen_logps - policy_rejected_logps) - (
        orpo_log1mexp(policy_chosen_logps) - orpo_log1mexp(policy_rejected_logps)
    )
    ratio = log_sigmoid(log_odds)
    return (
        beta * ratio,
        beta * jax.lax.stop_gradient(policy_chosen_logps),
        beta * jax.lax.stop_gradient(policy_rejected_logps),
        jnp.mean(ratio),
        jnp.mean(log_odds),
    )


KTO_LOSS_TYPES = ("kto", "apo_zero_unpaired")


def build_kto_kl_batch(
    batch: dict[str, jax.Array],
    *,
    is_encoder_decoder: bool = False,
    label_pad_token_id: int = -100,
    padding_value: int = 0,
    truncation_mode: str = "keep_end",
) -> dict[str, jax.Array]:
    """Create a mismatched ``(prompt_i, completion_{(i-1)%B})`` batch for KTO KL estimation."""
    if batch["prompt_input_ids"].shape[0] < 2:
        raise ValueError("KTO's mismatched KL baseline requires at least two rows in the full batch.")
    kl_batch: dict[str, jax.Array] = {
        "prompt_input_ids": batch["prompt_input_ids"],
        "prompt_attention_mask": batch["prompt_attention_mask"],
    }
    for key in ("pixel_values", "pixel_attention_mask", "image_sizes"):
        if key in batch:
            kl_batch[key] = batch[key]

    if is_encoder_decoder or "completion_labels" not in batch:
        for field in (
            "completion_input_ids",
            "completion_attention_mask",
            "completion_labels",
            "completion_decoder_input_ids",
        ):
            if field in batch:
                kl_batch[field] = jnp.roll(batch[field], shift=1, axis=0)
        return kl_batch

    full_ids, full_mask, full_labels = (
        batch["completion_input_ids"],
        batch["completion_attention_mask"],
        batch["completion_labels"],
    )
    seq_len = full_ids.shape[1]
    valid_mask = full_mask != 0
    comp_mask = valid_mask & (full_labels != label_pad_token_id)
    prompt_mask = valid_mask & (~comp_mask)

    prompt_ids_compact = jnp.take_along_axis(full_ids, jnp.argsort(~prompt_mask, axis=1, stable=True), axis=1)
    prompt_len = jnp.sum(prompt_mask, axis=1, dtype=jnp.int32)
    comp_order = jnp.argsort(~comp_mask, axis=1, stable=True)
    rolled_comp_ids = jnp.roll(jnp.take_along_axis(full_ids, comp_order, axis=1), shift=1, axis=0)
    rolled_comp_labels = jnp.roll(jnp.take_along_axis(full_labels, comp_order, axis=1), shift=1, axis=0)
    rolled_comp_len = jnp.roll(jnp.sum(comp_mask, axis=1, dtype=jnp.int32), shift=1, axis=0)

    if truncation_mode == "keep_start":
        eff_prompt_len = jnp.minimum(prompt_len, seq_len)
        eff_comp_len = jnp.minimum(rolled_comp_len, seq_len - eff_prompt_len)
        prompt_offset, comp_offset = jnp.zeros_like(prompt_len), jnp.zeros_like(rolled_comp_len)
    else:
        eff_prompt_len = jnp.maximum(prompt_len - jnp.maximum(prompt_len + rolled_comp_len - seq_len, 0), 0)
        prompt_offset = prompt_len - eff_prompt_len
        eff_comp_len = jnp.minimum(rolled_comp_len, seq_len - eff_prompt_len)
        comp_offset = rolled_comp_len - eff_comp_len

    pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    in_prompt = pos < eff_prompt_len[:, None]
    in_comp = (pos >= eff_prompt_len[:, None]) & (pos < (eff_prompt_len + eff_comp_len)[:, None])
    max_idx = max(seq_len - 1, 0)
    p_idx = jnp.clip(pos + prompt_offset[:, None], 0, max_idx)
    c_idx = jnp.clip(pos - eff_prompt_len[:, None] + comp_offset[:, None], 0, max_idx)

    kl_batch["completion_input_ids"] = jnp.where(
        in_prompt,
        jnp.take_along_axis(prompt_ids_compact, p_idx, axis=1),
        jnp.where(
            in_comp,
            jnp.take_along_axis(rolled_comp_ids, c_idx, axis=1),
            jnp.asarray(padding_value, dtype=full_ids.dtype),
        ),
    )
    kl_batch["completion_attention_mask"] = (in_prompt | in_comp).astype(full_mask.dtype)
    kl_batch["completion_labels"] = jnp.where(
        in_comp,
        jnp.take_along_axis(rolled_comp_labels, c_idx, axis=1),
        jnp.asarray(label_pad_token_id, dtype=full_labels.dtype),
    )
    if "completion_decoder_input_ids" in batch:
        kl_batch["completion_decoder_input_ids"] = jnp.roll(batch["completion_decoder_input_ids"], shift=1, axis=0)
    return kl_batch


def compute_kto_objective(
    policy_logps: jax.Array,
    reference_logps: jax.Array,
    labels: jax.Array,
    *,
    beta: float,
    desirable_weight: float,
    undesirable_weight: float,
    loss_type: str,
    policy_kl_logps: jax.Array | None = None,
    reference_kl_logps: jax.Array | None = None,
    kl: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute the KTO or APO-zero-unpaired loss, rewards, and stop-gradient KL anchor."""
    if loss_type not in KTO_LOSS_TYPES:
        raise ValueError(f"Unsupported KTO loss type: {loss_type}")

    dtype = policy_logps.dtype
    labels_bool = labels.astype(bool)
    chosen_mask, rejected_mask = labels_bool.astype(dtype), (~labels_bool).astype(dtype)
    logratios = policy_logps - reference_logps

    if kl is not None:
        kl = jnp.asarray(kl, dtype=dtype).reshape(())
    elif policy_kl_logps is not None and reference_kl_logps is not None:
        kl = jnp.maximum(jnp.mean(policy_kl_logps - reference_kl_logps), 0.0)
    else:
        kl = jnp.zeros((), dtype=dtype)
    kl = jax.lax.stop_gradient(kl)

    def _safe_sigmoid(x: jax.Array) -> jax.Array:
        return sigmoid(jnp.clip(x, -30.0, 30.0))

    if loss_type == "kto":
        chosen_losses = chosen_mask * (1.0 - _safe_sigmoid(beta * (logratios - kl)))
        rejected_losses = rejected_mask * (1.0 - _safe_sigmoid(beta * (kl - logratios)))
    else:
        chosen_losses = chosen_mask * (1.0 - _safe_sigmoid(beta * logratios))
        rejected_losses = rejected_mask * _safe_sigmoid(beta * logratios)

    total = jnp.maximum(chosen_mask.sum() + rejected_mask.sum(), 1.0)
    loss = (desirable_weight * chosen_losses.sum() + undesirable_weight * rejected_losses.sum()) / total
    return loss, beta * logratios * chosen_mask, beta * logratios * rejected_mask, kl


def bco_class_weights(labels: jax.Array) -> jax.Array:
    """Scale each row by ``B / class_count`` before accumulation or pipeline splitting."""
    chosen = labels.astype(bool)
    count = chosen.sum(dtype=jnp.float32)
    rows = chosen.shape[0]
    return rows / jnp.maximum(jnp.where(chosen, count, rows - count), 1.0)


def bco_reward_moments(chosen, rejected, chosen_mask, rejected_mask, *, rows: float) -> dict[str, jax.Array]:
    """Report additive class reward moments at the accumulation microbatch scale."""
    result: dict[str, jax.Array] = {}
    for name, rewards, mask in (("chosen", chosen, chosen_mask), ("rejected", rejected, rejected_mask)):
        result[f"reward_moments/{name}/sum"] = rewards.mean() * rows
        result[f"reward_moments/{name}/sumsq"] = jnp.square(rewards).mean() * rows
        result[f"reward_moments/{name}/count"] = mask.astype(jnp.float32).mean() * rows
    for key in ("sum", "sumsq", "count"):
        result[f"reward_moments/{key}"] = (
            result[f"reward_moments/chosen/{key}"] + result[f"reward_moments/rejected/{key}"]
        )
    return result


def compute_bco_loss(
    policy_logps: jax.Array,
    reference_logps: jax.Array,
    chosen_mask: jax.Array,
    rejected_mask: jax.Array,
    *,
    beta: float,
    delta: float,
    udm_weights: jax.Array | None = None,
    class_weights: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute the BCO logistic loss and per-example implicit rewards."""
    chosen_f, rejected_f = chosen_mask.astype(policy_logps.dtype), rejected_mask.astype(policy_logps.dtype)
    reward_delta = beta * (policy_logps - reference_logps)
    chosen_r, rejected_r = reward_delta * chosen_f, reward_delta * rejected_f
    chosen_l = jnp.where(chosen_f > 0, -log_sigmoid(chosen_r - delta), 0.0)
    rejected_l = jnp.where(rejected_f > 0, -log_sigmoid(-(rejected_r - delta)), 0.0)
    weighted_r = rejected_l * jnp.where(rejected_mask, udm_weights, 0.0) if udm_weights is not None else rejected_l
    if class_weights is None:
        loss = chosen_l.sum() / jnp.maximum(chosen_f.sum(), 1.0) + weighted_r.sum() / jnp.maximum(rejected_f.sum(), 1.0)
    else:
        loss = jnp.mean((chosen_l + weighted_r) * class_weights)
    return loss, chosen_r, rejected_r, chosen_l, rejected_l, chosen_f, rejected_f


def compute_tpo_losses(
    chosen_logps: Array,
    rejected_logps: Array,
    *,
    beta: float,
    label_smoothing: float,
    loss_type: str,
    tpo_l_gamma: float,
) -> Array:
    """Compute TRL TPO reference-free pairwise losses."""
    delta = chosen_logps - rejected_logps
    if loss_type == "sigmoid":
        return _smoothed_sigmoid_loss(delta, beta, label_smoothing)
    if loss_type == "hinge":
        return jnp.maximum(1 - beta * delta, 0)
    if loss_type == "ipo":
        return (delta - 1 / (2 * beta)) ** 2
    if loss_type == "tpo-l":
        return _smoothed_sigmoid_loss(delta - float(tpo_l_gamma) / float(beta), beta, label_smoothing)
    raise ValueError(f"Unknown TPO loss type: {loss_type!r}. Expected one of 'sigmoid', 'hinge', 'ipo', or 'tpo-l'.")


def compute_xpo_loss_from_logps(
    *,
    policy_on_policy: jax.Array,
    policy_on_ref: jax.Array,
    ref_on_policy: jax.Array,
    ref_on_ref: jax.Array,
    policy_completion_mask: jax.Array,
    ref_completion_mask: jax.Array,
    chosen_mask: jax.Array,
    beta: jax.Array,
    alpha: jax.Array,
    loss_type: jax.Array,
    pair_valid_mask: jax.Array | None = None,
    dpo_denominator: jax.Array | None = None,
    return_diagnostics: bool = False,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Compute XPO loss (DPO/IPO + exploration bonus) and optional diagnostic metrics."""
    pol_pol = sum_masked_logps(policy_on_policy, policy_completion_mask)
    pol_ref = sum_masked_logps(policy_on_ref, ref_completion_mask)
    ref_pol = sum_masked_logps(ref_on_policy, policy_completion_mask)
    ref_ref = sum_masked_logps(ref_on_ref, ref_completion_mask)

    chosen_lr = jnp.where(chosen_mask, pol_pol, pol_ref) - jnp.where(chosen_mask, ref_pol, ref_ref)
    rejected_lr = jnp.where(chosen_mask, pol_ref, pol_pol) - jnp.where(chosen_mask, ref_ref, ref_pol)
    logits = chosen_lr - rejected_lr

    safe_beta = jnp.where(loss_type == 0, jnp.ones_like(beta), beta)
    dpo_losses = jnp.where(loss_type == 0, -jnn.log_sigmoid(beta * logits), (logits - 1.0 / (2.0 * safe_beta)) ** 2)
    xpo_losses = alpha * pol_ref
    if pair_valid_mask is not None:
        valid_f32 = pair_valid_mask.astype(jnp.float32)
        if dpo_denominator is not None:
            denom = jnp.maximum(jnp.asarray(dpo_denominator, dtype=jnp.float32), jnp.float32(1e-8))
        else:
            denom = jnp.maximum(jnp.sum(valid_f32), jnp.float32(1.0))
        dpo_mean = jnp.sum(dpo_losses * valid_f32) / denom
    else:
        dpo_mean = dpo_losses.mean()
    total_loss = dpo_mean + xpo_losses.mean()
    if not return_diagnostics:
        return total_loss

    chosen_r, rejected_r = beta * chosen_lr, beta * rejected_lr
    margin = chosen_r - rejected_r
    kl_pol = sum_masked_logps(policy_on_policy - ref_on_policy, policy_completion_mask)
    kl_ref = sum_masked_logps(policy_on_ref - ref_on_ref, ref_completion_mask)
    return total_loss, {
        "loss_dpo": dpo_mean,
        "loss_xpo": xpo_losses.mean(),
        "kl": jnp.mean((kl_pol - kl_ref) / 2.0),
        "entropy": jnp.mean((-pol_pol - pol_ref) / 2),
        "chosen_rewards": jnp.mean(chosen_r),
        "rejected_rewards": jnp.mean(rejected_r),
        "margin": jnp.mean(margin),
        "accuracy": jnp.mean(margin > 0),
        "beta": beta,
        "alpha": alpha,
    }


def compute_nash_md_loss_from_logps(
    policy_token_logps: jax.Array,
    ref_token_logps: jax.Array,
    completion_mask: jax.Array,
    probabilities: jax.Array,
    step_beta: jax.Array,
    *,
    return_diagnostics: bool = False,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Compute Nash-MD mirror-descent loss with causal reward-to-go KL gradient."""
    mask = completion_mask.astype(policy_token_logps.dtype)
    pol_masked = policy_token_logps * mask
    policy_logps = pol_masked.sum(axis=1)
    log_ratio = pol_masked - ref_token_logps * mask
    future_kl = jnp.cumsum(log_ratio[:, ::-1], axis=1)[:, ::-1]
    kl_loss = (jax.lax.stop_gradient(future_kl) * pol_masked).sum(axis=1)
    score = (probabilities - 0.5) * policy_logps
    loss = (step_beta * kl_loss - score).mean()
    if not return_diagnostics:
        return loss
    return loss, {
        "score": score.mean(),
        "kl": log_ratio.sum(axis=1).mean(),
        "probability": probabilities.mean(),
        "policy_logps": policy_logps.mean(),
    }


for _obj_name, _obj_fn in (
    ("dpo", compute_dpo_losses),
    ("cpo", compute_cpo_loss),
    ("orpo", compute_odds_ratio_loss),
    ("kto", compute_kto_objective),
    ("bco", compute_bco_loss),
    ("tpo", compute_tpo_losses),
    ("xpo", compute_xpo_loss_from_logps),
    ("nash_md", compute_nash_md_loss_from_logps),
):
    register_preference_objective(_obj_name, _obj_fn)


# ---------------------------------------------------------------------------
# 4. Shared SPMD / Eval / MPMD Scheduled Step Helpers
# ---------------------------------------------------------------------------


def call_forward_with_stage(
    forward_fn: tp.Callable[..., tp.Any],
    model: tp.Any,
    batch: dict[str, tp.Any],
    terminal_stage: int | None,
    **extra_kwargs: tp.Any,
) -> tp.Any:
    """Invoke a preference ``forward_fn``, passing ``vocab_shard_stage`` only when accepted."""
    return forward_fn(
        model, batch, **filter_kwargs_for_callable(forward_fn, {"vocab_shard_stage": terminal_stage, **extra_kwargs})
    )


def run_spmd_preference_step(
    state: EasyDeLState,
    batch: dict[str, tp.Any],
    *,
    loss_fn: tp.Callable[[tp.Any, dict[str, tp.Any]], tuple[Array, LossMetrics]],
    is_train: bool,
    learning_rate_fn: tp.Callable | None = None,
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    microbatch_weight_fn: tp.Callable[[tp.Any, dict], Array] | None = None,
    scope_root: str,
    batch_already_prepared: bool = False,
    minibatch_size: int | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Execute standard SPMD preference train or eval step over ``loss_fn``."""
    if not batch_already_prepared:
        with jax.named_scope(scope_root + "/prepare_batch"):
            _, minibatch_size, resolved_spec = make_assertions_and_get_sizes(
                batch=batch,
                gradient_accumulation_steps=gradient_accumulation_steps if is_train else 1,
                batch_partition_spec=partition_spec,
            )
            batch = with_sharding_constraint(batch, resolved_spec, mesh=state.model.mesh, ignore_mpmd=True)

    if not is_train:
        with jax.named_scope(scope_root + "/eval_call"):
            _, metrics = loss_fn(getattr(state, "graphstate", None), batch)
        return metrics

    with jax.named_scope(scope_root + "/grad_and_minibatch"):
        mb_kw = {"microbatch_weight_fn": microbatch_weight_fn} if microbatch_weight_fn is not None else {}
        gradients, metrics = minibatch_call(
            state=state,
            batch=batch,
            minibatch_size=minibatch_size,
            grad_fn=jax.value_and_grad(loss_fn, has_aux=True),
            **mb_kw,
        )
    with jax.named_scope(scope_root + "/update_state"):
        metrics = update_metrics(
            metrics=metrics, learning_rate_fn=learning_rate_fn, step=state.step, gradients=gradients
        )
        state = update_state_respectfully(state=state, gradients=gradients, loss_config=loss_config, metrics=metrics)
    return state, metrics


def make_scheduled_preference_loss(
    call: tp.Any,
    *,
    scope_root: str,
    partition_spec: PartitionSpec | None,
    compute_loss_fn: tp.Callable[[tp.Any, dict[str, tp.Any], int | None], jax.Array],
    module: tp.Any | None = None,
) -> tp.Callable[[spx.State, dict[str, tp.Any]], jax.Array]:
    """Build a zero-leak MPMD scheduled-VJP scalar loss closure."""
    binder_fn = resolve_hook(module, "bind_scheduled_module", bind_scheduled_module)
    constrain_fn = resolve_hook(module, "constrain_scheduled_batch", constrain_scheduled_batch)
    terminal_fn = resolve_hook(module, "_scheduled_terminal_stage_rank", _scheduled_terminal_stage_rank)
    bind_module = make_scheduled_module_binder(call, binder_fn=binder_fn)
    schedule = call.schedule

    def scheduled_loss(tree: spx.State, batch: dict[str, tp.Any]) -> jax.Array:
        with jax.named_scope(scope_root):
            with jax.named_scope(scope_root + "/bind_module"):
                bound = bind_module(tree)
                constrained = constrain_fn(bound, batch, partition_spec)
                terminal_stage = terminal_fn(bound, schedule)
            return compute_loss_fn(bound, constrained, terminal_stage)

    return scheduled_loss


# ---------------------------------------------------------------------------
# 5. PreferenceTrainerMixin & RefLogprobPrecomputerMixin
# ---------------------------------------------------------------------------


def configure_ref_eval_config_override(
    trainer: tp.Any,
    *,
    ref_attr: str = "reference_state",
    graphdef_attr: str = "_eval_reference_graphdef",
    label: str = "eval_config_overrides (reference)",
    fallback_without_selector: bool = True,
    swallow_errors: bool = False,
) -> None:
    """Build an eval-override graphdef for a trainer's frozen reference state."""
    setattr(trainer, graphdef_attr, None)
    overrides = getattr(trainer.arguments, "eval_config_overrides", None)
    ref_state = getattr(trainer, ref_attr, None)
    if trainer._eval_graphdef is None or not overrides or ref_state is None:
        return
    selector = getattr(trainer.arguments, "trainable_selector", None)
    try:
        gdef = trainer._build_config_override_graphdef(
            model=ref_state.model,
            overrides=overrides,
            reference_graphstate=ref_state.graphstate,
            trainable_selector=selector,
            label=label,
            eval_mode=True,
        )
    except ValueError:
        if fallback_without_selector and selector is not None:
            gdef = trainer._build_config_override_graphdef(
                model=ref_state.model,
                overrides=overrides,
                reference_graphstate=ref_state.graphstate,
                trainable_selector=None,
                label=label,
                eval_mode=True,
            )
        elif swallow_errors:
            gdef = None
        else:
            raise
    except Exception:
        if swallow_errors:
            gdef = None
        else:
            raise
    setattr(trainer, graphdef_attr, gdef)


def resolve_ref_eval_extra_args(
    trainer: tp.Any, *, ref_attr: str = "reference_state", graphdef_attr: str = "_eval_reference_graphdef"
) -> tuple[tp.Any]:
    """Return ``(ref_state,)`` swapped with its eval-override graphdef when active."""
    ref_state = getattr(trainer, ref_attr, None)
    eval_gdef = getattr(trainer, graphdef_attr, None)
    if ref_state is not None and eval_gdef is not None:
        ref_state = ref_state.replace(graphdef=eval_gdef)
    return (ref_state,)


def compile_preference_auxiliary(
    forward_fn: tp.Callable,
    *,
    mesh: tp.Any,
    static_argnames: tuple[str, ...],
    out_shardings: tp.Any = None,
    module: tp.Any | None = None,
) -> tp.Callable:
    """Compile an auxiliary preference forward callable through the caller module's hook."""
    fn = resolve_hook(module, "compile_trainer_auxiliary", compile_trainer_auxiliary)
    kwargs: dict[str, tp.Any] = {"mesh": mesh, "static_argnames": static_argnames}
    if out_shardings is not None:
        kwargs["out_shardings"] = out_shardings
    return fn(forward_fn, **kwargs)


def compile_preference_step_pair(
    trainer: tp.Any,
    *,
    train_fn: tp.Callable,
    eval_fn: tp.Callable,
    train_in_shardings: tuple,
    eval_in_shardings: tuple,
    train_static_argnums: tuple[int, ...],
    eval_static_argnums: tuple[int, ...],
    train_out_shardings: tp.Any = None,
    eval_out_shardings: tp.Any = None,
    module: tp.Any | None = None,
) -> TrainerConfigureFunctionOutput:
    """Compile preference train & eval steps through the caller module's hooks."""
    mesh = trainer.model.mesh
    empty_sharding = resolve_hook(module, "replicated_named_sharding", replicated_named_sharding)(mesh)
    compile_fn = resolve_hook(module, "compile_trainer_step", compile_trainer_step)
    args = trainer.arguments

    trainer._runtime_trace("train.compile_wrapper.begin")
    train_step = compile_fn(
        train_fn,
        in_shardings=train_in_shardings,
        out_shardings=(trainer.state_shardings, empty_sharding) if train_out_shardings is None else train_out_shardings,
        donate_argnums=(0,),
        static_argnums=train_static_argnums,
        mesh=mesh,
        schedule=args.mpmd_scheduler,
        arguments=args,
    )
    trainer._runtime_trace("train.compile_wrapper.end")

    trainer._runtime_trace("eval.compile_wrapper.begin")
    eval_step = compile_fn(
        eval_fn,
        in_shardings=eval_in_shardings,
        out_shardings=empty_sharding if eval_out_shardings is None else eval_out_shardings,
        static_argnums=eval_static_argnums,
        mesh=mesh,
        schedule=args.mpmd_scheduler,
        arguments=args,
    )
    trainer._runtime_trace("eval.compile_wrapper.end")

    train_step.static_argnums_ = train_static_argnums
    eval_step.static_argnums_ = eval_static_argnums
    if hasattr(args, "ensure_checkpoint_path"):
        args.ensure_checkpoint_path()
    return TrainerConfigureFunctionOutput(
        sharded_training_step_function=train_step,
        sharded_evaluation_step_function=eval_step,
        mesh=mesh,
        checkpoint_manager=args.get_streaming_checkpointer() if hasattr(args, "get_streaming_checkpointer") else None,
    )


def resolve_ste(arguments: tp.Any, module: tp.Any | None = None) -> tp.Any:
    """Resolve the optional QAT straight-through emulator via the caller module's hook."""
    return resolve_hook(module, "resolve_straight_through_emulator", resolve_straight_through_emulator)(
        quantization_mode=arguments.quantization_mode,
        quantization_group_size=arguments.quantization_group_size,
        quantization_bits=arguments.quantization_bits,
        tensor_straight_through=arguments.tensor_straight_through,
        straight_through_emulator=arguments.straight_through_emulator,
    )


class PreferenceTrainerMixin:
    """Shared init, dataset detection, collator wiring, and reference-eval hooks for preference trainers."""

    _uses_reference_state: tp.ClassVar[bool] = False
    _ref_logps_columns: tp.ClassVar[tuple[tuple[str, ...], ...]] = ()

    @staticmethod
    def _resolve_policy_model(
        model: EasyDeLBaseModule | EasyDeLState | None, *, require_non_none: bool = False
    ) -> EasyDeLBaseModule | EasyDeLState:
        if isinstance(model, str):
            reject_string_model_id(model, role="policy model")
        if require_non_none and model is None:
            raise ValueError("A policy model must be supplied to the trainer.")
        return model  # type: ignore[return-value]

    @staticmethod
    def _resolve_reference_model(
        reference_model: EasyDeLBaseModule | EasyDeLState | None,
    ) -> EasyDeLBaseModule | EasyDeLState | None:
        if isinstance(reference_model, str):
            reject_string_model_id(reference_model, role="reference model")
        return reference_model

    @staticmethod
    def _disable_state_dropout(*states: EasyDeLState | None) -> tuple[EasyDeLState | None, ...]:
        return tuple(disable_state_dropout(state) for state in states)

    def _init_preference_common(
        self,
        *,
        arguments: tp.Any,
        config_cls: type,
        model: EasyDeLBaseModule | EasyDeLState | None,
        processing_class: tp.Any,
        data_collator: tp.Callable | None,
        tfds_cls: type = DataCollatorForPreferenceTFDS,
        grain_cls: type = DataCollatorForPreferenceGrain,
        collator_extra_kwargs: dict[str, tp.Any] | None = None,
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        with_reference: bool = False,
        reference_free: bool = False,
        allow_eos_fallback: bool = False,
        pad_token_override: str | None = None,
        require_model: bool = False,
        require_train_dataset: bool = False,
        train_dataset: tp.Any = None,
    ) -> tuple[EasyDeLState, EasyDeLState | None]:
        """Validate common preference arguments, resolve policy/reference states, pad id, and collators."""
        if arguments is None:
            raise ValueError("arguments cannot be None")
        if not isinstance(arguments, config_cls):
            raise TypeError(f"arguments must be {config_cls.__name__}, got {type(arguments)}")
        if processing_class is None:
            raise ValueError(f"processing_class must be specified for {type(self).__name__}.")
        if require_model and model is None:
            raise ValueError(f"`model` must be supplied to {type(self).__name__}.")
        if require_train_dataset and train_dataset is None:
            raise ValueError(f"`train_dataset` must be provided for {type(self).__name__}.")

        self.arguments = arguments
        self.processing_class = processing_class
        self.truncation_mode = getattr(arguments, "truncation_mode", "keep_end")
        if pad_token_override is not None:
            getattr(processing_class, "tokenizer", processing_class).pad_token = pad_token_override
        if (
            allow_eos_fallback
            and getattr(processing_class, "pad_token_id", None) is None
            and hasattr(processing_class, "eos_token")
        ):
            processing_class.pad_token = processing_class.eos_token

        if arguments.padding_value is not None:
            self.padding_value = arguments.padding_value
        else:
            pad_id = getattr(processing_class, "pad_token_id", None)
            if pad_id is None and hasattr(processing_class, "tokenizer"):
                pad_id = getattr(processing_class.tokenizer, "pad_token_id", None)
            if pad_id is None:
                raise ValueError(
                    f"`padding_value` is not specified in `{config_cls.__name__}`, and `pad_token_id` is missing in "
                    "`processing_class`. Please set `tokenizer.pad_token` or `padding_value` before instantiating."
                )
            self.padding_value = pad_id
        arguments.padding_value = self.padding_value

        model = self._resolve_policy_model(model, require_non_none=require_model)
        model_state = (
            model if isinstance(model, EasyDeLState) else model.to_state(trainable_selector=arguments.trainable_selector)
        )
        if arguments.is_encoder_decoder is not None:
            self.is_encoder_decoder = arguments.is_encoder_decoder
        else:
            self.is_encoder_decoder = bool(
                getattr(getattr(model_state.model, "config", None), "is_encoder_decoder", False)
            )
            arguments.is_encoder_decoder = self.is_encoder_decoder

        ref_state: EasyDeLState | None = None
        if with_reference:
            reference_model = self._resolve_reference_model(reference_model)
            if reference_model is None and not reference_free:
                clone_fn = resolve_hook(sys.modules.get(type(self).__module__), "copy_frozen_policy", copy_frozen_policy)
                ref_state = clone_fn(model_state)
            elif reference_model is not None:
                ref_state = (
                    reference_model
                    if isinstance(reference_model, EasyDeLState)
                    else reference_model.to_state(trainable_selector=arguments.trainable_selector)
                )
            if ref_state is not None:
                ref_state = drop_optimizer_state(ref_state)

        if arguments.disable_dropout:
            if with_reference:
                model_state, ref_state = self._disable_state_dropout(model_state, ref_state)  # type: ignore[assignment]
            else:
                (model_state,) = self._disable_state_dropout(model_state)  # type: ignore[assignment]

        collator_kwargs = {
            "max_prompt_length": arguments.max_prompt_length,
            "max_completion_length": arguments.max_completion_length,
            "pad_token_id": self.padding_value,
            "label_pad_token_id": arguments.label_pad_token_id,
            "is_encoder_decoder": self.is_encoder_decoder,
            **(collator_extra_kwargs or {}),
        }
        self.input_data_collator_tfds = tfds_cls(**collator_kwargs) if data_collator is None else data_collator
        self.input_data_collator_grain = grain_cls(**collator_kwargs) if data_collator is None else data_collator
        if with_reference:
            self.reference_state = ref_state
        return model_state, ref_state

    @staticmethod
    def _source_is_pretokenized(source: ShardedDataSource | None, key: str = "prompt_input_ids") -> bool:
        """Return whether the first row of ``source`` already carries tokenized ``key``."""
        if source is None:
            return False
        try:
            return key in next(iter(source.open_shard(source.shard_names[0])))
        except (StopIteration, IndexError):
            return False

    def _is_pretokenized(self) -> bool:
        return self._source_is_pretokenized(getattr(self, "_train_source", None))

    def _get_preprocess_transform(self) -> tp.Any:
        return None if self._is_pretokenized() else self._build_preprocess_transform()

    def _build_source_from_dataset(self, dataset: tp.Any, *, is_train: bool = True) -> ShardedDataSource | None:
        if dataset is None:
            return None
        source = self._to_sharded_source(dataset)
        if not self._source_is_pretokenized(source):
            transform = self._build_preprocess_transform()
            if transform is not None:
                source = source.transform(transform)
        del is_train
        return source

    def create_grain_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        del max_sequence_length, truncation_mode
        return self.input_data_collator_grain

    def create_tfds_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        del max_sequence_length, truncation_mode
        return self.input_data_collator_tfds

    @property
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        return (self.reference_state,) if self._uses_reference_state else ()

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        return resolve_ref_eval_extra_args(self) if self._uses_reference_state else ()

    def _configure_eval_config_override(self):
        super()._configure_eval_config_override()
        if self._uses_reference_state:
            configure_ref_eval_config_override(self)


class RefLogprobPrecomputerMixin:
    """Shared offline reference log-probability precomputation across DPO, KTO, and BCO trainers."""

    @classmethod
    def _source_has_reference_logps(cls, source: ShardedDataSource | None) -> bool:
        """Check whether the first row of ``source`` satisfies any column group in ``cls._ref_logps_columns``."""
        if source is None:
            return False
        try:
            sample = next(iter(source.open_shard(source.shard_names[0])))
        except (StopIteration, IndexError):
            return False
        return any(all(col in sample for col in group) for group in cls._ref_logps_columns)

    def _precompute_ref_log_probs_for_dataset_split(
        self,
        *,
        dataset_attr: str,
        source_attr: str,
        batch_size: int,
        is_train: bool,
        desc: str,
        columns_fn: tp.Callable[[dict[str, tp.Any]], dict[str, np.ndarray]],
        existing_column_guard: str | None = None,
        check_row_count: bool = False,
        label: str = "reference",
        prepare_fn: tp.Callable[[], None] | None = None,
    ) -> bool:
        """Iterate a split once, score reference log-probs, and attach columns via ``dataset.add_column``."""
        dataset, source = getattr(self, dataset_attr), getattr(self, source_attr)
        if dataset is None or source is None:
            return False
        if existing_column_guard and existing_column_guard in (getattr(dataset, "column_names", None) or ()):
            return True
        if not hasattr(dataset, "add_column"):
            logger.warning(
                "`precompute_ref_log_probs=True` requires a dataset supporting `add_column`; falling back to on-the-fly %s scoring for `%s`.",
                label,
                dataset_attr,
            )
            return False
        if prepare_fn is not None:
            prepare_fn()

        collected: dict[str, list[np.ndarray]] = {}
        data_collator = self.data_collator or (lambda batch: batch)
        batch_iter = self._create_dataloader_from_source(
            source=source, batch_size=batch_size, is_train=is_train, shuffle=False, num_epochs=1, drop_remainder=False
        )
        for raw_batch in tqdm(iterable=batch_iter, desc=desc):
            padded = self._purify_batch(data_collator(raw_batch))
            for col_name, values in columns_fn(padded).items():
                collected.setdefault(col_name, []).append(np.asarray(values))
        if not collected:
            return False

        concatenated = {k: np.concatenate(chunks, axis=0) for k, chunks in collected.items()}
        if check_row_count:
            first_col = next(iter(concatenated.values()))
            ds_len = len(dataset) if hasattr(dataset, "__len__") else None
            if ds_len is not None and int(ds_len) != int(first_col.shape[0]):
                logger.warning(
                    "`precompute_ref_log_probs=True` cannot materialize %s logps for `%s` (%s dataset rows -> %s scored rows).",
                    label,
                    dataset_attr,
                    ds_len,
                    first_col.shape[0],
                )
                return False

        updated = dataset
        for col_name, values in concatenated.items():
            updated = updated.add_column(name=col_name, column=values)
        setattr(self, dataset_attr, updated)
        setattr(self, source_attr, self._build_source_from_dataset(updated))
        return True

    def _run_precompute_dataloaders(
        self,
        *,
        keep_reference_state: bool = False,
        train_batch_size: int | None = None,
        eval_batch_size: int | None = None,
        track_flags: bool = True,
    ) -> None:
        """Precompute reference logps for train/eval splits and drop ``reference_state`` when safe."""
        readiness = []
        for split_cfg in (
            (
                "dataset_train",
                "_train_source",
                "_precomputed_train_ref_log_probs",
                train_batch_size or self.training_batch_size,
                True,
                "Train dataset reference log probs",
            ),
            (
                "dataset_eval",
                "_eval_source",
                "_precomputed_eval_ref_log_probs",
                eval_batch_size or self.evaluation_batch_size,
                False,
                "Eval dataset reference log probs",
            ),
        ):
            ds_attr, src_attr, flag_attr, bs, is_train, desc = split_cfg
            if getattr(self, ds_attr) is None:
                readiness.append(True)
                continue
            ready = bool(getattr(self, flag_attr, False)) if track_flags else False
            if self._source_has_reference_logps(getattr(self, src_attr)):
                ready = True
            elif self.arguments.precompute_ref_log_probs and not ready:
                ready = self._precompute_reference_log_probs_for_split(
                    dataset_attr=ds_attr, source_attr=src_attr, batch_size=bs, is_train=is_train, desc=desc
                )
            if track_flags:
                setattr(self, flag_attr, ready)
            readiness.append(ready)

        if (
            self.arguments.precompute_ref_log_probs
            and not keep_reference_state
            and (self.dataset_train is not None or self.dataset_eval is not None)
            and all(readiness)
            and getattr(self, "reference_state", None) is not None
        ):
            self.reference_state = None
            self._eval_reference_graphdef = None


# ---------------------------------------------------------------------------
# 6. OnlinePreferenceMixin (OnlineDPO / Nash-MD / XPO)
# ---------------------------------------------------------------------------


def ensure_model_state(
    model: EasyDeLBaseModule | EasyDeLState | None,
    *,
    trainable_selector: tp.Any = "parameters",
    state_cls: type = EasyDeLState,
) -> EasyDeLState | None:
    """Convert an ``EasyDeLBaseModule`` to an ``EasyDeLState`` (passing states/``None`` through)."""
    if model is None or isinstance(model, state_cls):
        return model
    return model.to_state(trainable_selector=trainable_selector)


def compile_ref_per_token_logps_fn(
    trainer: tp.Any,
    graphdef: spx.GraphDef,
    *,
    mesh: tp.Any,
    empty_sharding: tp.Any,
    module: tp.Any | None = None,
) -> tp.Callable:
    """Compile a frozen-reference per-token log-probability scorer for online trainers."""
    compile_fn = resolve_hook(module, "compile_trainer_step", compile_trainer_step)

    def _compute(graphtree, graphother, ids, mask, prompt_length: int):
        graphother = jax.tree_util.tree_map(lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x, graphother)
        apply = spx.bind(graphdef, graphtree.merge(graphother, copy=False))
        with apply.mesh:
            ids = with_sharding_constraint(ids, trainer.arguments.step_partition_spec, mesh=apply.mesh, ignore_mpmd=True)
            mask = with_sharding_constraint(
                mask, trainer.arguments.step_partition_spec, mesh=apply.mesh, ignore_mpmd=True
            )
            return get_per_token_logps(
                apply, ids, mask, prompt_length, logprob_vocab_chunk_size=trainer.arguments.logprob_vocab_chunk_size
            )

    compiled = compile_fn(
        _compute,
        mesh=mesh,
        static_argnums=(4,),
        in_shardings=(
            trainer.ref_state.shardings.graphstate,
            trainer.ref_state.shardings.graphother,
            empty_sharding,
            empty_sharding,
        ),
        out_shardings=empty_sharding,
    )

    def _call(graphtree, graphother, ids, mask, prompt_length: int | None = None):
        plen = trainer.arguments.max_prompt_length if prompt_length is None else int(prompt_length)
        return compiled(graphtree, graphother, ids, mask, plen)

    return _call


class OnlinePreferenceMixin:
    """Shared scheduling, reward scoring, single-rollout, and eval-ref override for online preference trainers."""

    @staticmethod
    def _normalize_single_reward_func(
        reward_funcs: collections.abc.Sequence[tp.Callable] | tp.Callable | None,
        trainer_name: str,
        *,
        allow_none: bool = False,
    ) -> list[tp.Any] | None:
        if reward_funcs is None:
            if allow_none:
                return None
            raise ValueError(f"{trainer_name} requires at least one reward function.")
        rf_list = (
            list(reward_funcs)
            if isinstance(reward_funcs, collections.abc.Sequence) and not isinstance(reward_funcs, (str, bytes))
            else [reward_funcs]
        )
        if len(rf_list) != 1:
            raise ValueError(f"{trainer_name} only supports a single reward function/model.")
        return [drop_optimizer_state(rf) if isinstance(rf, EasyDeLState) else rf for rf in rf_list]

    def _sync_current_step(self, state: EasyDeLState | None) -> None:
        step = getattr(state, "step", None)
        if step is None:
            return
        try:
            self._current_step = int(jax.device_get(step))
        except Exception:
            pass

    def _schedule_value(self, schedule: tp.Any, default: float, *, step: int | None = None) -> float:
        if isinstance(schedule, collections.abc.Sequence):
            if not schedule:
                return default
            if self.max_training_steps is None or self.arguments.num_train_epochs <= 0:
                return float(schedule[0])
            steps_per_epoch = max(self.max_training_steps // self.arguments.num_train_epochs, 1)
            current_step = int(getattr(self, "_current_step", 0)) if step is None else int(step)
            return float(schedule[min(max(current_step, 0) // steps_per_epoch, len(schedule) - 1)])
        return float(default if schedule is None else schedule)

    def _configure_online_ref_eval_override(self) -> None:
        self._eval_ref_graphdef = None
        overrides = getattr(self.arguments, "eval_config_overrides", None)
        if self._eval_graphdef is not None and overrides and self.ref_state is not None:
            ref_gs = self.ref_state.graphstate
            if hasattr(ref_gs, "items"):
                selected = {(c, p) for c, p, _ in ref_gs.items()}

                def ref_selector(v, path):
                    return (v.kind, path) in selected
            else:
                ref_selector = None
            self._eval_ref_graphdef = self._build_config_override_graphdef(
                model=self.ref_state.model,
                overrides=overrides,
                reference_graphstate=ref_gs,
                trainable_selector=ref_selector,
                label="eval_config_overrides (reference)",
                eval_mode=True,
            )

    def _resolve_active_ref_state(self, is_train: bool) -> EasyDeLState | None:
        ref_state = self.ref_state
        eval_gdef = getattr(self, "_eval_ref_graphdef", None)
        if not is_train and eval_gdef is not None and ref_state is not None:
            return ref_state.replace(graphdef=eval_gdef)
        return ref_state

    def _get_reward_processing_classes(self) -> list[tp.Any]:
        procs = self.reward_processing_classes
        if procs is None:
            return [None] * len(self.reward_funcs)
        if isinstance(procs, (list, tuple)):
            if not procs:
                return [None] * len(self.reward_funcs)
            return (
                list(procs) * len(self.reward_funcs) if len(procs) == 1 and len(self.reward_funcs) > 1 else list(procs)
            )
        return [procs] * len(self.reward_funcs)

    @staticmethod
    def _apply_missing_eos_penalty(
        scores: jax.Array,
        completion_ids: jax.Array,
        completion_mask: jax.Array,
        eos_token_id: tp.Any,
        penalty: float | None,
    ) -> jax.Array:
        if penalty is None or eos_token_id is None:
            return scores
        eos_ids = eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id]
        if not eos_ids:
            return scores
        from ._shared.rollout_consistency import match_array_sharding

        eos_arr = match_array_sharding(completion_ids, eos_ids)
        has_eos = (jnp.isin(completion_ids, eos_arr) & completion_mask.astype(bool)).any(axis=1)
        return scores - match_array_sharding(scores, jnp.where(has_eos, 0.0, penalty))

    def _prepare_online_batch(
        self, state: EasyDeLState, batch: dict[str, tp.Any]
    ) -> tuple[dict[str, tp.Any], dict[str, tp.Any]]:
        self._sync_current_step(state)
        batch = self._apply_user_data_collator(batch)
        sidechannels = self._extract_reward_batch_sidechannels(batch)
        batch = self._purify_batch(batch)
        return batch, {**batch, **sidechannels}

    def _rollout_single(
        self, prompt_ids: jax.Array, prompt_mask: jax.Array, *, state: EasyDeLState, **extra_kwargs: tp.Any
    ) -> tp.Any:
        results = self.rollout(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            state=state,
            apply_chat_template=False,
            shard_inputs=False,
            all_gather=False,
            config_overrides={"num_return_sequences": 1},
            **extra_kwargs,
        )
        jax.block_until_ready(results.sequences)
        return results

    def _log_generation_sources(
        self, state: EasyDeLState, prompts: tp.Any, prompt_mask: tp.Any, entries: tuple[tuple[tp.Any, ...], ...]
    ) -> None:
        for src, c_txt, c_id, c_m, g_t, reas, tools in entries:
            kw: dict[str, tp.Any] = dict(
                state=state,
                prompts=prompts,
                completions=c_txt,
                completion_ids=c_id,
                completion_mask=c_m,
                generation_time=g_t,
                reasoning=reas,
                tool_calls=tools,
                source=src,
            )
            if prompt_mask is not None:
                kw["prompt_mask"] = prompt_mask
            self._log_training_generations_to_wandb(**kw)

    def _extract_rollout_text_metadata(
        self, results: tp.Any, completion_ids: jax.Array, *, decode_if_missing: bool = True
    ) -> tuple[list[str] | None, list[str], list[str | None], list[tp.Any]]:
        texts = self._coerce_generation_texts(results.text)
        if decode_if_missing and not texts:
            texts = list(
                self.processing_class.batch_decode(np.asarray(jax.device_get(completion_ids)), skip_special_tokens=True)
            )
        raw_texts = self._coerce_generation_texts(results.raw_text, fallback=texts)
        target_len = len(texts) if texts else int(completion_ids.shape[0])
        return (
            texts or None,
            raw_texts,
            self._coerce_optional_generation_texts(results.reasoning, target_len=target_len),
            self._coerce_generation_metadata_list(results.tool_calls, target_len=target_len),
        )

    def _score_online_rewards(
        self,
        *,
        prompt_texts: list[str] | None,
        completion_texts: list[str] | None,
        prompt_ids: jax.Array | None = None,
        prompt_mask: jax.Array | None = None,
        completion_ids: jax.Array | None = None,
        completion_mask: jax.Array | None = None,
        raw_text: list[str] | None = None,
        reasoning: list[str | None] | None = None,
        tool_calls: list[tp.Any | None] | None = None,
        batch: dict[str, tp.Any] | None = None,
        allow_token_direct_rm: bool = False,
    ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        """Score completions using configured reward states or callables (shared by Nash-MD and XPO)."""
        rewards: list[jnp.ndarray] = []
        breakdown: dict[str, jnp.ndarray] = {}
        for reward_func, reward_proc in zip(self.reward_funcs, self._get_reward_processing_classes(), strict=False):
            name = getattr(reward_func, "__name__", None) or reward_func.__class__.__name__
            if (
                allow_token_direct_rm
                and isinstance(reward_func, EasyDeLState)
                and prompt_ids is not None
                and (reward_proc is None or reward_proc is self.processing_class)
            ):
                inputs = {
                    "input_ids": jnp.concatenate([prompt_ids, completion_ids], axis=1),
                    "attention_mask": jnp.concatenate([prompt_mask, completion_mask], axis=1),
                }
                logits = reward_func.apply_fn(
                    reward_func.graphdef, reward_func.graphstate, reward_func.graphother, inputs
                ).logits
                values = jnp.asarray(reward_scores(logits), dtype=jnp.float32)
            elif isinstance(reward_func, EasyDeLState):
                if prompt_texts is None or completion_texts is None:
                    raise ValueError(
                        "Text prompts are required for text-based reward functions or mismatched tokenizers."
                    )
                if reward_proc is None:
                    raise ValueError("Reward processing class must be provided when using EasyDeL reward models.")
                tokenized = reward_proc(
                    [p + c for p, c in zip(prompt_texts, completion_texts, strict=False)],
                    return_tensors="np",
                    padding="max_length",
                    padding_side="right",
                    add_special_tokens=False,
                    truncation=True,
                    return_attention_mask=True,
                    max_length=self.arguments.max_length,
                )
                logits = reward_func.apply_fn(
                    reward_func.graphdef, reward_func.graphstate, reward_func.graphother, dict(tokenized)
                ).logits
                values = jnp.asarray(reward_scores(logits), dtype=jnp.float32)
            else:
                if prompt_texts is None or completion_texts is None:
                    raise ValueError(
                        "Text prompts are required for text-based reward functions or mismatched tokenizers."
                    )
                call_kwargs = self._build_reward_call_kwargs(
                    reward_func,
                    prompts=prompt_texts,
                    completions=completion_texts,
                    raw_completions=raw_text,
                    prompt_texts=prompt_texts,
                    completion_texts=completion_texts,
                    raw_text=raw_text,
                    reasoning=reasoning,
                    tool_calls=tool_calls,
                    batch=batch,
                    max_length=self.arguments.max_length,
                )
                values = jnp.asarray(np.asarray(list(reward_func(**call_kwargs)), dtype=np.float32))
            rewards.append(values)
            breakdown[name] = values

        check_reward_rows(self, *rewards)
        return preference_rewards(rewards, getattr(self, "reward_weights", None)), breakdown


__all__ = [
    "KTO_LOSS_TYPES",
    "PREFERENCE_OBJECTIVES",
    "VALID_DPO_LOSS_TYPES",
    "OnlinePreferenceMixin",
    "PreferenceTrainerMixin",
    "RefLogprobPrecomputerMixin",
    "as_loss_type_tuple",
    "as_loss_weight_tuple",
    "as_numeric_array",
    "bco_class_weights",
    "bco_reward_moments",
    "build_kto_kl_batch",
    "call_forward_with_stage",
    "compile_preference_auxiliary",
    "compile_preference_step_pair",
    "compile_ref_per_token_logps_fn",
    "compute_bco_loss",
    "compute_cpo_loss",
    "compute_dpo_losses",
    "compute_dpo_outputs_from_hidden_states",
    "compute_f_divergence_scores",
    "compute_kto_objective",
    "compute_nash_md_loss_from_logps",
    "compute_odds_ratio_loss",
    "compute_pair_completion_logps",
    "compute_prompt_completion_logps",
    "compute_token_logps_chunked",
    "compute_tpo_losses",
    "compute_wpo_log_denom",
    "compute_xpo_loss_from_logps",
    "configure_ref_eval_config_override",
    "copy_array_leaves",
    "ensure_model_state",
    "get_dpo_loss_function",
    "get_preference_objective",
    "is_concrete_floating_array",
    "ld_logp_weights",
    "make_scheduled_preference_loss",
    "orpo_concatenated_inputs",
    "orpo_get_batch_logps",
    "orpo_get_batch_mean_logit_summaries",
    "orpo_log1mexp",
    "policy_nll_loss",
    "register_preference_objective",
    "require_scoreable_labels",
    "require_tpo_gold",
    "resolve_hook",
    "resolve_ref_eval_extra_args",
    "resolve_ste",
    "run_packed_orpo_forward",
    "run_pair_preference_forward",
    "run_spmd_preference_step",
    "run_unary_preference_forward",
    "sort_valid_prefix",
    "strip_encoder_decoder_prefix_labels",
    "sum_masked_logps",
    "tpo_concatenated_inputs",
]
