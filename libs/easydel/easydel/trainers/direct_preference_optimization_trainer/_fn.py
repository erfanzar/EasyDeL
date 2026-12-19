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
"""Direct Preference Optimization (DPO) forward, loss, and SPMD/MPMD step functions."""

from __future__ import annotations

import sys
import typing as tp

import jax
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array
from spectrax import with_sharding_constraint

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .. import _preference_base as _pb
from .._preference_base import (
    compute_dpo_losses,
    make_scheduled_preference_loss,
    run_pair_preference_forward,
    run_spmd_preference_step,
)
from .._shared import apply_paired_truncation, concatenated_inputs
from ..training_utils import (
    ScheduledLossAdapter,
    _scheduled_terminal_stage_rank,
    _slice_batch_for_scheduled_step,
    bind_scheduled_module,
    constrain_scheduled_batch,
    make_assertions_and_get_sizes,
    prepare_scheduled_reference_outputs,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
)
from ..utils import pad_to_length
from .dpo_config import LOSS_FN_VARIANTS

_VALID_LOSS_TYPES = _pb.VALID_DPO_LOSS_TYPES
_as_loss_type_tuple = _pb.as_loss_type_tuple
_as_loss_weight_tuple = _pb.as_loss_weight_tuple
_compute_dpo_outputs_from_hidden_states = _pb.compute_dpo_outputs_from_hidden_states
_compute_f_divergence_scores = _pb.compute_f_divergence_scores
_compute_token_logps_chunked = _pb.compute_token_logps_chunked
_compute_wpo_log_denom = _pb.compute_wpo_log_denom
_ld_logp_weights = _pb.ld_logp_weights
_sort_valid_prefix = _pb.sort_valid_prefix
get_loss_function = _pb.get_dpo_loss_function


def _get_reference_logps_from_batch(batch: dict[str, tp.Any]) -> tuple[tp.Any | None, tp.Any | None]:
    """Read reference log-prob columns from canonical or legacy batch keys."""
    ref_chosen = batch.get("ref_chosen_logps")
    if ref_chosen is None:
        ref_chosen = batch.get("reference_chosen_log_probs")
    ref_rejected = batch.get("ref_rejected_logps")
    if ref_rejected is None:
        ref_rejected = batch.get("reference_rejected_log_probs")
    return ref_chosen, ref_rejected


def concatenated_forward(
    model: EasyDeLBaseModule,
    batch: dict[str, list | Array],
    is_encoder_decoder: bool,
    label_pad_token_id: int,
    padding_value: int,
    max_length: int | None = None,
    truncation_mode: str = "keep_end",
    aux_loss_enabled: bool = False,
    loss_type: str = "sigmoid",
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
    use_weighting: bool = False,
    ld_alpha: float | None = None,
    return_mean_logits: bool = True,
) -> dict[str, Array]:
    """Run ``model`` on concatenated chosen/rejected sequences and produce DPO log-probs."""
    return run_pair_preference_forward(
        model,
        batch,
        is_encoder_decoder=is_encoder_decoder,
        label_pad_token_id=label_pad_token_id,
        padding_value=padding_value,
        max_length=max_length,
        truncation_mode=truncation_mode,
        aux_loss_enabled=aux_loss_enabled,
        loss_type=loss_type,
        logprob_vocab_chunk_size=logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
        variant="dpo",
        use_weighting=use_weighting,
        ld_alpha=ld_alpha,
        return_mean_logits=return_mean_logits,
    )


def _reduce_pair_losses(losses: Array, model_output: dict) -> Array:
    """Average per-pair losses, ignoring rows excluded by ``pair_valid``."""
    pair_valid = model_output.get("pair_valid")
    if pair_valid is None:
        return losses.mean()
    return jnp.sum(jnp.where(pair_valid > 0, losses, 0.0)) / jnp.maximum(jnp.sum(pair_valid), 1.0)


def _resolve_dpo_forward_mask_config(concatenated_forward_fn: tp.Callable | None) -> tuple[bool, int | None, str]:
    """Extract static mask/truncation knobs bound onto ``concatenated_forward_fn``."""
    fn: tp.Any = concatenated_forward_fn
    seen: set[int] = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        kw = getattr(fn, "keywords", None)
        if isinstance(kw, dict) and any(k in kw for k in ("is_encoder_decoder", "max_length", "truncation_mode")):
            return (
                bool(kw.get("is_encoder_decoder", False)),
                kw.get("max_length", None),
                str(kw.get("truncation_mode", "keep_end")),
            )
        fn = getattr(fn, "__wrapped__", None) or getattr(fn, "func", None)
    return False, None, "keep_end"


def _dpo_counts(
    minibatch: dict, *, is_encoder_decoder: bool, max_length: int | None, truncation_mode: str
) -> tuple[Array, Array]:
    """Compute valid pair count and supervised chosen token count matching ``concatenated_forward``."""
    num_examples = minibatch["prompt_input_ids"].shape[0]
    chosen_attn, rejected_attn = minibatch["chosen_attention_mask"], minibatch["rejected_attention_mask"]
    chosen_loss = minibatch.get("chosen_loss_mask")
    rejected_loss = minibatch.get("rejected_loss_mask")
    has_explicit = chosen_loss is not None or rejected_loss is not None
    chosen_loss = jnp.ones_like(chosen_attn) if chosen_loss is None else jnp.asarray(chosen_loss)
    rejected_loss = jnp.ones_like(rejected_attn) if rejected_loss is None else jnp.asarray(rejected_loss)

    max_len = max(chosen_attn.shape[1], rejected_attn.shape[1])
    comp_attn = jnp.concatenate(
        (pad_to_length(chosen_attn, max_len, pad_value=0), pad_to_length(rejected_attn, max_len, pad_value=0)), axis=0
    )
    comp_loss = jnp.concatenate(
        (pad_to_length(chosen_loss, max_len, pad_value=0), pad_to_length(rejected_loss, max_len, pad_value=0)), axis=0
    )
    comp_scoring = comp_attn * comp_loss.astype(comp_attn.dtype)
    if is_encoder_decoder:
        loss_mask = comp_scoring.astype(jnp.bool_)
    else:
        prompt_attn = jnp.concatenate([minibatch["prompt_attention_mask"], minibatch["prompt_attention_mask"]], axis=0)
        (loss_mask,) = apply_paired_truncation(
            jnp.concatenate([jnp.zeros_like(prompt_attn), comp_scoring], axis=1),
            max_length=max_length,
            truncation_mode=truncation_mode,
        )
        loss_mask = jnp.roll(loss_mask, shift=-1, axis=1).astype(jnp.bool_).at[:, -1].set(False)

    scored = loss_mask.astype(jnp.int32).sum(-1)
    chosen_scored, rejected_scored = scored[:num_examples], scored[num_examples:]
    if not has_explicit:
        return jnp.asarray(num_examples, jnp.float32), jnp.maximum(chosen_scored, 1).sum(dtype=jnp.float32)
    pair_valid = ((chosen_scored > 0) & (rejected_scored > 0)).astype(jnp.float32)
    return pair_valid.sum(), (chosen_scored * pair_valid).sum()


def _with_sft_scale(batch: dict, forward: tp.Callable, loss_type) -> dict:
    """Attach a logical-batch SFT token denominator scale before microbatch/pipeline splitting."""
    if "sft" not in _as_loss_type_tuple(loss_type):
        return batch
    is_enc, max_len, trunc = _resolve_dpo_forward_mask_config(forward)
    pairs, tokens = _dpo_counts(batch, is_encoder_decoder=is_enc, max_length=max_len, truncation_mode=trunc)
    return {
        **batch,
        "_sft_scale": jnp.broadcast_to(pairs / jnp.maximum(tokens, 1.0), (batch["prompt_input_ids"].shape[0],)),
    }


def _make_dpo_microbatch_weight_fn(
    batch: dict,
    *,
    concatenated_forward_fn: tp.Callable | None,
    loss_type: str | tuple[str, ...] | list[str],
    use_weighting: bool,
    rpo_alpha: float | None,
) -> tp.Callable[[tp.Any, dict], Array] | None:
    """Build a valid-pair microbatch weight function when explicit preference loss masks are present."""
    del loss_type, use_weighting, rpo_alpha
    if batch.get("chosen_loss_mask") is None and batch.get("rejected_loss_mask") is None:
        return None
    is_enc, max_len, trunc = _resolve_dpo_forward_mask_config(concatenated_forward_fn)
    return lambda _tree, mb: _dpo_counts(mb, is_encoder_decoder=is_enc, max_length=max_len, truncation_mode=trunc)[0]


def _evaluate_dpo_outputs(
    model_output: dict[str, Array],
    call_batch: dict[str, tp.Any],
    ref_chosen: Array,
    ref_rejected: Array,
    *,
    beta: float,
    label_smoothing: float,
    loss_type: LOSS_FN_VARIANTS | tuple[str, ...],
    loss_weights: tuple[float, ...] | None,
    f_divergence_type: str,
    f_alpha_divergence_coef: float,
    use_weighting: bool,
    discopop_tau: float,
    rpo_alpha: float | None,
    include_aux: bool,
    include_sft_scale: bool,
) -> tuple[Array, Array, Array]:
    chosen_logps, rejected_logps = model_output["chosen_logps"], model_output["rejected_logps"]
    losses = compute_dpo_losses(
        chosen_logps,
        rejected_logps,
        ref_chosen,
        ref_rejected,
        beta=beta,
        label_smoothing=label_smoothing,
        loss_type=loss_type,
        loss_weights=loss_weights,
        f_divergence_type=f_divergence_type,
        f_alpha_divergence_coef=f_alpha_divergence_coef,
        discopop_tau=discopop_tau,
        chosen_lengths=model_output.get("chosen_lengths"),
        rejected_lengths=model_output.get("rejected_lengths"),
        wpo_weights=model_output.get("wpo_weights") if use_weighting else None,
        rpo_alpha=rpo_alpha,
        pair_valid=model_output.get("pair_valid"),
        sft_scale=call_batch["_sft_scale"][0] if (include_sft_scale and "_sft_scale" in call_batch) else None,
    )
    if include_aux and (aux_loss := model_output.get("aux_loss")) is not None:
        losses = losses + aux_loss
    return _reduce_pair_losses(losses, model_output), chosen_logps, rejected_logps


def training_step(
    state: EasyDeLState,
    batch: dict,
    reference_state: EasyDeLState | None,
    learning_rate_fn: tp.Callable,
    concatenated_forward: tp.Callable,
    beta: float = 0.1,
    label_smoothing: float = 0,
    loss_type: LOSS_FN_VARIANTS | tuple[str, ...] = "sigmoid",
    loss_weights: tuple[float, ...] | None = None,
    f_divergence_type: str = "reverse_kl",
    f_alpha_divergence_coef: float = 0.5,
    use_weighting: bool = False,
    discopop_tau: float = 0.05,
    ld_alpha: float | None = None,
    rpo_alpha: float | None = None,
    reference_free: bool = False,
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics]:
    """Run one DPO training step (forward, loss, backward, optimizer update)."""
    scope_root = "easydel/trainer/dpo/train_step"
    with jax.named_scope(scope_root + "/prepare_batch"):
        batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch, gradient_accumulation_steps=gradient_accumulation_steps, batch_partition_spec=partition_spec
        )
        batch = with_sharding_constraint(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True)

    if not reference_free:
        with jax.named_scope(scope_root + "/reference_forward"):
            ref_chosen, ref_rejected = _get_reference_logps_from_batch(batch)
            if ref_chosen is None or ref_rejected is None:
                rfm = state.model if reference_state is None else reference_state.model
                num_accum = batch_size // minibatch_size
                if num_accum > 1:

                    def _ref_mb(_, start_idx):
                        mb = _slice_batch_for_scheduled_step(batch, batch_size, start_idx, minibatch_size, dynamic=True)
                        mb_out = jax.lax.stop_gradient(concatenated_forward(rfm, mb, ld_alpha=ld_alpha))
                        return None, (mb_out["chosen_logps"], mb_out["rejected_logps"])

                    _, (mb_c, mb_r) = lax.scan(
                        _ref_mb, None, jnp.arange(num_accum, dtype=jnp.int32) * minibatch_size, length=num_accum
                    )
                    ref_chosen, ref_rejected = mb_c.reshape((batch_size,)), mb_r.reshape((batch_size,))
                else:
                    ref_out = jax.lax.stop_gradient(concatenated_forward(rfm, batch, ld_alpha=ld_alpha))
                    ref_chosen, ref_rejected = ref_out["chosen_logps"], ref_out["rejected_logps"]
            if "ref_chosen_logps" not in batch or "ref_rejected_logps" not in batch:
                batch = {**batch, "ref_chosen_logps": ref_chosen, "ref_rejected_logps": ref_rejected}

    def calculate_loss(tree: spx.State, call_batch: dict):
        with jax.named_scope(scope_root + "/loss_fn"):
            if straight_through_emulator is not None:
                tree = straight_through_emulator(tree)
            out = concatenated_forward(state.merge(tree=tree), call_batch, ld_alpha=ld_alpha)
            if reference_free:
                rc, rr = jnp.zeros_like(out["chosen_logps"]), jnp.zeros_like(out["rejected_logps"])
            else:
                rc, rr = (
                    jax.lax.stop_gradient(call_batch["ref_chosen_logps"]),
                    jax.lax.stop_gradient(call_batch["ref_rejected_logps"]),
                )
            loss, c_lp, r_lp = _evaluate_dpo_outputs(
                out,
                call_batch,
                rc,
                rr,
                beta=beta,
                label_smoothing=label_smoothing,
                loss_type=loss_type,
                loss_weights=loss_weights,
                f_divergence_type=f_divergence_type,
                f_alpha_divergence_coef=f_alpha_divergence_coef,
                use_weighting=use_weighting,
                discopop_tau=discopop_tau,
                rpo_alpha=rpo_alpha,
                include_aux=True,
                include_sft_scale=True,
            )
            metrics = LossMetrics(
                loss=loss,
                rejected_rewards=beta * jax.lax.stop_gradient(r_lp - rr),
                chosen_rewards=beta * jax.lax.stop_gradient(c_lp - rc),
            )
            return metrics.loss, metrics

    if gradient_accumulation_steps > 1:
        batch = _with_sft_scale(batch, concatenated_forward, loss_type)
    weight_fn = (
        _make_dpo_microbatch_weight_fn(
            batch,
            concatenated_forward_fn=concatenated_forward,
            loss_type=loss_type,
            use_weighting=use_weighting,
            rpo_alpha=rpo_alpha,
        )
        if gradient_accumulation_steps > 1
        else None
    )
    return tp.cast(
        tuple[EasyDeLState, LossMetrics],
        run_spmd_preference_step(
            state,
            batch,
            loss_fn=calculate_loss,
            is_train=True,
            learning_rate_fn=learning_rate_fn,
            loss_config=loss_config,
            partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            microbatch_weight_fn=weight_fn,
            scope_root=scope_root,
            batch_already_prepared=True,
            minibatch_size=minibatch_size,
        ),
    )


def _prepare_dpo_scheduled_batch(call) -> dict[str, tp.Any]:
    return _with_sft_scale(
        _prepare_dpo_reference_batch(call), call.get("concatenated_forward"), call.get("loss_type", "sigmoid")
    )


def _prepare_dpo_reference_batch(call) -> dict[str, tp.Any]:
    batch = dict(call.batch)
    ref_chosen, ref_rejected = _get_reference_logps_from_batch(batch)
    if ref_chosen is not None and ref_rejected is not None:
        return batch
    return prepare_scheduled_reference_outputs(
        call,
        reference_state_field="reference_state",
        forward_field="concatenated_forward",
        output_to_batch={"chosen_logps": "ref_chosen_logps", "rejected_logps": "ref_rejected_logps"},
        forward_kwargs={"ld_alpha": call.get("ld_alpha")} if call.get("ld_alpha") is not None else None,
        skip_field="reference_free",
        missing_error="DPO scheduled MPMD training requires reference_state and concatenated_forward.",
    )


def _dpo_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    base_key = scheduled_loss_cache_key(
        call,
        value_fields=(
            "beta",
            "label_smoothing",
            "loss_type",
            "loss_weights",
            "f_divergence_type",
            "f_alpha_divergence_coef",
            "use_weighting",
            "discopop_tau",
            "ld_alpha",
            "rpo_alpha",
            "reference_free",
            "partition_spec",
        ),
        object_fields=("concatenated_forward", "straight_through_emulator"),
    )
    has_mask = (call.batch.get("chosen_loss_mask") is not None) or (call.batch.get("rejected_loss_mask") is not None)
    return (*base_key, ("has_explicit_loss_mask", has_mask))


def _make_dpo_scheduled_weight(call):
    return _make_dpo_microbatch_weight_fn(
        call.batch,
        concatenated_forward_fn=call.get("concatenated_forward"),
        loss_type=call.get("loss_type", "sigmoid"),
        use_weighting=bool(call.get("use_weighting", False)),
        rpo_alpha=call.get("rpo_alpha"),
    )


def _make_dpo_scheduled_loss(call):
    """Build a SpectraX-scheduled DPO scalar-loss closure for ``call``."""
    forward_fn = call.get("concatenated_forward")
    beta, label_smoothing = call.get("beta", 0.1), call.get("label_smoothing", 0)
    loss_type, loss_weights = call.get("loss_type", "sigmoid"), call.get("loss_weights")
    f_div, f_alpha = call.get("f_divergence_type", "reverse_kl"), call.get("f_alpha_divergence_coef", 0.5)
    use_weighting, discopop_tau = bool(call.get("use_weighting", False)), call.get("discopop_tau", 0.05)
    ld_alpha, rpo_alpha = call.get("ld_alpha"), call.get("rpo_alpha")
    reference_free, partition_spec = bool(call.get("reference_free", False)), call.get("partition_spec")

    def _compute(module, batch, terminal_rank):
        out = forward_fn(module, batch, vocab_shard_stage=terminal_rank, ld_alpha=ld_alpha)
        if reference_free:
            rc, rr = jnp.zeros_like(out["chosen_logps"]), jnp.zeros_like(out["rejected_logps"])
        else:
            rc, rr = _get_reference_logps_from_batch(batch)
            if rc is None or rr is None:
                raise RuntimeError("DPO scheduled MPMD loss requires precomputed reference log-probs in the batch.")
            rc, rr = jax.lax.stop_gradient(rc), jax.lax.stop_gradient(rr)
        loss, _, _ = _evaluate_dpo_outputs(
            out,
            batch,
            rc,
            rr,
            beta=beta,
            label_smoothing=label_smoothing,
            loss_type=loss_type,
            loss_weights=loss_weights,
            f_divergence_type=f_div,
            f_alpha_divergence_coef=f_alpha,
            use_weighting=use_weighting,
            discopop_tau=discopop_tau,
            rpo_alpha=rpo_alpha,
            include_aux=True,
            include_sft_scale=True,
        )
        return loss

    return make_scheduled_preference_loss(
        call,
        scope_root="easydel/trainer/dpo/scheduled_loss",
        partition_spec=partition_spec,
        compute_loss_fn=_compute,
        module=sys.modules[__name__],
    )


register_scheduled_loss_adapter(
    step_fn=training_step,
    adapter=ScheduledLossAdapter(
        name="dpo",
        make_loss=_make_dpo_scheduled_loss,
        make_cache_key=_dpo_scheduled_loss_cache_key,
        prepare_batch=_prepare_dpo_scheduled_batch,
        make_microbatch_weight=_make_dpo_scheduled_weight,
    ),
)


def evaluation_step(
    state: EasyDeLState,
    batch: dict,
    reference_state: EasyDeLState | None,
    concatenated_forward: tp.Callable,
    beta: float = 0.1,
    label_smoothing: float = 0,
    loss_type: LOSS_FN_VARIANTS | tuple[str, ...] = "sigmoid",
    loss_weights: tuple[float, ...] | None = None,
    f_divergence_type: str = "reverse_kl",
    f_alpha_divergence_coef: float = 0.5,
    use_weighting: bool = False,
    discopop_tau: float = 0.05,
    ld_alpha: float | None = None,
    rpo_alpha: float | None = None,
    reference_free: bool = False,
    partition_spec: PartitionSpec | None = None,
) -> LossMetrics:
    """Run one DPO evaluation step (forward only, no parameter update)."""

    def calculate_loss(tree: spx.State, call_batch: dict):
        out = concatenated_forward(state.merge(tree), call_batch, ld_alpha=ld_alpha)
        if reference_free:
            rc, rr = jnp.zeros_like(out["chosen_logps"]), jnp.zeros_like(out["rejected_logps"])
        else:
            rc, rr = _get_reference_logps_from_batch(call_batch)
            if rc is None or rr is None:
                ref_out = concatenated_forward(
                    state.model if reference_state is None else reference_state.model, call_batch, ld_alpha=ld_alpha
                )
                rc, rr = ref_out["chosen_logps"], ref_out["rejected_logps"]
        loss, c_lp, r_lp = _evaluate_dpo_outputs(
            out,
            call_batch,
            rc,
            rr,
            beta=beta,
            label_smoothing=label_smoothing,
            loss_type=loss_type,
            loss_weights=loss_weights,
            f_divergence_type=f_divergence_type,
            f_alpha_divergence_coef=f_alpha_divergence_coef,
            use_weighting=use_weighting,
            discopop_tau=discopop_tau,
            rpo_alpha=rpo_alpha,
            include_aux=False,
            include_sft_scale=False,
        )
        metrics = LossMetrics(loss=loss, rejected_rewards=beta * (r_lp - rr), chosen_rewards=beta * (c_lp - rc))
        return metrics.loss, metrics

    return tp.cast(
        LossMetrics,
        run_spmd_preference_step(
            state,
            batch,
            loss_fn=calculate_loss,
            is_train=False,
            partition_spec=partition_spec,
            scope_root="easydel/trainer/dpo/eval_step",
        ),
    )


__all__ = [
    "_VALID_LOSS_TYPES",
    "_as_loss_type_tuple",
    "_as_loss_weight_tuple",
    "_compute_dpo_outputs_from_hidden_states",
    "_compute_f_divergence_scores",
    "_compute_token_logps_chunked",
    "_compute_wpo_log_denom",
    "_dpo_counts",
    "_dpo_scheduled_loss_cache_key",
    "_get_reference_logps_from_batch",
    "_ld_logp_weights",
    "_make_dpo_microbatch_weight_fn",
    "_make_dpo_scheduled_loss",
    "_make_dpo_scheduled_weight",
    "_prepare_dpo_reference_batch",
    "_prepare_dpo_scheduled_batch",
    "_reduce_pair_losses",
    "_resolve_dpo_forward_mask_config",
    "_scheduled_terminal_stage_rank",
    "_sort_valid_prefix",
    "_with_sft_scale",
    "bind_scheduled_module",
    "compute_dpo_losses",
    "concatenated_forward",
    "concatenated_inputs",
    "constrain_scheduled_batch",
    "evaluation_step",
    "get_loss_function",
    "training_step",
]
