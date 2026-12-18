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

"""Internal functions for Exploratory Preference Optimization (XPO).

XPO augments DPO-style preference learning with an exploratory term that
pushes additional probability mass onto reference completions, encouraging
the policy to broaden its support beyond the local mode of the preferred
distribution. The objective evaluated per pair is

    L = L_pref(beta) + alpha * sum_t log pi(y^ref_t | x, y^ref_<t)

where ``L_pref`` is either the sigmoid (DPO) or the squared-margin (IPO)
preference loss applied to the (chosen, rejected) log-ratios. Reference
log probabilities are computed under ``stop_gradient``.
"""

from __future__ import annotations

import functools
import typing as tp

import jax
import jax.nn as jnn
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from ..group_relative_policy_optimization._fn import get_per_token_logps
from ..training_utils import (
    ScheduledLossAdapter,
    _scheduled_terminal_stage_rank,
    bind_scheduled_module,
    cached_scheduled_auxiliary,
    constrain_scheduled_batch,
    make_assertions_and_get_sizes,
    make_scheduled_module_binder,
    minibatch_call,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
    sync_module_physical_stage_config,
    update_metrics,
    update_state_respectfully,
)

_XPO_REFERENCE_PAIR_FN_CACHE: dict[int | None, tp.Callable[..., tp.Any]] = {}


def _compute_logps(
    module: spx.Module,
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    completion_ids: jax.Array,
    completion_mask: jax.Array,
    logprob_vocab_chunk_size: int | None,
    vocab_shard_stage: int | None = None,
) -> jax.Array:
    """Compute per-token log probabilities for completion tokens.

    Concatenates prompts and completions along the sequence axis, calls
    :func:`get_per_token_logps`, and slices the returned tensor so only
    log-probs aligned to completion tokens are returned. The prompt
    length is recovered from ``prompt_ids.shape[-1]`` so the function
    works for arbitrary prompt and completion lengths.

    Args:
        module: The language model module to evaluate.
        prompt_ids: Token IDs for the prompt portion of shape ``[B, P]``.
        prompt_mask: Attention mask for the prompt of shape ``[B, P]``.
        completion_ids: Token IDs for the completion portion of shape
            ``[B, C]``.
        completion_mask: Attention mask for the completion of shape
            ``[B, C]``.
        logprob_vocab_chunk_size: Optional vocabulary-axis chunk size
            forwarded to :func:`get_per_token_logps` to bound peak
            memory. ``None`` disables chunking.
        vocab_shard_stage: Optional MPMD terminal pipeline stage rank used
            when vocab-sharded LM head projection is active.

    Returns:
        jax.Array: Per-token log probabilities aligned to the completion
        tokens, shaped ``[B, C]``.
    """
    input_ids = jnp.concatenate([prompt_ids, completion_ids], axis=1)
    attention_mask = jnp.concatenate([prompt_mask, completion_mask], axis=1)
    prompt_length = prompt_ids.shape[-1]
    return get_per_token_logps(
        module,
        input_ids,
        attention_mask,
        prompt_length,
        logprob_vocab_chunk_size=logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
    )


def _compute_pair_logps(
    module: spx.Module,
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    policy_completion_ids: jax.Array,
    policy_completion_mask: jax.Array,
    ref_completion_ids: jax.Array,
    ref_completion_mask: jax.Array,
    logprob_vocab_chunk_size: int | None,
    vocab_shard_stage: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Score policy and reference completions in a single concatenated forward.

    Doubles the prompt batch and concatenates the policy and reference
    completions along the batch axis (right-padding the shorter side when
    their widths differ) so that one model call returns per-token log
    probabilities for both samples, sliced back to their original widths.

    Args:
        module (spx.Module): Bound model module.
        prompt_ids (jax.Array): Prompt token ids of shape ``[B, P]``.
        prompt_mask (jax.Array): Prompt attention mask of shape ``[B, P]``.
        policy_completion_ids (jax.Array): Policy completion ids
            ``[B, C_pol]``.
        policy_completion_mask (jax.Array): Policy completion mask.
        ref_completion_ids (jax.Array): Reference completion ids
            ``[B, C_ref]``.
        ref_completion_mask (jax.Array): Reference completion mask.
        logprob_vocab_chunk_size (int | None): Optional vocabulary
            chunking size used inside :func:`get_per_token_logps`.
        vocab_shard_stage (int | None): Optional MPMD terminal stage rank.

    Returns:
        tuple[jax.Array, jax.Array]: ``(policy_token_logps,
        ref_token_logps)`` shaped ``[B, C_pol]`` and ``[B, C_ref]``.
    """
    policy_len = policy_completion_ids.shape[1]
    ref_len = ref_completion_ids.shape[1]
    max_len = max(policy_len, ref_len)
    if policy_len < max_len:
        pad_width = max_len - policy_len
        policy_completion_ids = jnp.pad(policy_completion_ids, ((0, 0), (0, pad_width)), constant_values=0)
        policy_completion_mask = jnp.pad(policy_completion_mask, ((0, 0), (0, pad_width)), constant_values=0)
    if ref_len < max_len:
        pad_width = max_len - ref_len
        ref_completion_ids = jnp.pad(ref_completion_ids, ((0, 0), (0, pad_width)), constant_values=0)
        ref_completion_mask = jnp.pad(ref_completion_mask, ((0, 0), (0, pad_width)), constant_values=0)

    prompt_ids = jnp.concatenate([prompt_ids, prompt_ids], axis=0)
    prompt_mask = jnp.concatenate([prompt_mask, prompt_mask], axis=0)
    completion_ids = jnp.concatenate([policy_completion_ids, ref_completion_ids], axis=0)
    completion_mask = jnp.concatenate([policy_completion_mask, ref_completion_mask], axis=0)
    token_logps = _compute_logps(
        module,
        prompt_ids,
        prompt_mask,
        completion_ids,
        completion_mask,
        logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
    )
    split = policy_completion_ids.shape[0]
    return token_logps[:split, :policy_len], token_logps[split:, :ref_len]


def _sum_logps(token_logps: jax.Array, completion_mask: jax.Array) -> jax.Array:
    """Sum log probabilities over completion tokens, respecting the attention mask.

    Multiplies the per-token log-probs by the completion mask (cast to
    the log-prob dtype to avoid silent integer promotion) and reduces
    along the sequence axis, producing one sequence-level log-prob per
    batch element.

    Args:
        token_logps: Per-token log probabilities of shape ``[B, C]``.
        completion_mask: Attention mask indicating valid completion
            tokens, shape ``[B, C]``. Cast to the log-prob dtype before
            multiplication.

    Returns:
        jax.Array: Sum of log probabilities for each sequence, shape
        ``[B]``.
    """
    mask = completion_mask.astype(token_logps.dtype)
    return (token_logps * mask).sum(axis=1)


def _xpo_pair_forward(module: spx.Module, batch: dict[str, tp.Any], logprob_vocab_chunk_size: int | None):
    """Pair forward used by the cached reference-model JIT.

    Args:
        module (spx.Module): Bound reference model.
        batch (dict[str, tp.Any]): Batch with ``prompt_ids``, ``prompt_mask``,
            and policy / reference completion fields.
        logprob_vocab_chunk_size (int | None): Optional vocabulary
            chunking size.

    Returns:
        tuple[jax.Array, jax.Array]: Reference per-token log probabilities
        for the policy and reference completions, respectively.
    """
    return _compute_pair_logps(
        module,
        batch["prompt_ids"],
        batch["prompt_mask"],
        batch["policy_completion_ids"],
        batch["policy_completion_mask"],
        batch["ref_completion_ids"],
        batch["ref_completion_mask"],
        logprob_vocab_chunk_size,
    )


def _cached_xpo_reference_forward(
    mesh: spx.SpxMesh,
    *,
    logprob_vocab_chunk_size: int | None = None,
    microbatches: int = 1,
) -> tp.Callable[..., tp.Any]:
    """Return a JIT-cached, microbatch-aware reference-model pair forward.

    Args:
        mesh (spx.SpxMesh): The Spectrax device mesh used as the cache
            key. Different meshes get different specializations.
        logprob_vocab_chunk_size (int | None): Optional vocabulary
            chunking size bound into the cached forward callable.
        microbatches (int): Number of leading-axis microbatches to split
            the reference forward across.

    Returns:
        tp.Callable: Cached ``spx.jit``-compiled wrapper around
        :func:`_xpo_pair_forward` (microbatched when ``microbatches > 1``).
    """
    bound_fn = _XPO_REFERENCE_PAIR_FN_CACHE.get(logprob_vocab_chunk_size)
    if bound_fn is None:
        bound_fn = functools.partial(_xpo_pair_forward, logprob_vocab_chunk_size=logprob_vocab_chunk_size)
        _XPO_REFERENCE_PAIR_FN_CACHE[logprob_vocab_chunk_size] = bound_fn
    return cached_scheduled_auxiliary(
        bound_fn,
        mesh,
        microbatches=max(1, int(microbatches)),
        batch_argnums=1,
    )


def xpo_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    reference_state: EasyDeLState,
    logprob_vocab_chunk_size: int | None,
    loss_config: LossConfig | None,
    learning_rate_fn,
    partition_spec: PartitionSpec | None,
    gradient_accumulation_steps: int,
    is_train: bool,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run one XPO training or evaluation step (DPO + exploration on policy/ref pairs).

    The step assumes the trainer has already produced a batch carrying
    *one* policy completion and *one* reference completion per prompt
    along with a ``chosen_mask`` selecting which of the two has the
    higher reward. Inside this function:

    1. The reference model is forwarded twice (under
       ``stop_gradient``) on the policy and reference completions to
       cache per-token log-probs as ``_ref_on_policy`` and
       ``_ref_on_ref`` -- shared by every microbatch in this call to
       avoid repeated reference forwards.
    2. The policy model is forwarded twice as well -- once on the
       policy completions and once on the reference completions --
       producing per-token log-probs ``policy_on_policy`` and
       ``policy_on_ref``.
    3. Sequence-level log-probs ``policy_logps_*`` / ``ref_logps_*`` are
       formed, then routed by ``chosen_mask`` into chosen/rejected
       slots so a single pair of per-prompt log-ratios feeds the DPO
       loss

       ``logits = (chosen_policy_logps - chosen_ref_logps)
                 - (rejected_policy_logps - rejected_ref_logps)``.

    4. The DPO surrogate is selected by the broadcast ``loss_type``
       field: ``loss_type==0`` picks the sigmoid (Bradley-Terry)
       form ``-log_sigmoid(beta * logits)``; non-zero picks the IPO
       squared-margin loss ``(logits - 1/(2*beta))^2``. The XPO
       exploration bonus ``alpha * mean(policy_logps_ref)`` is added
       to the chosen DPO loss; total loss is averaged over the batch.
    5. Diagnostics include the per-side rewards
       ``beta * log_ratio``, the preference accuracy
       ``mean(margin > 0)``, the symmetric KL between policy and
       reference (averaged over the two completion sets), and the
       mean policy entropy across both branches.

    Sharding is applied to the input batch by
    :func:`make_assertions_and_get_sizes`; gradient accumulation is
    handled by :func:`minibatch_call` and the optimiser update by
    :func:`update_state_respectfully`.

    Args:
        state: Current policy state (parameters + optimiser).
        batch: Mapping with ``prompt_ids`` / ``prompt_mask``,
            ``policy_completion_ids`` / ``policy_completion_mask``,
            ``ref_completion_ids`` / ``ref_completion_mask``,
            ``chosen_mask``, and broadcast scalars ``beta``, ``alpha``
            and ``loss_type``.
        reference_state: Frozen reference policy used both as the KL
            anchor and as the source of the exploration bonus.
        logprob_vocab_chunk_size: Optional vocabulary-axis chunk size
            forwarded to :func:`get_per_token_logps` to bound peak
            memory.
        loss_config: Optional :class:`LossConfig` consumed by
            :func:`update_state_respectfully` (clip / scale).
        learning_rate_fn: Optional schedule used by
            :func:`update_metrics` for per-step LR logging.
        partition_spec: Sharding spec for the input batch.
        gradient_accumulation_steps: Number of microbatches whose
            gradients are accumulated per optimiser update.
        is_train: When ``True`` differentiate, accumulate, and apply
            the optimiser update; when ``False`` evaluate the loss and
            return only metrics.
        straight_through_emulator: Optional STE wrapper applied to the
            parameter tree inside the loss closure.

    Returns:
        ``(updated_state, metrics)`` in training mode; otherwise just
        the :class:`LossMetrics` instance.
    """

    scope_root = "easydel/trainer/xpo/" + ("train_step" if is_train else "eval_step")
    with jax.named_scope(scope_root + "/prepare_batch"):
        _batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch,
            gradient_accumulation_steps=gradient_accumulation_steps if is_train else 1,
            batch_partition_spec=partition_spec,
        )
        batch = with_sharding_constraint(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True)

    with jax.named_scope(scope_root + "/reference_forward"):
        ref_module = reference_state.merge(reference_state.graphstate)
        batch = dict(batch)
        batch["_ref_on_policy"] = jax.lax.stop_gradient(
            _compute_logps(
                ref_module,
                batch["prompt_ids"],
                batch["prompt_mask"],
                batch["policy_completion_ids"],
                batch["policy_completion_mask"],
                logprob_vocab_chunk_size,
            )
        )
        batch["_ref_on_ref"] = jax.lax.stop_gradient(
            _compute_logps(
                ref_module,
                batch["prompt_ids"],
                batch["prompt_mask"],
                batch["ref_completion_ids"],
                batch["ref_completion_mask"],
                logprob_vocab_chunk_size,
            )
        )
        del ref_module

    def loss_fn(tree: spx.State, minibatch: dict[str, jax.Array]):
        """Compute the XPO scalar loss and diagnostics for a minibatch.

        Args:
            tree (spx.State): Differentiable parameter tree.
            minibatch (dict[str, jax.Array]): Minibatch with prompt /
                policy-completion / ref-completion fields, ``chosen_mask``,
                ``beta``, ``alpha``, ``loss_type`` and pre-computed
                stop-gradient reference log probabilities.

        Returns:
            tuple[jax.Array, LossMetrics]: Scalar total loss and metrics
            with ``loss_dpo``, ``loss_xpo``, ``kl``, ``entropy``,
            chosen / rejected rewards and accuracy.
        """
        if is_train and straight_through_emulator is not None:
            with jax.named_scope(scope_root + "/loss_fn/straight_through_emulator"):
                tree = straight_through_emulator(tree)
        with jax.named_scope(scope_root + "/loss_fn/merge_state"):
            module = state.merge(tree=tree)

        prompt_ids = minibatch["prompt_ids"]
        prompt_mask = minibatch["prompt_mask"]
        policy_completion_ids = minibatch["policy_completion_ids"]
        policy_completion_mask = minibatch["policy_completion_mask"]
        ref_completion_ids = minibatch["ref_completion_ids"]
        ref_completion_mask = minibatch["ref_completion_mask"]
        chosen_mask = minibatch["chosen_mask"].astype(bool)
        beta = minibatch["beta"][0]
        alpha = minibatch["alpha"][0]

        with jax.named_scope(scope_root + "/loss_fn/policy_forward"):
            policy_on_policy = _compute_logps(
                module,
                prompt_ids,
                prompt_mask,
                policy_completion_ids,
                policy_completion_mask,
                logprob_vocab_chunk_size,
            )
            policy_on_ref = _compute_logps(
                module,
                prompt_ids,
                prompt_mask,
                ref_completion_ids,
                ref_completion_mask,
                logprob_vocab_chunk_size,
            )
            ref_on_policy = jax.lax.stop_gradient(minibatch["_ref_on_policy"])
            ref_on_ref = jax.lax.stop_gradient(minibatch["_ref_on_ref"])

        with jax.named_scope(scope_root + "/loss_fn/sum_logps"):
            policy_logps_policy = _sum_logps(policy_on_policy, policy_completion_mask)
            policy_logps_ref = _sum_logps(policy_on_ref, ref_completion_mask)
            ref_logps_policy = _sum_logps(ref_on_policy, policy_completion_mask)
            ref_logps_ref = _sum_logps(ref_on_ref, ref_completion_mask)

            chosen_policy_logps = jnp.where(chosen_mask, policy_logps_policy, policy_logps_ref)
            chosen_ref_logps = jnp.where(chosen_mask, ref_logps_policy, ref_logps_ref)
            rejected_policy_logps = jnp.where(chosen_mask, policy_logps_ref, policy_logps_policy)
            rejected_ref_logps = jnp.where(chosen_mask, ref_logps_ref, ref_logps_policy)

            chosen_log_ratio = chosen_policy_logps - chosen_ref_logps
            rejected_log_ratio = rejected_policy_logps - rejected_ref_logps
            logits = chosen_log_ratio - rejected_log_ratio

        with jax.named_scope(scope_root + "/loss_fn/compute_xpo_loss"):
            loss_type = minibatch["loss_type"][0]
            sigmoid_losses = -jnn.log_sigmoid(beta * logits)
            safe_beta = jnp.where(loss_type == 0, jnp.ones_like(beta), beta)
            ipo_losses = (logits - 1.0 / (2.0 * safe_beta)) ** 2
            dpo_losses = jnp.where(loss_type == 0, sigmoid_losses, ipo_losses)

            xpo_losses = alpha * policy_logps_ref
            total_loss = (dpo_losses + xpo_losses).mean()

        with jax.named_scope(scope_root + "/loss_fn/diagnostics"):
            chosen_rewards = beta * chosen_log_ratio
            rejected_rewards = beta * rejected_log_ratio
            margin = chosen_rewards - rejected_rewards
            accuracy = jnp.mean(margin > 0)

            kl_policy = _sum_logps(policy_on_policy - ref_on_policy, policy_completion_mask)
            kl_ref = _sum_logps(policy_on_ref - ref_on_ref, ref_completion_mask)
            # Symmetric (Jeffreys) KL: E_{y~pi}[log(pi/ref)] + E_{y~ref}[log(ref/pi)]
            mean_kl = jnp.mean((kl_policy - kl_ref) / 2.0)

            entropy_policy = -_sum_logps(policy_on_policy, policy_completion_mask)
            entropy_ref = -_sum_logps(policy_on_ref, ref_completion_mask)
            mean_entropy = jnp.mean((entropy_policy + entropy_ref) / 2)

            metrics = LossMetrics(
                loss=total_loss,
                other_metrics={
                    "loss_dpo": dpo_losses.mean(),
                    "loss_xpo": xpo_losses.mean(),
                    "kl": mean_kl,
                    "entropy": mean_entropy,
                    "chosen_rewards": jnp.mean(chosen_rewards),
                    "rejected_rewards": jnp.mean(rejected_rewards),
                    "margin": jnp.mean(margin),
                    "accuracy": accuracy,
                    "beta": beta,
                    "alpha": alpha,
                },
            )
        return total_loss, metrics

    if is_train:
        with jax.named_scope(scope_root + "/grad_and_minibatch"):
            gradients, metrics = minibatch_call(
                state=state,
                batch=batch,
                minibatch_size=minibatch_size,
                grad_fn=jax.value_and_grad(loss_fn, has_aux=True),
            )
        with jax.named_scope(scope_root + "/update_state"):
            metrics = update_metrics(
                metrics=metrics, learning_rate_fn=learning_rate_fn, step=state.step, gradients=gradients
            )
            state = update_state_respectfully(
                state=state,
                gradients=gradients,
                loss_config=loss_config,
                metrics=metrics,
            )
        return state, metrics

    with jax.named_scope(scope_root + "/eval_call"):
        _, metrics = loss_fn(state.graphstate, batch)
    return metrics


def _xpo_loss_from_logps(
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
) -> jax.Array:
    """Compute the XPO loss given pre-aggregated per-token log probabilities.

    Args:
        policy_on_policy (jax.Array): Policy per-token log probabilities
            on the policy completions.
        policy_on_ref (jax.Array): Policy per-token log probabilities on
            the reference completions.
        ref_on_policy (jax.Array): Reference per-token log probabilities
            on the policy completions (stop-gradient).
        ref_on_ref (jax.Array): Reference per-token log probabilities on
            the reference completions (stop-gradient).
        policy_completion_mask (jax.Array): Mask for policy completions.
        ref_completion_mask (jax.Array): Mask for reference completions.
        chosen_mask (jax.Array): Boolean mask selecting which sample is
            preferred (True = policy completion preferred).
        beta (jax.Array): DPO/IPO temperature.
        alpha (jax.Array): Exploratory term coefficient.
        loss_type (jax.Array): ``0`` for sigmoid (DPO), non-zero for IPO.

    Returns:
        jax.Array: Scalar XPO loss averaged over the batch.
    """
    policy_logps_policy = _sum_logps(policy_on_policy, policy_completion_mask)
    policy_logps_ref = _sum_logps(policy_on_ref, ref_completion_mask)
    ref_logps_policy = _sum_logps(ref_on_policy, policy_completion_mask)
    ref_logps_ref = _sum_logps(ref_on_ref, ref_completion_mask)

    chosen_policy_logps = jnp.where(chosen_mask, policy_logps_policy, policy_logps_ref)
    chosen_ref_logps = jnp.where(chosen_mask, ref_logps_policy, ref_logps_ref)
    rejected_policy_logps = jnp.where(chosen_mask, policy_logps_ref, policy_logps_policy)
    rejected_ref_logps = jnp.where(chosen_mask, ref_logps_ref, ref_logps_policy)

    chosen_log_ratio = chosen_policy_logps - chosen_ref_logps
    rejected_log_ratio = rejected_policy_logps - rejected_ref_logps
    logits = chosen_log_ratio - rejected_log_ratio
    sigmoid_losses = -jnn.log_sigmoid(beta * logits)
    safe_beta = jnp.where(loss_type == 0, jnp.ones_like(beta), beta)
    ipo_losses = (logits - 1.0 / (2.0 * safe_beta)) ** 2
    dpo_losses = jnp.where(loss_type == 0, sigmoid_losses, ipo_losses)
    xpo_losses = alpha * policy_logps_ref
    return (dpo_losses + xpo_losses).mean()


def _prepare_xpo_scheduled_batch(call) -> dict[str, tp.Any]:
    """Augment a scheduled-loss batch with reference per-token log probabilities.

    On first invocation, runs the reference model under
    :func:`_cached_xpo_reference_forward` and stores the
    ``stop_gradient``-wrapped policy / reference log-probs in the batch
    under the keys ``_ref_on_policy`` and ``_ref_on_ref``. Subsequent
    invocations short-circuit when these keys are already present.

    Args:
        call: Scheduled call descriptor; must expose ``batch``,
            ``reference_state``, ``partition_spec``,
            ``logprob_vocab_chunk_size`` and ``schedule``.

    Returns:
        dict[str, tp.Any]: The (possibly augmented) batch.

    Raises:
        RuntimeError: If ``reference_state`` is missing.
    """
    batch = dict(call.batch)
    if "_ref_on_policy" in batch and "_ref_on_ref" in batch:
        return batch
    reference_state = call.get("reference_state")
    if reference_state is None:
        raise RuntimeError("XPO scheduled MPMD training requires reference_state.")
    ref_module = reference_state.merge(reference_state.graphstate)
    ref_module.eval()
    with sync_module_physical_stage_config(ref_module):
        partition_spec = call.get("partition_spec")
        batch_for_ref = constrain_scheduled_batch(ref_module, batch, partition_spec)
        schedule_microbatches = getattr(call.schedule, "microbatches", None)
        microbatches = max(
            1,
            int(schedule_microbatches or call.get("gradient_accumulation_steps", 1) or 1),
        )
        ref_forward = _cached_xpo_reference_forward(
            ref_module.mesh,
            logprob_vocab_chunk_size=call.get("logprob_vocab_chunk_size"),
            microbatches=microbatches,
        )
        ref_on_policy, ref_on_ref = ref_forward(ref_module, batch_for_ref)
    batch["_ref_on_policy"] = jax.lax.stop_gradient(ref_on_policy)
    batch["_ref_on_ref"] = jax.lax.stop_gradient(ref_on_ref)
    return batch


def _xpo_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    """Build the cache key for a scheduled XPO loss specialization.

    Args:
        call: Scheduled call descriptor.

    Returns:
        tuple[tp.Any, ...]: Hashable identifier for the
        ``(logprob_vocab_chunk_size, partition_spec,
        straight_through_emulator)`` specialization.
    """
    return scheduled_loss_cache_key(
        call,
        value_fields=("logprob_vocab_chunk_size", "partition_spec"),
        object_fields=("straight_through_emulator",),
    )


def _make_xpo_scheduled_loss(call):
    """Build a scalar XPO loss closure for the scheduled-loss adapter.

    Args:
        call: Scheduled call descriptor providing
            ``logprob_vocab_chunk_size`` and ``partition_spec``.

    Returns:
        tp.Callable: A function ``(tree, batch) -> Array`` returning the
        scalar XPO objective.
    """
    logprob_vocab_chunk_size = call.get("logprob_vocab_chunk_size")
    partition_spec = call.get("partition_spec")
    bind_module = make_scheduled_module_binder(call, binder_fn=bind_scheduled_module)
    schedule = call.schedule

    def scheduled_loss(tree: spx.State, batch: dict[str, tp.Any]):
        """Compute the XPO scalar loss for the scheduled-loss adapter.

        Args:
            tree (spx.State): Current parameter tree.
            batch (dict[str, tp.Any]): Minibatch produced by
                :func:`_prepare_xpo_scheduled_batch`.

        Returns:
            jax.Array: Scalar loss.
        """
        with jax.named_scope("easydel/trainer/xpo/scheduled_loss"):
            with jax.named_scope("easydel/trainer/xpo/scheduled_loss/bind_module"):
                module = bind_module(tree)
                batch = constrain_scheduled_batch(module, batch, partition_spec)
                _terminal_rank = _scheduled_terminal_stage_rank(module, schedule)
            with jax.named_scope("easydel/trainer/xpo/scheduled_loss/policy_forward"):
                policy_on_policy, policy_on_ref = _compute_pair_logps(
                    module,
                    batch["prompt_ids"],
                    batch["prompt_mask"],
                    batch["policy_completion_ids"],
                    batch["policy_completion_mask"],
                    batch["ref_completion_ids"],
                    batch["ref_completion_mask"],
                    logprob_vocab_chunk_size,
                    vocab_shard_stage=_terminal_rank,
                )
            with jax.named_scope("easydel/trainer/xpo/scheduled_loss/compute_xpo_loss"):
                return _xpo_loss_from_logps(
                    policy_on_policy=policy_on_policy,
                    policy_on_ref=policy_on_ref,
                    ref_on_policy=jax.lax.stop_gradient(batch["_ref_on_policy"]),
                    ref_on_ref=jax.lax.stop_gradient(batch["_ref_on_ref"]),
                    policy_completion_mask=batch["policy_completion_mask"],
                    ref_completion_mask=batch["ref_completion_mask"],
                    chosen_mask=batch["chosen_mask"].astype(bool),
                    beta=batch["beta"][0],
                    alpha=batch["alpha"][0],
                    loss_type=batch["loss_type"][0],
                )

    return scheduled_loss


register_scheduled_loss_adapter(
    step_fn=xpo_step,
    adapter=ScheduledLossAdapter(
        name="xpo",
        make_loss=_make_xpo_scheduled_loss,
        make_cache_key=_xpo_scheduled_loss_cache_key,
        prepare_batch=_prepare_xpo_scheduled_batch,
    ),
)
