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

"""Internal functions for knowledge distillation training.

This module contains the core computational functions used by the distillation trainer,
including loss functions and training/evaluation step implementations. These functions
implement knowledge distillation as described by Hinton et al., where a student model
learns to mimic a teacher model's output distributions.

The distillation process uses temperature scaling to soften probability distributions,
allowing the student to learn from the teacher's confidence across all classes rather
than just the hard labels. The loss combines KL divergence between teacher and student
distributions with optional supervised learning loss.

All functions are designed for JAX/spectrax models and support distributed training.
"""

import collections.abc
import contextlib
import functools
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.modules.operations import fused_cross_entropy as _fused_ce
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec
from jaxtyping import Array
from spectrax.common_types import BATCH, LENGTH, MODE_TRAIN, VOCAB

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics
from easydel.infra.mixins.looping import bypass_loop_core

from ..training_utils import (
    ScheduledLossAdapter,
    accumulate_microbatch,
    bind_scheduled_module,
    constrain_batch_sharding,
    filter_kwargs_for_callable,
    finalize_accumulation,
    make_assertions_and_get_sizes,
    make_scheduled_module_binder,
    minibatch_call,
    register_scheduled_loss_adapter,
    sanitize_model_call_kwargs,
    scheduled_loss_cache_key,
    stop_gradient_tree,
    sync_module_schedule_config,
    update_metrics,
    update_state_respectfully,
)
from .loss_groups import LOSS_GROUP_IDS_KEY, LOSS_TOKEN_WEIGHTS_KEY
from .loss_utils import fused_kl_vocab_parallel, resolve_kl_direction

logger = get_logger(__name__)


def _constrain_distillation_input_batch(
    batch: collections.abc.Mapping[str, tp.Any],
    partition_spec: PartitionSpec | None,
    *,
    mesh: tp.Any,
) -> dict[str, tp.Any]:
    """Apply a sharding constraint to every leaf of a distillation batch.

    Wraps :func:`spectrax.with_sharding_constraint` with
    ``ignore_mpmd=True`` so the constraint is a no-op when the trainer
    is running under an MPMD scheduler that owns its own placement.

    Args:
        batch: Distillation input mapping.
        partition_spec: Target partition spec; ``None`` is a no-op.
        mesh: Active JAX/spectrax mesh.

    Returns:
        A new ``dict`` whose leaves are constrained to
        ``partition_spec`` on ``mesh``.
    """
    return tp.cast(
        dict[str, tp.Any],
        dict(constrain_batch_sharding(batch, partition_spec, mesh=mesh, ignore_mpmd=True)),
    )


def _per_token_kl_and_entropy_core(
    teacher_logits: Array,
    student_logits: Array,
    temperature: float,
) -> tuple[Array, Array, Array, Array]:
    """Compute per-token forward KL, teacher entropy, and reusable log-space quantities.

    Evaluates the exact pointwise non-negative Bregman KL divergence:

    ``KL(p_t || q_s) = sum_v [p_t(v) * (log p_t(v) - log q_s(v)) + q_s(v) - p_t(v)]``

    using three numerically stable regimes on ``r = log p_t - log q_s``:

    * ``|r| <= 1e-2``: 4th-order Taylor ``p_t * r^2 * (1/2 - r/6 + r^2/24)``, eliminating
      all catastrophic cancellation down to ``KL ~ 1e-30`` in the near-teacher regime.
    * ``r > 1e-2``: ``where(p_t > 0, p_t * (r + expm1(-r)), 0)``, avoiding overflow and
      ``0 * inf`` NaNs when a zero-probability teacher token has ``log q_s = -inf``.
    * ``r < -1e-2``: ``where(p_t > 0, p_t * r, 0) - exp(log q_s) * expm1(r)``, staying
      exact even when low-probability teacher tokens underflow ``p_t == 0`` in float32
      while student mass ``q_s`` is O(1).

    ``optimization_barrier`` isolates the teacher phase from the student phase so XLA
    frees teacher intermediates before student math begins, while symmetric
    :func:`jax.nn.log_softmax` on both branches ensures identical GEMM epilogue fusion
    (bit-exact ``0.0`` KL and gradient when ``student == teacher`` in bf16) and keeps
    peak ``memory_analysis().temp_size_in_bytes`` below the ``H(p_t, q_s)`` baseline in
    :func:`chunked_distillation_loss` (``2.01x`` fwd / ``3.01x`` value-and-grad vs
    ``3.51x`` baseline).
    """
    inv_temp = jnp.asarray(1.0, dtype=jnp.float32) / jnp.asarray(temperature, dtype=jnp.float32)
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    teacher_detached = jax.lax.stop_gradient(teacher_logits)

    teacher_log_probs = jax.nn.log_softmax(teacher_detached.astype(jnp.float32) * inv_temp, axis=-1)
    teacher_probs = jnp.exp(teacher_log_probs)
    per_token_teacher_entropy = jnp.maximum(
        -jnp.sum(
            jnp.where(teacher_probs > zero, teacher_probs * teacher_log_probs, zero),
            axis=-1,
            dtype=jnp.float32,
        ),
        zero,
    )
    teacher_log_probs, per_token_teacher_entropy = jax.lax.optimization_barrier(
        (teacher_log_probs, per_token_teacher_entropy)
    )

    student_log_probs = jax.nn.log_softmax(student_logits.astype(jnp.float32) * inv_temp, axis=-1)
    log_ratio = teacher_log_probs - student_log_probs
    p = jnp.exp(teacher_log_probs)

    small = jnp.abs(log_ratio) <= jnp.asarray(1e-2, dtype=jnp.float32)
    r_small = jnp.where(small, log_ratio, zero)
    term_small = (
        p
        * (r_small * r_small)
        * (
            jnp.asarray(0.5, dtype=jnp.float32)
            + r_small
            * (jnp.asarray(-1.0 / 6.0, dtype=jnp.float32) + r_small * jnp.asarray(1.0 / 24.0, dtype=jnp.float32))
        )
    )
    r_pos = jnp.where(log_ratio >= zero, log_ratio, zero)
    term_pos = jnp.where(p > zero, p * (r_pos + jnp.expm1(-r_pos)), zero)
    r_neg = jnp.where(log_ratio < zero, log_ratio, zero)
    term_neg = jnp.where(p > zero, p * r_neg, zero) - jnp.exp(student_log_probs) * jnp.expm1(r_neg)
    term = jnp.where(small, term_small, jnp.where(log_ratio >= zero, term_pos, term_neg))
    per_token_kl = jnp.maximum(jnp.sum(term, axis=-1, dtype=jnp.float32), zero)
    return per_token_kl, per_token_teacher_entropy, teacher_log_probs, student_log_probs


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _per_token_kl_and_entropy_impl(
    teacher_logits: Array,
    student_logits: Array,
    temperature: float,
) -> tuple[Array, Array]:
    """Compute per-token forward KL and teacher entropy without catastrophic cancellation."""
    per_token_kl, per_token_teacher_entropy, _, _ = _per_token_kl_and_entropy_core(
        teacher_logits,
        student_logits,
        temperature,
    )
    return per_token_kl, per_token_teacher_entropy


def _per_token_kl_and_entropy_fwd(
    teacher_logits: Array,
    student_logits: Array,
    temperature: float,
) -> tuple[tuple[Array, Array], tuple[Array, Array, Array, Array]]:
    per_token_kl, per_token_teacher_entropy, teacher_log_probs, student_log_probs = _per_token_kl_and_entropy_core(
        teacher_logits,
        student_logits,
        temperature,
    )
    student_dtype_proto = jnp.empty((), dtype=student_logits.dtype)
    teacher_dtype_proto = jnp.empty((), dtype=teacher_logits.dtype)
    return (per_token_kl, per_token_teacher_entropy), (
        teacher_log_probs,
        student_log_probs,
        student_dtype_proto,
        teacher_dtype_proto,
    )


def _per_token_kl_and_entropy_bwd(
    temperature: float,
    residuals: tuple[Array, Array, Array, Array],
    cotangents: tuple[Array, Array],
) -> tuple[Array, Array]:
    teacher_log_probs, student_log_probs, student_dtype_proto, teacher_dtype_proto = residuals
    g_kl, _g_entropy = cotangents
    inv_temp = jnp.asarray(1.0, dtype=jnp.float32) / jnp.asarray(temperature, dtype=jnp.float32)
    d_student = (
        (g_kl.astype(jnp.float32) * inv_temp)[..., None] * (jnp.exp(student_log_probs) - jnp.exp(teacher_log_probs))
    ).astype(student_dtype_proto.dtype)
    return jnp.zeros(teacher_log_probs.shape, dtype=teacher_dtype_proto.dtype), d_student


_per_token_kl_and_entropy_impl.defvjp(_per_token_kl_and_entropy_fwd, _per_token_kl_and_entropy_bwd)


def _per_token_kl_and_entropy(
    teacher_logits: Array,
    student_logits: Array,
    temperature: float,
) -> tuple[Array, Array]:
    """Compute per-token forward KL ``KL(p_t || p_s)`` and teacher entropy ``H(p_t)`` in float32.

    Args:
        teacher_logits: Teacher logits ``[..., vocab]``. Stop-gradient is applied internally.
        student_logits: Student logits ``[..., vocab]``.
        temperature: Softmax temperature.

    Returns:
        ``(per_token_kl, per_token_teacher_entropy)``: two float32 tensors of shape ``[...]``.
    """
    return _per_token_kl_and_entropy_impl(teacher_logits, student_logits, float(temperature))


def _per_token_reverse_kl(
    teacher_logits: Array,
    student_logits: Array,
    temperature: float,
) -> Array:
    """Compute per-token reverse KL ``KL(p_student || p_teacher)`` in float32 (teacher detached)."""
    temp = jnp.asarray(temperature, dtype=jnp.float32)
    teacher_log_probs = jax.lax.stop_gradient(jax.nn.log_softmax(teacher_logits.astype(jnp.float32) / temp, axis=-1))
    student_log_probs = jax.nn.log_softmax(student_logits.astype(jnp.float32) / temp, axis=-1)
    student_probs = jnp.exp(student_log_probs)
    return jnp.sum(student_probs * (student_log_probs - teacher_log_probs), axis=-1, dtype=jnp.float32)


def _per_token_gjsd(
    teacher_logits: Array,
    student_logits: Array,
    temperature: float,
    beta: float,
) -> Array:
    """Compute per-token generalized JSD in float32 (GKD/TRL ``beta`` convention, teacher detached)."""
    temp = jnp.asarray(temperature, dtype=jnp.float32)
    teacher_log_probs = jax.lax.stop_gradient(jax.nn.log_softmax(teacher_logits.astype(jnp.float32) / temp, axis=-1))
    student_log_probs = jax.nn.log_softmax(student_logits.astype(jnp.float32) / temp, axis=-1)
    teacher_probs = jnp.exp(teacher_log_probs)
    student_probs = jnp.exp(student_log_probs)
    beta_f = jnp.asarray(beta, dtype=jnp.float32)
    one_minus_beta = jnp.asarray(1.0 - beta, dtype=jnp.float32)
    mixture_log_probs = jnp.logaddexp(
        teacher_log_probs + jnp.log(beta_f),
        student_log_probs + jnp.log1p(-beta_f),
    )
    kl_teacher = jnp.sum(teacher_probs * (teacher_log_probs - mixture_log_probs), axis=-1, dtype=jnp.float32)
    kl_student = jnp.sum(student_probs * (student_log_probs - mixture_log_probs), axis=-1, dtype=jnp.float32)
    return beta_f * kl_teacher + one_minus_beta * kl_student


def _per_token_topk_xent(
    teacher_logits: Array,
    student_logits: Array,
    temperature: float,
    top_k: int,
    add_tail: bool,
    beta: float | None = None,
) -> tuple[Array, Array]:
    """Compute teacher-top-k distillation divergence (forward KL, reverse KL, or GJSD).

    When ``add_tail`` is enabled, all non-top-k mass is represented by one
    extra bucket. Otherwise both teacher and student distributions are
    re-normalized over the selected support, matching TRL's top-k KD surface.
    When ``beta`` is set, evaluates the generalized Jensen-Shannon divergence
    (``beta <= 0`` -> forward KL, ``beta >= 1`` -> reverse KL, ``0 < beta < 1``
    -> GJSD) over that same top-k (+ optional tail) support instead of ignoring
    ``beta``. Per-token outputs stay float32.
    """
    vocab_size = int(teacher_logits.shape[-1])
    k = min(max(int(top_k), 1), vocab_size)
    teacher_log_probs = jax.lax.stop_gradient(
        jax.nn.log_softmax(teacher_logits.astype(jnp.float32) / temperature, axis=-1)
    )
    student_log_probs = jax.nn.log_softmax(student_logits.astype(jnp.float32) / temperature, axis=-1)
    top_teacher_log_probs, top_indices = jax.lax.top_k(teacher_log_probs, k)
    top_student_log_probs = jnp.take_along_axis(student_log_probs, top_indices, axis=-1)

    if add_tail and k < vocab_size:
        top_teacher_probs = jnp.exp(top_teacher_log_probs)
        top_student_probs = jnp.exp(top_student_log_probs)
        eps = jnp.asarray(1e-7, dtype=jnp.float32)
        teacher_tail_prob = jnp.clip(1.0 - jnp.sum(top_teacher_probs, axis=-1, keepdims=True), eps, 1.0)
        student_tail_prob = jnp.clip(1.0 - jnp.sum(top_student_probs, axis=-1, keepdims=True), eps, 1.0)
        t_lp = jnp.concatenate([top_teacher_log_probs, jnp.log(teacher_tail_prob)], axis=-1)
        s_lp = jnp.concatenate([top_student_log_probs, jnp.log(student_tail_prob)], axis=-1)
    else:
        t_lp = jax.nn.log_softmax(top_teacher_log_probs, axis=-1)
        s_lp = jax.nn.log_softmax(top_student_log_probs, axis=-1)

    t_p = jnp.exp(t_lp)
    if beta is None:
        xent = -jnp.sum(t_p * s_lp, axis=-1)
        entropy = -jnp.sum(t_p * t_lp, axis=-1)
        return xent, entropy
    beta_val = float(beta)
    if beta_val <= 0.0:
        fwd_kl = jnp.sum(t_p * (t_lp - s_lp), axis=-1)
        return fwd_kl, jnp.zeros_like(fwd_kl)
    s_p = jnp.exp(s_lp)
    if beta_val >= 1.0:
        rev_kl = jnp.sum(s_p * (s_lp - t_lp), axis=-1)
        return rev_kl, jnp.zeros_like(rev_kl)
    beta_f = jnp.asarray(beta_val, dtype=jnp.float32)
    one_minus_beta = jnp.asarray(1.0 - beta_val, dtype=jnp.float32)
    m_lp = jnp.logaddexp(t_lp + jnp.log(beta_f), s_lp + jnp.log1p(-beta_f))
    kl_t = jnp.sum(t_p * (t_lp - m_lp), axis=-1)
    kl_s = jnp.sum(s_p * (s_lp - m_lp), axis=-1)
    jsd = beta_f * kl_t + one_minus_beta * kl_s
    return jsd, jnp.zeros_like(jsd)


def _per_token_topk_xent_from_cache(
    student_logits: Array,
    teacher_topk_idx: Array,
    teacher_topk_logp: Array,
    teacher_tail_logp: Array | None,
    add_tail: bool,
) -> tuple[Array, Array]:
    """Teacher-top-k distillation cross-entropy and entropy from CACHED teacher tensors (T = 1).

    The offline-teacher twin of :func:`_per_token_topk_xent`: the teacher's top-k ids and full-vocabulary
    log-probs come from the cache, only the student side is computed here. With the cache holding the
    teacher's exact top-k this equals :func:`_per_token_topk_xent` term by term:

    * ``add_tail=True``: ``xent = -(sum_k p_k log s_k + p_T log s_T)`` with ``s_T = clip(1 - sum_k s_k)`` and
      ``p_T = exp(teacher_tail_logp)`` when given (exact even for tiny tails), else ``clip(1 - sum_k p_k)``;
      ``entropy = -(sum_k p_k log p_k + p_T log p_T)``.
    * ``add_tail=False``: both distributions renormalised over the k support.

    Args:
        student_logits: ``[..., V]`` student logits.
        teacher_topk_idx: ``[..., k]`` vocabulary ids of the teacher's top-k.
        teacher_topk_logp: ``[..., k]`` teacher log-probs at those ids (normalised over the full vocabulary).
        teacher_tail_logp: ``[...]`` teacher log tail mass, or ``None`` to derive it from the top-k.
        add_tail: Tail-bucket form or support-renormalised form.

    Returns:
        ``(per_token_distill_xent, per_token_teacher_entropy)`` float32 tensors of shape ``[...]``.
    """
    student_log_probs = jax.nn.log_softmax(student_logits.astype(jnp.float32), axis=-1)
    top_student_log_probs = jnp.take_along_axis(student_log_probs, teacher_topk_idx.astype(jnp.int32), axis=-1)
    top_teacher_log_probs = jax.lax.stop_gradient(teacher_topk_logp.astype(jnp.float32))
    if add_tail:
        eps = jnp.asarray(1e-7, dtype=jnp.float32)
        top_teacher_probs = jnp.exp(top_teacher_log_probs)
        if teacher_tail_logp is not None:
            teacher_tail_log_prob = jax.lax.stop_gradient(teacher_tail_logp.astype(jnp.float32))
            teacher_tail_prob = jnp.exp(teacher_tail_log_prob)
        else:
            teacher_tail_prob = jnp.clip(1.0 - jnp.sum(top_teacher_probs, axis=-1), eps, 1.0)
            teacher_tail_log_prob = jnp.log(teacher_tail_prob)
        student_tail_prob = jnp.clip(1.0 - jnp.sum(jnp.exp(top_student_log_probs), axis=-1), eps, 1.0)
        student_tail_log_prob = jnp.log(student_tail_prob)
        xent = -(jnp.sum(top_teacher_probs * top_student_log_probs, axis=-1) + teacher_tail_prob * student_tail_log_prob)
        entropy = -(
            jnp.sum(top_teacher_probs * top_teacher_log_probs, axis=-1) + teacher_tail_prob * teacher_tail_log_prob
        )
        return xent, entropy
    teacher_support_log_probs = jax.nn.log_softmax(top_teacher_log_probs, axis=-1)
    student_support_log_probs = jax.nn.log_softmax(top_student_log_probs, axis=-1)
    teacher_support_probs = jnp.exp(teacher_support_log_probs)
    xent = -jnp.sum(teacher_support_probs * student_support_log_probs, axis=-1)
    entropy = -jnp.sum(teacher_support_probs * teacher_support_log_probs, axis=-1)
    return xent, entropy


def _compute_kl_and_ce(
    student_logits: Array,
    teacher_logits: Array,
    mask: Array,
    safe_labels: Array,
    use_hard_labels: bool,
    temperature: float,
    group_onehot: Array | None = None,
) -> tuple[Array, ...]:
    """Reduce per-token KL/CE contributions over one chunk of logits.

    With ``group_onehot`` (``[..., G]``) two more ``[G]`` outputs follow: the per-group masked KL sums and
    mask mass.

    Wraps :func:`_per_token_kl_and_entropy` with mask-weighted summation and the
    optional hard-label cross-entropy on the student logits. Returns
    float32 scalars so chunked callers can accumulate cheaply (and
    without bf16 rounding or batch-wide entropy cancellation) while never
    carrying per-token logits.

    Args:
        student_logits: Student logits ``[..., vocab]`` for the chunk.
        teacher_logits: Teacher logits with the same shape (already
            stop-gradient'd upstream).
        mask: Per-token loss mask matching the leading axes of the
            logits.
        safe_labels: Integer labels with ``-100`` replaced by ``0``
            (so the CE path is safe to gather even on masked
            positions).
        use_hard_labels: Whether to also accumulate the supervised
            CE term against ``safe_labels``.
        temperature: Softmax temperature forwarded to
            :func:`_per_token_kl_and_entropy`.

    Returns:
        ``(kl_sum, teacher_entropy_sum, ce_sum, mask_sum)``
        float32 scalars; ``ce_sum`` is zero when ``use_hard_labels``
        is ``False``.
    """
    per_token_kl, per_token_teacher_entropy = _per_token_kl_and_entropy(
        teacher_logits,
        student_logits,
        temperature,
    )

    mask_f32 = mask.astype(jnp.float32)
    kl_sum = jnp.sum(per_token_kl * mask_f32)
    teacher_entropy_sum = jnp.sum(per_token_teacher_entropy * mask_f32)
    mask_sum = jnp.sum(mask_f32)

    ce_sum = jnp.zeros((), dtype=jnp.float32)
    if use_hard_labels:
        per_token_ce = optax.softmax_cross_entropy_with_integer_labels(
            student_logits.astype(jnp.float32),
            safe_labels,
        )
        ce_sum = jnp.sum(per_token_ce * mask_f32)

    if group_onehot is not None:
        kl_sums, mass_sums = _group_sums(per_token_kl, mask_f32, group_onehot)
        return kl_sum, teacher_entropy_sum, ce_sum, mask_sum, kl_sums, mass_sums
    return kl_sum, teacher_entropy_sum, ce_sum, mask_sum


def _finalize_distillation_metrics(
    kl_sum: Array,
    teacher_entropy_sum: Array,
    ce_sum: Array,
    mask_sum: Array,
    temperature: float,
    alpha: float,
    use_hard_labels: bool,
) -> tuple[Array, dict[str, Array]]:
    """Normalise accumulated distillation/CE sums into the final loss and metrics.

    Divides the scan-accumulated sums by the total mask weight,
    multiplies the distillation half by ``temperature**2`` (the
    canonical Hinton rescaling), and mixes the soft-target term with
    the supervised CE via ``alpha``. Accumulating per-token KL directly
    avoids subtracting two large ``~N*ln(V)`` batch totals at the end.

    Args:
        kl_sum: Accumulated masked sum of per-token distillation KL
            divergence (float32).
        teacher_entropy_sum: Accumulated masked sum of per-token
            teacher entropy (float32).
        ce_sum: Accumulated masked sum of supervised CE
            (``0`` when ``use_hard_labels`` is ``False``).
        mask_sum: Total mask weight across all processed tokens.
        temperature: Softmax temperature (used to rescale the KL term
            by ``T^2``).
        alpha: KL / CE mixing weight; ``1.0`` is pure distillation.
        use_hard_labels: Whether the CE term should be folded into the
            total loss.

    Returns:
        ``(total_loss, metrics)`` float32 scalars; ``metrics`` carries
        ``kl_loss``, ``distill_xent_loss``, ``teacher_entropy_loss``,
        and ``ce_loss``.
    """
    alpha_s = jnp.float32(alpha)
    temp_sq = jnp.float32(temperature * temperature)
    normalizer = jnp.maximum(mask_sum.astype(jnp.float32), jnp.float32(1.0))

    kl_loss = (kl_sum.astype(jnp.float32) / normalizer) * temp_sq
    teacher_entropy_loss = (teacher_entropy_sum.astype(jnp.float32) / normalizer) * temp_sq
    distill_xent_loss = kl_loss + teacher_entropy_loss
    total_loss = alpha_s * kl_loss

    ce_loss = jnp.zeros((), dtype=jnp.float32)
    if use_hard_labels:
        ce_loss = ce_sum.astype(jnp.float32) / normalizer
        total_loss = total_loss + (jnp.float32(1.0) - alpha_s) * ce_loss

    metrics = {
        "kl_loss": kl_loss,
        "distill_xent_loss": distill_xent_loss,
        "teacher_entropy_loss": teacher_entropy_loss,
        "ce_loss": ce_loss,
    }
    return total_loss, metrics


def _build_mask_and_labels(
    attention_mask: Array | None,
    loss_mask: Array | None,
    labels: Array | None,
    dtype: jnp.dtype,
    seq_len: int,
    batch_size: int,
) -> tuple[Array, Array, bool]:
    """Compose the per-token loss mask and produce a safe-label tensor.

    Priority for the base mask: ``loss_mask`` > ``attention_mask`` >
    all-ones. When ``labels`` are provided, positions with
    ``label == -100`` are zeroed out of the mask and the labels are
    cloned with ``-100`` replaced by ``0`` so they remain safe to
    gather even on masked positions.

    Args:
        attention_mask: Optional ``[batch, seq_len]`` padding mask.
        loss_mask: Optional task-specific token mask (takes precedence
            over ``attention_mask``).
        labels: Optional integer label tensor.
        dtype: Output dtype for the mask.
        seq_len: Sequence length (used for the all-ones fallback).
        batch_size: Batch size (used for the all-ones fallback).

    Returns:
        ``(mask, safe_labels, has_labels)``: combined per-token mask,
        a label tensor safe for the CE gather (zeros where
        ``has_labels`` is ``False``), and a Python bool indicating
        whether labels were supplied.
    """
    if loss_mask is not None:
        mask = loss_mask.astype(dtype)
    elif attention_mask is not None:
        mask = attention_mask.astype(dtype)
    else:
        mask = jnp.ones((batch_size, seq_len), dtype=dtype)

    has_labels = labels is not None
    if has_labels:
        valid_label_mask = (labels != -100).astype(dtype)
        mask = mask * valid_label_mask
        safe_labels = jnp.where(labels == -100, 0, labels)
    else:
        safe_labels = jnp.zeros((batch_size, seq_len), dtype=jnp.int32)

    return mask, safe_labels, has_labels


def _resolve_vocab_parallel_mesh(partition_manager: tp.Any) -> tp.Any:
    """Stage-local ``jax.Mesh`` for vocab-parallel reduction, or ``None``.

    Resolves the in-context mesh (``shard_map`` needs a raw ``jax.Mesh``; under MPMD/pipeline we want
    the per-stage submesh, not the global mpmd mesh). Returns ``None`` when no ``PartitionManager`` is
    supplied or the mesh has no real (>1) ``tp`` axis -- callers then fall back to the dense
    (non-sharded) kernel path, for which vocab-parallel would be a pure-overhead no-op.
    """
    if partition_manager is None:
        return None
    mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
    # Engage vocab-parallel shard_map only for a real (>1) ``tp`` axis. At ``tp == 1`` there is no vocab
    # dimension to shard: the ``psum`` collapses to an identity (zero benefit) while still forcing every
    # leading [batch, seq] dim to be divisible by the meshed axes -- a divisibility constraint the dense
    # path never imposes. Gating on ``tp > 1`` keeps the path on for genuine tensor parallelism only.
    if mesh is not None and "tp" in mesh.axis_names and int(mesh.shape["tp"]) > 1:
        return mesh
    return None


def _vp_leading_pads(leading_shape: tuple[int, ...], token_spec: tp.Any, mesh: tp.Any) -> list[int]:
    """Per-dim padding so every meshed ``[batch, seq]`` dim divides evenly by the axes sharding it.

    ``jax.shard_map`` requires each meshed dim be evenly divisible by the product of its mesh axes; a
    non-divisible micro-batch (sharded over ``fsdp*dp``) or a sequence length not divisible by ``sp`` would
    otherwise raise. Returns the pad amount per leading dim (0 when already divisible; all Python ints,
    static at trace time).
    """

    def _axis_prod(entry: tp.Any) -> int:
        names = entry if isinstance(entry, tuple) else ((entry,) if entry is not None else ())
        prod = 1
        for nm in names:
            prod *= int(mesh.shape[nm])
        return prod

    return [
        (-int(d)) % max(_axis_prod(token_spec[i]) if i < len(token_spec) else 1, 1) for i, d in enumerate(leading_shape)
    ]


def _pad_leading(arr: Array, pads: list[int], fill: float = 0.0) -> Array:
    """Right-pad the leading ``len(pads)`` dims of ``arr`` (trailing vocab dim, if any, untouched)."""
    spec = [(0, int(p)) for p in pads] + [(0, 0)] * (arr.ndim - len(pads))
    return jnp.pad(arr, spec, constant_values=fill)


def distillation_loss(
    student_logits: Array,
    teacher_logits: Array,
    attention_mask: Array | None = None,
    loss_mask: Array | None = None,
    labels: Array | None = None,
    use_hard_labels: bool = False,
    temperature: float = 4.0,
    alpha: float = 0.9,
    beta: float | None = None,
    cakld_gamma: float | None = None,
    loss_top_k: int = 0,
    loss_add_tail: bool = False,
    shift_tokens: bool = True,
    partition_manager: tp.Any = None,
    metric_group_ids: Array | None = None,
    num_metric_groups: int = 0,
) -> tuple[Array, dict[str, Array]]:
    """Compute knowledge distillation loss between student and teacher models.

    This function implements the distillation loss as described in Hinton et al.'s
    "Distilling the Knowledge in a Neural Network". It combines KL divergence loss
    between temperature-scaled teacher and student distributions with optional
    supervised learning loss on hard labels.

    Args:
        student_logits (Array): Raw logits from the student model.
            Shape: [batch_size, sequence_length, vocab_size]
        teacher_logits (Array): Raw logits from the teacher model.
            Shape: [batch_size, sequence_length, vocab_size]
        attention_mask (Array | None): Mask indicating valid tokens.
            1 for valid tokens, 0 for padding. Shape: [batch_size, sequence_length]
        loss_mask (Array | None): Optional task-specific token mask used for loss
            computation. When provided, this takes priority over attention_mask.
            Useful for assistant-only objectives where prompt tokens are masked out.
        labels (Array | None): Ground truth labels for supervised loss.
            Shape: [batch_size, sequence_length]
        use_hard_labels (bool): Whether to include supervised loss with hard labels.
            If True, combines distillation loss with cross-entropy loss.
        temperature (float): Temperature for softening probability distributions.
            Higher values create softer distributions. Default: 4.0
        alpha (float): Weight for distillation loss vs supervised loss.
            1.0 means pure distillation, 0.0 means pure supervised. Default: 0.9
        beta: Optional generalized Jensen-Shannon interpolation coefficient.
            Mutually exclusive with ``cakld_gamma``.
        cakld_gamma: Optional Confidence-Aware KL coefficient. When set,
            computes ``gamma * KL(p_student || p_teacher) + (1 - gamma) *
            KL(p_teacher || p_student)``. The scalar is intended to be the
            precomputed averaged teacher-token confidence described by CAKLD.
        shift_tokens: When ``True`` (``LossConfig.shift_tokens`` default),
            apply the causal shift before both the KL/JSD and the hard-label
            CE terms: student/teacher logits drop the last time step
            (``[:, :-1]``) while labels and the completion/attention mask drop
            the first (``[:, 1:]``), so position ``t`` is trained against
            token ``t + 1``. This matches ``ForCausalLMLoss`` (which shifts
            internally) and the UNSHIFTED ``-100``/completion labels the
            distillation trainer builds. When ``False``, logits at ``t`` are
            trained against the label at ``t`` (no shift).

    Returns:
        tuple[Array, dict[str, Array]]: Scalar loss value combining distillation
        and optional supervised loss together with the individual components.

    Note:
        The distillation metrics are:
        ``distill_xent_loss = E_t[-log p_s] * T^2``,
        ``teacher_entropy_loss = E_t[-log p_t] * T^2``,
        ``kl_loss = distill_xent_loss - teacher_entropy_loss``.
        Masking semantics follow ``loss_mask`` > ``attention_mask`` and combine
        with ``labels != -100`` when labels are provided.
    """
    # Loss mixing and reductions must retain float32 precision even for bf16 logits.
    dtype = jnp.float32
    # The teacher is frozen in distillation: detach it so no gradient leaks into the
    # teacher branch (the fused-KL forward path only stop-grads in some temperature
    # regimes). No-op for real training where teacher params aren't trainable.
    teacher_logits = jax.lax.stop_gradient(teacher_logits)
    alpha_s = jnp.array(alpha, dtype=dtype)
    temp_sq = jnp.array(temperature * temperature, dtype=dtype)

    # Causal shift (LossConfig.shift_tokens default). Position t predicts token t+1, so align the
    # student/teacher distributions at [:, :-1] against labels[:, 1:] and the completion/attention
    # mask[:, 1:] for BOTH the KL/JSD term and the hard-label CE term. This mirrors ForCausalLMLoss
    # (which shifts internally) and the UNSHIFTED -100/completion labels the distillation trainer
    # builds. Everything downstream (dense, vocab-parallel, chunked-in-caller, top-k, CAKLD) then
    # operates on the shifted window, including the shard_map divisibility pads which re-read the
    # now-shifted leading shapes.
    if shift_tokens:
        student_logits = student_logits[:, :-1]
        teacher_logits = teacher_logits[:, :-1]
        if labels is not None:
            labels = labels[:, 1:]
        if attention_mask is not None:
            attention_mask = attention_mask[:, 1:]
        if loss_mask is not None:
            loss_mask = loss_mask[:, 1:]
        if metric_group_ids is not None:
            metric_group_ids = metric_group_ids[:, 1:]
    group_metrics = metric_group_ids is not None and num_metric_groups > 0

    # Combined per-token loss mask: loss_mask > attention_mask, AND labels != -100.
    if loss_mask is not None:
        mask = loss_mask.astype(dtype)
    elif attention_mask is not None:
        mask = attention_mask.astype(dtype)
    else:
        mask = None
    if labels is not None:
        valid_label_mask = (labels != -100).astype(dtype)
        mask = valid_label_mask if mask is None else mask * valid_label_mask
    if cakld_gamma is not None and (loss_top_k > 0 or loss_add_tail):
        raise ValueError("`cakld_gamma` is not supported with `loss_top_k` / `loss_add_tail`.")

    # Vocab-parallel reduction. When a ``PartitionManager`` is supplied (and the in-context mesh has a
    # real >1 ``tp`` axis), resolve the semantic ``[BATCH, LENGTH, VOCAB]`` / ``[BATCH, LENGTH]`` specs
    # and run the KL/CE inside a ``jax.shard_map`` so the vocabulary stays TP-sharded -- the full
    # ``[B, S, V]`` logits are never all-reduced (the large-vocab distillation OOM). The op infers the
    # vocab axis from the logit spec and forces ``check_vma=True`` for an exact gradient.
    _vp_mesh = _resolve_vocab_parallel_mesh(partition_manager)
    _vp_logit_spec = None
    _vp_token_spec = None
    if _vp_mesh is not None:
        _vp_logit_spec = partition_manager.resolve([BATCH, LENGTH, VOCAB], MODE_TRAIN)
        _vp_token_spec = partition_manager.resolve([BATCH, LENGTH], MODE_TRAIN)

    if loss_top_k > 0:
        # Teacher-top-k KD has no fused-kernel equivalent -> compute natively (honoring beta when set).
        per_token_distill_xent, per_token_teacher_entropy = _per_token_topk_xent(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            temperature=temperature,
            top_k=loss_top_k,
            add_tail=loss_add_tail,
            beta=beta,
        )
        per_token_divergence = per_token_distill_xent - per_token_teacher_entropy
        if mask is not None:
            mask_f32 = mask.astype(jnp.float32)
            normalizer = jnp.maximum(jnp.sum(mask_f32), jnp.float32(1.0))
            distill_xent_loss = jnp.sum(per_token_distill_xent * mask_f32) / normalizer
            teacher_entropy_loss = jnp.sum(per_token_teacher_entropy * mask_f32) / normalizer
            divergence_loss = jnp.sum(per_token_divergence * mask_f32) / normalizer
        else:
            distill_xent_loss = jnp.mean(per_token_distill_xent)
            teacher_entropy_loss = jnp.mean(per_token_teacher_entropy)
            divergence_loss = jnp.mean(per_token_divergence)
        distill_xent_loss = distill_xent_loss * temp_sq
        teacher_entropy_loss = teacher_entropy_loss * temp_sq
        kl_loss = divergence_loss * temp_sq
    else:
        # ejkernel fused KL: forward KL by default (beta is None), or the generalized
        # JSD when beta is set, or CAKLD when gamma is set. The kernel streams both
        # softmaxes over the vocabulary without materializing a [..., V] log-softmax
        # and supplies the student gradient with the teacher detached. The loss is
        # already masked-mean * T^2.
        #
        # Vocab-parallel KL keeps the full [B, S, V] logits sharded. The XLA backend
        # supports forward, reverse, and JSD in this mode; TileLang's TP path is
        # narrower, so EasyDeL forces platform="xla".
        def _run_fused_kl(
            direction: str,
            *,
            beta_value: float = 0.5,
            want_entropy: bool = False,
        ):
            return fused_kl_vocab_parallel(
                student_logits,
                teacher_logits,
                mask,
                direction=direction,
                temperature=temperature,
                beta=beta_value,
                return_teacher_entropy=want_entropy,
                mesh=_vp_mesh,
                logit_spec=_vp_logit_spec,
                token_spec=_vp_token_spec,
            )

        if cakld_gamma is not None:
            gamma = float(cakld_gamma)
            if not 0.0 <= gamma <= 1.0:
                raise ValueError("`cakld_gamma` must be within [0, 1] when set.")
            if beta is not None:
                raise ValueError("`cakld_gamma` is mutually exclusive with GJSD `beta`.")
            forward_kl = _run_fused_kl("forward").loss.astype(jnp.float32)
            reverse_kl = _run_fused_kl("reverse").loss.astype(jnp.float32)
            gamma_s = jnp.asarray(gamma, dtype=jnp.float32)
            kl_loss = gamma_s * reverse_kl + (jnp.asarray(1.0, dtype=jnp.float32) - gamma_s) * forward_kl
            distill_xent_loss = kl_loss
            teacher_entropy_loss = jnp.zeros((), dtype=jnp.float32)
        else:
            direction = resolve_kl_direction(beta)
            want_entropy = beta is None
            out = _run_fused_kl(
                direction,
                beta_value=(0.5 if beta is None else float(beta)),
                want_entropy=want_entropy,
            )
            kl_loss = out.loss.astype(jnp.float32)
            if want_entropy:
                teacher_entropy_loss = out.teacher_entropy.astype(jnp.float32)
                distill_xent_loss = kl_loss + teacher_entropy_loss
            else:
                teacher_entropy_loss = jnp.zeros((), dtype=jnp.float32)
                distill_xent_loss = kl_loss

    total_loss = alpha_s * kl_loss
    ce_loss = jnp.array(0.0, dtype=dtype)
    if use_hard_labels and labels is not None and alpha < 1.0:
        safe_labels = jnp.where(labels == -100, 0, labels)
        # Binary kernel weights: the (possibly loss-group weighted) mask is applied once, below.
        kernel_ce_weights = None if mask is None else (mask != 0).astype(dtype)
        if _vp_mesh is not None:
            # Match the KL: with a tensor-parallel-sharded vocabulary, compute the supervised CE
            # vocab-parallel too via the module op (softmax normalizer + target-logit gather via psum
            # over the TP axis) so the CE never all-reduces the full [B, S, V] logits either. ``reduction
            # ="none"`` returns the per-token [B, S] loss (kept TP/data-sharded via ``out_specs``); the
            # masking/normalization below is shared with the dense path for exact parity. The op infers the
            # vocab axis from ``in_specs[0]`` and forces ``check_vma=True`` so the vocab-parallel custom
            # backward gives an exact gradient (verified value+grad vs dense). Pass the loss ``mask`` as the
            # weights (``None`` when there is none) so masked rows hit the kernel's per-row sparse early-exit
            # instead of paying the full softmax; the per-row mask multiply below is then idempotent.
            # Pad leading [batch, seq] up to the meshed-axis product (shard_map divisibility); padded labels
            # are ``-100`` (ignored) and the per-token loss is sliced back to [B, S] before the mask multiply.
            _ce_pads = _vp_leading_pads(student_logits.shape[:-1], _vp_token_spec, _vp_mesh)
            _ce_s = student_logits
            _ce_l = safe_labels.astype(jnp.int32)
            _ce_w = kernel_ce_weights
            if any(_ce_pads):
                _ce_s = _pad_leading(student_logits, _ce_pads)
                _ce_l = _pad_leading(safe_labels.astype(jnp.int32), _ce_pads, fill=-100)
                _ce_w = _pad_leading(kernel_ce_weights, _ce_pads, fill=0.0) if mask is not None else None
            ce_out = _fused_ce(
                _ce_s,
                _ce_l,
                _ce_w,
                reduction="none",
                ignore_index=-100,
                platform="xla",
                mesh=_vp_mesh,
                in_specs=(_vp_logit_spec, _vp_token_spec, _vp_token_spec),
                out_specs=_vp_token_spec,
            )
            per_token_ce = ce_out.loss.astype(dtype)
            if any(_ce_pads):
                per_token_ce = per_token_ce[tuple(slice(0, d) for d in student_logits.shape[:-1])]
        else:
            # Pass the loss ``mask`` as weights (``None`` when there is none) for the kernel's per-row
            # sparse early-exit; the per-row mask multiply below stays exact (idempotent for a 0/1 mask).
            ce_out = _fused_ce(
                student_logits,
                safe_labels.astype(jnp.int32),
                kernel_ce_weights,
                reduction="none",
                ignore_index=-100,
                platform="xla",
            )
            per_token_ce = ce_out.loss.astype(dtype)

        if mask is not None:
            ce_loss = per_token_ce * mask
            normalizer = jnp.maximum(jnp.sum(mask), jnp.array(1.0, dtype=dtype))
            ce_loss = jnp.sum(ce_loss) / normalizer
        else:
            ce_loss = jnp.mean(per_token_ce)

        total_loss = total_loss + (jnp.array(1.0, dtype=dtype) - alpha_s) * ce_loss

    if group_metrics:
        group_onehot = (
            metric_group_ids.astype(jnp.int32)[..., None] == jnp.arange(num_metric_groups, dtype=jnp.int32)
        ).astype(jnp.float32)
        mask_f32_for_groups = (
            mask.astype(jnp.float32) if mask is not None else jnp.ones(student_logits.shape[:2], dtype=jnp.float32)
        )
        if loss_top_k > 0:
            per_token_kl_for_groups = jax.lax.stop_gradient(per_token_divergence)
        elif cakld_gamma is not None:
            _fwd_kl, _ = _per_token_kl_and_entropy(teacher_logits, student_logits, temperature)
            _rev_kl = _per_token_reverse_kl(teacher_logits, student_logits, temperature)
            _g = jnp.asarray(float(cakld_gamma), dtype=jnp.float32)
            per_token_kl_for_groups = jax.lax.stop_gradient(_g * _rev_kl + (jnp.float32(1.0) - _g) * _fwd_kl)
        elif beta is None or float(beta) <= 0.0:
            _fwd_kl, _ = _per_token_kl_and_entropy(teacher_logits, student_logits, temperature)
            per_token_kl_for_groups = jax.lax.stop_gradient(_fwd_kl)
        elif float(beta) >= 1.0:
            per_token_kl_for_groups = jax.lax.stop_gradient(
                _per_token_reverse_kl(teacher_logits, student_logits, temperature)
            )
        else:
            per_token_kl_for_groups = jax.lax.stop_gradient(
                _per_token_gjsd(teacher_logits, student_logits, temperature, float(beta))
            )
        g_kl_sums, g_mass_sums = _group_sums(per_token_kl_for_groups, mask_f32_for_groups, group_onehot)
        g_mask_sum = jnp.sum(mask_f32_for_groups)
        group_ratio_metrics = _group_ratio_components(g_kl_sums, g_mass_sums, g_mask_sum, temperature)
    else:
        group_ratio_metrics = {}

    metrics = {
        "kl_loss": jnp.asarray(kl_loss, dtype=jnp.float32),
        "distill_xent_loss": jnp.asarray(distill_xent_loss, dtype=jnp.float32),
        "teacher_entropy_loss": jnp.asarray(teacher_entropy_loss, dtype=jnp.float32),
        "ce_loss": jnp.asarray(ce_loss, dtype=jnp.float32),
        **group_ratio_metrics,
    }
    return total_loss, metrics


def mtp_distillation_loss(
    student_mtp_logits: Array,
    teacher_logits: Array,
    attention_mask: Array | None = None,
    loss_mask: Array | None = None,
    labels: Array | None = None,
    temperature: float = 4.0,
    beta: float | None = None,
    cakld_gamma: float | None = None,
    partition_manager: tp.Any = None,
) -> Array:
    """Soft KD for a Multi-Token-Prediction head.

    The student's MTP head at position ``t`` predicts token ``t + 2``, i.e. the
    distribution ``P_student(x_{t+2} | x_{<=t+1})``. The *teacher's own ordinary
    next-token head* at position ``t + 1`` is exactly the same conditional,
    ``P_teacher(x_{t+2} | x_{<=t+1})`` — so the teacher needs no MTP head: we just
    shift its logits left by one and use them as the soft target. Alignment and
    masking mirror ``Qwen3_5ForCausalLM.compute_mtp_loss`` (shift-by-2 / ignore the
    trailing two positions, which have no valid ``t + 2`` target).

    Args:
        student_mtp_logits: ``(B, S, V)`` student MTP logits (predicting ``t + 2``).
        teacher_logits: ``(B, S, V)`` teacher next-token logits (predicting ``t + 1``).
        attention_mask: ``(B, S)`` padding mask (fallback when ``loss_mask`` is None).
        loss_mask: ``(B, S)`` completion/assistant mask (takes priority).
        labels: Optional ``(B, S)`` labels; positions equal to ``-100`` are excluded.
        temperature: Softmax temperature, shared with the main KD term.
        beta: Same divergence selector as :func:`distillation_loss` (``None`` ->
            forward KL, ``<=0`` -> forward, ``>=1`` -> reverse, else generalized JSD).
        cakld_gamma: Optional CAKLD coefficient. Mutually exclusive with ``beta``.

    Returns:
        Scalar float32 masked-mean divergence (already scaled by ``T**2`` by the kernel).
    """
    b, s = int(student_mtp_logits.shape[0]), int(student_mtp_logits.shape[1])
    # teacher target for position t = teacher_logits[:, t + 1]; pad the last column
    # (masked out) and slice to s so s < 2 stays shape-safe.
    teacher_target = jnp.concatenate([teacher_logits[:, 1:], teacher_logits[:, -1:]], axis=1)[:, :s]
    base = loss_mask if loss_mask is not None else attention_mask
    base = jnp.ones((b, s), dtype=jnp.float32) if base is None else base.astype(jnp.float32)
    if labels is not None:
        base = base * (labels != -100).astype(jnp.float32)
    # mask[:, t] valid iff x_{t+2} is a real token -> base shifted by 2, trailing 2 zeroed.
    mtp_mask = jnp.concatenate([base[:, 2:], jnp.zeros((b, 2), dtype=jnp.float32)], axis=1)[:, :s]

    if cakld_gamma is not None:
        gamma = float(cakld_gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("`cakld_gamma` must be within [0, 1] when set.")
        if beta is not None:
            raise ValueError("`cakld_gamma` is mutually exclusive with GJSD `beta`.")
    direction = resolve_kl_direction(beta)

    # Vocab-parallel KL via shard_map (same mechanism as ``distillation_loss``): keeps the vocab
    # TP-sharded so the full [B, S, V] MTP logits are never all-reduced.
    vp_mesh = _resolve_vocab_parallel_mesh(partition_manager)

    def _run_mtp_kl(direction: str, beta_value: float = 0.5) -> Array:
        out = fused_kl_vocab_parallel(
            student_mtp_logits,
            teacher_target,
            mtp_mask,
            direction=direction,
            temperature=temperature,
            beta=beta_value,
            mesh=vp_mesh,
            logit_spec=partition_manager.resolve([BATCH, LENGTH, VOCAB], MODE_TRAIN) if vp_mesh is not None else None,
            token_spec=partition_manager.resolve([BATCH, LENGTH], MODE_TRAIN) if vp_mesh is not None else None,
        )
        return out.loss.astype(jnp.float32)

    if cakld_gamma is not None:
        gamma_s = jnp.asarray(float(cakld_gamma), dtype=jnp.float32)
        forward_kl = _run_mtp_kl("forward")
        reverse_kl = _run_mtp_kl("reverse")
        return (gamma_s * reverse_kl + (jnp.asarray(1.0, dtype=jnp.float32) - gamma_s) * forward_kl).astype(jnp.float32)

    return _run_mtp_kl(direction, 0.5 if beta is None else float(beta))


def mtp_chain_distillation_loss(
    chain_logits: Array,
    teacher_logits: Array,
    attention_mask: Array | None = None,
    loss_mask: Array | None = None,
    labels: Array | None = None,
    temperature: float = 4.0,
    beta: float | None = None,
    cakld_gamma: float | None = None,
    partition_manager: tp.Any = None,
) -> tuple[Array, list[Array]]:
    """Multi-step soft KD for a recursively-applied MTP head (FastMTP-style).

    Given ``chain_logits`` of shape ``(K, B, S, V)`` from
    ``Qwen3_5ForCausalLM.compute_mtp_chain`` — where step ``k`` (1-indexed) at
    position ``t`` predicts ``x_{t+k+1}`` — each step is distilled against the
    teacher's own next-token distribution at the matching offset: the teacher head
    at position ``t+k`` is exactly ``P(x_{t+k+1} | x_{<=t+k})``, so step ``k`` uses
    ``teacher_logits`` shifted left by ``k`` (with the trailing ``k+1`` positions
    masked — no valid target there). This trains the head to draft ``K`` tokens
    ahead, matching how the inference drafter recursively re-applies it.

    Args:
        chain_logits: ``(K, B, S, V)`` recursive MTP logits.
        teacher_logits: ``(B, S, V)`` teacher next-token logits.
        attention_mask / loss_mask: ``(B, S)`` masks (loss_mask takes priority).
        labels: Optional ``(B, S)`` labels; positions equal to ``-100`` are excluded.
        temperature: Shared softmax temperature.
        beta: Divergence selector (see :func:`distillation_loss`).
        cakld_gamma: Optional CAKLD coefficient. Mutually exclusive with ``beta``.

    Returns:
        ``(mean_kd_over_steps, [per_step_kd, ...])`` in float32.
    """
    n_steps, b, s, _ = chain_logits.shape
    base = loss_mask if loss_mask is not None else attention_mask
    base = jnp.ones((b, s), dtype=jnp.float32) if base is None else base.astype(jnp.float32)
    if labels is not None:
        base = base * (labels != -100).astype(jnp.float32)
    if cakld_gamma is not None:
        gamma = float(cakld_gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("`cakld_gamma` must be within [0, 1] when set.")
        if beta is not None:
            raise ValueError("`cakld_gamma` is mutually exclusive with GJSD `beta`.")
    direction = resolve_kl_direction(beta)

    # Vocab-parallel KL via shard_map keeps each step's [B, S, V] logits TP-sharded with no all-reduce.
    vp_mesh = _resolve_vocab_parallel_mesh(partition_manager)
    vp_logit_spec = partition_manager.resolve([BATCH, LENGTH, VOCAB], MODE_TRAIN) if vp_mesh is not None else None
    vp_token_spec = partition_manager.resolve([BATCH, LENGTH], MODE_TRAIN) if vp_mesh is not None else None

    per_step: list[Array] = []
    total = jnp.zeros((), jnp.float32)

    def _run_chain_kl(
        step_logits: Array,
        target_logits: Array,
        mask: Array | None,
        direction: str,
        beta_value: float = 0.5,
    ) -> Array:
        out = fused_kl_vocab_parallel(
            step_logits,
            target_logits,
            mask,
            direction=direction,
            temperature=temperature,
            beta=beta_value,
            mesh=vp_mesh,
            logit_spec=vp_logit_spec,
            token_spec=vp_token_spec,
        )
        return out.loss.astype(jnp.float32)

    for j in range(int(n_steps)):
        k = j + 1
        # teacher target for step k = teacher_logits shifted left by k (pad tail, masked).
        tail = jnp.broadcast_to(teacher_logits[:, -1:], (b, k, teacher_logits.shape[-1]))
        teacher_target = jnp.concatenate([teacher_logits[:, k:], tail], axis=1)[:, :s]
        mask = jnp.concatenate([base[:, k + 1 :], jnp.zeros((b, k + 1), dtype=jnp.float32)], axis=1)[:, :s]
        if cakld_gamma is not None:
            gamma_s = jnp.asarray(float(cakld_gamma), dtype=jnp.float32)
            forward_kl = _run_chain_kl(chain_logits[j], teacher_target, mask, "forward")
            reverse_kl = _run_chain_kl(chain_logits[j], teacher_target, mask, "reverse")
            step_loss = (gamma_s * reverse_kl + (jnp.asarray(1.0, dtype=jnp.float32) - gamma_s) * forward_kl).astype(
                jnp.float32
            )
        else:
            step_loss = _run_chain_kl(chain_logits[j], teacher_target, mask, direction, 0.5 if beta is None else beta)
        per_step.append(step_loss)
        total = total + step_loss
    return total / jnp.asarray(n_steps, jnp.float32), per_step


def chunked_distillation_loss(
    student_hidden: Array,
    teacher_hidden: Array | None,
    student_lm_head_fn: tp.Callable[[Array], Array],
    teacher_lm_head_fn: tp.Callable[[Array], Array] | None,
    attention_mask: Array | None = None,
    loss_mask: Array | None = None,
    labels: Array | None = None,
    use_hard_labels: bool = False,
    temperature: float = 4.0,
    alpha: float = 0.9,
    chunk_size: int = 128,
    checkpoint_chunks: bool = True,
    z_loss: float = 0.0,
    shift_tokens: bool = True,
    teacher_topk_idx: Array | None = None,
    teacher_topk_logp: Array | None = None,
    teacher_tail_logp: Array | None = None,
    teacher_cache_add_tail: bool = True,
    metric_group_ids: Array | None = None,
    num_metric_groups: int = 0,
    beta: float | None = None,
    cakld_gamma: float | None = None,
    loss_top_k: int = 0,
    loss_add_tail: bool = False,
) -> tuple[Array, dict[str, Array]]:
    """Memory-efficient distillation loss that avoids materialising full logits.

    Per-group observables: with ``metric_group_ids`` (``[B, L]`` int, unshifted like ``labels``, ``-1`` = no
    group) and ``num_metric_groups > 0`` the components also carry ``group_kl_ratio`` / ``group_mass_ratio``
    (``[G]``: masked per-group KL sums times ``T^2`` and mask mass, both divided by this call's normalizer), so
    token-weighted microbatch recombination keeps their ratio equal to each group's mean token KL.

    Offline-teacher mode: when ``teacher_topk_idx`` / ``teacher_topk_logp`` (and optionally
    ``teacher_tail_logp``) are given, ``teacher_hidden`` / ``teacher_lm_head_fn`` are unused and each
    chunk's soft term is the cached top-k (+ tail bucket when ``teacher_cache_add_tail``) cross-entropy
    of :func:`_per_token_topk_xent_from_cache`. The cached tensors are position-aligned with the hidden
    states (position ``t`` holds the teacher's distribution over token ``t + 1``) and are shifted with
    them.

    Instead of receiving pre-computed ``[B, L, V]`` logits, this function takes
    the last hidden states from both models and their lm_head projection
    functions. It processes the sequence in chunks of ``chunk_size`` tokens,
    projecting each chunk to vocab logits on-the-fly and immediately reducing
    to scalar KL / CE contributions. Peak logit memory drops from
    ``O(B * L * V)`` to ``O(B * chunk_size * V)``.

    ``z_loss`` (LossConfig semantics: ``coef * logsumexp(logits)**2`` on the
    raw student logits, averaged over valid tokens) is folded into the total
    and reported as the ``z_loss`` component when the coefficient is nonzero.

    When ``checkpoint_chunks`` is ``True`` (default) the per-chunk body is
    wrapped in ``jax.checkpoint`` so that during the backward pass each chunk's
    logits are *recomputed* from the hidden states rather than stored, keeping
    memory constant regardless of sequence length. Set it ``False`` to skip the
    recompute (faster backward) when every chunk's logits fit in memory at once.

    Distillation metrics follow:
    ``distill_xent_loss = E_t[-log p_s] * T^2``,
    ``teacher_entropy_loss = E_t[-log p_t] * T^2``,
    ``kl_loss = distill_xent_loss - teacher_entropy_loss``.

    Args:
        student_hidden: Student last-layer hidden states
            ``[B, L, hidden_dim]``.
        teacher_hidden: Teacher last-layer hidden states with the
            same shape (already stop-gradient'd by the caller).
        student_lm_head_fn: Callable projecting student hidden states
            to vocab logits.
        teacher_lm_head_fn: Callable projecting teacher hidden states
            to vocab logits.
        attention_mask: Optional ``[B, L]`` padding mask.
        loss_mask: Optional ``[B, L]`` task-specific token mask
            (takes precedence over ``attention_mask`` for masking).
        labels: Optional ``[B, L]`` integer labels for the supervised
            CE term.
        use_hard_labels: Whether to fold the supervised CE term into
            the total loss (gated additionally by ``labels`` being
            non-``None``).
        temperature: Softmax temperature.
        alpha: KL / CE mixing weight.
        chunk_size: Number of sequence positions per scan iteration.
        checkpoint_chunks: When ``True``, ``jax.checkpoint`` the
            per-chunk body so vocab-sized logits are recomputed in
            the backward pass.
        z_loss: Coefficient for the ``logsumexp(logits)**2`` regularizer.
        shift_tokens: When ``True`` (``LossConfig.shift_tokens`` default),
            drop the last hidden-state time step and the first label / mask
            position so position ``t`` is trained against token ``t + 1``,
            matching :func:`distillation_loss` and ``ForCausalLMLoss``. When
            ``False``, no shift is applied.

    Returns:
        ``(total_loss, metrics)`` where ``metrics`` is a dict with
        ``kl_loss``, ``distill_xent_loss``, ``teacher_entropy_loss``,
        and ``ce_loss``.
    """
    cached = teacher_topk_idx is not None
    if cakld_gamma is not None:
        if not 0.0 <= float(cakld_gamma) <= 1.0:
            raise ValueError("`cakld_gamma` must be within [0, 1] when set.")
        if beta is not None:
            raise ValueError("`cakld_gamma` is mutually exclusive with GJSD `beta`.")
        if loss_top_k > 0 or loss_add_tail:
            raise ValueError("`cakld_gamma` is not supported with `loss_top_k` / `loss_add_tail`.")
    if cached:
        if float(temperature) != 1.0:
            raise ValueError(f"Cached teacher top-k distillation requires `temperature == 1.0`, got {temperature}.")
        if beta is not None or cakld_gamma is not None or loss_top_k > 0 or loss_add_tail:
            raise ValueError(
                "Cached teacher top-k distillation does not support `beta`, `cakld_gamma`, `loss_top_k`, or `loss_add_tail`."
            )
        if teacher_topk_logp is None:
            raise ValueError("`teacher_topk_idx` was given without `teacher_topk_logp`.")
        if tuple(teacher_topk_idx.shape[:2]) != tuple(student_hidden.shape[:2]):
            raise ValueError(
                f"teacher_topk_idx leading shape {tuple(teacher_topk_idx.shape[:2])} != student hidden "
                f"{tuple(student_hidden.shape[:2])}."
            )
    elif teacher_hidden is None:
        raise ValueError("chunked_distillation_loss needs `teacher_hidden` or cached teacher top-k tensors.")
    has_tail = teacher_tail_logp is not None

    # Causal shift (LossConfig.shift_tokens default), applied before chunking so every downstream
    # term -- KL, hard-label CE, and the z-loss regularizer -- runs on the aligned window: position
    # t predicts token t+1, i.e. student/teacher hidden[:, :-1] against labels[:, 1:] and the
    # completion/attention mask[:, 1:]. Matches :func:`distillation_loss` and ForCausalLMLoss.
    if shift_tokens:
        student_hidden = student_hidden[:, :-1]
        if cached:
            teacher_topk_idx = teacher_topk_idx[:, :-1]
            teacher_topk_logp = teacher_topk_logp[:, :-1]
            if has_tail:
                teacher_tail_logp = teacher_tail_logp[:, :-1]
        else:
            teacher_hidden = teacher_hidden[:, :-1]
        if attention_mask is not None:
            attention_mask = attention_mask[:, 1:]
        if loss_mask is not None:
            loss_mask = loss_mask[:, 1:]
        if labels is not None:
            labels = labels[:, 1:]
        if metric_group_ids is not None:
            metric_group_ids = metric_group_ids[:, 1:]
    group_metrics = metric_group_ids is not None and num_metric_groups > 0

    B, L = student_hidden.shape[:2]
    # fp32 mask: per-token loss weights (loss-group weighting) must not round to the model dtype.
    mask, safe_labels, has_labels = _build_mask_and_labels(
        attention_mask=attention_mask,
        loss_mask=loss_mask,
        labels=labels,
        dtype=jnp.float32,
        seq_len=L,
        batch_size=B,
    )

    pad_len = (-L) % chunk_size
    if pad_len:
        student_hidden = jnp.pad(student_hidden, ((0, 0), (0, pad_len), (0, 0)))
        if cached:
            teacher_topk_idx = jnp.pad(teacher_topk_idx, ((0, 0), (0, pad_len), (0, 0)))
            teacher_topk_logp = jnp.pad(teacher_topk_logp, ((0, 0), (0, pad_len), (0, 0)))
            if has_tail:
                teacher_tail_logp = jnp.pad(teacher_tail_logp, ((0, 0), (0, pad_len)))
        else:
            teacher_hidden = jnp.pad(teacher_hidden, ((0, 0), (0, pad_len), (0, 0)))
        mask = jnp.pad(mask, ((0, 0), (0, pad_len)))
        safe_labels = jnp.pad(safe_labels, ((0, 0), (0, pad_len)))
        if group_metrics:
            metric_group_ids = jnp.pad(metric_group_ids, ((0, 0), (0, pad_len)), constant_values=-1)

    L_padded = L + pad_len

    _use_hard = use_hard_labels and has_labels and alpha < 1.0

    n_chunks = L_padded // chunk_size
    s_chunks = student_hidden.reshape(B, n_chunks, chunk_size, -1).transpose(1, 0, 2, 3)
    if cached:
        teacher_chunks: tuple[Array, ...] = (
            teacher_topk_idx.reshape(B, n_chunks, chunk_size, -1).transpose(1, 0, 2, 3),
            teacher_topk_logp.reshape(B, n_chunks, chunk_size, -1).transpose(1, 0, 2, 3),
        )
        if has_tail:
            teacher_chunks = (*teacher_chunks, teacher_tail_logp.reshape(B, n_chunks, chunk_size).transpose(1, 0, 2))
    else:
        teacher_chunks = (teacher_hidden.reshape(B, n_chunks, chunk_size, -1).transpose(1, 0, 2, 3),)
    m_chunks = mask.reshape(B, n_chunks, chunk_size).transpose(1, 0, 2)
    l_chunks = safe_labels.reshape(B, n_chunks, chunk_size).transpose(1, 0, 2)
    if group_metrics:
        teacher_chunks = (
            *teacher_chunks,
            metric_group_ids.astype(jnp.int32).reshape(B, n_chunks, chunk_size).transpose(1, 0, 2),
        )

    def _chunk_kl_ce(s_h, m, sl, *teacher_chunk):
        """Project one hidden-state chunk and reduce it to scalar loss terms."""
        group_onehot = None
        if group_metrics:
            *teacher_chunk, g_ids = teacher_chunk
            group_onehot = (g_ids[..., None] == jnp.arange(num_metric_groups, dtype=jnp.int32)).astype(jnp.float32)
        with jax.named_scope("easydel/trainer/distillation/chunked_loss/student_lm_head"):
            s_logits = checkpoint_name(student_lm_head_fn(s_h), "distill_student_lm_head_logits")
        mask_f32 = m.astype(jnp.float32)
        group_sums: tuple[Array, ...] = ()
        if cached:
            per_xent, per_entropy = _per_token_topk_xent_from_cache(
                s_logits,
                teacher_chunk[0],
                teacher_chunk[1],
                teacher_chunk[2] if has_tail else None,
                teacher_cache_add_tail,
            )
            per_kl = per_xent - per_entropy
            kl = jnp.sum(per_kl * mask_f32)
            teacher_entropy = jnp.sum(per_entropy * mask_f32)
            ms = jnp.sum(mask_f32)
            ce = jnp.zeros((), dtype=jnp.float32)
            if _use_hard:
                per_ce = optax.softmax_cross_entropy_with_integer_labels(s_logits.astype(jnp.float32), sl)
                ce = jnp.sum(per_ce * mask_f32)
            if group_metrics:
                group_sums = _group_sums(per_kl, mask_f32, group_onehot)
        else:
            with jax.named_scope("easydel/trainer/distillation/chunked_loss/teacher_lm_head"):
                t_logits = checkpoint_name(
                    jax.lax.stop_gradient(teacher_lm_head_fn(teacher_chunk[0])),
                    "distill_teacher_lm_head_logits",
                )
            if loss_top_k > 0:
                per_xent, per_entropy = _per_token_topk_xent(
                    teacher_logits=t_logits,
                    student_logits=s_logits,
                    temperature=temperature,
                    top_k=loss_top_k,
                    add_tail=loss_add_tail,
                    beta=beta,
                )
                per_kl = per_xent - per_entropy
                kl = jnp.sum(per_kl * mask_f32)
                teacher_entropy = jnp.sum(per_entropy * mask_f32)
                ms = jnp.sum(mask_f32)
                ce = jnp.zeros((), dtype=jnp.float32)
                if _use_hard:
                    per_ce = optax.softmax_cross_entropy_with_integer_labels(s_logits.astype(jnp.float32), sl)
                    ce = jnp.sum(per_ce * mask_f32)
                if group_metrics:
                    group_sums = _group_sums(per_kl, mask_f32, group_onehot)
            elif cakld_gamma is not None:
                _fwd_kl, _ = _per_token_kl_and_entropy(t_logits, s_logits, temperature)
                _rev_kl = _per_token_reverse_kl(t_logits, s_logits, temperature)
                _g = jnp.asarray(float(cakld_gamma), dtype=jnp.float32)
                per_kl = _g * _rev_kl + (jnp.float32(1.0) - _g) * _fwd_kl
                kl = jnp.sum(per_kl * mask_f32)
                teacher_entropy = jnp.zeros((), dtype=jnp.float32)
                ms = jnp.sum(mask_f32)
                ce = jnp.zeros((), dtype=jnp.float32)
                if _use_hard:
                    per_ce = optax.softmax_cross_entropy_with_integer_labels(s_logits.astype(jnp.float32), sl)
                    ce = jnp.sum(per_ce * mask_f32)
                if group_metrics:
                    group_sums = _group_sums(per_kl, mask_f32, group_onehot)
            elif beta is not None:
                if float(beta) <= 0.0:
                    per_kl, _ = _per_token_kl_and_entropy(t_logits, s_logits, temperature)
                elif float(beta) >= 1.0:
                    per_kl = _per_token_reverse_kl(t_logits, s_logits, temperature)
                else:
                    per_kl = _per_token_gjsd(t_logits, s_logits, temperature, float(beta))
                kl = jnp.sum(per_kl * mask_f32)
                teacher_entropy = jnp.zeros((), dtype=jnp.float32)
                ms = jnp.sum(mask_f32)
                ce = jnp.zeros((), dtype=jnp.float32)
                if _use_hard:
                    per_ce = optax.softmax_cross_entropy_with_integer_labels(s_logits.astype(jnp.float32), sl)
                    ce = jnp.sum(per_ce * mask_f32)
                if group_metrics:
                    group_sums = _group_sums(per_kl, mask_f32, group_onehot)
            else:
                kl, teacher_entropy, ce, ms, *group_sums = _compute_kl_and_ce(
                    student_logits=s_logits,
                    teacher_logits=t_logits,
                    mask=m,
                    safe_labels=sl,
                    use_hard_labels=_use_hard,
                    temperature=temperature,
                    group_onehot=group_onehot,
                )
                group_sums = tuple(group_sums)
        # z-loss on the raw (T=1) student logits: sum over valid tokens of
        # logsumexp^2, normalized once at the end alongside the KL terms.
        if z_loss:
            lse = jax.nn.logsumexp(s_logits.astype(jnp.float32), axis=-1)
            z_sq = jnp.sum(jnp.square(lse) * mask_f32)
        else:
            z_sq = jnp.zeros((), dtype=jnp.float32)
        return (kl, teacher_entropy, ce, ms, z_sq, *group_sums)

    if checkpoint_chunks:
        _chunk_kl_ce = jax.checkpoint(_chunk_kl_ce)

    def _scan_body(carry, xs):
        s_h, m, sl, *teacher_chunk = xs
        terms = _chunk_kl_ce(s_h, m, sl, *teacher_chunk)
        return tuple(c + t for c, t in zip(carry, terms, strict=True)), None

    # float32 carry: the running sums reach ~1e4-1e5 where bf16 ulp is 64-512 — accumulating
    # them in the model dtype is one of the things that used to floor / flip the KL metric.
    _zero = jnp.zeros((), dtype=jnp.float32)
    init_carry: tuple[Array, ...] = (_zero, _zero, _zero, _zero, _zero)
    if group_metrics:
        _gzero = jnp.zeros((num_metric_groups,), jnp.float32)
        init_carry = (*init_carry, _gzero, _gzero)
    sums, _ = jax.lax.scan(_scan_body, init_carry, (s_chunks, m_chunks, l_chunks, *teacher_chunks))
    kl_sum, teacher_entropy_sum, ce_sum, mask_sum, z_sq_sum = sums[:5]

    total_loss, components = _finalize_distillation_metrics(
        kl_sum=kl_sum,
        teacher_entropy_sum=teacher_entropy_sum,
        ce_sum=ce_sum,
        mask_sum=mask_sum,
        temperature=temperature,
        alpha=alpha,
        use_hard_labels=_use_hard,
    )
    if z_loss:
        z_value = (jnp.asarray(z_loss, jnp.float32) * z_sq_sum / jnp.maximum(mask_sum, 1.0)).astype(total_loss.dtype)
        total_loss = total_loss + z_value
        components = {**components, "z_loss": z_value}
    if group_metrics:
        components = {**components, **_group_ratio_components(sums[5], sums[6], mask_sum, temperature)}
    return total_loss, components


def _group_sums(per_token_kl: Array, mask_f32: Array, group_onehot: Array) -> tuple[Array, Array]:
    """Per-group masked sums of the token KL and of the mask (float32 ``[G]`` each)."""
    kl = per_token_kl.astype(jnp.float32) * mask_f32
    hi = jax.lax.Precision.HIGHEST
    return (
        jnp.einsum("...,...g->g", kl, group_onehot, precision=hi),
        jnp.einsum("...,...g->g", mask_f32, group_onehot, precision=hi),
    )


def _group_ratio_components(
    group_kl_sum: Array, group_mass_sum: Array, mask_sum: Array, temperature: float
) -> dict[str, Array]:
    """Per-group KL / mass sums divided by the call's loss normalizer (recombine under token-weighted GA)."""
    norm = jnp.maximum(jnp.asarray(mask_sum, jnp.float32), jnp.float32(1.0))
    temp_sq = jnp.float32(temperature * temperature)
    return {"group_kl_ratio": group_kl_sum * temp_sq / norm, "group_mass_ratio": group_mass_sum / norm}


def finalize_loss_group_metrics(metrics: LossMetrics, num_groups: int) -> LossMetrics:
    """Replace the ``[G]`` group ratios in ``other_metrics`` with scalar ``loss_group/<g>/kl`` means."""
    other = dict(metrics.other_metrics or {})
    kl_ratio = other.pop("group_kl_ratio", None)
    mass_ratio = other.pop("group_mass_ratio", None)
    if kl_ratio is None or mass_ratio is None or num_groups <= 0:
        return metrics
    for g in range(num_groups):
        mass = mass_ratio[g]
        other[f"loss_group/{g}/kl"] = jnp.where(mass > 0, kl_ratio[g] / jnp.where(mass > 0, mass, 1.0), 0.0)
    return metrics.replace(other_metrics=other)


def _resolve_indices(
    collection_length: int,
    indices: tuple[int, ...] | None,
    *,
    default_all: bool,
) -> tuple[int, ...]:
    """Resolve user-supplied (possibly negative) layer indices to positive ones.

    Args:
        collection_length: Total number of layers/attentions available.
        indices: Optional layer indices (negative values count from the
            end).  ``None`` falls back to either all layers or just the
            last layer based on ``default_all``.
        default_all: When ``True`` and ``indices`` is empty, return all
            layer indices; otherwise return only the last layer.

    Returns:
        A tuple of strictly positive indices in
        ``[0, collection_length)``.

    Raises:
        ValueError: If ``collection_length`` is zero.
        IndexError: If any resolved index is out of range.
    """
    if collection_length == 0:
        raise ValueError("Cannot select layers from an empty collection.")
    if not indices:
        if default_all:
            return tuple(range(collection_length))
        return (collection_length - 1,)
    resolved: list[int] = []
    for idx in indices:
        resolved_idx = idx if idx >= 0 else collection_length + idx
        if resolved_idx < 0 or resolved_idx >= collection_length:
            raise IndexError(f"Layer index {idx} is out of range for collection of length {collection_length}.")
        resolved.append(int(resolved_idx))
    return tuple(resolved)


def _masked_mse(values: jax.Array, targets: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Compute mean squared error optionally restricted to a mask.

    Args:
        values: Predicted tensor.
        targets: Reference tensor with the same shape as ``values``.
        mask: Optional broadcastable mask; positions where ``mask`` is
            zero are excluded from both numerator and denominator.

    Returns:
        A scalar MSE.

    Raises:
        ValueError: If ``values`` and ``targets`` have mismatched shapes.
    """
    if values.shape != targets.shape:
        raise ValueError(f"Mismatched tensor shapes for distillation: {values.shape} vs {targets.shape}.")
    diff = values.astype(jnp.float32) - targets.astype(jnp.float32)
    squared_error = jnp.square(diff)
    if mask is not None:
        mask = mask.astype(jnp.float32)
        while mask.ndim < diff.ndim:
            mask = mask[..., None]
        mask = jnp.broadcast_to(mask, diff.shape)
        squared_error = squared_error * mask
        denom = jnp.maximum(mask.sum(), 1.0)
    else:
        denom = jnp.maximum(jnp.asarray(diff.size, dtype=jnp.float32), 1.0)
    return jnp.sum(squared_error) / denom


def _build_attention_mask(attention_mask: jax.Array | None, *, dtype: jnp.dtype) -> jax.Array | None:
    """Expand a 2-D padding mask into a 4-D attention-matrix mask.

    Args:
        attention_mask: ``[batch, seq_len]`` 0/1 mask; ``None`` short-
            circuits to ``None``.
        dtype: Output dtype.

    Returns:
        A ``[batch, 1, seq_len, seq_len]`` mask suitable for masking
        attention probability matrices.
    """
    if attention_mask is None:
        return None
    mask = attention_mask.astype(dtype)
    return mask[:, None, :, None] * mask[:, None, None, :]


def _normalize_attention(tensor: jax.Array) -> jax.Array:
    """L1 row-normalise an attention tensor along the last axis in float32.

    Args:
        tensor: ``[..., q, k]`` attention scores.

    Returns:
        A tensor of the same shape/dtype whose last-axis L1 norms are 1,
        with a tiny float32 denominator floor for numerical stability.
    """
    tensor_f32 = tensor.astype(jnp.float32)
    denom = jnp.sum(jnp.abs(tensor_f32), axis=-1, keepdims=True)
    denom = jnp.maximum(denom, jnp.finfo(jnp.float32).tiny)
    return (tensor_f32 / denom).astype(tensor.dtype)


def _distillation_forward_outputs(
    model,
    batch: collections.abc.Mapping[str, jax.Array],
    *,
    use_chunked: bool,
    request_hidden_states: bool,
    request_attentions: bool,
) -> dict[str, tp.Any]:
    """Run the model forward and collect the outputs needed by the distillation loss.

    Args:
        model: Student or teacher model module.
        batch: Input batch.
        use_chunked: If ``True``, the LM head is *not* applied so the
            chunked path can stream logits later; the last hidden state
            is returned under ``hidden_for_kl``.
        request_hidden_states: Whether to also collect the per-layer
            hidden states.
        request_attentions: Whether to also collect the per-layer
            attention probabilities.

    Returns:
        A dict with at minimum ``logits`` (or ``hidden_for_kl`` in the
        chunked path) plus optional ``hidden_states`` and ``attentions``
        keys.

    Raises:
        TypeError: If the model does not return logits in the
            non-chunked path.
    """
    call_kwargs = dict(batch)
    call_kwargs.pop("labels", None)
    call_kwargs.pop("completion_mask", None)
    call_kwargs.pop("assistant_masks", None)
    for key in (
        "teacher_logits",
        "teacher_hidden_for_kl",
        "teacher_hidden_states",
        "teacher_attentions",
        "_teacher_logits",
        "_teacher_hidden_for_kl",
        "_teacher_hidden_states",
        "_teacher_attentions",
    ):
        call_kwargs.pop(key, None)
    if use_chunked:
        call_kwargs["apply_lm_head"] = False
    if request_hidden_states:
        call_kwargs["output_hidden_states"] = True
    if request_attentions:
        call_kwargs["output_attentions"] = True
    call_kwargs = filter_kwargs_for_callable(getattr(model, "forward", model), call_kwargs)
    call_kwargs = sanitize_model_call_kwargs(call_kwargs)
    outputs = model(**call_kwargs)

    result: dict[str, tp.Any] = {}
    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        result["aux_loss"] = aux_loss
    if use_chunked:
        result["hidden_for_kl"] = outputs.last_hidden_state
    else:
        logits = getattr(outputs, "logits", None)
        if logits is None:
            raise TypeError(f"{type(model).__name__} did not return logits for distillation.")
        result["logits"] = logits
    if request_hidden_states:
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is not None:
            result["hidden_states"] = tuple(hidden_states)
    if request_attentions:
        attentions = getattr(outputs, "attentions", None)
        if attentions is not None:
            result["attentions"] = tuple(attentions)
    return result


def distillation_step(
    student_state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    teacher_state: EasyDeLState,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    temperature: float = 4.0,
    alpha: float = 0.9,
    hidden_state_weight: float = 0.0,
    hidden_state_layers: tuple[int, ...] | None = None,
    hidden_state_loss: tp.Literal["mse"] = "mse",
    attention_weight: float = 0.0,
    attention_layers: tuple[int, ...] | None = None,
    attention_normalize: bool = False,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    logits_chunk_size: int | None = None,
    checkpoint_kl_loss: bool = True,
    beta: float | None = None,
    cakld_gamma: float | None = None,
    loss_top_k: int = 0,
    loss_add_tail: bool = False,
    mtp_distillation: bool = False,
    mtp_kd_weight: float = 0.3,
    mtp_draft_tokens: int = 1,
    teacher_matched_compilation: bool = True,
    teacher_from_cache: bool = False,
    teacher_cache_topk: int = 0,
    teacher_cache_add_tail: bool = True,
    num_loss_groups: int = 0,
    self_distill_bypass_loop_core: bool = False,
    *,
    accumulate_into: dict[str, tp.Any] | None = None,
    apply_accumulated: tuple[dict[str, tp.Any], LossMetrics] | None = None,
    return_gradients: bool = False,
    defer_dp_reduce: bool = False,
) -> (
    tuple[EasyDeLState, LossMetrics]
    | LossMetrics
    | tuple[dict[str, tp.Any], LossMetrics, jax.Array]
    | tuple[tp.Any, LossMetrics, jax.Array]
):
    """Perform a single knowledge-distillation training or evaluation step.

    Loss groups: when the batch carries ``loss_token_weights`` (fp32 ``[B, S]``, see
    :mod:`easydel.trainers.distillation_trainer.loss_groups`) they multiply the loss mask, and with
    ``num_loss_groups > 0`` plus ``loss_group_ids`` the chunked path reports ``loss_group/<g>/kl``.

    Execution-mode gradient accumulation (:mod:`easydel.trainers.execution_accumulation`): with
    ``accumulate_into`` the batch is one microbatch and the call returns ``(accumulator, metrics, weight)``;
    with ``apply_accumulated=(accumulator, metrics)`` it divides by the summed weight and applies the optimizer.
    Microbatches (scan and execution mode alike) are weighted by their supervised-token mass.

    With ``teacher_from_cache`` the teacher is never run: the batch carries ``teacher_topk_idx`` /
    ``teacher_topk_logp`` / ``teacher_tail_logp`` (joined host-side from an offline teacher cache),
    ``teacher_state`` may be ``None``, and the chunked KL is the cached top-k (+ tail) KL.

    Runs the teacher model on the batch (with gradients stopped), then
    computes the distillation loss between student and teacher outputs.
    Optionally includes hidden-state MSE and attention-matrix MSE losses
    for deeper distillation. When ``logits_chunk_size`` is set, uses a
    memory-efficient chunked strategy that avoids materialising the full
    ``[B, L, V]`` logit tensor.

    During training the function also computes student gradients via
    minibatch accumulation and updates the student state.

    Args:
        student_state: Current state of the student model.
        batch: Input batch mapping. Must contain at minimum ``input_ids``
            and ``attention_mask``. May also include ``labels`` and
            ``completion_mask``.
        teacher_state: Frozen state of the teacher model.
        loss_config: Optional loss configuration for gradient clipping etc.
        learning_rate_fn: Learning rate schedule function.
        partition_spec: Sharding specification for the batch tensors.
        gradient_accumulation_steps: Number of minibatch accumulation steps.
        is_training: If True, compute gradients and update the student.
            If False, only compute evaluation metrics.
        temperature: Temperature for softening probability distributions
            in the KL-divergence computation.
        alpha: Weight balancing distillation loss vs supervised CE loss.
            1.0 means pure distillation, 0.0 means pure supervised.
        hidden_state_weight: Coefficient for hidden-state MSE loss.
            Set to 0.0 to disable.
        hidden_state_layers: Which transformer layers to distill hidden
            states from. ``None`` defaults to the final layer.
        hidden_state_loss: Distance metric for hidden-state distillation.
            Currently only ``"mse"`` is supported.
        attention_weight: Coefficient for attention-matrix MSE loss.
            Set to 0.0 to disable.
        attention_layers: Which attention layers to distill. ``None``
            defaults to all layers.
        attention_normalize: Whether to L1-normalize attention matrices
            before computing the distillation loss.
        straight_through_emulator: Optional function for quantization-aware
            straight-through gradient estimation.
        logits_chunk_size: When set, compute the KL loss in chunks of this
            many tokens to save memory. ``None`` uses the standard full-logits path.
        checkpoint_kl_loss: When ``True`` (default) and the chunked path is active, wrap each
            chunk's KL/CE body in ``jax.checkpoint`` so its vocab-sized logits are recomputed in
            the backward pass instead of stored. Set ``False`` to skip the recompute.
        teacher_matched_compilation: When ``True`` (default), run the teacher
            forward as the primal of ``jax.vjp`` so XLA compiles it with the
            same structure as the student's differentiated forward. A plain
            no-grad teacher forward compiles to different bf16 fusions and
            reads a spurious KL floor (~0.5 nats at 60 layers / 131k tokens
            for identical weights, measured 2026-07-02). Set ``False`` to use
            the ``jax.checkpoint(nothing_saveable)`` no-grad teacher forward
            if the matched path regresses memory or step time.

    Returns:
        tuple[EasyDeLState, LossMetrics] | LossMetrics: When ``is_training``
            is True, returns the updated student state and loss metrics.
            When False, returns only the loss metrics.
    """
    if apply_accumulated is not None:
        accumulator, acc_metrics = apply_accumulated
        gradients, metrics = finalize_accumulation(accumulator, acc_metrics, student_state.graphstate)
        metrics = finalize_loss_group_metrics(metrics, num_loss_groups)
        student_state = update_state_respectfully(
            state=student_state,
            gradients=gradients,
            loss_config=loss_config,
            metrics=update_metrics(
                metrics=metrics,
                learning_rate_fn=learning_rate_fn,
                step=student_state.step,
                gradients=gradients,
            ),
        )
        return student_state, metrics

    _batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
        batch=batch,
        gradient_accumulation_steps=1 if accumulate_into is not None else gradient_accumulation_steps,
        batch_partition_spec=partition_spec,
    )
    batch = constrain_batch_sharding(batch, partition_spec, mesh=student_state.model.mesh)

    if is_training:
        from easydel.infra.sharding import strip_axis_from_spec
        from easydel.trainers.dp_sharding import can_use_dp_spmd_vmap, dp_spmd_step_gradients

        if can_use_dp_spmd_vmap(
            state=student_state,
            batch_size=_batch_size,
            minibatch_size=minibatch_size,
            partition_spec=partition_spec,
        ):
            slice_ps = strip_axis_from_spec(partition_spec, "dp")
            slice_ga_steps = 1 if accumulate_into is not None else gradient_accumulation_steps

            def _slice_distill_grad(s_st, t_st, b_slice):
                return distillation_step(
                    s_st,
                    b_slice,
                    t_st,
                    loss_config=loss_config,
                    learning_rate_fn=learning_rate_fn,
                    partition_spec=slice_ps,
                    gradient_accumulation_steps=slice_ga_steps,
                    is_training=True,
                    temperature=temperature,
                    alpha=alpha,
                    hidden_state_weight=hidden_state_weight,
                    hidden_state_layers=hidden_state_layers,
                    hidden_state_loss=hidden_state_loss,
                    attention_weight=attention_weight,
                    attention_layers=attention_layers,
                    attention_normalize=attention_normalize,
                    straight_through_emulator=straight_through_emulator,
                    logits_chunk_size=logits_chunk_size,
                    checkpoint_kl_loss=checkpoint_kl_loss,
                    beta=beta,
                    cakld_gamma=cakld_gamma,
                    loss_top_k=loss_top_k,
                    loss_add_tail=loss_add_tail,
                    mtp_distillation=mtp_distillation,
                    mtp_kd_weight=mtp_kd_weight,
                    mtp_draft_tokens=mtp_draft_tokens,
                    teacher_matched_compilation=teacher_matched_compilation,
                    teacher_from_cache=teacher_from_cache,
                    teacher_cache_topk=teacher_cache_topk,
                    teacher_cache_add_tail=teacher_cache_add_tail,
                    num_loss_groups=num_loss_groups,
                    self_distill_bypass_loop_core=self_distill_bypass_loop_core,
                    return_gradients=True,
                )

            dp_out = dp_spmd_step_gradients(
                student_state=student_state,
                batch=batch,
                batch_size=_batch_size,
                minibatch_size=minibatch_size,
                partition_spec=partition_spec,
                slice_grad_and_weight_fn=_slice_distill_grad,
                extra_state=None if (teacher_from_cache or self_distill_bypass_loop_core) else teacher_state,
                normalize_grads=(accumulate_into is None),
                defer_dp_reduce=defer_dp_reduce,
            )
            if dp_out is not None:
                dp_grads, dp_metrics, dp_weight = dp_out
                if defer_dp_reduce:
                    return dp_grads, dp_metrics, dp_weight
                if accumulate_into is not None:
                    new_acc = {
                        "grads": jax.tree_util.tree_map(jnp.add, accumulate_into["grads"], dp_grads),
                        "weight": accumulate_into["weight"] + dp_weight,
                        "count": accumulate_into["count"] + 1,
                    }
                    return new_acc, dp_metrics, dp_weight
                dp_metrics = finalize_loss_group_metrics(dp_metrics, num_loss_groups)
                if return_gradients:
                    return dp_grads, dp_metrics, dp_weight
                student_state = update_state_respectfully(
                    state=student_state,
                    gradients=dp_grads,
                    loss_config=loss_config,
                    metrics=update_metrics(
                        metrics=dp_metrics,
                        learning_rate_fn=learning_rate_fn,
                        step=student_state.step,
                        gradients=dp_grads,
                    ),
                )
                return student_state, dp_metrics

    if hidden_state_loss != "mse":
        raise ValueError(f"Unsupported hidden state loss '{hidden_state_loss}'. Only 'mse' is available.")

    request_hidden_states = hidden_state_weight != 0.0
    request_attentions = attention_weight != 0.0
    use_advanced_vocab_loss = beta is not None or cakld_gamma is not None or loss_top_k > 0 or loss_add_tail
    use_chunked = logits_chunk_size is not None and logits_chunk_size > 0
    if teacher_from_cache and (not use_chunked or use_advanced_vocab_loss):
        raise ValueError(
            "teacher_from_cache needs the chunked KL path (logits_chunk_size > 0, no beta/cakld/loss_top_k)."
        )

    _z_loss_coef = float(getattr(loss_config, "z_loss", 0.0) or 0.0) if loss_config is not None else 0.0
    _shift_tokens = bool(getattr(loss_config, "shift_tokens", True)) if loss_config is not None else True

    def teacher_forward(input_batch: collections.abc.Mapping[str, jax.Array]) -> dict[str, tp.Any]:
        """Run the teacher in stop-gradient mode for one minibatch.

        The teacher is intentionally called from inside ``loss_fn`` so
        the compiled distillation step receives ``teacher_state``
        directly, matching the main-branch path.

        Args:
            input_batch: Full input batch dictionary.

        Returns:
            A dict with teacher logits / hidden states / attentions
            ready to be consumed by the distillation loss.

        Raises:
            TypeError: If the teacher does not return logits in the
                non-chunked code path.
        """
        result: dict[str, tp.Any] = {}
        if use_chunked:
            teacher_hidden_for_kl = input_batch.get("_teacher_hidden_for_kl", input_batch.get("teacher_hidden_for_kl"))
            if teacher_hidden_for_kl is not None:
                result["hidden_for_kl"] = jax.lax.stop_gradient(teacher_hidden_for_kl)
        else:
            teacher_logits = input_batch.get("_teacher_logits", input_batch.get("teacher_logits"))
            if teacher_logits is not None:
                result["logits"] = jax.lax.stop_gradient(teacher_logits)

        if result:
            teacher_hiddens = input_batch.get("_teacher_hidden_states", input_batch.get("teacher_hidden_states"))
            if request_hidden_states and teacher_hiddens is not None:
                result["hidden_states"] = stop_gradient_tree(tuple(teacher_hiddens))
            teacher_attns = input_batch.get("_teacher_attentions", input_batch.get("teacher_attentions"))
            if request_attentions and teacher_attns is not None:
                result["attentions"] = stop_gradient_tree(tuple(teacher_attns))
            return result

        teacher_call_kwargs = dict(input_batch)
        teacher_call_kwargs.pop("labels", None)
        teacher_call_kwargs.pop("completion_mask", None)
        teacher_call_kwargs.pop("assistant_masks", None)
        for key in (
            "teacher_logits",
            "teacher_hidden_for_kl",
            "teacher_hidden_states",
            "teacher_attentions",
            "_teacher_logits",
            "_teacher_hidden_for_kl",
            "_teacher_hidden_states",
            "_teacher_attentions",
        ):
            teacher_call_kwargs.pop(key, None)
        if use_chunked:
            teacher_call_kwargs["apply_lm_head"] = False
        if request_hidden_states:
            teacher_call_kwargs["output_hidden_states"] = True
        if request_attentions:
            teacher_call_kwargs["output_attentions"] = True
        effective_teacher_state = student_state if self_distill_bypass_loop_core else teacher_state
        teacher_call_kwargs = filter_kwargs_for_callable(effective_teacher_state.model.__call__, teacher_call_kwargs)
        teacher_call_kwargs = sanitize_model_call_kwargs(teacher_call_kwargs)
        teacher_static_kwargs = {
            key: teacher_call_kwargs.pop(key)
            for key in list(teacher_call_kwargs)
            if not hasattr(teacher_call_kwargs[key], "shape")
        }

        def _collect(teacher_outputs) -> dict[str, tp.Any]:
            """Pick the teacher outputs the loss consumes (no detach here)."""
            result: dict[str, tp.Any] = {}
            if use_chunked:
                result["hidden_for_kl"] = teacher_outputs.last_hidden_state
            else:
                result["logits"] = teacher_outputs.logits
            if request_hidden_states:
                teacher_hidden = getattr(teacher_outputs, "hidden_states", None)
                if teacher_hidden is not None:
                    result["hidden_states"] = tuple(teacher_hidden)
            if request_attentions:
                teacher_attns = getattr(teacher_outputs, "attentions", None)
                if teacher_attns is not None:
                    result["attentions"] = tuple(teacher_attns)
            return result

        if teacher_matched_compilation:
            # Run the teacher forward as a VJP primal: XLA then compiles it
            # with the same fusion/residual structure as the student's
            # differentiated forward (custom-VJP kernels take their train
            # cores, matmul fusions match), so identical weights produce
            # bitwise-identical logits instead of a ~0.5-nat spurious KL
            # floor. The pullback is discarded, so the teacher backward and
            # unused residuals are dead code to the compiler.
            def _teacher_primal(t_graphstate):
                teacher_module = effective_teacher_state.merge(t_graphstate)
                with bypass_loop_core(True) if self_distill_bypass_loop_core else contextlib.nullcontext():
                    return _collect(teacher_module(**teacher_call_kwargs, **teacher_static_kwargs))

            primal, _unused_pullback = jax.vjp(
                _teacher_primal,
                stop_gradient_tree(effective_teacher_state.graphstate),
            )
            del _unused_pullback
            return stop_gradient_tree(primal)

        @functools.partial(
            jax.checkpoint,
            prevent_cse=True,
            policy=jax.checkpoint_policies.nothing_saveable,
        )
        def _teacher_fwd(kw, t_graphstate):
            """Run the frozen teacher forward pass and stop-gradient outputs."""
            teacher_module = effective_teacher_state.merge(t_graphstate)
            with bypass_loop_core(True) if self_distill_bypass_loop_core else contextlib.nullcontext():
                return stop_gradient_tree(_collect(teacher_module(**kw, **teacher_static_kwargs)))

        return _teacher_fwd(
            teacher_call_kwargs,
            stop_gradient_tree(effective_teacher_state.graphstate),
        )

    batch = dict(batch)

    def loss_fn(tree, minibatch):
        """Compute the distillation loss for one minibatch.

        Runs the student forward (with quantization-aware STE in
        training), runs the frozen teacher from ``teacher_state`` inside
        the same compiled distillation step, evaluates the KL/CE term,
        and adds the optional hidden-state and attention MSE terms.

        Args:
            tree: Student graphstate to differentiate against.
            minibatch: One minibatch slice.

        Returns:
            ``(loss, metrics)`` where ``metrics`` is a populated
            :class:`LossMetrics`.
        """
        minibatch = dict(minibatch)
        group_ids = minibatch.pop(LOSS_GROUP_IDS_KEY, None)
        token_weights = minibatch.pop(LOSS_TOKEN_WEIGHTS_KEY, None)
        if is_training and straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        module = student_state.merge(tree)
        teacher_outputs = {} if teacher_from_cache else teacher_forward(minibatch)
        call_kwargs = dict(minibatch)
        call_kwargs.pop("labels", None)
        call_kwargs.pop("completion_mask", None)
        call_kwargs.pop("assistant_masks", None)
        for key in (
            "teacher_logits",
            "teacher_hidden_for_kl",
            "teacher_hidden_states",
            "teacher_attentions",
            "_teacher_logits",
            "_teacher_hidden_for_kl",
            "_teacher_hidden_states",
            "_teacher_attentions",
        ):
            call_kwargs.pop(key, None)
        cached_teacher: dict[str, tp.Any] = {}
        for key in ("teacher_topk_idx", "teacher_topk_logp", "teacher_tail_logp"):
            value = call_kwargs.pop(key, None)
            if teacher_from_cache and value is not None:
                cached_teacher[key] = value
        if teacher_from_cache:
            if "teacher_topk_idx" not in cached_teacher or "teacher_topk_logp" not in cached_teacher:
                raise ValueError("teacher_from_cache is on but the batch carries no cached teacher top-k tensors.")
            k_cache = int(cached_teacher["teacher_topk_idx"].shape[-1])
            if teacher_cache_topk > k_cache:
                raise ValueError(f"teacher_cache_topk={teacher_cache_topk} exceeds the cached k={k_cache}.")
            if 0 < teacher_cache_topk < k_cache:
                # The stored tail belongs to the full k; drop it so it is re-derived from the kept ids.
                cached_teacher["teacher_topk_idx"] = cached_teacher["teacher_topk_idx"][..., :teacher_cache_topk]
                cached_teacher["teacher_topk_logp"] = cached_teacher["teacher_topk_logp"][..., :teacher_cache_topk]
                cached_teacher.pop("teacher_tail_logp", None)
        if use_chunked:
            teacher_hidden_for_kl = None if teacher_from_cache else teacher_outputs["hidden_for_kl"]
            call_kwargs["apply_lm_head"] = False
        else:
            teacher_logits = teacher_outputs["logits"]
        teacher_hiddens = teacher_outputs.get("hidden_states")
        teacher_attns = teacher_outputs.get("attentions")
        if request_hidden_states:
            call_kwargs["output_hidden_states"] = True
        if request_attentions:
            call_kwargs["output_attentions"] = True
        call_kwargs = filter_kwargs_for_callable(module.__call__, call_kwargs)
        call_kwargs = sanitize_model_call_kwargs(call_kwargs)
        student_outputs = module(**call_kwargs)
        labels = minibatch.get("labels", None)
        attention_mask = minibatch.get("attention_mask", None)
        completion_mask = _weighted_loss_mask(minibatch.get("completion_mask", None), attention_mask, token_weights)

        if use_chunked:
            if teacher_from_cache:
                teacher_lm_head_fn = None
            elif self_distill_bypass_loop_core:
                teacher_lm_head_fn = student_state.merge(stop_gradient_tree(student_state.graphstate)).make_lm_head_fn()
            else:
                teacher_lm_head_fn = teacher_state.model.make_lm_head_fn()
            total_loss, loss_components = chunked_distillation_loss(
                student_hidden=student_outputs.last_hidden_state,
                teacher_hidden=teacher_hidden_for_kl,
                student_lm_head_fn=module.make_lm_head_fn(),
                teacher_lm_head_fn=teacher_lm_head_fn,
                attention_mask=attention_mask,
                loss_mask=completion_mask,
                labels=labels,
                use_hard_labels=(labels is not None),
                temperature=temperature,
                alpha=alpha,
                chunk_size=int(logits_chunk_size),
                checkpoint_chunks=checkpoint_kl_loss,
                z_loss=_z_loss_coef,
                shift_tokens=_shift_tokens,
                teacher_topk_idx=cached_teacher.get("teacher_topk_idx"),
                teacher_topk_logp=cached_teacher.get("teacher_topk_logp"),
                teacher_tail_logp=cached_teacher.get("teacher_tail_logp"),
                teacher_cache_add_tail=teacher_cache_add_tail,
                metric_group_ids=group_ids if num_loss_groups > 0 else None,
                num_metric_groups=num_loss_groups if group_ids is not None else 0,
                beta=beta,
                cakld_gamma=cakld_gamma,
                loss_top_k=loss_top_k,
                loss_add_tail=loss_add_tail,
            )
        else:
            # If the vocabulary is tensor-parallel-sharded, route the KL/CE through the vocab-parallel
            # path so the full [B, S, V] logits are never all-reduced onto each device (the OOM cause for
            # large vocabularies). Pass the student's PartitionManager so distillation_loss can resolve the
            # [BATCH, LENGTH, VOCAB] / [BATCH, LENGTH] specs semantically and run the loss inside a
            # shard_map; it re-resolves the stage-local mesh from the in-context mesh. Gate on a real
            # (>1) TP axis -- on a non-TP mesh ``None`` keeps the simpler dense path.
            partition_manager = None
            stage_mesh = spx.get_current_stage_mesh(getattr(module, "mesh", None), raise_error=False)
            if stage_mesh is not None and "tp" in stage_mesh.axis_names and stage_mesh.shape["tp"] > 1:
                partition_manager = spx.PartitionManager(paxis=module.config.partition_axis)
            total_loss, loss_components = distillation_loss(
                student_logits=student_outputs.logits,
                teacher_logits=teacher_logits,
                attention_mask=attention_mask,
                loss_mask=completion_mask,
                labels=labels,
                use_hard_labels=(labels is not None),
                temperature=temperature,
                alpha=alpha,
                beta=beta,
                cakld_gamma=cakld_gamma,
                loss_top_k=loss_top_k,
                loss_add_tail=loss_add_tail,
                shift_tokens=_shift_tokens,
                partition_manager=partition_manager,
                metric_group_ids=group_ids if num_loss_groups > 0 else None,
                num_metric_groups=num_loss_groups if group_ids is not None else 0,
            )
        metrics_map: dict[str, jax.Array] = dict(loss_components)

        if _z_loss_coef and not use_chunked:
            # z-loss (coef * logsumexp(logits)^2, LossConfig.z_loss semantics)
            # on the raw student logits, averaged over the same valid tokens
            # the KL uses (loss_mask > attention_mask AND labels != -100). Apply
            # the same causal shift as the KL/CE so this regularizer scores the
            # same aligned prediction window (and stays parity with the chunked path).
            z_logits = student_outputs.logits
            z_attention_mask = attention_mask
            z_completion_mask = completion_mask
            z_labels = labels
            if _shift_tokens:
                z_logits = z_logits[:, :-1]
                if z_attention_mask is not None:
                    z_attention_mask = z_attention_mask[:, 1:]
                if z_completion_mask is not None:
                    z_completion_mask = z_completion_mask[:, 1:]
                if z_labels is not None:
                    z_labels = z_labels[:, 1:]
            if z_completion_mask is not None:
                z_mask = z_completion_mask.astype(jnp.float32)
            elif z_attention_mask is not None:
                z_mask = z_attention_mask.astype(jnp.float32)
            else:
                z_mask = jnp.ones(z_logits.shape[:2], dtype=jnp.float32)
            if z_labels is not None:
                z_mask = z_mask * (z_labels != -100).astype(jnp.float32)
            lse = jax.nn.logsumexp(z_logits.astype(jnp.float32), axis=-1)
            z_value = (
                jnp.asarray(_z_loss_coef, jnp.float32)
                * jnp.sum(jnp.square(lse) * z_mask)
                / jnp.maximum(jnp.sum(z_mask), 1.0)
            ).astype(total_loss.dtype)
            total_loss = total_loss + z_value
            metrics_map["z_loss"] = z_value

        # Include the student's auxiliary loss (Qwen3.5 self-supervised MTP CE folded in via
        # `mtp_loss_coef`, and/or MoE router losses) which the distillation loss otherwise drops.
        aux_loss = getattr(student_outputs, "aux_loss", None)
        if aux_loss is not None:
            aux_loss = aux_loss.astype(total_loss.dtype)
            total_loss = total_loss + aux_loss
            metrics_map["aux_loss"] = aux_loss

        # Soft MTP knowledge distillation: the teacher's next-token distribution at t+1
        # supervises the student's MTP head (predicting t+2). The model exposes the MTP
        # logits on the output (already computed for the aux loss), so no extra projection.
        if mtp_distillation and not use_chunked:
            compute_chain = getattr(module, "compute_mtp_chain", None)
            mtp_applied = False
            if mtp_draft_tokens > 1 and compute_chain is not None:
                # draft K tokens ahead: recursively apply the MTP head and distill
                # each step against the teacher's next-token dist at the matching offset.
                chain_logits = compute_chain(
                    student_outputs,
                    minibatch.get("input_ids"),
                    int(mtp_draft_tokens),
                    attention_mask=attention_mask,
                )
                if chain_logits is not None:
                    mtp_kd_value, mtp_per_step = mtp_chain_distillation_loss(
                        chain_logits=chain_logits,
                        teacher_logits=teacher_logits,
                        attention_mask=attention_mask,
                        loss_mask=completion_mask,
                        labels=labels,
                        temperature=temperature,
                        beta=beta,
                        cakld_gamma=cakld_gamma,
                        partition_manager=spx.PartitionManager(paxis=module.config.partition_axis),
                    )
                    mtp_kd_value = mtp_kd_value.astype(total_loss.dtype)
                    total_loss = total_loss + jnp.asarray(mtp_kd_weight, dtype=total_loss.dtype) * mtp_kd_value
                    metrics_map["mtp_kd_loss"] = mtp_kd_value
                    for _i, _ps in enumerate(mtp_per_step):
                        metrics_map[f"mtp_kd_step{_i + 1}"] = _ps.astype(total_loss.dtype)
                    mtp_applied = True
            else:
                student_mtp_logits = getattr(student_outputs, "mtp_logits", None)
                if student_mtp_logits is not None:
                    mtp_kd_value = mtp_distillation_loss(
                        student_mtp_logits=student_mtp_logits,
                        teacher_logits=teacher_logits,
                        attention_mask=attention_mask,
                        loss_mask=completion_mask,
                        labels=labels,
                        temperature=temperature,
                        beta=beta,
                        cakld_gamma=cakld_gamma,
                        partition_manager=spx.PartitionManager(paxis=module.config.partition_axis),
                    )
                    mtp_kd_value = mtp_kd_value.astype(total_loss.dtype)
                    total_loss = total_loss + jnp.asarray(mtp_kd_weight, dtype=total_loss.dtype) * mtp_kd_value
                    metrics_map["mtp_kd_loss"] = mtp_kd_value
                    mtp_applied = True
            if not mtp_applied and mtp_kd_weight > 0.0:
                logger.warning(
                    "`mtp_distillation=True` with `mtp_kd_weight=%s` produced no MTP logits on %s; "
                    "skipping soft MTP-KD term.",
                    mtp_kd_weight,
                    type(module).__name__,
                )

        if request_hidden_states:
            student_hidden = getattr(student_outputs, "hidden_states", None)
            if student_hidden is None or teacher_hiddens is None:
                raise ValueError(
                    "Hidden-state distillation requested but models did not return hidden states. "
                    "Please ensure `output_hidden_states` is supported."
                )
            student_indices = _resolve_indices(len(student_hidden), hidden_state_layers, default_all=False)
            teacher_indices = _resolve_indices(len(teacher_hiddens), hidden_state_layers, default_all=False)
            if len(student_indices) != len(teacher_indices):
                raise ValueError(
                    "Hidden-state layer selections for student and teacher have different lengths. "
                    "Please align the requested layers across both models."
                )
            hidden_losses = []
            for s_idx, t_idx in zip(student_indices, teacher_indices, strict=True):
                hidden_losses.append(_masked_mse(student_hidden[s_idx], teacher_hiddens[t_idx], attention_mask))
            hidden_loss_value = jnp.mean(jnp.stack(hidden_losses))
            hidden_loss_value = hidden_loss_value.astype(total_loss.dtype)
            total_loss = total_loss + jnp.asarray(hidden_state_weight, dtype=total_loss.dtype) * hidden_loss_value
            metrics_map["hidden_state_loss"] = hidden_loss_value

        if request_attentions:
            student_attentions = getattr(student_outputs, "attentions", None)
            if student_attentions is None or teacher_attns is None:
                raise ValueError(
                    "Attention distillation requested but models did not return attention probabilities. "
                    "Please ensure `output_attentions` is supported."
                )
            student_indices = _resolve_indices(len(student_attentions), attention_layers, default_all=True)
            teacher_indices = _resolve_indices(len(teacher_attns), attention_layers, default_all=True)
            if len(student_indices) != len(teacher_indices):
                raise ValueError(
                    "Attention layer selections for student and teacher have different lengths. "
                    "Please align the requested layers across both models."
                )
            attn_mask = _build_attention_mask(attention_mask, dtype=total_loss.dtype)
            attention_losses = []
            for s_idx, t_idx in zip(student_indices, teacher_indices, strict=True):
                s_attn = student_attentions[s_idx]
                t_attn = teacher_attns[t_idx]
                if attention_normalize:
                    s_attn = _normalize_attention(s_attn)
                    t_attn = _normalize_attention(t_attn)
                attention_losses.append(_masked_mse(s_attn, t_attn, attn_mask))
            attention_loss_value = jnp.mean(jnp.stack(attention_losses))
            attention_loss_value = attention_loss_value.astype(total_loss.dtype)
            total_loss = total_loss + jnp.asarray(attention_weight, dtype=total_loss.dtype) * attention_loss_value
            metrics_map["attention_loss"] = attention_loss_value

        metrics = LossMetrics(
            loss=total_loss,
            z_loss=metrics_map.get("z_loss"),
            other_metrics={key: jnp.asarray(value) for key, value in metrics_map.items()},
        )
        return total_loss, metrics

    def loss_token_mass(_tree, minibatch) -> jax.Array:
        """The loss normalizer of ``minibatch``: weighted supervised mass after the causal shift."""
        attention_mask = minibatch.get("attention_mask", None)
        mask = _weighted_loss_mask(
            minibatch.get("completion_mask", None), attention_mask, minibatch.get(LOSS_TOKEN_WEIGHTS_KEY, None)
        )
        if mask is None:
            mask = attention_mask
        ids = minibatch.get("input_ids", None)
        if ids is None:
            ids = minibatch.get("inputs_embeds", None)
        mask = jnp.ones(tuple(ids.shape[:2]), jnp.float32) if mask is None else mask.astype(jnp.float32)
        labels = minibatch.get("labels", None)
        if labels is not None:
            mask = mask * (labels != -100).astype(jnp.float32)
        if _shift_tokens:
            mask = mask[:, 1:]
        return jnp.sum(mask)

    if is_training:
        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        if accumulate_into is not None:
            return accumulate_microbatch(accumulate_into, student_state.graphstate, batch, grad_fn, loss_token_mass)
        gradients, metrics = minibatch_call(
            state=student_state,
            batch=batch,
            minibatch_size=minibatch_size,
            grad_fn=grad_fn,
            microbatch_weight_fn=loss_token_mass if gradient_accumulation_steps > 1 else None,
        )
        if return_gradients:
            from easydel.infra.sharding import active_dp_spmd_axis

            total_mass = jnp.asarray(loss_token_mass(student_state.graphstate, batch), jnp.float32).reshape(())
            gradients = jax.tree_util.tree_map(
                lambda g, p: jnp.where(total_mass > 0, g, jnp.zeros_like(g)).astype(p.dtype),
                gradients,
                student_state.graphstate,
            )
            if active_dp_spmd_axis() is None:
                metrics = finalize_loss_group_metrics(metrics, num_loss_groups)
            return gradients, metrics, total_mass
        metrics = finalize_loss_group_metrics(metrics, num_loss_groups)
        student_state = update_state_respectfully(
            state=student_state,
            gradients=gradients,
            loss_config=loss_config,
            metrics=update_metrics(
                metrics=metrics,
                learning_rate_fn=learning_rate_fn,
                step=student_state.step,
                gradients=gradients,
            ),
        )
        return student_state, metrics
    else:
        _, metrics = loss_fn(tree=student_state.graphstate, minibatch=batch)
        return finalize_loss_group_metrics(metrics, num_loss_groups)


def _weighted_loss_mask(
    completion_mask: Array | None, attention_mask: Array | None, token_weights: Array | None
) -> Array | None:
    """``completion_mask`` (else ``attention_mask``) times the fp32 loss-group token weights, when given."""
    if token_weights is None:
        return completion_mask
    base = completion_mask if completion_mask is not None else attention_mask
    weights = token_weights.astype(jnp.float32)
    return weights if base is None else base.astype(jnp.float32) * weights


def _prepare_distillation_scheduled_batch(call) -> dict[str, tp.Any]:
    """Return the scheduled batch unchanged.

    Distillation follows the main trainer design: ``teacher_state`` is passed
    into the compiled step and the frozen teacher forward is executed inside
    that step. Preparing teacher logits here would compile/run an extra
    auxiliary JAX program before the student step and changes the contract.

    Args:
        call: The :class:`ScheduledStepCall` describing the current
            step.

    Returns:
        A copy of ``call.batch``.
    """
    return dict(call.batch)


def _distillation_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    """Build a cache key for the distillation scheduled-loss compilation.

    Args:
        call: The current :class:`ScheduledStepCall`.

    Returns:
        A tuple covering all distillation knobs that influence
        compilation (temperature, alpha, hidden-state / attention
        weights and layer indices, logits chunk size, partition spec,
        plus the teacher state and quantizer identities).
    """
    return scheduled_loss_cache_key(
        call,
        value_fields=(
            "partition_spec",
            "loss_config",
            "temperature",
            "alpha",
            "hidden_state_weight",
            "hidden_state_layers",
            "hidden_state_loss",
            "attention_weight",
            "attention_layers",
            "attention_normalize",
            "logits_chunk_size",
            "checkpoint_kl_loss",
            "beta",
            "cakld_gamma",
            "loss_top_k",
            "loss_add_tail",
        ),
        object_fields=("straight_through_emulator", "teacher_state"),
    )


def _make_distillation_microbatch_weight(call):
    """Build the per-microbatch token-weight callable for scheduled MPMD."""
    _loss_config = call.get("loss_config")
    shift_tokens = bool(getattr(_loss_config, "shift_tokens", True)) if _loss_config is not None else True

    def _weight(_tree, minibatch):
        attention_mask = minibatch.get("attention_mask", None)
        mask = _weighted_loss_mask(
            minibatch.get("completion_mask", None), attention_mask, minibatch.get(LOSS_TOKEN_WEIGHTS_KEY, None)
        )
        if mask is None:
            mask = attention_mask
        ids = minibatch.get("input_ids", None)
        if ids is None:
            ids = minibatch.get("inputs_embeds", None)
        mask = jnp.ones(tuple(ids.shape[:2]), jnp.float32) if mask is None else mask.astype(jnp.float32)
        labels = minibatch.get("labels", None)
        if labels is not None:
            mask = mask * (labels != -100).astype(jnp.float32)
        if shift_tokens:
            mask = mask[:, 1:]
        return jnp.sum(mask)

    return _weight


def _make_distillation_scheduled_loss(call):
    """Build a SpectraX-scheduled distillation scalar-loss closure for ``call``.

    Args:
        call: The :class:`ScheduledStepCall` carrying the trainer's
            current configuration.

    Returns:
        A closure ``loss_fn(tree, batch) -> scalar`` ready to feed to
        :func:`spx.sxvalue_and_grad`.

    Raises:
        ValueError: If an unsupported hidden-state loss is configured.
    """
    partition_spec = call.get("partition_spec")
    temperature = call.get("temperature", 4.0)
    alpha = call.get("alpha", 0.9)
    hidden_state_weight = call.get("hidden_state_weight", 0.0)
    hidden_state_layers = call.get("hidden_state_layers")
    hidden_state_loss = call.get("hidden_state_loss", "mse")
    attention_weight = call.get("attention_weight", 0.0)
    attention_layers = call.get("attention_layers")
    attention_normalize = call.get("attention_normalize", False)
    logits_chunk_size = call.get("logits_chunk_size")
    checkpoint_kl_loss = bool(call.get("checkpoint_kl_loss", True))
    beta = call.get("beta")
    cakld_gamma = call.get("cakld_gamma")
    loss_top_k = int(call.get("loss_top_k", 0) or 0)
    loss_add_tail = bool(call.get("loss_add_tail", False))
    use_chunked = logits_chunk_size is not None and logits_chunk_size > 0
    request_hidden_states = hidden_state_weight != 0.0
    request_attentions = attention_weight != 0.0
    teacher_state = call.get("teacher_state")
    _loss_config = call.get("loss_config")
    shift_tokens = bool(getattr(_loss_config, "shift_tokens", True)) if _loss_config is not None else True
    z_loss_coef = float(getattr(_loss_config, "z_loss", 0.0) or 0.0) if _loss_config is not None else 0.0

    if hidden_state_loss != "mse":
        raise ValueError(f"Unsupported hidden state loss '{hidden_state_loss}'. Only 'mse' is available.")
    bind_module = make_scheduled_module_binder(call, binder_fn=bind_scheduled_module)
    schedule = call.schedule

    def scheduled_loss(tree: spx.State, batch: dict[str, tp.Any]):
        """Compute the scalar distillation loss inside the SpectraX scheduled VJP.

        Combines the KL/CE term, the optional hidden-state MSE term,
        and the optional attention MSE term using the captured weights.

        Args:
            tree: Student graphstate to differentiate against.
            batch: Minibatch dict with precomputed teacher outputs.

        Returns:
            The combined scalar distillation loss.

        Raises:
            ValueError: If hidden-state / attention distillation is
                requested but the relevant outputs are missing.
            RuntimeError: If the chunked path is requested without a
                teacher state.
        """
        with jax.named_scope("easydel/trainer/distillation/scheduled_loss/bind_module"):
            module = bind_module(tree)
            call_batch = _constrain_distillation_input_batch(batch, partition_spec, mesh=module.mesh)
        with jax.named_scope("easydel/trainer/distillation/scheduled_loss/student_forward"):
            student_outputs = _distillation_forward_outputs(
                module,
                call_batch,
                use_chunked=use_chunked,
                request_hidden_states=request_hidden_states,
                request_attentions=request_attentions,
            )
        labels = call_batch.get("labels", None)
        attention_mask = call_batch.get("attention_mask", None)
        completion_mask = call_batch.get("completion_mask", None)

        with jax.named_scope("easydel/trainer/distillation/scheduled_loss/teacher_forward"):
            if teacher_state is None:
                raise RuntimeError("Distillation scheduled MPMD training requires teacher_state.")
            teacher_module = teacher_state.merge(jax.lax.stop_gradient(teacher_state.graphstate))
            sync_module_schedule_config(teacher_module, schedule)
            teacher_outputs = stop_gradient_tree(
                _distillation_forward_outputs(
                    teacher_module,
                    call_batch,
                    use_chunked=use_chunked,
                    request_hidden_states=request_hidden_states,
                    request_attentions=request_attentions,
                )
            )
            teacher_lm_head_module = teacher_module

        with jax.named_scope("easydel/trainer/distillation/scheduled_loss/distillation_loss"):
            if use_chunked:
                if teacher_lm_head_module is None:
                    raise RuntimeError("Chunked distillation scheduled MPMD training requires teacher_state.")
                total_loss, _loss_components = chunked_distillation_loss(
                    student_hidden=student_outputs["hidden_for_kl"],
                    teacher_hidden=teacher_outputs["hidden_for_kl"],
                    student_lm_head_fn=module.make_lm_head_fn(),
                    teacher_lm_head_fn=teacher_lm_head_module.make_lm_head_fn(),
                    attention_mask=attention_mask,
                    loss_mask=completion_mask,
                    labels=labels,
                    use_hard_labels=(labels is not None),
                    temperature=temperature,
                    alpha=alpha,
                    chunk_size=int(logits_chunk_size),
                    checkpoint_chunks=checkpoint_kl_loss,
                    z_loss=z_loss_coef,
                    shift_tokens=shift_tokens,
                    beta=beta,
                    cakld_gamma=cakld_gamma,
                    loss_top_k=loss_top_k,
                    loss_add_tail=loss_add_tail,
                )
            else:
                partition_manager = None
                stage_mesh = spx.get_current_stage_mesh(getattr(module, "mesh", None), raise_error=False)
                if stage_mesh is not None and "tp" in stage_mesh.axis_names and stage_mesh.shape["tp"] > 1:
                    partition_manager = spx.PartitionManager(paxis=module.config.partition_axis)
                total_loss, _loss_components = distillation_loss(
                    student_logits=student_outputs["logits"],
                    teacher_logits=teacher_outputs["logits"],
                    attention_mask=attention_mask,
                    loss_mask=completion_mask,
                    labels=labels,
                    use_hard_labels=(labels is not None),
                    temperature=temperature,
                    alpha=alpha,
                    beta=beta,
                    cakld_gamma=cakld_gamma,
                    loss_top_k=loss_top_k,
                    loss_add_tail=loss_add_tail,
                    shift_tokens=shift_tokens,
                    partition_manager=partition_manager,
                )

        if z_loss_coef and not use_chunked:
            z_logits = student_outputs["logits"]
            z_attention_mask = attention_mask
            z_completion_mask = completion_mask
            z_labels = labels
            if shift_tokens:
                z_logits = z_logits[:, :-1]
                if z_attention_mask is not None:
                    z_attention_mask = z_attention_mask[:, 1:]
                if z_completion_mask is not None:
                    z_completion_mask = z_completion_mask[:, 1:]
                if z_labels is not None:
                    z_labels = z_labels[:, 1:]
            if z_completion_mask is not None:
                z_mask = z_completion_mask.astype(jnp.float32)
            elif z_attention_mask is not None:
                z_mask = z_attention_mask.astype(jnp.float32)
            else:
                z_mask = jnp.ones(z_logits.shape[:2], dtype=jnp.float32)
            if z_labels is not None:
                z_mask = z_mask * (z_labels != -100).astype(jnp.float32)
            lse = jax.nn.logsumexp(z_logits.astype(jnp.float32), axis=-1)
            total_loss = total_loss + (
                jnp.asarray(z_loss_coef, jnp.float32)
                * jnp.sum(jnp.square(lse) * z_mask)
                / jnp.maximum(jnp.sum(z_mask), 1.0)
            ).astype(total_loss.dtype)

        aux_loss = student_outputs.get("aux_loss")
        if aux_loss is not None:
            total_loss = total_loss + aux_loss.astype(total_loss.dtype)

        if request_hidden_states:
            with jax.named_scope("easydel/trainer/distillation/scheduled_loss/hidden_state_loss"):
                student_hidden = student_outputs.get("hidden_states")
                teacher_hiddens = teacher_outputs.get("hidden_states")
                if student_hidden is None or teacher_hiddens is None:
                    raise ValueError(
                        "Hidden-state distillation requested but models did not return hidden states. "
                        "Please ensure `output_hidden_states` is supported."
                    )
                student_indices = _resolve_indices(len(student_hidden), hidden_state_layers, default_all=False)
                teacher_indices = _resolve_indices(len(teacher_hiddens), hidden_state_layers, default_all=False)
                hidden_losses = []
                for s_idx, t_idx in zip(student_indices, teacher_indices, strict=True):
                    hidden_losses.append(
                        _masked_mse(student_hidden[s_idx], jax.lax.stop_gradient(teacher_hiddens[t_idx]), attention_mask)
                    )
                hidden_loss_value = jnp.mean(jnp.stack(hidden_losses)).astype(total_loss.dtype)
                total_loss = total_loss + jnp.asarray(hidden_state_weight, dtype=total_loss.dtype) * hidden_loss_value

        if request_attentions:
            with jax.named_scope("easydel/trainer/distillation/scheduled_loss/attention_loss"):
                student_attentions = student_outputs.get("attentions")
                teacher_attns = teacher_outputs.get("attentions")
                if student_attentions is None or teacher_attns is None:
                    raise ValueError(
                        "Attention distillation requested but models did not return attention probabilities. "
                        "Please ensure `output_attentions` is supported."
                    )
                student_indices = _resolve_indices(len(student_attentions), attention_layers, default_all=True)
                teacher_indices = _resolve_indices(len(teacher_attns), attention_layers, default_all=True)
                attn_mask = _build_attention_mask(attention_mask, dtype=total_loss.dtype)
                attention_losses = []
                for s_idx, t_idx in zip(student_indices, teacher_indices, strict=True):
                    s_attn = student_attentions[s_idx]
                    t_attn = jax.lax.stop_gradient(teacher_attns[t_idx])
                    if attention_normalize:
                        s_attn = _normalize_attention(s_attn)
                        t_attn = _normalize_attention(t_attn)
                    attention_losses.append(_masked_mse(s_attn, t_attn, attn_mask))
                attention_loss_value = jnp.mean(jnp.stack(attention_losses)).astype(total_loss.dtype)
                total_loss = total_loss + jnp.asarray(attention_weight, dtype=total_loss.dtype) * attention_loss_value

        return total_loss

    return scheduled_loss


register_scheduled_loss_adapter(
    step_fn=distillation_step,
    adapter=ScheduledLossAdapter(
        name="distillation",
        make_loss=_make_distillation_scheduled_loss,
        make_cache_key=_distillation_scheduled_loss_cache_key,
        prepare_batch=_prepare_distillation_scheduled_batch,
        make_microbatch_weight=_make_distillation_microbatch_weight,
    ),
)
