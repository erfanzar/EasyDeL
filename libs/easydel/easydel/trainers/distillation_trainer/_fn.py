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

"""Internal loss and step functions for offline knowledge distillation."""

import collections.abc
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

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .. import _distillation_base as _db
from .._distillation_base import (
    compute_auxiliary_distillation_losses,
    compute_distillation_token_mass,
    compute_z_loss,
    per_token_divergence_and_entropy,
    prepare_distillation_call_kwargs,
    resolve_vp_specs,
    run_frozen_teacher_forward,
    run_kl_with_cakld,
    validate_divergence_selectors,
    vocab_parallel_partition_manager,
)
from ..training_utils import (
    ScheduledLossAdapter,
    accumulate_microbatch,
    bind_scheduled_module,
    constrain_batch_sharding,
    finalize_accumulation,
    make_assertions_and_get_sizes,
    make_scheduled_module_binder,
    minibatch_call,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
    stop_gradient_tree,
    sync_module_schedule_config,
    update_metrics,
    update_state_respectfully,
)
from .loss_groups import LOSS_GROUP_IDS_KEY, LOSS_TOKEN_WEIGHTS_KEY

logger = get_logger(__name__)

_build_attention_mask = _db.build_attention_mask
_build_mask_and_labels = _db.build_mask_and_labels
_distillation_forward_outputs = _db.distillation_forward_outputs
_masked_mse = _db.masked_mse
_normalize_attention = _db.normalize_attention
_pad_leading = _db.pad_leading
_per_token_gjsd = _db.per_token_gjsd
_per_token_kl_and_entropy = _db.per_token_kl_and_entropy
_per_token_reverse_kl = _db.per_token_reverse_kl
_per_token_topk_xent = _db.per_token_topk_xent
_per_token_topk_xent_from_cache = _db.per_token_topk_xent_from_cache
_resolve_indices = _db.resolve_layer_indices
_resolve_vocab_parallel_mesh = _db.resolve_vocab_parallel_mesh
_vp_leading_pads = _db.vp_leading_pads
_weighted_loss_mask = _db.weighted_loss_mask


def _constrain_distillation_input_batch(
    batch: collections.abc.Mapping[str, tp.Any], partition_spec: PartitionSpec | None, *, mesh: tp.Any
) -> dict[str, tp.Any]:
    return tp.cast(dict[str, tp.Any], dict(constrain_batch_sharding(batch, partition_spec, mesh=mesh, ignore_mpmd=True)))


def _group_sums(per_token_kl: Array, mask_f32: Array, group_onehot: Array) -> tuple[Array, Array]:
    kl, hi = per_token_kl.astype(jnp.float32) * mask_f32, jax.lax.Precision.HIGHEST
    return jnp.einsum("...,...g->g", kl, group_onehot, precision=hi), jnp.einsum(
        "...,...g->g", mask_f32, group_onehot, precision=hi
    )


def _group_ratio_components(
    group_kl_sum: Array, group_mass_sum: Array, mask_sum: Array, temperature: float
) -> dict[str, Array]:
    norm = jnp.maximum(jnp.asarray(mask_sum, jnp.float32), jnp.float32(1.0))
    return {
        "group_kl_ratio": group_kl_sum * jnp.float32(temperature * temperature) / norm,
        "group_mass_ratio": group_mass_sum / norm,
    }


def finalize_loss_group_metrics(metrics: LossMetrics, num_groups: int) -> LossMetrics:
    """Replace ``[G]`` group ratios in ``other_metrics`` with scalar ``loss_group/<g>/kl`` means."""
    other = dict(metrics.other_metrics or {})
    kl_ratio, mass_ratio = other.pop("group_kl_ratio", None), other.pop("group_mass_ratio", None)
    if kl_ratio is None or mass_ratio is None or num_groups <= 0:
        return metrics
    for g in range(num_groups):
        mass = mass_ratio[g]
        other[f"loss_group/{g}/kl"] = jnp.where(mass > 0, kl_ratio[g] / jnp.where(mass > 0, mass, 1.0), 0.0)
    return metrics.replace(other_metrics=other)


def _compute_kl_and_ce(
    student_logits: Array,
    teacher_logits: Array,
    mask: Array,
    safe_labels: Array,
    use_hard_labels: bool,
    temperature: float,
    group_onehot: Array | None = None,
) -> tuple[Array, ...]:
    """Reduce per-token forward KL, teacher entropy, and optional CE over one chunk."""
    per_kl, per_t_ent = _per_token_kl_and_entropy(teacher_logits, student_logits, temperature)
    mask_f32 = mask.astype(jnp.float32)
    kl_sum, ent_sum, mask_sum = jnp.sum(per_kl * mask_f32), jnp.sum(per_t_ent * mask_f32), jnp.sum(mask_f32)
    ce_sum = (
        jnp.sum(
            optax.softmax_cross_entropy_with_integer_labels(student_logits.astype(jnp.float32), safe_labels) * mask_f32
        )
        if use_hard_labels
        else jnp.zeros((), dtype=jnp.float32)
    )
    if group_onehot is not None:
        return kl_sum, ent_sum, ce_sum, mask_sum, *_group_sums(per_kl, mask_f32, group_onehot)
    return kl_sum, ent_sum, ce_sum, mask_sum


def _finalize_distillation_metrics(
    kl_sum: Array,
    teacher_entropy_sum: Array,
    ce_sum: Array,
    mask_sum: Array,
    temperature: float,
    alpha: float,
    use_hard_labels: bool,
) -> tuple[Array, dict[str, Array]]:
    """Normalize accumulated distillation/CE sums into final loss and metrics."""
    alpha_s, temp_sq = jnp.float32(alpha), jnp.float32(temperature * temperature)
    norm = jnp.maximum(mask_sum.astype(jnp.float32), jnp.float32(1.0))
    kl_loss = (kl_sum.astype(jnp.float32) / norm) * temp_sq
    t_ent_loss = (teacher_entropy_sum.astype(jnp.float32) / norm) * temp_sq
    total_loss = alpha_s * kl_loss
    ce_loss = ce_sum.astype(jnp.float32) / norm if use_hard_labels else jnp.zeros((), dtype=jnp.float32)
    if use_hard_labels:
        total_loss = total_loss + (jnp.float32(1.0) - alpha_s) * ce_loss
    return total_loss, {
        "kl_loss": kl_loss,
        "distill_xent_loss": kl_loss + t_ent_loss,
        "teacher_entropy_loss": t_ent_loss,
        "ce_loss": ce_loss,
    }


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
    """Compute knowledge distillation loss between student and teacher logits."""
    dtype = jnp.float32
    teacher_logits = jax.lax.stop_gradient(teacher_logits)
    alpha_s, temp_sq = jnp.array(alpha, dtype=dtype), jnp.array(temperature * temperature, dtype=dtype)

    if shift_tokens:
        student_logits, teacher_logits = student_logits[:, :-1], teacher_logits[:, :-1]
        labels = None if labels is None else labels[:, 1:]
        attention_mask = None if attention_mask is None else attention_mask[:, 1:]
        loss_mask = None if loss_mask is None else loss_mask[:, 1:]
        metric_group_ids = None if metric_group_ids is None else metric_group_ids[:, 1:]

    mask = (
        loss_mask.astype(dtype)
        if loss_mask is not None
        else (attention_mask.astype(dtype) if attention_mask is not None else None)
    )
    if labels is not None:
        valid_lbl = (labels != -100).astype(dtype)
        mask = valid_lbl if mask is None else mask * valid_lbl
    validate_divergence_selectors(beta=beta, cakld_gamma=cakld_gamma, loss_top_k=loss_top_k, loss_add_tail=loss_add_tail)
    vp_mesh, vp_logit_spec, vp_token_spec = resolve_vp_specs(partition_manager)

    if loss_top_k > 0:
        per_xent, per_t_ent = _per_token_topk_xent(
            teacher_logits, student_logits, temperature, loss_top_k, loss_add_tail, beta
        )
        per_div = per_xent - per_t_ent
        if mask is not None:
            m_f32 = mask.astype(dtype)
            norm = jnp.maximum(jnp.sum(m_f32), jnp.float32(1.0))
            distill_xent_loss = jnp.sum(per_xent * m_f32) / norm * temp_sq
            teacher_entropy_loss = jnp.sum(per_t_ent * m_f32) / norm * temp_sq
            kl_loss = jnp.sum(per_div * m_f32) / norm * temp_sq
        else:
            distill_xent_loss, teacher_entropy_loss, kl_loss = (
                jnp.mean(per_xent) * temp_sq,
                jnp.mean(per_t_ent) * temp_sq,
                jnp.mean(per_div) * temp_sq,
            )
    else:
        kl_loss, distill_xent_loss, teacher_entropy_loss = run_kl_with_cakld(
            student_logits,
            teacher_logits,
            mask,
            temperature=temperature,
            beta=beta,
            cakld_gamma=cakld_gamma,
            want_entropy=(beta is None),
            vp_mesh=vp_mesh,
            vp_logit_spec=vp_logit_spec,
            vp_token_spec=vp_token_spec,
        )

    total_loss, ce_loss = alpha_s * kl_loss, jnp.array(0.0, dtype=dtype)
    if use_hard_labels and labels is not None and alpha < 1.0:
        safe_labels = jnp.where(labels == -100, 0, labels).astype(jnp.int32)
        kernel_w = None if mask is None else (mask != 0).astype(dtype)
        if vp_mesh is not None:
            pads = _vp_leading_pads(student_logits.shape[:-1], vp_token_spec, vp_mesh)
            ce_s = _pad_leading(student_logits, pads) if any(pads) else student_logits
            ce_l = _pad_leading(safe_labels, pads, fill=-100) if any(pads) else safe_labels
            ce_w = _pad_leading(kernel_w, pads, fill=0.0) if (any(pads) and mask is not None) else kernel_w
            per_ce = _fused_ce(
                ce_s,
                ce_l,
                ce_w,
                reduction="none",
                ignore_index=-100,
                platform="xla",
                mesh=vp_mesh,
                in_specs=(vp_logit_spec, vp_token_spec, vp_token_spec),
                out_specs=vp_token_spec,
            ).loss.astype(dtype)
            if any(pads):
                per_ce = per_ce[tuple(slice(0, d) for d in student_logits.shape[:-1])]
        else:
            per_ce = _fused_ce(
                student_logits, safe_labels, kernel_w, reduction="none", ignore_index=-100, platform="xla"
            ).loss.astype(dtype)
        ce_loss = (
            jnp.sum(per_ce * mask) / jnp.maximum(jnp.sum(mask), jnp.float32(1.0))
            if mask is not None
            else jnp.mean(per_ce)
        )
        total_loss = total_loss + (jnp.float32(1.0) - alpha_s) * ce_loss

    group_ratio_metrics: dict[str, Array] = {}
    if metric_group_ids is not None and num_metric_groups > 0:
        group_oh = (
            metric_group_ids.astype(jnp.int32)[..., None] == jnp.arange(num_metric_groups, dtype=jnp.int32)
        ).astype(dtype)
        m_f32 = mask.astype(dtype) if mask is not None else jnp.ones(student_logits.shape[:2], dtype=dtype)
        per_kl_g = jax.lax.stop_gradient(
            per_div
            if loss_top_k > 0
            else per_token_divergence_and_entropy(
                teacher_logits, student_logits, temperature=temperature, beta=beta, cakld_gamma=cakld_gamma
            )[0]
        )
        g_kl, g_mass = _group_sums(per_kl_g, m_f32, group_oh)
        group_ratio_metrics = _group_ratio_components(g_kl, g_mass, jnp.sum(m_f32), temperature)

    return total_loss, {
        "kl_loss": jnp.asarray(kl_loss, dtype=dtype),
        "distill_xent_loss": jnp.asarray(distill_xent_loss, dtype=dtype),
        "teacher_entropy_loss": jnp.asarray(teacher_entropy_loss, dtype=dtype),
        "ce_loss": jnp.asarray(ce_loss, dtype=dtype),
        **group_ratio_metrics,
    }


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
    """Multi-step soft KD for a recursively-applied MTP head (FastMTP-style)."""
    n_steps, b, s, _ = chain_logits.shape
    base = loss_mask if loss_mask is not None else attention_mask
    base = jnp.ones((b, s), dtype=jnp.float32) if base is None else base.astype(jnp.float32)
    if labels is not None:
        base = base * (labels != -100).astype(jnp.float32)
    validate_divergence_selectors(beta=beta, cakld_gamma=cakld_gamma)
    vp_mesh, vp_logit_spec, vp_token_spec = resolve_vp_specs(partition_manager)

    per_step: list[Array] = []
    total = jnp.zeros((), jnp.float32)
    for j in range(int(n_steps)):
        k = j + 1
        tail = jnp.broadcast_to(teacher_logits[:, -1:], (b, k, teacher_logits.shape[-1]))
        teacher_target = jnp.concatenate([teacher_logits[:, k:], tail], axis=1)[:, :s]
        mask = jnp.concatenate([base[:, k + 1 :], jnp.zeros((b, k + 1), dtype=jnp.float32)], axis=1)[:, :s]
        step_loss, _, _ = run_kl_with_cakld(
            chain_logits[j],
            teacher_target,
            mask,
            temperature=temperature,
            beta=beta,
            cakld_gamma=cakld_gamma,
            vp_mesh=vp_mesh,
            vp_logit_spec=vp_logit_spec,
            vp_token_spec=vp_token_spec,
        )
        per_step.append(step_loss)
        total = total + step_loss
    return total / jnp.asarray(n_steps, jnp.float32), per_step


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
    """Single-step soft KD for a Multi-Token-Prediction head (``k = 1``)."""
    return mtp_chain_distillation_loss(
        student_mtp_logits[None, ...],
        teacher_logits,
        attention_mask,
        loss_mask,
        labels,
        temperature,
        beta,
        cakld_gamma,
        partition_manager,
    )[0]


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
    """Memory-efficient sequence-chunked distillation loss from hidden states or cached top-k."""
    cached = teacher_topk_idx is not None
    validate_divergence_selectors(beta=beta, cakld_gamma=cakld_gamma, loss_top_k=loss_top_k, loss_add_tail=loss_add_tail)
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
                f"teacher_topk_idx leading shape {tuple(teacher_topk_idx.shape[:2])} != student hidden {tuple(student_hidden.shape[:2])}."
            )
    elif teacher_hidden is None:
        raise ValueError("chunked_distillation_loss needs `teacher_hidden` or cached teacher top-k tensors.")
    has_tail = teacher_tail_logp is not None

    if shift_tokens:
        student_hidden = student_hidden[:, :-1]
        if cached:
            teacher_topk_idx, teacher_topk_logp = teacher_topk_idx[:, :-1], teacher_topk_logp[:, :-1]
            teacher_tail_logp = teacher_tail_logp[:, :-1] if has_tail else None
        else:
            teacher_hidden = teacher_hidden[:, :-1]
        attention_mask = None if attention_mask is None else attention_mask[:, 1:]
        loss_mask = None if loss_mask is None else loss_mask[:, 1:]
        labels = None if labels is None else labels[:, 1:]
        metric_group_ids = None if metric_group_ids is None else metric_group_ids[:, 1:]
    group_metrics = metric_group_ids is not None and num_metric_groups > 0

    B, L = student_hidden.shape[:2]
    mask, safe_labels, has_labels = _build_mask_and_labels(attention_mask, loss_mask, labels, jnp.float32, L, B)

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
        mask, safe_labels = jnp.pad(mask, ((0, 0), (0, pad_len))), jnp.pad(safe_labels, ((0, 0), (0, pad_len)))
        if group_metrics:
            metric_group_ids = jnp.pad(metric_group_ids, ((0, 0), (0, pad_len)), constant_values=-1)

    use_hard, n_chunks = use_hard_labels and has_labels and alpha < 1.0, (L + pad_len) // chunk_size

    def _chunk_axis(arr: Array) -> Array:
        return jnp.moveaxis(arr.reshape(B, n_chunks, chunk_size, *arr.shape[2:]), 1, 0)

    s_chunks, m_chunks, l_chunks = _chunk_axis(student_hidden), _chunk_axis(mask), _chunk_axis(safe_labels)
    teacher_chunks: tuple[Array, ...] = (
        (
            _chunk_axis(teacher_topk_idx),
            _chunk_axis(teacher_topk_logp),
            *([_chunk_axis(teacher_tail_logp)] if has_tail else []),
        )
        if cached
        else (_chunk_axis(teacher_hidden),)
    )
    if group_metrics:
        teacher_chunks = (*teacher_chunks, _chunk_axis(metric_group_ids.astype(jnp.int32)))

    def _chunk_kl_ce(s_h, m, sl, *teacher_chunk):
        group_onehot = None
        if group_metrics:
            *teacher_chunk, g_ids = teacher_chunk
            group_onehot = (g_ids[..., None] == jnp.arange(num_metric_groups, dtype=jnp.int32)).astype(jnp.float32)
        with jax.named_scope("easydel/trainer/distillation/chunked_loss/student_lm_head"):
            s_logits = checkpoint_name(student_lm_head_fn(s_h), "distill_student_lm_head_logits")
        mask_f32 = m.astype(jnp.float32)
        if cached:
            per_xent, per_entropy = _per_token_topk_xent_from_cache(
                s_logits,
                teacher_chunk[0],
                teacher_chunk[1],
                teacher_chunk[2] if has_tail else None,
                teacher_cache_add_tail,
            )
            per_kl = per_xent - per_entropy
        else:
            with jax.named_scope("easydel/trainer/distillation/chunked_loss/teacher_lm_head"):
                t_logits = checkpoint_name(
                    jax.lax.stop_gradient(teacher_lm_head_fn(teacher_chunk[0])), "distill_teacher_lm_head_logits"
                )
            per_kl, per_entropy = per_token_divergence_and_entropy(
                t_logits,
                s_logits,
                temperature=temperature,
                beta=beta,
                cakld_gamma=cakld_gamma,
                loss_top_k=loss_top_k,
                loss_add_tail=loss_add_tail,
            )
        zero = jnp.zeros((), dtype=jnp.float32)
        return (
            jnp.sum(per_kl * mask_f32),
            jnp.sum(per_entropy * mask_f32) if per_entropy is not None else zero,
            jnp.sum(optax.softmax_cross_entropy_with_integer_labels(s_logits.astype(jnp.float32), sl) * mask_f32)
            if use_hard
            else zero,
            jnp.sum(mask_f32),
            jnp.sum(jnp.square(jax.nn.logsumexp(s_logits.astype(jnp.float32), axis=-1)) * mask_f32) if z_loss else zero,
            *(_group_sums(per_kl, mask_f32, group_onehot) if group_metrics else ()),
        )

    if checkpoint_chunks:
        _chunk_kl_ce = jax.checkpoint(_chunk_kl_ce)

    zero = jnp.zeros((), dtype=jnp.float32)
    init_carry: tuple[Array, ...] = (zero, zero, zero, zero, zero) + (
        (jnp.zeros((num_metric_groups,), jnp.float32), jnp.zeros((num_metric_groups,), jnp.float32))
        if group_metrics
        else ()
    )
    sums, _ = jax.lax.scan(
        lambda carry, xs: (tuple(c + t for c, t in zip(carry, _chunk_kl_ce(*xs), strict=True)), None),
        init_carry,
        (s_chunks, m_chunks, l_chunks, *teacher_chunks),
    )
    kl_sum, t_ent_sum, ce_sum, mask_sum, z_sq_sum = sums[:5]
    total_loss, components = _finalize_distillation_metrics(
        kl_sum, t_ent_sum, ce_sum, mask_sum, temperature, alpha, use_hard
    )
    if z_loss:
        z_value = (jnp.asarray(z_loss, jnp.float32) * z_sq_sum / jnp.maximum(mask_sum, 1.0)).astype(total_loss.dtype)
        total_loss = total_loss + z_value
        components = {**components, "z_loss": z_value}
    if group_metrics:
        components = {**components, **_group_ratio_components(sums[5], sums[6], mask_sum, temperature)}
    return total_loss, components


def _evaluate_distillation_terms(
    *,
    module: tp.Any,
    student_logits: Array | None,
    student_hidden: Array | None,
    student_hidden_states: tp.Any,
    student_attentions: tp.Any,
    student_aux_loss: Array | None,
    teacher_outputs: dict[str, tp.Any],
    teacher_lm_head_fn: tp.Callable[[Array], Array] | None,
    attention_mask: Array | None,
    completion_mask: Array | None,
    labels: Array | None,
    use_chunked: bool,
    logits_chunk_size: int | None,
    checkpoint_kl_loss: bool,
    temperature: float,
    alpha: float,
    beta: float | None,
    cakld_gamma: float | None,
    loss_top_k: int,
    loss_add_tail: bool,
    z_loss_coef: float,
    shift_tokens: bool,
    hidden_state_weight: float,
    hidden_state_layers: tuple[int, ...] | None,
    attention_weight: float,
    attention_layers: tuple[int, ...] | None,
    attention_normalize: bool,
    cached_teacher: dict[str, tp.Any] | None = None,
    teacher_from_cache: bool = False,
    teacher_cache_add_tail: bool = True,
    group_ids: Array | None = None,
    num_loss_groups: int = 0,
    stop_grad_teacher_aux: bool = False,
) -> tuple[Array, dict[str, jax.Array]]:
    """Evaluate KL/CE + z-loss + MoE aux + hidden-state/attention MSE terms (shared by SPMD & MPMD)."""
    cached_t = cached_teacher or {}
    if use_chunked:
        total_loss, components = chunked_distillation_loss(
            student_hidden=student_hidden,
            teacher_hidden=None if teacher_from_cache else teacher_outputs["hidden_for_kl"],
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
            z_loss=z_loss_coef,
            shift_tokens=shift_tokens,
            teacher_topk_idx=cached_t.get("teacher_topk_idx"),
            teacher_topk_logp=cached_t.get("teacher_topk_logp"),
            teacher_tail_logp=cached_t.get("teacher_tail_logp"),
            teacher_cache_add_tail=teacher_cache_add_tail,
            metric_group_ids=group_ids if num_loss_groups > 0 else None,
            num_metric_groups=num_loss_groups if group_ids is not None else 0,
            beta=beta,
            cakld_gamma=cakld_gamma,
            loss_top_k=loss_top_k,
            loss_add_tail=loss_add_tail,
        )
    else:
        total_loss, components = distillation_loss(
            student_logits=student_logits,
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
            partition_manager=vocab_parallel_partition_manager(module),
            metric_group_ids=group_ids if num_loss_groups > 0 else None,
            num_metric_groups=num_loss_groups if group_ids is not None else 0,
        )
    metrics_map: dict[str, jax.Array] = dict(components)
    if z_loss_coef and not use_chunked:
        z_val = compute_z_loss(
            student_logits,
            mask=completion_mask,
            attention_mask=attention_mask,
            labels=labels,
            z_loss_coef=z_loss_coef,
            shift_tokens=shift_tokens,
            dtype=total_loss.dtype,
        )
        total_loss = total_loss + z_val
        metrics_map["z_loss"] = z_val
    if student_aux_loss is not None:
        aux_cast = student_aux_loss.astype(total_loss.dtype)
        total_loss = total_loss + aux_cast
        metrics_map["aux_loss"] = aux_cast
    if hidden_state_weight != 0.0 or attention_weight != 0.0:
        aux_kd, aux_metrics = compute_auxiliary_distillation_losses(
            student_hidden_states=student_hidden_states,
            teacher_hidden_states=teacher_outputs.get("hidden_states"),
            student_attentions=student_attentions,
            teacher_attentions=teacher_outputs.get("attentions"),
            attention_mask=attention_mask,
            hidden_state_weight=hidden_state_weight,
            hidden_state_layers=hidden_state_layers,
            attention_weight=attention_weight,
            attention_layers=attention_layers,
            attention_normalize=attention_normalize,
            dtype=total_loss.dtype,
            stop_grad_teacher=stop_grad_teacher_aux,
        )
        total_loss = total_loss + aux_kd
        metrics_map.update(aux_metrics)
    return total_loss, metrics_map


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
    """Perform a single offline knowledge-distillation training or evaluation step."""
    if apply_accumulated is not None:
        gradients, metrics = finalize_accumulation(apply_accumulated[0], apply_accumulated[1], student_state.graphstate)
        metrics = finalize_loss_group_metrics(metrics, num_loss_groups)
        student_state = update_state_respectfully(
            state=student_state,
            gradients=gradients,
            loss_config=loss_config,
            metrics=update_metrics(
                metrics=metrics, learning_rate_fn=learning_rate_fn, step=student_state.step, gradients=gradients
            ),
        )
        return student_state, metrics

    _batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
        batch=batch,
        gradient_accumulation_steps=1 if not is_training or accumulate_into is not None else gradient_accumulation_steps,
        batch_partition_spec=partition_spec,
    )
    batch = constrain_batch_sharding(batch, partition_spec, mesh=student_state.model.mesh)

    if is_training:
        from easydel.infra.sharding import strip_axis_from_spec
        from easydel.trainers.dp_sharding import can_use_dp_spmd_vmap, dp_spmd_step_gradients

        if can_use_dp_spmd_vmap(
            state=student_state, batch_size=_batch_size, minibatch_size=minibatch_size, partition_spec=partition_spec
        ):
            slice_ps = strip_axis_from_spec(partition_spec, "dp")
            slice_ga = 1 if accumulate_into is not None else gradient_accumulation_steps
            dp_out = dp_spmd_step_gradients(
                student_state=student_state,
                batch=batch,
                batch_size=_batch_size,
                minibatch_size=minibatch_size,
                partition_spec=partition_spec,
                slice_grad_and_weight_fn=lambda s_st, t_st, b_sl: distillation_step(
                    s_st,
                    b_sl,
                    t_st,
                    loss_config=loss_config,
                    learning_rate_fn=learning_rate_fn,
                    partition_spec=slice_ps,
                    gradient_accumulation_steps=slice_ga,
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
                ),
                extra_state=None if (teacher_from_cache or self_distill_bypass_loop_core) else teacher_state,
                normalize_grads=(accumulate_into is None),
                defer_dp_reduce=defer_dp_reduce,
            )
            if dp_out is not None:
                dp_grads, dp_metrics, dp_weight = dp_out
                if defer_dp_reduce:
                    return dp_grads, dp_metrics, dp_weight
                if accumulate_into is not None:
                    return (
                        {
                            "grads": jax.tree_util.tree_map(jnp.add, accumulate_into["grads"], dp_grads),
                            "weight": accumulate_into["weight"] + dp_weight,
                            "count": accumulate_into["count"] + 1,
                        },
                        dp_metrics,
                        dp_weight,
                    )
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

    req_hs, req_attn = hidden_state_weight != 0.0, attention_weight != 0.0
    use_adv = beta is not None or cakld_gamma is not None or loss_top_k > 0 or loss_add_tail
    use_chunked = logits_chunk_size is not None and logits_chunk_size > 0
    if teacher_from_cache and (not use_chunked or use_adv):
        raise ValueError(
            "teacher_from_cache needs the chunked KL path (logits_chunk_size > 0, no beta/cakld/loss_top_k)."
        )

    z_loss_coef = float(getattr(loss_config, "z_loss", 0.0) or 0.0) if loss_config is not None else 0.0
    shift_tokens = bool(getattr(loss_config, "shift_tokens", True)) if loss_config is not None else True
    batch = dict(batch)

    def loss_fn(tree, minibatch):
        minibatch = dict(minibatch)
        group_ids = minibatch.pop(LOSS_GROUP_IDS_KEY, None)
        token_weights = minibatch.pop(LOSS_TOKEN_WEIGHTS_KEY, None)
        if is_training and straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        module = student_state.merge(tree)

        teacher_outputs: dict[str, tp.Any] = (
            {}
            if teacher_from_cache
            else run_frozen_teacher_forward(
                student_state if self_distill_bypass_loop_core else teacher_state,
                minibatch,
                use_chunked=use_chunked,
                request_hidden_states=req_hs,
                request_attentions=req_attn,
                teacher_matched_compilation=teacher_matched_compilation,
                bypass_loop=self_distill_bypass_loop_core,
                use_dunder_call=True,
            )
        )
        cached_teacher: dict[str, tp.Any] = {}
        if teacher_from_cache:
            for key in ("teacher_topk_idx", "teacher_topk_logp", "teacher_tail_logp"):
                if (val := minibatch.get(key)) is not None:
                    cached_teacher[key] = val
            if "teacher_topk_idx" not in cached_teacher or "teacher_topk_logp" not in cached_teacher:
                raise ValueError("teacher_from_cache is on but the batch carries no cached teacher top-k tensors.")
            k_cache = int(cached_teacher["teacher_topk_idx"].shape[-1])
            if teacher_cache_topk > k_cache:
                raise ValueError(f"teacher_cache_topk={teacher_cache_topk} exceeds the cached k={k_cache}.")
            if 0 < teacher_cache_topk < k_cache:
                cached_teacher["teacher_topk_idx"] = cached_teacher["teacher_topk_idx"][..., :teacher_cache_topk]
                cached_teacher["teacher_topk_logp"] = cached_teacher["teacher_topk_logp"][..., :teacher_cache_topk]
                cached_teacher.pop("teacher_tail_logp", None)

        student_outputs = module(
            **prepare_distillation_call_kwargs(
                module,
                minibatch,
                apply_lm_head=(False if use_chunked else None),
                output_hidden_states=req_hs,
                output_attentions=req_attn,
                extra_drop_keys=("teacher_topk_idx", "teacher_topk_logp", "teacher_tail_logp"),
                use_dunder_call=True,
            )
        )
        labels, attention_mask = minibatch.get("labels"), minibatch.get("attention_mask")
        completion_mask = _weighted_loss_mask(minibatch.get("completion_mask"), attention_mask, token_weights)
        teacher_lm_head_fn = (
            None
            if (not use_chunked or teacher_from_cache)
            else (
                student_state.merge(stop_gradient_tree(student_state.graphstate)).make_lm_head_fn()
                if self_distill_bypass_loop_core
                else teacher_state.model.make_lm_head_fn()
            )
        )
        total_loss, metrics_map = _evaluate_distillation_terms(
            module=module,
            student_logits=None if use_chunked else student_outputs.logits,
            student_hidden=student_outputs.last_hidden_state if use_chunked else None,
            student_hidden_states=getattr(student_outputs, "hidden_states", None),
            student_attentions=getattr(student_outputs, "attentions", None),
            student_aux_loss=getattr(student_outputs, "aux_loss", None),
            teacher_outputs=teacher_outputs,
            teacher_lm_head_fn=teacher_lm_head_fn,
            attention_mask=attention_mask,
            completion_mask=completion_mask,
            labels=labels,
            use_chunked=use_chunked,
            logits_chunk_size=logits_chunk_size,
            checkpoint_kl_loss=checkpoint_kl_loss,
            temperature=temperature,
            alpha=alpha,
            beta=beta,
            cakld_gamma=cakld_gamma,
            loss_top_k=loss_top_k,
            loss_add_tail=loss_add_tail,
            z_loss_coef=z_loss_coef,
            shift_tokens=shift_tokens,
            hidden_state_weight=hidden_state_weight,
            hidden_state_layers=hidden_state_layers,
            attention_weight=attention_weight,
            attention_layers=attention_layers,
            attention_normalize=attention_normalize,
            cached_teacher=cached_teacher,
            teacher_from_cache=teacher_from_cache,
            teacher_cache_add_tail=teacher_cache_add_tail,
            group_ids=group_ids,
            num_loss_groups=num_loss_groups,
        )

        if mtp_distillation and not use_chunked:
            compute_chain = getattr(module, "compute_mtp_chain", None)
            mtp_applied, mtp_pm = False, spx.PartitionManager(paxis=module.config.partition_axis)
            if mtp_draft_tokens > 1 and compute_chain is not None:
                if (
                    chain_logits := compute_chain(
                        student_outputs, minibatch.get("input_ids"), int(mtp_draft_tokens), attention_mask=attention_mask
                    )
                ) is not None:
                    mtp_kd, mtp_per_step = mtp_chain_distillation_loss(
                        chain_logits,
                        teacher_outputs["logits"],
                        attention_mask,
                        completion_mask,
                        labels,
                        temperature=temperature,
                        beta=beta,
                        cakld_gamma=cakld_gamma,
                        partition_manager=mtp_pm,
                    )
                    mtp_kd = mtp_kd.astype(total_loss.dtype)
                    total_loss = total_loss + jnp.asarray(mtp_kd_weight, dtype=total_loss.dtype) * mtp_kd
                    metrics_map["mtp_kd_loss"] = mtp_kd
                    for idx_step, ps in enumerate(mtp_per_step):
                        metrics_map[f"mtp_kd_step{idx_step + 1}"] = ps.astype(total_loss.dtype)
                    mtp_applied = True
            elif (student_mtp := getattr(student_outputs, "mtp_logits", None)) is not None:
                mtp_kd = mtp_distillation_loss(
                    student_mtp,
                    teacher_outputs["logits"],
                    attention_mask,
                    completion_mask,
                    labels,
                    temperature=temperature,
                    beta=beta,
                    cakld_gamma=cakld_gamma,
                    partition_manager=mtp_pm,
                ).astype(total_loss.dtype)
                total_loss = total_loss + jnp.asarray(mtp_kd_weight, dtype=total_loss.dtype) * mtp_kd
                metrics_map["mtp_kd_loss"] = mtp_kd
                mtp_applied = True
            if not mtp_applied and mtp_kd_weight > 0.0:
                logger.warning(
                    "`mtp_distillation=True` with `mtp_kd_weight=%s` produced no MTP logits on %s; skipping.",
                    mtp_kd_weight,
                    type(module).__name__,
                )

        return total_loss, LossMetrics(
            loss=total_loss,
            z_loss=metrics_map.get("z_loss"),
            other_metrics={k: jnp.asarray(v) for k, v in metrics_map.items()},
        )

    def loss_token_mass(_tree, minibatch) -> jax.Array:
        return compute_distillation_token_mass(
            minibatch, shift_tokens=shift_tokens, token_weights_key=LOSS_TOKEN_WEIGHTS_KEY
        )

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
                metrics=metrics, learning_rate_fn=learning_rate_fn, step=student_state.step, gradients=gradients
            ),
        )
        return student_state, metrics

    _, metrics = loss_fn(tree=student_state.graphstate, minibatch=batch)
    return finalize_loss_group_metrics(metrics, num_loss_groups)


def _prepare_distillation_scheduled_batch(call) -> dict[str, tp.Any]:
    return dict(call.batch)


def _distillation_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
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
            "teacher_from_cache",
            "teacher_cache_topk",
            "teacher_cache_add_tail",
            "num_loss_groups",
            "self_distill_bypass_loop_core",
        ),
        object_fields=("straight_through_emulator", "teacher_state"),
    )


def _make_distillation_microbatch_weight(call):
    loss_config = call.get("loss_config")
    shift_tokens = bool(getattr(loss_config, "shift_tokens", True)) if loss_config is not None else True
    return lambda _tree, mb: compute_distillation_token_mass(
        mb, shift_tokens=shift_tokens, token_weights_key=LOSS_TOKEN_WEIGHTS_KEY
    )


def _make_distillation_scheduled_loss(call):
    """Build a zero-leak SpectraX-scheduled distillation scalar-loss closure."""
    if call.get("hidden_state_loss", "mse") != "mse":
        raise ValueError(f"Unsupported hidden state loss '{call.get('hidden_state_loss')}'. Only 'mse' is available.")
    partition_spec = call.get("partition_spec")
    logits_chunk_size = call.get("logits_chunk_size")
    use_chunked = logits_chunk_size is not None and logits_chunk_size > 0
    hidden_state_weight, attention_weight = call.get("hidden_state_weight", 0.0), call.get("attention_weight", 0.0)
    req_hs, req_attn = hidden_state_weight != 0.0, attention_weight != 0.0
    teacher_state, loss_config = call.get("teacher_state"), call.get("loss_config")
    teacher_from_cache = bool(call.get("teacher_from_cache", False))
    teacher_cache_topk = int(call.get("teacher_cache_topk", 0) or 0)
    teacher_cache_add_tail = bool(call.get("teacher_cache_add_tail", True))
    num_loss_groups = int(call.get("num_loss_groups", 0) or 0)
    self_distill_bypass_loop_core = bool(call.get("self_distill_bypass_loop_core", False))
    beta = call.get("beta")
    cakld_gamma = call.get("cakld_gamma")
    loss_top_k = int(call.get("loss_top_k", 0) or 0)
    loss_add_tail = bool(call.get("loss_add_tail", False))
    use_adv = beta is not None or cakld_gamma is not None or loss_top_k > 0 or loss_add_tail
    if teacher_from_cache and (not use_chunked or use_adv):
        raise ValueError(
            "teacher_from_cache needs the chunked KL path (logits_chunk_size > 0, no beta/cakld/loss_top_k)."
        )
    eval_kw = dict(
        use_chunked=use_chunked,
        logits_chunk_size=logits_chunk_size,
        checkpoint_kl_loss=bool(call.get("checkpoint_kl_loss", True)),
        temperature=call.get("temperature", 4.0),
        alpha=call.get("alpha", 0.9),
        beta=beta,
        cakld_gamma=cakld_gamma,
        loss_top_k=loss_top_k,
        loss_add_tail=loss_add_tail,
        z_loss_coef=float(getattr(loss_config, "z_loss", 0.0) or 0.0) if loss_config is not None else 0.0,
        shift_tokens=bool(getattr(loss_config, "shift_tokens", True)) if loss_config is not None else True,
        hidden_state_weight=hidden_state_weight,
        hidden_state_layers=call.get("hidden_state_layers"),
        attention_weight=attention_weight,
        attention_layers=call.get("attention_layers"),
        attention_normalize=call.get("attention_normalize", False),
        teacher_from_cache=teacher_from_cache,
        teacher_cache_add_tail=teacher_cache_add_tail,
        num_loss_groups=num_loss_groups,
        stop_grad_teacher_aux=True,
    )
    bind_module = make_scheduled_module_binder(call, binder_fn=bind_scheduled_module)
    schedule = call.schedule

    def scheduled_loss(tree: spx.State, batch: dict[str, tp.Any]):
        with jax.named_scope("easydel/trainer/distillation/scheduled_loss/bind_module"):
            module = bind_module(tree)
            call_batch = _constrain_distillation_input_batch(batch, partition_spec, mesh=module.mesh)
            group_ids = call_batch.pop(LOSS_GROUP_IDS_KEY, None)
            token_weights = call_batch.pop(LOSS_TOKEN_WEIGHTS_KEY, None)
            cached_teacher: dict[str, tp.Any] = {}
            if teacher_from_cache:
                for key in ("teacher_topk_idx", "teacher_topk_logp", "teacher_tail_logp"):
                    if (val := call_batch.pop(key, None)) is not None:
                        cached_teacher[key] = val
                if "teacher_topk_idx" not in cached_teacher or "teacher_topk_logp" not in cached_teacher:
                    raise ValueError(
                        "teacher_from_cache is on but the batch carries no cached teacher top-k tensors."
                    )
                k_cache = int(cached_teacher["teacher_topk_idx"].shape[-1])
                if teacher_cache_topk > k_cache:
                    raise ValueError(f"teacher_cache_topk={teacher_cache_topk} exceeds the cached k={k_cache}.")
                if 0 < teacher_cache_topk < k_cache:
                    cached_teacher["teacher_topk_idx"] = cached_teacher["teacher_topk_idx"][..., :teacher_cache_topk]
                    cached_teacher["teacher_topk_logp"] = cached_teacher["teacher_topk_logp"][..., :teacher_cache_topk]
                    cached_teacher.pop("teacher_tail_logp", None)
        with jax.named_scope("easydel/trainer/distillation/scheduled_loss/student_forward"):
            student_out = _distillation_forward_outputs(
                module, call_batch, use_chunked=use_chunked, request_hidden_states=req_hs, request_attentions=req_attn
            )
        with jax.named_scope("easydel/trainer/distillation/scheduled_loss/teacher_forward"):
            if teacher_from_cache:
                teacher_out: dict[str, tp.Any] = {}
                teacher_lm_head_fn = None
            elif self_distill_bypass_loop_core:
                from easydel.infra.mixins.looping import bypass_loop_core

                teacher_module = bind_module(jax.lax.stop_gradient(tree))
                sync_module_schedule_config(teacher_module, schedule)
                with bypass_loop_core(True):
                    teacher_out = stop_gradient_tree(
                        _distillation_forward_outputs(
                            teacher_module,
                            call_batch,
                            use_chunked=use_chunked,
                            request_hidden_states=req_hs,
                            request_attentions=req_attn,
                        )
                    )
                teacher_lm_head_fn = teacher_module.make_lm_head_fn() if use_chunked else None
            else:
                if teacher_state is None:
                    raise RuntimeError("Distillation scheduled MPMD training requires teacher_state.")
                teacher_module = teacher_state.merge(jax.lax.stop_gradient(teacher_state.graphstate))
                sync_module_schedule_config(teacher_module, schedule)
                teacher_out = stop_gradient_tree(
                    _distillation_forward_outputs(
                        teacher_module,
                        call_batch,
                        use_chunked=use_chunked,
                        request_hidden_states=req_hs,
                        request_attentions=req_attn,
                    )
                )
                teacher_lm_head_fn = teacher_module.make_lm_head_fn() if use_chunked else None
        with jax.named_scope("easydel/trainer/distillation/scheduled_loss/distillation_loss"):
            attention_mask = call_batch.get("attention_mask")
            completion_mask = _weighted_loss_mask(call_batch.get("completion_mask"), attention_mask, token_weights)
            total_loss, _ = _evaluate_distillation_terms(
                module=module,
                student_logits=student_out.get("logits"),
                student_hidden=student_out.get("hidden_for_kl"),
                student_hidden_states=student_out.get("hidden_states"),
                student_attentions=student_out.get("attentions"),
                student_aux_loss=student_out.get("aux_loss"),
                teacher_outputs=teacher_out,
                teacher_lm_head_fn=teacher_lm_head_fn,
                attention_mask=attention_mask,
                completion_mask=completion_mask,
                labels=call_batch.get("labels"),
                cached_teacher=cached_teacher,
                group_ids=group_ids,
                **eval_kw,
            )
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

__all__ = (
    "_build_attention_mask",
    "_build_mask_and_labels",
    "_compute_kl_and_ce",
    "_constrain_distillation_input_batch",
    "_distillation_forward_outputs",
    "_distillation_scheduled_loss_cache_key",
    "_finalize_distillation_metrics",
    "_group_ratio_components",
    "_group_sums",
    "_make_distillation_microbatch_weight",
    "_make_distillation_scheduled_loss",
    "_masked_mse",
    "_normalize_attention",
    "_pad_leading",
    "_per_token_gjsd",
    "_per_token_kl_and_entropy",
    "_per_token_reverse_kl",
    "_per_token_topk_xent",
    "_per_token_topk_xent_from_cache",
    "_prepare_distillation_scheduled_batch",
    "_resolve_indices",
    "_resolve_vocab_parallel_mesh",
    "_vp_leading_pads",
    "_weighted_loss_mask",
    "chunked_distillation_loss",
    "distillation_loss",
    "distillation_step",
    "finalize_loss_group_metrics",
    "mtp_chain_distillation_loss",
    "mtp_distillation_loss",
)
