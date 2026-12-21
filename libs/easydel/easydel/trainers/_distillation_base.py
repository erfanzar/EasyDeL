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

"""Shared distillation divergence engine, step primitives, and trainer mixins.

Consolidates the canonical mathematical building blocks and host-side orchestration
shared across EasyDeL's distillation family (offline distillation, GOLD, GKD, OPD,
sparse distillation, SeqKD, SDPO, SDFT, SSD, and MiniLLM).
"""

from __future__ import annotations

import collections.abc
import contextlib
import functools
import math
import typing as tp
from copy import deepcopy

import jax
import numpy as np
import spectrax as spx
from ejkernel.modules.operations import fused_kl_divergence
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array
from spectrax import with_sharding_constraint
from spectrax.common_types import BATCH, LENGTH, MODE_TRAIN, VOCAB

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics
from easydel.infra.mixins.looping import bypass_loop_core
from easydel.infra.sharding import replicated_named_sharding

from ._shared import drop_optimizer_state
from .group_relative_policy_optimization._fn import get_per_token_logps
from .model_loading import disable_state_dropout, reject_string_model_id
from .prompt_transforms import GRPOPreprocessTransform
from .trainer_protocol import TrainerConfigureFunctionOutput
from .training_utils import (
    compile_trainer_step,
    filter_kwargs_for_callable,
    make_assertions_and_get_sizes,
    minibatch_call,
    resolve_straight_through_emulator,
    sanitize_model_call_kwargs,
    stop_gradient_tree,
    update_metrics,
    update_state_respectfully,
)

# Finite fill for vocabulary padding columns in streamed scans so no NaN reaches backward through `where`.
_PAD_LOGIT = -1e9
_NON_MODEL_BATCH_KEYS = (
    "labels",
    "completion_mask",
    "assistant_masks",
    "teacher_logits",
    "teacher_hidden_for_kl",
    "teacher_hidden_states",
    "teacher_attentions",
    "_teacher_logits",
    "_teacher_hidden_for_kl",
    "_teacher_hidden_states",
    "_teacher_attentions",
)


# ---------------------------------------------------------------------------
# Section 1: Divergence Objectives, Masking, Z-Loss & Vocab-Parallel Helpers
# ---------------------------------------------------------------------------


def resolve_kl_direction(beta: float | None) -> str:
    """Resolve the EasyDeL/TRL ``beta`` convention to a fused-KL direction."""
    if beta is None or beta <= 0.0:
        return "forward"
    return "reverse" if beta >= 1.0 else "jsd"


def validate_divergence_selectors(
    *, beta: float | None = None, cakld_gamma: float | None = None, loss_top_k: int = 0, loss_add_tail: bool = False
) -> None:
    """Validate mutually exclusive distillation divergence selector knobs."""
    if cakld_gamma is not None:
        if not 0.0 <= float(cakld_gamma) <= 1.0:
            raise ValueError("`cakld_gamma` must be within [0, 1] when set.")
        if beta is not None:
            raise ValueError("`cakld_gamma` is mutually exclusive with GJSD `beta`.")
        if loss_top_k > 0 or loss_add_tail:
            raise ValueError("`cakld_gamma` is not supported with `loss_top_k` / `loss_add_tail`.")


def topk_xent_entropy(
    top_teacher_log_probs: jax.Array, top_student_log_probs: jax.Array, *, add_tail: bool, beta: float | None
) -> tuple[jax.Array, jax.Array]:
    """Reduce teacher-selected log probabilities identically for dense, streamed, and SDPO KD."""
    if top_teacher_log_probs.shape[-1] == 1 and not add_tail:
        raise ValueError("A singleton loss_top_k support requires loss_add_tail=True.")
    if add_tail:
        eps = jnp.asarray(1e-7, dtype=jnp.float32)
        t_tail = jnp.clip(1.0 - jnp.sum(jnp.exp(top_teacher_log_probs), axis=-1, keepdims=True), eps, 1.0)
        s_tail = jnp.clip(1.0 - jnp.sum(jnp.exp(top_student_log_probs), axis=-1, keepdims=True), eps, 1.0)
        t_lp = jnp.concatenate([top_teacher_log_probs, jnp.log(t_tail)], axis=-1)
        s_lp = jnp.concatenate([top_student_log_probs, jnp.log(s_tail)], axis=-1)
    else:
        t_lp = jax.nn.log_softmax(top_teacher_log_probs, axis=-1)
        s_lp = jax.nn.log_softmax(top_student_log_probs, axis=-1)

    t_p = jnp.exp(t_lp)
    if beta is None:
        return -jnp.sum(t_p * s_lp, axis=-1), -jnp.sum(t_p * t_lp, axis=-1)
    beta_val = float(beta)
    if beta_val <= 0.0:
        fwd = jnp.sum(t_p * (t_lp - s_lp), axis=-1)
        return fwd, jnp.zeros_like(fwd)
    s_p = jnp.exp(s_lp)
    if beta_val >= 1.0:
        rev = jnp.sum(s_p * (s_lp - t_lp), axis=-1)
        return rev, jnp.zeros_like(rev)
    beta_f = jnp.asarray(beta_val, dtype=jnp.float32)
    m_lp = jnp.logaddexp(t_lp + jnp.log(beta_f), s_lp + jnp.log1p(-beta_f))
    jsd = beta_f * jnp.sum(t_p * (t_lp - m_lp), axis=-1) + jnp.asarray(1.0 - beta_val, jnp.float32) * jnp.sum(
        s_p * (s_lp - m_lp), axis=-1
    )
    return jsd, jnp.zeros_like(jsd)


def resolve_vocab_parallel_mesh(partition_manager: tp.Any) -> tp.Any:
    """Return stage-local ``jax.Mesh`` with real (``> 1``) ``tp`` axis, else ``None``."""
    if partition_manager is None:
        return None
    mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
    return mesh if (mesh is not None and "tp" in mesh.axis_names and int(mesh.shape["tp"]) > 1) else None


def vocab_parallel_partition_manager(module: tp.Any) -> tp.Any:
    """Return a ``spx.PartitionManager`` for ``module`` when its stage mesh has ``tp > 1``."""
    stage_mesh = spx.get_current_stage_mesh(getattr(module, "mesh", None), raise_error=False)
    if stage_mesh is not None and "tp" in stage_mesh.axis_names and stage_mesh.shape["tp"] > 1:
        return spx.PartitionManager(paxis=module.config.partition_axis)
    return None


def resolve_vp_specs(partition_manager: tp.Any) -> tuple[tp.Any, PartitionSpec | None, PartitionSpec | None]:
    """Resolve ``(vp_mesh, vp_logit_spec, vp_token_spec)`` for vocab-parallel fused losses."""
    vp_mesh = resolve_vocab_parallel_mesh(partition_manager)
    if vp_mesh is None:
        return None, None, None
    return (
        vp_mesh,
        partition_manager.resolve([BATCH, LENGTH, VOCAB], MODE_TRAIN),
        partition_manager.resolve([BATCH, LENGTH], MODE_TRAIN),
    )


def vp_leading_pads(leading_shape: tuple[int, ...], token_spec: tp.Any, mesh: tp.Any) -> list[int]:
    """Per-dim right-padding so leading dims divide evenly by their sharded mesh axes."""

    def _axis_prod(entry: tp.Any) -> int:
        names = entry if isinstance(entry, tuple) else ((entry,) if entry is not None else ())
        return math.prod(int(mesh.shape[nm]) for nm in names) if names else 1

    return [
        (-int(d)) % max(_axis_prod(token_spec[i]) if i < len(token_spec) else 1, 1) for i, d in enumerate(leading_shape)
    ]


def pad_leading(arr: Array, pads: list[int], fill: float = 0.0) -> Array:
    """Right-pad the leading ``len(pads)`` dims of ``arr`` (leaving trailing dims untouched)."""
    return jnp.pad(arr, [(0, int(p)) for p in pads] + [(0, 0)] * (arr.ndim - len(pads)), constant_values=fill)


def fused_kl_vocab_parallel(
    student_logits,
    teacher_logits,
    weights=None,
    *,
    direction: str,
    temperature: float,
    beta: float = 0.5,
    return_teacher_entropy: bool = False,
    mesh: tp.Any = None,
    logit_spec: PartitionSpec | None = None,
    token_spec: PartitionSpec | None = None,
    platform: str | None = "xla",
):
    """Compute fused KL, padding token axes for vocab-parallel shard divisibility."""
    kwargs: dict[str, tp.Any] = {}
    if mesh is not None:
        pads = vp_leading_pads(student_logits.shape[:-1], token_spec, mesh)
        if any(pads):
            weights = jnp.ones(student_logits.shape[:-1], dtype=jnp.float32) if weights is None else weights
            student_logits, teacher_logits, weights = (
                pad_leading(student_logits, pads),
                pad_leading(teacher_logits, pads),
                pad_leading(weights, pads),
            )
        kwargs = {"mesh": mesh, "in_specs": (logit_spec, logit_spec, token_spec), "out_specs": PartitionSpec()}
        platform = "xla"
    return fused_kl_divergence(
        student_logits,
        jax.lax.stop_gradient(teacher_logits),
        weights,
        reduction="mean",
        direction=direction,
        temperature=temperature,
        beta=float(beta),
        return_teacher_entropy=return_teacher_entropy,
        platform=platform,
        **kwargs,
    )


def run_kl_with_cakld(
    student_logits: Array,
    teacher_logits: Array,
    mask: Array | None,
    *,
    temperature: float,
    beta: float | None,
    cakld_gamma: float | None,
    want_entropy: bool = False,
    vp_mesh: tp.Any = None,
    vp_logit_spec: PartitionSpec | None = None,
    vp_token_spec: PartitionSpec | None = None,
) -> tuple[Array, Array, Array]:
    """Run fused KL (forward/reverse/JSD/CAKLD) and return ``(kl_loss, distill_xent_loss, teacher_entropy_loss)``."""

    def _run(direction: str, *, beta_val: float = 0.5, entropy: bool = False):
        return fused_kl_vocab_parallel(
            student_logits,
            teacher_logits,
            mask,
            direction=direction,
            temperature=temperature,
            beta=beta_val,
            return_teacher_entropy=entropy,
            mesh=vp_mesh,
            logit_spec=vp_logit_spec,
            token_spec=vp_token_spec,
        )

    zero = jnp.zeros((), dtype=jnp.float32)
    if cakld_gamma is not None:
        g = jnp.asarray(float(cakld_gamma), dtype=jnp.float32)
        kl = g * _run("reverse").loss.astype(jnp.float32) + (jnp.float32(1.0) - g) * _run("forward").loss.astype(
            jnp.float32
        )
        return kl, kl, zero
    out = _run(resolve_kl_direction(beta), beta_val=(0.5 if beta is None else float(beta)), entropy=want_entropy)
    kl = out.loss.astype(jnp.float32)
    if want_entropy:
        ent = out.teacher_entropy.astype(jnp.float32)
        return kl, kl + ent, ent
    return kl, kl, zero


def _per_token_kl_and_entropy_core(
    teacher_logits: Array, student_logits: Array, temperature: float
) -> tuple[Array, Array, Array, Array]:
    """Exact 3-regime pointwise non-negative Bregman forward KL and teacher entropy in float32."""
    inv_temp = jnp.float32(1.0) / jnp.asarray(temperature, dtype=jnp.float32)
    zero = jnp.float32(0.0)
    t_lp = jax.nn.log_softmax(jax.lax.stop_gradient(teacher_logits).astype(jnp.float32) * inv_temp, axis=-1)
    t_p = jnp.exp(t_lp)
    t_ent = jnp.maximum(-jnp.sum(jnp.where(t_p > zero, t_p * t_lp, zero), axis=-1, dtype=jnp.float32), zero)
    t_lp, t_ent = jax.lax.optimization_barrier((t_lp, t_ent))

    s_lp = jax.nn.log_softmax(student_logits.astype(jnp.float32) * inv_temp, axis=-1)
    log_ratio = t_lp - s_lp
    p = jnp.exp(t_lp)
    small = jnp.abs(log_ratio) <= jnp.float32(1e-2)
    r_s = jnp.where(small, log_ratio, zero)
    term_small = p * (r_s * r_s) * (jnp.float32(0.5) + r_s * (jnp.float32(-1.0 / 6.0) + r_s * jnp.float32(1.0 / 24.0)))
    r_pos = jnp.where(log_ratio >= zero, log_ratio, zero)
    term_pos = jnp.where(p > zero, p * (r_pos + jnp.expm1(-r_pos)), zero)
    r_neg = jnp.where(log_ratio < zero, log_ratio, zero)
    term_neg = jnp.where(p > zero, p * r_neg, zero) - jnp.exp(s_lp) * jnp.expm1(r_neg)
    per_kl = jnp.maximum(
        jnp.sum(
            jnp.where(small, term_small, jnp.where(log_ratio >= zero, term_pos, term_neg)), axis=-1, dtype=jnp.float32
        ),
        zero,
    )
    return per_kl, t_ent, t_lp, s_lp


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _per_token_kl_and_entropy_impl(
    teacher_logits: Array, student_logits: Array, temperature: float
) -> tuple[Array, Array]:
    per_kl, t_ent, _, _ = _per_token_kl_and_entropy_core(teacher_logits, student_logits, temperature)
    return per_kl, t_ent


def _per_token_kl_and_entropy_fwd(teacher_logits: Array, student_logits: Array, temperature: float):
    per_kl, t_ent, t_lp, s_lp = _per_token_kl_and_entropy_core(teacher_logits, student_logits, temperature)
    return (per_kl, t_ent), (
        t_lp,
        s_lp,
        jnp.empty((), dtype=student_logits.dtype),
        jnp.empty((), dtype=teacher_logits.dtype),
    )


def _per_token_kl_and_entropy_bwd(temperature: float, residuals, cotangents) -> tuple[Array, Array]:
    t_lp, s_lp, s_proto, t_proto = residuals
    g_kl, _ = cotangents
    inv_temp = jnp.float32(1.0) / jnp.asarray(temperature, dtype=jnp.float32)
    d_student = ((g_kl.astype(jnp.float32) * inv_temp)[..., None] * (jnp.exp(s_lp) - jnp.exp(t_lp))).astype(
        s_proto.dtype
    )
    return jnp.zeros(t_lp.shape, dtype=t_proto.dtype), d_student


_per_token_kl_and_entropy_impl.defvjp(_per_token_kl_and_entropy_fwd, _per_token_kl_and_entropy_bwd)


def per_token_kl_and_entropy(teacher_logits: Array, student_logits: Array, temperature: float) -> tuple[Array, Array]:
    """Compute per-token forward KL ``KL(p_t || p_s)`` and teacher entropy ``H(p_t)`` in float32."""
    return _per_token_kl_and_entropy_impl(teacher_logits, student_logits, float(temperature))


def per_token_reverse_kl(teacher_logits: Array, student_logits: Array, temperature: float) -> Array:
    """Compute per-token reverse KL ``KL(p_student || p_teacher)`` in float32 (teacher detached)."""
    temp = jnp.asarray(temperature, dtype=jnp.float32)
    t_lp = jax.lax.stop_gradient(jax.nn.log_softmax(teacher_logits.astype(jnp.float32) / temp, axis=-1))
    s_lp = jax.nn.log_softmax(student_logits.astype(jnp.float32) / temp, axis=-1)
    return jnp.sum(jnp.exp(s_lp) * (s_lp - t_lp), axis=-1, dtype=jnp.float32)


def per_token_gjsd(teacher_logits: Array, student_logits: Array, temperature: float, beta: float) -> Array:
    """Compute per-token generalized JSD in float32 (GKD/TRL ``beta`` convention, teacher detached)."""
    temp = jnp.asarray(temperature, dtype=jnp.float32)
    t_lp = jax.lax.stop_gradient(jax.nn.log_softmax(teacher_logits.astype(jnp.float32) / temp, axis=-1))
    s_lp = jax.nn.log_softmax(student_logits.astype(jnp.float32) / temp, axis=-1)
    beta_f = jnp.asarray(beta, dtype=jnp.float32)
    m_lp = jnp.logaddexp(t_lp + jnp.log(beta_f), s_lp + jnp.log1p(-beta_f))
    return beta_f * jnp.sum(jnp.exp(t_lp) * (t_lp - m_lp), axis=-1, dtype=jnp.float32) + jnp.asarray(
        1.0 - beta, jnp.float32
    ) * jnp.sum(jnp.exp(s_lp) * (s_lp - m_lp), axis=-1, dtype=jnp.float32)


def per_token_topk_xent(
    teacher_logits: Array,
    student_logits: Array,
    temperature: float,
    top_k: int,
    add_tail: bool,
    beta: float | None = None,
) -> tuple[Array, Array]:
    """Compute teacher-top-k distillation xent and teacher entropy in float32."""
    vocab_size = int(teacher_logits.shape[-1])
    k = min(max(int(top_k), 1), vocab_size)
    t_lp = jax.lax.stop_gradient(jax.nn.log_softmax(teacher_logits.astype(jnp.float32) / temperature, axis=-1))
    s_lp = jax.nn.log_softmax(student_logits.astype(jnp.float32) / temperature, axis=-1)
    top_t, top_idx = jax.lax.top_k(t_lp, k)
    return topk_xent_entropy(
        top_t, jnp.take_along_axis(s_lp, top_idx, axis=-1), add_tail=add_tail and k < vocab_size, beta=beta
    )


def per_token_topk_xent_from_cache(
    student_logits: Array,
    teacher_topk_idx: Array,
    teacher_topk_logp: Array,
    teacher_tail_logp: Array | None,
    add_tail: bool,
) -> tuple[Array, Array]:
    """Teacher-top-k distillation xent and entropy from cached teacher tensors (T=1)."""
    s_lp = jax.nn.log_softmax(student_logits.astype(jnp.float32), axis=-1)
    top_s = jnp.take_along_axis(s_lp, teacher_topk_idx.astype(jnp.int32), axis=-1)
    top_t = jax.lax.stop_gradient(teacher_topk_logp.astype(jnp.float32))
    if add_tail:
        eps = jnp.float32(1e-7)
        top_t_p = jnp.exp(top_t)
        if teacher_tail_logp is not None:
            t_tail_lp = jax.lax.stop_gradient(teacher_tail_logp.astype(jnp.float32))
            t_tail_p = jnp.exp(t_tail_lp)
        else:
            t_tail_p = jnp.clip(1.0 - jnp.sum(top_t_p, axis=-1), eps, 1.0)
            t_tail_lp = jnp.log(t_tail_p)
        s_tail_lp = jnp.log(jnp.clip(1.0 - jnp.sum(jnp.exp(top_s), axis=-1), eps, 1.0))
        return (
            -(jnp.sum(top_t_p * top_s, axis=-1) + t_tail_p * s_tail_lp),
            -(jnp.sum(top_t_p * top_t, axis=-1) + t_tail_p * t_tail_lp),
        )
    t_sup = jax.nn.log_softmax(top_t, axis=-1)
    s_sup = jax.nn.log_softmax(top_s, axis=-1)
    t_sup_p = jnp.exp(t_sup)
    return -jnp.sum(t_sup_p * s_sup, axis=-1), -jnp.sum(t_sup_p * t_sup, axis=-1)


def per_token_divergence_and_entropy(
    teacher_logits: Array,
    student_logits: Array,
    *,
    temperature: float,
    beta: float | None = None,
    cakld_gamma: float | None = None,
    loss_top_k: int = 0,
    loss_add_tail: bool = False,
) -> tuple[Array, Array | None]:
    """Unified per-token divergence dispatcher returning ``(per_token_kl, per_token_entropy_or_none)``."""
    if loss_top_k > 0:
        xent, entropy = per_token_topk_xent(teacher_logits, student_logits, temperature, loss_top_k, loss_add_tail, beta)
        return xent - entropy, entropy
    if cakld_gamma is not None:
        fwd_kl, _ = per_token_kl_and_entropy(teacher_logits, student_logits, temperature)
        g = jnp.asarray(float(cakld_gamma), dtype=jnp.float32)
        return g * per_token_reverse_kl(teacher_logits, student_logits, temperature) + (
            jnp.float32(1.0) - g
        ) * fwd_kl, None
    if beta is not None:
        if float(beta) <= 0.0:
            return per_token_kl_and_entropy(teacher_logits, student_logits, temperature)[0], None
        if float(beta) >= 1.0:
            return per_token_reverse_kl(teacher_logits, student_logits, temperature), None
        return per_token_gjsd(teacher_logits, student_logits, temperature, float(beta)), None
    return per_token_kl_and_entropy(teacher_logits, student_logits, temperature)


def build_mask_and_labels(
    attention_mask: Array | None,
    loss_mask: Array | None,
    labels: Array | None,
    dtype: jnp.dtype,
    seq_len: int,
    batch_size: int,
) -> tuple[Array, Array, bool]:
    """Compose ``loss_mask > attention_mask > ones`` intersected with ``labels != -100``."""
    mask = (
        loss_mask.astype(dtype)
        if loss_mask is not None
        else (
            attention_mask.astype(dtype) if attention_mask is not None else jnp.ones((batch_size, seq_len), dtype=dtype)
        )
    )
    if labels is not None:
        return mask * (labels != -100).astype(dtype), jnp.where(labels == -100, 0, labels), True
    return mask, jnp.zeros((batch_size, seq_len), dtype=jnp.int32), False


def weighted_loss_mask(
    completion_mask: Array | None, attention_mask: Array | None, token_weights: Array | None
) -> Array | None:
    """Multiply ``completion_mask`` (or ``attention_mask``) by fp32 loss-group token weights when given."""
    if token_weights is None:
        return completion_mask
    base = completion_mask if completion_mask is not None else attention_mask
    weights = token_weights.astype(jnp.float32)
    return weights if base is None else base.astype(jnp.float32) * weights


def compute_z_loss(
    logits: Array,
    *,
    mask: Array | None = None,
    attention_mask: Array | None = None,
    labels: Array | None = None,
    z_loss_coef: float,
    shift_tokens: bool = False,
    shift_logits: bool = True,
    dtype: jnp.dtype | None = None,
) -> Array:
    """Compute ``z_loss_coef * mean(logsumexp(logits)**2)`` over valid tokens in float32."""
    z_logits, z_mask, z_labels = logits, (mask if mask is not None else attention_mask), labels
    if shift_tokens:
        if shift_logits:
            z_logits = z_logits[:, :-1]
            z_mask = None if z_mask is None else z_mask[:, 1:]
            z_labels = None if z_labels is None else z_labels[:, 1:]
        else:
            z_mask = jnp.ones(z_logits.shape[:2], dtype=jnp.float32) if z_mask is None else z_mask
            z_mask = jnp.concatenate([z_mask[:, 1:], jnp.zeros_like(z_mask[:, :1])], axis=1)
            if z_labels is not None:
                z_labels = jnp.concatenate([z_labels[:, 1:], jnp.full_like(z_labels[:, :1], -100)], axis=1)
    weights = jnp.ones(z_logits.shape[:2], dtype=jnp.float32) if z_mask is None else z_mask.astype(jnp.float32)
    if z_labels is not None:
        weights = weights * (z_labels != -100).astype(jnp.float32)
    lse = jax.nn.logsumexp(z_logits.astype(jnp.float32), axis=-1)
    z_val = (
        jnp.asarray(z_loss_coef, jnp.float32)
        * jnp.sum(jnp.square(lse) * weights)
        / jnp.maximum(jnp.sum(weights), jnp.float32(1.0))
    )
    return z_val.astype(dtype) if dtype is not None else z_val


def compute_distillation_token_mass(
    minibatch: collections.abc.Mapping[str, tp.Any],
    *,
    shift_tokens: bool = True,
    use_assistant_masks: bool = False,
    token_weights_key: str | None = None,
) -> jax.Array:
    """Compute the supervised token normalizer of ``minibatch`` for GA microbatch weighting."""
    attn, comp = minibatch.get("attention_mask"), minibatch.get("completion_mask")
    if use_assistant_masks:
        primary = comp if comp is not None else minibatch.get("assistant_masks")
        mask = (
            (primary.astype(jnp.float32) * (1.0 if attn is None else attn.astype(jnp.float32)))
            if primary is not None
            else attn
        )
    else:
        tw = minibatch.get(token_weights_key) if token_weights_key is not None else None
        mask = weighted_loss_mask(comp, attn, tw)
        if mask is None:
            mask = attn
    if mask is None:
        ids = minibatch.get("input_ids")
        if ids is None:
            ids = minibatch.get("inputs_embeds")
        mask_f32 = jnp.ones(tuple(ids.shape[:2]), dtype=jnp.float32)
    else:
        mask_f32 = mask.astype(jnp.float32)
    if (labels := minibatch.get("labels")) is not None:
        mask_f32 = mask_f32 * (labels != -100).astype(jnp.float32)
    return jnp.sum(mask_f32[:, 1:] if shift_tokens else mask_f32)


# ---------------------------------------------------------------------------
# Section 2: Vocabulary-Streamed Divergence Engine
# ---------------------------------------------------------------------------


class VocabChunkedProjection:
    """LM-head projection evaluated one vocabulary slice at a time."""

    def __init__(
        self,
        weight: Array,
        bias: Array | None = None,
        *,
        chunk_size: int,
        output_scale: float = 1.0,
        postprocess: tp.Callable[[Array], Array] | None = None,
        dtype: tp.Any = None,
        precision: tp.Any = None,
    ):
        if weight.ndim != 2:
            raise ValueError(f"VocabChunkedProjection expects a [hidden, vocab] kernel, got shape {weight.shape}.")
        self.vocab_size = int(weight.shape[-1])
        self.chunk_size = max(1, min(int(chunk_size), self.vocab_size))
        self.num_chunks = -(-self.vocab_size // self.chunk_size)
        pad = self.num_chunks * self.chunk_size - self.vocab_size
        self._weight = jnp.pad(weight, ((0, 0), (0, pad))) if pad else weight
        self._bias = None if bias is None else (jnp.pad(bias, ((0, pad),)) if pad else bias)
        self.output_scale, self.postprocess, self.dtype, self.precision = (
            float(output_scale),
            postprocess,
            dtype,
            precision,
        )

    def layout(self, hidden: Array) -> tuple[int, int, int]:
        del hidden
        return self.vocab_size, self.num_chunks, self.chunk_size

    def logits(self, hidden: Array, chunk_index: Array) -> Array:
        start = chunk_index * self.chunk_size
        w = jax.lax.dynamic_slice_in_dim(self._weight, start, self.chunk_size, axis=1)
        b = None if self._bias is None else jax.lax.dynamic_slice_in_dim(self._bias, start, self.chunk_size, axis=0)
        h = hidden
        if self.dtype is not None:
            h, w, b = h.astype(self.dtype), w.astype(self.dtype), (None if b is None else b.astype(self.dtype))
        y = jnp.einsum("nh,hc->nc", h, w, precision=self.precision)
        if self.output_scale != 1.0:
            y = y * self.output_scale
        if b is not None:
            y = y + b
        return self.postprocess(y) if self.postprocess is not None else y


class FullVocabProjection:
    """Opaque ``hidden -> logits`` projection treated as a single vocabulary chunk."""

    num_chunks = 1

    def __init__(self, lm_head_fn: tp.Callable[[Array], Array]):
        self.lm_head_fn, self._vocab = lm_head_fn, None

    def layout(self, hidden: Array) -> tuple[int, int, int]:
        if self._vocab is None:
            self._vocab = int(self.lm_head_fn(hidden.reshape(-1, hidden.shape[-1])[:1]).shape[-1])
        return self._vocab, 1, self._vocab

    def logits(self, hidden: Array, chunk_index: Array) -> Array:
        del chunk_index
        return self.lm_head_fn(hidden)


Projection = VocabChunkedProjection | FullVocabProjection


def resolve_vocab_chunked_projection(module: tp.Any, chunk_size: int) -> VocabChunkedProjection | None:
    """Build a :class:`VocabChunkedProjection` from a model's LM head, or ``None`` if unslicable."""
    from easydel.layers.linears import ParallelLinear

    if getattr(module, "get_lm_head_projection", None) is not None:
        return None
    mro = type(module).__mro__
    head_owner = next((c for c in mro if "make_lm_head_fn" in vars(c)), None)
    post_owner = next((c for c in mro if "get_lm_logit_postprocess" in vars(c)), None)
    if head_owner is not None and head_owner.__name__ not in ("EasyDeLBaseModule", "BaseTaskModule"):
        if post_owner is None or not issubclass(post_owner, head_owner):
            return None
    if not callable(get_head := getattr(module, "get_lm_head", None)):
        return None
    try:
        head = get_head()
    except (NotImplementedError, AttributeError):
        return None
    if (
        not isinstance(head, ParallelLinear)
        or getattr(head, "distributed_matmul", None) is not None
        or type(head).forward is not ParallelLinear.forward
        or spx.quantization.rule_for(head, "dot_general") is not None
    ):
        return None
    tied_fn = getattr(module, "_tied_lm_head_weight", None)
    weight = tied_fn(head) if callable(tied_fn) else None
    weight = head.weight.value if weight is None else weight
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return None
    bias = head.bias.value if head.use_bias and head.bias is not None else None
    post_fn = getattr(module, "get_lm_logit_postprocess", None)
    return VocabChunkedProjection(
        weight,
        bias,
        chunk_size=chunk_size,
        output_scale=float(getattr(head, "output_scale", 1.0)),
        postprocess=post_fn() if callable(post_fn) else None,
        dtype=head.dtype,
        precision=head.precision,
    )


def build_distillation_projections(
    student_module: tp.Any, teacher_module: tp.Any, chunk_size: int | None, *, prefer_sequence_chunks: bool = False
) -> tuple[Projection, Projection, int | None]:
    """Pick student/teacher projections and sequence chunk size for streamed losses."""
    if chunk_size and not prefer_sequence_chunks:
        student = resolve_vocab_chunked_projection(student_module, chunk_size)
        teacher = resolve_vocab_chunked_projection(teacher_module, chunk_size)
        if student is not None and teacher is not None and student.vocab_size == teacher.vocab_size:
            return student, teacher, None
    return (
        FullVocabProjection(student_module.make_lm_head_fn()),
        FullVocabProjection(teacher_module.make_lm_head_fn()),
        int(chunk_size) if chunk_size else None,
    )


def _online_lse_update(m: Array, s: Array, x: Array) -> tuple[Array, Array]:
    m_new = jax.lax.stop_gradient(jnp.maximum(m, jnp.max(x, axis=-1)))
    return m_new, s * jnp.exp(m - m_new) + jnp.sum(jnp.exp(x - m_new[:, None]), axis=-1)


def _token_statistics(
    h_s: Array,
    h_t: Array,
    targets: Array | None,
    s_proj: Projection,
    t_proj: Projection,
    *,
    temperature: float,
    top_k: int,
    divergences: tuple[str, ...],
    beta: float,
) -> dict[str, Array]:
    """Per-position divergence statistics for ``[N, hidden]`` states streamed over vocabulary chunks."""
    vocab, n_chunks, chunk = s_proj.layout(h_s)
    if t_proj.layout(h_t) != (vocab, n_chunks, chunk):
        raise ValueError(f"student/teacher LM-head layouts differ: {(vocab, n_chunks, chunk)} vs {t_proj.layout(h_t)}.")
    inv_t, n = 1.0 / float(temperature), h_s.shape[0]
    k = min(int(top_k), vocab) if top_k else 0
    col, f32 = jnp.arange(chunk, dtype=jnp.int32), jnp.float32

    def _scaled(proj: Projection, h: Array, j: Array) -> tuple[Array, Array, Array]:
        start = (j * chunk).astype(jnp.int32)
        valid = (start + col) < vocab
        return jnp.where(valid[None, :], proj.logits(h, j).astype(f32) * inv_t, _PAD_LOGIT), valid, start

    def _gather(x: Array, idx: Array, start: Array, prev: Array) -> Array:
        local = idx - start
        return jnp.where(
            (local >= 0) & (local < chunk), jnp.take_along_axis(x, jnp.clip(local, 0, chunk - 1), axis=-1), prev
        )

    def _pass_one(carry: dict[str, Array], j: Array):
        s, _, start = _scaled(s_proj, h_s, j)
        t = jax.lax.stop_gradient(_scaled(t_proj, h_t, j)[0])
        out = dict(carry)
        out["s_m"], out["s_s"] = _online_lse_update(carry["s_m"], carry["s_s"], s)
        out["t_m"], out["t_s"] = _online_lse_update(carry["t_m"], carry["t_s"], t)
        if k:
            cand_v = jnp.concatenate([carry["tk_v"], t], axis=-1)
            cand_i = jnp.concatenate([carry["tk_i"], jnp.broadcast_to(start + col, (n, chunk))], axis=-1)
            top_v, pos = jax.lax.top_k(cand_v, k)
            out["tk_v"], out["tk_i"] = top_v, jnp.take_along_axis(cand_i, pos, axis=-1)
        if targets is not None:
            tgt = targets[:, None]
            out["s_tgt"] = _gather(s, tgt, start, carry["s_tgt"][:, None])[:, 0]
            out["t_tgt"] = _gather(t, tgt, start, carry["t_tgt"][:, None])[:, 0]
        return out, None

    zero = jnp.zeros((n,), f32)
    init: dict[str, Array] = {
        "s_m": jnp.full((n,), -jnp.inf, f32),
        "s_s": zero,
        "t_m": jnp.full((n,), -jnp.inf, f32),
        "t_s": zero,
    }
    if k:
        init["tk_v"], init["tk_i"] = jnp.full((n, k), -jnp.inf, f32), jnp.zeros((n, k), jnp.int32)
    if targets is not None:
        init["s_tgt"] = init["t_tgt"] = zero
    chunk_ids = jnp.arange(n_chunks, dtype=jnp.int32)
    stats, _ = jax.lax.scan(jax.checkpoint(_pass_one), init, chunk_ids)
    lse_s, lse_t = stats["s_m"] + jnp.log(stats["s_s"]), jax.lax.stop_gradient(stats["t_m"] + jnp.log(stats["t_s"]))

    result: dict[str, Array] = {}
    if targets is not None:
        result["target_student_logp"] = stats["s_tgt"] - lse_s
        result["target_teacher_logp"] = jax.lax.stop_gradient(stats["t_tgt"]) - lse_t

    if divergences or k:
        log_b = math.log(beta) if "jsd" in divergences else 0.0
        log_1mb = math.log1p(-beta) if "jsd" in divergences else 0.0
        topk_ids = stats["tk_i"] if k else None

        def _pass_two(carry: dict[str, Array], j: Array):
            s, valid, start = _scaled(s_proj, h_s, j)
            out = dict(carry)
            if divergences:
                t = jax.lax.stop_gradient(_scaled(t_proj, h_t, j)[0])
                vm, lp, lq = valid[None, :], t - lse_t[:, None], s - lse_s[:, None]
                p = jnp.exp(lp)
                if "forward" in divergences:
                    out["forward"] = carry["forward"] + jnp.sum(jnp.where(vm, p * (lp - lq), 0.0), axis=-1)
                if "entropy" in divergences:
                    out["entropy"] = carry["entropy"] + jnp.sum(jnp.where(vm, -p * lp, 0.0), axis=-1)
                if "reverse" in divergences:
                    out["reverse"] = carry["reverse"] + jnp.sum(jnp.where(vm, jnp.exp(lq) * (lq - lp), 0.0), axis=-1)
                if "jsd" in divergences:
                    lm = jnp.logaddexp(lp + log_b, lq + log_1mb)
                    out["jsd"] = carry["jsd"] + jnp.sum(
                        jnp.where(vm, beta * p * (lp - lm) + (1.0 - beta) * jnp.exp(lq) * (lq - lm), 0.0), axis=-1
                    )
            if k:
                out["tk_s"] = _gather(s, topk_ids, start, carry["tk_s"])
            return out, None

        init_two: dict[str, Array] = {name: zero for name in divergences}
        if k:
            init_two["tk_s"] = jnp.zeros((n, k), f32)
        sums, _ = jax.lax.scan(jax.checkpoint(_pass_two), init_two, chunk_ids)
        for name in divergences:
            result[name] = sums[name]
        if k:
            result["topk_teacher_logp"] = jax.lax.stop_gradient(stats["tk_v"]) - lse_t[:, None]
            result["topk_student_logp"] = sums["tk_s"] - lse_s[:, None]
    return result


def _map_positions(
    fn, h_s: Array, h_t: Array, targets: Array | None, sequence_chunk_size: int | None
) -> dict[str, Array]:
    b, t = h_s.shape[:2]
    if not sequence_chunk_size or sequence_chunk_size >= t:
        out = fn(
            h_s.reshape(b * t, h_s.shape[-1]),
            h_t.reshape(b * t, h_t.shape[-1]),
            None if targets is None else targets.reshape(b * t),
        )
        return jax.tree_util.tree_map(lambda x: x.reshape(b, t, *x.shape[1:]), out)
    c = int(sequence_chunk_size)
    pad = (-t) % c
    n_s = (t + pad) // c

    def _split(x: Array) -> Array:
        if pad:
            x = jnp.pad(x, ((0, 0), (0, pad)) + ((0, 0),) * (x.ndim - 2))
        return jnp.moveaxis(x.reshape(b, n_s, c, *x.shape[2:]), 1, 0).reshape(n_s, b * c, *x.shape[2:])

    _, ys = jax.lax.scan(
        lambda carry, chunk_xs: (carry, fn(*chunk_xs)),
        None,
        (_split(h_s), _split(h_t), None if targets is None else _split(targets)),
    )
    return jax.tree_util.tree_map(
        lambda y: jnp.moveaxis(y.reshape(n_s, b, c, *y.shape[2:]), 0, 1).reshape(b, n_s * c, *y.shape[2:])[:, :t], ys
    )


def _shift_and_mask(student_hidden, teacher_hidden, attention_mask, loss_mask, input_ids, shift_tokens: bool):
    targets = input_ids
    if shift_tokens:
        student_hidden, teacher_hidden = student_hidden[:, :-1], teacher_hidden[:, :-1]
        attention_mask = None if attention_mask is None else attention_mask[:, 1:]
        loss_mask = None if loss_mask is None else loss_mask[:, 1:]
        targets = None if input_ids is None else input_ids[:, 1:]
    mask = (
        loss_mask.astype(jnp.float32)
        if loss_mask is not None
        else (
            attention_mask.astype(jnp.float32)
            if attention_mask is not None
            else jnp.ones(student_hidden.shape[:2], jnp.float32)
        )
    )
    return student_hidden, jax.lax.stop_gradient(teacher_hidden), mask, targets


def _masked_mean(values: Array, mask: Array, normalizer: Array) -> Array:
    return jnp.sum(values.astype(jnp.float32) * mask) / normalizer


def streamed_distillation_loss(
    student_hidden: Array,
    teacher_hidden: Array,
    student_projection: Projection,
    teacher_projection: Projection,
    attention_mask: Array | None = None,
    loss_mask: Array | None = None,
    *,
    temperature: float = 4.0,
    alpha: float = 0.9,
    beta: float | None = None,
    cakld_gamma: float | None = None,
    loss_top_k: int = 0,
    loss_add_tail: bool = False,
    shift_tokens: bool = True,
    sequence_chunk_size: int | None = None,
) -> tuple[Array, dict[str, Array]]:
    """Memory-bounded distillation loss for every divergence selector, from hidden states."""
    validate_divergence_selectors(beta=beta, cakld_gamma=cakld_gamma, loss_top_k=loss_top_k, loss_add_tail=loss_add_tail)
    h_s, h_t, mask, _ = _shift_and_mask(student_hidden, teacher_hidden, attention_mask, loss_mask, None, shift_tokens)

    top_k = int(loss_top_k) if loss_top_k > 0 else 0
    direction = None
    if top_k:
        divergences: tuple[str, ...] = ()
    elif cakld_gamma is not None:
        divergences = ("forward", "reverse")
    else:
        direction = resolve_kl_direction(beta)
        divergences = ("forward", "entropy") if (direction == "forward" and beta is None) else (direction,)

    stats = _map_positions(
        lambda hs, ht, tg: _token_statistics(
            hs,
            ht,
            tg,
            student_projection,
            teacher_projection,
            temperature=temperature,
            top_k=top_k,
            divergences=divergences,
            beta=(0.5 if beta is None else float(beta)),
        ),
        h_s,
        h_t,
        None,
        sequence_chunk_size,
    )
    zero_tokens = jnp.zeros(mask.shape, jnp.float32)
    if top_k:
        vocab = student_projection.layout(h_s.reshape(-1, h_s.shape[-1]))[0]
        xent, entropy = topk_xent_entropy(
            stats["topk_teacher_logp"],
            stats["topk_student_logp"],
            add_tail=bool(loss_add_tail) and min(top_k, vocab) < vocab,
            beta=beta,
        )
        kl = xent - entropy
    elif cakld_gamma is not None:
        g = float(cakld_gamma)
        kl, entropy = g * stats["reverse"] + (1.0 - g) * stats["forward"], zero_tokens
        xent = kl
    else:
        kl = stats[direction]
        entropy = stats["entropy"] if "entropy" in stats else zero_tokens
        xent = kl + entropy

    temp_sq, norm = jnp.float32(float(temperature) ** 2), jnp.maximum(jnp.sum(mask), jnp.float32(1.0))
    kl_loss = _masked_mean(kl, mask, norm) * temp_sq
    return jnp.float32(alpha) * kl_loss, {
        "kl_loss": kl_loss,
        "distill_xent_loss": _masked_mean(xent, mask, norm) * temp_sq,
        "teacher_entropy_loss": _masked_mean(entropy, mask, norm) * temp_sq,
        "ce_loss": jnp.zeros((), jnp.float32),
    }


def trust_region_distillation_loss(
    student_hidden: Array,
    teacher_hidden: Array,
    student_projection: Projection,
    teacher_projection: Projection,
    input_ids: Array,
    attention_mask: Array | None = None,
    loss_mask: Array | None = None,
    *,
    temperature: float = 1.0,
    alpha: float = 1.0,
    top_k: int = 64,
    add_tail: bool = True,
    rng: Array | None = None,
    acceptance_mask: Array | None = None,
    acceptance_uniform: Array | None = None,
    shift_tokens: bool = True,
    sequence_chunk_size: int | None = None,
) -> tuple[Array, dict[str, Array]]:
    """Trust-region distillation with speculative-decoding-style acceptance of sampled tokens."""
    if int(top_k) < 1:
        raise ValueError("`top_k` must be >= 1 for trust-region distillation.")
    h_s, h_t, mask, targets = _shift_and_mask(
        student_hidden, teacher_hidden, attention_mask, loss_mask, input_ids, shift_tokens
    )
    stats = _map_positions(
        lambda hs, ht, tg: _token_statistics(
            hs,
            ht,
            tg,
            student_projection,
            teacher_projection,
            temperature=temperature,
            top_k=int(top_k),
            divergences=(),
            beta=0.5,
        ),
        h_s,
        h_t,
        targets.astype(jnp.int32),
        sequence_chunk_size,
    )
    s_lp, t_lp = stats["target_student_logp"], jax.lax.stop_gradient(stats["target_teacher_logp"])
    accept_prob = jnp.exp(jnp.minimum(jax.lax.stop_gradient(t_lp - s_lp), 0.0))
    if acceptance_mask is not None:
        accepted = jax.lax.stop_gradient(acceptance_mask.astype(jnp.float32))
    elif acceptance_uniform is not None:
        if acceptance_uniform.shape != accept_prob.shape:
            raise ValueError(
                f"`acceptance_uniform` shape {acceptance_uniform.shape} must match the scored positions {accept_prob.shape}."
            )
        accepted = (jax.lax.stop_gradient(acceptance_uniform.astype(jnp.float32)) < accept_prob).astype(jnp.float32)
    elif rng is not None:
        accepted = (jax.random.uniform(rng, accept_prob.shape, jnp.float32) < accept_prob).astype(jnp.float32)
    else:
        raise ValueError("trust_region_distillation_loss needs `rng`, `acceptance_mask` or `acceptance_uniform`.")

    pg = jax.lax.stop_gradient(s_lp - t_lp) * s_lp
    lt = stats["topk_teacher_logp"]
    ls = stats["topk_student_logp"]
    vocab = student_projection.layout(h_s.reshape(-1, h_s.shape[-1]))[0]
    if add_tail and min(int(top_k), vocab) < vocab:
        topk_xent, topk_ent = topk_xent_entropy(lt, ls, add_tail=True, beta=0.0)
        topk_kl = topk_xent - topk_ent
    else:
        topk_kl = jnp.sum(jnp.exp(lt) * (lt - ls), axis=-1)
    norm = jnp.maximum(jnp.sum(mask), jnp.float32(1.0))
    total_loss = jnp.float32(alpha) * _masked_mean(accepted * pg + (1.0 - accepted) * topk_kl, mask, norm)
    return total_loss, {
        "kl_loss": _masked_mean(jax.lax.stop_gradient(s_lp - t_lp), mask, norm),
        "acceptance_rate": _masked_mean(accepted, mask, norm),
        "accepted_pg_loss": _masked_mean(accepted * pg, mask, norm),
        "rejected_topk_kl": _masked_mean((1.0 - accepted) * topk_kl, mask, norm),
    }


# ---------------------------------------------------------------------------
# Section 3: Forward, Auxiliary Losses & SPMD Step Runner
# ---------------------------------------------------------------------------


def prepare_distillation_call_kwargs(
    model: tp.Any,
    batch: collections.abc.Mapping[str, tp.Any],
    *,
    apply_lm_head: bool | None = None,
    output_hidden_states: bool = False,
    output_attentions: bool = False,
    extra_drop_keys: collections.abc.Iterable[str] = (),
    use_dunder_call: bool = False,
) -> dict[str, tp.Any]:
    """Strip non-model keys, add optional flags, filter & sanitize kwargs for a model forward."""
    drop = set(_NON_MODEL_BATCH_KEYS) | set(extra_drop_keys)
    call_kwargs = {k: v for k, v in batch.items() if k not in drop}
    if apply_lm_head is not None:
        call_kwargs["apply_lm_head"] = apply_lm_head
    if output_hidden_states:
        call_kwargs["output_hidden_states"] = True
    if output_attentions:
        call_kwargs["output_attentions"] = True
    target = model.__call__ if use_dunder_call else getattr(model, "forward", model)
    return sanitize_model_call_kwargs(filter_kwargs_for_callable(target, call_kwargs))


def _collect_distillation_outputs(
    outputs: tp.Any,
    model: tp.Any | None,
    *,
    use_chunked: bool,
    request_hidden_states: bool,
    request_attentions: bool,
    include_aux_loss: bool,
) -> dict[str, tp.Any]:
    res: dict[str, tp.Any] = {}
    if include_aux_loss and (aux_loss := getattr(outputs, "aux_loss", None)) is not None:
        res["aux_loss"] = aux_loss
    if use_chunked:
        res["hidden_for_kl"] = outputs.last_hidden_state
    else:
        logits = getattr(outputs, "logits", None)
        if logits is None and model is not None:
            raise TypeError(f"{type(model).__name__} did not return logits for distillation.")
        res["logits"] = logits
    if request_hidden_states and (hs := getattr(outputs, "hidden_states", None)) is not None:
        res["hidden_states"] = tuple(hs)
    if request_attentions and (att := getattr(outputs, "attentions", None)) is not None:
        res["attentions"] = tuple(att)
    return res


def distillation_forward_outputs(
    model: tp.Any,
    batch: collections.abc.Mapping[str, jax.Array],
    *,
    use_chunked: bool = False,
    request_hidden_states: bool = False,
    request_attentions: bool = False,
) -> dict[str, tp.Any]:
    """Run ``model`` on ``batch`` and collect logits / hidden_for_kl / hidden_states / attentions / aux_loss."""
    kw = prepare_distillation_call_kwargs(
        model,
        batch,
        apply_lm_head=(False if use_chunked else None),
        output_hidden_states=request_hidden_states,
        output_attentions=request_attentions,
    )
    return _collect_distillation_outputs(
        model(**kw),
        model,
        use_chunked=use_chunked,
        request_hidden_states=request_hidden_states,
        request_attentions=request_attentions,
        include_aux_loss=True,
    )


def run_frozen_teacher_forward(
    teacher_state: EasyDeLState,
    batch: collections.abc.Mapping[str, tp.Any],
    *,
    use_chunked: bool = False,
    request_hidden_states: bool = False,
    request_attentions: bool = False,
    teacher_matched_compilation: bool = False,
    bypass_loop: bool = False,
    use_dunder_call: bool = False,
) -> dict[str, tp.Any]:
    """Run a frozen teacher forward (returning precomputed cache keys if present, else rematerialized/VJP-matched)."""
    precomputed: dict[str, tp.Any] = {}
    if use_chunked:
        if (t_h := batch.get("_teacher_hidden_for_kl", batch.get("teacher_hidden_for_kl"))) is not None:
            precomputed["hidden_for_kl"] = jax.lax.stop_gradient(t_h)
    elif (t_l := batch.get("_teacher_logits", batch.get("teacher_logits"))) is not None:
        precomputed["logits"] = jax.lax.stop_gradient(t_l)
    if precomputed:
        if (
            request_hidden_states
            and (t_hs := batch.get("_teacher_hidden_states", batch.get("teacher_hidden_states"))) is not None
        ):
            precomputed["hidden_states"] = stop_gradient_tree(tuple(t_hs))
        if (
            request_attentions
            and (t_at := batch.get("_teacher_attentions", batch.get("teacher_attentions"))) is not None
        ):
            precomputed["attentions"] = stop_gradient_tree(tuple(t_at))
        return precomputed

    teacher_kw = prepare_distillation_call_kwargs(
        teacher_state.model,
        batch,
        apply_lm_head=(False if use_chunked else None),
        output_hidden_states=request_hidden_states,
        output_attentions=request_attentions,
        use_dunder_call=use_dunder_call,
    )
    teacher_static_kw = {k: teacher_kw.pop(k) for k in list(teacher_kw) if not hasattr(teacher_kw[k], "shape")}

    def _run_module(t_gs, kw):
        with bypass_loop_core(True) if bypass_loop else contextlib.nullcontext():
            return _collect_distillation_outputs(
                teacher_state.merge(t_gs)(**kw, **teacher_static_kw),
                None,
                use_chunked=use_chunked,
                request_hidden_states=request_hidden_states,
                request_attentions=request_attentions,
                include_aux_loss=False,
            )

    if teacher_matched_compilation:
        primal, _unused_pullback = jax.vjp(
            lambda t_gs: _run_module(t_gs, teacher_kw), stop_gradient_tree(teacher_state.graphstate)
        )
        del _unused_pullback
        return stop_gradient_tree(primal)

    @functools.partial(jax.checkpoint, prevent_cse=True, policy=jax.checkpoint_policies.nothing_saveable)
    def _remat_fwd(kw, t_gs):
        return stop_gradient_tree(_run_module(t_gs, kw))

    return _remat_fwd(teacher_kw, stop_gradient_tree(teacher_state.graphstate))


def resolve_layer_indices(
    collection_length: int, indices: tuple[int, ...] | None, *, default_all: bool
) -> tuple[int, ...]:
    """Resolve optional (possibly negative) layer indices into positive indices."""
    if collection_length == 0:
        raise ValueError("Cannot select layers from an empty collection.")
    if not indices:
        return tuple(range(collection_length)) if default_all else (collection_length - 1,)
    resolved = []
    for idx in indices:
        r = idx if idx >= 0 else collection_length + idx
        if r < 0 or r >= collection_length:
            raise IndexError(f"Layer index {idx} is out of range for collection of length {collection_length}.")
        resolved.append(int(r))
    return tuple(resolved)


def masked_mse(values: jax.Array, targets: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Compute float32 mean squared error optionally restricted to ``mask``."""
    if values.shape != targets.shape:
        raise ValueError(f"Mismatched tensor shapes for distillation: {values.shape} vs {targets.shape}.")
    sq = jnp.square(values.astype(jnp.float32) - targets.astype(jnp.float32))
    if mask is not None:
        mask_f32 = mask.astype(jnp.float32)
        while mask_f32.ndim < sq.ndim:
            mask_f32 = mask_f32[..., None]
        mask_f32 = jnp.broadcast_to(mask_f32, sq.shape)
        return jnp.sum(sq * mask_f32) / jnp.maximum(mask_f32.sum(), 1.0)
    return jnp.sum(sq) / jnp.maximum(jnp.asarray(sq.size, dtype=jnp.float32), 1.0)


def build_attention_mask(attention_mask: jax.Array | None, *, dtype: jnp.dtype) -> jax.Array | None:
    """Expand a 2-D ``[B, L]`` padding mask into a 4-D ``[B, 1, L, L]`` attention mask."""
    if attention_mask is None:
        return None
    mask = attention_mask.astype(dtype)
    return mask[:, None, :, None] * mask[:, None, None, :]


def normalize_attention(tensor: jax.Array) -> jax.Array:
    """L1 row-normalize an attention tensor along the last axis in float32."""
    t_f32 = tensor.astype(jnp.float32)
    return (t_f32 / jnp.maximum(jnp.sum(jnp.abs(t_f32), axis=-1, keepdims=True), jnp.finfo(jnp.float32).tiny)).astype(
        tensor.dtype
    )


def compute_auxiliary_distillation_losses(
    *,
    student_hidden_states: tp.Sequence[jax.Array] | None,
    teacher_hidden_states: tp.Sequence[jax.Array] | None,
    student_attentions: tp.Sequence[jax.Array] | None,
    teacher_attentions: tp.Sequence[jax.Array] | None,
    attention_mask: jax.Array | None,
    hidden_state_weight: float,
    hidden_state_layers: tuple[int, ...] | None,
    attention_weight: float,
    attention_layers: tuple[int, ...] | None,
    attention_normalize: bool,
    dtype: jnp.dtype,
    stop_grad_teacher: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute weighted hidden-state and attention MSE auxiliary distillation terms."""
    aux_total, metrics = jnp.zeros((), dtype=dtype), {}
    for weight, s_seq, t_seq, layers, default_all, name, is_attn in (
        (
            hidden_state_weight,
            student_hidden_states,
            teacher_hidden_states,
            hidden_state_layers,
            False,
            "hidden_state_loss",
            False,
        ),
        (attention_weight, student_attentions, teacher_attentions, attention_layers, True, "attention_loss", True),
    ):
        if weight == 0.0:
            continue
        if s_seq is None or t_seq is None:
            raise ValueError(
                f"{'Attention' if is_attn else 'Hidden-state'} distillation requested but models did not return outputs."
            )
        s_idx = resolve_layer_indices(len(s_seq), layers, default_all=default_all)
        t_idx = resolve_layer_indices(len(t_seq), layers, default_all=default_all)
        if len(s_idx) != len(t_idx):
            raise ValueError(
                f"{'Attention' if is_attn else 'Hidden-state'} layer selections for student and teacher have different lengths."
            )
        mask = build_attention_mask(attention_mask, dtype=dtype) if is_attn else attention_mask
        losses = []
        for si, ti in zip(s_idx, t_idx, strict=True):
            s_v, t_v = s_seq[si], (jax.lax.stop_gradient(t_seq[ti]) if stop_grad_teacher else t_seq[ti])
            if is_attn and attention_normalize:
                s_v, t_v = normalize_attention(s_v), normalize_attention(t_v)
            losses.append(masked_mse(s_v, t_v, mask))
        val = jnp.mean(jnp.stack(losses)).astype(dtype)
        aux_total = aux_total + jnp.asarray(weight, dtype=dtype) * val
        metrics[name] = val
    return aux_total, metrics


def run_spmd_distillation_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    *,
    loss_fn: tp.Callable[[tp.Any, collections.abc.Mapping[str, jax.Array]], tuple[jax.Array, LossMetrics]],
    loss_config: LossConfig | None,
    learning_rate_fn: tp.Any,
    partition_spec: PartitionSpec | None,
    gradient_accumulation_steps: int,
    is_training: bool,
    scope_root: str,
    microbatch_weight_fn: tp.Callable | None = None,
    grad_fn: tp.Callable | None = None,
    constrain_fn: tp.Callable | None = None,
    minibatch_call_fn: tp.Callable | None = None,
    update_metrics_fn: tp.Callable | None = None,
    update_state_fn: tp.Callable | None = None,
    pre_constrained: bool = False,
    minibatch_size_override: int | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Shared SPMD train/eval step driver (batch sharding, GA minibatch_call, optimizer update)."""
    _constrain = constrain_fn or with_sharding_constraint
    _minibatch_call = minibatch_call_fn or minibatch_call
    _update_metrics = update_metrics_fn or update_metrics
    _update_state = update_state_fn or update_state_respectfully

    if not pre_constrained:
        with jax.named_scope(scope_root + "/prepare_batch"):
            _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
                batch=batch,
                gradient_accumulation_steps=gradient_accumulation_steps if is_training else 1,
                batch_partition_spec=partition_spec,
            )
            batch = _constrain(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True)
    else:
        minibatch_size = int(minibatch_size_override or 1)

    if is_training:
        with jax.named_scope(scope_root + "/grad_and_minibatch"):
            gradients, metrics = _minibatch_call(
                state=state,
                batch=batch,
                minibatch_size=minibatch_size,
                grad_fn=grad_fn if grad_fn is not None else jax.value_and_grad(loss_fn, has_aux=True),
                microbatch_weight_fn=microbatch_weight_fn if gradient_accumulation_steps > 1 else None,
            )
        with jax.named_scope(scope_root + "/update_state"):
            state = _update_state(
                state=state,
                gradients=gradients,
                loss_config=loss_config,
                metrics=_update_metrics(
                    metrics=metrics, learning_rate_fn=learning_rate_fn, step=state.step, gradients=gradients
                ),
            )
        return state, metrics

    with jax.named_scope(scope_root + "/eval_call"):
        _, metrics = loss_fn(tree=state.graphstate, minibatch=batch)
    return metrics


# ---------------------------------------------------------------------------
# Section 4: Orthogonal TeacherProvider x SequenceProvider Trainer Mixins
# ---------------------------------------------------------------------------


def selector_matching_graphstate(reference_graphstate: tp.Any) -> tp.Any:
    """Return a SpectraX selector predicate matching ``reference_graphstate``'s exact leaves."""
    if callable(paths_fn := getattr(reference_graphstate, "paths", None)):
        selected = frozenset(paths_fn())
        return lambda variable, path: (getattr(variable, "kind", None), path) in selected
    if hasattr(reference_graphstate, "items"):
        selected_keys = {(collection, path) for collection, path, _ in reference_graphstate.items()}
        return lambda variable, path: (variable.kind, path) in selected_keys
    return None


def strip_reward_state_optimizers(reward_funcs: tp.Any) -> tp.Any:
    """Drop optimizer state from any ``EasyDeLState`` inside ``reward_funcs``."""
    if reward_funcs is None:
        return None
    if isinstance(reward_funcs, collections.abc.Sequence) and not isinstance(reward_funcs, (str, bytes)):
        return [drop_optimizer_state(rf) if isinstance(rf, EasyDeLState) else rf for rf in reward_funcs]
    return drop_optimizer_state(reward_funcs) if isinstance(reward_funcs, EasyDeLState) else reward_funcs


def resolve_tokenizer_pad_value(processing_class: tp.Any, *, set_pad_to_eos: bool = True) -> int:
    """Optionally align ``pad_token = eos_token`` and return the integer pad token id (default 0)."""
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    if set_pad_to_eos and getattr(tokenizer, "pad_token", None) is None and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = getattr(processing_class, "pad_token_id", None)
    if pad_id is None and hasattr(processing_class, "tokenizer"):
        pad_id = getattr(processing_class.tokenizer, "pad_token_id", None)
    return 0 if pad_id is None else int(pad_id)


def prepare_student_and_teacher_states(
    *,
    trainer: tp.Any,
    arguments: tp.Any,
    student_model: EasyDeLBaseModule | EasyDeLState | None,
    teacher_model: EasyDeLBaseModule | EasyDeLState | None,
    trainer_name: str,
    require_teacher: bool = True,
    always_disable_teacher_dropout: bool = True,
    share_esurge_scope: bool = True,
) -> tuple[EasyDeLState, EasyDeLState | None]:
    """Validate and convert student/teacher inputs into prepared ``EasyDeLState``s."""
    if isinstance(student_model, str):
        reject_string_model_id(student_model, role="student model")
    if student_model is None:
        raise ValueError(f"`student_model` must be provided for {trainer_name}.")
    if isinstance(teacher_model, str):
        reject_string_model_id(teacher_model, role="teacher model")
    if require_teacher and teacher_model is None:
        raise ValueError(f"`teacher_model` must be provided for {trainer_name}.")

    if not isinstance(student_model, EasyDeLState):
        student_model = student_model.to_state(trainable_selector=arguments.trainable_selector)
    if getattr(arguments, "disable_dropout", False):
        student_model = disable_state_dropout(student_model)

    teacher_state: EasyDeLState | None = None
    if teacher_model is not None:
        if not isinstance(teacher_model, EasyDeLState):
            teacher_model.eval()
            teacher_model = teacher_model.to_state()
        if always_disable_teacher_dropout or getattr(arguments, "disable_dropout", False):
            teacher_model = disable_state_dropout(teacher_model)
        teacher_state = drop_optimizer_state(teacher_model)
        if share_esurge_scope and hasattr(trainer, "_share_esurge_cache_scope_if_compatible"):
            teacher_state = trainer._share_esurge_cache_scope_if_compatible(teacher_state, primary_state=student_model)
    return student_model, teacher_state


def compile_ref_logps_scorer(
    ref_state: EasyDeLState,
    *,
    arguments: tp.Any,
    mesh: tp.Any,
    empty_sharding: tp.Any,
    compile_fn: tp.Callable = compile_trainer_step,
) -> tp.Callable:
    """Compile a frozen-reference per-token log-probability scorer (shared by SDPO)."""
    ref_graphdef = ref_state.graphdef

    def _compute(graphtree, graphother, ids, mask, prompt_length: int):
        graphtree = stop_gradient_tree(graphtree)
        graphother = stop_gradient_tree(graphother)
        apply = spx.bind(ref_graphdef, graphtree.merge(graphother, copy=False))
        with apply.mesh:
            ids = with_sharding_constraint(ids, arguments.step_partition_spec, mesh=apply.mesh, ignore_mpmd=True)
            mask = with_sharding_constraint(mask, arguments.step_partition_spec, mesh=apply.mesh, ignore_mpmd=True)
            return get_per_token_logps(
                apply, ids, mask, int(prompt_length), logprob_vocab_chunk_size=arguments.logprob_vocab_chunk_size
            )

    compiled = compile_fn(
        _compute,
        mesh=mesh,
        static_argnums=(4,),
        in_shardings=(ref_state.shardings.graphstate, ref_state.shardings.graphother, empty_sharding, empty_sharding),
        out_shardings=empty_sharding,
    )

    def _call(graphtree, graphother, ids, mask, prompt_length: int | None = None):
        return compiled(
            graphtree,
            graphother,
            ids,
            mask,
            arguments.max_prompt_length if prompt_length is None else int(prompt_length),
        )

    return _call


def tokenize_with_padding_side(
    processing_class: tp.Any,
    texts: list[str],
    *,
    max_length: int,
    padding_side: tp.Literal["left", "right"],
    truncation_side: tp.Literal["left", "right"] | None = None,
    add_special_tokens: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize ``texts`` with explicit ``padding_side`` (and optional ``truncation_side``)."""
    call_kwargs: dict[str, tp.Any] = {
        "add_special_tokens": add_special_tokens,
        "max_length": int(max_length),
        "truncation": True,
        "padding": "max_length",
        "padding_side": padding_side,
        "return_tensors": "np",
    }
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    had_ts = truncation_side is not None and hasattr(tokenizer, "truncation_side")
    prev_ts = getattr(tokenizer, "truncation_side", None) if had_ts else None
    if had_ts:
        tokenizer.truncation_side = truncation_side
    try:
        try:
            encoded = processing_class(texts, **call_kwargs)
        except TypeError:
            call_kwargs.pop("padding_side", None)
            had_ps, prev = hasattr(tokenizer, "padding_side"), getattr(tokenizer, "padding_side", None)
            if had_ps:
                tokenizer.padding_side = padding_side
            try:
                encoded = processing_class(texts, **call_kwargs)
            finally:
                if had_ps:
                    tokenizer.padding_side = prev
    finally:
        if had_ts:
            tokenizer.truncation_side = prev_ts
    return np.array(encoded["input_ids"], copy=True), np.array(encoded["attention_mask"], copy=True)


def mask_truncated_completion_rows(
    completion_ids: jax.Array, completion_mask: jax.Array, eos_token_id: tp.Any, finish_reasons: tp.Any = None
) -> jax.Array:
    """Zero out completion rows that did not terminate cleanly with EOS or hit ``finish_reason='length'``."""
    from ._shared.rollout_consistency import match_array_sharding

    eos_tokens = match_array_sharding(completion_ids, np.asarray(eos_token_id).reshape(-1))
    active_counts = jnp.sum(completion_mask > 0, axis=1)
    last_tok = jnp.take_along_axis(completion_ids, jnp.maximum(active_counts - 1, 0)[:, None], axis=1).squeeze(-1)
    keep = (active_counts > 0) & jnp.isin(last_tok, eos_tokens)
    if isinstance(finish_reasons, (list, tuple)) and len(finish_reasons) == int(completion_ids.shape[0]):
        keep = keep & match_array_sharding(
            completion_ids, [str(r or "").lower() != "length" for r in finish_reasons], dtype=np.bool_
        )
    return completion_mask * keep[:, None].astype(completion_mask.dtype)


def build_rollout_completion_batch(
    trainer: tp.Any,
    *,
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    completion_ids: jax.Array,
    rollout_completion_mask: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Intersect completion mask, expand prompts by generation factor, and concatenate full sequences."""
    completion_mask = trainer._make_attn_mask(completion_ids)
    if rollout_completion_mask is not None:
        completion_mask = completion_mask * rollout_completion_mask.astype(completion_mask.dtype)
    gen_factor = max(completion_ids.shape[0] // max(prompt_mask.shape[0], 1), 1)
    exp_pids = prompt_ids.repeat(gen_factor, 0) if gen_factor > 1 else prompt_ids
    exp_pmask = prompt_mask.repeat(gen_factor, 0) if gen_factor > 1 else prompt_mask
    return (
        exp_pids,
        exp_pmask,
        completion_mask,
        jnp.concatenate([exp_pids, completion_ids], axis=1),
        jnp.concatenate([exp_pmask, completion_mask], axis=1),
        jnp.concatenate([jnp.zeros_like(exp_pmask), completion_mask], axis=1),
    )


class DistillationTeacherMixin:
    """Shared frozen-teacher plumbing: extra args, eval overrides, eSurge scope, and step-pair compilation."""

    _step_takes_teacher_state: tp.ClassVar[bool] = True
    teacher_state: EasyDeLState | None

    @property
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        return (self.teacher_state,) if self._step_takes_teacher_state else ()

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        if not self._step_takes_teacher_state:
            return ()
        if (eval_t := getattr(self, "_eval_teacher_state", None)) is not None:
            return (eval_t,)
        teacher_state, gdef = self.teacher_state, getattr(self, "_eval_teacher_graphdef", None)
        return (
            teacher_state.replace(graphdef=gdef) if (gdef is not None and teacher_state is not None) else teacher_state,
        )

    def _configure_eval_config_override(self):
        super()._configure_eval_config_override()
        self._eval_teacher_graphdef = None
        self._eval_teacher_state = None
        overrides = getattr(self.arguments, "eval_config_overrides", None)
        if self._eval_graphdef is not None and overrides and self.teacher_state is not None:
            gdef = self._build_config_override_graphdef(
                model=self.teacher_state.model,
                overrides=overrides,
                reference_graphstate=self.teacher_state.graphstate,
                trainable_selector=selector_matching_graphstate(self.teacher_state.graphstate),
                label="eval_config_overrides (teacher)",
                eval_mode=True,
            )
            self._eval_teacher_graphdef = gdef
            self._eval_teacher_state = self.teacher_state.replace(graphdef=gdef)

    def _sync_teacher_esurge_scope(self) -> None:
        if getattr(self, "teacher_state", None) is not None:
            self.teacher_state = self._share_esurge_cache_scope_if_compatible(
                self.teacher_state, primary_state=self.model_state
            )

    def _compile_distillation_step_pair(
        self,
        step_fn: tp.Callable,
        *,
        train_static_args: tuple[tp.Any, ...],
        eval_static_args: tuple[tp.Any, ...],
        include_teacher_sharding: bool = True,
        stamp_static_argnums: bool = False,
        record_teacher_flops: bool = False,
        compile_fn: tp.Callable = compile_trainer_step,
        replicated_sharding_fn: tp.Callable = replicated_named_sharding,
    ) -> TrainerConfigureFunctionOutput:
        """Compile train + eval distillation steps with consistent tracing, shardings, and FLOPs accounting."""
        mesh = self.model.mesh
        empty_sharding = replicated_sharding_fn(mesh)
        self._train_shared_fn_static_args = train_static_args
        self._eval_shared_fn_static_args = eval_static_args

        static_offset = 3 if include_teacher_sharding else 2
        static_argnums = tuple(range(static_offset, static_offset + len(train_static_args)))
        train_in = (
            (self.state_shardings, empty_sharding, self.teacher_state.shardings)
            if include_teacher_sharding
            else (self.state_shardings, empty_sharding)
        )
        eval_in = (
            (self.eval_state_shardings, empty_sharding, self._eval_shared_fn_extra_args[0].shardings)
            if include_teacher_sharding
            else (self.eval_state_shardings, empty_sharding)
        )

        self._runtime_trace("train.compile_wrapper.begin")
        train_step = compile_fn(
            step_fn,
            in_shardings=train_in,
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=static_argnums,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("train.compile_wrapper.end")

        self._runtime_trace("eval.compile_wrapper.begin")
        eval_step = compile_fn(
            step_fn,
            in_shardings=eval_in,
            out_shardings=empty_sharding,
            static_argnums=static_argnums,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("eval.compile_wrapper.end")

        if stamp_static_argnums:
            train_step.static_argnums_ = eval_step.static_argnums_ = static_argnums
        if record_teacher_flops and getattr(self, "teacher_state", None) is not None:
            self._extra_forward_flops_per_token = self.teacher_state.model.flops_per_token(
                include_loss=True, include_backward=False
            )
            self._extra_backward_flops_per_token = 0.0

        self.arguments.ensure_checkpoint_path()
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=train_step,
            sharded_evaluation_step_function=eval_step,
            mesh=mesh,
            checkpoint_manager=self.arguments.get_streaming_checkpointer(),
        )


class PromptDistillationMixin(DistillationTeacherMixin):
    """Shared prompt-only dataset & collator plumbing for OPD, SparseDistillation, and SeqKD."""

    _preprocess_deepcopy_tokenizer: tp.ClassVar[bool] = False
    _preprocess_pass_tools: tp.ClassVar[bool] = False

    def _is_pretokenized(self) -> bool:
        if self._train_source is None:
            return False
        try:
            return "input_ids" in next(iter(self._train_source.open_shard(self._train_source.shard_names[0])))
        except (StopIteration, IndexError):
            return False

    def _get_preprocess_transform(self) -> GRPOPreprocessTransform | None:
        if self._is_pretokenized():
            return None
        kwargs: dict[str, tp.Any] = {
            "tokenizer": deepcopy(self.processing_class)
            if self._preprocess_deepcopy_tokenizer
            else self.processing_class,
            "max_prompt_length": self.arguments.max_prompt_length,
            "skip_apply_chat_template": self.arguments.skip_apply_chat_template,
        }
        if self._preprocess_pass_tools:
            kwargs["tools"] = getattr(self.arguments, "tools", None)
        return GRPOPreprocessTransform(**kwargs)

    def create_grain_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        del max_sequence_length, truncation_mode
        from .utils import GRPODataCollatorGrain

        return GRPODataCollatorGrain(max_prompt_length=self.arguments.max_prompt_length, pad_token_id=self.padding_value)

    def create_tfds_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        del max_sequence_length, truncation_mode
        from .utils import GRPODataCollatorTFDS

        return GRPODataCollatorTFDS(max_prompt_length=self.arguments.max_prompt_length, pad_token_id=self.padding_value)


def resolve_distillation_ste(arguments: tp.Any, resolver: tp.Callable = resolve_straight_through_emulator):
    """Resolve the quantization straight-through emulator from trainer ``arguments``."""
    return resolver(
        quantization_mode=arguments.quantization_mode,
        quantization_group_size=arguments.quantization_group_size,
        quantization_bits=arguments.quantization_bits,
        tensor_straight_through=arguments.tensor_straight_through,
        straight_through_emulator=arguments.straight_through_emulator,
    )


__all__ = (
    "DistillationTeacherMixin",
    "FullVocabProjection",
    "Projection",
    "PromptDistillationMixin",
    "VocabChunkedProjection",
    "build_attention_mask",
    "build_distillation_projections",
    "build_mask_and_labels",
    "build_rollout_completion_batch",
    "compile_ref_logps_scorer",
    "compute_auxiliary_distillation_losses",
    "compute_distillation_token_mass",
    "compute_z_loss",
    "distillation_forward_outputs",
    "fused_kl_vocab_parallel",
    "mask_truncated_completion_rows",
    "masked_mse",
    "normalize_attention",
    "pad_leading",
    "per_token_divergence_and_entropy",
    "per_token_gjsd",
    "per_token_kl_and_entropy",
    "per_token_reverse_kl",
    "per_token_topk_xent",
    "per_token_topk_xent_from_cache",
    "prepare_distillation_call_kwargs",
    "prepare_student_and_teacher_states",
    "resolve_distillation_ste",
    "resolve_kl_direction",
    "resolve_layer_indices",
    "resolve_tokenizer_pad_value",
    "resolve_vocab_chunked_projection",
    "resolve_vocab_parallel_mesh",
    "resolve_vp_specs",
    "run_frozen_teacher_forward",
    "run_kl_with_cakld",
    "run_spmd_distillation_step",
    "selector_matching_graphstate",
    "streamed_distillation_loss",
    "strip_reward_state_optimizers",
    "tokenize_with_padding_side",
    "topk_xent_entropy",
    "trust_region_distillation_loss",
    "validate_divergence_selectors",
    "vocab_parallel_partition_manager",
    "vp_leading_pads",
    "weighted_loss_mask",
)
