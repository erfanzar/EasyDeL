"""Shared fused-divergence dispatch for offline and generalized distillation."""

import typing as tp

import jax
from ejkernel.modules.operations import fused_kl_divergence
from jax import numpy as jnp
from jax.sharding import PartitionSpec


def resolve_kl_direction(beta: float | None) -> str:
    """Resolve the EasyDeL/TRL beta convention to a fused-KL direction.

    Args:
        beta: None or nonpositive selects forward KL; values at least one
            select reverse KL; intermediate values select generalized JSD.

    Returns:
        The fused-kernel direction name.
    """
    if beta is None or beta <= 0.0:
        return "forward"
    if beta >= 1.0:
        return "reverse"
    return "jsd"


def topk_xent_entropy(
    top_teacher_log_probs: jax.Array,
    top_student_log_probs: jax.Array,
    *,
    add_tail: bool,
    beta: float | None,
) -> tuple[jax.Array, jax.Array]:
    """Reduce teacher-selected log probabilities identically for dense and streamed KD.

    The default returns cross entropy and teacher entropy. Explicit divergence
    selectors return the selected divergence and zero, so subtracting the
    second component always yields the requested objective.
    """
    if top_teacher_log_probs.shape[-1] == 1 and not add_tail:
        raise ValueError("A singleton loss_top_k support requires loss_add_tail=True.")
    if add_tail:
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
    """Compute fused KL, padding token axes for vocab-parallel shard divisibility.

    Args:
        student_logits: Student logits with vocabulary on the last axis.
        teacher_logits: Frozen teacher logits of matching shape.
        weights: Optional token weights.
        direction: Forward, reverse, or JSD divergence.
        temperature: Softmax temperature.
        beta: Generalized-JSD mixture coefficient.
        return_teacher_entropy: Whether to return the teacher entropy split.
        mesh: Optional tensor-parallel mesh.
        logit_spec: Partition spec for logits on the mesh.
        token_spec: Partition spec for token weights on the mesh.
        platform: Kernel platform for the non-parallel path.

    Returns:
        Fused divergence output with a scalar masked-mean loss.
    """
    kwargs = {}
    if mesh is not None:
        pads = []
        for index, size in enumerate(student_logits.shape[:-1]):
            axes = token_spec[index] if index < len(token_spec) else None
            axes = axes if isinstance(axes, tuple) else (() if axes is None else (axes,))
            multiple = 1
            for axis in axes:
                multiple *= mesh.shape[axis]
            pads.append((-size) % multiple)
        if any(pads):
            if weights is None:
                weights = jnp.ones(student_logits.shape[:-1], dtype=jnp.float32)
            token_padding = tuple((0, pad) for pad in pads)
            student_logits = jnp.pad(student_logits, (*token_padding, (0, 0)))
            teacher_logits = jnp.pad(teacher_logits, (*token_padding, (0, 0)))
            weights = jnp.pad(weights, token_padding)
        kwargs = {
            "mesh": mesh,
            "in_specs": (logit_spec, logit_spec, token_spec),
            "out_specs": PartitionSpec(),
        }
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
