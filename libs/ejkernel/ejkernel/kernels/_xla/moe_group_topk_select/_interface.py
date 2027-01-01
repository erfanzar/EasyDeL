# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Portable XLA reference and registry entry (priority 0) for MoE group top-k expert selection."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from ..._registry import Backend, Platform, kernel_registry

SUPPORTED_SCORE_FNS = frozenset({"sigmoid", "softmax", "none"})
SUPPORTED_GROUP_SCORES = frozenset({"topk_sum", "max"})


def validate_moe_group_topk_select_args(
    gate_logits,
    e_score_correction_bias,
    *,
    k=1,
    score_fn="sigmoid",
    n_group=1,
    topk_group=1,
    group_topk_k=2,
    group_score="topk_sum",
) -> tuple[int, int, int, int, int, int, int]:
    """Validate shapes/params and return ``(tokens, experts, k, ng, tg, gk, bias_mode)``."""
    if gate_logits.ndim != 2:
        raise ValueError(f"gate_logits must be 2D (tokens, experts), got {gate_logits.shape}.")
    tok, exp = map(int, gate_logits.shape)
    ki, ng, tg, gk = int(k), int(n_group), int(topk_group), int(group_topk_k)
    if exp <= 0 or not (1 <= ki <= exp) or score_fn not in SUPPORTED_SCORE_FNS:
        raise ValueError(f"invalid experts={exp}, k={ki}, score_fn={score_fn!r}")
    if ng <= 0 or exp % ng != 0 or tg <= 0 or gk <= 0 or (ng > 1 and group_score not in SUPPORTED_GROUP_SCORES):
        raise ValueError(f"invalid group args ng={ng}, tg={tg}, gk={gk}, score={group_score!r} for exp={exp}")
    bm = 0
    if e_score_correction_bias is not None:
        bsh = tuple(map(int, e_score_correction_bias.shape))
        bm = 1 if bsh in ((exp,), (1, exp)) else (2 if bsh == (tok, exp) else -1)
        if bm < 0:
            raise ValueError(f"invalid e_score_correction_bias shape {bsh} for ({tok}, {exp}).")
    return tok, exp, ki, ng, tg, gk, bm


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _norm_w(weights: jax.Array, eps: float) -> jax.Array:
    mass = jnp.sum(weights, axis=-1, keepdims=True)
    return weights / jnp.where(mass == 0, 1.0, mass + eps)


@_norm_w.defjvp
def _norm_w_jvp(eps: float, primals, tangents):
    (w,), (dw,) = primals, tangents
    mass = jnp.sum(w, axis=-1, keepdims=True)
    denom, norm = jnp.where(mass == 0, 1.0, mass + eps), _norm_w(w, eps)
    dm = jnp.where(mass == 0, 0.0, jnp.sum(dw, axis=-1, keepdims=True))
    return norm, (dw - norm * dm) / denom


@kernel_registry.register("moe_group_topk_select", Platform.XLA, Backend.ANY, priority=0)
def moe_group_topk_select_xla(
    gate_logits,
    e_score_correction_bias=None,
    *,
    norm_topk_prob=True,
    routed_scaling_factor=1.0,
    norm_eps=1e-20,
    num_warps=None,
    **kw,
) -> tuple[jax.Array, jax.Array]:
    """Portable XLA reference implementation of MoE group top-k routing."""
    _ = num_warps
    score_fn, group_score = kw.get("score_fn", "sigmoid"), kw.get("group_score", "topk_sum")
    tok, exp, ki, ng, tg, gk, _ = validate_moe_group_topk_select_args(gate_logits, e_score_correction_bias, **kw)
    lf = gate_logits.astype(jnp.float32)
    sc = jax.nn.sigmoid(lf) if score_fn == "sigmoid" else (jax.nn.softmax(lf, axis=-1) if score_fn == "softmax" else lf)
    ch = (
        sc
        if e_score_correction_bias is None
        else sc + jax.lax.stop_gradient(e_score_correction_bias.astype(jnp.float32))
    )
    elig = None
    if ng > 1 and tg < ng:
        gs = exp // ng
        grp = ch.reshape(tok, ng, gs)
        gsc = jnp.max(grp, axis=-1) if group_score == "max" else jnp.sum(jax.lax.top_k(grp, k=min(gk, gs))[0], axis=-1)
        ids = jnp.broadcast_to(jnp.arange(ng, dtype=jnp.int32), gsc.shape)
        gidx = jax.lax.sort_key_val(-gsc, ids, dimension=-1, is_stable=True)[1][:, : min(tg, ng)]
        elig = jnp.repeat(jnp.sum(jax.nn.one_hot(gidx, ng, dtype=jnp.float32), axis=1) > 0, gs, axis=1)
        ch = jnp.where(elig, ch, -jnp.inf)
    idx = jax.lax.top_k(jnp.maximum(ch, jnp.finfo(jnp.float32).min), k=ki)[1].astype(jnp.int32)
    w = jnp.take_along_axis(sc if elig is None else jnp.where(elig, sc, jnp.zeros((), jnp.float32)), idx, axis=-1)
    w = _norm_w(w, float(norm_eps)) if norm_topk_prob else w
    return w * float(routed_scaling_factor), idx


moe_group_topk_select = moe_group_topk_select_xla
__all__ = (
    "SUPPORTED_GROUP_SCORES",
    "SUPPORTED_SCORE_FNS",
    "moe_group_topk_select",
    "moe_group_topk_select_xla",
    "validate_moe_group_topk_select_args",
)
