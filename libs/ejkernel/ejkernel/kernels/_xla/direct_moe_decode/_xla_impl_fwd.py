# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""XLA reference implementation for direct-indexed zero-permute MoE decode."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array

SUPPORTED_ACTIVATIONS = frozenset({"relu2", "silu", "gelu", "swiglu", "geglu", "clamped_swiglu"})
GATED_ACTIVATIONS = frozenset({"swiglu", "geglu", "clamped_swiglu"})


def normalize_activation(activation: str) -> str:
    """Validate and canonicalize a direct MoE decode activation name.

    Args:
        activation: Activation identifier (``"relu2"``, ``"silu"``, ``"gelu"``,
            ``"swiglu"``, ``"geglu"``, or ``"clamped_swiglu"``).

    Returns:
        Lowercase canonical activation string.

    Raises:
        ValueError: If ``activation`` is not one of the supported names.
    """
    canonical = str(activation).strip().lower()
    if canonical not in SUPPORTED_ACTIVATIONS:
        supported = ", ".join(sorted(SUPPORTED_ACTIVATIONS))
        raise ValueError(f"Unsupported activation {activation!r} for direct_moe_decode; expected one of: {supported}.")
    return canonical


def validate_direct_moe_decode_shapes(
    x: Array,
    topk_ids: Array,
    topk_weights: Array,
    w_up: Array,
    w_down: Array,
    *,
    activation: str,
    act_limit: float | None = None,
    w_gate: Array | None = None,
    w_gate_bias: Array | None = None,
    w_up_bias: Array | None,
    w_down_bias: Array | None,
    transpose_weights: bool,
) -> tuple[int, int, int, int, int, int, str]:
    """Validate shapes and return ``(tokens, hidden, k, experts, n_up, inter, canonical_act)``."""
    canonical = normalize_activation(activation)
    if canonical == "clamped_swiglu":
        if act_limit is None:
            raise ValueError("activation='clamped_swiglu' requires a positive finite act_limit.")
        limit_f = float(act_limit)
        if not math.isfinite(limit_f) or limit_f <= 0.0:
            raise ValueError(
                f"act_limit for activation='clamped_swiglu' must be positive and finite, got {act_limit!r}."
            )
    elif act_limit is not None:
        raise ValueError(
            f"act_limit is only supported for activation='clamped_swiglu', got activation={canonical!r}, "
            f"act_limit={act_limit!r}."
        )

    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (tokens, hidden), got shape {x.shape}.")
    if topk_ids.ndim != 2:
        raise ValueError(f"topk_ids must be 2-D (tokens, k), got shape {topk_ids.shape}.")
    if topk_weights.ndim != 2:
        raise ValueError(f"topk_weights must be 2-D (tokens, k), got shape {topk_weights.shape}.")
    if w_up.ndim != 3:
        raise ValueError(f"w_up must be 3-D, got shape {w_up.shape}.")
    if w_down.ndim != 3:
        raise ValueError(f"w_down must be 3-D, got shape {w_down.shape}.")

    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    k = int(topk_ids.shape[1])
    if topk_ids.shape != (tokens, k) or topk_weights.shape != (tokens, k):
        raise ValueError(
            f"topk_ids {topk_ids.shape} and topk_weights {topk_weights.shape} must match (tokens={tokens}, k={k})."
        )

    experts = int(w_up.shape[0])
    if int(w_down.shape[0]) != experts:
        raise ValueError(f"Expert count mismatch: w_up has {experts}, w_down has {w_down.shape[0]}.")

    if transpose_weights:
        n_up, w_up_h = int(w_up.shape[1]), int(w_up.shape[2])
        w_down_h, inter = int(w_down.shape[1]), int(w_down.shape[2])
    else:
        w_up_h, n_up = int(w_up.shape[1]), int(w_up.shape[2])
        inter, w_down_h = int(w_down.shape[1]), int(w_down.shape[2])

    if w_up_h != hidden or w_down_h != hidden:
        raise ValueError(
            f"Hidden size mismatch: x has {hidden}, w_up has {w_up_h}, w_down has {w_down_h} "
            f"(transpose_weights={transpose_weights})."
        )

    if w_gate is not None:
        if canonical not in GATED_ACTIVATIONS:
            raise ValueError(f"Separate w_gate is only valid for gated activations, got activation={canonical!r}.")
        if w_gate.ndim != 3 or tuple(int(d) for d in w_gate.shape) != tuple(int(d) for d in w_up.shape):
            raise ValueError(f"w_gate must match w_up shape {w_up.shape}, got {w_gate.shape}.")
        expected_n_up = inter
    else:
        if w_gate_bias is not None:
            raise ValueError("w_gate_bias requires w_gate to be provided.")
        expected_n_up = 2 * inter if canonical in GATED_ACTIVATIONS else inter

    if n_up != expected_n_up:
        raise ValueError(f"Activation {canonical!r} expects n_up={expected_n_up} for inter={inter}, got n_up={n_up}.")

    if w_gate_bias is not None and tuple(int(d) for d in w_gate_bias.shape) != (experts, inter):
        raise ValueError(f"w_gate_bias must have shape ({experts}, {inter}), got {w_gate_bias.shape}.")
    if w_up_bias is not None and tuple(int(d) for d in w_up_bias.shape) != (experts, n_up):
        raise ValueError(f"w_up_bias must have shape ({experts}, {n_up}), got {w_up_bias.shape}.")
    if w_down_bias is not None and tuple(int(d) for d in w_down_bias.shape) != (experts, hidden):
        raise ValueError(f"w_down_bias must have shape ({experts}, {hidden}), got {w_down_bias.shape}.")

    return tokens, hidden, k, experts, n_up, inter, canonical


def _apply_gated_activation_fp32(
    gate: Array,
    up: Array,
    activation: str,
    *,
    act_limit: float | None = None,
) -> Array:
    """Apply supported gated activation to ``(gate, up)`` in float32."""
    if activation == "swiglu":
        return jax.nn.silu(gate) * up
    if activation == "clamped_swiglu":
        if act_limit is None:
            raise ValueError("activation='clamped_swiglu' requires act_limit.")
        limit = float(act_limit)
        gate_c = jnp.minimum(gate, limit)
        up_c = jnp.clip(up, -limit, limit)
        return jax.nn.silu(gate_c) * up_c
    if activation == "geglu":
        return jax.nn.gelu(gate, approximate=True) * up
    raise ValueError(f"Unsupported gated activation {activation!r}.")


def _apply_activation_fp32(pre: Array, activation: str, *, act_limit: float | None = None) -> Array:
    """Apply supported ungated or fused gated activation in float32."""
    if activation == "relu2":
        r = jnp.maximum(pre, 0.0)
        return r * r
    if activation == "silu":
        return jax.nn.silu(pre)
    if activation == "gelu":
        return jax.nn.gelu(pre, approximate=True)
    if activation in GATED_ACTIVATIONS:
        gate, up = jnp.split(pre, 2, axis=-1)
        return _apply_gated_activation_fp32(gate, up, activation, act_limit=act_limit)
    raise ValueError(f"Unsupported activation {activation!r}.")


def direct_moe_decode_xla(
    x: Array,
    topk_ids: Array,
    topk_weights: Array,
    w_up: Array,
    w_down: Array,
    *,
    activation: str = "swiglu",
    act_limit: float | None = None,
    w_gate: Array | None = None,
    w_gate_bias: Array | None = None,
    w_up_bias: Array | None = None,
    w_down_bias: Array | None = None,
    transpose_weights: bool = False,
) -> Array:
    """Compute direct-indexed MoE decode via pure XLA gather + einsum reference.

    Handles ungated (``relu2``/``silu``/``gelu``) and gated (``swiglu``/
    ``geglu``/``clamped_swiglu``) experts with either fused gate-up weights or
    separate ``w_gate``/``w_up`` weights, optional biases, both weight layouts,
    and safe masking of out-of-range ``topk_ids`` (``< 0`` or ``>= experts``)
    to exact zeros so EP-local expert filtering works cleanly.

    Args:
        x: Input activations of shape ``(tokens, hidden)``.
        topk_ids: Selected expert indices of shape ``(tokens, k)``.
        topk_weights: Routing combine weights of shape ``(tokens, k)``.
        w_up: Stacked up/gate-up expert weights, shape ``(experts, hidden, n_up)``
            or ``(experts, n_up, hidden)`` when ``transpose_weights=True``.
        w_down: Stacked down expert weights, shape ``(experts, inter, hidden)``
            or ``(experts, hidden, inter)`` when ``transpose_weights=True``.
        activation: Activation name (``"relu2"``, ``"silu"``, ``"gelu"``,
            ``"swiglu"``, ``"geglu"``, ``"clamped_swiglu"``).
        act_limit: Positive finite clamp limit required when
            ``activation="clamped_swiglu"`` (``silu(min(gate, limit)) *
            clip(up, -limit, limit)``).
        w_gate: Optional separate gate expert weights of shape
            ``(experts, hidden, inter)`` (or ``(experts, inter, hidden)`` when
            ``transpose_weights=True``). When provided, ``w_up`` holds only the
            up projection with ``n_up == inter``.
        w_gate_bias: Optional gate bias of shape ``(experts, inter)`` when
            ``w_gate`` is provided.
        w_up_bias: Optional up/gate-up bias of shape ``(experts, n_up)``.
        w_down_bias: Optional down bias of shape ``(experts, hidden)``.
        transpose_weights: Whether expert weights are stored transposed as
            ``(experts, out_dim, in_dim)``.

    Returns:
        Combined expert outputs of shape ``(tokens, hidden)`` in ``x.dtype``.
    """
    tokens, hidden, _k, experts, _n_up, _inter, canonical = validate_direct_moe_decode_shapes(
        x,
        topk_ids,
        topk_weights,
        w_up,
        w_down,
        activation=activation,
        act_limit=act_limit,
        w_gate=w_gate,
        w_gate_bias=w_gate_bias,
        w_up_bias=w_up_bias,
        w_down_bias=w_down_bias,
        transpose_weights=transpose_weights,
    )
    if tokens == 0:
        return jnp.zeros((0, hidden), dtype=x.dtype)

    ids_i32 = topk_ids.astype(jnp.int32)
    valid = (ids_i32 >= 0) & (ids_i32 < experts)
    safe_ids = jnp.where(valid, ids_i32, 0)

    x_f32 = x.astype(jnp.float32)
    if w_gate is not None:
        w_gate_sel = jnp.take(w_gate, safe_ids, axis=0).astype(jnp.float32)
        w_up_sel = jnp.take(w_up, safe_ids, axis=0).astype(jnp.float32)
        if transpose_weights:
            gate_pre = jnp.einsum("th,tknh->tkn", x_f32, w_gate_sel, precision=jax.lax.Precision.HIGHEST)
            up_pre = jnp.einsum("th,tknh->tkn", x_f32, w_up_sel, precision=jax.lax.Precision.HIGHEST)
        else:
            gate_pre = jnp.einsum("th,tkhn->tkn", x_f32, w_gate_sel, precision=jax.lax.Precision.HIGHEST)
            up_pre = jnp.einsum("th,tkhn->tkn", x_f32, w_up_sel, precision=jax.lax.Precision.HIGHEST)
        if w_gate_bias is not None:
            gate_pre = gate_pre + jnp.take(w_gate_bias, safe_ids, axis=0).astype(jnp.float32)
        if w_up_bias is not None:
            up_pre = up_pre + jnp.take(w_up_bias, safe_ids, axis=0).astype(jnp.float32)
        inter_f32 = _apply_gated_activation_fp32(gate_pre, up_pre, canonical, act_limit=act_limit)
    else:
        w_up_sel = jnp.take(w_up, safe_ids, axis=0).astype(jnp.float32)
        if transpose_weights:
            pre = jnp.einsum("th,tknh->tkn", x_f32, w_up_sel, precision=jax.lax.Precision.HIGHEST)
        else:
            pre = jnp.einsum("th,tkhn->tkn", x_f32, w_up_sel, precision=jax.lax.Precision.HIGHEST)

        if w_up_bias is not None:
            pre = pre + jnp.take(w_up_bias, safe_ids, axis=0).astype(jnp.float32)

        inter_f32 = _apply_activation_fp32(pre, canonical, act_limit=act_limit)

    inter = jnp.where(valid[..., None], inter_f32, 0.0).astype(x.dtype)

    w_down_sel = jnp.take(w_down, safe_ids, axis=0).astype(jnp.float32)
    if transpose_weights:
        down = jnp.einsum("tki,tkhi->tkh", inter.astype(jnp.float32), w_down_sel, precision=jax.lax.Precision.HIGHEST)
    else:
        down = jnp.einsum("tki,tkih->tkh", inter.astype(jnp.float32), w_down_sel, precision=jax.lax.Precision.HIGHEST)

    if w_down_bias is not None:
        down = down + jnp.take(w_down_bias, safe_ids, axis=0).astype(jnp.float32)

    down = jnp.where(valid[..., None], down, 0.0)
    weights_f32 = jnp.where(valid, topk_weights.astype(jnp.float32), 0.0)
    out_f32 = jnp.sum(down * weights_f32[..., None], axis=1)
    return out_f32.astype(x.dtype)


__all__ = (
    "GATED_ACTIVATIONS",
    "SUPPORTED_ACTIVATIONS",
    "direct_moe_decode_xla",
    "normalize_activation",
    "validate_direct_moe_decode_shapes",
)
