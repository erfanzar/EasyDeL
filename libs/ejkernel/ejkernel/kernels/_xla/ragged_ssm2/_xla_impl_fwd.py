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

"""Pure XLA reference implementation for packed/ragged Mamba-2 (SSM-2) inference.

Fuses:
1. Ragged causal depthwise conv1d + optional bias + SiLU + rolling ``conv_state`` update.
2. Softplus + optional ``dt_bias`` + optional ``time_step_limit`` clipping.
3. Exact per-request Mamba-2 SSD recurrence over pooled ``ssm_state`` slots
   (vectorized single-step when ``is_decode=True``, O(T) flat-token scan when
   ``is_decode=False`` — avoiding any 4D ``[num_rows, seq_len, H, P]`` grid).
4. Optional grouped ``RMSNormGated`` (supporting both ``norm_before_gate=False``
   and ``norm_before_gate=True``) or plain ``y * silu(gate)`` output gating.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..ragged_causal_conv1d._xla_impl_fwd import _fix_query_start_loc, _ragged_causal_conv1d_impl


def _apply_grouped_norm_and_gate(
    y_2d: jnp.ndarray,
    gate: jnp.ndarray | None,
    norm_weight: jnp.ndarray | None,
    *,
    norm_eps: float,
    norm_n_groups: int,
    norm_before_gate: bool,
) -> jnp.ndarray:
    """Apply optional grouped ``RMSNormGated`` or plain ``silu`` gating in fp32."""
    hs = y_2d.astype(jnp.float32)
    act_gate = None if gate is None else jax.nn.silu(gate.astype(jnp.float32))

    if norm_weight is None:
        return hs if act_gate is None else hs * act_gate

    if act_gate is not None and not norm_before_gate:
        hs = hs * act_gate

    num_tokens, inter = hs.shape
    group_size = inter // norm_n_groups
    hs_grp = hs.reshape(num_tokens, norm_n_groups, group_size)
    hs_grp = hs_grp * jax.lax.rsqrt(jnp.mean(jnp.square(hs_grp), axis=-1, keepdims=True) + float(norm_eps))
    hs = hs_grp.reshape(num_tokens, inter) * norm_weight.astype(jnp.float32)[None, :]

    if act_gate is not None and norm_before_gate:
        hs = hs * act_gate
    return hs


def _ragged_ssm2_impl(
    conv_in: jnp.ndarray | None,
    dt_raw: jnp.ndarray | None,
    gate: jnp.ndarray | None,
    conv_state: jnp.ndarray,
    ssm_state: jnp.ndarray,
    conv_weight: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    A_log: jnp.ndarray,
    D: jnp.ndarray,
    dt_bias: jnp.ndarray | None,
    norm_weight: jnp.ndarray | None,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    distribution: jnp.ndarray,
    *,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    d_conv: int = 4,
    time_step_limit: tuple[float, float] | None = None,
    norm_eps: float = 1e-5,
    norm_n_groups: int | None = None,
    norm_before_gate: bool = False,
    is_decode: bool = False,
    chunk_size: int = 64,
    projected_in_proj: jnp.ndarray | None = None,
    proj_offsets: tuple[int, int, int] | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pure XLA reference for packed/ragged Mamba-2 inference."""
    _ = chunk_size
    num_heads = int(A_log.shape[0])
    intermediate_size = num_heads * head_dim
    groups_state = n_groups * ssm_state_size
    conv_dim = intermediate_size + 2 * groups_state
    conv_state_dtype = conv_state.dtype
    ssm_state_dtype = ssm_state.dtype

    if n_groups <= 0 or num_heads % n_groups != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by positive n_groups ({n_groups}).")

    if projected_in_proj is not None:
        if projected_in_proj.ndim != 2:
            raise ValueError(f"projected_in_proj must be 2D [num_tokens, proj_dim], got {projected_in_proj.shape}.")
        proj_dim = int(projected_in_proj.shape[1])
        if proj_offsets is None:
            gate_off = 0
            conv_off = intermediate_size
            dt_off = intermediate_size + conv_dim
        else:
            gate_off, conv_off, dt_off = (int(v) for v in proj_offsets)
        if conv_off < 0 or conv_off + conv_dim > proj_dim:
            raise ValueError(f"conv_offset={conv_off} with conv_dim={conv_dim} out of bounds for proj_dim={proj_dim}.")
        if dt_off < 0 or dt_off + num_heads > proj_dim:
            raise ValueError(f"dt_offset={dt_off} with num_heads={num_heads} out of bounds for proj_dim={proj_dim}.")
        if gate_off >= 0 and gate_off + intermediate_size > proj_dim:
            raise ValueError(
                f"gate_offset={gate_off} with intermediate_size={intermediate_size} "
                f"out of bounds for proj_dim={proj_dim}."
            )
        if conv_in is None:
            conv_in = projected_in_proj[:, conv_off : conv_off + conv_dim]
        if dt_raw is None:
            dt_raw = projected_in_proj[:, dt_off : dt_off + num_heads]
        if gate is None and gate_off >= 0:
            gate = projected_in_proj[:, gate_off : gate_off + intermediate_size]
    elif conv_in is None or dt_raw is None:
        raise ValueError("conv_in and dt_raw must be provided when projected_in_proj is None.")

    num_tokens, actual_conv_dim = conv_in.shape
    out_dtype = conv_in.dtype

    if actual_conv_dim != conv_dim:
        raise ValueError(
            f"conv_in width ({actual_conv_dim}) != num_heads * head_dim + 2 * n_groups * ssm_state_size ({conv_dim})."
        )
    if dt_raw.shape[1] != num_heads:
        raise ValueError(f"dt_raw width ({dt_raw.shape[1]}) != num_heads ({num_heads}).")

    if conv_weight.shape == (conv_dim, d_conv):
        conv_weight_cd = conv_weight
    elif conv_weight.shape == (d_conv, conv_dim):
        conv_weight_cd = conv_weight.T
    else:
        raise ValueError(
            f"conv_weight must have shape ({conv_dim}, {d_conv}) or ({d_conv}, {conv_dim}), got {conv_weight.shape}."
        )

    resolved_norm_groups = n_groups if norm_n_groups is None else int(norm_n_groups)
    if resolved_norm_groups <= 0 or intermediate_size % resolved_norm_groups != 0:
        raise ValueError(
            f"intermediate_size ({intermediate_size}) must be divisible by norm_n_groups ({resolved_norm_groups})."
        )

    if num_tokens == 0:
        return (
            jnp.zeros((0, intermediate_size), dtype=out_dtype),
            conv_state,
            ssm_state,
        )

    num_pool_slots = ssm_state.shape[0]
    num_qsl_seqs = query_start_loc.shape[0] - 1
    num_valid_seqs = jnp.clip(distribution[2], 0, num_qsl_seqs)
    effective_qsl = _fix_query_start_loc(query_start_loc, num_valid_seqs)
    qsl0 = jnp.clip(effective_qsl[0], 0, num_tokens)
    total_valid_tokens = jnp.clip(effective_qsl[num_valid_seqs], 0, num_tokens)
    token_index = jnp.arange(num_tokens, dtype=jnp.int32)
    token_valid = (token_index >= qsl0) & (token_index < total_valid_tokens)

    # 1. Ragged causal depthwise conv1d + optional bias + SiLU (accumulated in fp32)
    conv_out_f32, updated_conv_f32 = _ragged_causal_conv1d_impl(
        conv_in.astype(jnp.float32),
        conv_state.astype(jnp.float32),
        conv_weight_cd.astype(jnp.float32),
        query_start_loc,
        state_indices,
        distribution,
        d_conv=d_conv,
        apply_silu=(conv_bias is None),
    )
    updated_conv_state = updated_conv_f32.astype(conv_state_dtype)
    if conv_bias is not None:
        conv_out_f32 = jax.nn.silu(conv_out_f32 + conv_bias.astype(jnp.float32)[None, :])
    conv_out_f32 = jnp.where(token_valid[:, None], conv_out_f32, 0.0)

    # 2. Split x / B / C and discretize dt
    x_flat = conv_out_f32[:, :intermediate_size].reshape(num_tokens, num_heads, head_dim)
    b_flat = conv_out_f32[:, intermediate_size : intermediate_size + groups_state].reshape(
        num_tokens, n_groups, ssm_state_size
    )
    c_flat = conv_out_f32[:, intermediate_size + groups_state :].reshape(num_tokens, n_groups, ssm_state_size)

    dt_in = dt_raw.astype(jnp.float32)
    if dt_bias is not None:
        dt_in = dt_in + dt_bias.astype(jnp.float32)[None, :]
    dt_flat = jax.nn.softplus(dt_in)
    if time_step_limit is not None:
        dt_flat = jnp.clip(dt_flat, float(time_step_limit[0]), float(time_step_limit[1]))
    dt_flat = jnp.where(token_valid[:, None], dt_flat, 0.0)

    A_real = -jnp.exp(A_log.astype(jnp.float32))
    D_f32 = D.astype(jnp.float32)
    heads_per_group = num_heads // n_groups

    # Normalize per-row state_indices to match num_qsl_seqs
    raw_slots = state_indices.astype(jnp.int32)
    if raw_slots.shape[0] >= num_qsl_seqs:
        row_slots = raw_slots[:num_qsl_seqs]
    else:
        row_slots = jnp.pad(raw_slots, (0, num_qsl_seqs - raw_slots.shape[0]), constant_values=-1)

    slot_ok = (row_slots >= 0) & (row_slots < num_pool_slots)
    safe_slots = jnp.clip(row_slots, 0, max(num_pool_slots - 1, 0))
    row_init_states = jnp.where(slot_ok[:, None, None, None], ssm_state[safe_slots], 0.0).astype(jnp.float32)

    row_starts = effective_qsl[:-1]
    row_ends = effective_qsl[1:]
    row_lengths = row_ends - row_starts
    row_ids = jnp.arange(num_qsl_seqs, dtype=jnp.int32)

    # 3. Ragged SSM-2 recurrence
    if is_decode:
        req_active = (
            (row_ids < num_valid_seqs) & (row_lengths == 1) & (row_starts >= qsl0) & (row_starts < total_valid_tokens)
        )
        safe_tok = jnp.clip(row_starts, 0, num_tokens - 1)
        x_r = x_flat[safe_tok]
        b_r = b_flat[safe_tok]
        c_r = c_flat[safe_tok]
        dt_r = dt_flat[safe_tok]

        dA = jnp.exp(dt_r[:, :, None, None] * A_real[None, :, None, None])
        b_exp = jnp.repeat(b_r, heads_per_group, axis=1)
        c_exp = jnp.repeat(c_r, heads_per_group, axis=1)
        h_new = dA * row_init_states + x_r[:, :, :, None] * (dt_r[:, :, None, None] * b_exp[:, :, None, :])
        y_r = jnp.sum(c_exp[:, :, None, :] * h_new, axis=-1) + D_f32[None, :, None] * x_r

        scatter_tok = jnp.where(req_active, row_starts, num_tokens)
        y_flat = (
            jnp.zeros((num_tokens, num_heads, head_dim), dtype=jnp.float32)
            .at[scatter_tok]
            .set(
                y_r,
                mode="drop",
                wrap_negative_indices=False,
            )
        )

        write_slots = jnp.where(req_active & slot_ok, row_slots, num_pool_slots)
        updated_ssm_state = ssm_state.at[write_slots].set(
            h_new.astype(ssm_state_dtype),
            mode="drop",
            wrap_negative_indices=False,
        )
    else:
        req_of_tok = jnp.clip(
            jnp.searchsorted(effective_qsl[1:], token_index, side="right"),
            0,
            max(num_qsl_seqs - 1, 0),
        )
        tok_start = effective_qsl[req_of_tok]
        tok_end = effective_qsl[req_of_tok + 1]
        is_valid_tok = token_valid & (req_of_tok < num_valid_seqs) & (token_index >= tok_start) & (token_index < tok_end)
        is_first_tok = is_valid_tok & (token_index == tok_start)
        is_last_tok = is_valid_tok & ((token_index + 1) == jnp.minimum(tok_end, num_tokens))

        def _scan_step(carry, step_in):
            h_curr, final_states = carry
            x_t, b_t, c_t, dt_t, r_t, v_t, first_t, last_t = step_in
            h_in = jnp.where(first_t, row_init_states[r_t], h_curr)
            dA = jnp.exp(dt_t[:, None, None] * A_real[:, None, None])
            b_exp = jnp.repeat(b_t, heads_per_group, axis=0)
            c_exp = jnp.repeat(c_t, heads_per_group, axis=0)
            h_next = dA * h_in + x_t[:, :, None] * (dt_t[:, None, None] * b_exp[:, None, :])
            y_t = jnp.sum(c_exp[:, None, :] * h_next, axis=-1) + D_f32[:, None] * x_t

            h_curr_next = jnp.where(v_t, h_next, h_curr)
            write_row = jnp.where(last_t, r_t, num_qsl_seqs)
            final_states_next = final_states.at[write_row].set(
                h_next,
                mode="drop",
                wrap_negative_indices=False,
            )
            return (h_curr_next, final_states_next), jnp.where(v_t, y_t, 0.0)

        h_zero = jnp.zeros((num_heads, head_dim, ssm_state_size), dtype=jnp.float32)
        (_, final_row_states), y_flat = jax.lax.scan(
            _scan_step,
            (h_zero, row_init_states),
            (x_flat, b_flat, c_flat, dt_flat, req_of_tok, is_valid_tok, is_first_tok, is_last_tok),
        )

        active_rows = (row_ids < num_valid_seqs) & (row_lengths > 0) & (row_starts < num_tokens) & slot_ok
        write_slots = jnp.where(active_rows, row_slots, num_pool_slots)
        updated_ssm_state = ssm_state.at[write_slots].set(
            final_row_states.astype(ssm_state_dtype),
            mode="drop",
            wrap_negative_indices=False,
        )

    # 4. Output RMSNormGated / SiLU gate + padding mask
    y_2d = _apply_grouped_norm_and_gate(
        y_flat.reshape(num_tokens, intermediate_size),
        gate,
        norm_weight,
        norm_eps=norm_eps,
        norm_n_groups=resolved_norm_groups,
        norm_before_gate=norm_before_gate,
    )
    y_2d = jnp.where(token_valid[:, None], y_2d, 0.0)
    return y_2d.astype(out_dtype), updated_conv_state, updated_ssm_state


@jax.jit(
    donate_argnames=("conv_state", "ssm_state"),
    static_argnames=(
        "n_groups",
        "head_dim",
        "ssm_state_size",
        "d_conv",
        "time_step_limit",
        "norm_eps",
        "norm_n_groups",
        "norm_before_gate",
        "is_decode",
        "chunk_size",
        "proj_offsets",
    ),
)
@jax.named_scope("ragged_ssm2_jax")
def ragged_ssm2(
    conv_in: jnp.ndarray | None,
    dt_raw: jnp.ndarray | None,
    gate: jnp.ndarray | None,
    conv_state: jnp.ndarray,
    ssm_state: jnp.ndarray,
    conv_weight: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    A_log: jnp.ndarray,
    D: jnp.ndarray,
    dt_bias: jnp.ndarray | None,
    norm_weight: jnp.ndarray | None,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    distribution: jnp.ndarray,
    *,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    d_conv: int = 4,
    time_step_limit: tuple[float, float] | None = None,
    norm_eps: float = 1e-5,
    norm_n_groups: int | None = None,
    norm_before_gate: bool = False,
    is_decode: bool = False,
    chunk_size: int = 64,
    projected_in_proj: jnp.ndarray | None = None,
    proj_offsets: tuple[int, int, int] | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """JIT-compiled XLA entry point for packed/ragged Mamba-2 (SSM-2) inference."""
    return _ragged_ssm2_impl(
        conv_in=conv_in,
        dt_raw=dt_raw,
        gate=gate,
        conv_state=conv_state,
        ssm_state=ssm_state,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        A_log=A_log,
        D=D,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        distribution=distribution,
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=d_conv,
        time_step_limit=time_step_limit,
        norm_eps=norm_eps,
        norm_n_groups=norm_n_groups,
        norm_before_gate=norm_before_gate,
        is_decode=is_decode,
        chunk_size=chunk_size,
        projected_in_proj=projected_in_proj,
        proj_offsets=proj_offsets,
    )
