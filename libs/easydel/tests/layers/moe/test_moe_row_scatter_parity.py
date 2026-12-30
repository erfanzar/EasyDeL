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

"""End-to-end EasyDeL MoE FSDP8 and EP8 scatter/unpermute gradient parity tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.layers.moe import _communication_utils as cu

_SEED = 20260401


def _rel_l2(a, b) -> float:
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    denom = max(float(np.linalg.norm(bf)), 1e-12)
    return float(np.linalg.norm(af - bf) / denom)


@pytest.mark.parametrize("hidden,k,experts", [(2048, 10, 512), (2688, 6, 128)])
def test_easydel_moe_scatter_fsdp_and_ep8_grad_parity(hidden: int, k: int, experts: int):
    """End-to-end EasyDeL FSDP8 permute/unpermute and EP8 pack/unpack match XLA forward and grad."""
    rng = np.random.default_rng(_SEED + 1100 + hidden + k)
    tok = 128
    x = jnp.asarray(rng.standard_normal((1, tok, hidden)) * 0.5, jnp.float32).astype(jnp.bfloat16)
    logits = jnp.asarray(rng.standard_normal((tok, experts)) * 0.5, jnp.float32)
    ct = jnp.asarray(rng.standard_normal((1, tok, hidden)) * 0.5, jnp.float32)

    def _fsdp_fn(a, lg, flag):
        xs, s_idx, w, _gs, s_exp, inv_idx = cu.permute(
            a,
            lg,
            num_experts_per_tok=k,
            num_experts=experts,
            dtype=jnp.bfloat16,
            row_gather_kernel=flag,
            return_inverse=True,
        )
        factor = 1.0 + s_exp.astype(jnp.float32)[:, None] / float(experts)
        y = (xs.astype(jnp.float32) * factor).astype(jnp.bfloat16)
        return cu.unpermute(
            y,
            s_idx,
            w,
            1,
            tok,
            num_experts_per_tok=k,
            dtype=jnp.bfloat16,
            row_gather_kernel=flag,
            inverse_selected_experts=inv_idx,
        )

    o_ker = jax.jit(lambda a, lg: _fsdp_fn(a, lg, True))(x, logits)
    o_xla = jax.jit(lambda a, lg: _fsdp_fn(a, lg, False))(x, logits)
    gx_ker, gl_ker = jax.jit(
        jax.grad(lambda a, lg: jnp.sum(_fsdp_fn(a, lg, True).astype(jnp.float32) * ct), argnums=(0, 1))
    )(x, logits)
    gx_xla, gl_xla = jax.jit(
        jax.grad(lambda a, lg: jnp.sum(_fsdp_fn(a, lg, False).astype(jnp.float32) * ct), argnums=(0, 1))
    )(x, logits)
    assert _rel_l2(o_ker, o_xla) < 5e-3 and _rel_l2(gx_ker, gx_xla) < 5e-3 and _rel_l2(gl_ker, gl_xla) < 5e-3

    ep_size = 8
    les = experts // ep_size
    cap = cu.ep_batch_all_to_all_peer_capacity(tok, k, ep_size, les, capacity_factor=1.15)
    slot_scale = jnp.asarray(rng.uniform(0.5, 1.5, size=(ep_size * cap, 1)), jnp.float32)

    def _ep_fn(a, lg, flag):
        send_buf, s_idx, inv_idx, w, _cgs, p_src, p_val, u_slot, u_val = cu.ep_permute_and_pack(
            a,
            lg,
            ep_size=ep_size,
            local_expert_size=les,
            cap_per_peer=cap,
            num_experts_per_tok=k,
            num_experts=experts,
            dtype=jnp.bfloat16,
            row_gather_kernel=flag,
        )
        recv_combine = (send_buf.astype(jnp.float32) * slot_scale).astype(jnp.bfloat16)
        return cu.ep_unpack_and_unpermute(
            recv_combine,
            s_idx,
            inv_idx,
            w,
            p_src,
            p_val,
            u_slot,
            u_val,
            batch_size=1,
            sequence_length=tok,
            num_experts_per_tok=k,
            dtype=jnp.bfloat16,
            row_gather_kernel=flag,
        )

    eo_ker = jax.jit(lambda a, lg: _ep_fn(a, lg, True))(x, logits)
    eo_xla = jax.jit(lambda a, lg: _ep_fn(a, lg, False))(x, logits)
    egx_ker, egl_ker = jax.jit(
        jax.grad(lambda a, lg: jnp.sum(_ep_fn(a, lg, True).astype(jnp.float32) * ct), argnums=(0, 1))
    )(x, logits)
    egx_xla, egl_xla = jax.jit(
        jax.grad(lambda a, lg: jnp.sum(_ep_fn(a, lg, False).astype(jnp.float32) * ct), argnums=(0, 1))
    )(x, logits)
    assert _rel_l2(eo_ker, eo_xla) < 5e-3 and _rel_l2(egx_ker, egx_xla) < 5e-3 and _rel_l2(egl_ker, egl_xla) < 5e-3
