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

"""Pure-host symbolic contract tests for Wave-15 EP=8 and elementwise-fusion fixes."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.infra.utils import (
    _save_attn_proj_mhc_moe_up_proj_fwd_policy,
    _save_attn_ssm_conv_moe_fwd_policy,
    _save_attn_ssm_full_moe_fwd_policy,
    _save_attn_ssm_inproj_moe_fwd_policy,
    _save_attn_ssm_moe_fwd_policy,
    _save_moe_up_fwd_policy,
    _save_ssm_full_moe_up_proj_fwd_policy,
)
from easydel.layers.linears._fused_proj import fused_column_projections_and_split
from easydel.layers.moe._communication_utils import ep_local_sort_masked, ep_local_unsort_masked
from easydel.layers.moe._moe_module import (
    _fused_down_gmm_unpermute,
    _fused_ep_down_gmm_combine_unpermute,
    _grouped_matmul_down_bwd_supports_dh_act_bwd,
)
from easydel.modules.kimi_linear.kimi_linear_configuration import KimiLinearConfig
from easydel.modules.kimi_linear.modeling_kimi_linear import KimiDeltaAttention, KimiMoEGate
from easydel.modules.nemotron_h.modeling_nemotron_h import NemotronHMoE
from easydel.modules.nemotron_h.nemotron_h_configuration import NemotronHConfig
from easydel.modules.qwen3_next.modeling_qwen3_next import Qwen3NextLinearAttention
from easydel.modules.qwen3_next.qwen3_next_configuration import Qwen3NextConfig
from easydel.modules.qwen4_moe.modeling_qwen4_moe import Qwen4MoeSparseMoeBlock
from easydel.modules.qwen4_moe.qwen4_moe_configuration import Qwen4MoeTextConfig
from jax.ad_checkpoint import checkpoint_name
from jax.extend.core import Primitive
from jax.sharding import Mesh, PartitionSpec


def _collect_eqns(jaxpr) -> list:
    """Recursively collect all equations from a closed or open jaxpr."""
    inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
    eqns = []
    for eqn in inner.eqns:
        eqns.append(eqn)
        for val in eqn.params.values():
            if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
                eqns.extend(_collect_eqns(val))
            elif isinstance(val, (tuple, list)):
                for item in val:
                    if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
                        eqns.extend(_collect_eqns(item))
    return eqns


class _FakeProj:
    """Minimal linear projection stub matching ``fused_column_projections_and_split``'s contract."""

    def __init__(self, kernel: jax.Array, precision=None):
        self.weight = type("_Param", (), {"value": kernel})()
        self.bias = None
        self.dtype = kernel.dtype
        self.precision = precision
        self.config = None
        self.in_features = int(kernel.shape[0])
        self.out_features = int(kernel.shape[1])


@pytest.mark.cpu_ok
def test_save_attn_ssm_full_moe_fwd_saves_moe_dispatch_only_on_full_policies():
    """``moe_dispatch`` is saved by full-MoE remat policies and skipped by leaner ones."""
    name_prim = Primitive("name")
    for policy in (
        _save_attn_ssm_full_moe_fwd_policy,
        _save_attn_proj_mhc_moe_up_proj_fwd_policy,
        _save_ssm_full_moe_up_proj_fwd_policy,
    ):
        assert policy(name_prim, name="moe_dispatch") is True

    for leaner in (
        _save_attn_ssm_moe_fwd_policy,
        _save_attn_ssm_inproj_moe_fwd_policy,
        _save_attn_ssm_conv_moe_fwd_policy,
    ):
        assert leaner(name_prim, name="moe_dispatch") is False


@pytest.mark.cpu_ok
def test_fused_proj_bwd_coalesce_skips_unaligned_width1_tail():
    """Sub-64-bit trailing leaves (e.g. ``shared_expert_gate`` width=1) are never merged into wide concats."""
    h = 256

    def _trace_bwd_activation_concats(widths: tuple[int, ...]) -> list[tuple[int, ...]]:
        x_spec = jax.ShapeDtypeStruct((2, 16, h), jnp.bfloat16)
        w_specs = tuple(jax.ShapeDtypeStruct((h, w), jnp.bfloat16) for w in widths)

        def loss_fn(x, ws):
            projs = tuple(_FakeProj(w) for w in ws)
            outs = fused_column_projections_and_split(projs, x)
            return sum(jnp.sum(o.astype(jnp.float32) ** 2) for o in outs)

        closed = jax.make_jaxpr(jax.grad(loss_fn, argnums=(0, 1)))(x_spec, w_specs)
        # Collect activation-shaped (3-D) concatenate outputs in the jaxpr.
        return [
            tuple(eqn.outvars[0].aval.shape)
            for eqn in _collect_eqns(closed)
            if eqn.primitive.name == "concatenate" and len(eqn.outvars[0].aval.shape) == 3
        ]

    # Qwen3.5 / Qwen4-MoE shared expert: (1024, 1) -> zero activation concat in bwd.
    assert _trace_bwd_activation_concats((128, 1)) == []

    # Qwen4-Exp shared expert: (64, 64, 1) -> merges aligned (64, 64) into 128 without width-1 or zero-padding!
    assert _trace_bwd_activation_concats((64, 64, 1)) == [(2, 16, 128)]

    # KDA narrow heads (32, 64, 64) and GatedResidual (128, 4 -> padded to 136 for 128-bit alignment) still coalesce.
    assert _trace_bwd_activation_concats((32, 64, 64)) == [(2, 16, 160)]
    assert _trace_bwd_activation_concats((128, 4)) == [(2, 16, 136)]


@pytest.mark.cpu_ok
def test_fused_proj_leaf_splits_avoids_activation_concat_in_bwd():
    """``leaf_splits`` emits 1 wide forward GEMM, 6 split outputs, and zero QKV activation concat in backward."""
    # Realistic GDN proportions: key_dim == hidden_size, value_dim == 2 * hidden_size,
    # so q + k > hidden_size (stays concat-free) while narrow (b, a) coalesce.
    h = 64
    x_spec = jax.ShapeDtypeStruct((1, 512, h), jnp.bfloat16)
    w_specs = (
        jax.ShapeDtypeStruct((h, 256), jnp.bfloat16),  # in_proj_qkv -> (64, 64, 128)
        jax.ShapeDtypeStruct((h, 128), jnp.bfloat16),  # in_proj_z
        jax.ShapeDtypeStruct((h, 16), jnp.bfloat16),  # in_proj_b
        jax.ShapeDtypeStruct((h, 16), jnp.bfloat16),  # in_proj_a
    )
    leaf_splits = ((64, 64, 128), None, None, None)

    def forward_fn(x, ws):
        projs = tuple(_FakeProj(w) for w in ws)
        return fused_column_projections_and_split(projs, x, leaf_splits=leaf_splits)

    out_shapes = jax.eval_shape(forward_fn, x_spec, w_specs)
    assert [tuple(o.shape) for o in out_shapes] == [
        (1, 512, 64),
        (1, 512, 64),
        (1, 512, 128),
        (1, 512, 128),
        (1, 512, 16),
        (1, 512, 16),
    ]

    def loss_fn(x, ws):
        outs = forward_fn(x, ws)
        return sum(jnp.sum(o.astype(jnp.float32) * (i + 1)) for i, o in enumerate(outs))

    grad_shapes = jax.eval_shape(jax.grad(loss_fn, argnums=(0, 1)), x_spec, w_specs)
    assert grad_shapes[0].shape == x_spec.shape
    assert [tuple(g.shape) for g in grad_shapes[1]] == [tuple(w.shape) for w in w_specs]

    closed = jax.make_jaxpr(jax.value_and_grad(loss_fn, argnums=(0, 1)))(x_spec, w_specs)
    act_concats = [
        tuple(eqn.outvars[0].aval.shape)
        for eqn in _collect_eqns(closed)
        if eqn.primitive.name == "concatenate" and len(eqn.outvars[0].aval.shape) == 3
    ]
    # Only the narrow (16, 16) pair (width 32) coalesces; zero 256-wide [dq, dk, dv] activation concat!
    assert act_concats == [(1, 512, 32)]

    # Passing both group_counts and leaf_splits raises ValueError.
    with pytest.raises(ValueError, match="mutually exclusive"):
        jax.eval_shape(
            lambda x, ws: fused_column_projections_and_split(
                tuple(_FakeProj(w) for w in ws),
                x,
                group_counts=(1, 1, 1, 1),
                leaf_splits=leaf_splits,
            ),
            x_spec,
            w_specs,
        )


@pytest.mark.cpu_ok
def test_router_gate_preserves_fp32_compute_dtype_contract():
    """Kimi-K3 and Qwen4-MoE routers preserve FP32 router logits so 256/512-expert top-k ties stay exact."""
    kimi_cfg = KimiLinearConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_token=2,
        moe_intermediate_size=32,
        num_expert_group=2,
        topk_group=1,
        first_k_dense_replace=0,
    )
    gate_bf16 = spx.eval_shape(
        lambda: KimiMoEGate(kimi_cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
    )
    gate_fp32 = spx.eval_shape(
        lambda: KimiMoEGate(kimi_cfg, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=spx.Rngs(0))
    )
    assert gate_bf16.input_cast_mode == "compute_dtype"
    assert gate_bf16.compute_dtype == jnp.float32
    assert gate_fp32.input_cast_mode == "compute_dtype"

    q4_cfg = Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_num_value_heads=4,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )
    moe_bf16 = spx.eval_shape(
        lambda: Qwen4MoeSparseMoeBlock(q4_cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
    )
    moe_fp32 = spx.eval_shape(
        lambda: Qwen4MoeSparseMoeBlock(q4_cfg, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=spx.Rngs(0))
    )
    assert moe_bf16.gate.input_cast_mode == "compute_dtype"
    assert moe_bf16.gate.compute_dtype == jnp.float32
    assert moe_fp32.gate.input_cast_mode == "compute_dtype"


@pytest.mark.cpu_ok
@pytest.mark.parametrize("cap", [16, 10])
def test_ep_fused_down_gmm_combine_unpermute_fp64_finite_difference_parity(cap: int):
    """Pure-NumPy FP64 finite-diff verification of EP=4 fused adjoint bwd + masked sort/unsort (< 1e-6).

    Covers unclipped (``cap=16``) and clipped/dropped (``cap=10``) peer buffers,
    duplicate zero pad indices, nonlinear ``output_weights_hook``, and ``NaN``-poisoned
    unwritten GMM tails across all four gradients (``dx``, ``dw_up``, ``dw_down``, ``dw_router``).
    """
    rng = np.random.default_rng(42 + cap)
    ep, local_experts = 4, 4
    num_experts = ep * local_experts
    batch_local, seq_len, k, hidden, inter = 2, 7, 3, 11, 13
    tokens = batch_local * seq_len
    local_rows = tokens * k
    recv_rows = ep * cap

    x = rng.normal(size=(ep, batch_local, seq_len, hidden))
    logits = rng.normal(size=(ep, tokens, num_experts))
    w_up = rng.normal(size=(ep, local_experts, hidden, inter)) * 0.2
    w_down = rng.normal(size=(ep, local_experts, inter, hidden)) * 0.2
    dout = rng.normal(size=(ep, batch_local, seq_len, hidden))

    def output_weights_hook(w_in: np.ndarray) -> np.ndarray:
        s = np.sum(w_in, axis=-1, keepdims=True) + 1e-6
        return 2.446 * (w_in / s)

    def output_weights_hook_vjp(w_in: np.ndarray, dw_eff: np.ndarray) -> np.ndarray:
        s = np.sum(w_in, axis=-1, keepdims=True) + 1e-6
        wn = w_in / s
        return 2.446 * (dw_eff - np.sum(dw_eff * wn, axis=-1, keepdims=True)) / s

    weights = np.zeros((ep, tokens, k))
    sse = np.zeros((ep, local_rows), dtype=np.int32)
    ise = np.zeros((ep, local_rows), dtype=np.int32)
    clipped_gs = np.zeros((ep, num_experts), dtype=np.int32)
    pack_src_idx = np.zeros((ep, recv_rows), dtype=np.int32)
    pack_valid = np.zeros((ep, recv_rows), dtype=bool)
    unpack_slot_idx = np.zeros((ep, local_rows), dtype=np.int32)
    unpack_valid = np.zeros((ep, local_rows), dtype=bool)

    for p in range(ep):
        idx = np.argsort(-logits[p], axis=-1)[:, :k].astype(np.int32)
        vals = np.take_along_axis(logits[p], idx, axis=-1)
        weights[p] = 1.0 / (1.0 + np.exp(-vals))
        flat = idx.reshape(-1)
        order = np.argsort(flat, kind="stable").astype(np.int32)
        inv = np.empty_like(order)
        inv[order] = np.arange(local_rows, dtype=np.int32)
        sse[p], ise[p] = order, inv
        g = np.bincount(flat, minlength=num_experts).astype(np.int32)
        raw_2d = g.reshape(ep, local_experts)
        raw_send = raw_2d.sum(axis=1)
        raw_ends = np.cumsum(raw_send)
        raw_off = raw_ends - raw_send
        cum = np.cumsum(raw_2d, axis=1)
        ccum = np.minimum(cum, cap)
        prev = np.concatenate([np.zeros((ep, 1), dtype=np.int32), ccum[:, :-1]], axis=1)
        cgs = (ccum - prev).reshape(num_experts)
        clipped_gs[p] = cgs
        kept_send = cgs.reshape(ep, local_experts).sum(axis=1)
        slot_j = np.arange(cap, dtype=np.int32)[None, :]
        pv2 = slot_j < kept_send[:, None]
        pack_valid[p] = pv2.reshape(-1)
        pack_src_idx[p] = np.where(pv2, raw_off[:, None] + slot_j, 0).reshape(-1)
        peer_markers = np.zeros((local_rows,), dtype=np.int32)
        for end in raw_ends[:-1]:
            if end < local_rows:
                peer_markers[end] += 1
        peer_of_row = np.cumsum(peer_markers)
        pos_in_peer = np.arange(local_rows) - raw_off[peer_of_row]
        uv = pos_in_peer < cap
        unpack_valid[p] = uv
        unpack_slot_idx[p] = np.where(uv, peer_of_row * cap + pos_in_peer, 0)

    exp_idx = np.zeros((ep, recv_rows), dtype=np.int32)
    lgs = np.zeros((ep, local_experts), dtype=np.int32)
    lsi = np.zeros((ep, recv_rows), dtype=np.int32)
    lii = np.zeros((ep, recv_rows), dtype=np.int32)
    recv_valid = np.zeros((ep, recv_rows), dtype=bool)
    valid_rows = np.zeros((ep,), dtype=np.int32)

    for p in range(ep):
        local_sizes = clipped_gs[:, p * local_experts : (p + 1) * local_experts]
        lgs[p] = local_sizes.sum(axis=0)
        valid_rows[p] = lgs[p].sum()
        ei2 = np.full((ep, cap), local_experts, dtype=np.int32)
        for src in range(ep):
            pos = 0
            for le in range(local_experts):
                cnt = local_sizes[src, le]
                ei2[src, pos : pos + cnt] = le
                pos += cnt
        exp_idx[p] = ei2.reshape(-1)
        order = np.argsort(exp_idx[p], kind="stable").astype(np.int32)
        inv = np.empty_like(order)
        inv[order] = np.arange(recv_rows, dtype=np.int32)
        lsi[p], lii[p] = order, inv
        recv_valid[p] = exp_idx[p] < local_experts

    def a2a(arr: np.ndarray) -> np.ndarray:
        rest = arr.shape[2:]
        return np.swapaxes(arr.reshape(ep, ep, cap, *rest), 0, 1).reshape(ep, recv_rows, *rest)

    def gmm_fwd(lhs: np.ndarray, rhs: np.ndarray, group_sizes: np.ndarray) -> np.ndarray:
        out = np.full((lhs.shape[0], rhs.shape[2]), np.nan)
        pos = 0
        for e, cnt in enumerate(group_sizes):
            if cnt > 0:
                out[pos : pos + cnt] = lhs[pos : pos + cnt] @ rhs[e]
            pos += cnt
        return out

    def forward_full(x_in, wu_in, wd_in, w_in):
        send = np.zeros((ep, recv_rows, hidden))
        for p in range(ep):
            x2d = x_in[p].reshape(tokens, hidden)
            tok_of_slot = sse[p][pack_src_idx[p]] // k
            send[p] = np.where(pack_valid[p][:, None], x2d[tok_of_slot], 0.0)
        recv = a2a(send)
        x_sorted_all = np.zeros((ep, recv_rows, hidden))
        pre_all = np.full((ep, recv_rows, inter), np.nan)
        h_all = np.full((ep, recv_rows, inter), np.nan)
        local_out = np.zeros((ep, recv_rows, hidden))
        for p in range(ep):
            vr = valid_rows[p]
            fv = np.arange(recv_rows) < vr
            xs = np.where(fv[:, None], recv[p][lsi[p]], 0.0)
            x_sorted_all[p] = xs
            pre_p = gmm_fwd(xs, wu_in[p], lgs[p])
            pre_all[p] = pre_p
            # Valid rows through silu; leave tail poisoned with NaN to test hermetic sealing.
            h_p = np.full_like(pre_p, np.nan)
            h_p[:vr] = pre_p[:vr] / (1.0 + np.exp(-pre_p[:vr]))
            h_all[p] = h_p
            d_p = gmm_fwd(h_p, wd_in[p], lgs[p])
            lo = np.zeros((recv_rows, hidden))
            for s in range(recv_rows):
                if recv_valid[p, s]:
                    lo[s] = d_p[lii[p, s]]
            local_out[p] = lo
        comb = a2a(local_out)
        out = np.zeros((ep, batch_local, seq_len, hidden))
        for p in range(ep):
            w_eff = output_weights_hook(w_in[p])
            inv2d = ise[p].reshape(tokens, k)
            out2d = np.zeros((tokens, hidden))
            for t in range(tokens):
                for c in range(k):
                    m = inv2d[t, c]
                    if unpack_valid[p, m]:
                        out2d[t] += w_eff[t, c] * comb[p, unpack_slot_idx[p, m]]
            out[p] = out2d.reshape(batch_local, seq_len, hidden)
        return out, x_sorted_all, pre_all, h_all

    _, x_sorted_saved, pre_saved, h_saved = forward_full(x, w_up, w_down, weights)

    # Exact implementation of _fused_ep_down_gmm_combine_unpermute_bwd + ep_local_sort_masked_bwd.
    g_pack = np.zeros((ep, recv_rows, hidden))
    w_pack = np.zeros((ep, recv_rows))
    for p in range(ep):
        w_eff = output_weights_hook(weights[p])
        d2 = dout[p].reshape(tokens, hidden)
        routes = sse[p][pack_src_idx[p]]
        tok_of_slot = routes // k
        w_pack[p] = np.where(pack_valid[p], w_eff.reshape(-1)[routes], 0.0)
        g_pack[p] = np.where(pack_valid[p][:, None], d2[tok_of_slot], 0.0)
    g_recv = a2a(g_pack)
    w_recv = a2a(w_pack)

    d_x_recv = np.zeros((ep, recv_rows, hidden))
    dw_up = np.zeros_like(w_up)
    dw_down = np.zeros_like(w_down)
    dw_recv = np.zeros((ep, recv_rows))

    for p in range(ep):
        vr = valid_rows[p]
        vm = np.arange(recv_rows) < vr
        g_sorted = np.where(vm[:, None], g_recv[p][lsi[p]], 0.0)
        w_sorted = np.where(vm, w_recv[p][lsi[p]], 0.0)
        u = gmm_fwd(g_sorted, np.swapaxes(w_down[p], 1, 2), lgs[p])
        h_p = h_saved[p]
        u_clean = np.where(vm[:, None], u, 0.0)
        h_clean = np.where(vm[:, None], h_p, 0.0)
        dw_s = np.where(vm, np.sum(u_clean * h_clean, axis=-1), 0.0)
        dh = np.where(vm[:, None], w_sorted[:, None] * u_clean, 0.0)
        h_sc = np.where(vm[:, None], w_sorted[:, None] * h_clean, 0.0)
        # d_down
        pos = 0
        for e, cnt in enumerate(lgs[p]):
            if cnt > 0:
                dw_down[p, e] = h_sc[pos : pos + cnt].T @ g_sorted[pos : pos + cnt]
            pos += cnt
        # Backward through silu + up_proj GMM + ep_local_sort_masked_bwd
        dpre = np.full((recv_rows, inter), np.nan)
        sig = 1.0 / (1.0 + np.exp(-pre_saved[p, :vr]))
        dpre[:vr] = dh[:vr] * (sig * (1.0 + pre_saved[p, :vr] * (1.0 - sig)))
        dx_s = gmm_fwd(dpre, np.swapaxes(w_up[p], 1, 2), lgs[p])
        pos = 0
        for e, cnt in enumerate(lgs[p]):
            if cnt > 0:
                dw_up[p, e] = x_sorted_saved[p, pos : pos + cnt].T @ dpre[pos : pos + cnt]
            pos += cnt
        # ep_local_sort_masked backward (never reads dx_s[vr:]!)
        for s in range(recv_rows):
            if recv_valid[p, s]:
                d_x_recv[p, s] = dx_s[lii[p, s]]
        dw_recv[p] = np.where(recv_valid[p], dw_s[lii[p]], 0.0)

    d_send = a2a(d_x_recv)
    dx = np.zeros_like(x)
    for p in range(ep):
        inv2d = ise[p].reshape(tokens, k)
        dx2d = np.zeros((tokens, hidden))
        for t in range(tokens):
            for c in range(k):
                m = inv2d[t, c]
                if unpack_valid[p, m]:
                    dx2d[t] += d_send[p, unpack_slot_idx[p, m]]
        dx[p] = dx2d.reshape(batch_local, seq_len, hidden)

    dw_pack = a2a(dw_recv)
    dw_router = np.zeros_like(weights)
    for p in range(ep):
        dw_eff = np.where(unpack_valid[p][ise[p]], dw_pack[p][unpack_slot_idx[p][ise[p]]], 0.0).reshape(tokens, k)
        dw_router[p] = output_weights_hook_vjp(weights[p], dw_eff)

    eps = 1e-6

    def loss_of(x_in, wu_in, wd_in, w_in) -> float:
        o, *_ = forward_full(x_in, wu_in, wd_in, w_in)
        return float(np.sum(o * dout))

    for name, arr, grad, arg_idx in (
        ("dw_router", weights, dw_router, 3),
        ("dw_down", w_down, dw_down, 2),
        ("dw_up", w_up, dw_up, 1),
        ("dx", x, dx, 0),
    ):
        assert np.isfinite(grad).all(), f"{name} has non-finite values"
        # Check every element of weights and a deterministic sample of large tensors.
        coords = list(np.ndindex(arr.shape))
        if len(coords) > 64:
            step = max(1, len(coords) // 64)
            coords = coords[::step]
        max_err = 0.0
        for coord in coords:
            args_p = [x, w_up, w_down, weights]
            args_m = [x, w_up, w_down, weights]
            ap = arr.copy()
            am = arr.copy()
            ap[coord] += eps
            am[coord] -= eps
            args_p[arg_idx] = ap
            args_m[arg_idx] = am
            fd = (loss_of(*args_p) - loss_of(*args_m)) / (2.0 * eps)
            max_err = max(max_err, abs(float(grad[coord]) - fd))
        assert max_err < 1e-6, f"cap={cap} {name} max_err={max_err:.3e} >= 1e-6"


@pytest.mark.cpu_ok
def test_kda_gpu_path_splits_qkv_before_conv_without_qkv_concat(monkeypatch):
    """KDA GPU path runs 3 separate streaming conv1d calls on (q, k, v) with zero QKV conv concat/slice."""
    cfg = KimiLinearConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_attn_config={
            "num_heads": 2,
            "head_dim": 32,
            "short_conv_kernel_size": 4,
            "full_attn_layers": [1],
            "kda_layers": [0],
            "use_short_conv": True,
        },
    )
    kda = spx.eval_shape(
        lambda: KimiDeltaAttention(cfg, layer_idx=0, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
    )
    graphdef, state = spx.export(kda)
    conv_calls: list[tuple[int, ...]] = []

    def _fake_causal_conv1d(x, weight, bias=None, *args, **kwargs):
        del bias, args, kwargs
        conv_calls.append(tuple(int(d) for d in x.shape))
        return x * weight[None, None, :, 0].astype(x.dtype)

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr("ejkernel.modules.causal_conv1d", _fake_causal_conv1d)
    monkeypatch.setattr(
        "easydel.operations.kernels.kda.KernelDeltaAttnOp.__call__",
        lambda self, query, key, value, beta, decay, **kwargs: type(
            "_Out", (), {"attention_outputs": value, "recurrent_state": None}
        )(),
    )

    x_spec = jax.ShapeDtypeStruct((1, 512, 64), jnp.bfloat16)

    def forward_fn(st, x):
        mod = spx.bind(graphdef, st)
        return mod.forward(x).attention_output

    closed = jax.make_jaxpr(forward_fn)(state, x_spec)
    # Exactly 3 separate conv1d calls of width 64 (q, k, v), never a single 192-wide merged conv!
    assert conv_calls == [(1, 512, 64), (1, 512, 64), (1, 512, 64)]
    qkv_width = 64 * 3
    qkv_concats = [
        eqn
        for eqn in _collect_eqns(closed)
        if eqn.primitive.name == "concatenate" and eqn.outvars[0].aval.shape[-1] == qkv_width
    ]
    assert qkv_concats == []
    # Confirm fused input projection path fired (merged 6-way GEMM weight concat in fwd).
    fused_weight_concats = [
        eqn
        for eqn in _collect_eqns(closed)
        if eqn.primitive.name == "concatenate"
        and len(eqn.outvars[0].aval.shape) == 2
        and eqn.outvars[0].aval.shape[0] == 64
        and eqn.outvars[0].aval.shape[1] >= 192
    ]
    assert len(fused_weight_concats) == 1


@pytest.mark.cpu_ok
def test_qwen3_next_gdn_gpu_path_uses_split3_conv_without_qkv_slice(monkeypatch):
    """Qwen3-Next / Qwen4 GDN GPU split-proj path calls ``causal_conv1d_split3`` with zero QKV conv slice."""
    cfg = Qwen3NextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_num_value_heads=4,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        linear_attention_separate_proj=True,
    )
    gdn = spx.eval_shape(
        lambda: Qwen3NextLinearAttention(
            cfg, layer_idx=0, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0)
        )
    )
    assert gdn.uses_split_proj
    graphdef, state = spx.export(gdn)
    split3_calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def _fake_split3(x0, x1, x2, weight, bias=None, segment_ids=None, **kwargs):
        del bias, segment_ids, kwargs
        split3_calls.append(
            (
                tuple(int(d) for d in x0.shape),
                tuple(int(d) for d in x1.shape),
                tuple(int(d) for d in x2.shape),
            )
        )
        d0, d1 = x0.shape[-1], x1.shape[-1]
        return (
            x0 * weight[:d0, 0].astype(x0.dtype),
            x1 * weight[d0 : d0 + d1, 0].astype(x1.dtype),
            x2 * weight[d0 + d1 :, 0].astype(x2.dtype),
        )

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr("ejkernel.modules.causal_conv1d_split3", _fake_split3)
    monkeypatch.setattr(
        "easydel.operations.kernels.gated_delta_rule.GatedDeltaRuleOp.__call__",
        lambda self, query, key, value, beta, decay, **kwargs: type(
            "_Out", (), {"attention_outputs": value, "recurrent_state": None}
        )(),
    )

    x_spec = jax.ShapeDtypeStruct((1, 512, 64), jnp.bfloat16)

    def loss_fn(st, x):
        mod = spx.bind(graphdef, st)
        return jnp.sum(mod.forward(x, mask_info=None).attention_output.astype(jnp.float32))

    closed = jax.make_jaxpr(jax.value_and_grad(loss_fn, argnums=(1,)))(state, x_spec)
    assert split3_calls == [((1, 512, 64), (1, 512, 64), (1, 512, 128))]
    # Zero activation-sized 256-wide [dq, dk, dv] concat in backward!
    act_concats_256 = [
        eqn
        for eqn in _collect_eqns(closed)
        if eqn.primitive.name == "concatenate"
        and len(eqn.outvars[0].aval.shape) == 3
        and eqn.outvars[0].aval.shape[-1] == 256
    ]
    assert act_concats_256 == []


@pytest.mark.cpu_ok
def test_ep_fused_down_gmm_combine_unpermute_eliminates_remat_replay(monkeypatch):
    """Under remat, ``_fused_ep_down_gmm_combine_unpermute`` replays zero down GMMs and zero combine A2As."""
    devices = jax.devices()
    if len(devices) < 8:
        pytest.skip(f"Requires 8 logical host devices for EP=8 symbolic trace, found {len(devices)}")

    ep_size = 8
    local_experts = 2
    batch_local = 1
    seq_len = 8
    k = 2
    local_tokens = batch_local * seq_len
    local_rows = local_tokens * k
    cap_per_peer = 4
    recv_rows = ep_size * cap_per_peer
    hidden = 32
    inter = 64

    mesh = Mesh(np.array(devices[:ep_size]), ("ep",))

    def _fake_gmm(lhs, rhs, group_sizes, *, transpose_rhs=False, **kwargs):
        del group_sizes, kwargs
        w = rhs[0].T if transpose_rhs else rhs[0]
        return jnp.matmul(lhs, w)

    def _fake_drhs(lhs, rhs, group_sizes, *, num_groups=None, **kwargs):
        del group_sizes, kwargs
        dw0 = jnp.matmul(lhs.T, rhs)
        return jnp.broadcast_to(dw0[None, :, :], (int(num_groups), dw0.shape[0], dw0.shape[1]))

    monkeypatch.setattr("easydel.layers.moe._moe_module.grouped_matmul", _fake_gmm)
    monkeypatch.setattr("easydel.layers.moe._moe_module._resolve_grouped_matmul_down_bwd_fused", lambda: None)
    monkeypatch.setattr("ejkernel.modules.grouped_matmul_drhs", _fake_drhs)
    monkeypatch.setattr("easydel.layers.moe._communication_utils._can_use_masked_gather_kernel", lambda *a, **k: False)

    def _trace_with_policy(policy):
        def _layer_body(x_send, w_up, w_down, weights, lgs, vr, lsi, lii, rv, sse, ise, psi, pv, usi, uv):
            dispatched = jax.lax.all_to_all(x_send, axis_name="ep", split_axis=0, concat_axis=0, tiled=True)
            dispatched = checkpoint_name(dispatched, "moe_dispatch")
            x_sorted = ep_local_sort_masked(dispatched, lsi, vr, lii, rv, row_gather_kernel=False)
            h = _fake_gmm(x_sorted, w_up, lgs)
            h = checkpoint_name(h, "moe_up_fwd")
            return _fused_ep_down_gmm_combine_unpermute(
                h,
                w_down,
                weights,
                lgs,
                vr,
                lsi,
                lii,
                rv,
                sse,
                ise,
                psi,
                pv,
                usi,
                uv,
                "ep",
                batch_local,
                seq_len,
                k,
                jnp.bfloat16,
                jnp.bfloat16,
                None,
                None,
                False,
                None,
            )

        remat_layer = jax.remat(_layer_body, policy=policy)

        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(
                PartitionSpec("ep", None),
                PartitionSpec("ep", None, None),
                PartitionSpec("ep", None, None),
                PartitionSpec("ep", None),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
                PartitionSpec("ep"),
            ),
            out_specs=PartitionSpec("ep", None, None),
        )
        def _sharded_forward(x_send, w_up, w_down, weights, lgs, vr, lsi, lii, rv, sse, ise, psi, pv, usi, uv):
            return remat_layer(x_send, w_up, w_down, weights, lgs, vr[0], lsi, lii, rv, sse, ise, psi, pv, usi, uv)

        def _loss(x_send, w_up, w_down, weights, lgs, vr, lsi, lii, rv, sse, ise, psi, pv, usi, uv):
            out = _sharded_forward(x_send, w_up, w_down, weights, lgs, vr, lsi, lii, rv, sse, ise, psi, pv, usi, uv)
            return jnp.sum(out.astype(jnp.float32))

        specs = (
            jax.ShapeDtypeStruct((ep_size * recv_rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((ep_size * local_experts, hidden, inter), jnp.bfloat16),
            jax.ShapeDtypeStruct((ep_size * local_experts, inter, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((ep_size * local_tokens, k), jnp.float32),
            jax.ShapeDtypeStruct((ep_size * local_experts,), jnp.int32),
            jax.ShapeDtypeStruct((ep_size,), jnp.int32),
            jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.int32),
            jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.int32),
            jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.bool_),
            jax.ShapeDtypeStruct((ep_size * local_rows,), jnp.int32),
            jax.ShapeDtypeStruct((ep_size * local_rows,), jnp.int32),
            jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.int32),
            jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.bool_),
            jax.ShapeDtypeStruct((ep_size * local_rows,), jnp.int32),
            jax.ShapeDtypeStruct((ep_size * local_rows,), jnp.bool_),
        )
        return jax.make_jaxpr(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3)))(*specs)

    full_jaxpr = _trace_with_policy(_save_attn_ssm_full_moe_fwd_policy)
    full_a2as = [tuple(e.outvars[0].aval.shape) for e in _collect_eqns(full_jaxpr) if e.primitive.name == "all_to_all"]
    full_wide_a2as = [s for s in full_a2as if len(s) == 2 and s[1] == hidden]
    full_scalar_a2as = [s for s in full_a2as if len(s) == 1]
    # Exact theoretical minimum: 4 full-width A2As (fwd dispatch + fwd combine + bwd combine + bwd dispatch)
    # plus 2 compact 1-D scalar A2As (w_recv + dw_pack).
    assert len(full_wide_a2as) == 4, f"Expected 4 full-width A2As under full_moe policy, got {full_a2as}"
    assert len(full_scalar_a2as) == 2, f"Expected 2 1-D scalar A2As, got {full_a2as}"

    # Even without saving moe_dispatch (save_attn_ssm_moe_fwd), combine A2A & down GMM NEVER replay:
    # only dispatch A2A replays once -> 5 full-width A2As instead of 6!
    moe_jaxpr = _trace_with_policy(_save_attn_ssm_moe_fwd_policy)
    moe_a2as = [tuple(e.outvars[0].aval.shape) for e in _collect_eqns(moe_jaxpr) if e.primitive.name == "all_to_all"]
    moe_wide_a2as = [s for s in moe_a2as if len(s) == 2 and s[1] == hidden]
    assert len(moe_wide_a2as) == 5, f"Expected 5 full-width A2As under save_attn_ssm_moe_fwd, got {moe_a2as}"

    # Verify ep_local_unsort_masked symbolic shape preservation.
    unsort_shape = jax.eval_shape(
        ep_local_unsort_masked,
        jax.ShapeDtypeStruct((recv_rows, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((recv_rows,), jnp.int32),
        jax.ShapeDtypeStruct((recv_rows,), jnp.bool_),
        jax.ShapeDtypeStruct((recv_rows,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
        row_gather_kernel=False,
    )
    assert unsort_shape.shape == (recv_rows, hidden)


@pytest.mark.cpu_ok
def test_down_bwd_fused_dispatch_in_ep1_and_ep8(monkeypatch):
    """Both ``_fused_down_gmm_unpermute`` and ``_fused_ep_down_gmm_combine_unpermute`` dispatch to ``grouped_matmul_down_bwd_fused``."""
    fused_calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], bool]] = []

    def _fake_down_bwd_fused(
        g_sorted, wd_kernel, group_sizes, h, w_sorted, *, transpose_rhs=True, preferred_element_type=None, **kw
    ):
        del group_sizes, kw
        fused_calls.append(
            (
                tuple(int(d) for d in g_sorted.shape),
                tuple(int(d) for d in wd_kernel.shape),
                tuple(int(d) for d in h.shape),
                bool(transpose_rhs),
            )
        )
        out_dt = h.dtype if preferred_element_type is None else preferred_element_type
        w = wd_kernel[0].T if transpose_rhs else wd_kernel[0]
        u = jnp.matmul(g_sorted, w).astype(jnp.float32)
        dw = jnp.sum(u * h.astype(jnp.float32), axis=-1)
        dh = (w_sorted.astype(jnp.float32)[:, None] * u).astype(out_dt)
        h_sc = (w_sorted.astype(jnp.float32)[:, None] * h.astype(jnp.float32)).astype(out_dt)
        return dh, h_sc, dw

    def _fake_gmm(lhs, rhs, group_sizes, *, transpose_rhs=False, **kw):
        del group_sizes, kw
        w = rhs[0].T if transpose_rhs else rhs[0]
        return jnp.matmul(lhs, w)

    def _fake_drhs(lhs, rhs, group_sizes, *, num_groups=None, **kw):
        del group_sizes, kw
        dw0 = jnp.matmul(lhs.T, rhs)
        return jnp.broadcast_to(dw0[None, :, :], (int(num_groups), dw0.shape[0], dw0.shape[1]))

    monkeypatch.setattr("easydel.layers.moe._moe_module.grouped_matmul", _fake_gmm)
    monkeypatch.setattr(
        "easydel.layers.moe._moe_module._resolve_grouped_matmul_down_bwd_fused", lambda: _fake_down_bwd_fused
    )
    monkeypatch.setattr("ejkernel.modules.grouped_matmul_drhs", _fake_drhs)
    monkeypatch.setattr("easydel.layers.moe._communication_utils._can_use_masked_gather_kernel", lambda *a, **k: False)

    # 1) EP=1 (_fused_down_gmm_unpermute)
    b, s, k, h_dim, i_dim, g = 1, 8, 2, 32, 64, 4
    rows = b * s * k

    def _ep1_loss(h, wd, w, gs, sse, inv):
        out = _fused_down_gmm_unpermute(
            h, wd, w, gs, sse, inv, b, s, k, jnp.bfloat16, jnp.bfloat16, None, None, False, None
        )
        return jnp.sum(out.astype(jnp.float32))

    jax.make_jaxpr(jax.grad(_ep1_loss, argnums=(0, 1, 2)))(
        jax.ShapeDtypeStruct((rows, i_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((g, i_dim, h_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((b * s, k), jnp.float32),
        jax.ShapeDtypeStruct((g,), jnp.int32),
        jax.ShapeDtypeStruct((rows,), jnp.int32),
        jax.ShapeDtypeStruct((rows,), jnp.int32),
    )
    assert fused_calls == [((rows, h_dim), (g, i_dim, h_dim), (rows, i_dim), True)]

    # 2) EP=8 (_fused_ep_down_gmm_combine_unpermute)
    devices = jax.devices()
    if len(devices) < 8:
        pytest.skip("Requires 8 host devices for EP=8 check")
    fused_calls.clear()
    ep_size, local_e, cap = 8, 2, 4
    recv_rows = ep_size * cap
    mesh = Mesh(np.array(devices[:ep_size]), ("ep",))

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(
            PartitionSpec("ep", None),
            PartitionSpec("ep", None, None),
            PartitionSpec("ep", None),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
            PartitionSpec("ep"),
        ),
        out_specs=PartitionSpec("ep", None, None),
    )
    def _ep8_fwd(h, wd, w, lgs, vr, lsi, lii, rv, sse, ise, psi, pv, usi, uv):
        return _fused_ep_down_gmm_combine_unpermute(
            h,
            wd,
            w,
            lgs,
            vr[0],
            lsi,
            lii,
            rv,
            sse,
            ise,
            psi,
            pv,
            usi,
            uv,
            "ep",
            b,
            s,
            k,
            jnp.bfloat16,
            jnp.bfloat16,
            None,
            None,
            False,
            None,
        )

    jax.make_jaxpr(jax.grad(lambda *args: jnp.sum(_ep8_fwd(*args).astype(jnp.float32)), argnums=(0, 1, 2)))(
        jax.ShapeDtypeStruct((ep_size * recv_rows, i_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((ep_size * local_e, i_dim, h_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((ep_size * b * s, k), jnp.float32),
        jax.ShapeDtypeStruct((ep_size * local_e,), jnp.int32),
        jax.ShapeDtypeStruct((ep_size,), jnp.int32),
        jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.int32),
        jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.int32),
        jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.bool_),
        jax.ShapeDtypeStruct((ep_size * rows,), jnp.int32),
        jax.ShapeDtypeStruct((ep_size * rows,), jnp.int32),
        jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.int32),
        jax.ShapeDtypeStruct((ep_size * recv_rows,), jnp.bool_),
        jax.ShapeDtypeStruct((ep_size * rows,), jnp.int32),
        jax.ShapeDtypeStruct((ep_size * rows,), jnp.bool_),
    )
    assert fused_calls == [((recv_rows, h_dim), (local_e, i_dim, h_dim), (recv_rows, i_dim), True)]


@pytest.mark.cpu_ok
@pytest.mark.parametrize("cap", [16, 10])
def test_relu2_prefused_up_down_bwd_fp64_finite_difference_parity(cap: int):
    """Exact FP64 finite-difference check for prefused ``relu2`` up+down backward (``dh_act_bwd='relu2'``).

    Exercises negative pre-activations, exact-zero pre-activations, positive
    pre-activations, varying ``w_sorted`` with a nonlinear ``output_weights_hook``,
    and ``NaN``-poisoned padded GMM tail rows across both lossless (``cap=16``)
    and capacity-clipped (``cap=10``) EP=4 routing.
    """
    rng = np.random.default_rng(1234 + cap)
    ep = 4
    local_experts = 2
    num_experts = ep * local_experts
    batch_local = 2
    seq_len = 3
    tokens = batch_local * seq_len
    k = 2
    local_rows = tokens * k
    hidden = 5
    inter = 7
    recv_rows = ep * cap

    x = rng.normal(scale=0.8, size=(ep, batch_local, seq_len, hidden))
    # Ensure exact zero row exists so z == 0 derivative edge is covered.
    x[0, 0, 0, :] = 0.0
    w_up = rng.normal(scale=0.6, size=(ep, local_experts, hidden, inter))
    w_down = rng.normal(scale=0.6, size=(ep, local_experts, inter, hidden))
    dout = rng.normal(scale=0.7, size=(ep, batch_local, seq_len, hidden))
    logits = rng.normal(size=(ep, tokens, num_experts))

    def output_weights_hook(w: np.ndarray) -> np.ndarray:
        s = np.sum(w, axis=-1, keepdims=True) + 1e-6
        return (w / s) * 2.5

    def output_weights_hook_vjp(w: np.ndarray, dw_eff: np.ndarray) -> np.ndarray:
        s = np.sum(w, axis=-1, keepdims=True) + 1e-6
        dw_s = dw_eff * 2.5
        return dw_s / s - np.sum(dw_s * w, axis=-1, keepdims=True) / (s * s)

    weights = np.zeros((ep, tokens, k))
    sse = np.zeros((ep, local_rows), dtype=np.int32)
    ise = np.zeros((ep, local_rows), dtype=np.int32)
    clipped_gs = np.zeros((ep, num_experts), dtype=np.int32)
    pack_src_idx = np.zeros((ep, recv_rows), dtype=np.int32)
    pack_valid = np.zeros((ep, recv_rows), dtype=bool)
    unpack_slot_idx = np.zeros((ep, local_rows), dtype=np.int32)
    unpack_valid = np.zeros((ep, local_rows), dtype=bool)

    for p in range(ep):
        idx = np.argsort(-logits[p], axis=-1)[:, :k].astype(np.int32)
        vals = np.take_along_axis(logits[p], idx, axis=-1)
        weights[p] = 1.0 / (1.0 + np.exp(-vals))
        flat = idx.reshape(-1)
        order = np.argsort(flat, kind="stable").astype(np.int32)
        inv = np.empty_like(order)
        inv[order] = np.arange(local_rows, dtype=np.int32)
        sse[p], ise[p] = order, inv
        g = np.bincount(flat, minlength=num_experts).astype(np.int32)
        raw_2d = g.reshape(ep, local_experts)
        raw_send = raw_2d.sum(axis=1)
        raw_ends = np.cumsum(raw_send)
        raw_off = raw_ends - raw_send
        cum = np.cumsum(raw_2d, axis=1)
        ccum = np.minimum(cum, cap)
        prev = np.concatenate([np.zeros((ep, 1), dtype=np.int32), ccum[:, :-1]], axis=1)
        cgs = (ccum - prev).reshape(num_experts)
        clipped_gs[p] = cgs
        kept_send = cgs.reshape(ep, local_experts).sum(axis=1)
        slot_j = np.arange(cap, dtype=np.int32)[None, :]
        pv2 = slot_j < kept_send[:, None]
        pack_valid[p] = pv2.reshape(-1)
        pack_src_idx[p] = np.where(pv2, raw_off[:, None] + slot_j, 0).reshape(-1)
        peer_markers = np.zeros((local_rows,), dtype=np.int32)
        for end in raw_ends[:-1]:
            if end < local_rows:
                peer_markers[end] += 1
        peer_of_row = np.cumsum(peer_markers)
        pos_in_peer = np.arange(local_rows) - raw_off[peer_of_row]
        uv = pos_in_peer < cap
        unpack_valid[p] = uv
        unpack_slot_idx[p] = np.where(uv, peer_of_row * cap + pos_in_peer, 0)

    exp_idx = np.zeros((ep, recv_rows), dtype=np.int32)
    lgs = np.zeros((ep, local_experts), dtype=np.int32)
    lsi = np.zeros((ep, recv_rows), dtype=np.int32)
    lii = np.zeros((ep, recv_rows), dtype=np.int32)
    recv_valid = np.zeros((ep, recv_rows), dtype=bool)
    valid_rows = np.zeros((ep,), dtype=np.int32)

    for p in range(ep):
        local_sizes = clipped_gs[:, p * local_experts : (p + 1) * local_experts]
        lgs[p] = local_sizes.sum(axis=0)
        valid_rows[p] = lgs[p].sum()
        ei2 = np.full((ep, cap), local_experts, dtype=np.int32)
        for src in range(ep):
            pos = 0
            for le in range(local_experts):
                cnt = local_sizes[src, le]
                ei2[src, pos : pos + cnt] = le
                pos += cnt
        exp_idx[p] = ei2.reshape(-1)
        order = np.argsort(exp_idx[p], kind="stable").astype(np.int32)
        inv = np.empty_like(order)
        inv[order] = np.arange(recv_rows, dtype=np.int32)
        lsi[p], lii[p] = order, inv
        recv_valid[p] = exp_idx[p] < local_experts

    def a2a(arr: np.ndarray) -> np.ndarray:
        rest = arr.shape[2:]
        return np.swapaxes(arr.reshape(ep, ep, cap, *rest), 0, 1).reshape(ep, recv_rows, *rest)

    def gmm_fwd(lhs: np.ndarray, rhs: np.ndarray, group_sizes: np.ndarray) -> np.ndarray:
        out = np.full((lhs.shape[0], rhs.shape[2]), np.nan)
        pos = 0
        for e, cnt in enumerate(group_sizes):
            if cnt > 0:
                out[pos : pos + cnt] = lhs[pos : pos + cnt] @ rhs[e]
            pos += cnt
        return out

    def forward_full(x_in, wu_in, wd_in, w_in):
        send = np.zeros((ep, recv_rows, hidden))
        for p in range(ep):
            x2d = x_in[p].reshape(tokens, hidden)
            tok_of_slot = sse[p][pack_src_idx[p]] // k
            send[p] = np.where(pack_valid[p][:, None], x2d[tok_of_slot], 0.0)
        recv = a2a(send)
        x_sorted_all = np.zeros((ep, recv_rows, hidden))
        h_all = np.full((ep, recv_rows, inter), np.nan)
        local_out = np.zeros((ep, recv_rows, hidden))
        for p in range(ep):
            vr = valid_rows[p]
            fv = np.arange(recv_rows) < vr
            xs = np.where(fv[:, None], recv[p][lsi[p]], 0.0)
            x_sorted_all[p] = xs
            pre_p = gmm_fwd(xs, wu_in[p], lgs[p])
            # Ungated relu2: h = max(z, 0)^2 on valid rows, NaN-poisoned tail!
            h_p = np.full_like(pre_p, np.nan)
            h_p[:vr] = np.maximum(pre_p[:vr], 0.0) ** 2
            h_all[p] = h_p
            d_p = gmm_fwd(h_p, wd_in[p], lgs[p])
            lo = np.zeros((recv_rows, hidden))
            for s in range(recv_rows):
                if recv_valid[p, s]:
                    lo[s] = d_p[lii[p, s]]
            local_out[p] = lo
        comb = a2a(local_out)
        out = np.zeros((ep, batch_local, seq_len, hidden))
        for p in range(ep):
            w_eff = output_weights_hook(w_in[p])
            inv2d = ise[p].reshape(tokens, k)
            out2d = np.zeros((tokens, hidden))
            for t in range(tokens):
                for c in range(k):
                    m = inv2d[t, c]
                    if unpack_valid[p, m]:
                        out2d[t] += w_eff[t, c] * comb[p, unpack_slot_idx[p, m]]
            out[p] = out2d.reshape(batch_local, seq_len, hidden)
        return out, x_sorted_all, h_all

    _, x_sorted_saved, h_saved = forward_full(x, w_up, w_down, weights)

    # Exact backward matching _fused_ep_down_gmm_combine_unpermute_bwd(dh_act_bwd="relu2")
    # + _grouped_matmul_relu2_prefused_bwd_bwd (note: pre-activation z is NEVER saved!).
    g_pack = np.zeros((ep, recv_rows, hidden))
    w_pack = np.zeros((ep, recv_rows))
    for p in range(ep):
        w_eff = output_weights_hook(weights[p])
        d2 = dout[p].reshape(tokens, hidden)
        routes = sse[p][pack_src_idx[p]]
        tok_of_slot = routes // k
        w_pack[p] = np.where(pack_valid[p], w_eff.reshape(-1)[routes], 0.0)
        g_pack[p] = np.where(pack_valid[p][:, None], d2[tok_of_slot], 0.0)
    g_recv = a2a(g_pack)
    w_recv = a2a(w_pack)

    d_x_recv = np.zeros((ep, recv_rows, hidden))
    dw_up = np.zeros_like(w_up)
    dw_down = np.zeros_like(w_down)
    dw_recv = np.zeros((ep, recv_rows))

    for p in range(ep):
        vr = valid_rows[p]
        vm = np.arange(recv_rows) < vr
        g_sorted = np.where(vm[:, None], g_recv[p][lsi[p]], 0.0)
        w_sorted = np.where(vm, w_recv[p][lsi[p]], 0.0)
        u = gmm_fwd(g_sorted, np.swapaxes(w_down[p], 1, 2), lgs[p])
        u_clean = np.where(vm[:, None], u, 0.0)
        h_clean = np.where(vm[:, None], h_saved[p], 0.0)
        # Fused down_bwd(dh_act_bwd="relu2") computes dz directly from h (no z saved!).
        dw_s = np.where(vm, np.sum(u_clean * h_clean, axis=-1), 0.0)
        dz = np.where(
            vm[:, None],
            w_sorted[:, None] * u_clean * (2.0 * np.sqrt(np.maximum(h_clean, 0.0))),
            0.0,
        )
        h_sc = np.where(vm[:, None], w_sorted[:, None] * h_clean, 0.0)
        pos = 0
        for e, cnt in enumerate(lgs[p]):
            if cnt > 0:
                dw_down[p, e] = h_sc[pos : pos + cnt].T @ g_sorted[pos : pos + cnt]
            pos += cnt
        # Pure linear up_proj backward consuming dz directly!
        dx_s = gmm_fwd(dz, np.swapaxes(w_up[p], 1, 2), lgs[p])
        pos = 0
        for e, cnt in enumerate(lgs[p]):
            if cnt > 0:
                dw_up[p, e] = x_sorted_saved[p, pos : pos + cnt].T @ dz[pos : pos + cnt]
            pos += cnt
        for s in range(recv_rows):
            if recv_valid[p, s]:
                d_x_recv[p, s] = dx_s[lii[p, s]]
        dw_recv[p] = np.where(recv_valid[p], dw_s[lii[p]], 0.0)

    d_send = a2a(d_x_recv)
    dx = np.zeros_like(x)
    for p in range(ep):
        inv2d = ise[p].reshape(tokens, k)
        dx2d = np.zeros((tokens, hidden))
        for t in range(tokens):
            for c in range(k):
                m = inv2d[t, c]
                if unpack_valid[p, m]:
                    dx2d[t] += d_send[p, unpack_slot_idx[p, m]]
        dx[p] = dx2d.reshape(batch_local, seq_len, hidden)

    dw_pack = a2a(dw_recv)
    dw_router = np.zeros_like(weights)
    for p in range(ep):
        dw_eff = np.where(unpack_valid[p][ise[p]], dw_pack[p][unpack_slot_idx[p][ise[p]]], 0.0).reshape(tokens, k)
        dw_router[p] = output_weights_hook_vjp(weights[p], dw_eff)

    # Central FD of max(z, 0)^2 at z == 0 has O(eps) truncation error (eps^2 / 2*eps = eps/2)
    # because the second derivative jumps from 0 to 2; eps=1e-7 keeps even z==0 well under 1e-6.
    eps = 1e-7
    # Explicitly verify exact zero derivative at the z == 0 token row.
    assert np.allclose(dx[0, 0, 0, :], 0.0, atol=1e-12)

    def loss_of(x_in, wu_in, wd_in, w_in) -> float:
        o, *_ = forward_full(x_in, wu_in, wd_in, w_in)
        return float(np.sum(o * dout))

    for name, arr, grad, arg_idx in (
        ("dw_router", weights, dw_router, 3),
        ("dw_down", w_down, dw_down, 2),
        ("dw_up", w_up, dw_up, 1),
        ("dx", x, dx, 0),
    ):
        assert np.isfinite(grad).all(), f"{name} has non-finite values"
        coords = list(np.ndindex(arr.shape))
        if len(coords) > 64:
            step = max(1, len(coords) // 64)
            coords = coords[::step]
        max_err = 0.0
        for coord in coords:
            args_p = [x, w_up, w_down, weights]
            args_m = [x, w_up, w_down, weights]
            ap = arr.copy()
            am = arr.copy()
            ap[coord] += eps
            am[coord] -= eps
            args_p[arg_idx] = ap
            args_m[arg_idx] = am
            fd = (loss_of(*args_p) - loss_of(*args_m)) / (2.0 * eps)
            max_err = max(max_err, abs(float(grad[coord]) - fd))
        assert max_err < 1e-6, f"cap={cap} {name} max_err={max_err:.3e} >= 1e-6"


@pytest.mark.cpu_ok
def test_nemotron_relu2_moe_fuses_dh_act_bwd_without_relu2_bwd_or_remat_replay(monkeypatch):
    """Real ``NemotronHMoE`` fuses ``dh_act_bwd='relu2'`` on v5, keeps v4 compat, and replays zero up/down GMMs."""
    gmm_calls: list[tuple[tuple[int, ...], tuple[int, ...], bool, str | None]] = []
    drhs_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    fused_bwd_calls: list[tuple[tuple[int, ...], str | None]] = []

    def _fake_gmm(lhs, rhs, group_sizes, *, transpose_rhs=False, fuse_act=None, **kw):
        del group_sizes, kw
        gmm_calls.append(
            (
                tuple(int(d) for d in lhs.shape),
                tuple(int(d) for d in rhs.shape),
                bool(transpose_rhs),
                fuse_act,
            )
        )
        w = rhs[0].T if transpose_rhs else rhs[0]
        y = jnp.matmul(lhs, w)
        if fuse_act == "relu2":
            y = jnp.maximum(y, jnp.asarray(0, dtype=y.dtype)) ** 2
        return y

    def _fake_drhs(lhs, rhs, group_sizes, *, num_groups=None, **kw):
        del group_sizes, kw
        drhs_calls.append((tuple(int(d) for d in lhs.shape), tuple(int(d) for d in rhs.shape)))
        dw0 = jnp.matmul(lhs.T, rhs)
        return jnp.broadcast_to(dw0[None, :, :], (int(num_groups), dw0.shape[0], dw0.shape[1]))

    def _fake_down_bwd_v5(
        g_sorted,
        wd_kernel,
        group_sizes,
        h,
        w_sorted,
        *,
        transpose_rhs=True,
        dh_act_bwd=None,
        preferred_element_type=None,
        precision=None,
        platform=None,
    ):
        del group_sizes, precision, platform
        fused_bwd_calls.append((tuple(int(d) for d in g_sorted.shape), dh_act_bwd))
        out_dt = h.dtype if preferred_element_type is None else preferred_element_type
        w = wd_kernel[0].T if transpose_rhs else wd_kernel[0]
        u = jnp.matmul(g_sorted, w).astype(jnp.float32)
        dw = jnp.sum(u * h.astype(jnp.float32), axis=-1)
        dh = (w_sorted.astype(jnp.float32)[:, None] * u).astype(out_dt)
        h_sc = (w_sorted.astype(jnp.float32)[:, None] * h.astype(jnp.float32)).astype(out_dt)
        return dh, h_sc, dw

    def _fake_down_bwd_v4(
        g_sorted,
        wd_kernel,
        group_sizes,
        h,
        w_sorted,
        *,
        transpose_rhs=True,
        preferred_element_type=None,
        precision=None,
        platform=None,
    ):
        del group_sizes, precision, platform
        fused_bwd_calls.append((tuple(int(d) for d in g_sorted.shape), None))
        out_dt = h.dtype if preferred_element_type is None else preferred_element_type
        w = wd_kernel[0].T if transpose_rhs else wd_kernel[0]
        u = jnp.matmul(g_sorted, w).astype(jnp.float32)
        dw = jnp.sum(u * h.astype(jnp.float32), axis=-1)
        dh = (w_sorted.astype(jnp.float32)[:, None] * u).astype(out_dt)
        h_sc = (w_sorted.astype(jnp.float32)[:, None] * h.astype(jnp.float32)).astype(out_dt)
        return dh, h_sc, dw

    cfg = NemotronHConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        num_hidden_layers=1,
        hybrid_override_pattern="E",
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        n_shared_experts=0,
        mlp_hidden_act="relu2",
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    ep1_mesh = cfg.mesh
    devices = jax.devices()
    ep_cfg = (
        NemotronHConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=64,
            moe_shared_expert_intermediate_size=64,
            num_hidden_layers=1,
            hybrid_override_pattern="E",
            n_routed_experts=16,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            n_shared_experts=0,
            mlp_hidden_act="relu2",
            sharding_axis_dims=(1, 1, 1, 8, 1, 1),
            fsdp_is_ep_bound=False,
            sp_is_ep_bound=False,
            moe_fsdp_shard_expert_weights=False,
            moe_ep_carries_batch=True,
            moe_ep_capacity_factor=1.5,
        )
        if len(devices) >= 8
        else None
    )
    ep8_mesh = ep_cfg.mesh if ep_cfg is not None else None

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr("easydel.layers.moe._moe_module.grouped_matmul", _fake_gmm)
    monkeypatch.setattr("ejkernel.modules.grouped_matmul_drhs", _fake_drhs)
    monkeypatch.setattr("easydel.layers.moe._communication_utils._can_use_masked_gather_kernel", lambda *a, **k: False)
    monkeypatch.setattr(
        "easydel.layers.moe._communication_utils.row_gather_dispatch_unsupported_reason",
        lambda *a, **k: "mocked-host",
    )
    monkeypatch.setattr("ejkernel.modules.row_gather_unsupported_reason", lambda *a, **k: "mocked-host")
    monkeypatch.setattr("easydel.layers.moe._moe_module._try_gpu_moe_route_sort", lambda *a, **k: None)

    with ep1_mesh:
        moe = spx.eval_shape(
            lambda: NemotronHMoE(cfg, layer_idx=0, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        )
        gd, st = spx.export(moe)
        x_spec = jax.ShapeDtypeStruct((1, 8, 32), jnp.bfloat16)

        def _loss(s, x):
            def _layer(ss, xx):
                out, _ = spx.bind(gd, ss).forward(xx)
                return out

            out = jax.remat(_layer, policy=_save_moe_up_fwd_policy)(s, x)
            return jnp.sum(out.astype(jnp.float32))

        # 1) v5 ejkernel (with dh_act_bwd): full prefused relu2 up+down backward, 0 remat replay, 0 standalone sqrt!
        monkeypatch.setattr(
            "easydel.layers.moe._moe_module._resolve_grouped_matmul_down_bwd_fused", lambda: _fake_down_bwd_v5
        )
        assert _grouped_matmul_down_bwd_supports_dh_act_bwd() is True
        gmm_calls.clear()
        drhs_calls.clear()
        fused_bwd_calls.clear()
        closed_v5 = jax.make_jaxpr(jax.value_and_grad(_loss, argnums=(0, 1)))(st, x_spec)
        assert fused_bwd_calls == [((16, 32), "relu2")]
        # Verify zero standalone sqrt (relu2_bwd) ops exist anywhere in the jaxpr!
        sqrt_eqns = [e for e in _collect_eqns(closed_v5) if e.primitive.name == "sqrt"]
        assert sqrt_eqns == [], f"Unexpected standalone relu2_bwd sqrt ops: {sqrt_eqns}"
        # Count lowered dot_general eqns with expert rows (16, ...):
        # Expected exact 6: up_fwd, down_fwd, down_bwd_fused, down_drhs, up_dlhs, up_drhs.
        expert_dots = [
            (tuple(v.aval.shape for v in e.invars), e.outvars[0].aval.shape)
            for e in _collect_eqns(closed_v5)
            if e.primitive.name == "dot_general" and any(16 in v.aval.shape for v in e.invars)
        ]
        assert len(expert_dots) == 6, f"Expected exact 6 expert GMM dots (0 remat replay), got {expert_dots}"

        # 2) v4 ejkernel (without dh_act_bwd): gracefully skips prefused relu2 and STILL uses v4 down_bwd_fused!
        monkeypatch.setattr(
            "easydel.layers.moe._moe_module._resolve_grouped_matmul_down_bwd_fused", lambda: _fake_down_bwd_v4
        )
        assert _grouped_matmul_down_bwd_supports_dh_act_bwd() is False
        fused_bwd_calls.clear()
        jax.make_jaxpr(jax.value_and_grad(_loss, argnums=(0, 1)))(st, x_spec)
        assert fused_bwd_calls == [((16, 32), None)]

        # 3) Base ejkernel (no grouped_matmul_down_bwd_fused): graceful fallback without errors.
        monkeypatch.setattr("easydel.layers.moe._moe_module._resolve_grouped_matmul_down_bwd_fused", lambda: None)
        assert _grouped_matmul_down_bwd_supports_dh_act_bwd() is False
        jax.make_jaxpr(jax.value_and_grad(_loss, argnums=(0, 1)))(st, x_spec)

    # 4) EP=8 (ep8_carries) with v5 ejkernel also fuses dh_act_bwd="relu2" cleanly!
    if ep_cfg is None or ep8_mesh is None:
        pytest.skip("Requires 8 host devices for EP=8 check")
    monkeypatch.setattr(
        "easydel.layers.moe._moe_module._resolve_grouped_matmul_down_bwd_fused", lambda: _fake_down_bwd_v5
    )
    with ep8_mesh:
        ep_moe = spx.eval_shape(
            lambda: NemotronHMoE(ep_cfg, layer_idx=0, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        )
        ep_gd, ep_st = spx.export(ep_moe)
        ep_x_spec = jax.ShapeDtypeStruct((8, 8, 32), jnp.bfloat16)

        def _ep_loss(s, x):
            def _layer(ss, xx):
                out, _ = spx.bind(ep_gd, ss).forward(xx)
                return out

            out = jax.remat(_layer, policy=_save_attn_ssm_full_moe_fwd_policy)(s, x)
            return jnp.sum(out.astype(jnp.float32))

        fused_bwd_calls.clear()
        closed_ep = jax.make_jaxpr(jax.value_and_grad(_ep_loss, argnums=(0, 1)))(ep_st, ep_x_spec)
        assert len(fused_bwd_calls) == 1 and fused_bwd_calls[0][1] == "relu2"
        assert [e for e in _collect_eqns(closed_ep) if e.primitive.name == "sqrt"] == []
        ep_a2as = [tuple(e.outvars[0].aval.shape) for e in _collect_eqns(closed_ep) if e.primitive.name == "all_to_all"]
        ep_wide_a2as = [s for s in ep_a2as if len(s) == 2 and s[1] == 32]
        assert len(ep_wide_a2as) == 4, f"Expected 4 full-width A2As on EP=8 relu2 MoE, got {ep_a2as}"


@pytest.mark.cpu_ok
def test_save_attn_ssm_third_and_quarter_moe_fwd_40l_and_48l_layer_counts():
    """Finer selective-MoE policies save exact 1/3 and 1/4 fractions across 40L and 48L hybrid models."""
    from easydel.infra.etils import EasyDeLGradientCheckPointers
    from easydel.infra.utils import (
        SELECTIVE_FWD_REMAT_POLICIES,
        get_gradient_checkpoint_policy,
        resolve_hybrid_remat_layer_cls,
    )

    class _DummyHybridLayer(spx.Module):
        def forward(self, x):
            return x

    for enum_val, name, exp_40, exp_48 in (
        (EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_THIRD_MOE_FWD, "save_attn_ssm_third_moe_fwd", 14, 16),
        (EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_QUARTER_MOE_FWD, "save_attn_ssm_quarter_moe_fwd", 10, 12),
    ):
        assert enum_val.value == name
        assert EasyDeLGradientCheckPointers(name) is enum_val
        assert name in SELECTIVE_FWD_REMAT_POLICIES
        assert get_gradient_checkpoint_policy(name) is _save_attn_ssm_moe_fwd_policy

        saved_40 = sum(
            "moe_up_fwd"
            in resolve_hybrid_remat_layer_cls(
                _DummyHybridLayer,
                policy=name,
                is_full_attention=(i % 4 == 3),
                is_moe=True,
                layer_idx=i,
            ).__name__
            for i in range(40)
        )
        saved_48 = sum(
            "moe_up_fwd"
            in resolve_hybrid_remat_layer_cls(
                _DummyHybridLayer,
                policy=name,
                is_full_attention=(i % 4 == 3),
                is_moe=True,
                layer_idx=i,
            ).__name__
            for i in range(48)
        )
        assert saved_40 == exp_40
        assert saved_48 == exp_48


@pytest.mark.cpu_ok
def test_ep_zero1_opt_pspecs_and_shard_map_apply_contracts():
    """Verify ZeRO-1 non-expert optimizer sharding over ``ep`` (symbolic shard_map + bit-exact AdamW)."""
    import optax
    from easydel.trainers.fused_optimizers import fused_adamw
    from easydel.trainers.grad_sync import (
        build_ep_zero1_opt_pspecs,
        gather_param_tree_in_shard_map,
        reduce_grad_tree_in_shard_map,
        resolve_grad_sync_plan,
        slice_param_tree_in_shard_map,
    )
    from jax.sharding import NamedSharding

    devices = jax.devices()
    if len(devices) < 8:
        pytest.skip("Requires 8 host devices for EP=8 symbolic ZeRO-1 check")

    # 6-axis EasyDeL ep8_carries mesh where fsdp=1 and tp=1 (so P("fsdp", "tp") is physically replicated).
    mesh = Mesh(np.array(devices[:8]).reshape(1, 1, 1, 8, 1, 1), ("pp", "dp", "fsdp", "ep", "tp", "sp"))
    p_shapes = {
        "expert_w": jax.ShapeDtypeStruct((16, 32, 64), jnp.bfloat16),
        "dense_dim0": jax.ShapeDtypeStruct((256, 64), jnp.bfloat16),
        "dense_dim1": jax.ShapeDtypeStruct((64, 512), jnp.bfloat16),
        "tiny_norm": jax.ShapeDtypeStruct((64,), jnp.bfloat16),
    }
    p_shardings = {
        "expert_w": NamedSharding(mesh, PartitionSpec("ep", None, None)),
        "dense_dim0": NamedSharding(mesh, PartitionSpec("fsdp", "tp")),
        "dense_dim1": NamedSharding(mesh, PartitionSpec("fsdp", "tp")),
        "tiny_norm": NamedSharding(mesh, PartitionSpec("fsdp")),
    }
    plan = resolve_grad_sync_plan("ep_once", mesh, p_shardings, param_shapes=p_shapes)
    assert plan is not None
    opt_ps = build_ep_zero1_opt_pspecs(plan, p_shapes, min_shard_elements=1024)
    assert opt_ps["expert_w"] == PartitionSpec("ep", None, None)
    assert opt_ps["dense_dim0"] == PartitionSpec("ep", "tp")
    assert opt_ps["dense_dim1"] == PartitionSpec("fsdp", "ep")
    assert opt_ps["tiny_norm"] == PartitionSpec("fsdp")

    # Non-ep_once plans return param_pspecs untouched.
    fsdp_mesh = Mesh(np.array(devices[:8]).reshape(1, 1, 8, 1, 1, 1), ("pp", "dp", "fsdp", "ep", "tp", "sp"))
    z1_plan = resolve_grad_sync_plan(
        "zero1",
        fsdp_mesh,
        {"w": NamedSharding(fsdp_mesh, PartitionSpec("fsdp", None))},
        param_shapes={"w": jax.ShapeDtypeStruct((256, 64), jnp.bfloat16)},
    )
    assert z1_plan is not None
    assert build_ep_zero1_opt_pspecs(z1_plan, {"w": jax.ShapeDtypeStruct((256, 64), jnp.bfloat16)}) == (
        z1_plan.param_pspecs
    )

    # Symbolically trace apply_grads_step inside shard_map with fused_adamw.
    tx = fused_adamw(learning_rate=1e-3, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1, mu_dtype=jnp.bfloat16)
    opt_sds = jax.eval_shape(tx.init, p_shapes)
    opt_state_pspecs = {"mu": opt_ps, "nu": opt_ps, "count": PartitionSpec()}
    g_sds = jax.tree_util.tree_map(
        lambda x, lead: jax.ShapeDtypeStruct((plan.sync_size, *x.shape) if lead else x.shape, x.dtype),
        p_shapes,
        plan.grad_acc_needs_leading_axis,
    )

    def _apply_step(p_loc, o_loc, g_a):
        grads_sh = reduce_grad_tree_in_shard_map(g_a, plan, divisor=float(plan.sync_size * 4), target_pspecs=opt_ps)
        p_sh = slice_param_tree_in_shard_map(p_loc, plan.param_pspecs, opt_ps, sync_axes=plan.sync_axes)
        updates_sh, new_o = tx.update(grads_sh, o_loc, p_sh)
        new_p_sh = optax.apply_updates(p_sh, updates_sh)
        new_p = gather_param_tree_in_shard_map(new_p_sh, opt_ps, plan.param_pspecs, sync_axes=plan.sync_axes)
        return new_p, new_o

    sm_apply = jax.shard_map(
        _apply_step,
        mesh=mesh,
        in_specs=(plan.param_pspecs, opt_state_pspecs, plan.grad_acc_pspecs),
        out_specs=(plan.param_pspecs, opt_state_pspecs),
        check_vma=False,
    )
    closed = jax.make_jaxpr(sm_apply)(p_shapes, opt_sds, g_sds)
    eqns = _collect_eqns(closed)
    # 2 sharded dense leaves -> 2 psum_scatter + 2 all_gather; 1 tiny leaf -> 1 psum; 0 collectives on expert_w!
    psum_scatters = [e for e in eqns if e.primitive.name == "reduce_scatter"]
    all_gathers = [e for e in eqns if e.primitive.name == "all_gather"]
    psums = [e for e in eqns if e.primitive.name == "psum"]
    assert len(psum_scatters) == 2, f"Expected 2 reduce_scatters for 2 dense leaves, got {len(psum_scatters)}"
    assert len(all_gathers) == 2, f"Expected 2 all_gathers for 2 dense leaves, got {len(all_gathers)}"
    assert len(psums) == 1, f"Expected 1 psum for tiny_norm, got {len(psums)}"

    # Pure-NumPy bit-exact 3-step AdamW parity: replicated ep_once vs ZeRO-1 sharded ep_once across 8 ranks.
    rng = np.random.default_rng(2026)
    ep = 8
    lr, b1, b2, eps, wd = 1e-3, 0.9, 0.95, 1e-8, 0.1
    for shape, shard_axis in [((32, 16), 0), ((16, 48), 1)]:
        p_ref = rng.normal(size=shape).astype(np.float32)
        m_ref = np.zeros_like(p_ref)
        v_ref = np.zeros_like(p_ref)

        p_z1 = p_ref.copy()
        m_z1_shards = [s.copy() for s in np.split(m_ref, ep, axis=shard_axis)]
        v_z1_shards = [s.copy() for s in np.split(v_ref, ep, axis=shard_axis)]

        for step in range(1, 4):
            g_ranks = rng.normal(size=(ep, *shape)).astype(np.float32)
            bc1 = np.float32(1.0 - b1**step)
            bc2 = np.float32(1.0 - b2**step)

            # Reference: full psum + elementwise AdamW.
            g_avg = np.sum(g_ranks, axis=0) * np.float32(1.0 / ep)
            m_ref = np.float32(b1) * m_ref + np.float32(1.0 - b1) * g_avg
            v_ref = np.float32(b2) * v_ref + np.float32(1.0 - b2) * (g_avg * g_avg)
            upd_ref = -np.float32(lr) * (
                (m_ref / bc1) / (np.sqrt(v_ref / bc2) + np.float32(eps)) + np.float32(wd) * p_ref
            )
            p_ref = p_ref + upd_ref

            # ZeRO-1: psum_scatter along shard_axis -> local slice -> AdamW -> all_gather along shard_axis.
            p_shards_in = np.split(p_z1, ep, axis=shard_axis)
            g_sum_shards = np.split(np.sum(g_ranks, axis=0), ep, axis=shard_axis)
            new_p_shards = []
            for r in range(ep):
                g_r = g_sum_shards[r] * np.float32(1.0 / ep)
                m_z1_shards[r] = np.float32(b1) * m_z1_shards[r] + np.float32(1.0 - b1) * g_r
                v_z1_shards[r] = np.float32(b2) * v_z1_shards[r] + np.float32(1.0 - b2) * (g_r * g_r)
                upd_r = -np.float32(lr) * (
                    (m_z1_shards[r] / bc1) / (np.sqrt(v_z1_shards[r] / bc2) + np.float32(eps))
                    + np.float32(wd) * p_shards_in[r]
                )
                new_p_shards.append(p_shards_in[r] + upd_r)
            p_z1 = np.concatenate(new_p_shards, axis=shard_axis)

        assert np.array_equal(p_z1, p_ref)
        assert np.array_equal(np.concatenate(m_z1_shards, axis=shard_axis), m_ref)
        assert np.array_equal(np.concatenate(v_z1_shards, axis=shard_axis), v_ref)


@pytest.mark.cpu_ok
def test_ep_route_meta_and_moe_dispatch_remat_eliminate_ag_and_sort_replay(monkeypatch):
    """Verify ``moe_route_meta`` cuts EP ``all_gather`` 2->1 and ``save_attn_ssm_moe_dispatch_fwd`` cuts wide A2A 5->4."""
    from easydel.infra.etils import EasyDeLGradientCheckPointers
    from easydel.infra.utils import (
        SELECTIVE_FWD_REMAT_POLICIES,
        _save_attn_ssm_moe_dispatch_fwd_policy,
        _save_ssm_moe_dispatch_fwd_policy,
        _save_ssm_moe_up_fwd_policy,
        get_gradient_checkpoint_policy,
        resolve_hybrid_remat_layer_cls,
    )
    from easydel.modules.kimi_linear.modeling_kimi_linear import KimiSparseMoeBlock

    class _DummyHybridLayer(spx.Module):
        def forward(self, x):
            return x

    for enum_val, name, expected_disp_40 in (
        (EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_HALF_DISPATCH_FWD, "save_attn_ssm_moe_half_dispatch_fwd", 20),
        (EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_MOE_DISPATCH_FWD, "save_attn_ssm_moe_dispatch_fwd", 40),
    ):
        assert enum_val.value == name
        assert name in SELECTIVE_FWD_REMAT_POLICIES
        assert get_gradient_checkpoint_policy(name) is _save_attn_ssm_moe_dispatch_fwd_policy
        disp_40 = sum(
            "moe_dispatch_fwd"
            in resolve_hybrid_remat_layer_cls(
                _DummyHybridLayer,
                policy=name,
                is_full_attention=(i % 4 == 3),
                is_moe=True,
                layer_idx=i,
            ).__name__
            for i in range(40)
        )
        assert disp_40 == expected_disp_40

    devices = jax.devices()
    if len(devices) < 8:
        pytest.skip("Requires 8 host devices for EP=8 symbolic collective audit")

    sh_kw = dict(
        sharding_axis_dims=(1, 1, 1, 8, 1, 1),
        fsdp_is_ep_bound=False,
        sp_is_ep_bound=False,
        moe_fsdp_shard_expert_weights=False,
        moe_ep_carries_batch=True,
        use_ring_of_experts=False,
    )
    kcfg = KimiLinearConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=32,
        num_experts_per_token=4,
        num_shared_experts=0,
        moe_intermediate_size=64,
        first_k_dense_replace=0,
        moe_layer_freq=1,
        routed_scaling_factor=2.446,
        moe_router_activation_func="sigmoid",
        moe_renormalize=True,
        **sh_kw,
    )
    kcfg.moe_ep_capacity_factor = 1.25
    mesh = kcfg.mesh

    def _fake_gmm(lhs, rhs, gs, *, transpose_rhs=False, fuse_act=None, **kw):
        del gs, kw
        w = rhs[0].T if transpose_rhs else rhs[0]
        y = lhs @ w
        if fuse_act == "swiglu":
            g, u = jnp.split(y, 2, axis=-1)
            y = jax.nn.silu(g) * u
        return y

    def _fake_drhs(lhs, rhs, gs, *, num_groups=None, **kw):
        del gs, kw
        dw0 = lhs.T @ rhs
        return jnp.broadcast_to(dw0[None, :, :], (int(num_groups), dw0.shape[0], dw0.shape[1]))

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr("easydel.layers.moe._moe_module.grouped_matmul", _fake_gmm)
    monkeypatch.setattr("easydel.layers.moe._moe_module._resolve_grouped_matmul_down_bwd_fused", lambda: None)
    monkeypatch.setattr("ejkernel.modules.grouped_matmul_drhs", _fake_drhs)
    monkeypatch.setattr("easydel.layers.moe._communication_utils._can_use_masked_gather_kernel", lambda *a, **k: False)
    monkeypatch.setattr(
        "easydel.layers.moe._communication_utils.row_gather_dispatch_unsupported_reason",
        lambda *a, **k: "mocked",
    )
    monkeypatch.setattr("ejkernel.modules.row_gather_unsupported_reason", lambda *a, **k: "mocked")
    monkeypatch.setattr("easydel.layers.moe._communication_utils._try_gpu_moe_route_sort", lambda *a, **k: None)
    monkeypatch.setattr("easydel.layers.moe._moe_module._try_gpu_moe_route_sort", lambda *a, **k: None)

    with mesh:
        blk = spx.eval_shape(
            lambda: KimiSparseMoeBlock(kcfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        )
        gd, st = spx.export(blk)
        x_spec = jax.ShapeDtypeStruct((8, 64, 64), jnp.bfloat16)

        def _audit(pol):
            def _loss(s, x):
                def _layer(ss, xx):
                    out, _ = spx.bind(gd, ss).forward(xx)
                    return out

                return jnp.sum(jax.remat(_layer, policy=pol)(s, x).astype(jnp.float32))

            closed = jax.make_jaxpr(jax.value_and_grad(_loss, argnums=(0, 1)))(st, x_spec)
            eqns = _collect_eqns(closed)
            ags = [e for e in eqns if e.primitive.name == "all_gather"]
            wide_a2as = [
                e
                for e in eqns
                if e.primitive.name == "all_to_all"
                and len(e.outvars[0].aval.shape) == 2
                and e.outvars[0].aval.shape[1] == 64
            ]
            sorts = [e for e in eqns if e.primitive.name == "sort"]
            return len(ags), len(wide_a2as), len(sorts)

        # Under save_attn_ssm_moe_fwd: only 1 all_gather (down from 2!), 5 wide A2As, no route_sort replay.
        ags_moe, a2a_moe, sorts_moe = _audit(_save_ssm_moe_up_fwd_policy)
        assert ags_moe == 1, f"Expected 1 all_gather per layer (0 replay), got {ags_moe}"
        assert a2a_moe == 5, f"Expected 5 wide A2As under save_attn_ssm_moe_fwd, got {a2a_moe}"

        # Under save_attn_ssm_moe_dispatch_fwd: 1 all_gather + exact minimum 4 wide A2As!
        ags_disp, a2a_disp, sorts_disp = _audit(_save_ssm_moe_dispatch_fwd_policy)
        assert ags_disp == 1, f"Expected 1 all_gather per layer, got {ags_disp}"
        assert a2a_disp == 4, f"Expected exact 4 wide A2As under save_attn_ssm_moe_dispatch_fwd, got {a2a_disp}"
        assert sorts_moe == sorts_disp


@pytest.mark.cpu_ok
def test_w15_v7_fine_remat_presets_all_five_models_exact_counts_and_invariants():
    """Verify exact saved MoE/WY layer counts across all 5 full-depth models plus registry/ParallelLinear invariants."""
    import typing as tp

    from easydel.infra.etils import AVAILABLE_GRADIENT_CHECKPOINTS, EasyDeLGradientCheckPointers
    from easydel.infra.utils import (
        SELECTIVE_FWD_REMAT_POLICIES,
        auto_remat,
        get_gradient_checkpoint_policy,
    )
    from easydel.layers import ColumnParallelLinear
    from easydel.modules.kimi_linear import KimiLinearConfig, KimiLinearForCausalLM
    from easydel.modules.nemotron_h import NemotronHConfig, NemotronHForCausalLM
    from easydel.modules.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
    from easydel.modules.qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    from easydel.modules.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    # 1. Every EasyDeLGradientCheckPointers value must appear in AVAILABLE_GRADIENT_CHECKPOINTS.
    avail = set(tp.get_args(AVAILABLE_GRADIENT_CHECKPOINTS))
    enum_vals = {member.value for member in EasyDeLGradientCheckPointers}
    assert enum_vals == avail

    # 2. Every selective forward policy must leave ParallelLinear unwrapped (no global lm_head remat leak).
    class _ProbeLinear(ColumnParallelLinear):
        pass

    orig_forward = _ProbeLinear.forward
    for pol_name in sorted(SELECTIVE_FWD_REMAT_POLICIES):
        pol_fn = get_gradient_checkpoint_policy(pol_name)
        assert auto_remat(_ProbeLinear, policy=pol_fn) is _ProbeLinear
        assert _ProbeLinear.forward is orig_forward
        assert not getattr(_ProbeLinear.forward, "_easydel_auto_remat_wrapped", False)

    # 3. Exact saved MoE & WY layer counts on all 5 real full-depth architectures (lazy_init, 0 array compute).
    nemotron_pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
    assert len(nemotron_pattern) == 52 and nemotron_pattern.count("E") == 23 and nemotron_pattern.count("M") == 23

    def _nemotron_counts(policy: str) -> tuple[int, int]:
        cfg = NemotronHConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=52,
            hybrid_override_pattern=nemotron_pattern,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            mamba_num_heads=4,
            mamba_head_dim=16,
            ssm_state_size=16,
            n_groups=2,
            chunk_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            moe_shared_expert_intermediate_size=32,
            n_group=1,
            topk_group=1,
            gradient_checkpointing=policy,
        )
        m = NemotronHForCausalLM.lazy_init(config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        moe_saved = sum(
            "MoeUpFwd" in type(m.model.layers[i]).__name__ for i in range(52) if cfg.layers_block_type[i] == "moe"
        )
        ssm_saved = sum(
            "Ssm" in type(m.model.layers[i]).__name__
            for i in range(52)
            if cfg.layers_block_type[i] == "linear_attention"
        )
        return moe_saved, ssm_saved

    def _qwen35_counts(policy: str) -> tuple[int, int]:
        cfg = Qwen3_5MoeTextConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=40,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            full_attention_interval=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            gradient_checkpointing=policy,
        )
        m = Qwen3_5MoeForCausalLM.lazy_init(config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        moe_saved = sum("moe_up_fwd" in type(layer).__name__ for layer in m.model.layers)
        wy_saved = sum("ssm_wy_" in type(layer).__name__ for layer in m.model.layers)
        return moe_saved, wy_saved

    def _kimi_counts(policy: str) -> tuple[int, int]:
        full_layers = [4, 8, 12, 16, 20, 24, 27]
        cfg = KimiLinearConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=27,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=32,
            kv_lora_rank=32,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            mla_use_nope=True,
            num_experts=8,
            num_experts_per_token=2,
            num_shared_experts=1,
            moe_intermediate_size=64,
            first_k_dense_replace=1,
            moe_layer_freq=1,
            linear_attn_config={
                "num_heads": 4,
                "head_dim": 32,
                "short_conv_kernel_size": 4,
                "full_attn_layers": full_layers,
            },
            gradient_checkpointing=policy,
        )
        m = KimiLinearForCausalLM.lazy_init(config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        moe_saved = sum("moe_up_fwd" in type(layer).__name__ for layer in m.model.layers)
        wy_saved = sum("ssm_wy_" in type(layer).__name__ for layer in m.model.layers)
        return moe_saved, wy_saved

    def _qwen4_moe_counts(policy: str) -> tuple[int, int]:
        cfg = Qwen4MoeTextConfig(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=40,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=256,
            full_attention_interval=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=64,
            indexer_budget=64,
            indexer_compress_ratio=4,
            hc_count=4,
            hc_lowrank=64,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            bos_token_id=1,
            eos_token_id=2,
            gradient_checkpointing=policy,
        )
        m = Qwen4MoeForCausalLM.lazy_init(config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        moe_saved = sum("moe_up_fwd" in type(layer).__name__ for layer in m.model.layers)
        wy_saved = sum("ssm_wy_" in type(layer).__name__ for layer in m.model.layers)
        return moe_saved, wy_saved

    def _qwen4_exp_counts(policy: str) -> tuple[int, int]:
        cfg = Qwen4ExpTextConfig(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=256,
            full_attention_interval=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=64,
            indexer_budget=64,
            indexer_compress_ratio=4,
            hc_count=4,
            hc_lowrank=64,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            bos_token_id=1,
            eos_token_id=2,
            gradient_checkpointing=policy,
        )
        m = Qwen4ExpForCausalLM.lazy_init(config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        moe_saved = sum("moe_up_fwd" in type(layer).__name__ for layer in m.model.layers)
        wy_saved = sum("ssm_wy_" in type(layer).__name__ for layer in m.model.layers)
        return moe_saved, wy_saved

    # Nemotron 3.5 (52L: 23 MoE, 23 Mamba)
    assert _nemotron_counts("save_attn_ssm_quarter_moe_fwd") == (6, 23)
    assert _nemotron_counts("save_attn_ssm_third_moe_fwd") == (8, 23)
    assert _nemotron_counts("save_attn_ssm_five_twelfths_moe_fwd") == (10, 23)
    assert _nemotron_counts("save_attn_ssm_half_moe_fwd") == (14, 23)
    assert _nemotron_counts("save_attn_ssm_60pct_moe_fwd") == (14, 23)
    assert _nemotron_counts("save_attn_ssm_60pct_moe_quarter_wy_fwd") == (14, 23)
    assert _nemotron_counts("save_attn_ssm_60pct_moe_half_wy_fwd") == (14, 23)
    assert _nemotron_counts("save_attn_ssm_60pct_moe_wy_fwd") == (14, 23)
    assert _nemotron_counts("save_attn_ssm_65pct_moe_fwd") == (15, 23)
    assert _nemotron_counts("save_attn_ssm_two_thirds_moe_fwd") == (15, 23)
    assert _nemotron_counts("save_attn_ssm_70pct_moe_fwd") == (16, 23)
    assert _nemotron_counts("save_attn_ssm_three_quarters_moe_fwd") == (17, 23)
    assert _nemotron_counts("save_attn_ssm_most_moe_fwd") == (19, 23)
    assert _nemotron_counts("save_attn_ssm_90pct_moe_fwd") == (21, 23)
    assert _nemotron_counts("save_attn_ssm_near_all_moe_fwd") == (22, 23)
    assert _nemotron_counts("save_attn_ssm_moe_fwd") == (23, 23)
    assert _nemotron_counts("save_attn_ssm_moe_two_thirds_wy_fwd") == (23, 23)
    assert _nemotron_counts("save_attn_ssm_moe_70pct_wy_fwd") == (23, 23)
    assert _nemotron_counts("save_attn_ssm_moe_three_quarters_wy_fwd") == (23, 23)
    assert _nemotron_counts("save_attn_ssm_moe_80pct_wy_fwd") == (23, 23)
    assert _nemotron_counts("save_attn_ssm_moe_90pct_wy_fwd") == (23, 23)

    # Qwen3.5 (40L: 40 MoE, 30 GDR)
    assert _qwen35_counts("save_attn_ssm_five_twelfths_moe_fwd") == (16, 0)
    assert _qwen35_counts("save_attn_ssm_60pct_moe_fwd") == (24, 0)
    assert _qwen35_counts("save_attn_ssm_60pct_moe_quarter_wy_fwd") == (24, 8)
    assert _qwen35_counts("save_attn_ssm_60pct_moe_half_wy_fwd") == (24, 15)
    assert _qwen35_counts("save_attn_ssm_60pct_moe_wy_fwd") == (24, 30)
    assert _qwen35_counts("save_attn_ssm_65pct_moe_fwd") == (26, 0)
    assert _qwen35_counts("save_attn_ssm_two_thirds_moe_fwd") == (26, 0)
    assert _qwen35_counts("save_attn_ssm_70pct_moe_fwd") == (28, 0)
    assert _qwen35_counts("save_attn_ssm_three_quarters_moe_fwd") == (30, 0)
    assert _qwen35_counts("save_attn_ssm_90pct_moe_fwd") == (36, 0)
    assert _qwen35_counts("save_attn_ssm_near_all_moe_fwd") == (39, 0)
    assert _qwen35_counts("save_attn_ssm_moe_half_wy_fwd") == (40, 15)
    assert _qwen35_counts("save_attn_ssm_moe_two_thirds_wy_fwd") == (40, 20)
    assert _qwen35_counts("save_attn_ssm_moe_70pct_wy_fwd") == (40, 21)
    assert _qwen35_counts("save_attn_ssm_moe_three_quarters_wy_fwd") == (40, 22)
    assert _qwen35_counts("save_attn_ssm_moe_80pct_wy_fwd") == (40, 24)
    assert _qwen35_counts("save_attn_ssm_moe_90pct_wy_fwd") == (40, 27)

    # Kimi-K3 (27L: 1 dense + 26 MoE, 20 KDA + 7 MLA)
    assert _kimi_counts("save_attn_ssm_quarter_moe_fwd") == (7, 0)
    assert _kimi_counts("save_attn_ssm_third_moe_fwd") == (9, 0)
    assert _kimi_counts("save_attn_ssm_five_twelfths_moe_fwd") == (11, 0)
    assert _kimi_counts("save_attn_ssm_half_moe_fwd") == (13, 0)
    assert _kimi_counts("save_attn_ssm_60pct_moe_fwd") == (16, 0)
    assert _kimi_counts("save_attn_ssm_60pct_moe_quarter_wy_fwd") == (16, 5)
    assert _kimi_counts("save_attn_ssm_60pct_moe_half_wy_fwd") == (16, 10)
    assert _kimi_counts("save_attn_ssm_60pct_moe_wy_fwd") == (16, 20)
    assert _kimi_counts("save_attn_ssm_65pct_moe_fwd") == (17, 0)
    assert _kimi_counts("save_attn_ssm_two_thirds_moe_fwd") == (17, 0)
    assert _kimi_counts("save_attn_ssm_70pct_moe_fwd") == (18, 0)
    assert _kimi_counts("save_attn_ssm_three_quarters_moe_fwd") == (19, 0)
    assert _kimi_counts("save_attn_ssm_most_moe_fwd") == (21, 0)
    assert _kimi_counts("save_attn_ssm_90pct_moe_fwd") == (23, 0)
    assert _kimi_counts("save_attn_ssm_near_all_moe_fwd") == (25, 0)
    assert _kimi_counts("save_attn_ssm_moe_two_thirds_wy_fwd") == (26, 13)
    assert _kimi_counts("save_attn_ssm_moe_70pct_wy_fwd") == (26, 14)
    assert _kimi_counts("save_attn_ssm_moe_three_quarters_wy_fwd") == (26, 15)
    assert _kimi_counts("save_attn_ssm_moe_80pct_wy_fwd") == (26, 16)
    assert _kimi_counts("save_attn_ssm_moe_90pct_wy_fwd") == (26, 18)

    # Qwen4-MoE (40L: 40 MoE, 30 GDR)
    assert _qwen4_moe_counts("save_attn_ssm_quarter_moe_fwd") == (10, 0)
    assert _qwen4_moe_counts("save_attn_ssm_third_moe_fwd") == (14, 0)
    assert _qwen4_moe_counts("save_attn_ssm_five_twelfths_moe_fwd") == (16, 0)
    assert _qwen4_moe_counts("save_attn_ssm_half_moe_fwd") == (20, 0)
    assert _qwen4_moe_counts("save_attn_ssm_60pct_moe_fwd") == (24, 0)
    assert _qwen4_moe_counts("save_attn_ssm_60pct_moe_quarter_wy_fwd") == (24, 8)
    assert _qwen4_moe_counts("save_attn_ssm_60pct_moe_half_wy_fwd") == (24, 15)
    assert _qwen4_moe_counts("save_attn_ssm_60pct_moe_wy_fwd") == (24, 30)
    assert _qwen4_moe_counts("save_attn_ssm_65pct_moe_fwd") == (26, 0)
    assert _qwen4_moe_counts("save_attn_ssm_two_thirds_moe_fwd") == (26, 0)
    assert _qwen4_moe_counts("save_attn_ssm_70pct_moe_fwd") == (28, 0)
    assert _qwen4_moe_counts("save_attn_ssm_three_quarters_moe_fwd") == (30, 0)
    assert _qwen4_moe_counts("save_attn_ssm_90pct_moe_fwd") == (36, 0)
    assert _qwen4_moe_counts("save_attn_ssm_near_all_moe_fwd") == (39, 0)
    assert _qwen4_moe_counts("save_attn_ssm_moe_two_thirds_wy_fwd") == (40, 20)
    assert _qwen4_moe_counts("save_attn_ssm_moe_70pct_wy_fwd") == (40, 21)
    assert _qwen4_moe_counts("save_attn_ssm_moe_three_quarters_wy_fwd") == (40, 22)
    assert _qwen4_moe_counts("save_attn_ssm_moe_80pct_wy_fwd") == (40, 24)
    assert _qwen4_moe_counts("save_attn_ssm_moe_90pct_wy_fwd") == (40, 27)

    # Qwen4-Exp (48L: 48 MoE, 36 GDR)
    assert _qwen4_exp_counts("save_attn_ssm_quarter_moe_fwd") == (12, 0)
    assert _qwen4_exp_counts("save_attn_ssm_third_moe_fwd") == (16, 0)
    assert _qwen4_exp_counts("save_attn_ssm_five_twelfths_moe_fwd") == (20, 0)
    assert _qwen4_exp_counts("save_attn_ssm_half_moe_fwd") == (24, 0)
    assert _qwen4_exp_counts("save_attn_ssm_60pct_moe_fwd") == (29, 0)
    assert _qwen4_exp_counts("save_attn_ssm_60pct_moe_quarter_wy_fwd") == (29, 9)
    assert _qwen4_exp_counts("save_attn_ssm_60pct_moe_half_wy_fwd") == (29, 18)
    assert _qwen4_exp_counts("save_attn_ssm_60pct_moe_wy_fwd") == (29, 36)
    assert _qwen4_exp_counts("save_attn_ssm_65pct_moe_fwd") == (31, 0)
    assert _qwen4_exp_counts("save_attn_ssm_two_thirds_moe_fwd") == (32, 0)
    assert _qwen4_exp_counts("save_attn_ssm_70pct_moe_fwd") == (33, 0)
    assert _qwen4_exp_counts("save_attn_ssm_three_quarters_moe_fwd") == (36, 0)
    assert _qwen4_exp_counts("save_attn_ssm_90pct_moe_fwd") == (44, 0)
    assert _qwen4_exp_counts("save_attn_ssm_near_all_moe_fwd") == (47, 0)
    assert _qwen4_exp_counts("save_attn_ssm_moe_two_thirds_wy_fwd") == (48, 24)
    assert _qwen4_exp_counts("save_attn_ssm_moe_70pct_wy_fwd") == (48, 25)
    assert _qwen4_exp_counts("save_attn_ssm_moe_three_quarters_wy_fwd") == (48, 27)
    assert _qwen4_exp_counts("save_attn_ssm_moe_80pct_wy_fwd") == (48, 28)
    assert _qwen4_exp_counts("save_attn_ssm_moe_90pct_wy_fwd") == (48, 32)


@pytest.mark.cpu_ok
def test_kda_bhsd_decay_and_bf16_kda_fwd_out_eliminate_fp32_transposes_and_casts(monkeypatch):
    """Verify Kimi KDA GPU path eliminates ALL fp32 transposes & o_norm/o_proj fp32 casts and halves kda_fwd_out HBM."""
    import ejkernel.modules as ejm
    from easydel.infra.utils import _save_ssm_moe_up_fwd_policy, _save_ssm_wy_moe_up_fwd_policy
    from easydel.layers.norms import _norms as norm_mod
    from easydel.operations.kernels import kda as kda_ops
    from jax._src.ad_checkpoint import saved_residuals

    # 1. Pure-NumPy exact bit-parity check for bhsd vs bshd fused_kda_gate_per_channel math.
    rng = np.random.default_rng(17)
    gate_np = rng.normal(size=(2, 16, 4 * 8)).astype(np.float32)
    a_log_np = rng.normal(size=(4,)).astype(np.float32) * 0.25
    dt_bias_np = rng.normal(size=(4 * 8,)).astype(np.float32) * 0.5
    # bshd reference -> transpose to (B, H, S, D)
    ref_g = gate_np + dt_bias_np.reshape(1, 1, 32)
    ref_g = ref_g.reshape(2, 16, 4, 8)
    ref_decay = (-np.exp(a_log_np).reshape(1, 1, 4, 1) * np.log1p(np.exp(ref_g))).transpose(0, 2, 1, 3)
    # bhsd path
    cand_g = gate_np.reshape(2, 16, 4, 8).transpose(0, 2, 1, 3) + dt_bias_np.reshape(1, 4, 1, 8)
    cand_decay = -np.exp(a_log_np).reshape(1, 4, 1, 1) * np.log1p(np.exp(cand_g))
    np.testing.assert_array_equal(cand_decay, ref_decay)

    # 2. Symbolic GPU jaxpr + saved_residuals check on real KimiDeltaAttention.
    kcfg = KimiLinearConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        kv_lora_rank=32,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        mla_use_nope=True,
        num_experts=8,
        num_experts_per_token=2,
        num_shared_experts=1,
        moe_intermediate_size=64,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        linear_attn_config={"num_heads": 4, "head_dim": 128, "short_conv_kernel_size": 4, "full_attn_layers": [2]},
        kda_chunk_impl="kda_chunk",
    )
    mesh = kcfg.mesh

    def _fake_rms_gated(x, gate, w, **kw):
        del kw

        @jax.custom_vjp
        def _f(x, gate, w):
            return x

        def _fwd(x, gate, w):
            return x, (x, gate, w)

        def _bwd(res, g):
            _x, gate, w = res
            return g, (None if gate is None else jnp.zeros_like(gate)), jnp.zeros_like(w)

        _f.defvjp(_fwd, _bwd)
        return _f(x, gate, w)

    def _fake_kda_chunk(q, k, v, beta, decay, *rest, **kw):
        del rest, kw
        B, H, L, K = q.shape
        V = v.shape[-1]

        @jax.custom_vjp
        def _core(q, k, v, beta, decay):
            return jnp.zeros((B, H, L, V), jnp.float32), jnp.zeros((B, H, K, V), jnp.float32)

        def _f(q, k, v, beta, decay):
            wy = checkpoint_name((q + k) * 0.5, "kda_fwd_wy")
            g_cs = checkpoint_name(decay + 0.0, "kda_fwd_wy")
            prev_h = checkpoint_name(
                jnp.zeros((B, H, K, V), jnp.float32) + jnp.sum(wy, axis=2, keepdims=True).astype(jnp.float32),
                "kda_fwd_prev_h",
            )
            v_new = checkpoint_name(v.astype(jnp.float32) + beta[..., None].astype(jnp.float32), "kda_fwd_v_new")
            out = checkpoint_name(v_new + g_cs, "kda_fwd_out")
            return (out, prev_h), (v, beta, wy, g_cs, prev_h, v_new)

        def _b(res, g):
            v, beta, wy, g_cs, _prev_h, _v_new = res
            go, _ = g
            return (
                wy + go.astype(wy.dtype),
                wy + go.astype(wy.dtype),
                v + go.astype(v.dtype),
                beta + jnp.sum(go, axis=-1).astype(beta.dtype),
                g_cs + go,
            )

        _core.defvjp(_f, _b)
        return _core(q, k, v, beta, decay)

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(ejm, "causal_conv1d", lambda x, w, bias=None, activation=None, **kw: x)
    monkeypatch.setattr(
        norm_mod,
        "_ejkernel_rms_norm_ops",
        lambda: (lambda x, w, **k: x, _fake_rms_gated, lambda: True, 8192),
    )
    monkeypatch.setattr(kda_ops, "ejkernel_kda_chunk", _fake_kda_chunk)

    with mesh:
        layer = spx.eval_shape(
            lambda: KimiDeltaAttention(kcfg, layer_idx=0, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        )
        gd, st = spx.export(layer)
        x_spec = jax.ShapeDtypeStruct((16, 256, 256), jnp.bfloat16)

        def _audit(pol):
            def _loss(s, x):
                def _fn(ss, xx):
                    return spx.bind(gd, ss)(xx).attention_output

                return jnp.sum(jax.remat(_fn, policy=pol)(s, x).astype(jnp.float32))

            jp = jax.make_jaxpr(jax.value_and_grad(_loss, argnums=(0, 1), allow_int=True))(st, x_spec)
            eqns = _collect_eqns(jp)
            fp32_4d_transposes = [
                e
                for e in eqns
                if e.primitive.name == "transpose"
                and len(e.invars[0].aval.shape) == 4
                and e.invars[0].aval.dtype == jnp.float32
            ]
            # o_proj/o_norm output casts on (B, S, 512)
            o_proj_casts = [
                e
                for e in eqns
                if e.primitive.name == "convert_element_type"
                and tuple(e.invars[0].aval.shape) == (16, 256, 512)
                and e.invars[0].aval.dtype == jnp.float32
                and e.outvars[0].aval.dtype == jnp.bfloat16
            ]
            res = saved_residuals(
                jax.remat(lambda ss, xx: spx.bind(gd, ss)(xx).attention_output, policy=pol), st, x_spec
            )
            saved_4d = [(tuple(a.shape), str(a.dtype)) for a, _ in res if len(a.shape) == 4 and a.shape[0] == 16]
            return fp32_4d_transposes, o_proj_casts, saved_4d

        fp32_tr_no_wy, o_casts_no_wy, saved_no_wy = _audit(_save_ssm_moe_up_fwd_policy)
        # ZERO 4D float32 transposes anywhere in forward/remat/backward!
        assert fp32_tr_no_wy == [], f"Expected 0 fp32 4D transposes, got {fp32_tr_no_wy}"
        # ZERO float32 -> bfloat16 casts on o_norm -> o_proj!
        assert o_casts_no_wy == [], f"Expected 0 fp32->bf16 o_norm/o_proj casts, got {o_casts_no_wy}"
        # Post-transpose kda_fwd_out is saved in bf16 (16, 256, 4, 128), NOT pre-transpose fp32 (16, 4, 256, 128)!
        assert ((16, 256, 4, 128), "bfloat16") in saved_no_wy, (
            f"Expected post-transpose bf16 kda_fwd_out in {saved_no_wy}"
        )
        # Only 1 fp32 4D residual (v_new_all), NOT 2 (old fp32 pre-transpose out is DCE'd!).
        fp32_seq_saved = [x for x in saved_no_wy if x[1] == "float32" and 256 in x[0]]
        assert len(fp32_seq_saved) == 1, f"Expected pre-transpose fp32 out DCE'd, got {fp32_seq_saved}"

        # Under save_wy policy, kda_fwd_wy residuals are retained cleanly too.
        fp32_tr_wy, o_casts_wy, saved_wy = _audit(_save_ssm_wy_moe_up_fwd_policy)
        assert fp32_tr_wy == []
        assert o_casts_wy == []
        assert len(saved_wy) > len(saved_no_wy)
