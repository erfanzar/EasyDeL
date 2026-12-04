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

"""Comprehensive forward, backward, and config tests for Ulysses sequence parallelism.

Covers all sequence-processing operations in ``ejkernel.modules.operations``:
- ``gated_delta_rule`` (Ulysses single-pass vs affine fallback vs unsharded; grouped heads + packed seg_ids)
- ``dual_stream_attention`` (global + local sliding-window, overlap True/False, GQA ``H_kv=1`` and ``repeat_all_to_all``)
- ``flash_attention`` (causal, sliding window, packed ``MaskInfo``, GQA, ``softmax_aux``)
- ``blocksparse_attention`` (Pallas TPU Splash + XLA, packed ``MaskInfo``, GQA, ``sequence_axis_name`` alias)
- ``ring_attention`` (Ulysses single-pass vs ring rotation vs unsharded)
- ``kda_chunk`` (packed segments, ``initial_state``, ``return_chunk_states``)
- ``kernel_delta_attention``, ``gla_attention``, ``lightning_attention`` (2D TPxSP global gamma), ``recurrent_attention``

Pure-Python planning/config tests are marked ``@pytest.mark.cpu_ok``; all
numerical parity and gradient tests must execute on a multi-device TPU or GPU.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.modules.operations import (
    BlockSparseAttentionConfig,
    DualStreamAttentionConfig,
    FlashAttentionConfig,
    GatedDeltaRuleConfig,
    RingAttentionConfig,
    blocksparse_attention,
    dual_stream_attention,
    flash_attention,
    gated_delta_rule,
    gla_attention,
    kda_chunk,
    kernel_delta_attention,
    lightning_attention,
    recurrent_attention,
    ring_attention,
)
from ejkernel.modules.operations._sequence_parallel import (
    build_hybrid_q_sequences,
    plan_hybrid_ulysses_heads,
    plan_ulysses_heads,
    slice_softmax_aux_for_rank,
    spec_axis_shard_factor,
    validate_sequence_sharding,
)
from ejkernel.modules.operations.ring_attention import _resolve_splash_block_size
from ejkernel.ops import BwdParams, FwdParams
from ejkernel.types import MaskInfo
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as Ps

from ._utils import assert_allclose, device_platform

# ---------------------------------------------------------------------------
# Pure-Python planning, validation, and config serialization tests (cpu_ok)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_ok
def test_plan_ulysses_heads_all_modes():
    """Verify exact Ulysses planning across all_to_all, all_gather, repeat_all_to_all, and ineligible shapes."""
    # Qwen3.8-27B GDR at tp=4: 16 QK heads -> 4 local, 48 V heads -> 12 local, sp=2 / sp=4
    plan_gdr_2 = plan_ulysses_heads(12, 4, sp_size=2, axis_name="sp")
    assert plan_gdr_2 is not None
    assert plan_gdr_2.primary_heads_sub == 6
    assert plan_gdr_2.secondary_mode == "all_to_all"
    assert plan_gdr_2.secondary_repeat == 1
    assert plan_gdr_2.secondary_heads_sub == 2

    plan_gdr_4 = plan_ulysses_heads(12, 4, sp_size=4, axis_name="sp")
    assert plan_gdr_4 is not None
    assert plan_gdr_4.primary_heads_sub == 3
    assert plan_gdr_4.secondary_mode == "all_to_all"
    assert plan_gdr_4.secondary_heads_sub == 1

    # Qwen3.8-27B Attention at tp=4: 24 Q heads -> 6 local, 4 KV heads -> 1 local, sp=2
    plan_gqa_gather = plan_ulysses_heads(6, 1, sp_size=2, axis_name="sp")
    assert plan_gqa_gather is not None
    assert plan_gqa_gather.primary_heads_sub == 3
    assert plan_gqa_gather.secondary_mode == "all_gather"
    assert plan_gqa_gather.secondary_repeat == 1
    assert plan_gqa_gather.secondary_heads_sub == 1

    # General GQA where 1 < H_kv < sp or gcd(H_kv, sp) < sp: repeat_all_to_all
    plan_rep_1 = plan_ulysses_heads(8, 2, sp_size=4, axis_name="sp")
    assert plan_rep_1 is not None
    assert plan_rep_1.primary_heads_sub == 2
    assert plan_rep_1.secondary_mode == "repeat_all_to_all"
    assert plan_rep_1.secondary_repeat == 2
    assert plan_rep_1.secondary_heads_sub == 1

    plan_rep_2 = plan_ulysses_heads(6, 3, sp_size=2, axis_name="sp")
    assert plan_rep_2 is not None
    assert plan_rep_2.primary_heads_sub == 3
    assert plan_rep_2.secondary_mode == "repeat_all_to_all"
    assert plan_rep_2.secondary_repeat == 2
    assert plan_rep_2.secondary_heads_sub == 3

    # Ineligible cases
    assert plan_ulysses_heads(8, 4, sp_size=1, axis_name="sp") is None
    assert plan_ulysses_heads(2, 1, sp_size=4, axis_name="sp") is None
    assert plan_ulysses_heads(6, 2, sp_size=4, axis_name="sp") is None
    assert plan_ulysses_heads(8, 3, sp_size=2, axis_name="sp") is None


@pytest.mark.cpu_ok
def test_plan_hybrid_ulysses_heads_and_q_sequences():
    """Verify Hybrid Ulysses x Zigzag Q-Shard planning and exact causal FLOP balance."""
    # Qwen3.8-27B TP=4: Hq=6, Hkv=1, sp=4 -> sp_h=2, sp_q=2, symmetric (0,3) and (1,2) groups
    plan = plan_hybrid_ulysses_heads(6, 1, sp_size=4, axis_name="sp")
    assert plan is not None
    assert plan.sp_h == 2
    assert plan.sp_q == 2
    assert plan.primary_heads_sub == 3
    assert plan.secondary_mode == "all_gather"
    assert plan.secondary_heads_sub == 1
    assert plan.q_groups == ((0, 3), (1, 2))
    assert not plan.use_half_swap

    q_seqs_flat = build_hybrid_q_sequences(1024, plan)
    q_seqs = np.split(q_seqs_flat, plan.sp_q)
    assert len(q_seqs) == 2
    assert np.array_equal(np.sort(q_seqs_flat), np.arange(1024, dtype=np.int32))
    # Exact 50/50 causal load balance: sum of query positions per Q-group must match identically
    assert int(q_seqs[0].sum()) == int(q_seqs[1].sum())

    # Odd Hq=3, Hkv=1, sp=4 -> sp_h=1, sp_q=4 with half-swap zigzag
    plan_odd = plan_hybrid_ulysses_heads(3, 1, sp_size=4, axis_name="sp")
    assert plan_odd is not None
    assert plan_odd.sp_h == 1
    assert plan_odd.sp_q == 4
    assert plan_odd.primary_heads_sub == 3
    assert plan_odd.use_half_swap
    q_seqs_odd_flat = build_hybrid_q_sequences(1024, plan_odd)
    q_seqs_odd = np.split(q_seqs_odd_flat, plan_odd.sp_q)
    assert len(q_seqs_odd) == 4
    assert np.array_equal(np.sort(q_seqs_odd_flat), np.arange(1024, dtype=np.int32))
    sums = {int(s.sum()) for s in q_seqs_odd}
    assert len(sums) == 1, f"Expected exact 4-way causal balance, got position sums {sums}"

    # Secondary KV modes under sp_h=2
    plan_a2a = plan_hybrid_ulysses_heads(6, 2, sp_size=4, axis_name="sp")
    assert plan_a2a is not None and plan_a2a.secondary_mode == "all_to_all" and plan_a2a.secondary_heads_sub == 1
    plan_rep = plan_hybrid_ulysses_heads(6, 3, sp_size=4, axis_name="sp")
    assert plan_rep is not None and plan_rep.secondary_mode == "repeat_all_to_all" and plan_rep.secondary_heads_sub == 3

    # Pure Ulysses case reduces to sp_q=1
    plan_pure = plan_hybrid_ulysses_heads(6, 1, sp_size=2, axis_name="sp")
    assert plan_pure is not None and plan_pure.sp_h == 2 and plan_pure.sp_q == 1


@pytest.mark.cpu_ok
def test_validate_sequence_sharding_guards():
    """Sequence-sharded inputs without a matching sequence_axis_name must raise ValueError."""
    mesh_sp2 = SimpleNamespace(shape={"dp": 1, "tp": 2, "sp": 2})
    mesh_sp1 = SimpleNamespace(shape={"dp": 1, "tp": 2, "sp": 1})

    res_sp2 = validate_sequence_sharding("op", mesh_sp2, Ps("dp", "sp", "tp", None), seq_axis=1, sequence_axis_name="sp")
    assert res_sp2 == (True, 2)
    res_sp1 = validate_sequence_sharding("op", mesh_sp1, Ps("dp", "sp", "tp", None), seq_axis=1, sequence_axis_name="sp")
    assert res_sp1 == (False, 1)
    res_none = validate_sequence_sharding(
        "op", mesh_sp1, Ps("dp", "sp", "tp", None), seq_axis=1, sequence_axis_name=None
    )
    assert res_none == (False, 1)
    with pytest.raises(ValueError, match="sequence-sharded inputs"):
        validate_sequence_sharding("op", mesh_sp2, Ps("dp", "sp", "tp", None), seq_axis=1, sequence_axis_name=None)
    with pytest.raises(ValueError, match="multiple active axes"):
        validate_sequence_sharding(
            "op",
            SimpleNamespace(shape={"sp": 2, "tp": 2}),
            Ps(None, ("sp", "tp"), None, None),
            seq_axis=1,
            sequence_axis_name="sp",
        )


@pytest.mark.cpu_ok
def test_sequence_parallel_mode_config_roundtrip():
    """New sequence_parallel_mode fields roundtrip through dict and JSON cleanly."""
    gdr_cfg = GatedDeltaRuleConfig(chunk_size=128, sequence_parallel_mode="ulysses", platform="xla")
    assert GatedDeltaRuleConfig.from_dict(gdr_cfg.to_dict()) == gdr_cfg
    assert GatedDeltaRuleConfig.from_json(gdr_cfg.to_json()) == gdr_cfg
    assert hash(gdr_cfg) != hash(GatedDeltaRuleConfig(chunk_size=128, sequence_parallel_mode="affine", platform="xla"))

    ring_cfg = RingAttentionConfig(sequence_parallel_mode="ring", platform="xla")
    assert RingAttentionConfig.from_dict(ring_cfg.to_dict()) == ring_cfg
    assert RingAttentionConfig.from_json(ring_cfg.to_json()) == ring_cfg

    bs_cfg = BlockSparseAttentionConfig(sequence_parallel_mode="ulysses", platform="xla")
    assert BlockSparseAttentionConfig.from_dict(bs_cfg.to_dict()) == bs_cfg
    assert BlockSparseAttentionConfig.from_json(bs_cfg.to_json()) == bs_cfg


@pytest.mark.cpu_ok
def test_resolve_splash_block_size_and_head_shard_factor():
    """Verify pure-Python Splash block-size clamping and head-axis shard factor helper."""
    # T=640 (5 * 128): default 512 / 1024 clamps cleanly to 128
    assert _resolve_splash_block_size(640, None) == 128
    assert _resolve_splash_block_size(640, 512) == 128
    assert _resolve_splash_block_size(640, 1024) == 128
    assert _resolve_splash_block_size(640, 128) == 128
    # T=768 (3 * 256): default 512 clamps cleanly to 256
    assert _resolve_splash_block_size(768, None) == 256
    assert _resolve_splash_block_size(768, 512) == 256
    assert _resolve_splash_block_size(768, 256) == 256
    # T=1536 (3 * 512): 1024 clamps cleanly to 512
    assert _resolve_splash_block_size(1536, 1024) == 512
    assert _resolve_splash_block_size(2048, 512) == 512
    # Non-128 explicit user block sizes return None (triggers safe XLA fallback)
    assert _resolve_splash_block_size(640, 64) is None
    assert _resolve_splash_block_size(640, 192) is None

    mesh_2d = SimpleNamespace(shape={"tp": 4, "sp": 2})
    assert spec_axis_shard_factor(mesh_2d, Ps(None, "sp", "tp", None), 2) == 4
    assert spec_axis_shard_factor(mesh_2d, Ps(None, "sp", None, None), 2) == 1

    plan = plan_ulysses_heads(4, 2, sp_size=2, axis_name="sp")
    assert plan is not None
    assert slice_softmax_aux_for_rank(None, plan, treat_1d_as_shared=True) is None
    with pytest.raises(ValueError, match="1D or 2D"):
        slice_softmax_aux_for_rank(SimpleNamespace(ndim=3, shape=(1, 2, 3)), plan, treat_1d_as_shared=True)


# ---------------------------------------------------------------------------
# Multi-device accelerator parity + backward gradient tests
# ---------------------------------------------------------------------------


def _require_devices(min_devices: int) -> list:
    devices = jax.devices()
    if len(devices) < min_devices:
        pytest.skip(f"requires at least {min_devices} accelerator devices, found {len(devices)}")
    return devices[:min_devices]


def _make_sp_mesh(sp_size: int) -> Mesh:
    return Mesh(np.array(_require_devices(sp_size)).reshape(sp_size), ("sp",))


def _make_tp_sp_mesh(tp_size: int, sp_size: int) -> Mesh:
    return Mesh(np.array(_require_devices(tp_size * sp_size)).reshape(tp_size, sp_size), ("tp", "sp"))


def _packed_segments(batch: int, seq_len: int) -> jax.Array:
    """Create a deterministic packed segment-id tensor with document boundaries and trailing padding."""
    rows = []
    for b in range(batch):
        seg = np.zeros((seq_len,), dtype=np.int32)
        c1 = seq_len // 3 + b * 3
        c2 = (2 * seq_len) // 3 - b * 2
        pad_start = seq_len - max(4, seq_len // 16)
        seg[c1:c2] = 1
        seg[c2:pad_start] = 2
        seg[pad_start:] = -1
        rows.append(seg)
    return jnp.asarray(np.stack(rows, axis=0), dtype=jnp.int32)


@pytest.mark.parametrize(
    ("q_heads", "v_heads", "sp_size"),
    [
        (4, 12, 2),  # Qwen3.8-27B local head ratio (all_to_all)
        (1, 4, 2),  # single QK head grouped GDR (all_gather secondary)
    ],
)
@pytest.mark.parametrize("use_seg_ids", [False, True], ids=["unpacked", "packed"])
def test_gdr_ulysses_grouped_fwd_and_bwd_parity(q_heads: int, v_heads: int, sp_size: int, use_seg_ids: bool):
    """Ulysses single-pass GDR matches unsharded reference in forward, final_state, and all 6 gradients."""
    mesh = _make_sp_mesh(sp_size)
    batch, seq_len, qk_dim, v_dim = 1, 64, 16, 16
    rng = np.random.default_rng(100 + q_heads + v_heads + int(use_seg_ids))
    q = jnp.asarray(rng.standard_normal((batch, seq_len, q_heads, qk_dim)) * 0.25, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((batch, seq_len, q_heads, qk_dim)) * 0.25, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((batch, seq_len, v_heads, v_dim)) * 0.25, jnp.bfloat16)
    beta = jax.nn.sigmoid(jnp.asarray(rng.standard_normal((batch, seq_len, v_heads)), jnp.float32)).astype(jnp.bfloat16)
    decay = (jnp.asarray(rng.standard_normal((batch, seq_len, v_heads)), jnp.float32) * -0.05).astype(jnp.bfloat16)
    init = jnp.asarray(rng.standard_normal((batch, v_heads, qk_dim, v_dim)) * 0.1, jnp.float32)
    seg = _packed_segments(batch, seq_len) if use_seg_ids else None
    cot_out = jnp.asarray(rng.standard_normal((batch, seq_len, v_heads, v_dim)) * 0.1, jnp.float32)
    cot_st = jnp.asarray(rng.standard_normal((batch, v_heads, qk_dim, v_dim)) * 0.05, jnp.float32)

    cfg_ref = GatedDeltaRuleConfig(chunk_size=16, platform="xla", backend="any")
    cfg_ulysses = GatedDeltaRuleConfig(chunk_size=16, platform="xla", backend="any", sequence_parallel_mode="ulysses")
    cfg_affine = GatedDeltaRuleConfig(chunk_size=16, platform="xla", backend="any", sequence_parallel_mode="affine")

    seq4, seq3, st_spec = Ps(None, "sp", None, None), Ps(None, "sp", None), Ps(None, None, None, None)
    in_specs = (seq4, seq4, seq4, seq3, seq3, st_spec) + ((Ps(None, "sp"),) if seg is not None else ())
    out_specs = (seq4, st_spec)

    def _ref_loss(qa, ka, va, ba, da, s0):
        out, st = gated_delta_rule(
            qa, ka, va, ba, da, seg, s0, return_state=True, use_chunked=True, platform="xla", cfg=cfg_ref
        )
        loss = jnp.sum(out.astype(jnp.float32) * cot_out) + jnp.sum(st.astype(jnp.float32) * cot_st)
        return loss, (out, st)

    def _sp_loss(qa, ka, va, ba, da, s0, sp_cfg):
        with mesh:
            out, st = gated_delta_rule(
                qa,
                ka,
                va,
                ba,
                da,
                seg,
                s0,
                return_state=True,
                use_chunked=True,
                platform="xla",
                cfg=sp_cfg,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                sequence_axis_name="sp",
            )
        loss = jnp.sum(out.astype(jnp.float32) * cot_out) + jnp.sum(st.astype(jnp.float32) * cot_st)
        return loss, (out, st)

    (_, (out_ref, st_ref)), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(6), has_aux=True))(
        q, k, v, beta, decay, init
    )
    (_, (out_u, st_u)), grads_u = jax.jit(
        jax.value_and_grad(lambda *xs: _sp_loss(*xs, cfg_ulysses), argnums=range(6), has_aux=True)
    )(q, k, v, beta, decay, init)
    (_, (out_a, st_a)), grads_a = jax.jit(
        jax.value_and_grad(lambda *xs: _sp_loss(*xs, cfg_affine), argnums=range(6), has_aux=True)
    )(q, k, v, beta, decay, init)

    assert_allclose(out_u, out_ref, atol=1e-4, err_msg="GDR Ulysses output mismatch")
    assert_allclose(st_u, st_ref, atol=1e-4, err_msg="GDR Ulysses final_state mismatch")
    for idx, (gu, gr) in enumerate(zip(grads_u, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gu.astype(jnp.float32))))
        assert_allclose(gu, gr, atol=2e-3, err_msg=f"GDR Ulysses grad[{idx}] mismatch")

    # Verify optimized affine fallback also remains accurate.
    assert_allclose(out_a, out_ref, atol=2e-2, err_msg="GDR affine output mismatch")
    assert_allclose(st_a, st_ref, atol=2e-2, err_msg="GDR affine final_state mismatch")
    for idx, (ga, gr) in enumerate(zip(grads_a, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(ga.astype(jnp.float32))))
        assert_allclose(ga, gr, atol=3e-2, err_msg=f"GDR affine grad[{idx}] mismatch")

    # Verify return_state=False path matches return_state=True bit-for-bit under jit and matches ref within 1 bf16 ULP.
    def _sp_nostate(qa, ka, va, ba, da, s0):
        with mesh:
            return gated_delta_rule(
                qa,
                ka,
                va,
                ba,
                da,
                seg,
                s0,
                return_state=False,
                use_chunked=True,
                platform="xla",
                cfg=cfg_ulysses,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=seq4,
                sequence_axis_name="sp",
            )

    out_nostate = jax.jit(_sp_nostate)(q, k, v, beta, decay, init)
    assert_allclose(
        out_nostate,
        out_u,
        atol=2e-3,
        err_msg="GDR Ulysses return_state=False vs return_state=True mismatch",
    )
    assert_allclose(out_nostate, out_ref, atol=3e-3, err_msg="GDR Ulysses return_state=False mismatch")


def test_gdr_ulysses_2d_tp_sp_mesh_parity():
    """2-D (tp=2, sp=2) mesh with grouped Qwen3.8-style GDR heads matches unsharded fwd + bwd."""
    mesh = _make_tp_sp_mesh(2, 2)
    batch, seq_len, q_heads, v_heads, qk_dim, v_dim = 1, 128, 4, 12, 32, 32
    rng = np.random.default_rng(202)
    q = jnp.asarray(rng.standard_normal((batch, seq_len, q_heads, qk_dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((batch, seq_len, q_heads, qk_dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((batch, seq_len, v_heads, v_dim)) * 0.2, jnp.bfloat16)
    beta = jax.nn.sigmoid(jnp.asarray(rng.standard_normal((batch, seq_len, v_heads)), jnp.float32)).astype(jnp.bfloat16)
    decay = (jnp.asarray(rng.standard_normal((batch, seq_len, v_heads)), jnp.float32) * -0.02).astype(jnp.bfloat16)
    seg = _packed_segments(batch, seq_len)
    cot_out = jnp.asarray(rng.standard_normal((batch, seq_len, v_heads, v_dim)) * 0.1, jnp.float32)
    cot_st = jnp.asarray(rng.standard_normal((batch, v_heads, qk_dim, v_dim)) * 0.05, jnp.float32)

    cfg = GatedDeltaRuleConfig(chunk_size=64, sequence_parallel_mode="ulysses")
    seq4 = Ps(None, "sp", "tp", None)
    seq3 = Ps(None, "sp", "tp")
    st_spec = Ps(None, "tp", None, None)

    def _ref_loss(qa, ka, va, ba, da):
        out, st = gated_delta_rule(qa, ka, va, ba, da, seg, return_state=True, cfg=cfg)
        loss = jnp.sum(out.astype(jnp.float32) * cot_out) + jnp.sum(st.astype(jnp.float32) * cot_st)
        return loss, (out, st)

    def _sp_loss(qa, ka, va, ba, da):
        with mesh:
            out, st = gated_delta_rule(
                qa,
                ka,
                va,
                ba,
                da,
                seg,
                None,
                return_state=True,
                cfg=cfg,
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, seq3, seq3, None, Ps(None, "sp")),
                out_specs=(seq4, st_spec),
                sequence_axis_name="sp",
            )
        loss = jnp.sum(out.astype(jnp.float32) * cot_out) + jnp.sum(st.astype(jnp.float32) * cot_st)
        return loss, (out, st)

    (_, (ref_out, ref_st)), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(5), has_aux=True))(
        q, k, v, beta, decay
    )
    (_, (sp_out, sp_st)), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(5), has_aux=True))(
        q, k, v, beta, decay
    )
    assert_allclose(sp_out, ref_out, atol=2e-2)
    assert_allclose(sp_st, ref_st, atol=2e-2)
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gs.astype(jnp.float32))))
        assert_allclose(gs, gr, atol=5e-2, err_msg=f"GDR 2D TPxSP Ulysses grad[{idx}] mismatch")


def test_gdr_shard_map_rejects_mismatched_qk_v_head_sharding():
    """Mismatched Q/K vs V head-axis sharding raises ValueError instead of silent wrong grouping."""
    mesh = _make_tp_sp_mesh(2, 2)
    q = jnp.zeros((1, 32, 4, 16), dtype=jnp.bfloat16)
    k = jnp.zeros((1, 32, 4, 16), dtype=jnp.bfloat16)
    v = jnp.zeros((1, 32, 12, 16), dtype=jnp.bfloat16)
    beta = jnp.zeros((1, 32, 12), dtype=jnp.bfloat16)
    q_spec = Ps(None, "sp", None, None)
    v_spec = Ps(None, "sp", "tp", None)
    b_spec = Ps(None, "sp", "tp")
    cfg = GatedDeltaRuleConfig(chunk_size=16, platform="xla", sequence_parallel_mode="auto")
    with pytest.raises(ValueError, match="mismatched head shardings"):
        with mesh:
            gated_delta_rule(
                q,
                k,
                v,
                beta,
                None,
                None,
                None,
                cfg=cfg,
                mesh=mesh,
                in_specs=(q_spec, q_spec, v_spec, b_spec, None, None),
                out_specs=v_spec,
                sequence_axis_name="sp",
            )


def test_gdr_ulysses_explicit_mode_rejects_indivisible_heads():
    """Explicit sequence_parallel_mode='ulysses' raises ValueError when local_v_heads % sp != 0."""
    mesh = _make_sp_mesh(2)
    q = jnp.zeros((1, 16, 1, 8), dtype=jnp.bfloat16)
    k = jnp.zeros((1, 16, 1, 8), dtype=jnp.bfloat16)
    v = jnp.zeros((1, 16, 3, 8), dtype=jnp.bfloat16)
    beta = jnp.zeros((1, 16, 3), dtype=jnp.bfloat16)
    seq4, seq3 = Ps(None, "sp", None, None), Ps(None, "sp", None)
    cfg = GatedDeltaRuleConfig(chunk_size=8, platform="xla", sequence_parallel_mode="ulysses")
    with pytest.raises(ValueError, match="sequence_parallel_mode='ulysses'"):
        with mesh:
            gated_delta_rule(
                q,
                k,
                v,
                beta,
                None,
                None,
                None,
                cfg=cfg,
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, seq3, None, None),
                out_specs=seq4,
                sequence_axis_name="sp",
            )


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "sp_size"),
    [
        (4, 4, 2),  # MHA all_to_all
        (4, 1, 2),  # GQA H_kv=1 all_gather
        (8, 2, 4),  # GQA repeat_all_to_all (requires 4 devices)
    ],
)
def test_dual_stream_attention_ulysses_fwd_and_bwd_parity(
    overlap: bool, num_q_heads: int, num_kv_heads: int, sp_size: int
):
    """Dual-stream hybrid attention under Ulysses SP matches unsharded forward and gradients."""
    mesh = _make_sp_mesh(sp_size)
    bsz, seq_len, dim, win = 2, 256, 128, 64
    rng = np.random.default_rng(300 + num_q_heads + num_kv_heads + int(overlap))
    q = jnp.asarray(rng.standard_normal((bsz, num_q_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    kg = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    vg = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    kl = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    vl = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    seg = _packed_segments(bsz, seq_len)
    cot = jnp.asarray(rng.standard_normal((bsz, num_q_heads, seq_len, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, None, "sp", None)
    seg_spec = Ps(None, "sp")
    in_specs = (q_spec, q_spec, q_spec, q_spec, q_spec, seg_spec, seg_spec, seg_spec, seg_spec)
    cfg = DualStreamAttentionConfig(sliding_window=win, overlap=overlap)

    def _ref_loss(qa, kga, vga, kla, vla):
        out = dual_stream_attention(qa, kga, vga, kla, vla, seg, seg, seg, seg, cfg=cfg, platform="xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, kga, vga, kla, vla):
        with mesh:
            out = dual_stream_attention(
                qa,
                kga,
                vga,
                kla,
                vla,
                seg,
                seg,
                seg,
                seg,
                cfg=cfg,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
                sequence_axis_name="sp",
            )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    q_sh = jax.device_put(q, NamedSharding(mesh, q_spec))
    kg_sh = jax.device_put(kg, NamedSharding(mesh, q_spec))
    vg_sh = jax.device_put(vg, NamedSharding(mesh, q_spec))
    kl_sh = jax.device_put(kl, NamedSharding(mesh, q_spec))
    vl_sh = jax.device_put(vl, NamedSharding(mesh, q_spec))

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(5), has_aux=True))(q, kg, vg, kl, vl)
    (_, out_sp), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(5), has_aux=True))(
        q_sh, kg_sh, vg_sh, kl_sh, vl_sh
    )

    assert_allclose(out_sp, out_ref, atol=2.5e-2, err_msg="DualStream Ulysses output mismatch")
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gs.astype(jnp.float32))))
        assert_allclose(gs, gr, atol=7e-2, err_msg=f"DualStream Ulysses grad[{idx}] mismatch")


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "sp_size"),
    [
        (4, 4, 2),
        (4, 1, 2),
        (8, 2, 4),
    ],
)
@pytest.mark.parametrize("mask_sp", [True, False], ids=["seg_sharded", "seg_replicated"])
def test_flash_attention_ulysses_fwd_and_bwd_parity(num_q_heads: int, num_kv_heads: int, sp_size: int, mask_sp: bool):
    """FlashAttention under Ulysses SP matches unsharded reference in forward and QKV/sink gradients."""
    mesh = _make_sp_mesh(sp_size)
    bsz, seq_len, dim = 2, 128, 64
    rng = np.random.default_rng(400 + num_q_heads + num_kv_heads + int(mask_sp))
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, num_q_heads, dim)) * 0.25, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, num_kv_heads, dim)) * 0.25, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, num_kv_heads, dim)) * 0.25, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((num_q_heads,)) * 0.1, jnp.float32)
    seg = _packed_segments(bsz, seq_len)
    mask_ref = MaskInfo.from_segments(q_segment_ids=seg)
    mask_sharded = MaskInfo.from_segments(
        q_segment_ids=seg,
        batch_axis_name=None,
        qheads_axis_name=None,
        kvheads_axis_name=None,
        sequence_axis_name="sp" if mask_sp else None,
    )
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, num_q_heads, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", None, None)
    in_specs = (q_spec, q_spec, q_spec, None, None, None, Ps(None))

    def _ref_loss(qa, ka, va, aux):
        out = flash_attention(
            qa,
            ka,
            va,
            None,
            None,
            None,
            aux,
            mask_info=mask_ref,
            causal=True,
            sliding_window=(48, 0),
            platform="xla",
        )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, ka, va, aux):
        with mesh:
            out = flash_attention(
                qa,
                ka,
                va,
                None,
                None,
                None,
                aux,
                mask_info=mask_sharded,
                causal=True,
                sliding_window=(48, 0),
                platform="xla",
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
                sequence_axis_name="sp",
            )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(4), has_aux=True))(q, k, v, sinks)
    (_, out_sp), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(4), has_aux=True))(q, k, v, sinks)

    assert_allclose(out_sp, out_ref, atol=2e-3, err_msg="FlashAttention Ulysses output mismatch")
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gs.astype(jnp.float32))))
        assert_allclose(gs, gr, atol=5e-3, err_msg=f"FlashAttention Ulysses grad[{idx}] mismatch")


@pytest.mark.parametrize(("num_q_heads", "num_kv_heads"), [(4, 2), (4, 1)])
@pytest.mark.parametrize("use_alias", [False, True], ids=["sp_mesh_axis", "sequence_axis_name"])
def test_blocksparse_attention_ulysses_fwd_and_bwd_parity(num_q_heads: int, num_kv_heads: int, use_alias: bool):
    """BlockSparseAttention (SplashAttention on TPU) under Ulysses SP matches unsharded forward and gradients."""
    mesh = _make_sp_mesh(2)
    bsz, seq_len, dim = 1, 256, 128
    rng = np.random.default_rng(500 + num_q_heads + num_kv_heads + int(use_alias))
    q = jnp.asarray(rng.standard_normal((bsz, num_q_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray([0.1, -0.2], dtype=jnp.float32)  # shared sinks with len == q_heads_sub (tests disambiguation!)
    seg = _packed_segments(bsz, seq_len)
    mask_ref = MaskInfo.from_segments(q_segment_ids=seg)
    mask_sp = MaskInfo.from_segments(
        q_segment_ids=seg,
        batch_axis_name=None,
        qheads_axis_name=None,
        kvheads_axis_name=None,
        sequence_axis_name="sp",
    )
    cot = jnp.asarray(rng.standard_normal((bsz, num_q_heads, seq_len, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, None, "sp", None)
    in_specs = (q_spec, q_spec, q_spec, Ps(None), None)
    cfg = BlockSparseAttentionConfig(sequence_parallel_mode="ulysses")
    sp_kw = {"sequence_axis_name": "sp"} if use_alias else {"sequence_parallelism_mesh_axis_name": "sp"}

    def _ref_loss(qa, ka, va, aux):
        out = blocksparse_attention(
            qa,
            ka,
            va,
            aux,
            None,
            mask_info=mask_ref,
            causal=True,
            sliding_window=(64, 0),
            purify=True,
            platform="xla",
        )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, ka, va, aux):
        with mesh:
            out = blocksparse_attention(
                qa,
                ka,
                va,
                aux,
                None,
                mask_info=mask_sp,
                causal=True,
                sliding_window=(64, 0),
                purify=True,
                cfg=cfg,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
                **sp_kw,
            )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(4), has_aux=True))(q, k, v, sinks)
    (_, out_sp), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(4), has_aux=True))(q, k, v, sinks)

    assert_allclose(out_sp, out_ref, atol=3e-2, err_msg="BlockSparse Ulysses output mismatch")
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gs.astype(jnp.float32))))
        assert_allclose(gs, gr, atol=7e-2, err_msg=f"BlockSparse Ulysses grad[{idx}] mismatch")


def test_ring_attention_ulysses_matches_ring_and_unsharded():
    """RingAttention Ulysses fast-path matches both ring-rotate mode and unsharded attention (fwd + bwd)."""
    mesh = _make_sp_mesh(2)
    bsz, seq_len, nq, nkv, dim = 1, 256, 4, 2, 128
    rng = np.random.default_rng(600)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, nq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, nkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, nkv, dim)) * 0.2, jnp.bfloat16)
    seg = _packed_segments(bsz, seq_len)
    mask_ref = MaskInfo.from_segments(q_segment_ids=seg)
    mask_sp = MaskInfo.from_segments(
        q_segment_ids=seg,
        batch_axis_name=None,
        qheads_axis_name=None,
        kvheads_axis_name=None,
        sequence_axis_name="sp",
    )
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, nq, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", None, None)
    in_specs = (q_spec, q_spec, q_spec, None, None)
    cfg_ulysses = RingAttentionConfig(sequence_parallel_mode="ulysses")
    cfg_ring = RingAttentionConfig(sequence_parallel_mode="ring", platform="xla", backend="any")

    def _ref_loss(qa, ka, va):
        out = ring_attention(qa, ka, va, mask_info=mask_ref, causal=True, sliding_window=(64, 0), platform="xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, ka, va, sp_cfg):
        with mesh:
            out = ring_attention(
                qa,
                ka,
                va,
                mask_info=mask_sp,
                axis_name="sp",
                causal=True,
                sliding_window=(64, 0),
                cfg=sp_cfg,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
            )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(3), has_aux=True))(q, k, v)
    (_, out_u), grads_u = jax.jit(
        jax.value_and_grad(lambda qa, ka, va: _sp_loss(qa, ka, va, cfg_ulysses), argnums=range(3), has_aux=True)
    )(q, k, v)
    (_, out_r), grads_r = jax.jit(
        jax.value_and_grad(lambda qa, ka, va: _sp_loss(qa, ka, va, cfg_ring), argnums=range(3), has_aux=True)
    )(q, k, v)

    assert_allclose(out_u, out_ref, atol=3e-2, err_msg="RingAttention Ulysses output mismatch")
    assert_allclose(out_r, out_ref, atol=3e-2, err_msg="RingAttention ring-mode output mismatch")
    for idx, (gu, g_ring, gr) in enumerate(zip(grads_u, grads_r, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gu.astype(jnp.float32))))
        assert bool(jnp.all(jnp.isfinite(g_ring.astype(jnp.float32))))
        assert_allclose(gu, gr, atol=7e-2, err_msg=f"RingAttention Ulysses grad[{idx}] mismatch")
        assert_allclose(g_ring, gr, atol=7e-2, err_msg=f"RingAttention ring-mode grad[{idx}] mismatch")


def test_ring_attention_ulysses_1d_shared_sinks_equal_local_q_heads():
    """1-D softmax_aux of length == local_q_heads stays shared across all heads under Ulysses SP."""
    mesh = _make_sp_mesh(2)
    bsz, seq_len, nq, nkv, dim = 1, 256, 4, 2, 128
    rng = np.random.default_rng(610)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, nq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, nkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, nkv, dim)) * 0.2, jnp.bfloat16)
    # Distinct sink logits with len == nq (local_q_heads): slicing across sp would corrupt outputs & grads!
    sinks = jnp.asarray([1.2, -0.8, 0.4, -1.5], dtype=jnp.float32)
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, nq, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", None, None)
    in_specs = (q_spec, q_spec, q_spec, Ps(None), None)
    cfg_ulysses = RingAttentionConfig(sequence_parallel_mode="ulysses")

    def _ref_loss(qa, ka, va, aux):
        out = ring_attention(qa, ka, va, aux, causal=True, platform="xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, ka, va, aux):
        with mesh:
            out = ring_attention(
                qa,
                ka,
                va,
                aux,
                axis_name="sp",
                causal=True,
                cfg=cfg_ulysses,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
            )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(4), has_aux=True))(q, k, v, sinks)
    (_, out_u), grads_u = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(4), has_aux=True))(q, k, v, sinks)

    assert_allclose(out_u, out_ref, atol=3e-2, err_msg="RingAttention Ulysses 1-D shared sinks output mismatch")
    for idx, (gu, gr) in enumerate(zip(grads_u, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gu.astype(jnp.float32))))
        assert_allclose(gu, gr, atol=7e-2, err_msg=f"RingAttention Ulysses 1-D shared sinks grad[{idx}] mismatch")


def test_ring_attention_ulysses_custom_shifted_positions():
    """Explicit shifted q_position_ids/kv_position_ids bypass Splash and preserve exact position masking."""
    mesh = _make_sp_mesh(2)
    bsz, seq_len, nq, nkv, dim = 1, 256, 4, 2, 128
    rng = np.random.default_rng(620)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, nq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, nkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, nkv, dim)) * 0.2, jnp.bfloat16)
    seg = jnp.zeros((bsz, seq_len), dtype=jnp.int32)
    # Shift q_positions backward relative to kv_positions so raw index i >= j differs strongly from q_pos >= kv_pos.
    kv_pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
    q_pos = jnp.maximum(kv_pos - 16, 0)
    mask_ref = MaskInfo.from_segments(q_segment_ids=seg, q_positions=q_pos, kv_positions=kv_pos)
    mask_sp = MaskInfo.from_segments(
        q_segment_ids=seg,
        q_positions=q_pos,
        kv_positions=kv_pos,
        batch_axis_name=None,
        qheads_axis_name=None,
        kvheads_axis_name=None,
        sequence_axis_name="sp",
    )
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, nq, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", None, None)
    in_specs = (q_spec, q_spec, q_spec, None, None)
    cfg_ulysses = RingAttentionConfig(sequence_parallel_mode="ulysses")

    def _ref_loss(qa, ka, va):
        out = ring_attention(qa, ka, va, mask_info=mask_ref, causal=True, platform="xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, ka, va):
        with mesh:
            out = ring_attention(
                qa,
                ka,
                va,
                mask_info=mask_sp,
                axis_name="sp",
                causal=True,
                cfg=cfg_ulysses,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
            )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(3), has_aux=True))(q, k, v)
    (_, out_u), grads_u = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(3), has_aux=True))(q, k, v)

    assert_allclose(out_u, out_ref, atol=2e-2, err_msg="RingAttention shifted positions output mismatch")
    for idx, (gu, gr) in enumerate(zip(grads_u, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gu.astype(jnp.float32))))
        assert_allclose(gu, gr, atol=5e-2, err_msg=f"RingAttention shifted positions grad[{idx}] mismatch")


@pytest.mark.parametrize("seq_len", [640, 768])
def test_ring_attention_ulysses_non_pow2_128_multiples(seq_len: int):
    """T=640 and T=768 (multiples of 128, not 512) clamp Splash block sizes cleanly for fwd + bwd."""
    mesh = _make_sp_mesh(2)
    bsz, nq, nkv, dim = 1, 4, 2, 128
    rng = np.random.default_rng(630 + seq_len)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, nq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, nkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, nkv, dim)) * 0.2, jnp.bfloat16)
    seg = _packed_segments(bsz, seq_len)
    mask_ref = MaskInfo.from_segments(q_segment_ids=seg)
    mask_sp = MaskInfo.from_segments(
        q_segment_ids=seg,
        batch_axis_name=None,
        qheads_axis_name=None,
        kvheads_axis_name=None,
        sequence_axis_name="sp",
    )
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, nq, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", None, None)
    in_specs = (q_spec, q_spec, q_spec, None, None)
    cfg_ulysses = RingAttentionConfig(
        fwd_params=FwdParams(q_blocksize=512, kv_blocksize=512),
        bwd_params=BwdParams(q_blocksize=512, kv_blocksize=512),
        sequence_parallel_mode="ulysses",
    )

    def _ref_loss(qa, ka, va):
        out = ring_attention(qa, ka, va, mask_info=mask_ref, causal=True, platform="xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, ka, va):
        with mesh:
            out = ring_attention(
                qa,
                ka,
                va,
                mask_info=mask_sp,
                axis_name="sp",
                causal=True,
                cfg=cfg_ulysses,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
            )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(3), has_aux=True))(q, k, v)
    (_, out_u), grads_u = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(3), has_aux=True))(q, k, v)

    assert_allclose(out_u, out_ref, atol=3e-2, err_msg=f"RingAttention T={seq_len} output mismatch")
    for idx, (gu, gr) in enumerate(zip(grads_u, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gu.astype(jnp.float32))))
        assert_allclose(gu, gr, atol=7e-2, err_msg=f"RingAttention T={seq_len} grad[{idx}] mismatch")


@pytest.mark.parametrize("mask_seq_axis", ["sp", None], ids=["mask_sp", "mask_none"])
def test_ring_attention_ulysses_decode_t1_with_axis_name(mask_seq_axis: str | None):
    """Decode (T=1) with axis_name='sp' and unsharded in_specs[0][1]=None works without AssertionError."""
    mesh = _make_sp_mesh(2)
    bsz, q_len, kv_len, nq, nkv, dim = 1, 1, 16, 4, 2, 32
    rng = np.random.default_rng(640 + int(mask_seq_axis is not None))
    q = jnp.asarray(rng.standard_normal((bsz, q_len, nq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, kv_len, nkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, kv_len, nkv, dim)) * 0.2, jnp.bfloat16)
    q_seg = jnp.zeros((bsz, q_len), dtype=jnp.int32)
    kv_seg = jnp.asarray([[0] * 12 + [-1] * 4], dtype=jnp.int32)
    q_pos = jnp.asarray([[11]], dtype=jnp.int32)
    kv_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (bsz, kv_len))
    mask_ref = MaskInfo.from_segments(q_segment_ids=q_seg, kv_segment_ids=kv_seg, q_positions=q_pos, kv_positions=kv_pos)
    mask_decode = MaskInfo.from_segments(
        q_segment_ids=q_seg,
        kv_segment_ids=kv_seg,
        q_positions=q_pos,
        kv_positions=kv_pos,
        batch_axis_name=None,
        qheads_axis_name=None,
        kvheads_axis_name=None,
        sequence_axis_name=mask_seq_axis,
    )

    rep_spec = Ps(None, None, None, None)
    out_ref = ring_attention(q, k, v, mask_info=mask_ref, causal=True, platform="xla")
    with mesh:
        out_sp = ring_attention(
            q,
            k,
            v,
            mask_info=mask_decode,
            axis_name="sp",
            causal=True,
            platform="xla",
            mesh=mesh,
            in_specs=(rep_spec, rep_spec, rep_spec, None, None),
            out_specs=rep_spec,
        )
    assert out_sp.shape == out_ref.shape
    assert_allclose(out_sp, out_ref, atol=2e-3, err_msg="RingAttention T=1 decode mismatch")


@pytest.mark.parametrize("return_chunk_states", [False, True], ids=["no_chunks", "with_chunks"])
def test_kda_chunk_ulysses_fwd_and_bwd_parity(return_chunk_states: bool):
    """kda_chunk under Ulysses SP matches unsharded forward, final_state, chunk_states, and gradients."""
    mesh = _make_sp_mesh(2)
    bsz, heads, seq_len, k_dim, v_dim = 2, 4, 128, 32, 32
    rng = np.random.default_rng(700 + int(return_chunk_states))
    q = jnp.asarray(rng.standard_normal((bsz, heads, seq_len, k_dim)) * 0.25, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, heads, seq_len, k_dim)) * 0.25, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, heads, seq_len, v_dim)) * 0.25, jnp.float32)
    beta = jax.nn.sigmoid(jnp.asarray(rng.standard_normal((bsz, heads, seq_len)), jnp.float32))
    decay = -jnp.abs(jnp.asarray(rng.standard_normal((bsz, heads, seq_len, k_dim)) * 0.2, jnp.float32))
    s0 = jnp.asarray(rng.standard_normal((bsz, heads, k_dim, v_dim)) * 0.1, jnp.float32)
    seg = _packed_segments(bsz, seq_len)
    cot_out = jnp.asarray(rng.standard_normal((bsz, heads, seq_len, v_dim)) * 0.1, jnp.float32)

    bh4 = Ps(None, None, "sp", None)
    bh3 = Ps(None, None, "sp")
    st_spec = Ps(None, None, None, None)
    cs_spec = Ps(None, "sp", None, None, None)
    in_specs = (bh4, bh4, bh4, bh3, bh4, st_spec, Ps(None, "sp"))
    out_specs = (bh4, st_spec, cs_spec) if return_chunk_states else (bh4, st_spec)

    def _ref_loss(qa, ka, va, ba, da, sa):
        outs = kda_chunk(
            qa,
            ka,
            va,
            ba,
            da,
            sa,
            seg,
            chunk_size=32,
            continue_initial_state=True,
            return_chunk_states=return_chunk_states,
            platform="xla",
        )
        loss = jnp.sum(outs[0] * cot_out) + 0.1 * jnp.sum(outs[1])
        if return_chunk_states:
            loss = loss + 0.05 * jnp.sum(outs[2])
        return loss, outs

    def _sp_loss(qa, ka, va, ba, da, sa):
        with mesh:
            outs = kda_chunk(
                qa,
                ka,
                va,
                ba,
                da,
                sa,
                seg,
                chunk_size=32,
                continue_initial_state=True,
                return_chunk_states=return_chunk_states,
                platform="xla",
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                sequence_axis_name="sp",
            )
        loss = jnp.sum(outs[0] * cot_out) + 0.1 * jnp.sum(outs[1])
        if return_chunk_states:
            loss = loss + 0.05 * jnp.sum(outs[2])
        return loss, outs

    (_, outs_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(6), has_aux=True))(
        q, k, v, beta, decay, s0
    )
    (_, outs_sp), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(6), has_aux=True))(
        q, k, v, beta, decay, s0
    )

    for idx, (os_, or_) in enumerate(zip(outs_sp, outs_ref, strict=True)):
        assert_allclose(os_, or_, atol=2e-4, err_msg=f"kda_chunk Ulysses out[{idx}] mismatch")
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gs)))
        assert_allclose(gs, gr, atol=5e-4, err_msg=f"kda_chunk Ulysses grad[{idx}] mismatch")


def test_kernel_delta_attention_ulysses_fwd_and_bwd_parity():
    """kernel_delta_attention under Ulysses SP matches unsharded forward, state, and gradients."""
    mesh = _make_sp_mesh(2)
    bsz, seq_len, heads, dim = 2, 64, 4, 16
    rng = np.random.default_rng(800)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    beta = jax.nn.sigmoid(jnp.asarray(rng.standard_normal((bsz, seq_len, heads)), jnp.float32))
    decay = -jnp.abs(jnp.asarray(rng.standard_normal((bsz, seq_len, heads)) * 0.05, jnp.float32))
    s0 = jnp.asarray(rng.standard_normal((bsz, heads, dim, dim)) * 0.1, jnp.float32)
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.1, jnp.float32)

    seq4, seq3, st_spec = Ps(None, "sp", None, None), Ps(None, "sp", None), Ps(None, None, None, None)

    def _ref_loss(qa, ka, va, ba, da, sa):
        out, st = kernel_delta_attention(qa, ka, va, ba, da, sa, chunk_size=16, return_state=True, platform="xla")
        return jnp.sum(out * cot) + 0.1 * jnp.sum(st), (out, st)

    def _sp_loss(qa, ka, va, ba, da, sa):
        with mesh:
            out, st = kernel_delta_attention(
                qa,
                ka,
                va,
                ba,
                da,
                sa,
                chunk_size=16,
                return_state=True,
                platform="xla",
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, seq3, seq3, st_spec),
                out_specs=(seq4, st_spec),
                sequence_axis_name="sp",
            )
        return jnp.sum(out * cot) + 0.1 * jnp.sum(st), (out, st)

    (_, (out_ref, st_ref)), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(6), has_aux=True))(
        q, k, v, beta, decay, s0
    )
    (_, (out_sp, st_sp)), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(6), has_aux=True))(
        q, k, v, beta, decay, s0
    )

    assert_allclose(out_sp, out_ref, atol=2e-4)
    assert_allclose(st_sp, st_ref, atol=2e-4)
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert_allclose(gs, gr, atol=5e-4, err_msg=f"KDA Ulysses grad[{idx}] mismatch")


def test_gla_attention_ulysses_fwd_and_bwd_parity():
    """gla_attention under Ulysses SP matches unsharded forward, state, and gradients."""
    mesh = _make_sp_mesh(2)
    bsz, seq_len, heads, dim = 2, 32, 4, 16
    rng = np.random.default_rng(900)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    g = -jnp.abs(jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.1, jnp.float32))
    g_gamma = -jnp.abs(jnp.asarray(rng.standard_normal((bsz, heads)) * 0.1, jnp.float32))
    s0 = jnp.asarray(rng.standard_normal((bsz, heads, dim, dim)) * 0.1, jnp.float32)
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.1, jnp.float32)

    seq4, st_spec = Ps(None, "sp", None, None), Ps(None, None, None, None)

    def _ref_loss(qa, ka, va, ga, sa):
        out, st = gla_attention(qa, ka, va, ga, g_gamma, sa, None, return_state=True, platform="xla")
        return jnp.sum(out * cot) + 0.1 * jnp.sum(st), (out, st)

    def _sp_loss(qa, ka, va, ga, sa):
        with mesh:
            out, st = gla_attention(
                qa,
                ka,
                va,
                ga,
                g_gamma,
                sa,
                None,
                return_state=True,
                platform="xla",
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, seq4, Ps(None, None), st_spec, None),
                out_specs=(seq4, st_spec),
                sequence_axis_name="sp",
            )
        return jnp.sum(out * cot) + 0.1 * jnp.sum(st), (out, st)

    (_, (out_ref, st_ref)), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(5), has_aux=True))(
        q, k, v, g, s0
    )
    (_, (out_sp, st_sp)), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(5), has_aux=True))(
        q, k, v, g, s0
    )

    assert_allclose(out_sp, out_ref, atol=2e-4)
    assert_allclose(st_sp, st_ref, atol=2e-4)
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert_allclose(gs, gr, atol=5e-4, err_msg=f"GLA Ulysses grad[{idx}] mismatch")


@pytest.mark.parametrize(("tp_size", "sp_size"), [(1, 2), (2, 2)])
def test_lightning_attention_ulysses_global_gamma_parity(tp_size: int, sp_size: int):
    """lightning_attention under 1D SP and 2D (tp, sp) preserves exact global head decay slopes."""
    mesh = _make_tp_sp_mesh(tp_size, sp_size) if tp_size > 1 else _make_sp_mesh(sp_size)
    bsz, seq_len, heads, dim = 2, 32, 8, 16
    rng = np.random.default_rng(1000 + tp_size + sp_size)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    s0 = jnp.asarray(rng.standard_normal((bsz, heads, dim, dim)) * 0.1, jnp.float32)
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.1, jnp.float32)

    h_ax = "tp" if tp_size > 1 else None
    seq4 = Ps(None, "sp", h_ax, None)
    st_spec = Ps(None, h_ax, None, None)

    def _ref_loss(qa, ka, va, sa):
        out, st = lightning_attention(
            qa, ka, va, sa, None, layer_idx=3, num_layers=24, return_state=True, platform="xla"
        )
        return jnp.sum(out * cot) + 0.1 * jnp.sum(st), (out, st)

    def _sp_loss(qa, ka, va, sa):
        with mesh:
            out, st = lightning_attention(
                qa,
                ka,
                va,
                sa,
                None,
                layer_idx=3,
                num_layers=24,
                return_state=True,
                platform="xla",
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, st_spec, None),
                out_specs=(seq4, st_spec),
                sequence_axis_name="sp",
            )
        return jnp.sum(out * cot) + 0.1 * jnp.sum(st), (out, st)

    (_, (out_ref, st_ref)), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(4), has_aux=True))(
        q, k, v, s0
    )
    (_, (out_sp, st_sp)), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(4), has_aux=True))(q, k, v, s0)

    assert_allclose(out_sp, out_ref, atol=2e-4, err_msg="LightningAttention Ulysses output mismatch")
    assert_allclose(st_sp, st_ref, atol=2e-4, err_msg="LightningAttention Ulysses state mismatch")
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert_allclose(gs, gr, atol=5e-4, err_msg=f"LightningAttention Ulysses grad[{idx}] mismatch")


def test_recurrent_attention_ulysses_fwd_and_bwd_parity():
    """recurrent_attention under Ulysses SP matches unsharded forward, state, and all gradients."""
    mesh = _make_sp_mesh(2)
    bsz, seq_len, heads, dim = 2, 32, 4, 16
    rng = np.random.default_rng(1100)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.2, jnp.float32)
    g = -jnp.abs(jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.1, jnp.float32))
    g_gamma = -jnp.abs(jnp.asarray(rng.standard_normal((heads,)) * 0.1, jnp.float32))
    gk = -jnp.abs(jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.05, jnp.float32))
    gv = -jnp.abs(jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.05, jnp.float32))
    s0 = jnp.asarray(rng.standard_normal((bsz, heads, dim, dim)) * 0.1, jnp.float32)
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, heads, dim)) * 0.1, jnp.float32)

    seq4, st_spec = Ps(None, "sp", None, None), Ps(None, None, None, None)

    def _ref_loss(qa, ka, va, ga, gka, gva, sa):
        out, st = recurrent_attention(qa, ka, va, ga, g_gamma, gka, gva, sa, None, return_state=True, platform="xla")
        return jnp.sum(out * cot) + 0.1 * jnp.sum(st), (out, st)

    def _sp_loss(qa, ka, va, ga, gka, gva, sa):
        with mesh:
            out, st = recurrent_attention(
                qa,
                ka,
                va,
                ga,
                g_gamma,
                gka,
                gva,
                sa,
                None,
                return_state=True,
                platform="xla",
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, seq4, Ps(None), seq4, seq4, st_spec, None),
                out_specs=(seq4, st_spec),
                sequence_axis_name="sp",
            )
        return jnp.sum(out * cot) + 0.1 * jnp.sum(st), (out, st)

    (_, (out_ref, st_ref)), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=range(7), has_aux=True))(
        q, k, v, g, gk, gv, s0
    )
    (_, (out_sp, st_sp)), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=range(7), has_aux=True))(
        q, k, v, g, gk, gv, s0
    )

    assert_allclose(out_sp, out_ref, atol=2e-4)
    assert_allclose(st_sp, st_ref, atol=2e-4)
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert_allclose(gs, gr, atol=5e-4, err_msg=f"Recurrent Ulysses grad[{idx}] mismatch")


@pytest.mark.slow
def test_gdr_and_ring_ulysses_tpu_steady_state_benchmark():
    """Steady-state TPU benchmark comparing Ulysses SP=2 against affine (GDR) and ring (ring_attention)."""
    if device_platform() != "tpu":
        pytest.skip("TPU steady-state benchmark")
    mesh = _make_sp_mesh(2)
    batch, seq_len, q_heads, v_heads, dim = 1, 8192, 4, 12, 128
    rng = np.random.default_rng(1200)
    q = jax.device_put(
        jnp.asarray(rng.standard_normal((batch, seq_len, q_heads, dim)) * 0.1, jnp.bfloat16),
        NamedSharding(mesh, Ps(None, "sp", None, None)),
    )
    k = jax.device_put(
        jnp.asarray(rng.standard_normal((batch, seq_len, q_heads, dim)) * 0.1, jnp.bfloat16),
        NamedSharding(mesh, Ps(None, "sp", None, None)),
    )
    v = jax.device_put(
        jnp.asarray(rng.standard_normal((batch, seq_len, v_heads, dim)) * 0.1, jnp.bfloat16),
        NamedSharding(mesh, Ps(None, "sp", None, None)),
    )
    beta = jax.device_put(
        jax.nn.sigmoid(jnp.asarray(rng.standard_normal((batch, seq_len, v_heads)), jnp.float32)).astype(jnp.bfloat16),
        NamedSharding(mesh, Ps(None, "sp", None)),
    )
    decay = jax.device_put(
        (jnp.asarray(rng.standard_normal((batch, seq_len, v_heads)), jnp.float32) * -0.02).astype(jnp.bfloat16),
        NamedSharding(mesh, Ps(None, "sp", None)),
    )

    seq4, seq3 = Ps(None, "sp", None, None), Ps(None, "sp", None)
    cfg_u = GatedDeltaRuleConfig(chunk_size=256, platform="pallas", backend="tpu", sequence_parallel_mode="ulysses")
    cfg_a = GatedDeltaRuleConfig(chunk_size=256, platform="pallas", backend="tpu", sequence_parallel_mode="affine")

    def _bench(fn, warmup: int = 3, iters: int = 10) -> float:
        for _ in range(warmup):
            jax.block_until_ready(fn())
        t0 = time.perf_counter()
        for _ in range(iters):
            jax.block_until_ready(fn())
        return (time.perf_counter() - t0) * 1000.0 / iters

    def _run_gdr(cfg):
        with mesh:
            return gated_delta_rule(
                q,
                k,
                v,
                beta,
                decay,
                None,
                None,
                return_state=False,
                cfg=cfg,
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, seq3, seq3, None),
                out_specs=seq4,
                sequence_axis_name="sp",
            )

    fn_u = jax.jit(lambda: _run_gdr(cfg_u))
    fn_a = jax.jit(lambda: _run_gdr(cfg_a))
    ms_u = _bench(fn_u)
    ms_a = _bench(fn_a)
    assert ms_u > 0.0 and ms_a > 0.0
    assert ms_u < ms_a, f"Expected GDR Ulysses ({ms_u:.2f} ms) to be faster than affine ({ms_a:.2f} ms)"


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "packed", "overlap"),
    [
        (6, 1, False, True),
        (6, 1, True, True),
        (6, 1, True, False),
        (6, 3, False, True),
        (3, 1, True, True),
    ],
    ids=["hq6_hkv1_unseg", "hq6_hkv1_packed_ov", "hq6_hkv1_packed_noov", "hq6_hkv3_rep", "hq3_hkv1_halfswap"],
)
def test_hybrid_ulysses_zigzag_sp4_dual_stream_parity(num_q_heads, num_kv_heads, packed, overlap):
    """Hybrid Ulysses x Zigzag SP=4 DualStreamAttention matches unsharded SP=1 on FWD + all 5 grads."""
    if device_platform() != "tpu":
        pytest.skip("Hybrid Ulysses x Zigzag SplashAttention path is TPU Pallas specific")
    mesh = _make_sp_mesh(4)
    rng = np.random.default_rng(701 + num_q_heads * 10 + num_kv_heads)
    bsz, seq_len, dim, win = 1, 2048, 256, 128
    q = jnp.asarray(rng.standard_normal((bsz, num_q_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    kg = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    vg = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    kl = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    vl = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((bsz, num_q_heads, seq_len, dim)) * 0.1, jnp.bfloat16)

    seg = None
    if packed:
        seg_np = np.full((bsz, seq_len), -1, dtype=np.int32)
        seg_np[:, :512] = 0
        seg_np[:, 512:1280] = 1
        seg_np[:, 1280:1920] = 2
        seg = jnp.asarray(seg_np)

    cfg = DualStreamAttentionConfig(platform="pallas", backend="tpu", sliding_window=win, overlap=overlap)
    seq4 = Ps(None, None, "sp", None)
    seq2 = Ps(None, "sp")
    in_specs = (seq4, seq4, seq4, seq4, seq4) + ((seq2, seq2, seq2, seq2) if packed else ())

    def _ref_loss(qa, kga, vga, kla, vla):
        out = dual_stream_attention(
            qa, kga, vga, kla, vla, seg, seg, seg, seg, sliding_window=win, overlap=overlap, cfg=cfg
        )
        return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

    def _sp_loss(qa, kga, vga, kla, vla):
        with mesh:
            out = dual_stream_attention(
                qa,
                kga,
                vga,
                kla,
                vla,
                seg,
                seg,
                seg,
                seg,
                sliding_window=win,
                overlap=overlap,
                cfg=cfg,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=seq4,
                sequence_axis_name="sp",
            )
        return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
        q, kg, vg, kl, vl
    )
    (_, out_sp), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
        jax.device_put(q, NamedSharding(mesh, seq4)),
        jax.device_put(kg, NamedSharding(mesh, seq4)),
        jax.device_put(vg, NamedSharding(mesh, seq4)),
        jax.device_put(kl, NamedSharding(mesh, seq4)),
        jax.device_put(vl, NamedSharding(mesh, seq4)),
    )

    assert_allclose(out_sp.astype(jnp.float32), out_ref.astype(jnp.float32), atol=2e-2, rtol=2e-2)
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        gs_f = np.asarray(gs, dtype=np.float32)
        gr_f = np.asarray(gr, dtype=np.float32)
        assert np.isfinite(gs_f).all(), f"DualStream SP=4 grad[{idx}] non-finite"
        rel_l2 = np.linalg.norm(gs_f - gr_f) / max(np.linalg.norm(gr_f), 1e-6)
        assert rel_l2 < 1e-2, f"DualStream SP=4 grad[{idx}] rel_l2={rel_l2:.4e}"


@pytest.mark.parametrize(
    ("op_name", "num_q_heads", "num_kv_heads", "packed", "fused_bwd"),
    [
        ("blocksparse", 6, 1, False, False),
        ("blocksparse", 6, 1, True, True),
        ("blocksparse", 6, 2, False, False),
        ("blocksparse", 3, 1, True, False),
        ("ring", 6, 1, False, False),
        ("ring", 3, 1, False, False),
        ("flash", 6, 1, False, False),
        ("flash", 3, 1, False, False),
    ],
    ids=[
        "bs_6_1_unseg",
        "bs_6_1_packed_fused",
        "bs_6_2_a2a",
        "bs_3_1_halfswap",
        "ring_6_1",
        "ring_3_1_halfswap",
        "flash_6_1",
        "flash_3_1_halfswap",
    ],
)
def test_hybrid_ulysses_zigzag_sp4_blocksparse_ring_flash_parity(op_name, num_q_heads, num_kv_heads, packed, fused_bwd):
    """Hybrid Ulysses x Zigzag SP=4 BlockSparse/Ring/Flash match unsharded SP=1 on FWD + dQ/dK/dV."""
    if device_platform() != "tpu":
        pytest.skip("Hybrid Ulysses x Zigzag SplashAttention path is TPU Pallas specific")
    mesh = _make_sp_mesh(4)
    rng = np.random.default_rng(801 + num_q_heads * 10 + num_kv_heads)
    bsz, seq_len, dim = 1, 2048, 256

    if op_name == "blocksparse":
        q = jnp.asarray(rng.standard_normal((bsz, num_q_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
        k = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
        v = jnp.asarray(rng.standard_normal((bsz, num_kv_heads, seq_len, dim)) * 0.2, jnp.bfloat16)
        cot = jnp.asarray(rng.standard_normal((bsz, num_q_heads, seq_len, dim)) * 0.1, jnp.bfloat16)
        seq4 = Ps(None, None, "sp", None)
        mask_ref = None
        mask_sp = None
        if packed:
            seg_np = np.full((bsz, seq_len), -1, dtype=np.int32)
            seg_np[:, :640] = 0
            seg_np[:, 640:1408] = 1
            seg_np[:, 1408:1920] = 2
            seg = jnp.asarray(seg_np)
            mask_ref = MaskInfo.from_segments(q_segment_ids=seg)
            mask_sp = MaskInfo.from_segments(
                q_segment_ids=jax.device_put(seg, NamedSharding(mesh, Ps(None, "sp"))),
                batch_axis_name=None,
                qheads_axis_name=None,
                kvheads_axis_name=None,
                sequence_axis_name="sp",
            )
        cfg = BlockSparseAttentionConfig(
            fwd_params=FwdParams(q_blocksize=256, kv_blocksize=256),
            bwd_params=BwdParams(q_blocksize=256, kv_blocksize=256),
            platform="pallas",
            backend="tpu",
        )
        in_specs = (seq4, seq4, seq4, None, None)

        def _ref_loss(qa, ka, va):
            out = blocksparse_attention(
                qa, ka, va, None, None, mask_info=mask_ref, causal=True, fused_backward=fused_bwd, cfg=cfg
            )
            return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

        def _sp_loss(qa, ka, va):
            out = blocksparse_attention(
                qa,
                ka,
                va,
                None,
                None,
                mask_info=mask_sp,
                causal=True,
                fused_backward=fused_bwd,
                cfg=cfg,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=seq4,
                sequence_axis_name="sp",
            )
            return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

    else:
        q = jnp.asarray(rng.standard_normal((bsz, seq_len, num_q_heads, dim)) * 0.2, jnp.bfloat16)
        k = jnp.asarray(rng.standard_normal((bsz, seq_len, num_kv_heads, dim)) * 0.2, jnp.bfloat16)
        v = jnp.asarray(rng.standard_normal((bsz, seq_len, num_kv_heads, dim)) * 0.2, jnp.bfloat16)
        cot = jnp.asarray(rng.standard_normal((bsz, seq_len, num_q_heads, dim)) * 0.1, jnp.bfloat16)
        seq4 = Ps(None, "sp", None, None)

        if op_name == "ring":
            cfg = RingAttentionConfig(
                fwd_params=FwdParams(q_blocksize=256, kv_blocksize=256),
                bwd_params=BwdParams(q_blocksize=256, kv_blocksize=256),
                platform="pallas",
                backend="tpu",
            )

            def _ref_loss(qa, ka, va):
                out = ring_attention(qa, ka, va, causal=True, cfg=cfg)
                return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

            def _sp_loss(qa, ka, va):
                out = ring_attention(
                    qa,
                    ka,
                    va,
                    causal=True,
                    axis_name="sp",
                    cfg=cfg,
                    mesh=mesh,
                    in_specs=(seq4, seq4, seq4, None, None),
                    out_specs=seq4,
                )
                return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

        else:
            cfg = FlashAttentionConfig(
                fwd_params=FwdParams(q_blocksize=256, kv_blocksize=256),
                bwd_params=BwdParams(q_blocksize=256, kv_blocksize=256),
                platform="pallas",
                backend="tpu",
            )

            def _ref_loss(qa, ka, va):
                out = flash_attention(qa, ka, va, causal=True, cfg=cfg)
                return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

            def _sp_loss(qa, ka, va):
                out = flash_attention(
                    qa,
                    ka,
                    va,
                    causal=True,
                    cfg=cfg,
                    mesh=mesh,
                    in_specs=(seq4, seq4, seq4, None, None, None, None),
                    out_specs=seq4,
                    sequence_axis_name="sp",
                )
                return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    with jax.set_mesh(mesh):
        (_, out_sp), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=(0, 1, 2), has_aux=True))(
            jax.device_put(q, NamedSharding(mesh, seq4)),
            jax.device_put(k, NamedSharding(mesh, seq4)),
            jax.device_put(v, NamedSharding(mesh, seq4)),
        )

    assert_allclose(out_sp.astype(jnp.float32), out_ref.astype(jnp.float32), atol=3e-2, rtol=3e-2)
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        gs_f = np.asarray(gs, dtype=np.float32)
        gr_f = np.asarray(gr, dtype=np.float32)
        assert np.isfinite(gs_f).all(), f"{op_name} SP=4 grad[{idx}] non-finite"
        rel_l2 = np.linalg.norm(gs_f - gr_f) / max(np.linalg.norm(gr_f), 1e-6)
        assert rel_l2 < 1.5e-2, f"{op_name} SP=4 grad[{idx}] rel_l2={rel_l2:.4e}"


def test_xla_flash_attention_bfloat16_scan_backward_finite():
    """Regression: XLA flash_attention bf16 lax.scan backward must be finite and match f32 reference."""
    rng = np.random.default_rng(909)
    bsz, seq_len, hq, hkv, dim = 1, 256, 4, 2, 64
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.25, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)
    cfg = FlashAttentionConfig(
        fwd_params=FwdParams(q_blocksize=64, kv_blocksize=64),
        bwd_params=BwdParams(q_blocksize=64, kv_blocksize=64),
        platform="xla",
        backend="any",
    )

    def _loss(qa, ka, va):
        out = flash_attention(qa, ka, va, causal=True, platform="xla", cfg=cfg)
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_bf16), grads_bf16 = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_f32), grads_f32 = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True))(
        q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32)
    )

    assert bool(jnp.isfinite(out_bf16).all())
    assert_allclose(out_bf16.astype(jnp.float32), out_f32, atol=3e-2, rtol=3e-2)
    for idx, (gb, gf) in enumerate(zip(grads_bf16, grads_f32, strict=True)):
        assert bool(jnp.isfinite(gb).all()), f"XLA bf16 flash grad[{idx}] contains NaN/Inf"
        rel_l2 = float(jnp.linalg.norm(gb.astype(jnp.float32) - gf) / jnp.maximum(jnp.linalg.norm(gf), 1e-6))
        assert rel_l2 < 3e-2, f"XLA bf16 flash grad[{idx}] rel_l2={rel_l2:.4e}"


@pytest.mark.parametrize("sp_size", [2, 4])
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
def test_gdr_pallas_bf16_output_frozen_grad_identity_and_c256_sp_parity(sp_size, packed):
    """Verify GDR Pallas bf16 output dtype, bit-exact frozen-vs-grad forward identity, and C=256 SP parity."""
    if device_platform() != "tpu":
        pytest.skip("GDR Pallas TPU test requires TPU backend")
    mesh = _make_sp_mesh(sp_size)
    rng = np.random.default_rng(1001 + sp_size)
    bsz, seq_len, hq, hv, dim = 1, 2048, 4, 12, 128
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.15, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.15, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hv, dim)) * 0.15, jnp.bfloat16)
    beta = jnp.asarray(rng.uniform(0.1, 0.9, (bsz, seq_len, hv)), jnp.bfloat16)
    decay = jnp.asarray(-rng.uniform(0.05, 0.4, (bsz, seq_len, hv)), jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, hv, dim)) * 0.1, jnp.float32)
    seg = None
    if packed:
        seg_np = np.concatenate([np.full((bsz, seq_len // 4), i, np.int32) for i in range(4)], axis=1)
        seg = jnp.asarray(seg_np)

    cfg = GatedDeltaRuleConfig(chunk_size=256, platform="pallas", backend="tpu", sequence_parallel_mode="ulysses")
    seq4, seq3, seq2 = Ps(None, "sp", None, None), Ps(None, "sp", None), Ps(None, "sp")
    in_specs = (seq4, seq4, seq4, seq3, seq3, None) + ((seq2,) if packed else ())

    def _ref_fwd(qa, ka, va, ba, da):
        return gated_delta_rule(qa, ka, va, ba, da, seg, None, use_qk_l2norm=True, return_state=False, cfg=cfg)

    def _ref_loss(qa, ka, va, ba, da):
        out = _ref_fwd(qa, ka, va, ba, da)
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, ka, va, ba, da):
        with mesh:
            out = gated_delta_rule(
                qa,
                ka,
                va,
                ba,
                da,
                seg,
                None,
                use_qk_l2norm=True,
                return_state=False,
                cfg=cfg,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=seq4,
                sequence_axis_name="sp",
            )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    out_frozen = jax.jit(_ref_fwd)(q, k, v, beta, decay)
    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
        q, k, v, beta, decay
    )
    (_, out_sp), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
        jax.device_put(q, NamedSharding(mesh, seq4)),
        jax.device_put(k, NamedSharding(mesh, seq4)),
        jax.device_put(v, NamedSharding(mesh, seq4)),
        jax.device_put(beta, NamedSharding(mesh, seq3)),
        jax.device_put(decay, NamedSharding(mesh, seq3)),
    )

    assert out_frozen.dtype == jnp.bfloat16
    assert out_ref.dtype == jnp.bfloat16
    assert out_sp.dtype == jnp.bfloat16
    # Frozen forward vs grad-enabled forward must be bit-identical (zero KL drift)
    np.testing.assert_array_equal(np.asarray(out_frozen), np.asarray(out_ref))
    assert_allclose(out_sp.astype(jnp.float32), out_ref.astype(jnp.float32), atol=1e-3, rtol=1e-3)
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        assert_allclose(
            gs.astype(jnp.float32),
            gr.astype(jnp.float32),
            atol=5e-3,
            rtol=5e-3,
            err_msg=f"GDR C=256 SP={sp_size} grad[{idx}] mismatch",
        )


@pytest.mark.parametrize("seq_len", [384, 768], ids=["seq384_odd128", "seq768_odd256"])
def test_flash_ulysses_splash_non_pow2_seq_len_tpu(seq_len):
    """Regression: Flash Ulysses->Splash resolves divisible block sizes at non-pow2 multiples of 128/256."""
    if device_platform() != "tpu":
        pytest.skip("TPU Splash block-size divisibility regression requires TPU backend")
    mesh = _make_sp_mesh(2)
    rng = np.random.default_rng(1100 + seq_len)
    bsz, hq, hkv, dim = 1, 6, 1, 256
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)

    cfg = FlashAttentionConfig(platform="pallas", backend="tpu")
    seq4 = Ps(None, "sp", None, None)

    def _ref_loss(qa, ka, va):
        out = flash_attention(qa, ka, va, causal=True, platform="xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _sp_loss(qa, ka, va):
        out = flash_attention(
            qa,
            ka,
            va,
            causal=True,
            cfg=cfg,
            mesh=mesh,
            in_specs=(seq4, seq4, seq4, None, None, None, None),
            out_specs=seq4,
            sequence_axis_name="sp",
        )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    with jax.set_mesh(mesh):
        (_, out_sp), grads_sp = jax.jit(jax.value_and_grad(_sp_loss, argnums=(0, 1, 2), has_aux=True))(
            jax.device_put(q, NamedSharding(mesh, seq4)),
            jax.device_put(k, NamedSharding(mesh, seq4)),
            jax.device_put(v, NamedSharding(mesh, seq4)),
        )

    assert_allclose(out_sp.astype(jnp.float32), out_ref.astype(jnp.float32), atol=3e-2, rtol=3e-2)
    for idx, (gs, gr) in enumerate(zip(grads_sp, grads_ref, strict=True)):
        gs_f = np.asarray(gs, dtype=np.float32)
        gr_f = np.asarray(gr, dtype=np.float32)
        assert np.isfinite(gs_f).all(), f"Flash seq={seq_len} SP=2 grad[{idx}] non-finite"
        rel_l2 = np.linalg.norm(gs_f - gr_f) / max(np.linalg.norm(gr_f), 1e-6)
        assert rel_l2 < 2e-2, f"Flash seq={seq_len} SP=2 grad[{idx}] rel_l2={rel_l2:.4e}"


def test_blocksparse_sp_xla_fallthrough_raises_instead_of_silent_corruption():
    """Regression: blocksparse SP fallthrough on XLA/Pallas must raise instead of silently running per-shard."""
    mesh = _make_sp_mesh(4)
    rng = np.random.default_rng(1205)
    bsz, hq, hkv, seq_len, dim = 1, 6, 1, 512, 128
    seq4 = Ps(None, None, "sp", None)
    q = jax.device_put(
        jnp.asarray(rng.standard_normal((bsz, hq, seq_len, dim)) * 0.1, jnp.bfloat16), NamedSharding(mesh, seq4)
    )
    k = jax.device_put(
        jnp.asarray(rng.standard_normal((bsz, hkv, seq_len, dim)) * 0.1, jnp.bfloat16), NamedSharding(mesh, seq4)
    )
    v = jax.device_put(
        jnp.asarray(rng.standard_normal((bsz, hkv, seq_len, dim)) * 0.1, jnp.bfloat16), NamedSharding(mesh, seq4)
    )

    cfg_xla = BlockSparseAttentionConfig(platform="xla", backend="any", sequence_parallel_mode="auto")
    with pytest.raises(ValueError, match="cannot fall through to native execution"):
        with jax.set_mesh(mesh):
            blocksparse_attention(
                q,
                k,
                v,
                None,
                None,
                causal=True,
                cfg=cfg_xla,
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, None, None),
                out_specs=seq4,
                sequence_axis_name="sp",
            )

    cfg_native = BlockSparseAttentionConfig(platform="xla", backend="any", sequence_parallel_mode="native")
    with pytest.raises(ValueError, match="cannot fall through to native execution"):
        with jax.set_mesh(mesh):
            blocksparse_attention(
                q,
                k,
                v,
                None,
                None,
                causal=True,
                cfg=cfg_native,
                mesh=mesh,
                in_specs=(seq4, seq4, seq4, None, None),
                out_specs=seq4,
                sequence_axis_name="sp",
            )
