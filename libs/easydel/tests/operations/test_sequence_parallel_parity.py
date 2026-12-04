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

"""TPU Sequence Parallelism (``sp=1`` vs ``sp=2``) forward/backward parity and timing suite.

Verifies that EasyDeL's sequence-processing operation adapters and Qwen3.5
Looped Dual-Stream blocks preserve ``sp`` end-to-end into eJKernel's sequence-
parallel paths (Ulysses ``all_to_all`` for attention, exact affine prefix scan
for GDR) with exact forward + backward gradient parity and steady-state timing:

1. ``dual_stream_attention`` (packed segments, ``overlap=True`` and ``overlap=False``)
2. ``gated_delta_rule`` (plain & packed segments, grouped QK/V heads)
3. ``flash_attn2`` (causal + packed segments via ``MaskInfo``)
4. ``blocksparse`` (causal + packed segments via ``MaskInfo``)
5. ``ring`` (causal, packed segments, and shared 1-D ``softmax_aux``)
6. ``kda`` / ``kda_chunk`` (plain & packed per-channel decay)
7. 2-D ``tp=2, sp=2`` (4 TPU chips) parity across ops and mini Qwen3.5 Looped
   Dual-Stream (grouped GDR ``4 QK / 12 V`` + GQA ``12 Q / 2 KV`` -> ``6 Q / 1 KV`` local)
8. ``T=1`` decode regression under ``sp=2`` and ``tp=2, sp=2`` across
   ``DualStreamAttn``, ``FlashAttn``, ``BlockSparseAttn``, ``RingAttn``, and ``GatedDeltaRuleOp``
9. Mini Qwen3.5 Looped Dual-Stream block (causal ``conv1d`` — both
   ``_segment_aware_depthwise_conv`` and ``_stage_replicated_depthwise_conv`` —
   GDR, FlashAttention Pass-1, Dual-Stream Attention Pass-2, ``LoopGate``,
   ``loop_iter_embeddings``, ``RMSNorm``, and ``MLP``).

Run on a TPU host with at least 2 chips (4+ chips for the 2-D ``tp=2, sp=2`` tests):
    env -u XLA_FLAGS ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu,cpu JAX_PLATFORM_NAME=tpu \\
      uv run pytest -s libs/easydel/tests/operations/test_sequence_parallel_parity.py
"""

from __future__ import annotations

import time
import typing as tp

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.infra import EasyDeLBaseConfig
from easydel.infra.sharding import CANONICAL_MESH_AXIS_NAMES
from easydel.operations import OperationMetadata, OperationRegistry
from ejkernel.types import MaskInfo
from jax.sharding import Mesh, NamedSharding, PartitionSpec


def _require_two_tpus() -> None:
    """Skip cleanly unless running on a TPU host with at least two devices."""
    if jax.default_backend() != "tpu" or jax.device_count() < 2:
        pytest.skip("requires >= 2 TPU devices for sp=1 vs sp=2 parity")


def _require_four_tpus() -> None:
    """Skip cleanly unless running on a TPU host with at least four devices."""
    if jax.default_backend() != "tpu" or jax.device_count() < 4:
        pytest.skip("requires >= 4 TPU devices for 2-D tp=2, sp=2 parity")


def _make_sp_meshes() -> tuple[Mesh, Mesh]:
    """Construct matching 1-chip (``sp=1``) and 2-chip (``sp=2``) canonical meshes."""
    devices = np.asarray(jax.devices(), dtype=object)
    mesh_sp1 = Mesh(devices[:1].reshape((1, 1, 1, 1, 1, 1)), CANONICAL_MESH_AXIS_NAMES)
    mesh_sp2 = Mesh(devices[:2].reshape((1, 1, 1, 1, 1, 2)), CANONICAL_MESH_AXIS_NAMES)
    return mesh_sp1, mesh_sp2


def _make_tp_sp_meshes() -> tuple[Mesh, Mesh, Mesh]:
    """Construct 1-chip ``(tp=1, sp=1)``, 2-chip ``(tp=2, sp=1)``, and 4-chip ``(tp=2, sp=2)`` meshes."""
    devices = np.asarray(jax.devices(), dtype=object)
    mesh_1d = Mesh(devices[:1].reshape((1, 1, 1, 1, 1, 1)), CANONICAL_MESH_AXIS_NAMES)
    mesh_tp2_sp1 = Mesh(devices[:2].reshape((1, 1, 1, 1, 2, 1)), CANONICAL_MESH_AXIS_NAMES)
    mesh_tp2_sp2 = Mesh(devices[:4].reshape((1, 1, 1, 1, 2, 2)), CANONICAL_MESH_AXIS_NAMES)
    return mesh_1d, mesh_tp2_sp1, mesh_tp2_sp2


def _make_op_metadata(mesh: Mesh, *, runtime_dtype: jnp.dtype = jnp.bfloat16) -> OperationMetadata:
    """Build ``OperationMetadata`` pinned to ``mesh`` with ``sequence_axis_name='sp'``."""
    tp_size = int(mesh.shape["tp"])
    sp_size = int(mesh.shape["sp"])
    cfg = EasyDeLBaseConfig(sharding_axis_dims=(1, 1, 1, 1, tp_size, sp_size))
    cfg.set_model_mesh(mesh)
    return OperationMetadata(
        base_config=cfg,
        runtime_dtype=runtime_dtype,
        runtime_softmax_dtype=jnp.float32,
        sequence_axis_name="sp",
    )


def _place_for_mesh(arr: np.ndarray, mesh: Mesh, spec: PartitionSpec) -> jax.Array:
    """Place a NumPy array onto ``mesh`` with an explicit ``NamedSharding``."""
    return jax.device_put(arr, NamedSharding(mesh, spec))


def _assert_sequence_sharded(arr: jax.Array, seq_axis_index: int, axis_name: str = "sp") -> None:
    """Assert that ``arr`` remains sharded along ``axis_name`` on ``seq_axis_index``."""
    sharding = getattr(arr, "sharding", None)
    assert isinstance(sharding, NamedSharding), f"Expected NamedSharding, got {type(sharding)}"
    spec = sharding.spec
    assert len(spec) > seq_axis_index, f"PartitionSpec {spec} shorter than sequence dim {seq_axis_index}"
    entry = spec[seq_axis_index]
    axes = entry if isinstance(entry, tuple) else (entry,)
    assert axis_name in axes, f"Expected {axis_name!r} on dim {seq_axis_index} of {spec}"


def _measure_steady_state_ms(
    fn: tp.Callable[..., tp.Any],
    args: tuple[tp.Any, ...],
    *,
    warmup: int = 2,
    iters: int = 5,
) -> tuple[tp.Any, float]:
    """Run warmup iterations, then measure steady-state latency in milliseconds."""
    out = None
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        jax.block_until_ready(out)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return out, elapsed_ms


def _assert_array_parity(
    actual: jax.Array,
    expected: jax.Array,
    *,
    label: str,
    atol: float,
    rtol: float,
    max_rel_l2: float | None = None,
) -> None:
    """Assert numerical parity between ``sp=2`` and ``sp=1`` outputs/gradients."""
    a = np.asarray(actual, dtype=np.float32)
    b = np.asarray(expected, dtype=np.float32)
    assert np.all(np.isfinite(a)), f"{label}: sp=2 produced non-finite values"
    assert np.all(np.isfinite(b)), f"{label}: sp=1 produced non-finite values"
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=f"{label} mismatch (sp=2 vs sp=1)")
    if max_rel_l2 is not None:
        denom = max(float(np.linalg.norm(b)), 1e-6)
        rel_l2 = float(np.linalg.norm(a - b)) / denom
        assert rel_l2 <= max_rel_l2, f"{label}: rel_l2={rel_l2:.5f} > {max_rel_l2}"


def _assert_grad_tree_parity(
    grads_actual,
    grads_expected,
    *,
    label: str,
    required_suffixes: tuple[str, ...],
    atol: float = 5e-2,
    rtol: float = 5e-2,
    max_global_rel_l2: float = 1.5e-1,
    max_leaf_rel_l2: float = 1.5e-1,
    leaf_rel_norm_floor: float = 1e-2,
) -> None:
    """Assert parameter-gradient tree parity (finite, per-leaf bounds, global rel-L2, non-zero required leaves)."""
    flat_g1 = {str(k): np.asarray(v, dtype=np.float32) for k, v in grads_expected.flatten().items()}
    flat_g2 = {str(k): np.asarray(v, dtype=np.float32) for k, v in grads_actual.flatten().items()}
    assert set(flat_g1.keys()) == set(flat_g2.keys())

    seen_suffixes = set()
    sq_diff_total = 0.0
    sq_ref_total = 0.0
    for key in sorted(flat_g1.keys()):
        g1 = flat_g1[key]
        g2 = flat_g2[key]
        leaf_norm = float(np.linalg.norm(g1))
        _assert_array_parity(
            g2,
            g1,
            label=f"{label}.grad[{key}]",
            atol=atol,
            rtol=rtol,
            max_rel_l2=max_leaf_rel_l2 if leaf_norm >= leaf_rel_norm_floor else None,
        )
        sq_diff_total += float(np.sum((g2 - g1) ** 2))
        sq_ref_total += float(np.sum(g1**2))
        for suffix in required_suffixes:
            if key.endswith(suffix):
                seen_suffixes.add(suffix)
                assert float(np.linalg.norm(g2)) > 0.0, f"Zero grad for {key}"

    assert seen_suffixes == set(required_suffixes), (
        f"Missing expected parameter gradients: {set(required_suffixes) - seen_suffixes}"
    )
    global_rel_l2 = (sq_diff_total**0.5) / max(sq_ref_total**0.5, 1e-6)
    assert global_rel_l2 <= max_global_rel_l2, f"{label}: global grad rel_l2={global_rel_l2:.5f} > {max_global_rel_l2}"


def _packed_segments(bsz: int, seq_len: int) -> np.ndarray:
    """Build multi-document packed segment IDs crossing the ``sp=2`` midpoint boundary."""
    rows = []
    half = seq_len // 2
    for b in range(bsz):
        # Place document boundaries both inside each shard and straddling the sp midpoint.
        c1 = half - 20 + b * 7
        c2 = half + 36 - b * 5
        pad = 16
        row = np.full((seq_len,), -1, dtype=np.int32)
        row[:c1] = 0
        row[c1:c2] = 1
        row[c2 : seq_len - pad] = 2
        rows.append(row)
    return np.stack(rows, axis=0)


@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "disjoint"])
def test_dual_stream_attention_sp1_vs_sp2_parity_and_timing(overlap: bool):
    """Verify ``DualStreamAttn`` forward + backward parity and sharding for ``sp=1`` vs ``sp=2``."""
    _require_two_tpus()
    mesh_sp1, mesh_sp2 = _make_sp_meshes()

    rng = np.random.default_rng(101 + int(overlap))
    bsz, seq_len, num_q_heads, num_kv_heads, head_dim = 1, 512, 4, 2, 128
    q_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.2).astype(np.float32)
    kg_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    vg_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    kl_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    vl_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    dout_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.1).astype(np.float32)
    seg_np = _packed_segments(bsz, seq_len)

    def _run_on_mesh(mesh: Mesh, is_sp: bool):
        op = OperationRegistry.create("dual_stream_attention", _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
        spec_4d = PartitionSpec(None, "sp", None, None) if is_sp else PartitionSpec()
        spec_2d = PartitionSpec(None, "sp") if is_sp else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, spec_4d).astype(jnp.bfloat16)
        kg = _place_for_mesh(kg_np, mesh, spec_4d).astype(jnp.bfloat16)
        vg = _place_for_mesh(vg_np, mesh, spec_4d).astype(jnp.bfloat16)
        kl = _place_for_mesh(kl_np, mesh, spec_4d).astype(jnp.bfloat16)
        vl = _place_for_mesh(vl_np, mesh, spec_4d).astype(jnp.bfloat16)
        dout = _place_for_mesh(dout_np, mesh, spec_4d).astype(jnp.bfloat16)
        seg = _place_for_mesh(seg_np, mesh, spec_2d)

        @jax.jit
        def step(q_in, kg_in, vg_in, kl_in, vl_in, seg_in, dout_in):
            def loss_fn(q_, kg_, vg_, kl_, vl_):
                mi = MaskInfo.from_segments(q_segment_ids=seg_in, kv_segment_ids=seg_in)
                out = op(
                    query=q_,
                    k_global=kg_,
                    v_global=vg_,
                    k_local=kl_,
                    v_local=vl_,
                    global_mask_info=mi,
                    local_mask_info=mi,
                    softmax_scale=head_dim**-0.5,
                    sliding_window=128,
                    overlap=overlap,
                ).attention_outputs
                loss = jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32))
                return loss, out

            (_, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True)(
                q_in, kg_in, vg_in, kl_in, vl_in
            )
            return out, grads

        with mesh:
            return _measure_steady_state_ms(step, (q, kg, vg, kl, vl, seg, dout))

    (out1, grads1), ms_sp1 = _run_on_mesh(mesh_sp1, is_sp=False)
    (out2, grads2), ms_sp2 = _run_on_mesh(mesh_sp2, is_sp=True)

    _assert_sequence_sharded(out2, seq_axis_index=1)
    _assert_array_parity(
        out2, out1, label=f"dual_stream(overlap={overlap}).out", atol=1.5e-2, rtol=1.5e-2, max_rel_l2=1e-2
    )
    for name, g2, g1 in zip(("dq", "dkg", "dvg", "dkl", "dvl"), grads2, grads1, strict=True):
        _assert_array_parity(
            g2, g1, label=f"dual_stream(overlap={overlap}).{name}", atol=2.5e-2, rtol=2.5e-2, max_rel_l2=1.5e-2
        )

    print(
        f"[SP parity] dual_stream_attention(overlap={overlap}) sp=1: {ms_sp1:.3f} ms/step | sp=2: {ms_sp2:.3f} ms/step"
    )


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_gated_delta_rule_sp1_vs_sp2_parity_and_timing(packed: bool):
    """Verify ``GatedDeltaRuleOp`` forward + backward parity and sharding for ``sp=1`` vs ``sp=2``."""
    _require_two_tpus()
    mesh_sp1, mesh_sp2 = _make_sp_meshes()

    rng = np.random.default_rng(202 + int(packed))
    bsz, seq_len, num_qk_heads, num_v_heads, head_dim = 1, 512, 2, 4, 128
    q_np = (rng.standard_normal((bsz, seq_len, num_qk_heads, head_dim)) * 0.2).astype(np.float32)
    k_np = (rng.standard_normal((bsz, seq_len, num_qk_heads, head_dim)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((bsz, seq_len, num_v_heads, head_dim)) * 0.2).astype(np.float32)
    beta_np = (1.0 / (1.0 + np.exp(-rng.standard_normal((bsz, seq_len, num_v_heads))))).astype(np.float32)
    decay_np = (-0.2 - np.abs(rng.standard_normal((bsz, seq_len, num_v_heads))) * 0.3).astype(np.float32)
    dout_np = (rng.standard_normal((bsz, seq_len, num_v_heads, head_dim)) * 0.1).astype(np.float32)
    seg_np = _packed_segments(bsz, seq_len) if packed else None

    def _run_on_mesh(mesh: Mesh, is_sp: bool):
        op = OperationRegistry.create("gated_delta_rule", _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
        spec_4d = PartitionSpec(None, "sp", None, None) if is_sp else PartitionSpec()
        spec_3d = PartitionSpec(None, "sp", None) if is_sp else PartitionSpec()
        spec_2d = PartitionSpec(None, "sp") if is_sp else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, spec_4d).astype(jnp.bfloat16)
        k = _place_for_mesh(k_np, mesh, spec_4d).astype(jnp.bfloat16)
        v = _place_for_mesh(v_np, mesh, spec_4d).astype(jnp.bfloat16)
        beta = _place_for_mesh(beta_np, mesh, spec_3d).astype(jnp.bfloat16)
        decay = _place_for_mesh(decay_np, mesh, spec_3d).astype(jnp.bfloat16)
        dout = _place_for_mesh(dout_np, mesh, spec_4d).astype(jnp.bfloat16)
        seg = _place_for_mesh(seg_np, mesh, spec_2d) if seg_np is not None else None

        @jax.jit
        def step(q_in, k_in, v_in, beta_in, decay_in, seg_in, dout_in):
            def loss_fn(q_, k_, v_, b_, d_):
                res = op(
                    query=q_,
                    key=k_,
                    value=v_,
                    beta=b_,
                    decay=d_,
                    use_qk_l2norm=True,
                    seg_ids=seg_in,
                )
                out = res.attention_outputs
                state = res.recurrent_state
                loss = jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32)) + 0.01 * jnp.sum(
                    state.astype(jnp.float32)
                )
                return loss, (out, state)

            (_, (out, state)), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True)(
                q_in, k_in, v_in, beta_in, decay_in
            )
            return out, state, grads

        with mesh:
            return _measure_steady_state_ms(step, (q, k, v, beta, decay, seg, dout))

    (out1, state1, grads1), ms_sp1 = _run_on_mesh(mesh_sp1, is_sp=False)
    (out2, state2, grads2), ms_sp2 = _run_on_mesh(mesh_sp2, is_sp=True)

    _assert_sequence_sharded(out2, seq_axis_index=1)
    _assert_array_parity(out2, out1, label=f"gdr(packed={packed}).out", atol=2.5e-2, rtol=2.5e-2, max_rel_l2=1.5e-2)
    _assert_array_parity(
        state2, state1, label=f"gdr(packed={packed}).state", atol=2.5e-2, rtol=2.5e-2, max_rel_l2=1.5e-2
    )
    for name, g2, g1 in zip(("dq", "dk", "dv", "dbeta", "ddecay"), grads2, grads1, strict=True):
        _assert_array_parity(g2, g1, label=f"gdr(packed={packed}).{name}", atol=5e-2, rtol=5e-2, max_rel_l2=2e-2)

    print(f"[SP parity] gated_delta_rule(packed={packed}) sp=1: {ms_sp1:.3f} ms/step | sp=2: {ms_sp2:.3f} ms/step")


@pytest.mark.parametrize("packed", [False, True], ids=["causal", "packed"])
def test_flash_attention_sp1_vs_sp2_parity_and_timing(packed: bool):
    """Verify ``FlashAttn`` forward + backward parity and sharding for ``sp=1`` vs ``sp=2``."""
    _require_two_tpus()
    mesh_sp1, mesh_sp2 = _make_sp_meshes()

    rng = np.random.default_rng(303 + int(packed))
    bsz, seq_len, num_q_heads, num_kv_heads, head_dim = 1, 512, 4, 2, 128
    q_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.2).astype(np.float32)
    k_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    dout_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.1).astype(np.float32)
    seg_np = _packed_segments(bsz, seq_len) if packed else None

    def _run_on_mesh(mesh: Mesh, is_sp: bool):
        op = OperationRegistry.create("flash_attn2", _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
        spec_4d = PartitionSpec(None, "sp", None, None) if is_sp else PartitionSpec()
        spec_2d = PartitionSpec(None, "sp") if is_sp else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, spec_4d).astype(jnp.bfloat16)
        k = _place_for_mesh(k_np, mesh, spec_4d).astype(jnp.bfloat16)
        v = _place_for_mesh(v_np, mesh, spec_4d).astype(jnp.bfloat16)
        dout = _place_for_mesh(dout_np, mesh, spec_4d).astype(jnp.bfloat16)
        seg = _place_for_mesh(seg_np, mesh, spec_2d) if seg_np is not None else None

        @jax.jit
        def step(q_in, k_in, v_in, seg_in, dout_in):
            def loss_fn(q_, k_, v_):
                mi = MaskInfo.from_segments(q_segment_ids=seg_in, kv_segment_ids=seg_in) if seg_in is not None else None
                out = op(
                    query=q_,
                    key=k_,
                    value=v_,
                    mask_info=mi,
                    causal=True,
                    softmax_scale=head_dim**-0.5,
                ).attention_outputs
                loss = jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32))
                return loss, out

            (_, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(q_in, k_in, v_in)
            return out, grads

        with mesh:
            return _measure_steady_state_ms(step, (q, k, v, seg, dout))

    (out1, grads1), ms_sp1 = _run_on_mesh(mesh_sp1, is_sp=False)
    (out2, grads2), ms_sp2 = _run_on_mesh(mesh_sp2, is_sp=True)

    _assert_sequence_sharded(out2, seq_axis_index=1)
    _assert_array_parity(
        out2, out1, label=f"flash_attn2(packed={packed}).out", atol=1.5e-2, rtol=1.5e-2, max_rel_l2=1e-2
    )
    for name, g2, g1 in zip(("dq", "dk", "dv"), grads2, grads1, strict=True):
        _assert_array_parity(
            g2, g1, label=f"flash_attn2(packed={packed}).{name}", atol=2.5e-2, rtol=2.5e-2, max_rel_l2=1.5e-2
        )

    print(f"[SP parity] flash_attn2(packed={packed}) sp=1: {ms_sp1:.3f} ms/step | sp=2: {ms_sp2:.3f} ms/step")


@pytest.mark.parametrize("packed", [False, True], ids=["causal", "packed"])
def test_blocksparse_attention_sp1_vs_sp2_parity_and_timing(packed: bool):
    """Verify ``BlockSparseAttn`` (SplashAttention) forward + backward parity for ``sp=1`` vs ``sp=2``."""
    _require_two_tpus()
    mesh_sp1, mesh_sp2 = _make_sp_meshes()

    rng = np.random.default_rng(353 + int(packed))
    bsz, seq_len, num_q_heads, num_kv_heads, head_dim = 1, 512, 4, 2, 128
    q_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.2).astype(np.float32)
    k_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    dout_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.1).astype(np.float32)
    seg_np = _packed_segments(bsz, seq_len) if packed else None

    def _run_on_mesh(mesh: Mesh, is_sp: bool):
        op = OperationRegistry.create("blocksparse", _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
        spec_4d = PartitionSpec(None, "sp", None, None) if is_sp else PartitionSpec()
        spec_2d = PartitionSpec(None, "sp") if is_sp else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, spec_4d).astype(jnp.bfloat16)
        k = _place_for_mesh(k_np, mesh, spec_4d).astype(jnp.bfloat16)
        v = _place_for_mesh(v_np, mesh, spec_4d).astype(jnp.bfloat16)
        dout = _place_for_mesh(dout_np, mesh, spec_4d).astype(jnp.bfloat16)
        seg = _place_for_mesh(seg_np, mesh, spec_2d) if seg_np is not None else None

        @jax.jit
        def step(q_in, k_in, v_in, seg_in, dout_in):
            def loss_fn(q_, k_, v_):
                mi = MaskInfo.from_segments(q_segment_ids=seg_in, kv_segment_ids=seg_in) if seg_in is not None else None
                out = op(
                    query=q_,
                    key=k_,
                    value=v_,
                    mask_info=mi,
                    causal=True,
                    softmax_scale=head_dim**-0.5,
                ).attention_outputs
                loss = jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32))
                return loss, out

            (_, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(q_in, k_in, v_in)
            return out, grads

        with mesh:
            return _measure_steady_state_ms(step, (q, k, v, seg, dout))

    (out1, grads1), ms_sp1 = _run_on_mesh(mesh_sp1, is_sp=False)
    (out2, grads2), ms_sp2 = _run_on_mesh(mesh_sp2, is_sp=True)

    _assert_sequence_sharded(out2, seq_axis_index=1)
    _assert_array_parity(
        out2, out1, label=f"blocksparse(packed={packed}).out", atol=1.5e-2, rtol=1.5e-2, max_rel_l2=1e-2
    )
    for name, g2, g1 in zip(("dq", "dk", "dv"), grads2, grads1, strict=True):
        _assert_array_parity(
            g2, g1, label=f"blocksparse(packed={packed}).{name}", atol=2.5e-2, rtol=2.5e-2, max_rel_l2=1.5e-2
        )

    print(f"[SP parity] blocksparse(packed={packed}) sp=1: {ms_sp1:.3f} ms/step | sp=2: {ms_sp2:.3f} ms/step")


def _make_mini_qwen3_5_loop_config(
    mesh: Mesh,
    *,
    linear_attention_separate_proj: bool,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    linear_num_key_heads: int = 2,
    linear_num_value_heads: int = 4,
) -> ed.Qwen3_5TextConfig:
    """Create a 4-layer (3 GDR + 1 Full) Looped Dual-Stream Qwen3.5 config pinned to ``mesh``."""
    tp_size = int(mesh.shape["tp"])
    sp_size = int(mesh.shape["sp"])
    cfg = ed.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=128,
        max_position_embeddings=512,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        linear_attention_separate_proj=linear_attention_separate_proj,
        attn_output_gate=True,
        mtp_num_hidden_layers=0,
        attn_mechanism="flash_attn2",
        attn_dtype=jnp.bfloat16,
        kvdtype=jnp.bfloat16,
        scan_layers=False,
        sharding_axis_dims=(1, 1, 1, 1, tp_size, sp_size),
        loop_start_layer=0,
        loop_end_layer=4,
        num_loop_iterations=2,
        loop_gate_type="channel",
        loop_gate_init_biases=(-0.3, 0.7),
        loop_use_iteration_embedding=True,
        loop_gate_stochastic_rounding=False,
        loop_kv_cache_mode="hybrid_sliding_window",
        loop_kv_sliding_window=128,
        loop_kv_overlap=True,
    )
    cfg.set_model_mesh(mesh)
    return cfg


@pytest.mark.parametrize(
    ("packed", "separate_proj"),
    [(True, True), (False, False)],
    ids=["packed_seg_conv", "unpacked_stage_conv"],
)
def test_qwen3_5_looped_dual_stream_sp1_vs_sp2_parity_and_timing(packed: bool, separate_proj: bool):
    """Verify end-to-end mini Qwen3.5 Looped Dual-Stream forward + backward parity for ``sp=1`` vs ``sp=2``.

    Covers:
    - Causal ``conv1d`` across the ``sp=2`` boundary (both ``_segment_aware_depthwise_conv``
      and ``_stage_replicated_depthwise_conv`` with ``(batch, sp, None)`` halo exchange),
    - Grouped ``GatedDeltaRuleOp`` layers (layers 0..2),
    - Pass-1 ``FlashAttn`` and Pass-2 ``DualStreamAttn`` (layer 3),
    - ``LoopGate``, ``loop_iter_embeddings``, ``RMSNorm``, and ``MLP``.
    """
    _require_two_tpus()
    mesh_sp1, mesh_sp2 = _make_sp_meshes()

    bsz, seq_len = 1, 256
    rng = np.random.default_rng(404 + int(packed))
    input_ids_np = rng.integers(1, 255, size=(bsz, seq_len), dtype=np.int32)
    seg_np = _packed_segments(bsz, seq_len) if packed else None

    cfg_sp1 = _make_mini_qwen3_5_loop_config(mesh_sp1, linear_attention_separate_proj=separate_proj)
    cfg_sp2 = _make_mini_qwen3_5_loop_config(mesh_sp2, linear_attention_separate_proj=separate_proj)

    with mesh_sp1:
        model_sp1 = ed.Qwen3_5ForCausalLM(cfg_sp1, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=spx.Rngs(7))
        graphdef_sp1, params_sp1, rest_sp1 = model_sp1.split_module()

    with mesh_sp2:
        model_sp2 = ed.Qwen3_5ForCausalLM(cfg_sp2, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=spx.Rngs(7))
        graphdef_sp2, _, rest_sp2 = model_sp2.split_module()

    # Copy exact host weights from sp=1 onto sp=2 (replicated over sp) so initial parameters match bit-for-bit.
    rep_sp2 = NamedSharding(mesh_sp2, PartitionSpec())
    params_sp2 = jax.tree.map(
        lambda x: jax.device_put(np.asarray(x), rep_sp2) if hasattr(x, "shape") else x,
        params_sp1,
    )

    def _run_model(mesh: Mesh, model, graphdef, params, rest, is_sp: bool):
        spec_2d = PartitionSpec(None, "sp") if is_sp else PartitionSpec()
        ids = _place_for_mesh(input_ids_np, mesh, spec_2d)
        seg = _place_for_mesh(seg_np, mesh, spec_2d) if seg_np is not None else None

        @jax.jit
        def step(p_in, ids_in, seg_in):
            def loss_fn(p_):
                m = model.merge_module(graphdef, p_, rest)
                mi = MaskInfo.from_segments(q_segment_ids=seg_in, kv_segment_ids=seg_in) if seg_in is not None else None
                out = m(input_ids=ids_in, mask_info=mi)
                logits = out.logits
                valid = (seg_in >= 0).astype(jnp.float32) if seg_in is not None else jnp.ones(ids_in.shape, jnp.float32)
                loss = jnp.sum((logits.astype(jnp.float32) ** 2) * valid[..., None]) / jnp.maximum(
                    jnp.sum(valid) * logits.shape[-1], 1.0
                )
                return loss, logits

            (loss, logits), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_in)
            return loss, logits, grads

        with mesh:
            return _measure_steady_state_ms(step, (params, ids, seg))

    (loss1, logits1, grads1), ms_sp1 = _run_model(mesh_sp1, model_sp1, graphdef_sp1, params_sp1, rest_sp1, is_sp=False)
    (loss2, logits2, grads2), ms_sp2 = _run_model(mesh_sp2, model_sp2, graphdef_sp2, params_sp2, rest_sp2, is_sp=True)

    _assert_sequence_sharded(logits2, seq_axis_index=1)
    _assert_array_parity(loss2, loss1, label=f"qwen3_5_loop(packed={packed}).loss", atol=1e-2, rtol=1e-2)
    _assert_array_parity(
        logits2,
        logits1,
        label=f"qwen3_5_loop(packed={packed}).logits",
        atol=1.5e-1,
        rtol=1e-1,
        max_rel_l2=6e-2,
    )
    _assert_grad_tree_parity(
        grads2,
        grads1,
        label=f"qwen3_5_loop(packed={packed})",
        required_suffixes=(
            "conv1d.weight",
            "loop_gates.0.proj.weight",
            "loop_gates.1.proj.bias",
            "loop_iter_embeddings",
        ),
    )

    print(
        f"[SP parity] qwen3_5_looped_dual_stream(packed={packed}, separate_proj={separate_proj}) "
        f"sp=1: {ms_sp1:.3f} ms/step | sp=2: {ms_sp2:.3f} ms/step"
    )


@pytest.mark.parametrize("mode", ["causal", "packed", "shared_sink"])
def test_ring_attention_sp1_vs_sp2_parity_and_timing(mode: str):
    """Verify ``RingAttn`` causal, packed, and shared 1-D ``softmax_aux`` parity for ``sp=1`` vs ``sp=2``."""
    _require_two_tpus()
    mesh_sp1, mesh_sp2 = _make_sp_meshes()

    rng = np.random.default_rng(505 + ("causal", "packed", "shared_sink").index(mode))
    bsz, seq_len, num_q_heads, num_kv_heads, head_dim = 1, 512, 4, 2, 128
    q_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.2).astype(np.float32)
    k_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    dout_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.1).astype(np.float32)
    seg_np = _packed_segments(bsz, seq_len) if mode in ("packed", "shared_sink") else None
    aux_np = np.array([0.25, -0.5, 0.75], dtype=np.float32) if mode == "shared_sink" else None

    def _run_on_mesh(mesh: Mesh, is_sp: bool):
        op = OperationRegistry.create("ring", _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
        spec_4d = PartitionSpec(None, "sp", None, None) if is_sp else PartitionSpec()
        spec_2d = PartitionSpec(None, "sp") if is_sp else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, spec_4d).astype(jnp.bfloat16)
        k = _place_for_mesh(k_np, mesh, spec_4d).astype(jnp.bfloat16)
        v = _place_for_mesh(v_np, mesh, spec_4d).astype(jnp.bfloat16)
        dout = _place_for_mesh(dout_np, mesh, spec_4d).astype(jnp.bfloat16)
        seg = _place_for_mesh(seg_np, mesh, spec_2d) if seg_np is not None else None
        aux = _place_for_mesh(aux_np, mesh, PartitionSpec()) if aux_np is not None else None

        @jax.jit
        def step(q_in, k_in, v_in, aux_in, seg_in, dout_in):
            def loss_fn(q_, k_, v_, a_):
                mi = MaskInfo.from_segments(q_segment_ids=seg_in, kv_segment_ids=seg_in) if seg_in is not None else None
                out = op(
                    query=q_,
                    key=k_,
                    value=v_,
                    mask_info=mi,
                    softmax_aux=a_,
                    causal=True,
                    softmax_scale=head_dim**-0.5,
                ).attention_outputs
                loss = jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32))
                return loss, out

            argnums = (0, 1, 2, 3) if aux_in is not None else (0, 1, 2)
            (_, out), grads = jax.value_and_grad(loss_fn, argnums=argnums, has_aux=True)(q_in, k_in, v_in, aux_in)
            return out, grads

        with mesh:
            return _measure_steady_state_ms(step, (q, k, v, aux, seg, dout))

    (out1, grads1), ms_sp1 = _run_on_mesh(mesh_sp1, is_sp=False)
    (out2, grads2), ms_sp2 = _run_on_mesh(mesh_sp2, is_sp=True)

    _assert_sequence_sharded(out2, seq_axis_index=1)
    _assert_array_parity(out2, out1, label=f"ring(mode={mode}).out", atol=2e-2, rtol=2e-2, max_rel_l2=1.5e-2)
    grad_names = ("dq", "dk", "dv", "daux") if mode == "shared_sink" else ("dq", "dk", "dv")
    for name, g2, g1 in zip(grad_names, grads2, grads1, strict=True):
        _assert_array_parity(g2, g1, label=f"ring(mode={mode}).{name}", atol=3e-2, rtol=3e-2, max_rel_l2=2e-2)

    print(f"[SP parity] ring(mode={mode}) sp=1: {ms_sp1:.3f} ms/step | sp=2: {ms_sp2:.3f} ms/step")


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_kda_chunk_sp1_vs_sp2_parity_and_timing(packed: bool):
    """Verify ``KernelDeltaAttnOp`` (``chunk_impl='kda_chunk'``) forward + backward parity for ``sp=1`` vs ``sp=2``."""
    _require_two_tpus()
    mesh_sp1, mesh_sp2 = _make_sp_meshes()

    rng = np.random.default_rng(606 + int(packed))
    bsz, seq_len, num_heads, head_dim = 1, 256, 4, 128
    q_np = (rng.standard_normal((bsz, seq_len, num_heads, head_dim)) * 0.2).astype(np.float32)
    k_np = (rng.standard_normal((bsz, seq_len, num_heads, head_dim)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((bsz, seq_len, num_heads, head_dim)) * 0.2).astype(np.float32)
    beta_np = (1.0 / (1.0 + np.exp(-rng.standard_normal((bsz, seq_len, num_heads))))).astype(np.float32)
    decay_np = (-0.1 - np.abs(rng.standard_normal((bsz, seq_len, num_heads, head_dim))) * 0.4).astype(np.float32)
    s0_np = (rng.standard_normal((bsz, num_heads, head_dim, head_dim)) * 0.1).astype(np.float32)
    dout_np = (rng.standard_normal((bsz, seq_len, num_heads, head_dim)) * 0.1).astype(np.float32)
    seg_np = _packed_segments(bsz, seq_len) if packed else None

    def _run_on_mesh(mesh: Mesh, is_sp: bool):
        op = OperationRegistry.create("kda", _make_op_metadata(mesh, runtime_dtype=jnp.float32))
        spec_4d = PartitionSpec(None, "sp", None, None) if is_sp else PartitionSpec()
        spec_3d = PartitionSpec(None, "sp", None) if is_sp else PartitionSpec()
        spec_2d = PartitionSpec(None, "sp") if is_sp else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, spec_4d)
        k = _place_for_mesh(k_np, mesh, spec_4d)
        v = _place_for_mesh(v_np, mesh, spec_4d)
        beta = _place_for_mesh(beta_np, mesh, spec_3d)
        decay = _place_for_mesh(decay_np, mesh, spec_4d)
        s0 = _place_for_mesh(s0_np, mesh, PartitionSpec())
        dout = _place_for_mesh(dout_np, mesh, spec_4d)
        seg = _place_for_mesh(seg_np, mesh, spec_2d) if seg_np is not None else None

        @jax.jit
        def step(q_in, k_in, v_in, beta_in, decay_in, s0_in, seg_in, dout_in):
            def loss_fn(q_, k_, v_, b_, d_, s_):
                res = op(
                    query=q_,
                    key=k_,
                    value=v_,
                    beta=b_,
                    decay=d_,
                    recurrent_state=s_,
                    segment_ids=seg_in,
                    chunk_size=64,
                    per_channel_decay=True,
                    chunk_impl="kda_chunk",
                )
                out = res.attention_outputs
                state = res.recurrent_state
                loss = jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32)) + 0.01 * jnp.sum(
                    state.astype(jnp.float32)
                )
                return loss, (out, state)

            (_, (out, state)), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
                q_in, k_in, v_in, beta_in, decay_in, s0_in
            )
            return out, state, grads

        with mesh:
            return _measure_steady_state_ms(step, (q, k, v, beta, decay, s0, seg, dout))

    (out1, state1, grads1), ms_sp1 = _run_on_mesh(mesh_sp1, is_sp=False)
    (out2, state2, grads2), ms_sp2 = _run_on_mesh(mesh_sp2, is_sp=True)

    _assert_sequence_sharded(out2, seq_axis_index=1)
    _assert_array_parity(out2, out1, label=f"kda_chunk(packed={packed}).out", atol=1e-3, rtol=1e-3, max_rel_l2=1e-3)
    _assert_array_parity(
        state2, state1, label=f"kda_chunk(packed={packed}).state", atol=1e-3, rtol=1e-3, max_rel_l2=1e-3
    )
    for name, g2, g1 in zip(("dq", "dk", "dv", "dbeta", "ddecay", "ds0"), grads2, grads1, strict=True):
        _assert_array_parity(g2, g1, label=f"kda_chunk(packed={packed}).{name}", atol=5e-3, rtol=5e-3, max_rel_l2=5e-3)

    print(f"[SP parity] kda_chunk(packed={packed}) sp=1: {ms_sp1:.3f} ms/step | sp=2: {ms_sp2:.3f} ms/step")


@pytest.mark.parametrize(
    "op_name",
    ["dual_stream_attention", "flash_attn2", "blocksparse", "ring", "gated_delta_rule"],
)
def test_2d_tp2_sp2_ops_parity_and_timing(op_name: str):
    """Verify 2-D ``(tp=2, sp=2)`` vs ``(tp=1, sp=1)`` forward + backward parity across sequence ops.

    Uses Qwen3.5-like GQA/grouped-GDR head ratios:
    - Attention ops: ``12 Q / 2 KV`` (``6 Q / 1 KV`` local per TP rank, exercising Ulysses ``all_gather`` KV mode).
    - GDR: ``4 QK / 12 V`` (``2 QK / 6 V`` local per TP rank, exercising single-pass Ulysses ``all_to_all``).
    """
    _require_four_tpus()
    mesh_1d, _, mesh_2d = _make_tp_sp_meshes()

    rng = np.random.default_rng(
        707 + ("dual_stream_attention", "flash_attn2", "blocksparse", "ring", "gated_delta_rule").index(op_name)
    )
    bsz, seq_len, head_dim = 1, 512, 128
    seg_np = _packed_segments(bsz, seq_len)

    if op_name == "gated_delta_rule":
        num_qk_heads, num_v_heads = 4, 12
        q_np = (rng.standard_normal((bsz, seq_len, num_qk_heads, head_dim)) * 0.2).astype(np.float32)
        k_np = (rng.standard_normal((bsz, seq_len, num_qk_heads, head_dim)) * 0.2).astype(np.float32)
        v_np = (rng.standard_normal((bsz, seq_len, num_v_heads, head_dim)) * 0.2).astype(np.float32)
        beta_np = (1.0 / (1.0 + np.exp(-rng.standard_normal((bsz, seq_len, num_v_heads))))).astype(np.float32)
        decay_np = (-0.2 - np.abs(rng.standard_normal((bsz, seq_len, num_v_heads))) * 0.3).astype(np.float32)
        dout_np = (rng.standard_normal((bsz, seq_len, num_v_heads, head_dim)) * 0.1).astype(np.float32)

        def _run_gdr(mesh: Mesh, is_2d: bool):
            op = OperationRegistry.create("gated_delta_rule", _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
            s4 = PartitionSpec(None, "sp", "tp", None) if is_2d else PartitionSpec()
            s3 = PartitionSpec(None, "sp", "tp") if is_2d else PartitionSpec()
            s2 = PartitionSpec(None, "sp") if is_2d else PartitionSpec()
            q = _place_for_mesh(q_np, mesh, s4).astype(jnp.bfloat16)
            k = _place_for_mesh(k_np, mesh, s4).astype(jnp.bfloat16)
            v = _place_for_mesh(v_np, mesh, s4).astype(jnp.bfloat16)
            beta = _place_for_mesh(beta_np, mesh, s3).astype(jnp.bfloat16)
            decay = _place_for_mesh(decay_np, mesh, s3).astype(jnp.bfloat16)
            seg = _place_for_mesh(seg_np, mesh, s2)
            dout = _place_for_mesh(dout_np, mesh, s4).astype(jnp.bfloat16)

            @jax.jit
            def step(q_in, k_in, v_in, b_in, d_in, seg_in, dout_in):
                def loss_fn(q_, k_, v_, b_, d_):
                    res = op(query=q_, key=k_, value=v_, beta=b_, decay=d_, use_qk_l2norm=True, seg_ids=seg_in)
                    loss = jnp.sum(res.attention_outputs.astype(jnp.float32) * dout_in.astype(jnp.float32)) + (
                        0.01 * jnp.sum(res.recurrent_state.astype(jnp.float32))
                    )
                    return loss, (res.attention_outputs, res.recurrent_state)

                (_, (out, state)), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True)(
                    q_in, k_in, v_in, b_in, d_in
                )
                return out, state, grads

            with mesh:
                return _measure_steady_state_ms(step, (q, k, v, beta, decay, seg, dout))

        (out1, state1, grads1), ms_1d = _run_gdr(mesh_1d, is_2d=False)
        (out2, state2, grads2), ms_2d = _run_gdr(mesh_2d, is_2d=True)
        _assert_sequence_sharded(out2, seq_axis_index=1, axis_name="sp")
        _assert_sequence_sharded(out2, seq_axis_index=2, axis_name="tp")
        _assert_array_parity(out2, out1, label="2d_gdr.out", atol=2.5e-2, rtol=2.5e-2, max_rel_l2=1.5e-2)
        _assert_array_parity(state2, state1, label="2d_gdr.state", atol=2.5e-2, rtol=2.5e-2, max_rel_l2=1.5e-2)
        for name, g2, g1 in zip(("dq", "dk", "dv", "dbeta", "ddecay"), grads2, grads1, strict=True):
            _assert_array_parity(g2, g1, label=f"2d_gdr.{name}", atol=5e-2, rtol=5e-2, max_rel_l2=2e-2)
        print(f"[2D TP=2,SP=2 parity] gated_delta_rule 1d: {ms_1d:.3f} ms/step | 2d: {ms_2d:.3f} ms/step")
        return

    num_q_heads, num_kv_heads = 12, 2
    q_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.2).astype(np.float32)
    k_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    kl_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    vl_np = (rng.standard_normal((bsz, seq_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    dout_np = (rng.standard_normal((bsz, seq_len, num_q_heads, head_dim)) * 0.1).astype(np.float32)

    def _run_attn(mesh: Mesh, is_2d: bool):
        op = OperationRegistry.create(op_name, _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
        s4 = PartitionSpec(None, "sp", "tp", None) if is_2d else PartitionSpec()
        s2 = PartitionSpec(None, "sp") if is_2d else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, s4).astype(jnp.bfloat16)
        k = _place_for_mesh(k_np, mesh, s4).astype(jnp.bfloat16)
        v = _place_for_mesh(v_np, mesh, s4).astype(jnp.bfloat16)
        kl = _place_for_mesh(kl_np, mesh, s4).astype(jnp.bfloat16)
        vl = _place_for_mesh(vl_np, mesh, s4).astype(jnp.bfloat16)
        seg = _place_for_mesh(seg_np, mesh, s2)
        dout = _place_for_mesh(dout_np, mesh, s4).astype(jnp.bfloat16)

        if op_name == "dual_stream_attention":

            @jax.jit
            def step(q_in, kg_in, vg_in, kl_in, vl_in, seg_in, dout_in):
                def loss_fn(q_, kg_, vg_, kl_, vl_):
                    mi = MaskInfo.from_segments(q_segment_ids=seg_in, kv_segment_ids=seg_in)
                    out = op(
                        query=q_,
                        k_global=kg_,
                        v_global=vg_,
                        k_local=kl_,
                        v_local=vl_,
                        global_mask_info=mi,
                        local_mask_info=mi,
                        softmax_scale=head_dim**-0.5,
                        sliding_window=128,
                        overlap=True,
                    ).attention_outputs
                    return jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32)), out

                (_, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True)(
                    q_in, kg_in, vg_in, kl_in, vl_in
                )
                return out, grads

            with mesh:
                return _measure_steady_state_ms(step, (q, k, v, kl, vl, seg, dout))

        @jax.jit
        def step(q_in, k_in, v_in, seg_in, dout_in):
            def loss_fn(q_, k_, v_):
                mi = MaskInfo.from_segments(q_segment_ids=seg_in, kv_segment_ids=seg_in)
                out = op(
                    query=q_,
                    key=k_,
                    value=v_,
                    mask_info=mi,
                    causal=True,
                    softmax_scale=head_dim**-0.5,
                ).attention_outputs
                return jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32)), out

            (_, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(q_in, k_in, v_in)
            return out, grads

        with mesh:
            return _measure_steady_state_ms(step, (q, k, v, seg, dout))

    (out1, grads1), ms_1d = _run_attn(mesh_1d, is_2d=False)
    (out2, grads2), ms_2d = _run_attn(mesh_2d, is_2d=True)

    _assert_sequence_sharded(out2, seq_axis_index=1, axis_name="sp")
    _assert_sequence_sharded(out2, seq_axis_index=2, axis_name="tp")
    _assert_array_parity(out2, out1, label=f"2d_{op_name}.out", atol=2e-2, rtol=2e-2, max_rel_l2=1.5e-2)
    grad_names = ("dq", "dkg", "dvg", "dkl", "dvl") if op_name == "dual_stream_attention" else ("dq", "dk", "dv")
    for name, g2, g1 in zip(grad_names, grads2, grads1, strict=True):
        _assert_array_parity(g2, g1, label=f"2d_{op_name}.{name}", atol=3e-2, rtol=3e-2, max_rel_l2=2e-2)
    print(f"[2D TP=2,SP=2 parity] {op_name} 1d: {ms_1d:.3f} ms/step | 2d: {ms_2d:.3f} ms/step")


def test_qwen3_5_looped_dual_stream_2d_tp2_sp2_parity_and_timing():
    """Verify 2-D ``(tp=2, sp=2)`` vs ``(tp=2, sp=1)`` on mini Qwen3.5 Looped Dual-Stream.

    Exercises grouped GDR (``4 QK / 12 V`` -> ``2 QK / 6 V`` local per TP rank) alongside GQA
    attention (``12 Q / 2 KV`` -> ``6 Q / 1 KV`` local per TP rank, Ulysses ``all_gather`` KV mode),
    causal ``conv1d``, ``LoopGate``, ``loop_iter_embeddings``, ``RMSNorm``, and fused ``MLP``.
    """
    _require_four_tpus()
    _, mesh_tp2_sp1, mesh_tp2_sp2 = _make_tp_sp_meshes()

    bsz, seq_len = 1, 256
    rng = np.random.default_rng(808)
    input_ids_np = rng.integers(1, 255, size=(bsz, seq_len), dtype=np.int32)
    seg_np = _packed_segments(bsz, seq_len)

    cfg_sp1 = _make_mini_qwen3_5_loop_config(
        mesh_tp2_sp1,
        linear_attention_separate_proj=True,
        num_attention_heads=12,
        num_key_value_heads=2,
        linear_num_key_heads=4,
        linear_num_value_heads=12,
    )
    cfg_sp2 = _make_mini_qwen3_5_loop_config(
        mesh_tp2_sp2,
        linear_attention_separate_proj=True,
        num_attention_heads=12,
        num_key_value_heads=2,
        linear_num_key_heads=4,
        linear_num_value_heads=12,
    )

    with mesh_tp2_sp1:
        model_sp1 = ed.Qwen3_5ForCausalLM(cfg_sp1, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=spx.Rngs(11))
        graphdef_sp1, params_sp1, rest_sp1 = model_sp1.split_module()

    with mesh_tp2_sp2:
        model_sp2 = ed.Qwen3_5ForCausalLM(cfg_sp2, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=spx.Rngs(11))
        graphdef_sp2, params_sp2_init, rest_sp2 = model_sp2.split_module()

    # Both meshes share tp=2 so every fused/split parameter layout matches bit-for-bit;
    # transfer exact host weights while preserving each leaf's target TP NamedSharding on mesh_tp2_sp2.
    def _copy_preserving_sharding(src_leaf, dst_leaf):
        if not hasattr(src_leaf, "shape"):
            return dst_leaf
        raw_sharding = getattr(dst_leaf, "sharding", None)
        target_sharding = (
            raw_sharding
            if isinstance(raw_sharding, NamedSharding) and raw_sharding.mesh == mesh_tp2_sp2
            else NamedSharding(mesh_tp2_sp2, PartitionSpec())
        )
        return jax.device_put(np.asarray(src_leaf), target_sharding)

    params_sp2 = jax.tree.map(_copy_preserving_sharding, params_sp1, params_sp2_init)

    def _run_model(mesh: Mesh, model, graphdef, params, rest, is_sp: bool):
        spec_2d = PartitionSpec(None, "sp") if is_sp else PartitionSpec()
        ids = _place_for_mesh(input_ids_np, mesh, spec_2d)
        seg = _place_for_mesh(seg_np, mesh, spec_2d)

        @jax.jit
        def step(p_in, ids_in, seg_in):
            def loss_fn(p_):
                m = model.merge_module(graphdef, p_, rest)
                mi = MaskInfo.from_segments(q_segment_ids=seg_in, kv_segment_ids=seg_in)
                logits = m(input_ids=ids_in, mask_info=mi).logits
                valid = (seg_in >= 0).astype(jnp.float32)
                loss = jnp.sum((logits.astype(jnp.float32) ** 2) * valid[..., None]) / jnp.maximum(
                    jnp.sum(valid) * logits.shape[-1], 1.0
                )
                return loss, logits

            (loss, logits), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_in)
            return loss, logits, grads

        with mesh:
            return _measure_steady_state_ms(step, (params, ids, seg))

    (loss1, logits1, grads1), ms_sp1 = _run_model(
        mesh_tp2_sp1, model_sp1, graphdef_sp1, params_sp1, rest_sp1, is_sp=False
    )
    (loss2, logits2, grads2), ms_sp2 = _run_model(
        mesh_tp2_sp2, model_sp2, graphdef_sp2, params_sp2, rest_sp2, is_sp=True
    )

    _assert_sequence_sharded(logits2, seq_axis_index=1, axis_name="sp")
    _assert_array_parity(loss2, loss1, label="qwen3_5_2d.loss", atol=1e-2, rtol=1e-2)
    _assert_array_parity(logits2, logits1, label="qwen3_5_2d.logits", atol=1.5e-1, rtol=1e-1, max_rel_l2=6e-2)
    _assert_grad_tree_parity(
        grads2,
        grads1,
        label="qwen3_5_2d",
        required_suffixes=(
            "conv1d.weight",
            "loop_gates.0.proj.weight",
            "loop_gates.1.proj.bias",
            "loop_iter_embeddings",
        ),
    )

    print(
        f"[2D TP=2,SP=2 parity] qwen3_5_looped_dual_stream(4QK/12V, 12Q/2KV) "
        f"tp2_sp1: {ms_sp1:.3f} ms/step | tp2_sp2: {ms_sp2:.3f} ms/step"
    )


@pytest.mark.parametrize("mesh_kind", ["sp2", "tp2_sp2"])
@pytest.mark.parametrize(
    "op_name",
    ["dual_stream_attention", "flash_attn2", "blocksparse", "ring", "gated_delta_rule"],
)
def test_decode_t1_with_sp_regression(mesh_kind: str, op_name: str):
    """Regression test: ``T=1`` decode under ``sp=2`` and ``(tp=2, sp=2)`` never crashes and matches ``sp=1``."""
    if mesh_kind == "tp2_sp2":
        _require_four_tpus()
        mesh_ref, _, mesh_dist = _make_tp_sp_meshes()
        tp_active = True
    else:
        _require_two_tpus()
        mesh_ref, mesh_dist = _make_sp_meshes()
        tp_active = False

    op_idx = ("dual_stream_attention", "flash_attn2", "blocksparse", "ring", "gated_delta_rule").index(op_name)
    rng = np.random.default_rng(909 + op_idx + (10 if tp_active else 0))
    bsz, kv_len, head_dim = 1, 128, 128

    if op_name == "gated_delta_rule":
        num_qk_heads, num_v_heads = 4, 12
        q_np = (rng.standard_normal((bsz, 1, num_qk_heads, head_dim)) * 0.2).astype(np.float32)
        k_np = (rng.standard_normal((bsz, 1, num_qk_heads, head_dim)) * 0.2).astype(np.float32)
        v_np = (rng.standard_normal((bsz, 1, num_v_heads, head_dim)) * 0.2).astype(np.float32)
        beta_np = (1.0 / (1.0 + np.exp(-rng.standard_normal((bsz, 1, num_v_heads))))).astype(np.float32)
        decay_np = (-0.2 - np.abs(rng.standard_normal((bsz, 1, num_v_heads))) * 0.3).astype(np.float32)
        state_np = (rng.standard_normal((bsz, num_v_heads, head_dim, head_dim)) * 0.1).astype(np.float32)

        def _run_gdr_decode(mesh: Mesh, shard_tp: bool):
            op = OperationRegistry.create("gated_delta_rule", _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
            s4 = PartitionSpec(None, None, "tp", None) if shard_tp else PartitionSpec()
            s3 = PartitionSpec(None, None, "tp") if shard_tp else PartitionSpec()
            ss = PartitionSpec(None, "tp", None, None) if shard_tp else PartitionSpec()
            q = _place_for_mesh(q_np, mesh, s4).astype(jnp.bfloat16)
            k = _place_for_mesh(k_np, mesh, s4).astype(jnp.bfloat16)
            v = _place_for_mesh(v_np, mesh, s4).astype(jnp.bfloat16)
            beta = _place_for_mesh(beta_np, mesh, s3).astype(jnp.bfloat16)
            decay = _place_for_mesh(decay_np, mesh, s3).astype(jnp.bfloat16)
            state = _place_for_mesh(state_np, mesh, ss)

            @jax.jit
            def step(q_in, k_in, v_in, b_in, d_in, st_in):
                res = op(
                    query=q_in,
                    key=k_in,
                    value=v_in,
                    beta=b_in,
                    decay=d_in,
                    recurrent_state=st_in,
                    use_qk_l2norm=True,
                )
                return res.attention_outputs, res.recurrent_state

            with mesh:
                out, new_state = step(q, k, v, beta, decay, state)
                jax.block_until_ready((out, new_state))
                return out, new_state

        out_ref, state_ref = _run_gdr_decode(mesh_ref, shard_tp=False)
        out_dist, state_dist = _run_gdr_decode(mesh_dist, shard_tp=tp_active)
        _assert_array_parity(out_dist, out_ref, label=f"decode_t1({mesh_kind}, gdr).out", atol=2e-2, rtol=2e-2)
        _assert_array_parity(state_dist, state_ref, label=f"decode_t1({mesh_kind}, gdr).state", atol=2e-2, rtol=2e-2)
        return

    num_q_heads, num_kv_heads = 8, 2
    q_np = (rng.standard_normal((bsz, 1, num_q_heads, head_dim)) * 0.2).astype(np.float32)
    k_np = (rng.standard_normal((bsz, kv_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((bsz, kv_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    kl_np = (rng.standard_normal((bsz, kv_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    vl_np = (rng.standard_normal((bsz, kv_len, num_kv_heads, head_dim)) * 0.2).astype(np.float32)
    q_seg_np = np.zeros((bsz, 1), dtype=np.int32)
    kv_seg_np = np.zeros((bsz, kv_len), dtype=np.int32)
    cache_end_np = np.array([64], dtype=np.int32)

    def _run_attn_decode(mesh: Mesh, shard_tp: bool):
        op = OperationRegistry.create(op_name, _make_op_metadata(mesh, runtime_dtype=jnp.bfloat16))
        s4 = PartitionSpec(None, None, "tp", None) if shard_tp else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, s4).astype(jnp.bfloat16)
        k = _place_for_mesh(k_np, mesh, s4).astype(jnp.bfloat16)
        v = _place_for_mesh(v_np, mesh, s4).astype(jnp.bfloat16)
        kl = _place_for_mesh(kl_np, mesh, s4).astype(jnp.bfloat16)
        vl = _place_for_mesh(vl_np, mesh, s4).astype(jnp.bfloat16)
        q_seg = _place_for_mesh(q_seg_np, mesh, PartitionSpec())
        kv_seg = _place_for_mesh(kv_seg_np, mesh, PartitionSpec())
        cache_end = _place_for_mesh(cache_end_np, mesh, PartitionSpec())

        if op_name == "dual_stream_attention":

            @jax.jit
            def step(q_in, kg_in, vg_in, kl_in, vl_in, end_in):
                return op(
                    query=q_in,
                    k_global=kg_in,
                    v_global=vg_in,
                    k_local=kl_in,
                    v_local=vl_in,
                    cache_end_pos=end_in,
                    softmax_scale=head_dim**-0.5,
                    sliding_window=32,
                    overlap=True,
                ).attention_outputs

            with mesh:
                out = step(q, k, v, kl, vl, cache_end)
                jax.block_until_ready(out)
                return out

        @jax.jit
        def step(q_in, k_in, v_in, qs_in, kvs_in):
            mi = MaskInfo.from_segments(q_segment_ids=qs_in, kv_segment_ids=kvs_in)
            return op(
                query=q_in,
                key=k_in,
                value=v_in,
                mask_info=mi,
                causal=True,
                softmax_scale=head_dim**-0.5,
            ).attention_outputs

        with mesh:
            out = step(q, k, v, q_seg, kv_seg)
            jax.block_until_ready(out)
            return out

    out_ref = _run_attn_decode(mesh_ref, shard_tp=False)
    out_dist = _run_attn_decode(mesh_dist, shard_tp=tp_active)
    _assert_array_parity(out_dist, out_ref, label=f"decode_t1({mesh_kind}, {op_name}).out", atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("op_name", "use_dense_mask"),
    [
        ("blocksparse", False),
        ("flash_attn2", False),
        ("flash_attn2", True),
    ],
    ids=["blocksparse_xla_dict_sp4", "flash_xla_dict_sp4", "flash_dense_mask_sp4"],
)
def test_blocksparse_and_flash_xla_dict_cfg_fallback_under_sp4(op_name: str, use_dense_mask: bool):
    """Verify EasyDeL BlockSparse/Flash fall back cleanly (no silent corruption or ValueError) under Hq=6, SP=4."""
    _require_four_tpus()
    devs = np.asarray(jax.devices()[:4], dtype=object)
    mesh_sp1 = Mesh(devs[:1].reshape(1, 1, 1, 1, 1, 1), ("pp", "dp", "fsdp", "ep", "tp", "sp"))
    mesh_sp4 = Mesh(devs.reshape(1, 1, 1, 1, 1, 4), ("pp", "dp", "fsdp", "ep", "tp", "sp"))

    rng = np.random.default_rng(1301 + (1 if op_name == "flash_attn2" else 0) + (2 if use_dense_mask else 0))
    bsz, seq_len, hq, hkv, head_dim = 1, 512, 6, 1, 256
    q_np = (rng.standard_normal((bsz, seq_len, hq, head_dim)) * 0.2).astype(np.float32)
    k_np = (rng.standard_normal((bsz, seq_len, hkv, head_dim)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((bsz, seq_len, hkv, head_dim)) * 0.2).astype(np.float32)
    dout_np = (rng.standard_normal((bsz, seq_len, hq, head_dim)) * 0.1).astype(np.float32)
    dense_mask_np = np.tril(np.ones((bsz, 1, seq_len, seq_len), dtype=bool)) if use_dense_mask else None

    def _run(mesh: Mesh, sp_size: int):
        op_cfgs = None if use_dense_mask else {op_name: {"platform": "xla"}}
        cfg = EasyDeLBaseConfig(sharding_axis_dims=(1, 1, 1, 1, 1, sp_size), operation_configs=op_cfgs)
        cfg.set_model_mesh(mesh)
        meta = OperationMetadata(
            base_config=cfg,
            runtime_dtype=jnp.bfloat16,
            runtime_softmax_dtype=jnp.float32,
            sequence_axis_name="sp",
        )
        op = OperationRegistry.create(op_name, meta)
        s4 = PartitionSpec(None, "sp", None, None) if sp_size > 1 else PartitionSpec()
        q = _place_for_mesh(q_np, mesh, s4).astype(jnp.bfloat16)
        k = _place_for_mesh(k_np, mesh, s4).astype(jnp.bfloat16)
        v = _place_for_mesh(v_np, mesh, s4).astype(jnp.bfloat16)
        dout = _place_for_mesh(dout_np, mesh, s4).astype(jnp.bfloat16)
        mask_arr = None if dense_mask_np is None else _place_for_mesh(dense_mask_np, mesh, PartitionSpec())

        @jax.jit
        def step(q_in, k_in, v_in, dout_in, m_in):
            def loss_fn(q_, k_, v_):
                mi = None if m_in is None else MaskInfo.from_attention_mask(m_in)
                out = op(
                    query=q_,
                    key=k_,
                    value=v_,
                    mask_info=mi,
                    causal=not use_dense_mask,
                    softmax_scale=head_dim**-0.5,
                ).attention_outputs
                return jnp.sum(out.astype(jnp.float32) * dout_in.astype(jnp.float32)), out

            (_, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(q_in, k_in, v_in)
            return out, grads

        with jax.set_mesh(mesh):
            out, grads = step(q, k, v, dout, mask_arr)
            jax.block_until_ready((out, grads))
            return out, grads

    out_ref, grads_ref = _run(mesh_sp1, 1)
    out_sp4, grads_sp4 = _run(mesh_sp4, 4)
    _assert_array_parity(out_sp4, out_ref, label=f"{op_name}(dense={use_dense_mask}).out", atol=3e-2, rtol=3e-2)
    for name, g4, g1 in zip(("dq", "dk", "dv"), grads_sp4, grads_ref, strict=True):
        _assert_array_parity(g4, g1, label=f"{op_name}(dense={use_dense_mask}).{name}", atol=6e-2, rtol=6e-2)
