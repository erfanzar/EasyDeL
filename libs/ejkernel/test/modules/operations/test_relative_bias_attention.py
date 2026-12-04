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

"""Public module operation tests for RelativeBiasAttention (Ulysses SP) and FLCE fp32 preservation."""

from __future__ import annotations

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules import RelativeBiasAttention, RelativeBiasAttentionConfig, relative_bias_attention
from ejkernel.modules.operations.fused_cross_entropy import fused_cross_entropy
from ejkernel.modules.operations.relative_bias_attention import plan_sliding_window_halo
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as Ps


def _collect_jaxpr_primitives(jaxpr) -> list[str]:
    names: list[str] = []

    def _walk(jp):
        for eq in jp.eqns:
            names.append(eq.primitive.name)
            for sub in jax.extend.core.jaxprs_in_params(eq.params):
                _walk(sub)

    _walk(jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr)
    return names


@pytest.mark.cpu_ok
def test_relative_bias_attention_registry_and_shard_map_contract():
    """Registry signatures, XLA/TPU Pallas bindings, and shard_map support are properly registered."""
    assert kernel_registry.validate_signatures("relative_bias_attention")
    assert kernel_registry.get("relative_bias_attention", platform=Platform.XLA, backend=Backend.ANY) is not None
    assert kernel_registry.get("relative_bias_attention", platform=Platform.PALLAS, backend=Backend.TPU) is not None
    assert "create_shard_map_wrapper" in RelativeBiasAttention.__dict__


@pytest.mark.cpu_ok
def test_sliding_window_halo_plan_unit_cases():
    """Sliding-window halo planner computes exact send/pad sizes and cleanly rejects ineligible cases."""
    # Aligned causal window within max_over_send=16 sends aligned 1024 with zero padding.
    p = plan_sliding_window_halo(32768, 1024, sp_size=4, axis_name="sp", causal=True, left_align=128)
    assert p is not None
    assert (p.left_halo, p.left_send, p.left_pad, p.right_halo, p.right_send, p.right_pad) == (1024, 1024, 0, 0, 0, 0)

    # Misaligned causal window beyond max_over_send sends exact w_left and pads to 128 alignment.
    p_pad = plan_sliding_window_halo(512, 100, sp_size=4, axis_name="sp", causal=True, left_align=128)
    assert p_pad is not None
    assert (p_pad.left_halo, p_pad.left_send, p_pad.left_pad, p_pad.right_halo) == (128, 99, 29, 0)

    # Self-only window (w=1 -> w_left=0) requires zero halo exchange.
    p_zero = plan_sliding_window_halo(128, 1, sp_size=2, axis_name="sp", causal=True, left_align=128)
    assert p_zero is not None
    assert (p_zero.left_halo, p_zero.left_send, p_zero.left_pad, p_zero.right_halo) == (0, 0, 0, 0)

    # Bidirectional non-causal window exchanges both left and right halos.
    p_bi = plan_sliding_window_halo(128, (32, 16), sp_size=2, axis_name="sp", causal=False, left_align=1)
    assert p_bi is not None
    assert (p_bi.left_halo, p_bi.left_send, p_bi.left_pad, p_bi.right_halo, p_bi.right_send) == (32, 32, 0, 16, 16)

    # Ineligible cases return None (triggering Ulysses fallback).
    assert plan_sliding_window_halo(128, None, sp_size=2, axis_name="sp", causal=True) is None
    assert plan_sliding_window_halo(128, 128, sp_size=1, axis_name="sp", causal=True) is None
    assert plan_sliding_window_halo(128, 200, sp_size=2, axis_name="sp", causal=True) is None
    assert plan_sliding_window_halo(128, (32, 129), sp_size=2, axis_name="sp", causal=False) is None


@pytest.mark.parametrize("sliding_window", [128, None])
def test_module_relative_bias_attention_auto_vs_xla(sliding_window):
    """Public ejkernel.modules.relative_bias_attention matches explicit XLA platform."""
    rng = np.random.default_rng(71 if sliding_window is None else 72)
    bsz, seq_len, hq, hkv, dim, d_rel, rel_extent = 2, 256, 8, 2, 128, 16, 128
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.bfloat16)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.2, jnp.bfloat16)
    seg = np.zeros((bsz, seq_len), dtype=np.int32)
    seg[0, 128:] = 1
    seg[1, 192:] = -1
    seg_j = jnp.asarray(seg)

    cfg = RelativeBiasAttentionConfig(q_chunk_size=128, kv_chunk_size=128)
    out_auto = relative_bias_attention(
        q, k, v, rs, rp, sinks, seg_j, seg_j, causal=True, sliding_window=sliding_window, cfg=cfg
    )
    out_xla = relative_bias_attention(
        q, k, v, rs, rp, sinks, seg_j, seg_j, causal=True, sliding_window=sliding_window, cfg=cfg, platform="xla"
    )
    assert out_auto.shape == q.shape
    assert np.isfinite(np.asarray(out_auto)).all()
    np.testing.assert_allclose(
        np.asarray(out_auto, dtype=np.float32),
        np.asarray(out_xla, dtype=np.float32),
        rtol=2e-2,
        atol=1.5e-2,
    )


@pytest.mark.parametrize("sliding_window", [128, None])
def test_module_relative_bias_attention_tp_ulysses_sp_fwd_bwd_parity(sliding_window):
    """Ulysses all_to_all sequence parallelism + TP matches unsharded forward and all 6 gradients."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("Ulysses SP parity test requires >= 2 devices")
    if len(devices) >= 4:
        tp, sp = 2, 2
        mesh = Mesh(np.array(devices[:4]).reshape(tp, sp), ("tp", "sp"))
    else:
        tp, sp = 1, 2
        mesh = Mesh(np.array(devices[:2]).reshape(tp, sp), ("tp", "sp"))

    rng = np.random.default_rng(81 if sliding_window is None else 82)
    bsz, seq_len, hq, hkv, dim, d_rel, rel_extent = 2, 256, 8, 2, 128, 16, 128
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.bfloat16)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.2, jnp.bfloat16)
    seg = np.zeros((bsz, seq_len), dtype=np.int32)
    seg[0, 128:] = 1
    seg[1, 192:] = -1
    seg_j = jnp.asarray(seg)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", "tp" if tp > 1 else None, None)
    kv_spec = Ps(None, "sp", "tp" if tp > 1 else None, None)
    rs_spec = Ps(None, "sp", "tp" if tp > 1 else None, None)
    rp_spec = Ps(None, None)
    sk_spec = Ps(None, "sp", "tp" if tp > 1 else None)
    seg_spec = Ps(None, "sp")
    in_specs = (q_spec, kv_spec, kv_spec, rs_spec, rp_spec, sk_spec, seg_spec, seg_spec)

    q_s = jax.device_put(q, NamedSharding(mesh, q_spec))
    k_s = jax.device_put(k, NamedSharding(mesh, kv_spec))
    v_s = jax.device_put(v, NamedSharding(mesh, kv_spec))
    rs_s = jax.device_put(rs, NamedSharding(mesh, rs_spec))
    rp_s = jax.device_put(rp, NamedSharding(mesh, rp_spec))
    sk_s = jax.device_put(sinks, NamedSharding(mesh, sk_spec))
    seg_s = jax.device_put(seg_j, NamedSharding(mesh, seg_spec))

    def _run_sharded(q_, k_, v_, rs_, rp_, sk_):
        return relative_bias_attention(
            q_,
            k_,
            v_,
            rs_,
            rp_,
            sk_,
            seg_s,
            seg_s,
            causal=True,
            sliding_window=sliding_window,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=q_spec,
            sequence_axis_name="sp",
        )

    def _run_ref(q_, k_, v_, rs_, rp_, sk_):
        return relative_bias_attention(
            q_,
            k_,
            v_,
            rs_,
            rp_,
            sk_,
            seg_j,
            seg_j,
            causal=True,
            sliding_window=sliding_window,
            platform="xla",
        )

    out_sp = jax.jit(_run_sharded)(q_s, k_s, v_s, rs_s, rp_s, sk_s)
    out_ref = jax.jit(_run_ref)(q, k, v, rs, rp, sinks)
    np.testing.assert_allclose(
        np.asarray(out_sp, dtype=np.float32),
        np.asarray(out_ref, dtype=np.float32),
        rtol=2e-2,
        atol=1.5e-2,
    )

    grads_sp = jax.jit(
        jax.grad(
            lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
                _run_sharded(q_, k_, v_, rs_, rp_, sk_).astype(jnp.float32) * cotangent
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )
    )(q_s, k_s, v_s, rs_s, rp_s, sk_s)
    grads_ref = jax.jit(
        jax.grad(
            lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
                _run_ref(q_, k_, v_, rs_, rp_, sk_).astype(jnp.float32) * cotangent
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )
    )(q, k, v, rs, rp, sinks)

    for name, gs, gr in zip(
        ("dQ", "dK", "dV", "d_rel_states", "d_rel_proj", "d_sink"), grads_sp, grads_ref, strict=True
    ):
        np.testing.assert_allclose(
            np.asarray(gs, dtype=np.float32),
            np.asarray(gr, dtype=np.float32),
            rtol=3e-2,
            atol=3e-2,
            err_msg=f"Ulysses SP gradient mismatch on {name}",
        )


def test_flce_compute_dtype_none_preserves_fp32_softcapped_logits():
    """compute_dtype=None in fused_linear_cross_entropy preserves fp32 lm_head_fn logits without bf16 downcast."""
    rng = np.random.default_rng(91)
    hidden = jnp.asarray(rng.standard_normal((2, 64, 32)) * 0.5, jnp.bfloat16)
    weight = jnp.asarray(rng.standard_normal((32, 128)) * 0.5, jnp.bfloat16)
    targets = jnp.asarray(rng.integers(0, 128, size=(2, 64)), jnp.int32)

    def _fp32_softcap_head(h, w):
        logits = jnp.matmul(h.astype(jnp.float32), w.astype(jnp.float32))
        return 30.0 * jnp.tanh(logits / 30.0)

    def _flce_loss(h, w):
        return fused_cross_entropy(
            hidden=h,
            targets=targets,
            lm_head_fn=lambda x: _fp32_softcap_head(x, w),
            chunk_size=16,
            compute_dtype=None,
            reduction="mean",
        ).loss

    def _dense_fp32_loss(h, w):
        logits = _fp32_softcap_head(h, w)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
        return jnp.mean(nll)

    loss_flce, grads_flce = jax.value_and_grad(_flce_loss, argnums=(0, 1))(hidden, weight)
    loss_ref, grads_ref = jax.value_and_grad(_dense_fp32_loss, argnums=(0, 1))(hidden, weight)

    # Strict tolerance: a silent fp32 -> bf16 downcast introduces ~1e-2 error on softcapped logits.
    np.testing.assert_allclose(np.asarray(loss_flce), np.asarray(loss_ref), rtol=1e-5, atol=1e-5)
    for gf, gr in zip(grads_flce, grads_ref, strict=True):
        np.testing.assert_allclose(
            np.asarray(gf, dtype=np.float32),
            np.asarray(gr, dtype=np.float32),
            rtol=1e-3,
            atol=1e-3,
        )


@pytest.mark.parametrize("aux_kind", ["1d_shared_matching_hkv", "4d_non_seq_sharded_hkv"])
def test_module_relative_bias_attention_ulysses_sp_sink_edge_cases(aux_kind):
    """Ulysses SP keeps 1-D shared sinks (len == local_kv_heads) intact and splits non-seq-sharded 4-D KV sinks."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("Ulysses SP parity test requires >= 2 devices")
    sp = 2
    mesh = Mesh(np.array(devices[:sp]), ("sp",))

    rng = np.random.default_rng(105 if aux_kind == "1d_shared_matching_hkv" else 106)
    bsz, seq_len, hq, hkv, dim = 2, 128, 8, 2, 64
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)

    q_spec = Ps(None, "sp", None, None)
    kv_spec = Ps(None, "sp", None, None)
    if aux_kind == "1d_shared_matching_hkv":
        # 1-D shared sink vector whose length (2) happens to equal local_kv_heads (2) != local_q_heads (8).
        sinks = jnp.asarray(rng.standard_normal((hkv,)) * 0.3, jnp.float32)
        aux_spec = Ps(None)
    else:
        # 4-D non-seq-sharded KV-head sinks [B, 1, Hkv, 2].
        sinks = jnp.asarray(rng.standard_normal((bsz, 1, hkv, 2)) * 0.3, jnp.float32)
        aux_spec = Ps(None, None, None, None)

    q_s = jax.device_put(q, NamedSharding(mesh, q_spec))
    k_s = jax.device_put(k, NamedSharding(mesh, kv_spec))
    v_s = jax.device_put(v, NamedSharding(mesh, kv_spec))
    sk_s = jax.device_put(sinks, NamedSharding(mesh, aux_spec))

    out_sp = jax.jit(
        lambda q_, k_, v_, sk_: relative_bias_attention(
            q_,
            k_,
            v_,
            None,
            None,
            sk_,
            causal=True,
            mesh=mesh,
            in_specs=(q_spec, kv_spec, kv_spec, aux_spec),
            out_specs=q_spec,
            sequence_axis_name="sp",
            platform="xla",
        )
    )(q_s, k_s, v_s, sk_s)
    out_ref = jax.jit(
        lambda q_, k_, v_, sk_: relative_bias_attention(q_, k_, v_, None, None, sk_, causal=True, platform="xla")
    )(q, k, v, sinks)
    np.testing.assert_allclose(
        np.asarray(out_sp, dtype=np.float32),
        np.asarray(out_ref, dtype=np.float32),
        rtol=2e-2,
        atol=1.5e-2,
    )


@pytest.mark.parametrize(
    ("sliding_window", "use_segments"),
    [
        (128, True),
        (100, True),
        (128, False),
    ],
)
def test_module_relative_bias_attention_halo_sp_cross_rank_fwd_bwd_and_zero_all_to_all(
    sliding_window,
    use_segments,
):
    """Sliding-window halo SP matches unsharded fwd + all 6 grads across rank boundaries with zero all_to_all."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("Halo SP parity test requires >= 2 devices")
    sp = 4 if len(devices) >= 4 else 2
    mesh = Mesh(np.array(devices[:sp]), ("sp",))

    local_len = 128
    seq_len = sp * local_len
    bsz, hq, hkv, dim, d_rel, rel_extent = 2, 8, 2, 128, 16, 128
    rng = np.random.default_rng(201 + sliding_window + (10 if use_segments else 0))

    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.bfloat16)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.2, jnp.bfloat16)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", None, None)
    kv_spec = Ps(None, "sp", None, None)
    rs_spec = Ps(None, "sp", None, None)
    rp_spec = Ps(None, None)
    sk_spec = Ps(None, "sp", None)
    seg_spec = Ps(None, "sp")

    q_s = jax.device_put(q, NamedSharding(mesh, q_spec))
    k_s = jax.device_put(k, NamedSharding(mesh, kv_spec))
    v_s = jax.device_put(v, NamedSharding(mesh, kv_spec))
    rs_s = jax.device_put(rs, NamedSharding(mesh, rs_spec))
    rp_s = jax.device_put(rp, NamedSharding(mesh, rp_spec))
    sk_s = jax.device_put(sinks, NamedSharding(mesh, sk_spec))

    if use_segments:
        seg = np.zeros((bsz, seq_len), dtype=np.int32)
        # Batch 0 spans every rank boundary (tests cross-rank attention & reverse ppermute gradients).
        seg[0, :] = 0
        # Batch 1 exercises rank-0 padding, a boundary-aligned cut, a cross-rank document, and tail padding.
        seg[1, :16] = -1
        seg[1, 16:local_len] = 1
        seg[1, local_len : local_len + 64] = 2
        if sp >= 4:
            seg[1, local_len + 64 : 3 * local_len - 32] = 3
            seg[1, 3 * local_len - 32 : 3 * local_len + 48] = 4
            seg[1, 3 * local_len + 48 :] = -1
        else:
            seg[1, local_len + 64 : seq_len - 16] = 3
            seg[1, seq_len - 16 :] = -1
        seg_j = jnp.asarray(seg)
        seg_s = jax.device_put(seg_j, NamedSharding(mesh, seg_spec))
        in_specs = (q_spec, kv_spec, kv_spec, rs_spec, rp_spec, sk_spec, seg_spec, seg_spec)
    else:
        seg_j = None
        seg_s = None
        in_specs = (q_spec, kv_spec, kv_spec, rs_spec, rp_spec, sk_spec)

    def _run_sp(q_, k_, v_, rs_, rp_, sk_):
        return relative_bias_attention(
            q_,
            k_,
            v_,
            rs_,
            rp_,
            sk_,
            seg_s,
            seg_s,
            causal=True,
            sliding_window=sliding_window,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=q_spec,
            sequence_axis_name="sp",
        )

    def _run_ref(q_, k_, v_, rs_, rp_, sk_):
        return relative_bias_attention(
            q_,
            k_,
            v_,
            rs_,
            rp_,
            sk_,
            seg_j,
            seg_j,
            causal=True,
            sliding_window=sliding_window,
            platform="xla",
        )

    # Structural check: halo path emits ppermute and zero all_to_all collectives.
    prims = _collect_jaxpr_primitives(jax.make_jaxpr(_run_sp)(q_s, k_s, v_s, rs_s, rp_s, sk_s))
    assert "ppermute" in prims, f"Expected lax.ppermute in halo SP jaxpr, got primitives {sorted(set(prims))}"
    assert "all_to_all" not in prims, "Sliding-window halo SP must not emit Ulysses all_to_all"

    out_sp = jax.jit(_run_sp)(q_s, k_s, v_s, rs_s, rp_s, sk_s)
    out_ref = jax.jit(_run_ref)(q, k, v, rs, rp, sinks)
    np.testing.assert_allclose(
        np.asarray(out_sp, dtype=np.float32),
        np.asarray(out_ref, dtype=np.float32),
        rtol=2e-2,
        atol=1.5e-2,
    )

    grads_sp = jax.jit(
        jax.grad(
            lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
                _run_sp(q_, k_, v_, rs_, rp_, sk_).astype(jnp.float32) * cotangent
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )
    )(q_s, k_s, v_s, rs_s, rp_s, sk_s)
    grads_ref = jax.jit(
        jax.grad(
            lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
                _run_ref(q_, k_, v_, rs_, rp_, sk_).astype(jnp.float32) * cotangent
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )
    )(q, k, v, rs, rp, sinks)

    for name, gs, gr in zip(
        ("dQ", "dK", "dV", "d_rel_states", "d_rel_proj", "d_sink"), grads_sp, grads_ref, strict=True
    ):
        np.testing.assert_allclose(
            np.asarray(gs, dtype=np.float32),
            np.asarray(gr, dtype=np.float32),
            rtol=3e-2,
            atol=3e-2,
            err_msg=f"Halo SP gradient mismatch for {name} (w={sliding_window}, seg={use_segments})",
        )


@pytest.mark.parametrize("mode", ["non_divisible_heads", "near_plus_far_splash", "pure_far_splash"])
def test_module_relative_bias_attention_halo_sp_far_splash_and_non_divisible_heads(mode):
    """Halo SP supports non-Ulysses-divisible head counts and rectangular near+far / pure-far SplashAttention."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("Halo SP parity test requires >= 2 devices")
    sp = 4 if (mode == "non_divisible_heads" and len(devices) >= 4) else 2
    mesh = Mesh(np.array(devices[:sp]), ("sp",))

    rng = np.random.default_rng({"non_divisible_heads": 301, "near_plus_far_splash": 302, "pure_far_splash": 303}[mode])
    if mode == "non_divisible_heads":
        # Hq is deliberately NOT divisible by sp_size (pure Ulysses would fail).
        hq, hkv = (6, 2) if sp == 4 else (3, 1)
        local_len, sliding_window, rel_extent, with_rel = 128, 128, 128, True
    elif mode == "near_plus_far_splash":
        # w_total=256 > rel_extent=128 exercises BOTH near Pallas + far SplashAttention with q_offset=256.
        hq, hkv = 4, 2
        local_len, sliding_window, rel_extent, with_rel = 256, 256, 128, True
    else:
        # rel_states=None, rel_proj=None exercises pure far SplashAttention with q_offset=256.
        hq, hkv = 4, 2
        local_len, sliding_window, rel_extent, with_rel = 256, 256, 0, False

    bsz, seq_len, dim, d_rel = 1, sp * local_len, 128, 16
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.2, jnp.bfloat16)
    seg = np.zeros((bsz, seq_len), dtype=np.int32)
    seg[0, local_len // 2 : local_len + local_len // 2] = 1
    seg[0, local_len + local_len // 2 :] = 2
    seg_j = jnp.asarray(seg)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", None, None)
    kv_spec = Ps(None, "sp", None, None)
    sk_spec = Ps(None, "sp", None)
    seg_spec = Ps(None, "sp")

    q_s = jax.device_put(q, NamedSharding(mesh, q_spec))
    k_s = jax.device_put(k, NamedSharding(mesh, kv_spec))
    v_s = jax.device_put(v, NamedSharding(mesh, kv_spec))
    sk_s = jax.device_put(sinks, NamedSharding(mesh, sk_spec))
    seg_s = jax.device_put(seg_j, NamedSharding(mesh, seg_spec))

    if with_rel:
        rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.bfloat16)
        rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.bfloat16)
        rs_spec = Ps(None, "sp", None, None)
        rp_spec = Ps(None, None)
        rs_s = jax.device_put(rs, NamedSharding(mesh, rs_spec))
        rp_s = jax.device_put(rp, NamedSharding(mesh, rp_spec))
        in_specs = (q_spec, kv_spec, kv_spec, rs_spec, rp_spec, sk_spec, seg_spec, seg_spec)

        def _run_sp(q_, k_, v_, rs_, rp_, sk_):
            return relative_bias_attention(
                q_,
                k_,
                v_,
                rs_,
                rp_,
                sk_,
                seg_s,
                seg_s,
                causal=True,
                sliding_window=sliding_window,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
                sequence_axis_name="sp",
            )

        def _run_ref(q_, k_, v_, rs_, rp_, sk_):
            return relative_bias_attention(
                q_,
                k_,
                v_,
                rs_,
                rp_,
                sk_,
                seg_j,
                seg_j,
                causal=True,
                sliding_window=sliding_window,
                platform="xla",
            )

        prims = _collect_jaxpr_primitives(jax.make_jaxpr(_run_sp)(q_s, k_s, v_s, rs_s, rp_s, sk_s))
        assert "ppermute" in prims and "all_to_all" not in prims

        out_sp = jax.jit(_run_sp)(q_s, k_s, v_s, rs_s, rp_s, sk_s)
        out_ref = jax.jit(_run_ref)(q, k, v, rs, rp, sinks)
        np.testing.assert_allclose(
            np.asarray(out_sp, dtype=np.float32), np.asarray(out_ref, dtype=np.float32), rtol=2e-2, atol=1.5e-2
        )

        g_sp = jax.jit(
            jax.grad(
                lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
                    _run_sp(q_, k_, v_, rs_, rp_, sk_).astype(jnp.float32) * cotangent
                ),
                argnums=(0, 1, 2, 3, 4, 5),
            )
        )(q_s, k_s, v_s, rs_s, rp_s, sk_s)
        g_ref = jax.jit(
            jax.grad(
                lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
                    _run_ref(q_, k_, v_, rs_, rp_, sk_).astype(jnp.float32) * cotangent
                ),
                argnums=(0, 1, 2, 3, 4, 5),
            )
        )(q, k, v, rs, rp, sinks)
        for name, gs, gr in zip(("dQ", "dK", "dV", "d_rel_states", "d_rel_proj", "d_sink"), g_sp, g_ref, strict=True):
            np.testing.assert_allclose(
                np.asarray(gs, dtype=np.float32),
                np.asarray(gr, dtype=np.float32),
                rtol=3e-2,
                atol=3e-2,
                err_msg=f"{mode} gradient mismatch for {name}",
            )
    else:
        in_specs = (q_spec, kv_spec, kv_spec, sk_spec, seg_spec, seg_spec)

        def _run_sp_norel(q_, k_, v_, sk_):
            return relative_bias_attention(
                q_,
                k_,
                v_,
                None,
                None,
                sk_,
                seg_s,
                seg_s,
                causal=True,
                sliding_window=sliding_window,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=q_spec,
                sequence_axis_name="sp",
            )

        def _run_ref_norel(q_, k_, v_, sk_):
            return relative_bias_attention(
                q_,
                k_,
                v_,
                None,
                None,
                sk_,
                seg_j,
                seg_j,
                causal=True,
                sliding_window=sliding_window,
                platform="xla",
            )

        prims = _collect_jaxpr_primitives(jax.make_jaxpr(_run_sp_norel)(q_s, k_s, v_s, sk_s))
        assert "ppermute" in prims and "all_to_all" not in prims

        out_sp = jax.jit(_run_sp_norel)(q_s, k_s, v_s, sk_s)
        out_ref = jax.jit(_run_ref_norel)(q, k, v, sinks)
        np.testing.assert_allclose(
            np.asarray(out_sp, dtype=np.float32), np.asarray(out_ref, dtype=np.float32), rtol=2e-2, atol=1.5e-2
        )

        g_sp = jax.jit(
            jax.grad(
                lambda q_, k_, v_, sk_: jnp.sum(_run_sp_norel(q_, k_, v_, sk_).astype(jnp.float32) * cotangent),
                argnums=(0, 1, 2, 3),
            )
        )(q_s, k_s, v_s, sk_s)
        g_ref = jax.jit(
            jax.grad(
                lambda q_, k_, v_, sk_: jnp.sum(_run_ref_norel(q_, k_, v_, sk_).astype(jnp.float32) * cotangent),
                argnums=(0, 1, 2, 3),
            )
        )(q, k, v, sinks)
        for name, gs, gr in zip(("dQ", "dK", "dV", "d_sink"), g_sp, g_ref, strict=True):
            np.testing.assert_allclose(
                np.asarray(gs, dtype=np.float32),
                np.asarray(gr, dtype=np.float32),
                rtol=3e-2,
                atol=3e-2,
                err_msg=f"{mode} gradient mismatch for {name}",
            )


def test_module_relative_bias_attention_bidirectional_halo_and_ulysses_fallback():
    """Non-causal bidirectional sliding window uses left+right halo; wide windows fall back to Ulysses."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("SP parity test requires >= 2 devices")
    sp = 2
    mesh = Mesh(np.array(devices[:sp]), ("sp",))

    bsz, seq_len, hq, hkv, dim, d_rel, rel_extent = 2, 256, 4, 2, 64, 8, 64
    rng = np.random.default_rng(404)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.float32)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.float32)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.float32)
    seg = np.zeros((bsz, seq_len), dtype=np.int32)
    seg[1, 96:160] = 1
    seg[1, 160:] = 2
    seg_j = jnp.asarray(seg)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)

    q_spec = Ps(None, "sp", None, None)
    kv_spec = Ps(None, "sp", None, None)
    rs_spec = Ps(None, "sp", None, None)
    rp_spec = Ps(None, None)
    seg_spec = Ps(None, "sp")
    in_specs = (q_spec, kv_spec, kv_spec, rs_spec, rp_spec, seg_spec, seg_spec)

    q_s = jax.device_put(q, NamedSharding(mesh, q_spec))
    k_s = jax.device_put(k, NamedSharding(mesh, kv_spec))
    v_s = jax.device_put(v, NamedSharding(mesh, kv_spec))
    rs_s = jax.device_put(rs, NamedSharding(mesh, rs_spec))
    rp_s = jax.device_put(rp, NamedSharding(mesh, rp_spec))
    seg_s = jax.device_put(seg_j, NamedSharding(mesh, seg_spec))

    # 1) Bidirectional sliding window (left=48, right=32) <= local_len=128 -> halo SP (zero all_to_all).
    def _run_bi_sp(q_, k_, v_, rs_, rp_):
        return relative_bias_attention(
            q_,
            k_,
            v_,
            rs_,
            rp_,
            None,
            seg_s,
            seg_s,
            causal=False,
            sliding_window=(48, 32),
            mesh=mesh,
            in_specs=in_specs,
            out_specs=q_spec,
            sequence_axis_name="sp",
            platform="xla",
        )

    def _run_bi_ref(q_, k_, v_, rs_, rp_):
        return relative_bias_attention(
            q_, k_, v_, rs_, rp_, None, seg_j, seg_j, causal=False, sliding_window=(48, 32), platform="xla"
        )

    bi_prims = _collect_jaxpr_primitives(jax.make_jaxpr(_run_bi_sp)(q_s, k_s, v_s, rs_s, rp_s))
    assert "ppermute" in bi_prims and "all_to_all" not in bi_prims
    np.testing.assert_allclose(
        np.asarray(jax.jit(_run_bi_sp)(q_s, k_s, v_s, rs_s, rp_s)),
        np.asarray(jax.jit(_run_bi_ref)(q, k, v, rs, rp)),
        rtol=2e-4,
        atol=2e-4,
    )
    g_bi_sp = jax.jit(
        jax.grad(
            lambda q_, k_, v_, rs_, rp_: jnp.sum(_run_bi_sp(q_, k_, v_, rs_, rp_) * cotangent),
            argnums=(0, 1, 2, 3, 4),
        )
    )(q_s, k_s, v_s, rs_s, rp_s)
    g_bi_ref = jax.jit(
        jax.grad(
            lambda q_, k_, v_, rs_, rp_: jnp.sum(_run_bi_ref(q_, k_, v_, rs_, rp_) * cotangent),
            argnums=(0, 1, 2, 3, 4),
        )
    )(q, k, v, rs, rp)
    for gs, gr in zip(g_bi_sp, g_bi_ref, strict=True):
        np.testing.assert_allclose(np.asarray(gs), np.asarray(gr), rtol=5e-4, atol=5e-4)

    # 2) Wide causal sliding window (192 > local_len=128) -> clean Ulysses fallback (all_to_all).
    def _run_wide_sp(q_, k_, v_, rs_, rp_):
        return relative_bias_attention(
            q_,
            k_,
            v_,
            rs_,
            rp_,
            None,
            seg_s,
            seg_s,
            causal=True,
            sliding_window=192,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=q_spec,
            sequence_axis_name="sp",
            platform="xla",
        )

    def _run_wide_ref(q_, k_, v_, rs_, rp_):
        return relative_bias_attention(
            q_, k_, v_, rs_, rp_, None, seg_j, seg_j, causal=True, sliding_window=192, platform="xla"
        )

    wide_prims = _collect_jaxpr_primitives(jax.make_jaxpr(_run_wide_sp)(q_s, k_s, v_s, rs_s, rp_s))
    assert "all_to_all" in wide_prims
    np.testing.assert_allclose(
        np.asarray(jax.jit(_run_wide_sp)(q_s, k_s, v_s, rs_s, rp_s)),
        np.asarray(jax.jit(_run_wide_ref)(q, k, v, rs, rp)),
        rtol=2e-4,
        atol=2e-4,
    )
