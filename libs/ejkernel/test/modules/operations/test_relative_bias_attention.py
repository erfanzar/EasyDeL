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
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules import RelativeBiasAttention, RelativeBiasAttentionConfig, relative_bias_attention
from ejkernel.modules.operations.fused_cross_entropy import fused_cross_entropy
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as Ps


@pytest.mark.cpu_ok
def test_relative_bias_attention_registry_and_shard_map_contract():
    """Registry signatures, XLA/TPU Pallas bindings, and shard_map support are properly registered."""
    assert kernel_registry.validate_signatures("relative_bias_attention")
    assert kernel_registry.get("relative_bias_attention", platform=Platform.XLA, backend=Backend.ANY) is not None
    assert kernel_registry.get("relative_bias_attention", platform=Platform.PALLAS, backend=Backend.TPU) is not None
    assert "create_shard_map_wrapper" in RelativeBiasAttention.__dict__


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
