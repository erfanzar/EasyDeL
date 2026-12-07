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

"""Public-module tests for packed_compressed_window_attention and attach_selected_entry_ste."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules import (
    PackedCompressedWindowAttention,
    PackedCompressedWindowAttentionConfig,
    attach_selected_entry_ste,
    compressed_window_attention,
    packed_compressed_window_attention,
)
from jax import numpy as jnp


def _dense_packed_reference(
    q: jnp.ndarray,
    kv: jnp.ndarray,
    sinks: jnp.ndarray,
    token_valid: jnp.ndarray,
    q_seg: jnp.ndarray,
    entry_topk: jnp.ndarray,
    selected_scores: jnp.ndarray | None,
    *,
    window: int,
    scale: float,
) -> jnp.ndarray:
    """Explicit dense JAX reference for packed compressed-window attention + STE."""
    b, h, s, d = q.shape
    num_entries = kv.shape[1] - s
    tok_kv = kv[:, :s]
    ent_kv = kv[:, s:]

    qi = jnp.arange(s)[:, None]
    ki = jnp.arange(s)[None, :]
    tok_ok = (
        ((ki <= qi) & (ki > qi - window))[None]
        & token_valid.astype(jnp.bool_)[:, None, :]
        & (q_seg[:, :, None] == q_seg[:, None, :])
        & (q_seg[:, :, None] >= 0)
        & (q_seg[:, None, :] >= 0)
    )
    tok_logits = jnp.einsum("bhsd,btd->bhst", q, tok_kv, precision=jax.lax.Precision.HIGHEST).astype(jnp.float32) * scale
    tok_safe = jnp.where(tok_ok[:, None, :, :], tok_logits, -1e9)

    k = entry_topk.shape[-1]
    pick_ok = (entry_topk >= 0) & (entry_topk < num_entries) & (q_seg[:, :, None] >= 0)
    safe_idx = jnp.where(pick_ok, jnp.clip(entry_topk, 0, max(num_entries - 1, 0)), 0)
    k_ent = jnp.take_along_axis(ent_kv, safe_idx.reshape(b, s * k)[:, :, None], axis=1).reshape(b, s, k, d)
    ent_logits = jnp.einsum("bhsd,bskd->bhsk", q, k_ent, precision=jax.lax.Precision.HIGHEST).astype(jnp.float32) * scale
    if selected_scores is not None:
        s32 = selected_scores.astype(jnp.float32)
        ent_logits = ent_logits + (s32 - jax.lax.stop_gradient(s32))[:, None, :, :]
    ent_safe = jnp.where(pick_ok[:, None, :, :], ent_logits, -1e9)

    sink_t = jnp.broadcast_to(sinks.astype(jnp.float32).reshape(1, h, 1, 1), (b, h, s, 1))
    max_l = jnp.maximum(
        jnp.maximum(jnp.max(tok_safe, axis=-1, keepdims=True), jnp.max(ent_safe, axis=-1, keepdims=True)), sink_t
    )
    p_tok = jnp.where(tok_ok[:, None, :, :], jnp.exp(jnp.where(tok_ok[:, None, :, :], tok_safe - max_l, -1e9)), 0.0)
    p_ent = jnp.where(pick_ok[:, None, :, :], jnp.exp(jnp.where(pick_ok[:, None, :, :], ent_safe - max_l, -1e9)), 0.0)
    denom = jnp.sum(p_tok, axis=-1, keepdims=True) + jnp.sum(p_ent, axis=-1, keepdims=True) + jnp.exp(sink_t - max_l)
    out_tok = jnp.einsum(
        "bhst,btd->bhsd", p_tok / denom, tok_kv.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
    )
    out_ent = jnp.einsum(
        "bhsk,bskd->bhsd", p_ent / denom, k_ent.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
    )
    return (out_tok + out_ent).astype(q.dtype)


@pytest.mark.cpu_ok
def test_packed_compressed_window_config_and_registry():
    cfg = PackedCompressedWindowAttentionConfig(window=64, block_q=32, platform="xla", backend="any")
    rt = PackedCompressedWindowAttentionConfig.from_json(cfg.to_json())
    assert rt.window == 64 and rt.block_q == 32 and rt.platform == "xla"
    assert PackedCompressedWindowAttention().op_id == "packed_compressed_window_attention"
    assert "create_shard_map_wrapper" in PackedCompressedWindowAttention.__dict__
    assert kernel_registry.validate_signatures("packed_compressed_window_attention")
    assert kernel_registry.validate_signatures("compressed_window_attention")
    assert (
        kernel_registry.get("packed_compressed_window_attention", platform=Platform.XLA, backend=Backend.ANY) is not None
    )


def test_packed_compressed_window_matches_dense_and_ste_gradients():
    rng = np.random.default_rng(55)
    b, h, s, ent, d, k, window = 2, 4, 20, 10, 16, 4, 6
    scale = float(d**-0.5)
    q = jnp.asarray(rng.standard_normal((b, h, s, d)), jnp.float32)
    kv = jnp.asarray(rng.standard_normal((b, s + ent, d)), jnp.float32)
    sinks = jnp.asarray(rng.standard_normal((h,)) * 0.2, jnp.float32)
    token_valid = jnp.ones((b, s), jnp.bool_)
    q_seg = jnp.asarray([[0] * 9 + [1] * 8 + [-1] * 3, [0] * 11 + [1] * 9], jnp.int32)
    # Unique indices per query with some -1 padding
    topk_np = np.zeros((b, s, k), dtype=np.int32)
    for bi in range(b):
        for si in range(s):
            picks = rng.choice(ent, size=k, replace=False)
            if si % 4 == 0:
                picks[-1] = -1
            topk_np[bi, si] = picks
    entry_topk = jnp.asarray(topk_np)
    sel_scores = jnp.asarray(rng.standard_normal((b, s, k)), jnp.float32)
    weights = jnp.asarray(rng.standard_normal((b, h, s, d)), jnp.float32)

    def _op_loss(qq, kk, ss, sc):
        out = packed_compressed_window_attention(
            qq,
            kk,
            ss,
            token_valid,
            q_segment_ids=q_seg,
            entry_topk=entry_topk,
            selected_scores=sc,
            softmax_scale=scale,
            window=window,
            block_q=7,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
        return jnp.sum(out * weights)

    def _ref_loss(qq, kk, ss, sc):
        out = _dense_packed_reference(qq, kk, ss, token_valid, q_seg, entry_topk, sc, window=window, scale=scale)
        return jnp.sum(out * weights)

    out_op = packed_compressed_window_attention(
        q,
        kv,
        sinks,
        token_valid,
        q_segment_ids=q_seg,
        entry_topk=entry_topk,
        selected_scores=sel_scores,
        softmax_scale=scale,
        window=window,
        block_q=7,
        precision=jax.lax.Precision.HIGHEST,
        platform="xla",
    )
    out_ref = _dense_packed_reference(
        q, kv, sinks, token_valid, q_seg, entry_topk, sel_scores, window=window, scale=scale
    )
    assert np.allclose(np.asarray(out_op), np.asarray(out_ref), atol=1e-4, rtol=1e-4)

    grads_op = jax.grad(_op_loss, argnums=(0, 1, 2, 3))(q, kv, sinks, sel_scores)
    grads_ref = jax.grad(_ref_loss, argnums=(0, 1, 2, 3))(q, kv, sinks, sel_scores)
    for go, gr in zip(grads_op, grads_ref, strict=True):
        assert jnp.isfinite(go).all()
        assert np.allclose(np.asarray(go), np.asarray(gr), atol=1e-4, rtol=1e-4)
    assert float(jnp.max(jnp.abs(grads_op[3]))) > 0.0


def test_attach_selected_entry_ste_and_compressed_window_wiring():
    rng = np.random.default_rng(77)
    b, h, s, ent, d, k, window = 1, 4, 16, 8, 16, 3, 5
    scale = float(d**-0.5)
    q = jnp.asarray(rng.standard_normal((b, h, s, d)), jnp.float32)
    kv = jnp.asarray(rng.standard_normal((b, s + ent, d)), jnp.float32)
    sinks = jnp.asarray(rng.standard_normal((h,)) * 0.2, jnp.float32)
    token_valid = jnp.ones((b, s), jnp.bool_)
    q_seg = jnp.zeros((b, s), jnp.int32)
    topk_np = np.stack([rng.choice(ent, size=k, replace=False) for _ in range(s)], axis=0)[None].astype(np.int32)
    entry_topk = jnp.asarray(topk_np)
    sel_scores = jnp.asarray(rng.standard_normal((b, s, k)), jnp.float32)
    weights = jnp.asarray(rng.standard_normal((b, h, s, d)), jnp.float32)

    base_out = compressed_window_attention(
        q,
        kv,
        jnp.zeros((b, s, 0), jnp.float32),
        sinks,
        softmax_scale=scale,
        window=window,
        token_kv_len=s,
        token_valid=token_valid,
        entry_topk=entry_topk,
        platform="xla",
    )
    ste_out = attach_selected_entry_ste(
        base_out,
        q,
        kv,
        sinks,
        token_valid,
        entry_topk,
        sel_scores,
        softmax_scale=scale,
        window=window,
        block_q=6,
    )
    assert np.allclose(np.asarray(ste_out), np.asarray(base_out), atol=0.0, rtol=0.0)

    def _wired_loss(sc):
        out = compressed_window_attention(
            q,
            kv,
            jnp.zeros((b, s, 0), jnp.float32),
            sinks,
            softmax_scale=scale,
            window=window,
            token_kv_len=s,
            token_valid=token_valid,
            entry_topk=entry_topk,
            selected_scores=sc,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
        return jnp.sum(out * weights)

    def _ref_loss(sc):
        out = _dense_packed_reference(q, kv, sinks, token_valid, q_seg, entry_topk, sc, window=window, scale=scale)
        return jnp.sum(out * weights)

    d_wired = jax.grad(_wired_loss)(sel_scores)
    d_ref = jax.grad(_ref_loss)(sel_scores)
    assert jnp.isfinite(d_wired).all()
    assert np.allclose(np.asarray(d_wired), np.asarray(d_ref), atol=1e-4, rtol=1e-4)


def test_packed_compressed_window_selected_scores_requires_entry_topk():
    """Passing selected_scores without entry_topk must raise ValueError instead of silently dropping STE grads."""
    b, h, s, ent, d, k = 1, 2, 8, 4, 8, 2
    q = jnp.zeros((b, h, s, d), jnp.float32)
    kv = jnp.zeros((b, s + ent, d), jnp.float32)
    sinks = jnp.zeros((h,), jnp.float32)
    token_valid = jnp.ones((b, s), jnp.bool_)
    sel_scores = jnp.zeros((b, s, k), jnp.float32)

    with pytest.raises(ValueError, match="selected_scores requires entry_topk"):
        packed_compressed_window_attention(
            q,
            kv,
            sinks,
            token_valid,
            entry_topk=None,
            selected_scores=sel_scores,
            window=4,
            platform="xla",
        )
