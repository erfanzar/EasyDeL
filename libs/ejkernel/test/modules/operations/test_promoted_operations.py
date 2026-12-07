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

"""Public-module tests for promoted operations, fused_mlp registration, and module re-exports."""

from __future__ import annotations

import ejkernel.modules as modules
import ejkernel.modules.operations as ops
import jax
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.kernels._xla.moe_row_gather._xla_impl import pack_rows_paired
from jax import numpy as jnp


@pytest.mark.cpu_ok
def test_fused_mlp_dual_backend_registration():
    for algo in ("fused_mlp_bf16", "fused_mlp_w4a4"):
        pairs = {(spec.platform, spec.backend) for spec in kernel_registry.list_implementations(algo)}
        assert (Platform.PALLAS, Backend.TPU) in pairs, f"Missing Pallas TPU for {algo}: {pairs}"
        assert (Platform.XLA, Backend.ANY) in pairs, f"Missing XLA ANY for {algo}: {pairs}"
        assert kernel_registry.validate_signatures(algo)


@pytest.mark.cpu_ok
def test_modules_reexports_and_promoted_contracts():
    required = [
        "FusedCrossEntropy",
        "FusedKLDivergence",
        "FusedCakldTv",
        "FusedRenyiEntropy",
        "SinkhornKnopp",
        "TopK",
        "SparseSelectedAttention",
        "SparseSelectedAttentionConfig",
        "sparse_selected_attention",
        "KdaChunkLocal",
        "KdaChunkLocalConfig",
        "kda_chunk_local",
        "PagedPoolTopK",
        "PagedPoolTopKConfig",
        "paged_pool_topk",
        "MoeLocalFfn",
        "MoeLocalFfnConfig",
        "moe_local_ffn",
        "MoeRowGather",
        "MoeRowGatherSum",
        "MoeRowGatherQuantized",
        "MoeRowGatherSumPacked",
        "MoeRowGatherConfig",
        "moe_row_gather",
        "moe_row_gather_sum",
        "moe_row_gather_quantized",
        "moe_row_gather_sum_packed",
        "row_gather_unsupported_reason",
        "row_gather_sum_unsupported_reason",
        "quantized_row_gather_unsupported_reason",
        "packed_row_gather_sum_unsupported_reason",
        "CausalConv1D",
        "CausalConv1DConfig",
        "causal_conv1d",
        "AlibiBlockwiseAttention",
        "AlibiBlockwiseAttentionConfig",
        "alibi_blockwise_attention",
        "PackedCompressedWindowAttention",
        "PackedCompressedWindowAttentionConfig",
        "packed_compressed_window_attention",
        "attach_selected_entry_ste",
    ]
    for name in required:
        assert hasattr(ops, name), f"ejkernel.modules.operations missing {name}"
        assert hasattr(modules, name), f"ejkernel.modules missing {name}"
        assert name in ops.__all__
        assert name in modules.__all__

    for cls, cfg_cls in (
        (ops.SparseSelectedAttention, ops.SparseSelectedAttentionConfig),
        (ops.KdaChunkLocal, ops.KdaChunkLocalConfig),
        (ops.PagedPoolTopK, ops.PagedPoolTopKConfig),
        (ops.MoeLocalFfn, ops.MoeLocalFfnConfig),
        (ops.MoeRowGather, ops.MoeRowGatherConfig),
        (ops.MoeRowGatherSum, ops.MoeRowGatherConfig),
        (ops.MoeRowGatherQuantized, ops.MoeRowGatherConfig),
        (ops.MoeRowGatherSumPacked, ops.MoeRowGatherConfig),
    ):
        assert "create_shard_map_wrapper" in cls.__dict__
        cfg = cfg_cls(platform="xla", backend="any")
        assert cfg_cls.from_json(cfg.to_json()).platform == "xla"
        assert kernel_registry.validate_signatures(cls().op_id)


def test_sparse_selected_attention_public_wrapper_parity():
    rng = np.random.default_rng(1)
    b, s, h, hkv, dk, dv = 1, 24, 4, 2, 16, 12
    q = rng.standard_normal((b, s, h, dk)).astype(np.float32)
    k = rng.standard_normal((b, s, hkv, dk)).astype(np.float32)
    v = rng.standard_normal((b, s, hkv, dv)).astype(np.float32)
    qi = np.arange(s)[:, None]
    ki = np.arange(s)[None, :]
    mask = np.broadcast_to(((ki <= qi) & ((qi - ki) % 2 == 0))[None], (b, s, s))
    scale = float(dk**-0.5)

    got = np.asarray(
        ops.sparse_selected_attention(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(v),
            jnp.asarray(mask),
            softmax_scale=scale,
            causal=True,
            block_q=8,
            block_k=8,
            platform="xla",
        )
    )
    k_rep = np.repeat(k.astype(np.float64), h // hkv, axis=2)
    v_rep = np.repeat(v.astype(np.float64), h // hkv, axis=2)
    scores = np.einsum("bshd,bthd->bhst", q.astype(np.float64), k_rep) * scale
    scores = np.where(mask[:, None, :, :], scores, -np.inf)
    m = np.max(scores, axis=-1, keepdims=True)
    p = np.where(mask[:, None, :, :], np.exp(scores - m), 0.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    ref = np.einsum("bhst,bthd->bshd", p, v_rep)
    assert np.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_kda_chunk_local_public_wrapper_parity():
    rng = np.random.default_rng(2)
    shape = (1, 2, 2, 8, 16)
    kb = rng.standard_normal(shape).astype(np.float32)
    k = rng.standard_normal(shape).astype(np.float32)
    q = rng.standard_normal(shape).astype(np.float32)
    g = np.cumsum(-np.abs(rng.standard_normal(shape).astype(np.float32)) * 0.05, axis=-2)

    attn, attn_qk = ops.kda_chunk_local(
        jnp.asarray(kb),
        jnp.asarray(k),
        jnp.asarray(q),
        jnp.asarray(g),
        sub_block=8,
        platform="xla",
    )
    cs = shape[-2]
    diff = g[..., :, None, :] - g[..., None, :, :]
    decay = np.exp(np.tril(diff.transpose(0, 1, 2, 5, 3, 4)).transpose(0, 1, 2, 4, 5, 3))
    strict_lower = np.tril(np.ones((cs, cs), dtype=bool), k=-1)
    lower = np.tril(np.ones((cs, cs), dtype=bool), k=0)
    ref_attn = -np.sum(kb[..., :, None, :] * k[..., None, :, :] * decay, axis=-1) * strict_lower
    ref_qk = np.sum(q[..., :, None, :] * k[..., None, :, :] * decay, axis=-1) * lower
    assert np.allclose(np.asarray(attn), ref_attn, atol=1e-4, rtol=1e-4)
    assert np.allclose(np.asarray(attn_qk), ref_qk, atol=1e-4, rtol=1e-4)


def test_paged_pool_topk_public_wrapper_parity():
    rng = np.random.default_rng(3)
    rows, h, d, pages, ppp, seqs, k_keep = 6, 4, 16, 8, 4, 2, 5
    pps = pages // seqs
    q = rng.standard_normal((rows, h, d)).astype(np.float32)
    hw = rng.standard_normal((rows, h)).astype(np.float32)
    pool_pages = rng.standard_normal((pages, ppp, d)).astype(np.float32)
    bt = np.arange(pages, dtype=np.int32).reshape(seqs, pps)
    seq_ids = np.arange(rows, dtype=np.int32) % seqs
    num_pools = np.array([12, 16, 3, 0, 10, 8], dtype=np.int32)
    sm_scale = float(d**-0.5)

    got = np.asarray(
        ops.paged_pool_topk(
            jnp.asarray(q),
            jnp.asarray(hw),
            jnp.asarray(pool_pages),
            jnp.asarray(bt),
            jnp.asarray(seq_ids),
            jnp.asarray(num_pools),
            k=k_keep,
            sm_scale=sm_scale,
            relu=True,
            pool_chunk=8,
            platform="xla",
        )
    )
    assert got.shape == (rows, k_keep)
    for r in range(rows):
        n = int(num_pools[r])
        seq_pools = pool_pages[bt[seq_ids[r]]].reshape(-1, d)[:n]
        if n == 0:
            assert np.all(got[r] == -1)
            continue
        dots = np.maximum(0.0, sm_scale * (q[r].astype(np.float64) @ seq_pools.astype(np.float64).T))
        scores = hw[r].astype(np.float64) @ dots
        order = np.argsort(-scores, kind="stable")[: min(k_keep, n)]
        expected = np.full((k_keep,), -1, dtype=np.int32)
        expected[: len(order)] = np.sort(order.astype(np.int32))
        assert np.array_equal(got[r], expected)


def test_moe_local_ffn_public_wrapper_parity():
    rng = np.random.default_rng(4)
    tokens, hidden, inter, experts_n, k = 12, 16, 20, 4, 2
    x = rng.standard_normal((tokens, hidden)).astype(np.float32)
    w = rng.random((tokens, k)).astype(np.float32)
    e = rng.integers(-1, experts_n + 1, size=(tokens, k), dtype=np.int32)
    wg = rng.standard_normal((experts_n, hidden, inter)).astype(np.float32) * 0.1
    wu = rng.standard_normal((experts_n, hidden, inter)).astype(np.float32) * 0.1
    wd = rng.standard_normal((experts_n, inter, hidden)).astype(np.float32) * 0.1

    got = np.asarray(
        ops.moe_local_ffn(
            jnp.asarray(x),
            jnp.asarray(w),
            jnp.asarray(e),
            jnp.asarray(wg),
            jnp.asarray(wu),
            jnp.asarray(wd),
            tokens_per_chunk=6,
            rows_per_window=8,
            platform="xla",
        )
    )
    ref = np.zeros((tokens, hidden), dtype=np.float64)
    for t in range(tokens):
        for j in range(k):
            ej = int(e[t, j])
            if 0 <= ej < experts_n:
                g_val = x[t].astype(np.float64) @ wg[ej].astype(np.float64)
                u_val = x[t].astype(np.float64) @ wu[ej].astype(np.float64)
                h_val = (g_val / (1.0 + np.exp(-g_val))) * u_val
                ref[t] += float(w[t, j]) * (h_val @ wd[ej].astype(np.float64))
    assert np.allclose(got, ref, atol=1e-4, rtol=1e-4)

    def _loss(xx, ww):
        return jnp.sum(
            ops.moe_local_ffn(
                xx,
                ww,
                jnp.asarray(e),
                jnp.asarray(wg),
                jnp.asarray(wu),
                jnp.asarray(wd),
                platform="xla",
            )
            ** 2
        )

    dx, dw = jax.grad(_loss, argnums=(0, 1))(jnp.asarray(x), jnp.asarray(w))
    assert jnp.isfinite(dx).all() and jnp.isfinite(dw).all()


def test_moe_row_gather_family_public_wrappers_parity():
    rng = np.random.default_rng(5)
    src_rows, rows, hidden, tokens, k = 16, 20, 256, 10, 3
    x = rng.standard_normal((src_rows, hidden)).astype(np.float32)
    idx = rng.integers(0, src_rows, size=(rows,), dtype=np.int32)
    scale = rng.standard_normal((rows,)).astype(np.float32)
    dot_with = rng.standard_normal((rows, hidden)).astype(np.float32)

    out, dot = ops.moe_row_gather(
        jnp.asarray(x),
        jnp.asarray(idx),
        scale=jnp.asarray(scale),
        dot_with=jnp.asarray(dot_with),
        platform="xla",
    )
    assert np.allclose(np.asarray(out), x[idx] * scale[:, None], atol=1e-5)
    assert np.allclose(np.asarray(dot), np.sum(x[idx] * dot_with, axis=-1), atol=1e-4)

    codes = rng.integers(-127, 127, size=(src_rows, hidden), dtype=np.int8)
    rscale = rng.random((src_rows,)).astype(np.float32)
    gc, gs = ops.moe_row_gather_quantized(
        jnp.asarray(codes),
        jnp.asarray(rscale),
        jnp.asarray(idx),
        platform="xla",
    )
    assert np.array_equal(np.asarray(gc), codes[idx])
    assert np.array_equal(np.asarray(gs), rscale[idx])

    y_bf16 = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    idx2 = rng.integers(-1, rows, size=(tokens, k), dtype=np.int32)
    w2 = rng.standard_normal((tokens, k)).astype(np.float32)
    summed = ops.moe_row_gather_sum(
        y_bf16,
        jnp.asarray(idx2),
        jnp.asarray(w2),
        out_dtype=jnp.bfloat16,
        skip_negative=True,
        platform="xla",
    )
    packed = pack_rows_paired(y_bf16, 256)
    summed_packed = ops.moe_row_gather_sum_packed(
        packed,
        jnp.asarray(idx2),
        jnp.asarray(w2),
        hidden=hidden,
        pair_width=256,
        out_dtype=jnp.bfloat16,
        skip_negative=True,
        platform="xla",
    )
    assert np.array_equal(np.asarray(summed), np.asarray(summed_packed))
