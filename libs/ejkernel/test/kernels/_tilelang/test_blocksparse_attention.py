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

"""Comprehensive TileLang Splash / block-sparse attention parity tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules.operations.blocksparse_attention import BlockSparseAttention, blocksparse_attention
from ejkernel.types import MaskInfo

from ._helpers import (
    _SEED,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


def _check_fwd_bwd_vs_xla(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    fwd_tol: float,
    bwd_tol: float,
    seed: int = _SEED + 100,
    **kwargs,
):
    """Compare TileLang forward + ``jax.grad`` ``(dQ, dK, dV)`` against XLA reference."""
    tl = _tl("blocksparse_attention")
    xla = _xla("blocksparse_attention")
    cot = _randn(jax.random.PRNGKey(seed), (q.shape[0], q.shape[1], q.shape[2], v.shape[3]), dtype=jnp.float32)

    def _loss(fn):
        def _inner(qa, ka, va):
            out = fn(qa, ka, va, **kwargs)
            return jnp.sum(out.astype(jnp.float32) * cot), out

        return _inner

    (_, out_tl), grads_tl = jax.jit(jax.value_and_grad(_loss(tl), argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_xla), grads_xla = jax.value_and_grad(_loss(xla), argnums=(0, 1, 2), has_aux=True)(q, k, v)

    assert out_tl.shape == out_xla.shape
    assert out_tl.dtype == q.dtype
    assert bool(jnp.isfinite(out_tl).all()), "TileLang forward output contains non-finite values"
    assert _max_abs(out_tl, out_xla) < fwd_tol, f"fwd diff {_max_abs(out_tl, out_xla)} >= {fwd_tol}"

    for name, gt, gx in zip(("dQ", "dK", "dV"), grads_tl, grads_xla, strict=True):
        assert gt.shape == gx.shape
        assert bool(jnp.isfinite(gt).all()), f"TileLang {name} contains non-finite values"
        err = _max_abs(gt, gx)
        assert err < bwd_tol, f"{name} diff {err} >= {bwd_tol}"

    return out_tl, grads_tl


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    "dtype,fwd_tol,bwd_tol",
    [
        (jnp.bfloat16, 3e-2, 5e-2),
        (jnp.float16, 1e-2, 2e-2),
        (jnp.float32, 2e-3, 4e-3),
    ],
)
def test_blocksparse_gqa_causal_and_dtypes(causal, head_dim, dtype, fwd_tol, bwd_tol):
    """MHA/GQA (16:2) across D=64/128 and bf16/fp16/fp32 matches XLA on fwd + dQ/dK/dV."""
    B, HQ, HKV, S = 1, 16, 2, 256
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED), 3)
    q = _randn(k1, (B, HQ, S, head_dim), dtype=dtype, scale=0.35)
    k = _randn(k2, (B, HKV, S, head_dim), dtype=dtype, scale=0.35)
    v = _randn(k3, (B, HKV, S, head_dim), dtype=dtype, scale=0.35)
    _check_fwd_bwd_vs_xla(q, k, v, causal=causal, fwd_tol=fwd_tol, bwd_tol=bwd_tol)


@pytest.mark.parametrize("seq_q,seq_k", [(137, 137), (193, 257), (257, 193)])
def test_blocksparse_unaligned_lengths_and_asymmetric_top_left_causal(seq_q, seq_k):
    """Non-tile-aligned and q_len != kv_len causal uses Splash top-left alignment (offset=0)."""
    B, HQ, HKV, D = 2, 8, 2, 128
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 1), 3)
    q = _randn(k1, (B, HQ, seq_q, D), dtype=jnp.bfloat16, scale=0.3)
    k = _randn(k2, (B, HKV, seq_k, D), dtype=jnp.bfloat16, scale=0.3)
    v = _randn(k3, (B, HKV, seq_k, D), dtype=jnp.bfloat16, scale=0.3)
    _check_fwd_bwd_vs_xla(q, k, v, causal=True, fwd_tol=3e-2, bwd_tol=6e-2)


@pytest.mark.parametrize(
    "head_dim_qk,head_dim_v",
    [
        (128, 64),
        (64, 128),
        (192, 128),
        (64, 192),
    ],
)
def test_blocksparse_different_qk_and_v_head_dims(head_dim_qk, head_dim_v):
    """Independent vhead_dim != head_dim works natively on both SM100 TMEM and general CSR paths."""
    B, HQ, HKV, S = 2, 8, 2, 256
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 2), 3)
    q = _randn(k1, (B, HQ, S, head_dim_qk), dtype=jnp.bfloat16, scale=0.3)
    k = _randn(k2, (B, HKV, S, head_dim_qk), dtype=jnp.bfloat16, scale=0.3)
    v = _randn(k3, (B, HKV, S, head_dim_v), dtype=jnp.bfloat16, scale=0.3)
    _check_fwd_bwd_vs_xla(q, k, v, causal=True, fwd_tol=3e-2, bwd_tol=6e-2)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("sliding_window", [64, (96, 0), (48, 32)])
def test_blocksparse_sliding_window_int_and_tuple(causal, sliding_window):
    """Symmetric int (HF convention) and asymmetric (left, right) sliding windows match XLA."""
    B, HQ, HKV, S, D = 2, 8, 2, 384, 128
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 3), 3)
    q = _randn(k1, (B, HQ, S, D), dtype=jnp.bfloat16, scale=0.3)
    k = _randn(k2, (B, HKV, S, D), dtype=jnp.bfloat16, scale=0.3)
    v = _randn(k3, (B, HKV, S, D), dtype=jnp.bfloat16, scale=0.3)
    _check_fwd_bwd_vs_xla(q, k, v, causal=causal, sliding_window=sliding_window, fwd_tol=3e-2, bwd_tol=6e-2)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_blocksparse_packed_segments_padding_and_fully_masked_rows(causal, dtype):
    """Packed multi-doc segments (non-monotonic IDs + negative padding + fully-masked blocks) match XLA."""
    B, HQ, HKV, S, D = 2, 8, 2, 512, 128
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 4), 3)
    q = _randn(k1, (B, HQ, S, D), dtype=dtype, scale=0.3)
    k = _randn(k2, (B, HKV, S, D), dtype=dtype, scale=0.3)
    v = _randn(k3, (B, HKV, S, D), dtype=dtype, scale=0.3)

    # Row 0: 3 packed docs + full trailing padding block (-1)
    # Row 1: leading padding block (-1) + non-monotonic doc IDs [3, 0, 2] + doc 99 absent from KV (fully masked!)
    q_seg_np = np.full((B, S), -1, dtype=np.int32)
    q_seg_np[0, 0:150] = 0
    q_seg_np[0, 150:310] = 1
    q_seg_np[0, 310:384] = 2
    q_seg_np[1, 128:240] = 3
    q_seg_np[1, 240:340] = 0
    q_seg_np[1, 340:440] = 2
    q_seg_np[1, 440:480] = 99  # valid query segment with zero matching KV tokens

    kv_seg_np = np.where(q_seg_np < 0, -2, q_seg_np).astype(np.int32)
    kv_seg_np[1, 440:480] = -2

    q_seg = jnp.asarray(q_seg_np)
    kv_seg = jnp.asarray(kv_seg_np)

    fwd_tol = 3e-2 if dtype == jnp.bfloat16 else 2e-3
    bwd_tol = 6e-2 if dtype == jnp.bfloat16 else 5e-3
    out_tl, grads_tl = _check_fwd_bwd_vs_xla(
        q,
        k,
        v,
        q_segment_ids=q_seg,
        kv_segment_ids=kv_seg,
        causal=causal,
        fwd_tol=fwd_tol,
        bwd_tol=bwd_tol,
    )
    # Fully-masked & negative-padding rows must be exact 0.0 with finite 0.0 dQ.
    assert float(jnp.max(jnp.abs(out_tl[0, :, 384:, :]))) == 0.0
    assert float(jnp.max(jnp.abs(out_tl[1, :, :128, :]))) == 0.0
    assert float(jnp.max(jnp.abs(out_tl[1, :, 440:, :]))) == 0.0
    assert float(jnp.max(jnp.abs(grads_tl[0][0, :, 384:, :]))) == 0.0
    assert float(jnp.max(jnp.abs(grads_tl[0][1, :, 440:, :]))) == 0.0


@pytest.mark.parametrize("sliding_window", [None, 160])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_blocksparse_prefix_positions_and_q_ne_kv(sliding_window, dtype):
    """Queries continuing a left-padded KV prefix (q_len != kv_len) honor exact q_positions / kv_positions."""
    B, HQ, HKV, D = 2, 8, 2, 128
    prefix, completion = 256, 256
    kv_len = prefix + completion
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 5), 3)
    q = _randn(k1, (B, HQ, completion, D), dtype=dtype, scale=0.3)
    k = _randn(k2, (B, HKV, kv_len, D), dtype=dtype, scale=0.3)
    v = _randn(k3, (B, HKV, kv_len, D), dtype=dtype, scale=0.3)

    q_seg_np = np.zeros((B, completion), dtype=np.int32)
    q_seg_np[0, 210:] = -1
    q_seg_np[1, 180:] = -1
    p_seg_np = np.zeros((B, prefix), dtype=np.int32)
    p_seg_np[0, :40] = -1
    p_seg_np[1, :90] = -1
    kv_seg_np = np.concatenate([p_seg_np, q_seg_np], axis=1)

    q_pos = jnp.broadcast_to((prefix + jnp.arange(completion, dtype=jnp.int32))[None, :], (B, completion))
    kv_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (B, kv_len))

    fwd_tol = 3e-2 if dtype == jnp.bfloat16 else 2e-3
    bwd_tol = 6e-2 if dtype == jnp.bfloat16 else 5e-3
    _check_fwd_bwd_vs_xla(
        q,
        k,
        v,
        q_segment_ids=jnp.asarray(q_seg_np),
        kv_segment_ids=jnp.asarray(kv_seg_np),
        q_positions=q_pos,
        kv_positions=kv_pos,
        causal=True,
        sliding_window=sliding_window,
        fwd_tol=fwd_tol,
        bwd_tol=bwd_tol,
    )


def test_blocksparse_non_contiguous_and_shared_custom_positions():
    """Non-contiguous / shared / non-monotonic custom positions match XLA exactly (no index-offset assumption)."""
    B, HQ, HKV, NQ, NK, D = 2, 4, 2, 160, 224, 64
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 6), 3)
    q = _randn(k1, (B, HQ, NQ, D), dtype=jnp.bfloat16, scale=0.3)
    k = _randn(k2, (B, HKV, NK, D), dtype=jnp.bfloat16, scale=0.3)
    v = _randn(k3, (B, HKV, NK, D), dtype=jnp.bfloat16, scale=0.3)

    # Row 0: non-contiguous positions with jumps; Row 1: shared prefix positions (repeated pos values)
    q_pos_np = np.zeros((B, NQ), dtype=np.int32)
    kv_pos_np = np.zeros((B, NK), dtype=np.int32)
    q_pos_np[0] = np.arange(NQ, dtype=np.int32) * 3 + 17
    kv_pos_np[0] = np.arange(NK, dtype=np.int32) * 2
    q_pos_np[1] = np.repeat(np.arange(NQ // 2, dtype=np.int32) + 50, 2)
    kv_pos_np[1] = np.concatenate([np.zeros(64, dtype=np.int32), np.arange(NK - 64, dtype=np.int32) + 40])

    _check_fwd_bwd_vs_xla(
        q,
        k,
        v,
        q_positions=jnp.asarray(q_pos_np),
        kv_positions=jnp.asarray(kv_pos_np),
        causal=True,
        sliding_window=(80, 10),
        fwd_tol=3e-2,
        bwd_tol=6e-2,
    )

    # Exact regression for r10 S04-1: single query at position 2 seeing keys at [0, 1, 2].
    q1 = jnp.zeros((1, 1, 1, 64), dtype=jnp.bfloat16)
    k1_arr = jnp.zeros((1, 1, 3, 64), dtype=jnp.bfloat16)
    v1 = jnp.broadcast_to(jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.bfloat16)[None, None, :, None], (1, 1, 3, 64))
    out1 = _tl("blocksparse_attention")(
        q1,
        k1_arr,
        v1,
        q_positions=jnp.asarray([[2]], dtype=jnp.int32),
        kv_positions=jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
        causal=True,
    )
    assert float(jnp.max(jnp.abs(out1.astype(jnp.float32) - 2.0))) < 2e-2


def test_blocksparse_softmax_aux_and_sink_gradients():
    """Per-head / multi-sink / disabled -inf sinks match XLA on forward, dQ/dK/dV, and dSoftmaxAux."""
    B, HQ, HKV, S, D = 2, 8, 2, 256, 128
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(_SEED + 7), 5)
    q = _randn(k1, (B, HQ, S, D), dtype=jnp.bfloat16, scale=0.3)
    k = _randn(k2, (B, HKV, S, D), dtype=jnp.bfloat16, scale=0.3)
    v = _randn(k3, (B, HKV, S, D), dtype=jnp.bfloat16, scale=0.3)
    sinks = (jax.random.normal(k4, (HQ,), dtype=jnp.float32) * 0.5 + 1.0).astype(jnp.float32)
    cot = _randn(k5, (B, HQ, S, D), dtype=jnp.float32)

    tl = _tl("blocksparse_attention")
    xla = _xla("blocksparse_attention")

    def _loss(fn):
        def _inner(qa, ka, va, aux):
            out = fn(qa, ka, va, softmax_aux=aux, causal=True)
            return jnp.sum(out.astype(jnp.float32) * cot), out

        return _inner

    (_, out_tl), grads_tl = jax.jit(jax.value_and_grad(_loss(tl), argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, sinks)
    (_, out_xla), grads_xla = jax.value_and_grad(_loss(xla), argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, sinks)

    assert _max_abs(out_tl, out_xla) < 3e-2
    for name, gt, gx, tol in zip(
        ("dQ", "dK", "dV", "dSink"), grads_tl, grads_xla, (6e-2, 6e-2, 6e-2, 1e-1), strict=True
    ):
        assert bool(jnp.isfinite(gt).all()), f"{name} non-finite"
        assert _max_abs(gt, gx) < tol, f"{name} diff {_max_abs(gt, gx)} >= {tol}"

    # Disabled -inf sinks must produce finite exact 0.0 sink gradients.
    disabled = jnp.full((HQ, 2), -jnp.inf, dtype=jnp.float32)
    g_dis = jax.grad(lambda a: jnp.sum(tl(q, k, v, softmax_aux=a, causal=True).astype(jnp.float32)))(disabled)
    assert bool(jnp.isfinite(g_dis).all())
    assert float(jnp.max(jnp.abs(g_dis))) == 0.0


def test_blocksparse_logits_soft_cap_fwd_bwd():
    """Gemma-2 style logits_soft_cap matches XLA on forward and backward (both SM100 TMEM and CSR)."""
    B, HQ, HKV, S, D = 2, 8, 2, 256, 128
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 8), 3)
    q = _randn(k1, (B, HQ, S, D), dtype=jnp.bfloat16, scale=0.5)
    k = _randn(k2, (B, HKV, S, D), dtype=jnp.bfloat16, scale=0.5)
    v = _randn(k3, (B, HKV, S, D), dtype=jnp.bfloat16, scale=0.5)
    _check_fwd_bwd_vs_xla(q, k, v, causal=True, logits_soft_cap=5.0, fwd_tol=3e-2, bwd_tol=6e-2)


def test_blocksparse_explicit_attention_mask_with_empty_block_holes():
    """Explicit attention_mask with block-level holes skips empty blocks and matches XLA on fwd + bwd."""
    B, HQ, HKV, S, D = 2, 4, 2, 256, 64
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 9), 3)
    q = _randn(k1, (B, HQ, S, D), dtype=jnp.float16, scale=0.35)
    k = _randn(k2, (B, HKV, S, D), dtype=jnp.float16, scale=0.35)
    v = _randn(k3, (B, HKV, S, D), dtype=jnp.float16, scale=0.35)

    # Block-sparse pattern with explicit empty block holes (e.g. blocks 0 and 3 active, blocks 1..2 empty).
    mask_np = np.zeros((B, 1, S, S), dtype=np.bool_)
    mask_np[:, :, 0:64, 0:64] = True
    mask_np[:, :, 0:64, 192:256] = True
    mask_np[:, :, 128:192, 64:128] = True
    mask_np[:, :, 192:256, 0:64] = True
    mask_np[:, :, 192:256, 192:256] = True
    # Query block [64:128) is completely masked out (all False).
    attn_mask = jnp.asarray(mask_np)

    out_tl, grads_tl = _check_fwd_bwd_vs_xla(
        q,
        k,
        v,
        attention_mask=attn_mask,
        causal=False,
        fwd_tol=1.5e-2,
        bwd_tol=3e-2,
    )
    assert float(jnp.max(jnp.abs(out_tl[:, :, 64:128, :]))) == 0.0
    assert float(jnp.max(jnp.abs(grads_tl[0][:, :, 64:128, :]))) == 0.0


def test_blocksparse_additive_bias_matches_dense_attention():
    """Additive 4D bias (unsupported by XLA blocksparse) matches dense XLA attention on fwd + bwd."""
    B, HQ, HKV, S, D = 1, 4, 2, 128, 64
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(_SEED + 10), 5)
    q = _randn(k1, (B, HQ, S, D), dtype=jnp.float16, scale=0.3)
    k = _randn(k2, (B, HKV, S, D), dtype=jnp.float16, scale=0.3)
    v = _randn(k3, (B, HKV, S, D), dtype=jnp.float16, scale=0.3)
    bias = _randn(k4, (B, HQ, S, S), dtype=jnp.float16, scale=0.2)
    cot = _randn(k5, (B, HQ, S, D), dtype=jnp.float32)

    tl = _tl("blocksparse_attention")
    dense_xla = _xla("attention")

    def _loss_tl(qa, ka, va):
        out = tl(qa, ka, va, bias=bias, causal=True)
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _loss_ref(qa, ka, va):
        out, _ = dense_xla(
            jnp.transpose(qa, (0, 2, 1, 3)),
            jnp.transpose(ka, (0, 2, 1, 3)),
            jnp.transpose(va, (0, 2, 1, 3)),
            bias=bias,
            causal=True,
        )
        out_bhtd = jnp.transpose(out, (0, 2, 1, 3))
        return jnp.sum(out_bhtd.astype(jnp.float32) * cot), out_bhtd

    (_, out_tl), grads_tl = jax.jit(jax.value_and_grad(_loss_tl, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_ref), grads_ref = jax.value_and_grad(_loss_ref, argnums=(0, 1, 2), has_aux=True)(q, k, v)

    assert _max_abs(out_tl, out_ref) < 1.5e-2
    for name, gt, gr in zip(("dQ", "dK", "dV"), grads_tl, grads_ref, strict=True):
        assert bool(jnp.isfinite(gt).all()), f"{name} non-finite"
        assert _max_abs(gt, gr) < 3e-2, f"{name} diff {_max_abs(gt, gr)}"


def test_public_blocksparse_attention_auto_dispatches_to_tilelang_on_gpu():
    """Public ``ejkernel.modules.operations.blocksparse_attention`` selects TileLang by default on NVIDIA GPU."""
    specs = kernel_registry.list_implementations("blocksparse_attention")
    tl_specs = [s for s in specs if s.platform == Platform.TILELANG and s.backend == Backend.GPU]
    assert tl_specs and tl_specs[0].priority == 200

    op = BlockSparseAttention()
    cfg = op.heuristic_cfg_gpu(None)
    assert cfg.platform == "tilelang"
    assert op.get_impl(cfg) is _tl("blocksparse_attention")

    B, HQ, HKV, S, D = 1, 8, 2, 256, 128
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 11), 3)
    q = _randn(k1, (B, HQ, S, D), dtype=jnp.bfloat16, scale=0.3)
    k = _randn(k2, (B, HKV, S, D), dtype=jnp.bfloat16, scale=0.3)
    v = _randn(k3, (B, HKV, S, D), dtype=jnp.bfloat16, scale=0.3)
    seg = jnp.concatenate([jnp.zeros((B, 128), dtype=jnp.int32), jnp.ones((B, 128), dtype=jnp.int32)], axis=1)
    mask_info = MaskInfo.from_segments(q_segment_ids=seg)

    out_auto = blocksparse_attention(q, k, v, mask_info=mask_info, causal=True)
    out_xla = blocksparse_attention(q, k, v, mask_info=mask_info, causal=True, platform="xla")
    assert _max_abs(out_auto, out_xla) < 3e-2
