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

"""TileLang GPU parity tests for qsa_paged_attention."""

from __future__ import annotations

import ejkernel.kernels._tilelang.qsa_paged_attention
import ejkernel.kernels._xla.qsa_paged_attention  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ._helpers import _SEED, _max_abs, _randn, _tl, _xla


def _make_qsa_inputs(
    *,
    seed: int,
    total_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_seqs: int,
    pages_per_seq: int,
    page_size: int,
    num_sel_blocks: int,
    compress_ratio: int,
    dtype=jnp.bfloat16,
    pair_in_head_dim: bool = False,
    k_headdim: int | None = None,
    head_dim_padded: int | None = None,
    valid_tokens: int | None = None,
    five_d: bool = True,
):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    num_pages = num_seqs * pages_per_seq + 2
    stored_k_dim = head_dim if k_headdim is None else int(k_headdim)
    if pair_in_head_dim:
        dp = max(stored_k_dim * 2, head_dim_padded or (stored_k_dim * 2))
        kv_shape = (num_pages, page_size, num_kv_heads, 1, dp) if five_d else (num_pages, page_size, num_kv_heads, dp)
    else:
        dp = max(head_dim, head_dim_padded or head_dim)
        kv_shape = (
            (num_pages, page_size, num_kv_heads, 2, dp) if five_d else (num_pages, page_size, num_kv_heads * 2, dp)
        )

    queries = _randn(k1, (total_tokens, num_q_heads, head_dim), dtype=dtype, scale=0.25)
    kv_pages = _randn(k2, kv_shape, dtype=dtype, scale=0.25)
    perm = jax.random.permutation(k3, jnp.arange(num_pages, dtype=jnp.int32))
    block_tables = perm[: num_seqs * pages_per_seq].reshape(num_seqs, pages_per_seq)

    max_tokens = pages_per_seq * page_size
    active = total_tokens if valid_tokens is None else int(valid_tokens)
    req_ids = (jnp.arange(total_tokens, dtype=jnp.int32) % num_seqs).astype(jnp.int32)
    logical_positions = jnp.linspace(0, max_tokens - 1, total_tokens).astype(jnp.int32)
    valid = jnp.arange(total_tokens, dtype=jnp.int32) < active

    rng = np.random.default_rng(seed + 17)
    blk_np = np.full((total_tokens, num_sel_blocks), -1, dtype=np.int32)
    for t in range(total_tokens):
        if not bool(valid[t]) or num_sel_blocks == 0:
            continue
        n_complete = (int(logical_positions[t]) + 1) // compress_ratio
        if n_complete <= 0:
            continue
        take = min(num_sel_blocks, n_complete)
        chosen = np.sort(rng.choice(n_complete, size=take, replace=False)).astype(np.int32)
        blk_np[t, :take] = chosen
    block_ids = jnp.asarray(blk_np, dtype=jnp.int32)
    return queries, kv_pages, block_tables, block_ids, req_ids, logical_positions, valid


@pytest.mark.parametrize("total_tokens", [1, 8, 64, 192])
def test_qsa_paged_attention_qwen4_moe_bf16_decode_and_prefill(total_tokens: int):
    """Verify Qwen4-MoE (Hq=16, Hkv=2, G=8, D=256, ratio=4) Split-K decode and single-pass prefill."""
    queries, kv_pages, block_tables, block_ids, req_ids, logical, valid = _make_qsa_inputs(
        seed=_SEED + 701 + total_tokens,
        total_tokens=total_tokens,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        num_seqs=4,
        pages_per_seq=16,
        page_size=64,
        num_sel_blocks=64,
        compress_ratio=4,
        dtype=jnp.bfloat16,
        valid_tokens=max(1, total_tokens - 1) if total_tokens > 1 else 1,
    )
    tl, xla = _tl("qsa_paged_attention"), _xla("qsa_paged_attention")
    out_tl = jax.jit(lambda *a: tl(*a, compress_ratio=4))(
        queries, kv_pages, block_tables, block_ids, req_ids, logical, valid
    )
    out_x = xla(queries, kv_pages, block_tables, block_ids, req_ids, logical, valid, compress_ratio=4)

    assert out_tl.shape == queries.shape
    assert out_tl.dtype == kv_pages.dtype
    assert np.all(np.isfinite(np.asarray(out_tl, dtype=np.float32)))
    assert _max_abs(out_tl, out_x) < 1.5e-2
    if total_tokens > 1:
        np.testing.assert_array_equal(np.asarray(out_tl[-1], dtype=np.float32), 0.0)


def test_qsa_paged_attention_qwen4_exp_gqa12_bf16():
    """Verify Qwen4-Exp non-power-of-2 GQA (Hq=24, Hkv=2, G=12, D=256, ratio=4)."""
    queries, kv_pages, block_tables, block_ids, req_ids, logical, valid = _make_qsa_inputs(
        seed=_SEED + 733,
        total_tokens=32,
        num_q_heads=24,
        num_kv_heads=2,
        head_dim=256,
        num_seqs=4,
        pages_per_seq=12,
        page_size=64,
        num_sel_blocks=48,
        compress_ratio=4,
        dtype=jnp.bfloat16,
        valid_tokens=29,
    )
    tl, xla = _tl("qsa_paged_attention"), _xla("qsa_paged_attention")
    out_tl = tl(queries, kv_pages, block_tables, block_ids, req_ids, logical, valid, compress_ratio=4)
    out_x = xla(queries, kv_pages, block_tables, block_ids, req_ids, logical, valid, compress_ratio=4)

    assert _max_abs(out_tl, out_x) < 1.5e-2
    np.testing.assert_array_equal(np.asarray(out_tl[29:], dtype=np.float32), 0.0)


def test_qsa_paged_attention_float16_and_pair_in_head_dim():
    """Verify float16 (SM100 pack_float16x4-safe) and pair_in_head_dim=True with k_headdim=64."""
    tl, xla = _tl("qsa_paged_attention"), _xla("qsa_paged_attention")

    # 1) float16 standard interleaved v3 pages
    args_fp16 = _make_qsa_inputs(
        seed=_SEED + 741,
        total_tokens=12,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        num_seqs=2,
        pages_per_seq=8,
        page_size=32,
        num_sel_blocks=24,
        compress_ratio=4,
        dtype=jnp.float16,
        valid_tokens=10,
    )
    out_tl = tl(*args_fp16, compress_ratio=4)
    out_x = xla(*args_fp16, compress_ratio=4)
    assert _max_abs(out_tl, out_x) < 5e-3
    np.testing.assert_array_equal(np.asarray(out_tl[10:], dtype=np.float32), 0.0)

    # 2) pair_in_head_dim=True (k_headdim=64, stored width=128, head_dim=64 and unaligned head_dim=48)
    for hd in (64, 48):
        args_pair = _make_qsa_inputs(
            seed=_SEED + 751 + hd,
            total_tokens=10,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=hd,
            num_seqs=2,
            pages_per_seq=6,
            page_size=16,
            num_sel_blocks=12,
            compress_ratio=4,
            dtype=jnp.bfloat16,
            pair_in_head_dim=True,
            k_headdim=64,
            head_dim_padded=128,
            valid_tokens=8,
        )
        out_p_tl = tl(*args_pair, compress_ratio=4, pair_in_head_dim=True, k_headdim=64)
        out_p_x = xla(*args_pair, compress_ratio=4, pair_in_head_dim=True, k_headdim=64)
        assert _max_abs(out_p_tl, out_p_x) < 1.5e-2
        np.testing.assert_array_equal(np.asarray(out_p_tl[8:], dtype=np.float32), 0.0)


def test_qsa_paged_attention_fp32_exact_and_edge_cases():
    """Verify exact IEEE FP32 parity (< 1e-5), tiny D=4, empty selections, K_blocks=0, and ratio=3."""
    tl, xla = _tl("qsa_paged_attention"), _xla("qsa_paged_attention")

    # Exact FP32 including tiny D=4 and non-power-of-2 ratio=3
    args_f32 = _make_qsa_inputs(
        seed=_SEED + 761,
        total_tokens=10,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=4,
        num_seqs=2,
        pages_per_seq=4,
        page_size=12,
        num_sel_blocks=6,
        compress_ratio=3,
        dtype=jnp.float32,
        valid_tokens=8,
        five_d=False,
    )
    out_tl = tl(*args_f32, compress_ratio=3, precision=jax.lax.Precision.HIGHEST)
    out_x = xla(*args_f32, compress_ratio=3, precision=jax.lax.Precision.HIGHEST)
    np.testing.assert_allclose(np.asarray(out_tl), np.asarray(out_x), rtol=1e-5, atol=1e-5)

    # Edge cases: empty selection (all -1 blocks and tail_len == 0), valid=False, tail-only (K_blocks=0)
    queries, kv_pages, block_tables, _, req_ids, _, _ = _make_qsa_inputs(
        seed=_SEED + 773,
        total_tokens=6,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        num_seqs=2,
        pages_per_seq=4,
        page_size=16,
        num_sel_blocks=4,
        compress_ratio=4,
        dtype=jnp.bfloat16,
    )
    empty_blocks = jnp.full((6, 4), -1, dtype=jnp.int32)
    logical_edge = jnp.array([3, 7, 0, 2, 5, 11], dtype=jnp.int32)
    valid_edge = jnp.array([True, True, True, True, False, False], dtype=jnp.bool_)
    out_edge_tl = tl(queries, kv_pages, block_tables, empty_blocks, req_ids, logical_edge, valid_edge, compress_ratio=4)
    out_edge_x = xla(queries, kv_pages, block_tables, empty_blocks, req_ids, logical_edge, valid_edge, compress_ratio=4)
    assert np.all(np.isfinite(np.asarray(out_edge_tl, dtype=np.float32)))
    # Rows 0, 1 have all -1 blocks and (logical+1)%4 == 0 -> empty selection -> exact 0.0
    np.testing.assert_array_equal(np.asarray(out_edge_tl[0:2], dtype=np.float32), 0.0)
    # Rows 4, 5 have valid == False -> exact 0.0
    np.testing.assert_array_equal(np.asarray(out_edge_tl[4:6], dtype=np.float32), 0.0)
    assert _max_abs(out_edge_tl, out_edge_x) < 1.5e-2

    # K_blocks == 0 (tail-only)
    zero_blocks = jnp.empty((6, 0), dtype=jnp.int32)
    out_z_tl = tl(queries, kv_pages, block_tables, zero_blocks, req_ids, logical_edge, valid_edge, compress_ratio=4)
    out_z_x = xla(queries, kv_pages, block_tables, zero_blocks, req_ids, logical_edge, valid_edge, compress_ratio=4)
    assert _max_abs(out_z_tl, out_z_x) < 1.5e-2


def test_qsa_paged_attention_op_wrapper_and_dynamic_t_reuse():
    """Verify the public operation wrapper dispatches cleanly across dynamic T buckets."""
    from ejkernel.modules.operations.qsa_paged_attention import qsa_paged_attention

    for total_tokens in (4, 16, 160):
        args = _make_qsa_inputs(
            seed=_SEED + 787 + total_tokens,
            total_tokens=total_tokens,
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=128,
            num_seqs=2,
            pages_per_seq=8,
            page_size=32,
            num_sel_blocks=16,
            compress_ratio=4,
            dtype=jnp.bfloat16,
        )
        out_tl = qsa_paged_attention(*args, compress_ratio=4, platform="tilelang")
        out_x = qsa_paged_attention(*args, compress_ratio=4, platform="xla")
        assert _max_abs(out_tl, out_x) < 1.5e-2
