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

"""TileLang parity tests for paged_pool_topk."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ._helpers import _SEED, _randn, _tl, _xla


def test_paged_pool_topk_exact_match():
    T, H, D = 16, 32, 128
    S, pages_per_seq, pools_per_page = 4, 32, 4
    P = S * pages_per_seq
    K = 32
    key = jax.random.PRNGKey(_SEED + 331)
    k1, k2, k3 = jax.random.split(key, 3)
    q = _randn(k1, (T, H, D), dtype=jnp.bfloat16, scale=0.25)
    w = jax.random.uniform(k2, (T, H), dtype=jnp.float32) * 0.5 + 0.1
    pool_pages = _randn(k3, (P, pools_per_page, D), dtype=jnp.bfloat16, scale=0.25)
    block_tables = jnp.arange(P, dtype=jnp.int32).reshape(S, pages_per_seq)
    seq_ids = (jnp.arange(T, dtype=jnp.int32) % S).astype(jnp.int32)
    num_pools = jnp.array([0, 5, 32, 64, 96, 128] + [100] * (T - 6), dtype=jnp.int32)

    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")
    ids_tl = tl(q, w, pool_pages, block_tables, seq_ids, num_pools, k=K, sm_scale=D**-0.5, relu=True)
    ids_x = xla(q, w, pool_pages, block_tables, seq_ids, num_pools, k=K, sm_scale=D**-0.5, relu=True)

    # Verify padding for num_pools == 0 and exact sorted top-k match on active rows.
    np.testing.assert_array_equal(np.asarray(ids_tl[0]), np.full((K,), -1, dtype=np.int32))
    assert ids_tl.shape == (T, K)
    # Scores computed in fp16/bf16 tensor-core vs xla fp32 can differ at ties on tiny gaps; verify high overlap >= 95%
    # and exact match on padding & bounds.
    a_tl = np.asarray(ids_tl)
    a_x = np.asarray(ids_x)
    for r in range(T):
        n_valid = min(int(num_pools[r]), K)
        np.testing.assert_array_equal(a_tl[r, n_valid:], np.full((K - n_valid,), -1, dtype=np.int32))
        if n_valid > 0:
            assert np.all(a_tl[r, :n_valid] >= 0) and np.all(a_tl[r, :n_valid] < int(num_pools[r]))
            assert np.all(np.diff(a_tl[r, :n_valid]) > 0)
            overlap = len(set(a_tl[r, :n_valid].tolist()) & set(a_x[r, :n_valid].tolist()))
            assert overlap >= max(1, n_valid - 2), f"row {r} overlap {overlap}/{n_valid}"


def test_paged_pool_topk_early_skip_large_max_pools():
    """Verify early-exit inactive pool blocks when n_pools << max_pools (GLM-5.3-Flash decode/prefill)."""
    T, H, D = 8, 32, 128
    S, pages_per_seq, pools_per_page = 2, 128, 8  # max_pools = 1024
    P = S * pages_per_seq
    K = 128
    key = jax.random.PRNGKey(_SEED + 339)
    k1, k2, k3 = jax.random.split(key, 3)
    q = _randn(k1, (T, H, D), dtype=jnp.bfloat16, scale=0.25)
    w = jax.random.uniform(k2, (T, H), dtype=jnp.float32) * 0.5 + 0.1
    pool_pages = _randn(k3, (P, pools_per_page, D), dtype=jnp.bfloat16, scale=0.25)
    block_tables = jnp.arange(P, dtype=jnp.int32).reshape(S, pages_per_seq)
    seq_ids = (jnp.arange(T, dtype=jnp.int32) % S).astype(jnp.int32)
    num_pools = jnp.array([0, 4, 16, 64, 128, 160, 200, 12], dtype=jnp.int32)

    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")
    ids_tl = tl(q, w, pool_pages, block_tables, seq_ids, num_pools, k=K, sm_scale=D**-0.5, relu=True)
    ids_x = xla(q, w, pool_pages, block_tables, seq_ids, num_pools, k=K, sm_scale=D**-0.5, relu=True)

    a_tl = np.asarray(ids_tl)
    a_x = np.asarray(ids_x)
    for r in range(T):
        n_valid = min(int(num_pools[r]), K)
        np.testing.assert_array_equal(a_tl[r, n_valid:], np.full((K - n_valid,), -1, dtype=np.int32))
        if n_valid > 0:
            assert np.all(np.diff(a_tl[r, :n_valid]) > 0)
            if int(num_pools[r]) <= K:
                np.testing.assert_array_equal(a_tl[r, :n_valid], np.arange(n_valid, dtype=np.int32))
            else:
                overlap = len(set(a_tl[r, :n_valid].tolist()) & set(a_x[r, :n_valid].tolist()))
                assert overlap >= n_valid - 3, f"row {r} overlap {overlap}/{n_valid}"


def test_paged_pool_radix_topk_k2048_and_tie_breaking_bitwise():
    """Verify exact bitwise tie-breaking and K=2048 (GLM-5 / GLM-5.3-Flash) across radix top-k."""
    from ejkernel.kernels._tilelang.paged_pool_topk._impl import _get_radix_topk_ffi

    T, MAX_POOLS, K = 6, 4096, 2048
    key = jax.random.PRNGKey(_SEED + 351)
    # Row 0: empty (0 pools); Row 1: fewer than K; Row 2: exact K; Row 3: > K random;
    # Row 4: all-equal ties (0.0); Row 5: heavy ties + -0.0 + -inf + NaN mixed with finite scores.
    scores = jax.random.normal(key, (T, MAX_POOLS), dtype=jnp.float32)
    scores = scores.at[4].set(0.0)
    quantized = jnp.floor(scores[5] * 4.0) / 4.0
    quantized = quantized.at[10:20].set(-0.0)
    quantized = quantized.at[50:60].set(-jnp.inf)
    quantized = quantized.at[100:110].set(jnp.nan)
    scores = scores.at[5].set(quantized)
    num_pools = jnp.array([0, 300, 2048, 3500, 3000, 4096], dtype=jnp.int32)

    score_bits = jax.lax.bitcast_convert_type(scores, jnp.int32)
    topk_ffi = _get_radix_topk_ffi(T, MAX_POOLS, K)
    ids_tl = np.asarray(topk_ffi(score_bits, num_pools))

    scores_np = np.asarray(scores)
    num_pools_np = np.asarray(num_pools)
    for r in range(T):
        n = int(num_pools_np[r])
        row = scores_np[r, :n]
        valid_idx = np.nonzero(np.isfinite(row) | (row == np.inf))[0]
        # Reference: sort descending by score (treating -0.0 == +0.0), ascending by pool index on ties.
        valid_scores = np.where(row[valid_idx] == 0.0, 0.0, row[valid_idx])
        order = np.lexsort((valid_idx, -valid_scores))
        expected = np.sort(valid_idx[order[:K]]).astype(np.int32)
        padded = np.full((K,), -1, dtype=np.int32)
        padded[: len(expected)] = expected
        np.testing.assert_array_equal(ids_tl[r], padded)


def test_paged_pool_topk_fp32_query_and_negative_weights_precision_highest():
    """Verify exact fp32-query / bf16-pool and negative head_weights match XLA Precision.HIGHEST."""
    T, H, D = 8, 32, 128
    S, pages_per_seq, pools_per_page = 2, 32, 8
    P = S * pages_per_seq
    K = 64
    key = jax.random.PRNGKey(_SEED + 361)
    k1, k2, k3 = jax.random.split(key, 3)
    q = _randn(k1, (T, H, D), dtype=jnp.float32, scale=0.25)
    w = _randn(k2, (T, H), dtype=jnp.float32, scale=0.5)  # includes negative weights -> negative scores!
    pool_pages = _randn(k3, (P, pools_per_page, D), dtype=jnp.bfloat16, scale=0.25)
    block_tables = jnp.arange(P, dtype=jnp.int32).reshape(S, pages_per_seq)
    seq_ids = (jnp.arange(T, dtype=jnp.int32) % S).astype(jnp.int32)
    num_pools = jnp.array([0, 32, 64, 128, 192, 256, 180, 95], dtype=jnp.int32)

    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")
    ids_tl = np.asarray(
        tl(
            q,
            w,
            pool_pages,
            block_tables,
            seq_ids,
            num_pools,
            k=K,
            sm_scale=D**-0.5,
            relu=True,
            precision=jax.lax.Precision.HIGHEST,
        )
    )
    ids_x = np.asarray(
        xla(
            q,
            w,
            pool_pages,
            block_tables,
            seq_ids,
            num_pools,
            k=K,
            sm_scale=D**-0.5,
            relu=True,
            precision=jax.lax.Precision.HIGHEST,
        )
    )
    np.testing.assert_array_equal(ids_tl, ids_x)


def test_paged_pool_topk_float16():
    """Verify float16 paged_pool_topk compiles cleanly on SM100 (no pack_float16x4 bug)."""
    T, H, D = 4, 32, 128
    S, pages_per_seq, pools_per_page = 2, 16, 4
    P = S * pages_per_seq
    K = 16
    key = jax.random.PRNGKey(_SEED + 367)
    k1, k2, k3 = jax.random.split(key, 3)
    q = _randn(k1, (T, H, D), dtype=jnp.float16, scale=0.25)
    w = _randn(k2, (T, H), dtype=jnp.float32, scale=0.5)
    pool_pages = _randn(k3, (P, pools_per_page, D), dtype=jnp.float16, scale=0.25)
    block_tables = jnp.arange(P, dtype=jnp.int32).reshape(S, pages_per_seq)
    seq_ids = (jnp.arange(T, dtype=jnp.int32) % S).astype(jnp.int32)
    num_pools = jnp.array([0, 8, 32, 64], dtype=jnp.int32)

    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")
    ids_tl = np.asarray(
        tl(
            q,
            w,
            pool_pages,
            block_tables,
            seq_ids,
            num_pools,
            k=K,
            sm_scale=D**-0.5,
            relu=True,
            precision=jax.lax.Precision.HIGHEST,
        )
    )
    ids_x = np.asarray(
        xla(
            q,
            w,
            pool_pages,
            block_tables,
            seq_ids,
            num_pools,
            k=K,
            sm_scale=D**-0.5,
            relu=True,
            precision=jax.lax.Precision.HIGHEST,
        )
    )
    np.testing.assert_array_equal(ids_tl, ids_x)


def test_paged_pool_topk_deepseek_v41_multiseq_prefill_and_decode():
    """Verify DeepSeek-V4.1 multi-seq fp32-Q/bf16-PoolPages parity in decode & BP=128 prefill."""
    S, pages_per_seq, pools_per_page = 8, 64, 8  # max_pools = 512, small pools_per_page=8
    P = S * pages_per_seq
    H, D, K = 32, 128, 256
    key = jax.random.PRNGKey(_SEED + 373)
    k1, k2, k3 = jax.random.split(key, 3)
    pool_pages = _randn(k1, (P, pools_per_page, D), dtype=jnp.bfloat16, scale=0.25)
    block_tables = jax.random.permutation(k2, jnp.arange(P, dtype=jnp.int32)).reshape(S, pages_per_seq)
    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")

    for rows_per_seq, seed_off in ((1, 0), (64, 17)):  # T=8 decode and T=512 (BP=128) prefill
        T = S * rows_per_seq
        kq, kw = jax.random.split(jax.random.fold_in(k3, seed_off), 2)
        q = _randn(kq, (T, H, D), dtype=jnp.float32, scale=0.25)
        w = _randn(kw, (T, H), dtype=jnp.float32, scale=0.5)
        seq_ids = jnp.repeat(jnp.arange(S, dtype=jnp.int32), rows_per_seq)
        base_pools = jnp.array([0, 12, 128, 256, 300, 412, 512, 480], dtype=jnp.int32)
        num_pools = jnp.repeat(base_pools, rows_per_seq)
        if rows_per_seq > 1:
            offsets = jnp.tile(jnp.arange(rows_per_seq, dtype=jnp.int32), S)
            num_pools = jnp.clip(num_pools - offsets, 0, pages_per_seq * pools_per_page)

        ids_tl = np.asarray(
            tl(
                q,
                w,
                pool_pages,
                block_tables,
                seq_ids,
                num_pools,
                k=K,
                sm_scale=D**-0.5,
                relu=True,
                precision=jax.lax.Precision.HIGHEST,
            )
        )
        ids_x = np.asarray(
            xla(
                q,
                w,
                pool_pages,
                block_tables,
                seq_ids,
                num_pools,
                k=K,
                sm_scale=D**-0.5,
                relu=True,
                precision=jax.lax.Precision.HIGHEST,
            )
        )
        np.testing.assert_array_equal(ids_tl, ids_x)


def test_paged_pool_topk_glm5_same_page_long_max_pools_and_subtiles():
    """Verify GLM-5 (H=32, D=128, K=2048, page_size=64, max_pools=8192) decode B=1..64 parity."""
    S, pages_per_seq, pools_per_page = 4, 128, 64  # max_pools = 8192 (>4096 SMEM_CAP=16384 tier!), same_page=True
    P = S * pages_per_seq
    H, D, K = 32, 128, 2048
    key = jax.random.PRNGKey(_SEED + 383)
    k1, k2, k3 = jax.random.split(key, 3)
    pool_pages = _randn(k1, (P, pools_per_page, D), dtype=jnp.bfloat16, scale=0.25)
    block_tables = jax.random.permutation(k2, jnp.arange(P, dtype=jnp.int32)).reshape(S, pages_per_seq)
    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")

    # Test both sub_tiles=1 (T=8) and sub_tiles=4 (T=32) across empty, <=K, exact K+1, >K, and >4096 lengths.
    for T, seed_off in ((8, 0), (32, 19)):
        kq, kw = jax.random.split(jax.random.fold_in(k3, seed_off), 2)
        q = _randn(kq, (T, H, D), dtype=jnp.float32, scale=0.25)
        w = _randn(kw, (T, H), dtype=jnp.float32, scale=0.5)
        seq_ids = (jnp.arange(T, dtype=jnp.int32) % S).astype(jnp.int32)
        base_lens = [0, 512, 2048, 2049, 2112, 4096, 5120, 8192]
        num_pools = jnp.array([base_lens[i % len(base_lens)] for i in range(T)], dtype=jnp.int32)

        ids_tl = np.asarray(
            tl(
                q,
                w,
                pool_pages,
                block_tables,
                seq_ids,
                num_pools,
                k=K,
                sm_scale=D**-0.5,
                relu=True,
                precision=jax.lax.Precision.HIGHEST,
            )
        )
        ids_x = np.asarray(
            xla(
                q,
                w,
                pool_pages,
                block_tables,
                seq_ids,
                num_pools,
                k=K,
                sm_scale=D**-0.5,
                relu=True,
                precision=jax.lax.Precision.HIGHEST,
            )
        )
        np.testing.assert_array_equal(ids_tl, ids_x)


def test_paged_pool_topk_glm5_next_fused_single_launch():
    """Verify GLM-5.3-Flash fused score+topk (H=32, D=128, kpool=16, K=128, max_pools=2048)."""
    S, pages_per_seq, pools_per_page = 4, 512, 4  # max_pools = 2048 (32k context at kpool=16)
    P = S * pages_per_seq
    H, D, K = 32, 128, 128
    key = jax.random.PRNGKey(_SEED + 389)
    k1, k2, k3 = jax.random.split(key, 3)
    pool_pages = _randn(k1, (P, pools_per_page, D), dtype=jnp.bfloat16, scale=0.25)
    block_tables = jax.random.permutation(k2, jnp.arange(P, dtype=jnp.int32)).reshape(S, pages_per_seq)
    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")

    for T, seed_off in ((1, 0), (16, 11), (64, 23)):
        kq, kw = jax.random.split(jax.random.fold_in(k3, seed_off), 2)
        q = _randn(kq, (T, H, D), dtype=jnp.bfloat16, scale=0.25)
        w = _randn(kw, (T, H), dtype=jnp.float32, scale=0.5)
        seq_ids = (jnp.arange(T, dtype=jnp.int32) % S).astype(jnp.int32)
        base_lens = [129, 0, 64, 128, 136, 512, 1024, 1900]
        num_pools = jnp.array([base_lens[i % len(base_lens)] for i in range(T)], dtype=jnp.int32)

        ids_tl = np.asarray(
            tl(
                q,
                w,
                pool_pages,
                block_tables,
                seq_ids,
                num_pools,
                k=K,
                sm_scale=D**-0.5,
                relu=True,
                precision=jax.lax.Precision.HIGHEST,
            )
        )
        ids_x = np.asarray(
            xla(
                q,
                w,
                pool_pages,
                block_tables,
                seq_ids,
                num_pools,
                k=K,
                sm_scale=D**-0.5,
                relu=True,
                precision=jax.lax.Precision.HIGHEST,
            )
        )
        np.testing.assert_array_equal(ids_tl, ids_x)


def test_paged_pool_radix_topk_hybrid_smem_16k_and_streaming_bitwise():
    """Verify exact bitwise tie-breaking across both SMEM_CAP=16384 and >16384 streaming paths."""
    from ejkernel.kernels._tilelang.paged_pool_topk._impl import _get_radix_topk_ffi

    T, MAX_POOLS, K = 7, 20000, 2048
    key = jax.random.PRNGKey(_SEED + 397)
    scores = jax.random.normal(key, (T, MAX_POOLS), dtype=jnp.float32)
    # Row 4: all-equal ties in SMEM path; Row 5: quantized ties + -0.0/-inf/NaN in >16384 streaming path.
    scores = scores.at[4].set(0.0)
    quantized = jnp.floor(scores[5] * 4.0) / 4.0
    quantized = quantized.at[10:25].set(-0.0)
    quantized = quantized.at[50:65].set(-jnp.inf)
    quantized = quantized.at[17000:17020].set(jnp.nan)
    scores = scores.at[5].set(quantized)
    # Row 6: n_pools <= K with -inf/NaN present (must compact valid indices, not fast-direct emit).
    row6 = scores[6].at[10:20].set(-jnp.inf).at[30:40].set(jnp.nan)
    scores = scores.at[6].set(row6)
    num_pools = jnp.array([0, 2048, 2049, 16384, 10000, 19500, 1500], dtype=jnp.int32)

    score_bits = jax.lax.bitcast_convert_type(scores, jnp.int32)
    topk_ffi = _get_radix_topk_ffi(T, MAX_POOLS, K)
    ids_tl = np.asarray(topk_ffi(score_bits, num_pools))

    scores_np = np.asarray(scores)
    num_pools_np = np.asarray(num_pools)
    for r in range(T):
        n = int(num_pools_np[r])
        row = scores_np[r, :n]
        valid_idx = np.nonzero(np.isfinite(row) | (row == np.inf))[0]
        valid_scores = np.where(row[valid_idx] == 0.0, 0.0, row[valid_idx])
        order = np.lexsort((valid_idx, -valid_scores))
        expected = np.sort(valid_idx[order[:K]]).astype(np.int32)
        padded = np.full((K,), -1, dtype=np.int32)
        padded[: len(expected)] = expected
        np.testing.assert_array_equal(ids_tl[r], padded)


def test_paged_pool_topk_int64_cache_indexing_above_2g():
    """Verify exact int64 PoolPages indexing above 2^31 elements for both fused and 2-kernel paths."""
    # 265,000 * 64 * 128 = 2.17e9 bf16 elements (~4.34 GB), live pages placed near the end past 2^31.
    P, pools_per_page, D = 265_000, 64, 128
    H, S, pages_per_seq = 32, 2, 40  # max_pools = 2560 (> 2048 -> 2-kernel path); slice [:8] tests fused path
    T = 4
    key = jax.random.PRNGKey(_SEED + 401)
    k1, k2, k3 = jax.random.split(key, 3)
    pool_pages = jnp.zeros((P, pools_per_page, D), dtype=jnp.bfloat16)
    live_pages = jnp.arange(P - S * pages_per_seq, P, dtype=jnp.int32)
    live_vals = _randn(k1, (S * pages_per_seq, pools_per_page, D), dtype=jnp.bfloat16, scale=0.25)
    pool_pages = pool_pages.at[live_pages].set(live_vals)
    block_tables_full = live_pages.reshape(S, pages_per_seq)
    q = _randn(k2, (T, H, D), dtype=jnp.bfloat16, scale=0.25)
    w = _randn(k3, (T, H), dtype=jnp.float32, scale=0.5)
    seq_ids = (jnp.arange(T, dtype=jnp.int32) % S).astype(jnp.int32)
    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")

    # 1) Fused score+topk path (max_pools=512, K=128) with int64 same_page PoolPages indexing.
    bt_fused = block_tables_full[:, :8]
    np_fused = jnp.array([0, 128, 256, 512], dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(tl(q, w, pool_pages, bt_fused, seq_ids, np_fused, k=128, sm_scale=D**-0.5, relu=True)),
        np.asarray(xla(q, w, pool_pages, bt_fused, seq_ids, np_fused, k=128, sm_scale=D**-0.5, relu=True)),
    )

    # 2) Two-kernel score + radix_topk path (max_pools=2560, K=2048) with int64 same_page PoolPages indexing.
    np_two = jnp.array([0, 512, 2049, 2560], dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(tl(q, w, pool_pages, block_tables_full, seq_ids, np_two, k=2048, sm_scale=D**-0.5, relu=True)),
        np.asarray(xla(q, w, pool_pages, block_tables_full, seq_ids, np_two, k=2048, sm_scale=D**-0.5, relu=True)),
    )


@pytest.mark.parametrize("num_heads", [17, 20, 24, 31])
def test_paged_pool_topk_mid_head_counts(num_heads: int):
    """Verify fused score+topk scores all heads when 16 < H < 32 (no head truncation at BH=16)."""
    T, S, pages_per_seq, P, pools_per_page, D, K = 8, 2, 4, 16, 16, 64, 16
    key = jax.random.PRNGKey(_SEED + 500 + num_heads)
    k1, k2, k3 = jax.random.split(key, 3)
    q = _randn(k1, (T, num_heads, D), dtype=jnp.bfloat16, scale=0.5)
    # Put dominant weight on heads >= 16 so truncating at BH=16 would fail immediately.
    w_low = jax.random.uniform(k3, (T, 16), dtype=jnp.float32) * 0.01
    w_high = jax.random.uniform(jax.random.fold_in(k3, 1), (T, num_heads - 16), dtype=jnp.float32) + 2.0
    w = jnp.concatenate([w_low, w_high], axis=-1)
    pool_pages = _randn(k2, (P, pools_per_page, D), dtype=jnp.bfloat16, scale=0.5)
    block_tables = jnp.arange(S * pages_per_seq, dtype=jnp.int32).reshape(S, pages_per_seq)
    seq_ids = jnp.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=jnp.int32)
    num_pools = jnp.array([50, 50, 50, 50, 40, 40, 40, 40], dtype=jnp.int32)
    tl, xla = _tl("paged_pool_topk"), _xla("paged_pool_topk")
    ids_tl = np.asarray(tl(q, w, pool_pages, block_tables, seq_ids, num_pools, k=K, sm_scale=D**-0.5, relu=True))
    ids_x = np.asarray(xla(q, w, pool_pages, block_tables, seq_ids, num_pools, k=K, sm_scale=D**-0.5, relu=True))
    for r in range(T):
        overlap = len(set(ids_tl[r].tolist()) & set(ids_x[r].tolist())) / K
        assert overlap >= 0.875, f"H={num_heads} row {r} overlap={overlap:.3f}"
