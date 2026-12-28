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

"""TileLang parity tests for sparse_multi_latent_ragged_page_attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla


@pytest.mark.parametrize(
    ("chunk_size", "page_size", "pe_dim", "num_q_heads"),
    [
        (1, 64, 64, 32),
        (16, 64, 64, 32),
        (16, 128, 128, 64),
    ],
)
def test_sparse_mla_ragged_page_attention_parity(chunk_size: int, page_size: int, pe_dim: int, num_q_heads: int):
    num_seqs = 2
    q_len = 8
    total_tokens = num_seqs * q_len
    nope_dim = 512
    kv_packing = 2
    pages_per_seq = 4 if page_size == 128 else 8
    num_pages = num_seqs * pages_per_seq
    kv_len = 256
    num_selected = 16 if chunk_size == 16 else 64

    key = jax.random.PRNGKey(_SEED + 341 + chunk_size + page_size)
    ks = jax.random.split(key, 6)
    q_nope = _randn(ks[0], (total_tokens, num_q_heads, nope_dim), dtype=jnp.bfloat16, scale=0.25)
    q_pe = _randn(ks[1], (total_tokens, num_q_heads, pe_dim), dtype=jnp.bfloat16, scale=0.25)
    kv = _randn(ks[2], (total_tokens, nope_dim), dtype=jnp.bfloat16, scale=0.25)
    k_pe = _randn(ks[3], (total_tokens, pe_dim), dtype=jnp.bfloat16, scale=0.25)
    nope_aligned = ((nope_dim + 127) // 128) * 128
    pe_aligned = ((pe_dim + 127) // 128) * 128
    kv_cache = _randn(
        ks[4],
        (num_pages, page_size // kv_packing, kv_packing, nope_aligned + pe_aligned),
        dtype=jnp.bfloat16,
        scale=0.25,
    )
    kv_lens = jnp.full((num_seqs,), kv_len, dtype=jnp.int32)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32)
    q_start = jnp.array([0, q_len, total_tokens], dtype=jnp.int32)
    dist = jnp.array([0, 0, num_seqs], dtype=jnp.int32)
    max_units = max(1, (kv_len - q_len) // chunk_size)
    selected = jax.random.randint(ks[5], (total_tokens, num_selected), 0, max_units, dtype=jnp.int32)
    if chunk_size == 16:
        # Exercise -1 padding slots alongside live selected pools (GLM-5.3-Flash serving layout).
        selected = selected.at[:, num_selected // 2 :].set(-1)

    tl = _tl("sparse_multi_latent_ragged_page_attention")
    xla = _xla("sparse_multi_latent_ragged_page_attention")
    o_tl, c_tl = tl(
        q_nope, q_pe, kv, k_pe, kv_cache, kv_lens, block_tables, q_start, dist, selected, chunk_size=chunk_size
    )
    o_x, c_x = xla(
        q_nope, q_pe, kv, k_pe, kv_cache, kv_lens, block_tables, q_start, dist, selected, chunk_size=chunk_size
    )
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    assert _max_abs(c_tl, c_x) < _FP16_FWD_TOL


@pytest.mark.parametrize("num_seqs", [1, 4, 16, 64])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_sparse_mla_glm5_next_pooled_decode_and_nan_safety(num_seqs: int, dtype):
    """GLM-5.3-Flash Pooled-MLA decode (chunk_size=16, page_size=128, HQ=64, zero PE, partial tail + NaN slots)."""
    total_tokens = num_seqs
    num_q_heads = 64
    nope_dim = 512
    pe_dim = 128
    page_size = 128
    chunk_size = 16
    kv_packing = 2
    pages_per_seq = 18  # 2304 tokens capacity (> 2048)
    num_pages = num_seqs * pages_per_seq
    kv_len = 2055  # partial incomplete tail pool (7 tokens in pool 128)
    num_selected = 129  # 128 selected pools + 1 incomplete tail pool

    key = jax.random.PRNGKey(_SEED + 391 + num_seqs + (1 if dtype == jnp.float16 else 0))
    ks = jax.random.split(key, 5)
    q_nope = _randn(ks[0], (total_tokens, num_q_heads, nope_dim), dtype=dtype, scale=0.2)
    q_pe = jnp.zeros((total_tokens, num_q_heads, pe_dim), dtype=dtype)
    kv = _randn(ks[1], (total_tokens, nope_dim), dtype=dtype, scale=0.2)
    k_pe = jnp.zeros((total_tokens, pe_dim), dtype=dtype)
    kv_cache = _randn(
        ks[2],
        (num_pages, page_size // kv_packing, kv_packing, nope_dim + pe_dim),
        dtype=dtype,
        scale=0.2,
    )
    # Poison ONLY out-of-range tail slots on page 16+ (tokens >= kv_len=2055:
    # slot 7 at (3, 1), slots 8..127 at 4:, and all of page 17) to ensure
    # partial-pool zeroing prevents 0 * NaN without corrupting valid pages 0..15.
    kv_cache = kv_cache.at[16::pages_per_seq, 3, 1, :].set(jnp.nan)
    kv_cache = kv_cache.at[16::pages_per_seq, 4:, :, :].set(jnp.nan)
    kv_cache = kv_cache.at[17::pages_per_seq, :, :, :].set(jnp.nan)
    kv_lens = jnp.full((num_seqs,), kv_len, dtype=jnp.int32)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32)
    q_start = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    dist = jnp.array([num_seqs, 0, num_seqs], dtype=jnp.int32)
    # 128 unique complete pools (0..127) + incomplete tail pool 128, with some -1 slots on row 0
    pools = jnp.broadcast_to(jnp.arange(num_selected, dtype=jnp.int32)[None, :], (total_tokens, num_selected))
    pools = pools.at[0, 64:96].set(-1)

    tl = _tl("sparse_multi_latent_ragged_page_attention")
    xla = _xla("sparse_multi_latent_ragged_page_attention")
    o_tl, c_tl = tl(
        q_nope,
        q_pe,
        kv,
        k_pe,
        kv_cache,
        kv_lens,
        block_tables,
        q_start,
        dist,
        pools,
        chunk_size=chunk_size,
        softmax_scale=256.0**-0.5,
    )
    o_x, c_x = xla(
        q_nope,
        q_pe,
        kv,
        k_pe,
        kv_cache,
        kv_lens,
        block_tables,
        q_start,
        dist,
        pools,
        chunk_size=chunk_size,
        softmax_scale=256.0**-0.5,
    )
    assert jnp.all(jnp.isfinite(o_tl))
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    valid_c = jnp.isfinite(c_x)
    assert _max_abs(jnp.where(valid_c, c_tl, 0), jnp.where(valid_c, c_x, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize("num_seqs", [1, 4, 8, 32])
@pytest.mark.parametrize("num_selected", [128, 129])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_sparse_mla_glm5_next_text_dpe0_ps32_pooled_decode(num_seqs: int, num_selected: int, dtype):
    """Exact glm5_next_text shape (HQ=64, DN=512, DPE=0, page_size=32, chunk_size=16, width=128/129).

    Exercises the pooled ``two_pools_per_step`` path with even and odd ``width``,
    mixed ``-1`` / dead-half / out-of-range pool slots, partial causal tail,
    sliding window, and NaN poison in unreferenced cache pages.
    """
    total_tokens = num_seqs
    num_q_heads = 64
    nope_dim = 512
    pe_dim = 0
    page_size = 32
    chunk_size = 16
    kv_packing = 2
    pages_per_seq = 68  # 2176 tokens capacity
    num_pages = num_seqs * pages_per_seq
    kv_len = 2055  # 128 complete 16-token pools + 7-token partial tail pool 128

    key = jax.random.PRNGKey(_SEED + 431 + num_seqs * 7 + num_selected + (1 if dtype == jnp.float16 else 0))
    ks = jax.random.split(key, 4)
    q_nope = _randn(ks[0], (total_tokens, num_q_heads, nope_dim), dtype=dtype, scale=0.2)
    q_pe = jnp.empty((total_tokens, num_q_heads, pe_dim), dtype=dtype)
    kv = _randn(ks[1], (total_tokens, nope_dim), dtype=dtype, scale=0.2)
    k_pe = jnp.empty((total_tokens, pe_dim), dtype=dtype)
    kv_cache = _randn(
        ks[2],
        (num_pages, page_size // kv_packing, kv_packing, nope_dim),
        dtype=dtype,
        scale=0.2,
    )
    # Permute physical page tables and poison unwritten tail slots (>= kv_len=2055,
    # i.e. logical page 64 tokens 7..31 and logical pages 65..67) with NaN.
    perm = jax.random.permutation(ks[3], num_pages).astype(jnp.int32)
    bt_2d = perm.reshape(num_seqs, pages_per_seq)
    for s in range(num_seqs):
        p_tail = int(bt_2d[s, 64])
        kv_cache = kv_cache.at[p_tail, 3, 1, :].set(jnp.nan)
        kv_cache = kv_cache.at[p_tail, 4:, :, :].set(jnp.nan)
        for lp in range(65, pages_per_seq):
            kv_cache = kv_cache.at[int(bt_2d[s, lp]), :, :, :].set(jnp.nan)

    kv_lens = jnp.full((num_seqs,), kv_len, dtype=jnp.int32)
    block_tables = bt_2d.reshape(-1)
    q_start = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    dist = jnp.array([num_seqs, 0, num_seqs], dtype=jnp.int32)

    # Mix complete pools, incomplete tail pool 128, -1 dead half-pools, and an out-of-range pool id.
    base_pools = jnp.arange(num_selected, dtype=jnp.int32)
    pools = jnp.broadcast_to(base_pools[None, :], (total_tokens, num_selected))
    pools = pools.at[0, 1].set(-1)  # half 1 dead, half 0 live
    pools = pools.at[0, 2].set(-1)  # half 0 dead, half 1 live
    pools = pools.at[0, 4:6].set(-1)  # both halves dead (full tile early-skip)
    pools = pools.at[0, 8].set(pages_per_seq * 2 + 5)  # out-of-range pool id
    if num_selected == 128:
        pools = pools.at[:, 127].set(128)  # include incomplete tail pool 128 (NaN tail test)

    tl = _tl("sparse_multi_latent_ragged_page_attention")
    xla = _xla("sparse_multi_latent_ragged_page_attention")
    o_tl, c_tl = tl(
        q_nope,
        q_pe,
        kv,
        k_pe,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        q_start,
        dist,
        pools,
        chunk_size=chunk_size,
        softmax_scale=256.0**-0.5,
    )
    o_x, c_x = xla(
        q_nope,
        q_pe,
        kv,
        k_pe,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        q_start,
        dist,
        pools,
        chunk_size=chunk_size,
        softmax_scale=256.0**-0.5,
    )
    assert jnp.all(jnp.isfinite(o_tl))
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    valid_c = jnp.isfinite(c_x)
    assert _max_abs(jnp.where(valid_c, c_tl, 0), jnp.where(valid_c, c_x, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize(("chunk_size", "pe_dim"), [(16, 0), (32, 64)])
def test_sparse_mla_int64_large_cache_parity(chunk_size: int, pe_dim: int):
    """Verify int64 >2^31-element cache indexing on CS=16 two_pools_per_step and CS=32 single_subpage."""
    num_q_heads = 64
    nope_dim = 512
    page_size = 32
    kv_packing = 2
    cache_dim = 512 if pe_dim == 0 else (512 + 128)  # align_to(nope_dim, 128) + align_to(pe_dim, 128)
    num_pages = 135_000 if pe_dim == 0 else 110_000  # > 2.2e9 elements > INT32_MAX
    pages_per_seq = 18
    kv_len = 519
    high_base = num_pages - pages_per_seq

    ks = jax.random.split(jax.random.PRNGKey(_SEED + 1600 + chunk_size), 5)
    q_nope = _randn(ks[0], (1, num_q_heads, nope_dim), jnp.bfloat16, scale=0.15)
    q_pe = (
        jnp.zeros((1, num_q_heads, 0), jnp.bfloat16)
        if pe_dim == 0
        else _randn(ks[1], (1, num_q_heads, pe_dim), jnp.bfloat16, scale=0.15)
    )
    kv = _randn(ks[2], (1, nope_dim), jnp.bfloat16, scale=0.15)
    k_pe = jnp.zeros((1, 0), jnp.bfloat16) if pe_dim == 0 else _randn(ks[3], (1, pe_dim), jnp.bfloat16, scale=0.15)

    live_pages = _randn(ks[4], (pages_per_seq, page_size // kv_packing, kv_packing, cache_dim), jnp.bfloat16, scale=0.15)
    live_pages = live_pages.at[16, 3, 1, :].set(jnp.nan)
    live_pages = live_pages.at[16, 4:, :, :].set(jnp.nan)
    live_pages = live_pages.at[17, :, :, :].set(jnp.nan)

    kv_lens = jnp.array([kv_len], dtype=jnp.int32)
    q_start = jnp.array([0, 1], dtype=jnp.int32)
    dist = jnp.array([1, 0, 1], dtype=jnp.int32)
    num_pools = (kv_len + chunk_size - 1) // chunk_size
    pools = jnp.arange(num_pools, dtype=jnp.int32)[None, :]
    scale = (nope_dim + pe_dim) ** -0.5

    small_bt = jnp.arange(pages_per_seq, dtype=jnp.int32)
    o_x, c_x = _xla("sparse_multi_latent_ragged_page_attention")(
        q_nope,
        q_pe,
        kv,
        k_pe,
        live_pages.copy(),
        kv_lens,
        small_bt,
        q_start,
        dist,
        pools,
        chunk_size=chunk_size,
        softmax_scale=scale,
    )

    big_cache = jnp.zeros((num_pages, page_size // kv_packing, kv_packing, cache_dim), dtype=jnp.bfloat16)
    big_cache = big_cache.at[high_base:].set(live_pages)
    high_bt = jnp.arange(high_base, num_pages, dtype=jnp.int32)

    o_tl, c_tl = _tl("sparse_multi_latent_ragged_page_attention")(
        q_nope,
        q_pe,
        kv,
        k_pe,
        big_cache,
        kv_lens,
        high_bt,
        q_start,
        dist,
        pools,
        chunk_size=chunk_size,
        softmax_scale=scale,
    )
    assert jnp.all(jnp.isfinite(o_tl))
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    valid_c = jnp.isfinite(c_x)
    assert _max_abs(jnp.where(valid_c, c_tl[high_base:], 0), jnp.where(valid_c, c_x, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize(("chunk_size", "pe_dim"), [(1, 64), (16, 0), (32, 64)])
def test_sparse_mla_write_kv_cache_false_parity(chunk_size: int, pe_dim: int):
    """Verify ``write_kv_cache=False`` on TileLang sparse MLA reads pre-written KV without mutating cache."""
    num_q_heads = 64
    nope_dim = 512
    page_size = 32
    kv_packing = 2
    cache_dim = 512 if pe_dim == 0 else 640
    num_pages = 32
    pages_per_seq = 12
    kv_len = 300

    ks = jax.random.split(jax.random.PRNGKey(_SEED + 1700 + chunk_size), 5)
    q_nope = _randn(ks[0], (4, num_q_heads, nope_dim), jnp.bfloat16, scale=0.15)
    q_pe = (
        jnp.zeros((4, num_q_heads, 0), jnp.bfloat16)
        if pe_dim == 0
        else _randn(ks[1], (4, num_q_heads, pe_dim), jnp.bfloat16, scale=0.15)
    )
    kv = _randn(ks[2], (4, nope_dim), jnp.bfloat16, scale=0.15)
    k_pe = jnp.zeros((4, 0), jnp.bfloat16) if pe_dim == 0 else _randn(ks[3], (4, pe_dim), jnp.bfloat16, scale=0.15)
    init_cache = _randn(ks[4], (num_pages, page_size // kv_packing, kv_packing, cache_dim), jnp.bfloat16, scale=0.15)

    kv_lens = jnp.array([kv_len], dtype=jnp.int32)
    q_start = jnp.array([0, 4], dtype=jnp.int32)
    dist = jnp.array([0, 1, 1], dtype=jnp.int32)
    bt = jnp.arange(pages_per_seq, dtype=jnp.int32)
    width = 16
    sel = jnp.broadcast_to(jnp.arange(width, dtype=jnp.int32)[None, :], (4, width))
    scale = (nope_dim + pe_dim) ** -0.5

    out_ref, prewritten_cache = _tl("sparse_multi_latent_ragged_page_attention")(
        q_nope,
        q_pe,
        kv,
        k_pe,
        init_cache.copy(),
        kv_lens,
        bt,
        q_start,
        dist,
        sel,
        chunk_size=chunk_size,
        softmax_scale=scale,
    )

    poison_kv = jnp.full_like(kv, jnp.nan)
    poison_kpe = jnp.full_like(k_pe, jnp.nan)
    snapshot = prewritten_cache.copy()
    out_ro, cache_ro = _tl("sparse_multi_latent_ragged_page_attention")(
        q_nope,
        q_pe,
        poison_kv,
        poison_kpe,
        prewritten_cache,
        kv_lens,
        bt,
        q_start,
        dist,
        sel,
        chunk_size=chunk_size,
        softmax_scale=scale,
        write_kv_cache=False,
    )
    assert jnp.all(jnp.isfinite(out_ro))
    assert _max_abs(out_ro, out_ref) == 0.0
    assert _max_abs(cache_ro, snapshot) == 0.0


@pytest.mark.parametrize("batch", [1, 4, 8])
def test_sparse_mla_glm_moe_dsa_pipelined_compaction_and_splitk_parity(batch: int):
    """Verify GLM-5 token-level 2-stage pipelined compaction + high-occupancy Split-K parity vs XLA.

    Covers ``HQ=64, DN=512, DPE=64, chunk_size=1, width=2048`` with scattered ``-1``
    holes, mixed causal lengths across sequences, and NaN poison in unreferenced pages.
    """
    num_q_heads = 64
    nope_dim = 512
    pe_dim = 64
    page_size = 32
    kv_packing = 2
    cache_dim = 640
    pages_per_seq = 80  # 2560 capacity
    num_pages = batch * pages_per_seq + 8
    width = 2048

    ks = jax.random.split(jax.random.PRNGKey(_SEED + 1800 + batch), 6)
    q_nope = _randn(ks[0], (batch, num_q_heads, nope_dim), jnp.bfloat16, scale=0.15)
    q_pe = _randn(ks[1], (batch, num_q_heads, pe_dim), jnp.bfloat16, scale=0.15)
    kv = _randn(ks[2], (batch, nope_dim), jnp.bfloat16, scale=0.15)
    k_pe = _randn(ks[3], (batch, pe_dim), jnp.bfloat16, scale=0.15)
    cache = _randn(ks[4], (num_pages, page_size // kv_packing, kv_packing, cache_dim), jnp.bfloat16, scale=0.15)
    # Poison unused tail pages with NaNs to verify compaction/masking never reads them.
    cache = cache.at[batch * pages_per_seq :].set(jnp.nan)

    kv_lens = jnp.array([2100 + (i * 53) % 400 for i in range(batch)], dtype=jnp.int32)
    q_start = jnp.arange(batch + 1, dtype=jnp.int32)
    dist = jnp.array([batch, 0, batch], dtype=jnp.int32)
    bt = jnp.arange(batch * pages_per_seq, dtype=jnp.int32)

    # Scatter unique valid token indices interspersed with -1 holes to exercise compaction + remainder.
    base_sel = jnp.arange(width, dtype=jnp.int32)[None, :]
    hole_mask = ((base_sel + jnp.arange(batch, dtype=jnp.int32)[:, None]) % 17) == 0
    sel = jnp.where(hole_mask, jnp.int32(-1), base_sel)
    scale = (nope_dim + pe_dim) ** -0.5

    o_x, c_x = _xla("sparse_multi_latent_ragged_page_attention")(
        q_nope, q_pe, kv, k_pe, cache.copy(), kv_lens, bt, q_start, dist, sel, chunk_size=1, softmax_scale=scale
    )
    o_tl, c_tl = _tl("sparse_multi_latent_ragged_page_attention")(
        q_nope, q_pe, kv, k_pe, cache.copy(), kv_lens, bt, q_start, dist, sel, chunk_size=1, softmax_scale=scale
    )
    assert jnp.all(jnp.isfinite(o_tl))
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    valid_c = jnp.isfinite(c_x)
    assert _max_abs(jnp.where(valid_c, c_tl, 0), jnp.where(valid_c, c_x, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize("batch", [1, 4, 8])
def test_sparse_mla_glm5_next_pipelined_two_pools_parity(batch: int):
    """Verify GLM-5.3-Flash ``CS=16, BK=32`` 2-stage pipelined compaction (odd full + partial tail + holes)."""
    num_q_heads = 64
    nope_dim = 512
    page_size = 32
    kv_packing = 2
    cache_dim = 512
    pages_per_seq = 80
    num_pages = batch * pages_per_seq + 4
    width = 128

    ks = jax.random.split(jax.random.PRNGKey(_SEED + 1900 + batch), 5)
    q_nope = _randn(ks[0], (batch, num_q_heads, nope_dim), jnp.bfloat16, scale=0.15)
    q_pe = jnp.zeros((batch, num_q_heads, 0), jnp.bfloat16)
    kv = _randn(ks[1], (batch, nope_dim), jnp.bfloat16, scale=0.15)
    k_pe = jnp.zeros((batch, 0), jnp.bfloat16)
    cache = _randn(ks[2], (num_pages, page_size // kv_packing, kv_packing, cache_dim), jnp.bfloat16, scale=0.15)
    cache = cache.at[batch * pages_per_seq :].set(jnp.nan)

    # Non-multiple-of-16 lengths create partial causal tail pools; odd live counts exercise odd-full handling.
    kv_lens = jnp.array([1500 + 7 + (i * 19) % 500 for i in range(batch)], dtype=jnp.int32)
    q_start = jnp.arange(batch + 1, dtype=jnp.int32)
    dist = jnp.array([batch, 0, batch], dtype=jnp.int32)
    bt = jnp.arange(batch * pages_per_seq, dtype=jnp.int32)

    base_pools = jnp.arange(width, dtype=jnp.int32)[None, :]
    hole_mask = ((base_pools + jnp.arange(batch, dtype=jnp.int32)[:, None]) % 13) == 0
    sel = jnp.where(hole_mask, jnp.int32(-1), base_pools)
    scale = nope_dim**-0.5

    o_x, c_x = _xla("sparse_multi_latent_ragged_page_attention")(
        q_nope, q_pe, kv, k_pe, cache.copy(), kv_lens, bt, q_start, dist, sel, chunk_size=16, softmax_scale=scale
    )
    o_tl, c_tl = _tl("sparse_multi_latent_ragged_page_attention")(
        q_nope, q_pe, kv, k_pe, cache.copy(), kv_lens, bt, q_start, dist, sel, chunk_size=16, softmax_scale=scale
    )
    assert jnp.all(jnp.isfinite(o_tl))
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    valid_c = jnp.isfinite(c_x)
    assert _max_abs(jnp.where(valid_c, c_tl, 0), jnp.where(valid_c, c_x, 0)) < _FP16_FWD_TOL
