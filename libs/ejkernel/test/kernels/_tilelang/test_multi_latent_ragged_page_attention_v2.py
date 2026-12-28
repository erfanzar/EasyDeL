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

"""TileLang parity tests for multi_latent_ragged_page_attention_v2."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import (
    _FP16_FWD_TOL,
    _SEED,
    _make_mla_ragged_inputs,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


def test_multi_latent_ragged_page_attention_v2_native():
    args = _make_mla_ragged_inputs(_SEED + 7)
    (
        queries_nope,
        queries_pe,
        keys_values,
        keys_pe,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
    ) = args[:-2]
    kwargs = {
        "softmax_scale": 0.25,
        "sliding_window": 4,
        "logits_soft_cap": 3.0,
        "q_scale": 0.75,
        "k_scale": 1.25,
        "v_scale": 0.9,
        "num_kv_pages_per_block": (1, 1, 2),
        "num_queries_per_block": (8, 8, 16),
    }
    common = (queries_nope, queries_pe, keys_values, keys_pe, kv_lens, block_tables, query_start_loc, distribution)
    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention_v2")(
        common[0], common[1], common[2], common[3], kv_cache.copy(), *common[4:], **kwargs
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention_v2")(
        common[0], common[1], common[2], common[3], kv_cache.copy(), *common[4:], **kwargs
    )
    assert _max_abs(out_tl, out_xla) < 8e-2
    assert _max_abs(cache_tl, cache_xla) < _FP16_FWD_TOL


@pytest.mark.parametrize("num_seqs", [1, 2, 16])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_multi_latent_ragged_page_attention_v2_deepseek_v3_splitk_and_nan_safety(num_seqs: int, dtype):
    """DeepSeek-V3 MLA v2 decode (HQ=128, DN=512, DPE=64, page_size=128, Split-K + NaN-poisoned tail)."""
    total_tokens = num_seqs
    num_q_heads = 128
    nope_dim = 512
    pe_dim = 64
    page_size = 128
    kv_packing = 2
    pages_per_seq = 18
    num_pages = num_seqs * pages_per_seq
    kv_len = 2055
    cache_dim = 512 + 128

    key = jax.random.PRNGKey(_SEED + 521 + num_seqs + (1 if dtype == jnp.float16 else 0))
    ks = jax.random.split(key, 5)
    q_nope = _randn(ks[0], (total_tokens, num_q_heads, nope_dim), dtype=dtype, scale=0.2)
    q_pe = _randn(ks[1], (total_tokens, num_q_heads, pe_dim), dtype=dtype, scale=0.2)
    kv = _randn(ks[2], (total_tokens, nope_dim), dtype=dtype, scale=0.2)
    k_pe = _randn(ks[3], (total_tokens, pe_dim), dtype=dtype, scale=0.2)
    kv_cache = _randn(
        ks[4],
        (num_pages, page_size // kv_packing, kv_packing, cache_dim),
        dtype=dtype,
        scale=0.2,
    )
    # Poison unwritten tail slots beyond kv_len=2055 (page 16 tokens >= 8 and unused page 17)
    # with NaN to verify partial-tile zeroing prevents 0 * NaN contamination.
    kv_cache = kv_cache.at[16::pages_per_seq, 4:, :, :].set(jnp.nan)
    kv_cache = kv_cache.at[17::pages_per_seq, :, :, :].set(jnp.nan)
    kv_lens = jnp.full((num_seqs,), kv_len, dtype=jnp.int32)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32)
    q_start = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    dist = jnp.array([num_seqs, 0, num_seqs], dtype=jnp.int32)
    scale = (nope_dim + pe_dim) ** -0.5

    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention_v2")(
        q_nope,
        q_pe,
        kv,
        k_pe,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        q_start,
        dist,
        softmax_scale=scale,
        num_kv_pages_per_block=(1, 1, 1),
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope,
        q_pe,
        kv,
        k_pe,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        q_start,
        dist,
        softmax_scale=scale,
        num_kv_pages_per_block=(1, 1, 1),
    )
    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < _FP16_FWD_TOL
    valid_c = jnp.isfinite(cache_xla)
    assert _max_abs(jnp.where(valid_c, cache_tl, 0), jnp.where(valid_c, cache_xla, 0)) < _FP16_FWD_TOL


def _make_mla_batch(
    *,
    seed: int,
    q_lens: list[int],
    kv_lens_list: list[int],
    num_q_heads: int,
    nope_dim: int,
    pe_dim: int,
    page_size: int,
    dtype,
    pad_tokens: int = 0,
    extra_seq_slots: int = 0,
    poison_tail: bool = True,
):
    """Build a ragged MLA batch with arbitrary prefill/chunked/decode/padding sequences."""
    num_active = len(q_lens)
    max_num_seqs = num_active + extra_seq_slots
    total_active_tokens = sum(q_lens)
    total_tokens = total_active_tokens + pad_tokens
    kv_packing = 32 // (jnp.dtype(dtype).itemsize * 8)
    nope_pad = ((nope_dim + 127) // 128) * 128
    pe_pad = ((pe_dim + 127) // 128) * 128
    cache_dim = nope_pad + pe_pad
    max_kv = max(kv_lens_list) if kv_lens_list else page_size
    pages_per_seq = (max_kv + page_size - 1) // page_size + 1
    num_pages = max(1, max_num_seqs * pages_per_seq)

    key = jax.random.PRNGKey(seed)
    ks = jax.random.split(key, 5)
    q_nope = _randn(ks[0], (total_tokens, num_q_heads, nope_dim), dtype=dtype, scale=0.2)
    q_pe = _randn(ks[1], (total_tokens, num_q_heads, pe_dim), dtype=dtype, scale=0.2)
    kv = _randn(ks[2], (total_tokens, nope_dim), dtype=dtype, scale=0.2)
    k_pe = _randn(ks[3], (total_tokens, pe_dim), dtype=dtype, scale=0.2)
    kv_cache = _randn(
        ks[4],
        (num_pages, page_size // kv_packing, kv_packing, cache_dim),
        dtype=dtype,
        scale=0.2,
    )

    # Permute physical page table so block lookups are non-trivial.
    perm = jax.random.permutation(jax.random.PRNGKey(seed + 99), num_pages).astype(jnp.int32)
    block_tables_2d = perm.reshape(max_num_seqs, pages_per_seq)

    if poison_tail:
        # Poison unwritten tail slots beyond kv_lens with NaN to guarantee zero 0 * NaN leaks.
        for s in range(num_active):
            kvl = kv_lens_list[s]
            last_lp = kvl // page_size
            last_off = kvl % page_size
            if last_lp < pages_per_seq:
                p_idx = int(block_tables_2d[s, last_lp])
                pack_start = (last_off + kv_packing - 1) // kv_packing
                if pack_start < page_size // kv_packing:
                    kv_cache = kv_cache.at[p_idx, pack_start:, :, :].set(jnp.nan)
            for lp in range(last_lp + 1, pages_per_seq):
                p_idx = int(block_tables_2d[s, lp])
                kv_cache = kv_cache.at[p_idx, :, :, :].set(jnp.nan)

    q_starts = [0]
    for ql in q_lens:
        q_starts.append(q_starts[-1] + ql)
    while len(q_starts) < max_num_seqs + 1:
        q_starts.append(q_starts[-1])

    kv_lens_arr = jnp.array(kv_lens_list + [0] * extra_seq_slots, dtype=jnp.int32)
    block_tables = block_tables_2d.reshape(-1)
    query_start_loc = jnp.array(q_starts, dtype=jnp.int32)
    distribution = jnp.array([0, 0, num_active], dtype=jnp.int32)
    return q_nope, q_pe, kv, k_pe, kv_cache, kv_lens_arr, block_tables, query_start_loc, distribution


@pytest.mark.parametrize("seq_lens", [[256], [512, 300], [2048]])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_multi_latent_ragged_page_attention_v2_deepseek_v3_prefill_parity(seq_lens: list[int], dtype):
    """DeepSeek-V3 Q-blocked prefill (HQ=128, DN=512, DPE=64, page_size=32, causal + NaN-poisoned tail)."""
    nope_dim = 512
    pe_dim = 64
    args = _make_mla_batch(
        seed=_SEED + 601 + sum(seq_lens) + (1 if dtype == jnp.float16 else 0),
        q_lens=seq_lens,
        kv_lens_list=seq_lens,
        num_q_heads=128,
        nope_dim=nope_dim,
        pe_dim=pe_dim,
        page_size=32,
        dtype=dtype,
        extra_seq_slots=2,
        poison_tail=True,
    )
    q_nope, q_pe, kv, k_pe, kv_cache, kv_lens, block_tables, q_start, dist = args
    scale = (nope_dim + pe_dim) ** -0.5

    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    tol = 1.5e-2 if dtype == jnp.bfloat16 else _FP16_FWD_TOL
    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < tol
    valid_c = jnp.isfinite(cache_xla)
    assert _max_abs(jnp.where(valid_c, cache_tl, 0), jnp.where(valid_c, cache_xla, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize("page_size", [32, 128])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_multi_latent_ragged_page_attention_v2_chunked_prefill_and_nan_safety(page_size: int, dtype):
    """Chunked prefill with pre-existing KV history, partial Q-blocks, and NaN-poisoned tail."""
    nope_dim = 512
    pe_dim = 64
    args = _make_mla_batch(
        seed=_SEED + 701 + page_size + (1 if dtype == jnp.float16 else 0),
        q_lens=[128, 77],
        kv_lens_list=[1055, 533],
        num_q_heads=128,
        nope_dim=nope_dim,
        pe_dim=pe_dim,
        page_size=page_size,
        dtype=dtype,
        pad_tokens=19,
        extra_seq_slots=2,
        poison_tail=True,
    )
    q_nope, q_pe, kv, k_pe, kv_cache, kv_lens, block_tables, q_start, dist = args
    scale = (nope_dim + pe_dim) ** -0.5

    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    tol = 1.5e-2 if dtype == jnp.bfloat16 else _FP16_FWD_TOL
    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < tol
    # Verify trailing padding tokens are exact zeros.
    assert float(jnp.abs(out_tl[205:]).max()) == 0.0
    valid_c = jnp.isfinite(cache_xla)
    assert _max_abs(jnp.where(valid_c, cache_tl, 0), jnp.where(valid_c, cache_xla, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_multi_latent_ragged_page_attention_v2_mixed_prefill_decode_and_padding(dtype):
    """Mixed continuous batch (decode + short-spec + pure prefill + chunked prefill + padding)."""
    nope_dim = 512
    pe_dim = 64
    q_lens = [1, 1, 2, 4, 95, 192]
    kv_lens_list = [65, 317, 140, 420, 95, 420]
    args = _make_mla_batch(
        seed=_SEED + 809 + (1 if dtype == jnp.float16 else 0),
        q_lens=q_lens,
        kv_lens_list=kv_lens_list,
        num_q_heads=128,
        nope_dim=nope_dim,
        pe_dim=pe_dim,
        page_size=32,
        dtype=dtype,
        pad_tokens=27,
        extra_seq_slots=4,
        poison_tail=True,
    )
    q_nope, q_pe, kv, k_pe, kv_cache, kv_lens, block_tables, q_start, dist = args
    scale = (nope_dim + pe_dim) ** -0.5

    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    tol = 1.5e-2 if dtype == jnp.bfloat16 else _FP16_FWD_TOL
    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < tol
    active_tokens = sum(q_lens)
    assert float(jnp.abs(out_tl[active_tokens:]).max()) == 0.0
    valid_c = jnp.isfinite(cache_xla)
    assert _max_abs(jnp.where(valid_c, cache_tl, 0), jnp.where(valid_c, cache_xla, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize("num_seqs", [32, 64])
def test_multi_latent_ragged_page_attention_v2_pure_decode_large_batch_hybrid(num_seqs: int):
    """Pure decode with total_tokens >= 16 (B=32, B=64) keeps exact decode parity through hybrid dispatch."""
    nope_dim = 512
    pe_dim = 64
    args = _make_mla_batch(
        seed=_SEED + 911 + num_seqs,
        q_lens=[1] * num_seqs,
        kv_lens_list=[257 + (i * 13) % 192 for i in range(num_seqs)],
        num_q_heads=128,
        nope_dim=nope_dim,
        pe_dim=pe_dim,
        page_size=32,
        dtype=jnp.bfloat16,
        poison_tail=True,
    )
    q_nope, q_pe, kv, k_pe, kv_cache, kv_lens, block_tables, q_start, dist = args
    scale = (nope_dim + pe_dim) ** -0.5

    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < 1.5e-2
    valid_c = jnp.isfinite(cache_xla)
    assert _max_abs(jnp.where(valid_c, cache_tl, 0), jnp.where(valid_c, cache_xla, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize(
    ("sliding_window", "logits_soft_cap", "page_size", "nope_dim", "pe_dim", "num_q_heads"),
    [
        (96, 30.0, 32, 512, 64, 16),  # window > BQ (pipelined interior + leading + trailing) + softcap
        (20, 15.0, 32, 512, 64, 16),  # window < BQ (boundary-only serial path) + softcap
        (None, 25.0, 16, 512, 64, 16),  # non-subpage page_size=16 (vectorized gather path)
        (48, None, 16, 64, 32, 16),  # compact dims (BQ=64, BN=16, threads=128)
    ],
)
def test_multi_latent_ragged_page_attention_v2_prefill_features(
    sliding_window: int | None,
    logits_soft_cap: float | None,
    page_size: int,
    nope_dim: int,
    pe_dim: int,
    num_q_heads: int,
):
    """Prefill parity for sliding_window, logits_soft_cap, q/k/v scales, and non-subpage page sizes."""
    args = _make_mla_batch(
        seed=_SEED + 1021 + page_size + nope_dim + (sliding_window or 0),
        q_lens=[160, 45],
        kv_lens_list=[280, 110],
        num_q_heads=num_q_heads,
        nope_dim=nope_dim,
        pe_dim=pe_dim,
        page_size=page_size,
        dtype=jnp.bfloat16,
        pad_tokens=7,
        extra_seq_slots=1,
        poison_tail=True,
    )
    q_nope, q_pe, kv, k_pe, kv_cache, kv_lens, block_tables, q_start, dist = args
    kwargs = {
        "softmax_scale": (nope_dim + pe_dim) ** -0.5,
        "sliding_window": sliding_window,
        "logits_soft_cap": logits_soft_cap,
        "q_scale": 0.8,
        "k_scale": 1.1,
        "v_scale": 0.9,
    }

    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, **kwargs
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, **kwargs
    )
    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < 2e-2
    assert float(jnp.abs(out_tl[205:]).max()) == 0.0
    valid_c = jnp.isfinite(cache_xla)
    assert _max_abs(jnp.where(valid_c, cache_tl, 0), jnp.where(valid_c, cache_xla, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_multi_latent_ragged_page_attention_v2_int64_large_cache_parity(mode: str):
    """Verify 2-stage pipelined int64 indexing on >2^31-element (>4 GiB) B300-scale KV caches.

    Places active pages at the top of a 120,000-page cache (element offset > INT32_MAX =
    2,147,483,647) to catch any signed 32-bit offset wraparound in kv_write, mla_flash_fwd,
    and mla_prefill_fwd while validating exact parity against a compact XLA reference.
    """
    num_q_heads = 128
    nope_dim = 512
    pe_dim = 64
    page_size = 32
    kv_packing = 2
    cache_dim = 512 + 128  # align_to(nope_dim, 128) + align_to(pe_dim, 128) = 640
    num_pages = 110_000  # 110_000 * 32 * 640 = 2,252,800,000 > INT32_MAX (4.51 GiB bf16)
    pages_per_seq = 18
    q_len = 256 if mode == "prefill" else 1
    kv_len = 519  # 16 full pages + 7 valid tokens on page 16 (NaN tail on 7..31 and page 17)
    high_base = num_pages - pages_per_seq  # pages 109,982..109,999 -> element offset > 2^31

    ks = jax.random.split(jax.random.PRNGKey(_SEED + 1400 + (0 if mode == "prefill" else 1)), 5)
    q_nope = _randn(ks[0], (q_len, num_q_heads, nope_dim), dtype=jnp.bfloat16, scale=0.2)
    q_pe = _randn(ks[1], (q_len, num_q_heads, pe_dim), dtype=jnp.bfloat16, scale=0.2)
    kv = _randn(ks[2], (q_len, nope_dim), dtype=jnp.bfloat16, scale=0.2)
    k_pe = _randn(ks[3], (q_len, pe_dim), dtype=jnp.bfloat16, scale=0.2)

    # Compact 18-page live slice for fast XLA reference, plus NaN poison on unwritten tail.
    live_pages = _randn(ks[4], (pages_per_seq, page_size // kv_packing, kv_packing, cache_dim), jnp.bfloat16, scale=0.2)
    live_pages = live_pages.at[16, 3, 1, :].set(jnp.nan)
    live_pages = live_pages.at[16, 4:, :, :].set(jnp.nan)
    live_pages = live_pages.at[17, :, :, :].set(jnp.nan)

    kv_lens = jnp.array([kv_len], dtype=jnp.int32)
    q_start = jnp.array([0, q_len], dtype=jnp.int32)
    dist = jnp.array([0, 1, 1] if mode == "prefill" else [1, 0, 1], dtype=jnp.int32)
    scale = (nope_dim + pe_dim) ** -0.5

    small_bt = jnp.arange(pages_per_seq, dtype=jnp.int32)
    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, live_pages.copy(), kv_lens, small_bt, q_start, dist, softmax_scale=scale
    )

    big_cache = jnp.zeros((num_pages, page_size // kv_packing, kv_packing, cache_dim), dtype=jnp.bfloat16)
    big_cache = big_cache.at[high_base:].set(live_pages)
    high_bt = jnp.arange(high_base, num_pages, dtype=jnp.int32)

    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, big_cache, kv_lens, high_bt, q_start, dist, softmax_scale=scale
    )
    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < 1.5e-2
    written_slice = cache_tl[high_base:]
    valid_c = jnp.isfinite(cache_xla)
    assert _max_abs(jnp.where(valid_c, written_slice, 0), jnp.where(valid_c, cache_xla, 0)) < _FP16_FWD_TOL


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_multi_latent_ragged_page_attention_v2_write_kv_cache_false_parity(mode: str):
    """Verify ``write_kv_cache=False`` reads pre-written cache without mutating ``kv_cache``."""
    num_q_heads = 128
    nope_dim = 512
    pe_dim = 64
    page_size = 32
    kv_packing = 2
    cache_dim = 640
    num_pages = 32
    pages_per_seq = 12
    q_len = 256 if mode == "prefill" else 1
    kv_len = 300

    ks = jax.random.split(jax.random.PRNGKey(_SEED + 1500 + (0 if mode == "prefill" else 1)), 5)
    q_nope = _randn(ks[0], (q_len, num_q_heads, nope_dim), dtype=jnp.bfloat16, scale=0.2)
    q_pe = _randn(ks[1], (q_len, num_q_heads, pe_dim), dtype=jnp.bfloat16, scale=0.2)
    kv = _randn(ks[2], (q_len, nope_dim), dtype=jnp.bfloat16, scale=0.2)
    k_pe = _randn(ks[3], (q_len, pe_dim), dtype=jnp.bfloat16, scale=0.2)
    init_cache = _randn(ks[4], (num_pages, page_size // kv_packing, kv_packing, cache_dim), jnp.bfloat16, scale=0.2)

    kv_lens = jnp.array([kv_len], dtype=jnp.int32)
    q_start = jnp.array([0, q_len], dtype=jnp.int32)
    dist = jnp.array([0, 1, 1] if mode == "prefill" else [1, 0, 1], dtype=jnp.int32)
    bt = jnp.arange(pages_per_seq, dtype=jnp.int32)
    scale = (nope_dim + pe_dim) ** -0.5

    # Reference: normal fused write + attend.
    out_ref, prewritten_cache = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope, q_pe, kv, k_pe, init_cache.copy(), kv_lens, bt, q_start, dist, softmax_scale=scale
    )

    # Read-only call: pass NaN-poisoned incoming keys to prove no write occurs.
    poison_kv = jnp.full_like(kv, jnp.nan)
    poison_kpe = jnp.full_like(k_pe, jnp.nan)
    snapshot = prewritten_cache.copy()
    out_ro, cache_ro = _tl("multi_latent_ragged_page_attention_v2")(
        q_nope,
        q_pe,
        poison_kv,
        poison_kpe,
        prewritten_cache,
        kv_lens,
        bt,
        q_start,
        dist,
        softmax_scale=scale,
        write_kv_cache=False,
    )
    assert jnp.all(jnp.isfinite(out_ro))
    assert _max_abs(out_ro, out_ref) == 0.0
    assert _max_abs(cache_ro, snapshot) == 0.0
