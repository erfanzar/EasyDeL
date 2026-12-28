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

"""TileLang parity tests for ragged_page_attention_v3."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from ._helpers import (
    _FP16_FWD_TOL,
    _SEED,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


def test_ragged_page_attention_v3_fused_cache_update_native():
    num_seqs = 2
    page_size = 4
    num_pages = 6
    q_heads, kv_heads, head_dim = 4, 2, 32
    head_dim_padded = 128
    kv_packing = 2
    kv_groups = kv_heads * 2 // kv_packing
    query_start_loc = jnp.array([0, 2, 3], dtype=jnp.int32)
    total_tokens = int(query_start_loc[-1])
    kv_lens = jnp.array([5, 3], dtype=jnp.int32)
    block_tables = jnp.array([2, 0, 4, 1, 3, 5], dtype=jnp.int32)
    distribution = jnp.array([0, 0, num_seqs], dtype=jnp.int32)
    key = jax.random.PRNGKey(_SEED)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    queries = _randn(k1, (total_tokens, q_heads, head_dim))
    keys = _randn(k2, (total_tokens, kv_heads, head_dim))
    values = _randn(k3, (total_tokens, kv_heads, head_dim))
    kv_cache = _randn(k4, (num_pages, page_size, kv_groups, kv_packing, head_dim_padded))
    kwargs = {"softmax_scale": 1.0 / math.sqrt(head_dim)}
    out_xla, cache_xla = _xla("ragged_page_attention_v3")(
        queries,
        keys,
        values,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        **kwargs,
    )
    out_tl, cache_tl = _tl("ragged_page_attention_v3")(
        queries,
        keys,
        values,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        **kwargs,
    )
    assert _max_abs(out_tl, out_xla) < 5e-2
    assert _max_abs(cache_tl, cache_xla) < _FP16_FWD_TOL


def test_ragged_page_attention_v3_window_softcap_scales_sinks():
    num_seqs = 2
    page_size = 4
    num_pages = 8
    q_heads, kv_heads, head_dim = 4, 2, 32
    head_dim_padded = 128
    kv_packing = 2
    kv_groups = kv_heads * 2 // kv_packing
    query_start_loc = jnp.array([0, 3, 5], dtype=jnp.int32)
    total_tokens = int(query_start_loc[-1])
    kv_lens = jnp.array([9, 6], dtype=jnp.int32)
    block_tables = jnp.array([6, 1, 4, 0, 3, 7, 2, 5], dtype=jnp.int32)
    distribution = jnp.array([0, 0, num_seqs], dtype=jnp.int32)
    key = jax.random.PRNGKey(_SEED + 2)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    queries = _randn(k1, (total_tokens, q_heads, head_dim))
    keys = _randn(k2, (total_tokens, kv_heads, head_dim))
    values = _randn(k3, (total_tokens, kv_heads, head_dim))
    kv_cache = _randn(k4, (num_pages, page_size, kv_groups, kv_packing, head_dim_padded))
    softmax_aux = jnp.linspace(-0.1, 0.2, q_heads, dtype=jnp.float32)
    kwargs = {
        "softmax_aux": softmax_aux,
        "softmax_scale": 1.0 / math.sqrt(head_dim),
        "sliding_window": 5,
        "logits_soft_cap": 3.0,
        "q_scale": 0.75,
        "k_scale": 1.25,
        "v_scale": 0.5,
        "chunk_prefill_size": 2,
        "num_kv_pages_per_block": 2,
        "num_queries_per_block": 2,
        "vmem_limit_bytes": 1 << 20,
    }
    out_xla, cache_xla = _xla("ragged_page_attention_v3")(
        queries,
        keys,
        values,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        **kwargs,
    )
    out_tl, cache_tl = _tl("ragged_page_attention_v3")(
        queries,
        keys,
        values,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        **kwargs,
    )
    assert _max_abs(out_tl, out_xla) < 7e-2
    assert _max_abs(cache_tl, cache_xla) < _FP16_FWD_TOL


@pytest.mark.parametrize("kv_len", [64, 512, 4096])
def test_ragged_page_attention_v3_same_page_decode_splitk_parity(kv_len: int):
    """Verify high-throughput ``page_size=32, D=128, HQ=32, HKV=2, BF16`` Split-K path."""
    page_size = 32
    q_heads, kv_heads, head_dim = 32, 2, 128
    head_dim_padded = 128
    kv_packing = 2
    kv_groups = (kv_heads * 2 + kv_packing - 1) // kv_packing
    num_seqs = 4
    # Mix exact page-multiples, unaligned tail, and short sequence (< pipe_stages tiles)
    # to cover pipelined interior tiles, trailing serial tiles, and idle splits.
    kv_lens_list = [kv_len, max(37, kv_len - 19), min(kv_len, 64), kv_len]
    pages_per_seq = (max(kv_lens_list) + page_size - 1) // page_size
    num_pages = num_seqs * pages_per_seq

    query_start_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    kv_lens = jnp.array(kv_lens_list, dtype=jnp.int32)
    block_tables = jax.random.permutation(jax.random.PRNGKey(_SEED + 500 + kv_len), num_pages).astype(jnp.int32)
    distribution = jnp.array([num_seqs, 0, num_seqs], dtype=jnp.int32)

    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 600 + kv_len), 4)
    queries = _randn(k1, (num_seqs, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    keys = _randn(k2, (num_seqs, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    values = _randn(k3, (num_seqs, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    kv_cache = _randn(k4, (num_pages, page_size, kv_groups, kv_packing, head_dim_padded), dtype=jnp.bfloat16, scale=0.5)

    kwargs = {"softmax_scale": 1.0 / math.sqrt(head_dim)}
    out_xla, cache_xla = _xla("ragged_page_attention_v3")(
        queries,
        keys,
        values,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        **kwargs,
    )
    out_tl, cache_tl = _tl("ragged_page_attention_v3")(
        queries,
        keys,
        values,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        **kwargs,
    )
    assert bool(jnp.all(jnp.isfinite(out_tl))), f"Non-finite RPA v3 output for kv_len={kv_len}"
    assert _max_abs(out_tl, out_xla) < 3e-2
    assert _max_abs(cache_tl, cache_xla) < 1e-3


def test_ragged_page_attention_v3_same_page_h64_kv_pair_in_head_dim():
    """Verify ``kv_pair_in_head_dim=True`` (``D=64, DP=128, page_size=32, BF16``) pipelined path."""
    page_size = 32
    q_heads, kv_heads, head_dim = 16, 2, 64
    head_dim_padded = 128
    kv_packing = 2
    kv_groups = (kv_heads + kv_packing - 1) // kv_packing
    num_seqs = 3
    kv_lens = jnp.array([512, 275, 64], dtype=jnp.int32)
    pages_per_seq = 16
    num_pages = num_seqs * pages_per_seq
    query_start_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    block_tables = jax.random.permutation(jax.random.PRNGKey(_SEED + 701), num_pages).astype(jnp.int32)
    distribution = jnp.array([num_seqs, 0, num_seqs], dtype=jnp.int32)

    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 702), 4)
    queries = _randn(k1, (num_seqs, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    keys = _randn(k2, (num_seqs, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    values = _randn(k3, (num_seqs, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    kv_cache = _randn(k4, (num_pages, page_size, kv_groups, kv_packing, head_dim_padded), dtype=jnp.bfloat16, scale=0.5)

    kwargs = {
        "softmax_scale": 1.0 / math.sqrt(head_dim),
        "sliding_window": 180,
        "logits_soft_cap": 30.0,
        "softmax_aux": jnp.linspace(-0.2, 0.2, q_heads, dtype=jnp.float32),
        "v_scale": 0.9,
    }
    out_xla, cache_xla = _xla("ragged_page_attention_v3")(
        queries,
        keys,
        values,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        **kwargs,
    )
    out_tl, cache_tl = _tl("ragged_page_attention_v3")(
        queries,
        keys,
        values,
        kv_cache.copy(),
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        **kwargs,
    )
    assert bool(jnp.all(jnp.isfinite(out_tl)))
    assert _max_abs(out_tl, out_xla) < 3e-2
    assert _max_abs(cache_tl, cache_xla) < 1e-3


@pytest.mark.parametrize(("page_size", "head_dim"), [(32, 256), (64, 128)])
def test_ragged_page_attention_v3_int64_large_cache_pipelined_parity(page_size: int, head_dim: int):
    """Verify ``use_int64_cache_idx=True`` keeps ``same_page`` pipelining and exact parity past ``2^31`` elements.

    Places live pages straddling and strictly exceeding the ``2^31`` int32 element
    overflow boundary (``num_pages=68_000``, ``2.228e9`` bf16 elements = 4.46 GB)
    and verifies both grouped decode (including Split-K + unaligned tail) and
    blocked prefill against the XLA reference on the compact live-page subset.
    """
    from ejkernel.kernels._tilelang.ragged_page_attention_v3._impl import (
        _select_grouped_schedule,
        _select_prefill_schedule,
    )

    q_heads, kv_heads = 16, 2
    kv_packing = 2
    kv_groups = kv_heads * 2 // kv_packing
    head_dim_padded = head_dim
    elems_per_page = page_size * kv_groups * kv_packing * head_dim_padded
    boundary_page = (1 << 31) // elems_per_page  # 65536
    num_pages = boundary_page + 2464  # 68000 -> 2.228e9 elements (> 2^31)
    assert num_pages * elems_per_page > (1 << 31)

    _, _, _, decode_stages, _ = _select_grouped_schedule(
        total_tokens=2,
        max_num_seqs=2,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        num_pages=num_pages,
        page_size=page_size,
        pages_per_seq=16,
        kv_groups=kv_groups,
        kv_packing=kv_packing,
        head_dim=head_dim,
        head_dim_padded=head_dim_padded,
        kv_dtype=jnp.bfloat16,
        num_kv_pages_per_block=None,
        num_warps=None,
        num_stages=None,
    )
    _, _, prefill_stages, _ = _select_prefill_schedule(
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        num_pages=num_pages,
        page_size=page_size,
        kv_groups=kv_groups,
        kv_packing=kv_packing,
        head_dim=head_dim,
        head_dim_padded=head_dim_padded,
        kv_dtype=jnp.bfloat16,
        num_warps=None,
        num_stages=None,
    )
    assert decode_stages >= 2
    assert prefill_stages >= 2

    pages_per_seq = 256 // page_size
    num_seqs = 2
    # Live physical pages straddling and strictly above 2^31 elements.
    seq0_pages = [boundary_page - 1 + i * 173 for i in range(pages_per_seq)]
    seq1_pages = [boundary_page + 1200 + i * 131 for i in range(pages_per_seq)]
    live_pages = jnp.array(seq0_pages + seq1_pages, dtype=jnp.int32)
    assert int(live_pages[-1]) < num_pages
    assert int(live_pages[1]) * elems_per_page >= (1 << 31)

    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(jax.random.PRNGKey(_SEED + 900 + page_size), 7)
    compact_init = _randn(
        k1, (len(seq0_pages) + len(seq1_pages), page_size, kv_groups, kv_packing, head_dim_padded), dtype=jnp.bfloat16
    )
    big_cache = jnp.zeros((num_pages, page_size, kv_groups, kv_packing, head_dim_padded), dtype=jnp.bfloat16)
    big_cache = big_cache.at[live_pages].set(compact_init)

    scale = 1.0 / math.sqrt(head_dim)

    # 1) Decode (2 seqs: exact page multiple + unaligned tail -> exercises T.Pipelined + rem_iters).
    kv_lens_dec = jnp.array([256, 173], dtype=jnp.int32)
    qsl_dec = jnp.array([0, 1, 2], dtype=jnp.int32)
    dist_dec = jnp.array([2, 0, 2], dtype=jnp.int32)
    q_dec = _randn(k2, (2, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    k_dec = _randn(k3, (2, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    v_dec = _randn(k4, (2, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    compact_bt = jnp.arange(num_seqs * pages_per_seq, dtype=jnp.int32)

    out_xla_d, cache_xla_d = _xla("ragged_page_attention_v3")(
        q_dec, k_dec, v_dec, compact_init, kv_lens_dec, compact_bt, qsl_dec, dist_dec, softmax_scale=scale
    )
    out_tl_d, cache_tl_d = _tl("ragged_page_attention_v3")(
        q_dec, k_dec, v_dec, big_cache, kv_lens_dec, live_pages, qsl_dec, dist_dec, softmax_scale=scale
    )
    assert bool(jnp.all(jnp.isfinite(out_tl_d)))
    assert _max_abs(out_tl_d, out_xla_d) < 3e-2
    assert _max_abs(cache_tl_d[live_pages], cache_xla_d) < 1e-3

    # 2) Prefill (1 seq, 256 tokens -> exercises rpa_v3_prefill_fwd 2-stage T.Pipelined past 2^31).
    pre_pages = jnp.array(seq1_pages, dtype=jnp.int32)
    compact_pre_bt = jnp.arange(pages_per_seq, dtype=jnp.int32)
    kv_lens_pre = jnp.array([256], dtype=jnp.int32)
    qsl_pre = jnp.array([0, 256], dtype=jnp.int32)
    dist_pre = jnp.array([0, 0, 1], dtype=jnp.int32)
    q_pre = _randn(k5, (256, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    k_pre = _randn(k6, (256, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    v_pre = _randn(k7, (256, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)

    compact_pre_init = jnp.zeros((pages_per_seq, page_size, kv_groups, kv_packing, head_dim_padded), dtype=jnp.bfloat16)
    out_xla_p, cache_xla_p = _xla("ragged_page_attention_v3")(
        q_pre, k_pre, v_pre, compact_pre_init, kv_lens_pre, compact_pre_bt, qsl_pre, dist_pre, softmax_scale=scale
    )
    out_tl_p, cache_tl_p = _tl("ragged_page_attention_v3")(
        q_pre, k_pre, v_pre, cache_tl_d, kv_lens_pre, pre_pages, qsl_pre, dist_pre, softmax_scale=scale
    )
    assert bool(jnp.all(jnp.isfinite(out_tl_p)))
    assert _max_abs(out_tl_p, out_xla_p) < 3e-2
    assert _max_abs(cache_tl_p[pre_pages], cache_xla_p) < 1e-3
