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

"""TileLang parity tests for unified_attention."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from ._helpers import (
    _SEED,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


def test_unified_attention_paged_ragged_features_native():
    block_size = 4
    num_blocks = 7
    q_heads, kv_heads, head_dim = 4, 2, 32
    query_start_loc = jnp.array([0, 3, 5], dtype=jnp.int32)
    total_tokens = int(query_start_loc[-1])
    kv_lens = jnp.array([7, 5], dtype=jnp.int32)
    block_tables = jnp.array([[4, 1, 6], [2, 5, 0]], dtype=jnp.int32)
    key = jax.random.PRNGKey(_SEED + 5)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    queries = _randn(k1, (total_tokens, q_heads, head_dim))
    key_cache = _randn(k2, (num_blocks, block_size, kv_heads, head_dim))
    value_cache = _randn(k3, (num_blocks, block_size, kv_heads, head_dim))
    qq_bias = _randn(k4, (4, 4), dtype=jnp.float16, scale=0.02)
    kwargs = {
        "alibi_slopes": jnp.linspace(0.0, 0.03, q_heads, dtype=jnp.float32),
        "qq_bias": qq_bias,
        "softmax_aux": jnp.linspace(-0.1, 0.1, q_heads, dtype=jnp.float32),
        "softmax_scale": 1.0 / math.sqrt(head_dim),
        "sliding_window": 5,
        "logits_soft_cap": 3.0,
    }
    out_xla = _xla("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        **kwargs,
    )
    out_tl = _tl("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        **kwargs,
    )
    assert _max_abs(out_tl, out_xla) < 6e-2


@pytest.mark.parametrize("kv_len", [64, 512, 4096])
@pytest.mark.parametrize("num_par_softmax_segments", [1, None, 8])
def test_unified_attention_same_page_decode_parity(kv_len: int, num_par_softmax_segments: int | None):
    """Verify ``same_page_tcopy=True`` (``page_size=32, D=128, HQ=32, HKV=2, BF16``).

    Exercises single-split, adaptive Split-K, and explicit Split-K including
    ``n_iters < pipe_stages`` and idle splits (``kv_len=64, segments=8``).
    """
    block_size = 32
    q_heads, kv_heads, head_dim = 32, 2, 128
    num_seqs = 4
    # Include both exact page multiples and an unaligned tail sequence to exercise
    # the pipelined interior path alongside leading/trailing masked serial tiles.
    kv_lens_list = [kv_len, max(37, kv_len - 19), min(kv_len, 64), kv_len]
    max_blocks_per_seq = (max(kv_lens_list) + block_size - 1) // block_size
    num_blocks = num_seqs * max_blocks_per_seq

    query_start_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    kv_lens = jnp.array(kv_lens_list, dtype=jnp.int32)
    # Scrambled physical page permutation to stress indirect page-table lookups.
    perm = jax.random.permutation(jax.random.PRNGKey(_SEED + kv_len), num_blocks).astype(jnp.int32)
    block_tables = perm.reshape(num_seqs, max_blocks_per_seq)

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 100 + kv_len), 3)
    queries = _randn(k1, (num_seqs, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    key_cache = _randn(k2, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    value_cache = _randn(k3, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)

    scale = 1.0 / math.sqrt(head_dim)
    out_xla = _xla("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        softmax_scale=scale,
    )
    out_tl = _tl("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        softmax_scale=scale,
        num_par_softmax_segments=num_par_softmax_segments,
    )
    assert bool(jnp.all(jnp.isfinite(out_tl))), f"Non-finite output for kv_len={kv_len}, segs={num_par_softmax_segments}"
    assert _max_abs(out_tl, out_xla) < 3e-2


def test_unified_attention_same_page_decode_window_softcap_sinks():
    """Verify sliding window, softcap, and sinks on the ``same_page_tcopy=True`` Split-K path."""
    block_size = 32
    q_heads, kv_heads, head_dim = 32, 2, 128
    num_seqs = 3
    kv_lens = jnp.array([512, 311, 77], dtype=jnp.int32)
    max_blocks_per_seq = 16
    num_blocks = num_seqs * max_blocks_per_seq
    query_start_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    block_tables = (
        jax.random.permutation(jax.random.PRNGKey(_SEED + 311), num_blocks)
        .astype(jnp.int32)
        .reshape(num_seqs, max_blocks_per_seq)
    )

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 312), 3)
    queries = _randn(k1, (num_seqs, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    key_cache = _randn(k2, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    value_cache = _randn(k3, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    sinks = jnp.linspace(-0.2, 0.2, q_heads, dtype=jnp.float32)

    kwargs = {
        "softmax_aux": sinks,
        "softmax_scale": 1.0 / math.sqrt(head_dim),
        "sliding_window": 200,
        "logits_soft_cap": 30.0,
    }
    out_xla = _xla("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        **kwargs,
    )
    out_tl = _tl("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        num_par_softmax_segments=8,
        **kwargs,
    )
    assert bool(jnp.all(jnp.isfinite(out_tl)))
    assert _max_abs(out_tl, out_xla) < 3e-2


def test_unified_attention_same_page_prefill_parity():
    """Verify ``same_page_tcopy=True`` blocked prefill for both pipelined and short sequences."""
    block_size = 32
    q_heads, kv_heads, head_dim = 32, 2, 128
    num_seqs = 2
    query_start_loc = jnp.array([0, 140, 185], dtype=jnp.int32)
    total_tokens = int(query_start_loc[-1])
    kv_lens = jnp.array([256, 45], dtype=jnp.int32)
    max_blocks_per_seq = 8
    num_blocks = num_seqs * max_blocks_per_seq
    block_tables = (
        jax.random.permutation(jax.random.PRNGKey(_SEED + 401), num_blocks)
        .astype(jnp.int32)
        .reshape(num_seqs, max_blocks_per_seq)
    )

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 402), 3)
    queries = _randn(k1, (total_tokens, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    key_cache = _randn(k2, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    value_cache = _randn(k3, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)

    scale = 1.0 / math.sqrt(head_dim)
    out_xla = _xla("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        softmax_scale=scale,
    )
    out_tl = _tl("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        softmax_scale=scale,
    )
    assert bool(jnp.all(jnp.isfinite(out_tl)))
    assert _max_abs(out_tl, out_xla) < 3e-2


@pytest.mark.parametrize("num_seqs,kv_len,max_blocks_per_seq", [(1, 4096, 64), (16, 4096, 64), (16, 512, 64)])
def test_unified_attention_page64_decode_and_short_split_parity(
    num_seqs: int,
    kv_len: int,
    max_blocks_per_seq: int,
):
    """Verify ``page_size=64`` Nemotron 3.5 decode with ``BN=32, stages=2`` and Tensor-Core remainder tiles.

    Exercises:
    - ``B=1, KV=4096`` (``num_splits=64``, 2 tiles/split -> ``T.Pipelined``)
    - ``B=16, KV=4096`` (``num_splits=32``, 4 tiles/split + unaligned tail ->
      ``T.Pipelined`` + Tensor-Core ``rem_iters``)
    - ``B=16, KV=512`` with padded ``max_blocks_per_seq=64`` (runtime
      ``per_sp=1 < pipe_stages`` -> Tensor-Core ``rem_iters``)
    """
    block_size = 64
    q_heads, kv_heads, head_dim = 32, 2, 128
    kv_lens_list = [kv_len if i % 2 == 0 else max(37, kv_len - 19) for i in range(num_seqs)]
    num_blocks = num_seqs * max_blocks_per_seq

    query_start_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    kv_lens = jnp.array(kv_lens_list, dtype=jnp.int32)
    perm = jax.random.permutation(jax.random.PRNGKey(_SEED + 500 + num_seqs + kv_len), num_blocks).astype(jnp.int32)
    block_tables = perm.reshape(num_seqs, max_blocks_per_seq)

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 600 + num_seqs + kv_len), 3)
    queries = _randn(k1, (num_seqs, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    key_cache = _randn(k2, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    value_cache = _randn(k3, (num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)

    scale = 1.0 / math.sqrt(head_dim)
    out_xla = _xla("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        softmax_scale=scale,
    )
    out_tl = _tl("unified_attention")(
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        softmax_scale=scale,
    )
    assert bool(jnp.all(jnp.isfinite(out_tl)))
    assert _max_abs(out_tl, out_xla) < 3e-2


@pytest.mark.parametrize("block_size", [32, 64])
def test_unified_attention_int64_large_cache_pipelined_parity(block_size: int):
    """Verify ``use_int64_cache_idx=True`` keeps ``same_page`` pipelining and exact parity past ``2^31`` elements.

    Allocates a ``> 2^31``-element Nemotron-shaped K/V cache (``32Q/2KV, D=128, bf16``),
    places live physical blocks straddling and strictly above the ``2^31`` int32 element
    overflow boundary, and verifies both decode (single-split + Split-K) and blocked
    prefill against the XLA reference on the compact live-block subset.
    """
    from ejkernel.kernels._tilelang.unified_attention._impl import (
        _select_grouped_schedule,
        _select_prefill_schedule,
    )

    q_heads, kv_heads, head_dim = 32, 2, 128
    elems_per_block = block_size * kv_heads * head_dim
    boundary_block = (1 << 31) // elems_per_block
    num_blocks = boundary_block + 3856
    assert num_blocks * elems_per_block > (1 << 31)

    _, _, _, decode_stages, _ = _select_grouped_schedule(
        total_tokens=2,
        num_seqs=2,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        num_blocks=num_blocks,
        block_size=block_size,
        max_blocks_per_seq=64,
        head_dim=head_dim,
        dtype=jnp.bfloat16,
        seq_threshold_3d=None,
        num_par_softmax_segments=None,
        num_warps=None,
        num_stages=None,
    )
    _, _, prefill_stages, _ = _select_prefill_schedule(
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        num_blocks=num_blocks,
        block_size=block_size,
        head_dim=head_dim,
        dtype=jnp.bfloat16,
        num_warps=None,
        num_stages=None,
    )
    assert decode_stages >= 2
    assert prefill_stages >= 2

    blocks_per_seq = 256 // block_size
    num_seqs = 2
    seq0_blocks = [boundary_block - 1 + i * 211 for i in range(blocks_per_seq)]
    seq1_blocks = [boundary_block + 1800 + i * 197 for i in range(blocks_per_seq)]
    live_blocks = jnp.array(seq0_blocks + seq1_blocks, dtype=jnp.int32)
    assert int(live_blocks[-1]) < num_blocks
    assert int(live_blocks[1]) * elems_per_block >= (1 << 31)

    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 950 + block_size), 4)
    compact_k = _randn(k1, (len(seq0_blocks) + len(seq1_blocks), block_size, kv_heads, head_dim), dtype=jnp.bfloat16)
    compact_v = _randn(k2, (len(seq0_blocks) + len(seq1_blocks), block_size, kv_heads, head_dim), dtype=jnp.bfloat16)
    big_k = jnp.zeros((num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16).at[live_blocks].set(compact_k)
    big_v = jnp.zeros((num_blocks, block_size, kv_heads, head_dim), dtype=jnp.bfloat16).at[live_blocks].set(compact_v)

    scale = 1.0 / math.sqrt(head_dim)
    big_bt = live_blocks.reshape(num_seqs, blocks_per_seq)
    compact_bt = jnp.arange(num_seqs * blocks_per_seq, dtype=jnp.int32).reshape(num_seqs, blocks_per_seq)

    # 1) Decode: both single-split and explicit Split-K across T.Pipelined + rem_iters.
    kv_lens_dec = jnp.array([256, 173], dtype=jnp.int32)
    qsl_dec = jnp.array([0, 1, 2], dtype=jnp.int32)
    q_dec = _randn(k3, (2, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    out_xla_d = _xla("unified_attention")(
        q_dec, compact_k, compact_v, kv_lens_dec, compact_bt, qsl_dec, softmax_scale=scale
    )
    for segs in (1, 4):
        out_tl_d = _tl("unified_attention")(
            q_dec,
            big_k,
            big_v,
            kv_lens_dec,
            big_bt,
            qsl_dec,
            softmax_scale=scale,
            num_par_softmax_segments=segs,
        )
        assert bool(jnp.all(jnp.isfinite(out_tl_d)))
        assert _max_abs(out_tl_d, out_xla_d) < 3e-2

    # 2) Prefill: 1 seq, 256 tokens -> exercises unified_prefill_fwd T.Pipelined past 2^31.
    pre_bt = jnp.array([seq1_blocks], dtype=jnp.int32)
    compact_pre_bt = jnp.arange(blocks_per_seq, dtype=jnp.int32).reshape(1, blocks_per_seq)
    kv_lens_pre = jnp.array([256], dtype=jnp.int32)
    qsl_pre = jnp.array([0, 256], dtype=jnp.int32)
    q_pre = _randn(k4, (256, q_heads, head_dim), dtype=jnp.bfloat16, scale=0.5)
    out_xla_p = _xla("unified_attention")(
        q_pre,
        compact_k[blocks_per_seq:],
        compact_v[blocks_per_seq:],
        kv_lens_pre,
        compact_pre_bt,
        qsl_pre,
        softmax_scale=scale,
    )
    out_tl_p = _tl("unified_attention")(
        q_pre,
        big_k,
        big_v,
        kv_lens_pre,
        pre_bt,
        qsl_pre,
        softmax_scale=scale,
    )
    assert bool(jnp.all(jnp.isfinite(out_tl_p)))
    assert _max_abs(out_tl_p, out_xla_p) < 3e-2
