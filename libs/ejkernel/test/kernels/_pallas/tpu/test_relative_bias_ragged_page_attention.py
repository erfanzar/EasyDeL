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

"""TPU Pallas vs XLA parity tests for Relative-Bias + Per-Token-Sink Ragged Paged Attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._pallas.tpu.relative_bias_ragged_page_attention import (
    relative_bias_ragged_page_attention as pallas_rel_rpa,
)
from ejkernel.kernels._xla.ragged_page_attention_v3._xla_impl_fwd import (
    align_to,
    get_dtype_packing,
    kv_pair_in_head_dim,
    merge_kv,
)
from ejkernel.kernels._xla.relative_bias_ragged_page_attention import (
    relative_bias_ragged_page_attention as xla_rel_rpa,
)

pytestmark = pytest.mark.skipif(jax.default_backend() != "tpu", reason="TPU-only Pallas kernel test")


def _alloc_kv_cache(num_pages: int, page_size: int, num_kv_heads: int, head_dim: int, dtype) -> jax.Array:
    packing = get_dtype_packing(dtype)
    if kv_pair_in_head_dim(head_dim):
        head_groups = align_to(num_kv_heads, packing) // packing
        hd_padded = head_dim * 2
    else:
        head_groups = align_to(num_kv_heads * 2, packing) // packing
        hd_padded = align_to(head_dim, 128)
    return jnp.zeros((num_pages, page_size, head_groups, packing, hd_padded), dtype=dtype)


def _write_seq_pages(cache: jax.Array, page_ids: list[int], k: jax.Array, v: jax.Array) -> jax.Array:
    page_size = int(cache.shape[1])
    merged = merge_kv(k, v)
    seq_len = int(k.shape[0])
    for p_idx, pid in enumerate(page_ids):
        s = p_idx * page_size
        e = min(seq_len, s + page_size)
        if s >= e:
            break
        cache = cache.at[pid, : e - s].set(merged[s:e])
    return cache


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("sliding_window", [None, 256])
@pytest.mark.parametrize("sink_mode", ["per_token", "static", "none"])
def test_pallas_relative_bias_rpa_matches_xla_mixed_and_far_skip(dtype, sliding_window, sink_mode):
    """TPU Pallas kernel matches XLA across decode, prefill, mixed, empty rows, and far-block skip."""
    key = jax.random.PRNGKey(2026 + (sliding_window or 0) + hash(sink_mode) % 53 + (1 if dtype == jnp.bfloat16 else 0))
    page_size = 32
    head_dim = 128
    num_q_heads = 12
    num_kv_heads = 2
    d_rel = 16
    rel_extent = 256
    scale = head_dim**-0.5

    # Sequences in RPA order: decode [0:2], prefill [2:3], mixed [3:6].
    # Seq 0 has kv_len=1024 >> rel_extent=256 to exercise the zero-overhead far-block skip!
    seq_specs = [
        dict(q_len=1, kv_len=1024),  # decode with 3 far blocks + 1 near block
        dict(q_len=1, kv_len=73),  # short decode inside rel_extent
        dict(q_len=64, kv_len=64),  # chunked prefill
        dict(q_len=0, kv_len=0),  # empty row in mixed region
        dict(q_len=37, kv_len=410),  # mixed continuation spanning far + near blocks
        dict(q_len=19, kv_len=140),  # mixed continuation crossing 128-lane chunk boundary
    ]
    pages_per_seq = 32
    max_num_seqs = len(seq_specs)
    total_q = sum(s["q_len"] for s in seq_specs) + 7

    cache = _alloc_kv_cache(max_num_seqs * pages_per_seq + 2, page_size, num_kv_heads, head_dim, dtype)
    bt = np.zeros((max_num_seqs, pages_per_seq), dtype=np.int32)
    kv_lens = np.zeros((max_num_seqs,), dtype=np.int32)
    qsl = [0]

    key, krp = jax.random.split(key)
    rel_proj = jax.random.normal(krp, (d_rel, rel_extent), dtype=dtype) * 0.25

    q_parts, k_parts, v_parts, rs_parts, aux_parts = [], [], [], [], []
    p_cur = 1
    for s_idx, spec in enumerate(seq_specs):
        q_len, kv_len = spec["q_len"], spec["kv_len"]
        kv_lens[s_idx] = kv_len
        pids = list(range(p_cur, p_cur + pages_per_seq))
        p_cur += pages_per_seq
        bt[s_idx] = pids
        if q_len == 0:
            qsl.append(qsl[-1])
            continue
        key, kq, kk, kv, krs, kaux = jax.random.split(key, 6)
        q_s = jax.random.normal(kq, (q_len, num_q_heads, head_dim), dtype=dtype) * 0.25
        k_s = jax.random.normal(kk, (kv_len, num_kv_heads, head_dim), dtype=dtype) * 0.25
        v_s = jax.random.normal(kv, (kv_len, num_kv_heads, head_dim), dtype=dtype) * 0.25
        rs_s = jax.random.normal(krs, (q_len, num_q_heads, d_rel), dtype=dtype) * 0.25
        if kv_len > q_len:
            cache = _write_seq_pages(cache, pids, k_s[: kv_len - q_len], v_s[: kv_len - q_len])
        qsl.append(qsl[-1] + q_len)
        q_parts.append(q_s)
        k_parts.append(k_s[kv_len - q_len :])
        v_parts.append(v_s[kv_len - q_len :])
        rs_parts.append(rs_s)
        if sink_mode == "per_token":
            aux_parts.append(jax.random.normal(kaux, (q_len, num_q_heads), dtype=jnp.float32) * 0.3)

    active_tokens = qsl[-1]
    pad_len = total_q - active_tokens
    queries = jnp.concatenate([*q_parts, jnp.zeros((pad_len, num_q_heads, head_dim), dtype=dtype)], axis=0)
    keys = jnp.concatenate([*k_parts, jnp.zeros((pad_len, num_kv_heads, head_dim), dtype=dtype)], axis=0)
    values = jnp.concatenate([*v_parts, jnp.zeros((pad_len, num_kv_heads, head_dim), dtype=dtype)], axis=0)
    rel_states = jnp.concatenate([*rs_parts, jnp.zeros((pad_len, num_q_heads, d_rel), dtype=dtype)], axis=0)

    if sink_mode == "per_token":
        softmax_aux = jnp.concatenate([*aux_parts, jnp.zeros((pad_len, num_q_heads), dtype=jnp.float32)], axis=0)
    elif sink_mode == "static":
        key, ks = jax.random.split(key)
        softmax_aux = jax.random.normal(ks, (num_q_heads,), dtype=jnp.float32) * 0.3
    else:
        softmax_aux = None

    kv_lens_a = jnp.asarray(kv_lens, dtype=jnp.int32)
    bt_a = jnp.asarray(bt.reshape(-1), dtype=jnp.int32)
    qsl_a = jnp.asarray(qsl, dtype=jnp.int32)
    dist_a = jnp.asarray([2, 3, max_num_seqs], dtype=jnp.int32)

    out_pallas, cache_pallas = pallas_rel_rpa(
        queries,
        keys,
        values,
        jnp.array(cache, copy=True),
        kv_lens_a,
        bt_a,
        qsl_a,
        dist_a,
        rel_states,
        rel_proj,
        softmax_aux,
        softmax_scale=scale,
        sliding_window=sliding_window,
        chunk_prefill_size=64,
    )
    out_xla, cache_xla = xla_rel_rpa(
        queries,
        keys,
        values,
        jnp.array(cache, copy=True),
        kv_lens_a,
        bt_a,
        qsl_a,
        dist_a,
        rel_states,
        rel_proj,
        softmax_aux,
        softmax_scale=scale,
        sliding_window=sliding_window,
        chunk_prefill_size=64,
    )

    tol = 2e-2 if dtype == jnp.bfloat16 else 2e-3
    np.testing.assert_allclose(
        np.asarray(out_pallas[:active_tokens], np.float32),
        np.asarray(out_xla[:active_tokens], np.float32),
        atol=tol,
        rtol=tol,
    )
    np.testing.assert_allclose(np.asarray(cache_pallas, np.float32), np.asarray(cache_xla, np.float32), atol=1e-5)


def test_pallas_inkling2_exact_tp4_shape_1024():
    """Verify exact Inkling 2 TP=4 layer geometry (Hq=12, Hkv=2, D=128, d_rel=16, R=1024, W=1024 & full)."""
    key = jax.random.PRNGKey(31415)
    dtype = jnp.bfloat16
    page_size = 16
    head_dim = 128
    num_q_heads = 12
    num_kv_heads = 2
    d_rel = 16
    rel_extent = 1024
    pages_per_seq = 96  # 1536 tokens > 1024

    cache = _alloc_kv_cache(2 * pages_per_seq + 2, page_size, num_kv_heads, head_dim, dtype)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    kv_len = 1300
    q_len = 1
    q = jax.random.normal(k1, (q_len, num_q_heads, head_dim), dtype=dtype) * 0.2
    k_all = jax.random.normal(k2, (kv_len, num_kv_heads, head_dim), dtype=dtype) * 0.2
    v_all = jax.random.normal(k3, (kv_len, num_kv_heads, head_dim), dtype=dtype) * 0.2
    rs = jax.random.normal(k4, (q_len, num_q_heads, d_rel), dtype=dtype) * 0.2
    rp = jax.random.normal(k5, (d_rel, rel_extent), dtype=dtype) * 0.2
    sinks = jax.random.normal(k6, (q_len, num_q_heads), dtype=jnp.float32) * 0.2

    pids = list(range(1, 1 + pages_per_seq))
    cache = _write_seq_pages(cache, pids, k_all[:-1], v_all[:-1])
    kv_lens = jnp.asarray([kv_len], dtype=jnp.int32)
    bt = jnp.asarray(pids, dtype=jnp.int32)
    qsl = jnp.asarray([0, 1], dtype=jnp.int32)
    dist = jnp.asarray([1, 1, 1], dtype=jnp.int32)

    for sw in (None, 1024):
        out_p, c_p = pallas_rel_rpa(
            q,
            k_all[-1:],
            v_all[-1:],
            jnp.array(cache, copy=True),
            kv_lens,
            bt,
            qsl,
            dist,
            rs,
            rp,
            sinks,
            sliding_window=sw,
        )
        out_x, c_x = xla_rel_rpa(
            q,
            k_all[-1:],
            v_all[-1:],
            jnp.array(cache, copy=True),
            kv_lens,
            bt,
            qsl,
            dist,
            rs,
            rp,
            sinks,
            sliding_window=sw,
        )
        np.testing.assert_allclose(np.asarray(out_p, np.float32), np.asarray(out_x, np.float32), atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(np.asarray(c_p, np.float32), np.asarray(c_x, np.float32), atol=1e-5)


@pytest.mark.parametrize("sliding_window", [None, 1024])
def test_pallas_pure_decode_multi_seq_long_context(sliding_window):
    """Verify pure-decode fast path (guarded PREFILL/MIXED skip, hoisted rel bias, adaptive bkv_sz=2048/1152)."""
    key = jax.random.PRNGKey(27182)
    dtype = jnp.bfloat16
    page_size = 16
    head_dim = 128
    num_q_heads = 12
    num_kv_heads = 2
    d_rel = 16
    rel_extent = 1024
    kv_lens_list = [64, 1300, 2500]
    pages_per_seq = 160  # 2560 tokens -> exercises adaptive bkv_sz=2048 for full attn and W=1024 single-block SW
    num_seqs = len(kv_lens_list)
    total_pages = num_seqs * pages_per_seq + 4

    cache = _alloc_kv_cache(total_pages, page_size, num_kv_heads, head_dim, dtype)
    k1, k2 = jax.random.split(key, 2)
    rp = jax.random.normal(k1, (d_rel, rel_extent), dtype=dtype) * 0.2

    qs, ks_new, vs_new, rss, sinks_list = [], [], [], [], []
    block_tables = []
    next_page = 1
    for s_idx, kv_len in enumerate(kv_lens_list):
        sk = jax.random.fold_in(k2, s_idx)
        ka, kb, kc, kd, ke = jax.random.split(sk, 5)
        q_s = jax.random.normal(ka, (1, num_q_heads, head_dim), dtype=dtype) * 0.2
        k_s = jax.random.normal(kb, (kv_len, num_kv_heads, head_dim), dtype=dtype) * 0.2
        v_s = jax.random.normal(kc, (kv_len, num_kv_heads, head_dim), dtype=dtype) * 0.2
        rs_s = jax.random.normal(kd, (1, num_q_heads, d_rel), dtype=dtype) * 0.2
        snk_s = jax.random.normal(ke, (1, num_q_heads), dtype=jnp.float32) * 0.2

        pids = list(range(next_page, next_page + pages_per_seq))
        next_page += pages_per_seq
        cache = _write_seq_pages(cache, pids, k_s[:-1], v_s[:-1])
        block_tables.extend(pids)
        qs.append(q_s)
        ks_new.append(k_s[-1:])
        vs_new.append(v_s[-1:])
        rss.append(rs_s)
        sinks_list.append(snk_s)

    # Pad token buffer to 8 tokens with 3 active decode requests (distribution = [3, 3, 3]).
    pad_t = 8 - num_seqs
    q_all = jnp.concatenate([*qs, jnp.zeros((pad_t, num_q_heads, head_dim), dtype=dtype)], axis=0)
    k_new = jnp.concatenate([*ks_new, jnp.zeros((pad_t, num_kv_heads, head_dim), dtype=dtype)], axis=0)
    v_new = jnp.concatenate([*vs_new, jnp.zeros((pad_t, num_kv_heads, head_dim), dtype=dtype)], axis=0)
    rs_all = jnp.concatenate([*rss, jnp.zeros((pad_t, num_q_heads, d_rel), dtype=dtype)], axis=0)
    sinks_all = jnp.concatenate([*sinks_list, jnp.zeros((pad_t, num_q_heads), dtype=jnp.float32)], axis=0)

    kv_lens = jnp.asarray(kv_lens_list, dtype=jnp.int32)
    bt = jnp.asarray(block_tables, dtype=jnp.int32)
    qsl = jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)
    dist = jnp.asarray([3, 3, 3], dtype=jnp.int32)

    out_p, c_p = pallas_rel_rpa(
        q_all,
        k_new,
        v_new,
        jnp.array(cache, copy=True),
        kv_lens,
        bt,
        qsl,
        dist,
        rs_all,
        rp,
        sinks_all,
        sliding_window=sliding_window,
    )
    out_x, c_x = xla_rel_rpa(
        q_all,
        k_new,
        v_new,
        jnp.array(cache, copy=True),
        kv_lens,
        bt,
        qsl,
        dist,
        rs_all,
        rp,
        sinks_all,
        sliding_window=sliding_window,
    )
    np.testing.assert_allclose(
        np.asarray(out_p[:num_seqs], np.float32),
        np.asarray(out_x[:num_seqs], np.float32),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_allclose(np.asarray(c_p, np.float32), np.asarray(c_x, np.float32), atol=1e-5)


def test_pallas_non_aligned_rel_extent_and_mixed():
    """Verify non-128-multiple rel_extent across decode + mixed requests with per-token sinks."""
    key = jax.random.PRNGKey(9001)
    dtype = jnp.bfloat16
    page_size = 16
    head_dim = 128
    num_q_heads = 12
    num_kv_heads = 2
    d_rel = 16
    rel_extent = 300
    pages_per_seq = 32  # 512 tokens > rel_extent=300
    cases = [(1, 350), (5, 360)]

    cache = _alloc_kv_cache(len(cases) * pages_per_seq + 2, page_size, num_kv_heads, head_dim, dtype)
    k1, k2 = jax.random.split(key, 2)
    rp = jax.random.normal(k1, (d_rel, rel_extent), dtype=dtype) * 0.2

    qs, ks_new, vs_new, rss, sinks_list = [], [], [], [], []
    qsl_list = [0]
    kv_lens_list = []
    block_tables = []
    next_page = 1
    for s_idx, (q_len, kv_len) in enumerate(cases):
        sk = jax.random.fold_in(k2, s_idx)
        ka, kb, kc, kd, ke = jax.random.split(sk, 5)
        q_s = jax.random.normal(ka, (q_len, num_q_heads, head_dim), dtype=dtype) * 0.2
        k_s = jax.random.normal(kb, (kv_len, num_kv_heads, head_dim), dtype=dtype) * 0.2
        v_s = jax.random.normal(kc, (kv_len, num_kv_heads, head_dim), dtype=dtype) * 0.2
        rs_s = jax.random.normal(kd, (q_len, num_q_heads, d_rel), dtype=dtype) * 0.2
        snk_s = jax.random.normal(ke, (q_len, num_q_heads), dtype=jnp.float32) * 0.2

        pids = list(range(next_page, next_page + pages_per_seq))
        next_page += pages_per_seq
        cache = _write_seq_pages(cache, pids, k_s[: kv_len - q_len], v_s[: kv_len - q_len])
        block_tables.extend(pids)
        qs.append(q_s)
        ks_new.append(k_s[kv_len - q_len :])
        vs_new.append(v_s[kv_len - q_len :])
        rss.append(rs_s)
        sinks_list.append(snk_s)
        kv_lens_list.append(kv_len)
        qsl_list.append(qsl_list[-1] + q_len)

    active_tokens = qsl_list[-1]
    out_p, c_p = pallas_rel_rpa(
        jnp.concatenate(qs, axis=0),
        jnp.concatenate(ks_new, axis=0),
        jnp.concatenate(vs_new, axis=0),
        jnp.array(cache, copy=True),
        jnp.asarray(kv_lens_list, dtype=jnp.int32),
        jnp.asarray(block_tables, dtype=jnp.int32),
        jnp.asarray(qsl_list, dtype=jnp.int32),
        jnp.asarray([1, 1, 2], dtype=jnp.int32),
        jnp.concatenate(rss, axis=0),
        rp,
        jnp.concatenate(sinks_list, axis=0),
        sliding_window=None,
    )
    out_x, c_x = xla_rel_rpa(
        jnp.concatenate(qs, axis=0),
        jnp.concatenate(ks_new, axis=0),
        jnp.concatenate(vs_new, axis=0),
        jnp.array(cache, copy=True),
        jnp.asarray(kv_lens_list, dtype=jnp.int32),
        jnp.asarray(block_tables, dtype=jnp.int32),
        jnp.asarray(qsl_list, dtype=jnp.int32),
        jnp.asarray([1, 1, 2], dtype=jnp.int32),
        jnp.concatenate(rss, axis=0),
        rp,
        jnp.concatenate(sinks_list, axis=0),
        sliding_window=None,
    )
    np.testing.assert_allclose(
        np.asarray(out_p[:active_tokens], np.float32),
        np.asarray(out_x[:active_tokens], np.float32),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_allclose(np.asarray(c_p, np.float32), np.asarray(c_x, np.float32), atol=1e-5)
