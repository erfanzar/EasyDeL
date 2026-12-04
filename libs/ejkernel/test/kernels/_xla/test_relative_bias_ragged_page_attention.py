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

"""XLA reference parity tests for Relative-Bias + Per-Token-Sink Ragged Paged Attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._xla.ragged_page_attention_v3._xla_impl_fwd import (
    align_to,
    get_dtype_packing,
    kv_pair_in_head_dim,
    merge_kv,
)
from ejkernel.kernels._xla.relative_bias_ragged_page_attention import relative_bias_ragged_page_attention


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
    """Populate physical pages of ``cache`` with ``(k, v)`` of shape ``[L, Hkv, D]``."""
    page_size = int(cache.shape[1])
    merged = merge_kv(k, v)
    seq_len = int(k.shape[0])
    for p_idx, pid in enumerate(page_ids):
        if pid == 0:
            continue
        s = p_idx * page_size
        e = min(seq_len, s + page_size)
        if s >= e:
            break
        cache = cache.at[pid, : e - s].set(merged[s:e])
    return cache


def _dense_rel_bias_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    q_start_pos: int,
    softmax_scale: float,
    rel_states: np.ndarray | None = None,
    rel_proj: np.ndarray | None = None,
    softmax_aux: np.ndarray | None = None,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
) -> np.ndarray:
    """Independent NumPy ground-truth attention for one sequence."""
    q_len, hq, _ = q.shape
    kv_len, hkv, _ = k.shape
    reps = hq // hkv
    k_r = np.repeat(k.astype(np.float32), reps, axis=1)
    v_r = np.repeat(v.astype(np.float32), reps, axis=1)
    qf = q.astype(np.float32)

    scores = np.einsum("qhd,khd->hqk", qf, k_r) * softmax_scale
    q_pos = q_start_pos + np.arange(q_len)[:, None]
    k_pos = np.arange(kv_len)[None, :]
    dist = q_pos - k_pos

    if rel_states is not None and rel_proj is not None:
        rel_extent = rel_proj.shape[1]
        rel_logits = np.einsum("qhd,dr->hqr", rel_states.astype(np.float32), rel_proj.astype(np.float32))
        in_range = (dist >= 0) & (dist < rel_extent)
        g_idx = np.clip(dist, 0, rel_extent - 1)[None, :, :]
        g_idx = np.broadcast_to(g_idx, (hq, q_len, kv_len))
        rel_bias = np.take_along_axis(rel_logits, g_idx, axis=-1)
        scores = scores + np.where(in_range[None, :, :], rel_bias, 0.0)

    if logits_soft_cap is not None:
        scores = logits_soft_cap * np.tanh(scores / logits_soft_cap)

    mask = k_pos > q_pos
    if sliding_window is not None:
        mask = mask | (dist >= sliding_window)
    scores = np.where(mask[None, :, :], -np.inf, scores)

    if softmax_aux is not None:
        aux = softmax_aux.astype(np.float32)
        if aux.ndim == 1:
            sink = np.broadcast_to(aux[:, None, None], (hq, q_len, 1))
        elif aux.ndim == 2:
            sink = aux.T[:, :, None]  # [q, h] -> [h, q, 1]
        else:
            # [q, h, s] -> [h, q, s]
            sink = np.transpose(aux, (1, 0, 2))
        joint = np.concatenate([scores, sink], axis=-1)
    else:
        joint = scores

    m = np.max(joint, axis=-1, keepdims=True)
    m_safe = np.where(np.isneginf(m), 0.0, m)
    exps = np.exp(joint - m_safe)
    probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-6)
    p_kv = probs[:, :, :kv_len]
    return np.einsum("hqk,khd->qhd", p_kv, v_r)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("sliding_window", [None, 24])
@pytest.mark.parametrize("sink_mode", ["none", "per_token", "per_token_multi", "static"])
def test_xla_relative_bias_rpa_matches_dense_reference(head_dim, sliding_window, sink_mode):
    """Validate XLA relative-bias RPA across decode, prefill, mixed, empty rows, and evicted NULL_PAGE=0 slots."""
    key = jax.random.PRNGKey(200 + head_dim + (sliding_window or 0) + hash(sink_mode) % 97)
    dtype = jnp.float32
    page_size = 16
    num_q_heads = 6
    num_kv_heads = 2
    d_rel = 16
    rel_extent = 40
    scale = head_dim**-0.5
    soft_cap = 30.0 if sink_mode == "static" else None

    # 4 sequences:
    #   seq 0: decode (q_len=1), kv_len=55 (> rel_extent and > sliding_window; page 0 evicted when sliding)
    #   seq 1: empty row (q_len=0) -> skipped cleanly
    #   seq 2: prefill (q_len=18), kv_len=18
    #   seq 3: mixed continuation (q_len=11), kv_len=47 (crosses rel_extent boundary)
    seq_specs = [
        dict(q_len=1, kv_len=55),
        dict(q_len=0, kv_len=0),
        dict(q_len=18, kv_len=18),
        dict(q_len=11, kv_len=47),
    ]
    pages_per_seq = 4
    max_num_seqs = len(seq_specs)
    total_q = sum(s["q_len"] for s in seq_specs) + 3

    cache = _alloc_kv_cache(max_num_seqs * pages_per_seq + 3, page_size, num_kv_heads, head_dim, dtype)
    # Poison NULL_PAGE=0 with NaNs to verify evicted sliding-window prefix slots are never read or corrupt output!
    if sliding_window is not None:
        cache = cache.at[0].set(jnp.nan)

    bt = np.zeros((max_num_seqs, pages_per_seq), dtype=np.int32)
    kv_lens = np.zeros((max_num_seqs,), dtype=np.int32)
    qsl = [0]

    key, krp = jax.random.split(key)
    rel_proj = jax.random.normal(krp, (d_rel, rel_extent), dtype=dtype) * 0.25

    q_parts, k_parts, v_parts, rs_parts, aux_parts = [], [], [], [], []
    ref_slices: list[tuple[int, int, np.ndarray]] = []
    static_aux = None
    if sink_mode == "static":
        key, ks = jax.random.split(key)
        static_aux = jax.random.normal(ks, (num_q_heads,), dtype=jnp.float32) * 0.3

    page_cursor = 1
    for s_idx, spec in enumerate(seq_specs):
        q_len, kv_len = spec["q_len"], spec["kv_len"]
        kv_lens[s_idx] = kv_len
        pids = list(range(page_cursor, page_cursor + pages_per_seq))
        page_cursor += pages_per_seq
        if sliding_window is not None and kv_len > 0:
            # Simulate surgecore sliding-window eviction: pages strictly before earliest visible token -> NULL_PAGE=0.
            earliest_q = kv_len - q_len
            first_vis = max(0, earliest_q - sliding_window + 1)
            evict_pages = first_vis // page_size
            for p_i in range(evict_pages):
                pids[p_i] = 0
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

        if sink_mode == "per_token":
            aux_s = jax.random.normal(kaux, (q_len, num_q_heads), dtype=jnp.float32) * 0.3
            aux_parts.append(aux_s)
            ref_aux = np.asarray(aux_s, np.float32)
        elif sink_mode == "per_token_multi":
            aux_s = jax.random.normal(kaux, (q_len, num_q_heads, 3), dtype=jnp.float32) * 0.3
            aux_parts.append(aux_s)
            ref_aux = np.asarray(aux_s, np.float32)
        elif sink_mode == "static":
            ref_aux = np.asarray(static_aux, np.float32)
        else:
            ref_aux = None

        ref_out = _dense_rel_bias_ref(
            np.asarray(q_s, np.float32),
            np.asarray(k_s, np.float32),
            np.asarray(v_s, np.float32),
            q_start_pos=kv_len - q_len,
            softmax_scale=scale,
            rel_states=np.asarray(rs_s, np.float32),
            rel_proj=np.asarray(rel_proj, np.float32),
            softmax_aux=ref_aux,
            sliding_window=sliding_window,
            logits_soft_cap=soft_cap,
        )
        start_tok = qsl[-1]
        qsl.append(start_tok + q_len)
        ref_slices.append((start_tok, start_tok + q_len, ref_out))
        q_parts.append(q_s)
        k_parts.append(k_s[kv_len - q_len :])
        v_parts.append(v_s[kv_len - q_len :])
        rs_parts.append(rs_s)

    pad_len = total_q - qsl[-1]
    queries = jnp.concatenate([*q_parts, jnp.zeros((pad_len, num_q_heads, head_dim), dtype=dtype)], axis=0)
    keys = jnp.concatenate([*k_parts, jnp.zeros((pad_len, num_kv_heads, head_dim), dtype=dtype)], axis=0)
    values = jnp.concatenate([*v_parts, jnp.zeros((pad_len, num_kv_heads, head_dim), dtype=dtype)], axis=0)
    rel_states = jnp.concatenate([*rs_parts, jnp.zeros((pad_len, num_q_heads, d_rel), dtype=dtype)], axis=0)

    if sink_mode == "per_token":
        softmax_aux = jnp.concatenate([*aux_parts, jnp.zeros((pad_len, num_q_heads), dtype=jnp.float32)], axis=0)
    elif sink_mode == "per_token_multi":
        softmax_aux = jnp.concatenate([*aux_parts, jnp.zeros((pad_len, num_q_heads, 3), dtype=jnp.float32)], axis=0)
    elif sink_mode == "static":
        softmax_aux = static_aux
    else:
        softmax_aux = None

    out, updated_cache = relative_bias_ragged_page_attention(
        queries,
        keys,
        values,
        jnp.array(cache, copy=True),
        jnp.asarray(kv_lens, dtype=jnp.int32),
        jnp.asarray(bt.reshape(-1), dtype=jnp.int32),
        jnp.asarray(qsl, dtype=jnp.int32),
        jnp.asarray([1, 2, max_num_seqs], dtype=jnp.int32),
        rel_states,
        rel_proj,
        softmax_aux,
        softmax_scale=scale,
        sliding_window=sliding_window,
        logits_soft_cap=soft_cap,
    )

    out_np = np.asarray(out, np.float32)
    for s, e, expected in ref_slices:
        assert np.all(np.isfinite(out_np[s:e]))
        np.testing.assert_allclose(out_np[s:e], expected, atol=2e-4, rtol=2e-4)

    # Verify NULL_PAGE=0 was untouched when poisoned with NaN.
    if sliding_window is not None:
        assert np.all(np.isnan(np.asarray(updated_cache[0])))


def test_xla_single_token_decode_per_token_sink_not_confused_with_static():
    """Verify T=1 decode with 2-D softmax_aux [1, Hq] uses per-token sinks without reducing across heads."""
    key = jax.random.PRNGKey(99)
    kq, kk, kv = jax.random.split(key, 3)
    num_q_heads, num_kv_heads, head_dim, page_size = 8, 2, 128, 16
    q = jax.random.normal(kq, (1, num_q_heads, head_dim), dtype=jnp.float32) * 0.25
    k_all = jax.random.normal(kk, (10, num_kv_heads, head_dim), dtype=jnp.float32) * 0.25
    v_all = jax.random.normal(kv, (10, num_kv_heads, head_dim), dtype=jnp.float32) * 0.25
    cache = _alloc_kv_cache(4, page_size, num_kv_heads, head_dim, jnp.float32)
    cache = _write_seq_pages(cache, [1], k_all[:9], v_all[:9])

    # Strongly distinct per-head sink values on token 0 -> shape (1, 8).
    sinks_2d = jnp.linspace(-5.0, 5.0, num_q_heads, dtype=jnp.float32)[None, :]
    out, _ = relative_bias_ragged_page_attention(
        q,
        k_all[9:],
        v_all[9:],
        cache,
        jnp.asarray([10], dtype=jnp.int32),
        jnp.asarray([1], dtype=jnp.int32),
        jnp.asarray([0, 1], dtype=jnp.int32),
        jnp.asarray([1, 1, 1], dtype=jnp.int32),
        None,
        None,
        sinks_2d,
        softmax_scale=head_dim**-0.5,
    )
    expected = _dense_rel_bias_ref(
        np.asarray(q, np.float32),
        np.asarray(k_all, np.float32),
        np.asarray(v_all, np.float32),
        q_start_pos=9,
        softmax_scale=head_dim**-0.5,
        softmax_aux=np.asarray(sinks_2d, np.float32),
    )
    np.testing.assert_allclose(np.asarray(out, np.float32), expected, atol=2e-4, rtol=2e-4)
