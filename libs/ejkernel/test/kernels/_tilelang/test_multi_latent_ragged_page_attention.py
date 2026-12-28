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

"""TileLang parity tests for multi_latent_ragged_page_attention."""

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


def test_multi_latent_ragged_page_attention_native():
    args = _make_mla_ragged_inputs()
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
        "num_kv_pages_per_block": 2,
    }
    common = (queries_nope, queries_pe, keys_values, keys_pe, kv_lens, block_tables, query_start_loc, distribution)
    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention")(
        common[0], common[1], common[2], common[3], kv_cache.copy(), *common[4:], **kwargs
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention")(
        common[0], common[1], common[2], common[3], kv_cache.copy(), *common[4:], **kwargs
    )
    assert _max_abs(out_tl, out_xla) < 8e-2
    assert _max_abs(cache_tl, cache_xla) < _FP16_FWD_TOL


@pytest.mark.parametrize("num_seqs", [1, 2, 16])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_multi_latent_ragged_page_attention_deepseek_v3_splitk_and_nan_safety(num_seqs: int, dtype):
    """DeepSeek-V3 MLA decode (HQ=128, DN=512, DPE=64, page_size=128, Split-K + NaN-poisoned tail)."""
    total_tokens = num_seqs
    num_q_heads = 128
    nope_dim = 512
    pe_dim = 64
    page_size = 128
    kv_packing = 2
    pages_per_seq = 18  # 2304 tokens capacity
    num_pages = num_seqs * pages_per_seq
    kv_len = 2055  # partial last page (7 valid tokens in page 16)
    cache_dim = 512 + 128

    key = jax.random.PRNGKey(_SEED + 503 + num_seqs + (1 if dtype == jnp.float16 else 0))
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

    out_xla, cache_xla = _xla("multi_latent_ragged_page_attention")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    out_tl, cache_tl = _tl("multi_latent_ragged_page_attention")(
        q_nope, q_pe, kv, k_pe, kv_cache.copy(), kv_lens, block_tables, q_start, dist, softmax_scale=scale
    )
    assert jnp.all(jnp.isfinite(out_tl))
    assert _max_abs(out_tl, out_xla) < _FP16_FWD_TOL
    valid_c = jnp.isfinite(cache_xla)
    assert _max_abs(jnp.where(valid_c, cache_tl, 0), jnp.where(valid_c, cache_xla, 0)) < _FP16_FWD_TOL
