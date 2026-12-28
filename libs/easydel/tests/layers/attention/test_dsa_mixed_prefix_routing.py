# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Accelerator tests for the 3-way runtime paged-DSA branch classifier."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from easydel.layers.attention._dsa import DeepSeekSparseAttention


@pytest.mark.parametrize(
    ("kv_lens", "qsl", "num_live", "index_topk", "prefix_cap", "want_branch", "want_prefix_seqs", "want_tok_end"),
    [
        # 0: Pure in-budget prefill (Step 1 of B=64 L=2048, index_topk=2048) -> dense branch (0).
        ([2048, 2048, 0, 0], [0, 2048, 4096, 4096, 4096], 2, 2048, 64, 0, 0, 0),
        # 1: Empty batch (num_live=0) -> dense branch (0).
        ([3000, 0, 0, 0], [0, 0, 0, 0, 0], 0, 2048, 64, 0, 0, 0),
        # 2: Continuous-batching mixed decode (over-budget) + in-budget prefill -> mixed prefix branch (1).
        ([2049, 2055, 2048, 2048], [0, 1, 2, 2050, 4098], 4, 2048, 64, 1, 2, 2),
        # 3: Mixed in-budget + over-budget decode prefix + in-budget prefill -> mixed prefix branch (1).
        ([512, 2060, 2048, 0], [0, 1, 2, 2050, 2050], 3, 2048, 64, 1, 2, 2),
        # 4: Speculative multi-token decode (q_len=4) in prefix + in-budget prefill -> mixed prefix branch (1).
        ([2052, 2056, 2048, 0], [0, 4, 8, 2056, 2056], 3, 2048, 64, 1, 2, 8),
        # 5: Idle hole (q_len=0) inside decode prefix + in-budget prefill -> mixed prefix branch (1).
        ([2050, 100, 2060, 2048], [0, 1, 1, 2, 2050], 4, 2048, 64, 1, 3, 2),
        # 6: Genuine over-budget prefill (L=3072 > 2048) -> full sparse branch (2).
        ([3072, 0, 0, 0], [0, 3072, 3072, 3072, 3072], 1, 2048, 64, 2, 0, 0),
        # 7: Mixed over-budget decode + over-budget chunked prefill -> full sparse branch (2).
        ([2049, 3072, 0, 0], [0, 1, 1025, 1025, 1025], 2, 2048, 64, 2, 1, 1),
        # 8: Out-of-order prefill before over-budget decode -> full sparse branch (2).
        ([2048, 2049, 0, 0], [0, 2048, 2049, 2049, 2049], 2, 2048, 64, 2, 0, 0),
        # 9: All over-budget decode exceeding prefix_cap -> full sparse branch (2).
        ([2049, 2050, 2051, 2052], [0, 1, 2, 3, 4], 4, 2048, 2, 2, 2, 2),
    ],
)
def test_classify_runtime_paged_dsa_branch(
    kv_lens, qsl, num_live, index_topk, prefix_cap, want_branch, want_prefix_seqs, want_tok_end
):
    classify = jax.jit(
        lambda kl, q, nl: DeepSeekSparseAttention._classify_runtime_paged_dsa_branch(
            kl, q, nl, index_topk=index_topk, prefix_cap=prefix_cap
        )
    )
    branch, n_pref, tok_end = classify(
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(qsl, jnp.int32),
        jnp.asarray(num_live, jnp.int32),
    )
    assert int(branch) == want_branch
    assert int(n_pref) == want_prefix_seqs
    assert int(tok_end) == want_tok_end
