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

"""XLA reference tests for direct_moe_decode."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._xla.direct_moe_decode import direct_moe_decode


@pytest.mark.parametrize("activation", ["relu2", "silu", "gelu", "swiglu", "geglu"])
@pytest.mark.parametrize("transpose_weights", [False, True])
def test_direct_moe_decode_xla_matches_manual_loop(activation, transpose_weights):
    tokens, hidden, inter, experts, k = 3, 24, 16, 5, 2
    n_up = 2 * inter if activation in ("swiglu", "geglu") else inter
    keys = jax.random.split(jax.random.PRNGKey(42), 7)

    x = jax.random.normal(keys[0], (tokens, hidden), dtype=jnp.float32) * 0.5
    topk_ids = jnp.array([[0, -1], [2, 4], [5, 1]], dtype=jnp.int32)
    topk_weights = jax.nn.softmax(jax.random.normal(keys[1], (tokens, k), dtype=jnp.float32), axis=-1)
    w_up_shape = (experts, n_up, hidden) if transpose_weights else (experts, hidden, n_up)
    w_down_shape = (experts, hidden, inter) if transpose_weights else (experts, inter, hidden)
    w_up = jax.random.normal(keys[2], w_up_shape) * 0.2
    w_down = jax.random.normal(keys[3], w_down_shape) * 0.2
    w_up_bias = jax.random.normal(keys[4], (experts, n_up)) * 0.1
    w_down_bias = jax.random.normal(keys[5], (experts, hidden)) * 0.1

    out = direct_moe_decode(
        x,
        topk_ids,
        topk_weights,
        w_up,
        w_down,
        activation=activation,
        w_up_bias=w_up_bias,
        w_down_bias=w_down_bias,
        transpose_weights=transpose_weights,
    )

    ref = jnp.zeros((tokens, hidden), dtype=jnp.float32)
    for t in range(tokens):
        for r in range(k):
            e = int(topk_ids[t, r])
            if 0 <= e < experts:
                wu = w_up[e].T if transpose_weights else w_up[e]
                wd = w_down[e].T if transpose_weights else w_down[e]
                pre = x[t] @ wu + w_up_bias[e]
                if activation == "relu2":
                    act = jnp.square(jnp.maximum(pre, 0.0))
                elif activation == "silu":
                    act = jax.nn.silu(pre)
                elif activation == "gelu":
                    act = jax.nn.gelu(pre, approximate=True)
                elif activation == "swiglu":
                    g, u = jnp.split(pre, 2, axis=-1)
                    act = jax.nn.silu(g) * u
                else:
                    g, u = jnp.split(pre, 2, axis=-1)
                    act = jax.nn.gelu(g, approximate=True) * u
                down = act @ wd + w_down_bias[e]
                ref = ref.at[t].add(down * topk_weights[t, r])

    assert out.shape == (tokens, hidden)
    assert out.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(out - ref))) < 1e-5
