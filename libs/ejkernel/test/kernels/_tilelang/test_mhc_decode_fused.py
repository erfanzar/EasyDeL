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

"""TileLang GPU parity tests for ``mhc_decode_read`` and ``mhc_decode_write``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _SEED, _max_abs, _tl, _xla


@pytest.mark.parametrize(
    "tokens,hc,width",
    [
        (1, 4, 512),
        (1, 4, 640),
        (1, 4, 4096),
        (32, 4, 640),
        (33, 4, 640),
        (33, 4, 1280),
        (33, 4, 2688),
        (33, 4, 4096),
        (65, 4, 1280),
        (256, 4, 4096),
        (9, 4, 37),
        (8, 2, 256),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_mhc_decode_read_and_write_parity(tokens: int, hc: int, width: int, dtype):
    """Verify single-launch TileLang ``mhc_decode_read`` and ``mhc_decode_write`` parity vs XLA."""
    mix = hc * (hc + 2)
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 941 + tokens + width), 5)
    logits = jax.random.normal(keys[0], (tokens, mix), dtype=jnp.float32) * 0.8
    base = jax.random.normal(keys[1], (mix,), dtype=jnp.float32) * 0.2
    scale = jax.random.normal(keys[2], (3,), dtype=jnp.float32) * 0.3 + 0.5
    streams = (jax.random.normal(keys[3], (tokens, hc * width)) * 0.5).astype(dtype)
    sublayer_out = (jax.random.normal(keys[4], (tokens, width)) * 0.5).astype(dtype)

    read_tl = _tl("mhc_decode_read")
    read_xla = _xla("mhc_decode_read")
    write_tl = _tl("mhc_decode_write")
    write_xla = _xla("mhc_decode_write")

    tab_tl, col_tl = jax.jit(lambda l, b, s, x: read_tl(l, b, s, x, n_iters=20, eps=1e-6))(logits, base, scale, streams)
    tab_x, col_x = jax.jit(lambda l, b, s, x: read_xla(l, b, s, x, n_iters=20, eps=1e-6))(logits, base, scale, streams)

    assert tab_tl.shape == tab_x.shape and tab_tl.dtype == jnp.float32
    assert col_tl.shape == col_x.shape and col_tl.dtype == dtype
    assert _max_abs(tab_tl, tab_x) < 1e-5
    tol = 1e-5 if dtype == jnp.float32 else 1e-2
    assert _max_abs(col_tl, col_x) < tol

    new_tl = jax.jit(write_tl)(streams, sublayer_out, tab_tl)
    new_x = jax.jit(write_xla)(streams, sublayer_out, tab_x)
    assert new_tl.shape == new_x.shape and new_tl.dtype == dtype
    assert _max_abs(new_tl, new_x) < tol
