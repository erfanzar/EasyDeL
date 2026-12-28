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

"""TileLang GPU parity tests for ``mhc_prefill_project``, ``mhc_prefill_read`` and ``mhc_prefill_write``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _SEED, _max_abs, _tl, _xla


@pytest.mark.parametrize(
    "tokens,hc,width",
    [
        (1, 4, 640),
        (1, 4, 4096),
        (7, 4, 4096),
        (16, 4, 512),
        (32, 4, 640),
        (33, 4, 640),
        (33, 4, 1280),
        (33, 4, 2688),
        (33, 4, 4096),
        (64, 4, 4096),
        (65, 4, 2688),
        (128, 4, 4096),
        (256, 4, 640),
        (512, 4, 4096),
        (9, 4, 37),
        (64, 2, 256),
        (64, 2, 5120),
        (128, 2, 5120),
        (128, 4, 5120),
        (16, 1, 128),
        (64, 6, 256),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_mhc_prefill_project_read_write_parity(tokens: int, hc: int, width: int, dtype):
    """Verify TileLang prefill mHC project/read/write parity against the XLA reference."""
    mix = hc * (hc + 2)
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 967 + tokens + width + hc), 5)
    streams = (jax.random.normal(keys[0], (tokens, hc * width)) * 0.5).astype(dtype)
    fn = (jax.random.normal(keys[1], (mix, hc * width)) * 0.05).astype(dtype)
    base = jax.random.normal(keys[2], (mix,), dtype=jnp.float32) * 0.2
    scale = jax.random.normal(keys[3], (3,), dtype=jnp.float32) * 0.3 + 0.5
    sublayer_out = (jax.random.normal(keys[4], (tokens, width)) * 0.5).astype(dtype)

    proj_tl, proj_x = _tl("mhc_prefill_project"), _xla("mhc_prefill_project")
    read_tl, read_x = _tl("mhc_prefill_read"), _xla("mhc_prefill_read")
    write_tl, write_x = _tl("mhc_prefill_write"), _xla("mhc_prefill_write")

    stats_tl = jax.jit(proj_tl)(streams, fn)
    stats_x = jax.jit(proj_x)(streams, fn)
    assert stats_tl.shape == stats_x.shape and stats_tl.dtype == jnp.float32
    # Padding rows beyond mix + 1 must be identically zero.
    if stats_tl.shape[0] > mix + 1:
        assert _max_abs(stats_tl[mix + 1 :], jnp.zeros_like(stats_tl[mix + 1 :])) == 0.0
    logit_tol = 1e-3 if dtype == jnp.float32 else 5e-3
    assert _max_abs(stats_tl[:mix], stats_x[:mix]) < logit_tol
    sumsq_scale = max(1.0, float(jnp.max(jnp.abs(stats_x[mix]))))
    assert _max_abs(stats_tl[mix], stats_x[mix]) / sumsq_scale < 1e-5

    gw = hc * width
    tab_tl, col_tl = jax.jit(
        lambda st, b, s, x: read_tl(st, b, s, x, global_width=gw, norm_eps=1e-6, n_iters=20, eps=1e-6)
    )(stats_x, base, scale, streams)
    tab_x, col_x = jax.jit(
        lambda st, b, s, x: read_x(st, b, s, x, global_width=gw, norm_eps=1e-6, n_iters=20, eps=1e-6)
    )(stats_x, base, scale, streams)
    assert tab_tl.shape == tab_x.shape and tab_tl.dtype == jnp.float32
    assert col_tl.shape == col_x.shape and col_tl.dtype == dtype
    assert _max_abs(tab_tl, tab_x) < 1e-5
    tol = 1e-5 if dtype == jnp.float32 else (2e-2 if dtype == jnp.bfloat16 else 1e-2)
    assert _max_abs(col_tl, col_x) < tol

    # End-to-end project -> read -> write chain parity using TileLang stats directly.
    tab_e2e, col_e2e = jax.jit(
        lambda st, b, s, x: read_tl(st, b, s, x, global_width=gw, norm_eps=1e-6, n_iters=20, eps=1e-6)
    )(stats_tl, base, scale, streams)
    e2e_tab_tol = 1e-4 if dtype == jnp.float32 else 2e-3
    assert _max_abs(tab_e2e, tab_x) < e2e_tab_tol
    assert _max_abs(col_e2e, col_x) < tol

    new_tl = jax.jit(write_tl)(streams, sublayer_out, tab_tl)
    new_x = jax.jit(write_x)(streams, sublayer_out, tab_x)
    assert new_tl.shape == new_x.shape and new_tl.dtype == dtype
    assert _max_abs(new_tl, new_x) < tol
