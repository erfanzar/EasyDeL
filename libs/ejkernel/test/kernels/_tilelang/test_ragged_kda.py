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

"""TileLang GPU parity tests for ragged per-channel-decay KDA (``ragged_kda``)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Platform, kernel_registry
from ejkernel.modules.operations import RaggedKDA, RaggedKDAConfig, ragged_kda

from ._helpers import _SEED, _max_abs, _randn, _tl, _xla


@pytest.mark.parametrize("precision", ["highest", "default"])
@pytest.mark.parametrize("state_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("unbounded_decay", [False, True])
def test_ragged_kda_prefill_and_mixed_parity(precision: str, state_dtype, unbounded_decay: bool):
    """Verify TileLang WY-chunked prefill + direct short-row parity against XLA reference."""
    H, K, V = 4, 64, 64
    # Mixed batch: long prefill (100), partial chunk (17), short row (5), decode (1), empty (0), long (64) + padding.
    lens = [100, 17, 5, 1, 0, 64]
    pad_tail = 9
    NT = sum(lens) + pad_tail
    NS = 10

    key = jax.random.PRNGKey(_SEED + 701 + (10 if unbounded_decay else 0) + (1 if precision == "default" else 0))
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (NT, H, K), dtype=jnp.bfloat16, scale=0.5)
    k = _randn(k2, (NT, H, K), dtype=jnp.bfloat16, scale=0.5)
    v = _randn(k3, (NT, H, V), dtype=jnp.bfloat16, scale=0.5)
    beta = jax.nn.sigmoid(_randn(k4, (NT, H), dtype=jnp.float32, scale=1.0)).astype(jnp.bfloat16)
    raw_g = jax.random.uniform(k5, (NT, H, K), dtype=jnp.float32)
    decay = -(raw_g * 40.0) if unbounded_decay else -(raw_g * 4.5 + 0.05)
    state = _randn(k6, (NS, H, K, V), dtype=state_dtype, scale=0.25)

    qsl = jnp.array(np.cumsum([0, *lens]), dtype=jnp.int32)
    state_indices = jnp.array([7, 2, 9, 4, 1, 0], dtype=jnp.int32)
    has_init = jnp.array([False, True, True, True, True, False], dtype=jnp.bool_)

    tl = jax.jit(
        lambda *a: _tl("ragged_kda")(
            *a,
            chunk_size=64,
            use_qk_l2norm=True,
            decay_lower_bound=None if unbounded_decay else -5.0,
            precision=precision,
        )
    )
    xla = jax.jit(
        lambda *a: _xla("ragged_kda")(
            *a,
            chunk_size=64,
            use_qk_l2norm=True,
            decay_lower_bound=None if unbounded_decay else -5.0,
            precision=precision,
        )
    )

    out_tl, state_tl = tl(q, k, v, beta, decay, state, qsl, state_indices, has_init)
    out_x, state_x = xla(q, k, v, beta, decay, state, qsl, state_indices, has_init)

    assert out_tl.dtype == jnp.float32
    assert state_tl.dtype == state_dtype
    tol = 2e-2 if (precision == "default" or state_dtype == jnp.bfloat16) else 3e-3
    assert _max_abs(out_tl, out_x) < tol
    assert _max_abs(state_tl, state_x) < tol
    # Trailing padding tokens must be exact zero; untouched slots (1, 3, 5, 6, 8) must be unchanged.
    np.testing.assert_array_equal(np.asarray(out_tl[sum(lens) :]), 0.0)
    for untouched in (1, 3, 5, 6, 8):
        np.testing.assert_array_equal(np.asarray(state_tl[untouched]), np.asarray(state[untouched]))


def test_ragged_kda_glm5_and_kimi_head_dims_128():
    """Verify exact GLM-5.3-Flash / Kimi Linear K=V=128 geometry with identity slots and OOB slot guards."""
    H, K, V = 4, 128, 128
    lens = [128, 65, 1, 32]
    NT = sum(lens)
    NS = 6

    key = jax.random.PRNGKey(_SEED + 733)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (NT, H, K), dtype=jnp.bfloat16, scale=0.4)
    k = _randn(k2, (NT, H, K), dtype=jnp.bfloat16, scale=0.4)
    v = _randn(k3, (NT, H, V), dtype=jnp.bfloat16, scale=0.4)
    beta = jax.nn.sigmoid(_randn(k4, (NT, H), dtype=jnp.float32, scale=1.0))
    decay = -(jax.random.uniform(k5, (NT, H, K), dtype=jnp.float32) * 5.0)
    state = _randn(k6, (NS, H, K, V), dtype=jnp.bfloat16, scale=0.2)
    qsl = jnp.array(np.cumsum([0, *lens]), dtype=jnp.int32)

    tl, xla = _tl("ragged_kda"), _xla("ragged_kda")
    # 1. state_indices=None (identity slot layout)
    out_tl, state_tl = tl(q, k, v, beta, decay, state, qsl, None, chunk_size=64, precision="default")
    out_x, state_x = xla(q, k, v, beta, decay, state, qsl, None, chunk_size=64, precision="default")
    assert _max_abs(out_tl, out_x) < 2.5e-2
    assert _max_abs(state_tl, state_x) < 2.5e-2

    # 2. Invalid/negative slot row must produce exact zero output and not touch any pool slot.
    si_bad = jnp.array([0, -1, 2, NS + 3], dtype=jnp.int32)
    out_tl2, state_tl2 = tl(q, k, v, beta, decay, state, qsl, si_bad, chunk_size=64, precision="highest")
    out_x2, state_x2 = xla(q, k, v, beta, decay, state, qsl, si_bad, chunk_size=64, precision="highest")
    assert _max_abs(out_tl2, out_x2) < 2e-2
    assert _max_abs(state_tl2, state_x2) < 2e-2
    np.testing.assert_array_equal(np.asarray(out_tl2[128:193]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_tl2[194:]), 0.0)


def test_ragged_kda_speculative_verify_and_unaligned_serial():
    """Verify speculative multi-slot capture (short_row_max > 1) and unaligned head dim fallback."""
    # Unaligned K=12, V=16 exercises the native warp-cooperative serial TileLang kernel.
    H, K, V = 2, 12, 16
    lens = [4, 3]
    NT = sum(lens)
    NS = 10
    key = jax.random.PRNGKey(_SEED + 757)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (NT, H, K), dtype=jnp.float32, scale=0.4)
    k = _randn(k2, (NT, H, K), dtype=jnp.float32, scale=0.4)
    v = _randn(k3, (NT, H, V), dtype=jnp.float32, scale=0.4)
    beta = jax.nn.sigmoid(_randn(k4, (NT, H), dtype=jnp.float32, scale=1.0))
    decay = -(jax.random.uniform(k5, (NT, H, K), dtype=jnp.float32) * 3.0)
    state = _randn(k6, (NS, H, K, V), dtype=jnp.float32, scale=0.2)
    qsl = jnp.array([0, 4, 7], dtype=jnp.int32)
    state_indices = jnp.array([0, 5], dtype=jnp.int32)
    has_init = jnp.array([True, False], dtype=jnp.bool_)
    read_offset = jnp.array([1, 0], dtype=jnp.int32)
    commit_lens = jnp.array([2, 1], dtype=jnp.int32)

    tl, xla = _tl("ragged_kda"), _xla("ragged_kda")
    out_tl, state_tl = tl(
        q,
        k,
        v,
        beta,
        decay,
        state,
        qsl,
        state_indices,
        has_init,
        read_offset,
        commit_lens,
        short_row_max=4,
        chunk_size=64,
    )
    out_x, state_x = xla(
        q,
        k,
        v,
        beta,
        decay,
        state,
        qsl,
        state_indices,
        has_init,
        read_offset,
        commit_lens,
        short_row_max=4,
        chunk_size=64,
    )
    assert _max_abs(out_tl, out_x) < 1e-4
    assert _max_abs(state_tl, state_x) < 1e-4


@pytest.mark.parametrize("batch_size", [1, 8, 32, 64, 128])
@pytest.mark.parametrize("num_heads", [16, 32])
@pytest.mark.parametrize("state_dtype", [jnp.bfloat16, jnp.float32])
def test_ragged_kda_pure_decode_fast_path_glm5_kimi_parity(batch_size: int, num_heads: int, state_dtype):
    """Verify single-kernel rkda_decode_step fast path on GLM-5.3-Flash & Kimi-Linear (D=128) pure decode."""
    H, K, V = num_heads, 128, 128
    pad_tail = 3 if batch_size >= 8 else 0
    NT = batch_size + pad_tail
    NS = batch_size + 8

    key = jax.random.PRNGKey(_SEED + 800 + batch_size * 7 + num_heads + (1 if state_dtype == jnp.float32 else 0))
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (NT, H, K), dtype=jnp.bfloat16, scale=0.4)
    k = _randn(k2, (NT, H, K), dtype=jnp.bfloat16, scale=0.4)
    v = _randn(k3, (NT, H, V), dtype=jnp.bfloat16, scale=0.4)
    beta = jax.nn.sigmoid(_randn(k4, (NT, H), dtype=jnp.float32, scale=1.0)).astype(jnp.bfloat16)
    decay = -(jax.random.uniform(k5, (NT, H, K), dtype=jnp.float32) * 4.5 + 0.05)
    state = _randn(k6, (NS, H, K, V), dtype=state_dtype, scale=0.2)

    # Pure decode: 1 token per active request, plus empty trailing rows and scattered / OOB slots.
    qsl = jnp.arange(batch_size + 1, dtype=jnp.int32)
    perm = ((jnp.arange(batch_size, dtype=jnp.int32) * 5 + 3) % (batch_size + 4)).astype(jnp.int32)
    if batch_size >= 8:
        perm = perm.at[2].set(-1).at[batch_size - 1].set(NS + 2)
    has_init = (jnp.arange(batch_size, dtype=jnp.int32) % 4) != 0

    tl = jax.jit(lambda *a: _tl("ragged_kda")(*a, chunk_size=64, use_qk_l2norm=True, precision="highest"))
    xla = jax.jit(lambda *a: _xla("ragged_kda")(*a, chunk_size=64, use_qk_l2norm=True, precision="highest"))

    out_tl, state_tl = tl(q, k, v, beta, decay, state, qsl, perm, has_init)
    out_x, state_x = xla(q, k, v, beta, decay, state, qsl, perm, has_init)

    assert out_tl.shape == (NT, H, V)
    assert out_tl.dtype == jnp.float32
    assert state_tl.dtype == state_dtype
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.all(jnp.isfinite(state_tl))

    assert _max_abs(out_tl, out_x) < 2e-3
    tol_state = 2e-3 if state_dtype == jnp.float32 else 1.5e-2
    assert _max_abs(state_tl, state_x) < tol_state

    # Padding tokens and OOB-slot rows must be exact zero; untouched slots must be unchanged.
    if pad_tail > 0:
        np.testing.assert_array_equal(np.asarray(out_tl[batch_size:]), 0.0)
    if batch_size >= 8:
        np.testing.assert_array_equal(np.asarray(out_tl[2]), 0.0)
        np.testing.assert_array_equal(np.asarray(out_tl[batch_size - 1]), 0.0)
    touched = {int(s) for s in np.asarray(perm) if 0 <= int(s) < NS}
    for slot in range(NS):
        if slot not in touched:
            np.testing.assert_array_equal(np.asarray(state_tl[slot]), np.asarray(state[slot]))


@pytest.mark.parametrize("use_qk_l2norm", [True, False])
def test_ragged_kda_pure_decode_identity_and_read_offset_parity(use_qk_l2norm: bool):
    """Verify pure decode with state_indices=None, empty rows, and non-zero read_offset."""
    H, K, V = 16, 128, 128
    # 32 rows including empty rows (lens == 0) interleaved with 1-token decode rows -> 28 live tokens + 2 pad.
    lens = [1 if (i % 8 != 3) else 0 for i in range(32)]
    NT = sum(lens) + 2
    NS = 80

    key = jax.random.PRNGKey(_SEED + 920 + (1 if use_qk_l2norm else 0))
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (NT, H, K), dtype=jnp.float32, scale=0.4)
    k = _randn(k2, (NT, H, K), dtype=jnp.float32, scale=0.4)
    v = _randn(k3, (NT, H, V), dtype=jnp.float32, scale=0.4)
    beta = jax.nn.sigmoid(_randn(k4, (NT, H), dtype=jnp.float32, scale=1.0))
    decay = -(jax.random.uniform(k5, (NT, H, K), dtype=jnp.float32) * 3.0)
    state = _randn(k6, (NS, H, K, V), dtype=jnp.float32, scale=0.2)
    qsl = jnp.array(np.cumsum([0, *lens]), dtype=jnp.int32)

    tl = jax.jit(lambda *a: _tl("ragged_kda")(*a, chunk_size=64, use_qk_l2norm=use_qk_l2norm, precision="highest"))
    xla = jax.jit(lambda *a: _xla("ragged_kda")(*a, chunk_size=64, use_qk_l2norm=use_qk_l2norm, precision="highest"))

    # 1. Identity slot layout (state_indices=None, has_initial_state=None, read_offset=None).
    out_tl, state_tl = tl(q, k, v, beta, decay, state, qsl, None)
    out_x, state_x = xla(q, k, v, beta, decay, state, qsl, None)
    assert _max_abs(out_tl, out_x) < 1e-4
    assert _max_abs(state_tl, state_x) < 1e-4
    np.testing.assert_array_equal(np.asarray(out_tl[sum(lens) :]), 0.0)

    # 2. Disjoint slot groups of stride 2 with read_offset in {0, 1}.
    base_slots = jnp.arange(32, dtype=jnp.int32) * 2
    read_off = (jnp.arange(32, dtype=jnp.int32) % 2).astype(jnp.int32)
    has_init = (jnp.arange(32, dtype=jnp.int32) % 3) != 0
    out_tl2, state_tl2 = tl(q, k, v, beta, decay, state, qsl, base_slots, has_init, read_off)
    out_x2, state_x2 = xla(q, k, v, beta, decay, state, qsl, base_slots, has_init, read_off)
    assert _max_abs(out_tl2, out_x2) < 1e-4
    assert _max_abs(state_tl2, state_x2) < 1e-4


@pytest.mark.parametrize(
    ("lens", "pad_tail"),
    [
        ([1, 1], 0),  # smallest multi-token/multi-req pure decode (classify -> 1)
        ([1, 0, 1, 1], 2),  # pure decode with empty row + trailing pad (classify -> 1)
        ([2, 1], 0),  # mixed short prefill + decode (classify -> 0)
        ([1, 3, 1], 1),  # decode + short prefill + pad (classify -> 0)
        ([32, 1], 0),  # WY chunk prefill + decode (classify -> 0)
    ],
)
def test_ragged_kda_classify_batch_multitoken_multireq_parity(lens: list[int], pad_tail: int):
    """Regression: ``rkda_classify_batch`` handles ``num_tokens >= 2, num_reqs >= 2`` cleanly.

    Verifies both classifier outcomes (``IsDecode == 1`` routing to ``rkda_decode_step``
    and ``IsDecode == 0`` routing to the general short-direct / WY chunk path) match
    the XLA reference on GLM-5.3-Flash / Kimi-Linear ``K=V=128`` geometry.
    """
    H, K, V = 4, 128, 128
    NT = sum(lens) + pad_tail
    NR = len(lens)
    NS = NR + 4

    key = jax.random.PRNGKey(_SEED + 960 + NT * 13 + NR)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (NT, H, K), dtype=jnp.bfloat16, scale=0.4)
    k = _randn(k2, (NT, H, K), dtype=jnp.bfloat16, scale=0.4)
    v = _randn(k3, (NT, H, V), dtype=jnp.bfloat16, scale=0.4)
    beta = jax.nn.sigmoid(_randn(k4, (NT, H), dtype=jnp.float32, scale=1.0)).astype(jnp.bfloat16)
    decay = -(jax.random.uniform(k5, (NT, H, K), dtype=jnp.float32) * 4.0 + 0.05)
    state = _randn(k6, (NS, H, K, V), dtype=jnp.float32, scale=0.2)
    qsl = jnp.array(np.cumsum([0, *lens]), dtype=jnp.int32)
    state_indices = jnp.arange(NR, dtype=jnp.int32) + 1
    has_init = jnp.array([i % 2 == 0 for i in range(NR)], dtype=jnp.bool_)

    tl = jax.jit(lambda *a: _tl("ragged_kda")(*a, chunk_size=64, use_qk_l2norm=True, precision="highest"))
    xla = jax.jit(lambda *a: _xla("ragged_kda")(*a, chunk_size=64, use_qk_l2norm=True, precision="highest"))

    out_tl, state_tl = tl(q, k, v, beta, decay, state, qsl, state_indices, has_init)
    out_x, state_x = xla(q, k, v, beta, decay, state, qsl, state_indices, has_init)

    assert _max_abs(out_tl, out_x) < 3e-3
    assert _max_abs(state_tl, state_x) < 3e-3
    if pad_tail > 0:
        np.testing.assert_array_equal(np.asarray(out_tl[sum(lens) :]), 0.0)
    np.testing.assert_array_equal(np.asarray(state_tl[0]), np.asarray(state[0]))


def test_ragged_kda_public_op_gpu_default_dispatch():
    """Verify ragged_kda signature validation and GPU default dispatch to Platform.TILELANG."""
    assert kernel_registry.validate_signatures("ragged_kda") is True
    op = RaggedKDA()
    impl_auto = op.get_impl(RaggedKDAConfig(platform="auto"))
    impl_tl = kernel_registry.get("ragged_kda", platform=Platform.TILELANG)
    assert impl_auto is impl_tl

    H, K, V = 4, 128, 128
    lens = [64, 1, 64]
    NT = sum(lens)
    NS = 4
    key = jax.random.PRNGKey(_SEED + 995)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (NT, H, K), dtype=jnp.bfloat16, scale=0.4)
    k = _randn(k2, (NT, H, K), dtype=jnp.bfloat16, scale=0.4)
    v = _randn(k3, (NT, H, V), dtype=jnp.bfloat16, scale=0.4)
    beta = jax.nn.sigmoid(_randn(k4, (NT, H), dtype=jnp.float32, scale=1.0))
    decay = -(jax.random.uniform(k5, (NT, H, K), dtype=jnp.float32) * 4.0 + 0.05)
    state = _randn(k6, (NS, H, K, V), dtype=jnp.float32, scale=0.2)
    qsl = jnp.array(np.cumsum([0, *lens]), dtype=jnp.int32)

    out_auto, st_auto = ragged_kda(q, k, v, beta, decay, state, qsl, None, chunk_size=64)
    out_xla, st_xla = ragged_kda(q, k, v, beta, decay, state, qsl, None, chunk_size=64, platform="xla")
    assert _max_abs(out_auto, out_xla) < 3e-3
    assert _max_abs(st_auto, st_xla) < 3e-3
