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

"""TileLang GPU parity tests for ragged_ssm2 (decode & varlen chunked Tensor-Core SSD)."""

from __future__ import annotations

from importlib import import_module

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _SEED, _max_abs, _randn, _tl, _xla

import_module("ejkernel.kernels._xla.ragged_ssm2")
import_module("ejkernel.kernels._tilelang.ragged_ssm2")


def _make_ragged_ssm2_inputs(
    seed: int,
    *,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    ssm_state_size: int,
    num_slots: int,
    d_conv: int = 4,
    dtype=jnp.bfloat16,
    ssm_dtype=jnp.float32,
    use_conv_bias: bool = True,
    use_dt_bias: bool = True,
    use_norm_weight: bool = True,
    use_gate: bool = True,
):
    inter = num_heads * head_dim
    conv_dim = inter + 2 * n_groups * ssm_state_size
    keys = jax.random.split(jax.random.PRNGKey(seed), 11)
    conv_in = _randn(keys[0], (num_tokens, conv_dim), dtype=dtype, scale=0.25)
    dt_raw = _randn(keys[1], (num_tokens, num_heads), dtype=dtype, scale=0.3)
    gate = _randn(keys[2], (num_tokens, inter), dtype=dtype, scale=0.3) if use_gate else None
    conv_state = _randn(keys[3], (num_slots, conv_dim, d_conv), dtype=dtype, scale=0.2)
    ssm_state = _randn(keys[4], (num_slots, num_heads, head_dim, ssm_state_size), dtype=ssm_dtype, scale=0.15)
    conv_weight = _randn(keys[5], (conv_dim, d_conv), dtype=dtype, scale=0.25)
    conv_bias = _randn(keys[6], (conv_dim,), dtype=dtype, scale=0.1) if use_conv_bias else None
    A_log = (jax.random.uniform(keys[7], (num_heads,), minval=-1.0, maxval=1.0)).astype(jnp.float32)
    D = _randn(keys[8], (num_heads,), dtype=jnp.float32, scale=0.5)
    dt_bias = _randn(keys[9], (num_heads,), dtype=jnp.float32, scale=0.2) if use_dt_bias else None
    norm_weight = (1.0 + _randn(keys[10], (inter,), dtype=dtype, scale=0.1)) if use_norm_weight else None
    return (
        conv_in,
        dt_raw,
        gate,
        conv_state,
        ssm_state,
        conv_weight,
        conv_bias,
        A_log,
        D,
        dt_bias,
        norm_weight,
    )


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_ragged_ssm2_decode_parity(dtype, norm_before_gate):
    """Path 1: specialized fused decode parity with grouped RMSNormGated & invalid slots."""
    num_tokens, num_heads, head_dim, n_groups, ssm_state_size, num_slots = 12, 8, 64, 2, 64, 10
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1001,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=dtype,
    )
    conv_state, ssm_state = tensors[3], tensors[4]
    # 6 valid requests (one empty req at idx 2, one invalid slot -1 at idx 4) + padding tokens
    query_start_loc = jnp.array([0, 1, 2, 2, 3, 4, 5, 2, 1], dtype=jnp.int32)
    state_indices = jnp.array([7, 1, 9, 4, -1, 2, 8, 3], dtype=jnp.int32)
    distribution = jnp.array([6, 6, 6], dtype=jnp.int32)

    tl, xla = _tl("ragged_ssm2"), _xla("ragged_ssm2")
    kw = dict(
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        time_step_limit=(0.001, 10.0),
        norm_eps=1e-5,
        norm_n_groups=n_groups,
        norm_before_gate=norm_before_gate,
        is_decode=True,
    )
    tl_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])
    xla_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])

    out_tl, cs_tl, ss_tl = tl(*tl_args, query_start_loc, state_indices, distribution, **kw)
    out_xla, cs_xla, ss_xla = xla(*xla_args, query_start_loc, state_indices, distribution, **kw)

    tol = 1e-4 if dtype == jnp.float32 else 2.5e-2
    assert out_tl.dtype == dtype
    assert cs_tl.dtype == conv_state.dtype
    assert ss_tl.dtype == ssm_state.dtype
    assert _max_abs(out_tl, out_xla) < tol
    assert _max_abs(cs_tl, cs_xla) < tol
    assert _max_abs(ss_tl, ss_xla) < tol

    untouched = jnp.array([0, 3, 5, 6, 8, 9], dtype=jnp.int32)
    assert jnp.array_equal(cs_tl[untouched], conv_state[untouched])
    assert jnp.array_equal(ss_tl[untouched], ssm_state[untouched])
    assert jnp.array_equal(out_tl[5:], jnp.zeros_like(out_tl[5:]))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("use_norm_weight", [True, False])
def test_ragged_ssm2_varlen_chunked_prefill_parity(dtype, use_norm_weight):
    """Path 2: Tensor-Core virtual-chunk varlen SSD prefill/mixed parity."""
    num_tokens, num_heads, head_dim, n_groups, ssm_state_size, num_slots = 256, 8, 64, 2, 128, 12
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1002,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=dtype,
        use_norm_weight=use_norm_weight,
    )
    conv_state, ssm_state = tensors[3], tensors[4]
    # Mixed batch: decode (len 1), empty (len 0), multi-chunk prefill (len 140),
    # short continuation with invalid slot (len 7), partial chunk (len 70) -> 218 valid tokens.
    query_start_loc = jnp.array([0, 1, 1, 141, 148, 218, 90, 5], dtype=jnp.int32)
    state_indices = jnp.array([10, 4, 2, -1, 6, 8, 1], dtype=jnp.int32)
    distribution = jnp.array([1, 4, 5], dtype=jnp.int32)

    tl, xla = _tl("ragged_ssm2"), _xla("ragged_ssm2")
    kw = dict(
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        time_step_limit=(0.001, 5.0),
        norm_eps=1e-5,
        norm_n_groups=n_groups,
        norm_before_gate=False,
        is_decode=False,
        chunk_size=64,
    )
    tl_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])
    xla_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])

    out_tl, cs_tl, ss_tl = tl(*tl_args, query_start_loc, state_indices, distribution, **kw)
    out_xla, cs_xla, ss_xla = xla(*xla_args, query_start_loc, state_indices, distribution, **kw)

    tol = 1e-3 if dtype == jnp.float32 else 3.5e-2
    assert out_tl.dtype == dtype
    assert _max_abs(out_tl, out_xla) < tol
    assert _max_abs(cs_tl, cs_xla) < (1e-5 if dtype == jnp.float32 else 1e-2)
    assert _max_abs(ss_tl, ss_xla) < tol

    untouched = jnp.array([0, 1, 3, 4, 5, 7, 8, 9, 11], dtype=jnp.int32)
    assert jnp.array_equal(cs_tl[untouched], conv_state[untouched])
    assert jnp.array_equal(ss_tl[untouched], ssm_state[untouched])
    assert jnp.array_equal(out_tl[218:], jnp.zeros_like(out_tl[218:]))


def test_ragged_ssm2_small_dims_serial_and_no_gate():
    """Verify native GPU serial fallback (N=8 < 16) and optional bias/gate/norm=None."""
    num_tokens, num_heads, head_dim, n_groups, ssm_state_size, num_slots = 16, 4, 16, 2, 8, 6
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1003,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=jnp.float32,
        use_conv_bias=False,
        use_dt_bias=False,
        use_norm_weight=False,
        use_gate=False,
    )
    conv_state, ssm_state = tensors[3], tensors[4]
    query_start_loc = jnp.array([0, 5, 11, 11], dtype=jnp.int32)
    state_indices = jnp.array([4, 1, -1], dtype=jnp.int32)
    distribution = jnp.array([0, 2, 2], dtype=jnp.int32)

    tl, xla = _tl("ragged_ssm2"), _xla("ragged_ssm2")
    kw = dict(
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        is_decode=False,
    )
    tl_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])
    xla_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])

    out_tl, cs_tl, ss_tl = tl(*tl_args, query_start_loc, state_indices, distribution, **kw)
    out_xla, cs_xla, ss_xla = xla(*xla_args, query_start_loc, state_indices, distribution, **kw)

    assert _max_abs(out_tl, out_xla) < 1e-4
    assert _max_abs(cs_tl, cs_xla) < 1e-5
    assert _max_abs(ss_tl, ss_xla) < 1e-4
    assert jnp.array_equal(out_tl[11:], jnp.zeros_like(out_tl[11:]))


@pytest.mark.parametrize("num_tokens", [1, 4])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_ragged_ssm2_low_batch_high_occupancy_decode_parity(num_tokens, dtype):
    """Path 1B: low-batch high-occupancy 3-stage decode with NR_Q=128 >> NT and N=128."""
    num_heads, head_dim, n_groups, ssm_state_size, num_slots = 16, 64, 2, 128, 16
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1010 + num_tokens,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=dtype,
    )
    conv_state, ssm_state = tensors[3], tensors[4]
    max_seqs = 128
    qsl = [0] * (max_seqs + 1)
    si = [-1] * max_seqs
    if num_tokens == 1:
        # 1 active decode token at req 0; trailing non-monotone entries past dist[2]
        qsl[0], qsl[1] = 0, 1
        qsl[2] = 0
        si[0] = 5
        num_valid = 1
        valid_tokens = 1
        untouched_slots = [s for s in range(num_slots) if s != 5]
    else:
        # 4 valid reqs: req0 (slot 3), req1 empty (slot 9 untouched), req2 (slot -1), req3 (slot 11) -> 3 tokens + 1 pad
        qsl[0], qsl[1], qsl[2], qsl[3], qsl[4] = 0, 1, 1, 2, 3
        qsl[5] = 1
        si[0], si[1], si[2], si[3] = 3, 9, -1, 11
        num_valid = 4
        valid_tokens = 3
        untouched_slots = [s for s in range(num_slots) if s not in (3, 11)]

    query_start_loc = jnp.array(qsl, dtype=jnp.int32)
    state_indices = jnp.array(si, dtype=jnp.int32)
    distribution = jnp.array([num_valid, num_valid, num_valid], dtype=jnp.int32)

    tl, xla = _tl("ragged_ssm2"), _xla("ragged_ssm2")
    kw = dict(
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        time_step_limit=(0.001, 10.0),
        norm_eps=1e-5,
        norm_n_groups=n_groups,
        norm_before_gate=False,
        is_decode=True,
    )
    tl_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])
    xla_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])

    out_tl, cs_tl, ss_tl = tl(*tl_args, query_start_loc, state_indices, distribution, **kw)
    out_xla, cs_xla, ss_xla = xla(*xla_args, query_start_loc, state_indices, distribution, **kw)

    tol = 1e-4 if dtype == jnp.float32 else 2.5e-2
    assert _max_abs(out_tl, out_xla) < tol
    assert _max_abs(cs_tl, cs_xla) < tol
    assert _max_abs(ss_tl, ss_xla) < tol

    untouched = jnp.array(untouched_slots, dtype=jnp.int32)
    assert jnp.array_equal(cs_tl[untouched], conv_state[untouched])
    assert jnp.array_equal(ss_tl[untouched], ssm_state[untouched])
    if valid_tokens < num_tokens:
        assert jnp.array_equal(out_tl[valid_tokens:], jnp.zeros_like(out_tl[valid_tokens:]))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_ragged_ssm2_high_batch_vectorized_fused_decode_parity(dtype, norm_before_gate):
    """Path 1A: high-batch (G * NT = 512 >= 256) vectorized mega-fused decode parity."""
    num_tokens, num_heads, head_dim, n_groups, ssm_state_size, num_slots = 64, 16, 64, 8, 128, 72
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1020,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=dtype,
    )
    conv_state, ssm_state = tensors[3], tensors[4]

    # 60 valid requests inside max_seqs=128: two empty requests (idx 5, 20),
    # two invalid slots -1 (idx 10, 35) -> 58 valid tokens + 6 padding tokens.
    max_seqs = 128
    qsl = [0] * (max_seqs + 1)
    si = [-1] * max_seqs
    pos = 0
    touched_slots: set[int] = set()
    num_valid = 60
    for r in range(num_valid):
        qsl[r] = pos
        if r in (5, 20):
            si[r] = 65 + (0 if r == 5 else 1)  # empty req -> must stay untouched
        else:
            pos += 1
            if r in (10, 35):
                si[r] = -1
            else:
                slot = (r * 7 + 3) % 64
                while slot in touched_slots:
                    slot = (slot + 1) % 64
                si[r] = slot
                touched_slots.add(slot)
    qsl[num_valid] = pos
    for r in range(num_valid + 1, max_seqs + 1):
        qsl[r] = max(0, pos - r)  # non-monotone trailing padding entries

    query_start_loc = jnp.array(qsl, dtype=jnp.int32)
    state_indices = jnp.array(si, dtype=jnp.int32)
    distribution = jnp.array([num_valid, num_valid, num_valid], dtype=jnp.int32)

    tl, xla = _tl("ragged_ssm2"), _xla("ragged_ssm2")
    kw = dict(
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        time_step_limit=(0.001, 10.0),
        norm_eps=1e-5,
        norm_n_groups=n_groups,
        norm_before_gate=norm_before_gate,
        is_decode=True,
    )
    tl_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])
    xla_args = (*tensors[:3], jnp.array(conv_state), jnp.array(ssm_state), *tensors[5:])

    out_tl, cs_tl, ss_tl = tl(*tl_args, query_start_loc, state_indices, distribution, **kw)
    out_xla, cs_xla, ss_xla = xla(*xla_args, query_start_loc, state_indices, distribution, **kw)

    tol = 1e-4 if dtype == jnp.float32 else 2.5e-2
    assert _max_abs(out_tl, out_xla) < tol
    assert _max_abs(cs_tl, cs_xla) < tol
    assert _max_abs(ss_tl, ss_xla) < tol

    untouched = jnp.array([s for s in range(num_slots) if s not in touched_slots], dtype=jnp.int32)
    assert jnp.array_equal(cs_tl[untouched], conv_state[untouched])
    assert jnp.array_equal(ss_tl[untouched], ssm_state[untouched])
    assert jnp.array_equal(out_tl[pos:], jnp.zeros_like(out_tl[pos:]))


@pytest.mark.parametrize("mode", ["low_batch_decode", "high_batch_decode", "prefill"])
def test_ragged_ssm2_channel_last_conv_weight_and_packed_proj_parity(mode):
    """Verify (d_conv, conv_dim) conv_weight and zero-copy projected_in_proj across all paths."""
    if mode == "low_batch_decode":
        num_tokens, num_heads, head_dim, n_groups, ssm_state_size, num_slots = 4, 16, 64, 2, 128, 8
        is_decode = True
        query_start_loc = jnp.array([0, 1, 2, 2, 3, 1], dtype=jnp.int32)
        state_indices = jnp.array([4, 1, 7, 2, 5], dtype=jnp.int32)
        distribution = jnp.array([4, 4, 4], dtype=jnp.int32)
    elif mode == "high_batch_decode":
        num_tokens, num_heads, head_dim, n_groups, ssm_state_size, num_slots = 64, 16, 64, 8, 128, 70
        is_decode = True
        query_start_loc = jnp.arange(num_tokens + 1, dtype=jnp.int32)
        state_indices = jnp.arange(num_tokens, dtype=jnp.int32)
        distribution = jnp.array([num_tokens, num_tokens, num_tokens], dtype=jnp.int32)
    else:
        num_tokens, num_heads, head_dim, n_groups, ssm_state_size, num_slots = 96, 8, 64, 2, 128, 8
        is_decode = False
        query_start_loc = jnp.array([0, 1, 45, 80, 10], dtype=jnp.int32)
        state_indices = jnp.array([5, 2, 6, 1], dtype=jnp.int32)
        distribution = jnp.array([1, 3, 3], dtype=jnp.int32)

    dtype = jnp.bfloat16
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1030,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=dtype,
    )
    conv_in, dt_raw, gate, conv_state, ssm_state, conv_weight = tensors[:6]
    rest = tensors[6:]

    # Build packed projected_in_proj with a non-zero prefix (e.g. 2*d_mlp = 32)
    prefix = _randn(jax.random.PRNGKey(_SEED + 1031), (num_tokens, 32), dtype=dtype, scale=0.2)
    projected_in_proj = jnp.concatenate([prefix, gate, conv_in, dt_raw], axis=-1)
    inter = num_heads * head_dim
    conv_dim = conv_in.shape[1]
    proj_offsets = (32, 32 + inter, 32 + inter + conv_dim)
    conv_weight_cl = conv_weight.T  # (d_conv, conv_dim)

    tl, xla = _tl("ragged_ssm2"), _xla("ragged_ssm2")
    kw_ref = dict(
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        time_step_limit=(0.001, 10.0),
        norm_eps=1e-5,
        norm_n_groups=n_groups,
        norm_before_gate=False,
        is_decode=is_decode,
    )
    out_ref, cs_ref, ss_ref = xla(
        conv_in,
        dt_raw,
        gate,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight,
        *rest,
        query_start_loc,
        state_indices,
        distribution,
        **kw_ref,
    )

    kw_packed = dict(**kw_ref, projected_in_proj=projected_in_proj, proj_offsets=proj_offsets)
    out_xla_p, cs_xla_p, ss_xla_p = xla(
        None,
        None,
        None,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight_cl,
        *rest,
        query_start_loc,
        state_indices,
        distribution,
        **kw_packed,
    )
    out_tl_p, cs_tl_p, ss_tl_p = tl(
        None,
        None,
        None,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight_cl,
        *rest,
        query_start_loc,
        state_indices,
        distribution,
        **kw_packed,
    )

    tol = 2.5e-2 if is_decode else 3.5e-2
    assert _max_abs(out_xla_p, out_ref) < 1e-5
    assert _max_abs(cs_xla_p, cs_ref) < 1e-5
    assert _max_abs(ss_xla_p, ss_ref) < 1e-5
    assert _max_abs(out_tl_p, out_ref) < tol
    assert _max_abs(cs_tl_p, cs_ref) < tol
    assert _max_abs(ss_tl_p, ss_ref) < tol


@pytest.mark.parametrize("num_tokens", [1, 32])
@pytest.mark.parametrize("ssm_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("use_norm_weight", [True, False])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_ragged_ssm2_head_parallel_pipelined_decode_parity(num_tokens, ssm_dtype, use_norm_weight, norm_before_gate):
    """Verify head-parallel pipelined decode on Nemotron geometry (H=64, G=8, P=64, N=128)."""
    if (not use_norm_weight) and norm_before_gate:
        pytest.skip("norm_before_gate has no effect when norm_weight is None")

    num_heads, head_dim, n_groups, ssm_state_size, num_slots = 64, 64, 8, 128, 40
    dtype = jnp.bfloat16
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1040 + num_tokens,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=dtype,
        ssm_dtype=ssm_dtype,
        use_norm_weight=use_norm_weight,
    )
    conv_in, dt_raw, gate, conv_state, ssm_state, conv_weight = tensors[:6]
    rest = tensors[6:]

    max_seqs = 64
    qsl = [0] * (max_seqs + 1)
    si = [-1] * max_seqs
    touched_slots: set[int] = set()
    if num_tokens == 1:
        qsl[0], qsl[1] = 0, 1
        qsl[2] = 0
        si[0] = 7
        touched_slots.add(7)
        num_valid = 1
        valid_tokens = 1
    else:
        pos = 0
        num_valid = 30
        for r in range(num_valid):
            qsl[r] = pos
            if r in (3, 17):
                si[r] = 38 if r == 3 else 39  # empty request -> untouched
            else:
                pos += 1
                if r in (6, 22):
                    si[r] = -1  # invalid slot -> state untouched, zero-init recurrence
                else:
                    slot = (r * 5 + 1) % 36
                    while slot in touched_slots:
                        slot = (slot + 1) % 36
                    si[r] = slot
                    touched_slots.add(slot)
        qsl[num_valid] = pos
        for r in range(num_valid + 1, max_seqs + 1):
            qsl[r] = max(0, pos - r)
        valid_tokens = pos

    query_start_loc = jnp.array(qsl, dtype=jnp.int32)
    state_indices = jnp.array(si, dtype=jnp.int32)
    distribution = jnp.array([num_valid, num_valid, num_valid], dtype=jnp.int32)

    inter = num_heads * head_dim
    conv_dim = conv_in.shape[1]
    projected_in_proj = jnp.concatenate([gate, conv_in, dt_raw], axis=-1)
    proj_offsets = (0, inter, inter + conv_dim)
    conv_weight_cl = conv_weight.T  # (d_conv, conv_dim)

    tl, xla = _tl("ragged_ssm2"), _xla("ragged_ssm2")
    kw = dict(
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        time_step_limit=(0.001, 10.0),
        norm_eps=1e-5,
        norm_n_groups=n_groups,
        norm_before_gate=norm_before_gate,
        is_decode=True,
        projected_in_proj=projected_in_proj,
        proj_offsets=proj_offsets,
    )
    out_tl, cs_tl, ss_tl = tl(
        None,
        None,
        None,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight_cl,
        *rest,
        query_start_loc,
        state_indices,
        distribution,
        **kw,
    )
    out_xla, cs_xla, ss_xla = xla(
        None,
        None,
        None,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight_cl,
        *rest,
        query_start_loc,
        state_indices,
        distribution,
        **kw,
    )

    tol = 2.5e-2
    assert out_tl.dtype == dtype
    assert cs_tl.dtype == conv_state.dtype
    assert ss_tl.dtype == ssm_dtype
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)
    assert jnp.allclose(cs_tl.astype(jnp.float32), cs_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)
    assert jnp.allclose(ss_tl.astype(jnp.float32), ss_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)

    untouched = jnp.array([s for s in range(num_slots) if s not in touched_slots], dtype=jnp.int32)
    assert jnp.array_equal(cs_tl[untouched], conv_state[untouched])
    assert jnp.array_equal(ss_tl[untouched], ssm_state[untouched])
    if valid_tokens < num_tokens:
        assert jnp.array_equal(out_tl[valid_tokens:], jnp.zeros_like(out_tl[valid_tokens:]))


@pytest.mark.parametrize("num_tokens", [64, 128])
@pytest.mark.parametrize("ssm_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_ragged_ssm2_nemotron_high_batch_mega_fused_decode_parity(num_tokens, ssm_dtype, norm_before_gate):
    """Verify high-batch Nemotron decode (H=64, G=8, P=64, N=128) at B=64, 128 via Path 1B head-parallel."""
    num_heads, head_dim, n_groups, ssm_state_size, num_slots = 64, 64, 8, 128, num_tokens + 12
    dtype = jnp.bfloat16
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1060 + num_tokens,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=dtype,
        ssm_dtype=ssm_dtype,
        use_norm_weight=True,
    )
    conv_in, dt_raw, gate, conv_state, ssm_state, conv_weight = tensors[:6]
    rest = tensors[6:]

    max_seqs = num_tokens + 16
    qsl = [0] * (max_seqs + 1)
    si = [-1] * max_seqs
    touched_slots: set[int] = set()
    pos = 0
    num_valid = num_tokens - 2
    for r in range(num_valid):
        qsl[r] = pos
        if r in (5, 29):
            si[r] = num_slots - (1 if r == 5 else 2)  # empty request -> untouched
        else:
            pos += 1
            if r in (11, 43):
                si[r] = -1  # invalid slot -> state untouched, zero-init recurrence
            else:
                slot = (r * 7 + 3) % (num_tokens + 4)
                while slot in touched_slots:
                    slot = (slot + 1) % (num_tokens + 4)
                si[r] = slot
                touched_slots.add(slot)
    qsl[num_valid] = pos
    for r in range(num_valid + 1, max_seqs + 1):
        qsl[r] = max(0, pos - r)
    valid_tokens = pos

    query_start_loc = jnp.array(qsl, dtype=jnp.int32)
    state_indices = jnp.array(si, dtype=jnp.int32)
    distribution = jnp.array([num_valid, num_valid, num_valid], dtype=jnp.int32)

    inter = num_heads * head_dim
    conv_dim = conv_in.shape[1]
    projected_in_proj = jnp.concatenate([gate, conv_in, dt_raw], axis=-1)
    proj_offsets = (0, inter, inter + conv_dim)
    conv_weight_cl = conv_weight.T  # (d_conv, conv_dim)

    tl, xla = _tl("ragged_ssm2"), _xla("ragged_ssm2")
    kw = dict(
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        time_step_limit=(0.001, 10.0),
        norm_eps=1e-5,
        norm_n_groups=n_groups,
        norm_before_gate=norm_before_gate,
        is_decode=True,
        projected_in_proj=projected_in_proj,
        proj_offsets=proj_offsets,
    )
    out_tl, cs_tl, ss_tl = tl(
        None,
        None,
        None,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight_cl,
        *rest,
        query_start_loc,
        state_indices,
        distribution,
        **kw,
    )
    out_xla, cs_xla, ss_xla = xla(
        None,
        None,
        None,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight_cl,
        *rest,
        query_start_loc,
        state_indices,
        distribution,
        **kw,
    )

    tol = 2.5e-2
    assert out_tl.dtype == dtype
    assert cs_tl.dtype == conv_state.dtype
    assert ss_tl.dtype == ssm_dtype
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)
    assert jnp.allclose(cs_tl.astype(jnp.float32), cs_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)
    assert jnp.allclose(ss_tl.astype(jnp.float32), ss_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)

    untouched = jnp.array([s for s in range(num_slots) if s not in touched_slots], dtype=jnp.int32)
    assert jnp.array_equal(cs_tl[untouched], conv_state[untouched])
    assert jnp.array_equal(ss_tl[untouched], ssm_state[untouched])
    if valid_tokens < num_tokens:
        assert jnp.array_equal(out_tl[valid_tokens:], jnp.zeros_like(out_tl[valid_tokens:]))


@pytest.mark.parametrize("ssm_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_ragged_ssm2_fused_decode_direct_kernel_parity(ssm_dtype, norm_before_gate):
    """Directly verify Path 1A mega-fused kernel (in-place Y_sh accumulation) on wide-group Nemotron B=64."""
    from ejkernel.kernels._tilelang.ragged_ssm2._impl import _get_fused_decode_ffi

    num_tokens, num_heads, head_dim, n_groups, ssm_state_size, num_slots = 64, 64, 64, 8, 128, 72
    dtype = jnp.bfloat16
    tensors = _make_ragged_ssm2_inputs(
        _SEED + 1090,
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        ssm_state_size=ssm_state_size,
        num_slots=num_slots,
        dtype=dtype,
        ssm_dtype=ssm_dtype,
        use_norm_weight=True,
    )
    conv_in, dt_raw, gate, conv_state, ssm_state, conv_weight, conv_bias, A_log, D, dt_bias, norm_weight = tensors
    inter = num_heads * head_dim
    conv_dim = conv_in.shape[1]
    projected_in_proj = jnp.concatenate([gate, conv_in, dt_raw], axis=-1)
    conv_weight_cl = conv_weight.T

    query_start_loc = jnp.arange(num_tokens + 1, dtype=jnp.int32)
    state_indices = jnp.arange(num_tokens, dtype=jnp.int32)
    distribution = jnp.array([num_tokens, num_tokens, num_tokens], dtype=jnp.int32)

    fused_ffi = _get_fused_decode_ffi(
        num_tokens=num_tokens,
        num_heads=num_heads,
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        num_slots=num_slots,
        num_qsl_seqs=num_tokens,
        num_state_indices=num_tokens,
        has_conv_bias=True,
        has_dt_bias=True,
        has_dt_limit=True,
        dt_min=0.001,
        dt_max=10.0,
        has_norm_weight=True,
        has_gate=True,
        norm_before_gate=norm_before_gate,
        norm_eps=1e-5,
        x_dtype=projected_in_proj.dtype,
        conv_state_dtype=conv_state.dtype,
        conv_weight_dtype=conv_weight_cl.dtype,
        conv_bias_dtype=conv_bias.dtype,
        dt_dtype=projected_in_proj.dtype,
        dt_bias_dtype=dt_bias.dtype,
        a_dtype=A_log.dtype,
        d_dtype=D.dtype,
        gate_dtype=projected_in_proj.dtype,
        norm_weight_dtype=norm_weight.dtype,
        ssm_dtype=ssm_state.dtype,
        conv_weight_channel_last=True,
        use_packed_proj=True,
        proj_dim=int(projected_in_proj.shape[1]),
        gate_offset=0,
        conv_offset=inter,
        dt_offset=inter + conv_dim,
    )
    dummy = jnp.empty((1, 1), dtype=projected_in_proj.dtype)
    out_tl, cs_tl, ss_tl = fused_ffi(
        projected_in_proj,
        dummy,
        dummy,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight_cl,
        conv_bias,
        A_log,
        D,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        distribution,
    )
    out_xla, cs_xla, ss_xla = _xla("ragged_ssm2")(
        None,
        None,
        None,
        jnp.array(conv_state),
        jnp.array(ssm_state),
        conv_weight_cl,
        conv_bias,
        A_log,
        D,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        distribution,
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=4,
        time_step_limit=(0.001, 10.0),
        norm_eps=1e-5,
        norm_n_groups=n_groups,
        norm_before_gate=norm_before_gate,
        is_decode=True,
        projected_in_proj=projected_in_proj,
        proj_offsets=(0, inter, inter + conv_dim),
    )

    tol = 2.5e-2
    assert jnp.allclose(out_tl.astype(jnp.float32), out_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)
    assert jnp.allclose(cs_tl.astype(jnp.float32), cs_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)
    assert jnp.allclose(ss_tl.astype(jnp.float32), ss_xla.astype(jnp.float32), atol=tol, rtol=1.5e-2)
