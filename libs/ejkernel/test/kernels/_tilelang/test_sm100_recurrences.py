# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""BF16 training geometry: check native, compiled forward and backward against XLA."""

from __future__ import annotations

import re
from collections import Counter

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._tilelang._chunked_delta_sm100 import is_sm100_gpu

from ._helpers import _SEED, _max_abs, _max_rel, _randn, _tl, _xla

pytestmark = pytest.mark.skipif(not is_sm100_gpu(), reason="requires Blackwell SM100/103")


def _check_training(name, inputs, run, fwd_tol, bwd_tol, *, rel_tol=None):
    def evaluate(fn, args):
        def loss(xs):
            y, state, dy, state_scale = run(fn, *xs)
            scalar = (y.astype(jnp.float32) * dy).sum() + state_scale * state.astype(jnp.float32).sum()
            return scalar, (y, state)

        return jax.grad(loss, has_aux=True)(args)

    native, reference = _tl(name), _xla(name)
    compiled = jax.jit(lambda xs: evaluate(native, xs)).lower(inputs).compile()
    # All three algorithms need at least three forward and two reverse stages.
    targets = set(re.findall(r'custom_call_target="(ejkernel_tilelang_tvm_ffi_[^"]+)"', compiled.as_text()))
    assert len(targets) >= 5, (name, targets)
    grads, results = compiled(inputs)
    if name in ("gated_delta_rule", "kda_chunk"):
        for x, y in zip(jax.tree.leaves((grads, results)), jax.tree.leaves(compiled(inputs)), strict=True):
            assert jnp.array_equal(x.view(jnp.uint8), y.view(jnp.uint8)), name
    if name == "state_space_v2":
        # An unused gate placeholder must not force a repeat of either
        # state-producing stage when saving the named SSM residuals.
        save = jax.checkpoint_policies.save_only_these_names(
            "ssm_fwd_out", "ssm_fwd_dA_cumsum", "ssm_fwd_prev_states", "ssm_fwd_chunk_gates"
        )
        remat = jax.checkpoint(lambda *args: run(native, *args), policy=save)

        def grad_remat(args):
            def loss(xs):
                y, state, dy, scale = remat(*xs)
                return (y.astype(jnp.float32) * dy).sum() + scale * state.astype(jnp.float32).sum()

            return jax.grad(loss)(args)

        replay = jax.jit(grad_remat).lower(inputs).compile()

        def calls(exe):
            return Counter(re.findall(r'custom_call_target="(ejkernel_tilelang_tvm_ffi_[^"]+)"', exe.as_text()))

        assert not calls(replay) - calls(compiled)
        for got, expected in zip(replay(inputs), grads, strict=True):
            assert jnp.array_equal(got, expected)
    ref_grads, ref_results = jax.jit(lambda xs: evaluate(reference, xs))(inputs)
    for actual, expected in zip(results, ref_results, strict=True):
        assert actual.shape == expected.shape
        assert _max_abs(actual, expected) < fwd_tol
    for i, (actual, expected, primal) in enumerate(zip(grads, ref_grads, inputs, strict=True)):
        assert actual.shape == expected.shape == primal.shape
        assert actual.dtype == expected.dtype == primal.dtype, (name, i, actual.dtype, expected.dtype, primal.dtype)
        diff = _max_abs(actual, expected)
        assert diff < bwd_tol or (rel_tol is not None and _max_rel(actual, expected) < rel_tol), (name, i, diff)


@pytest.mark.parametrize("wide", [False, True])
def test_grouped_gdr_bf16(wide):
    b, s, hq, hv, d = 2, 128, 4, 8, 128
    keys = jax.random.split(jax.random.key(_SEED + 526), 5)
    q, k, v = (_randn(keys[i], (b, s, heads, d), jnp.bfloat16, 0.25) for i, heads in enumerate((hq, hq, hv)))
    beta = (jax.random.uniform(keys[3], (b, s, hv)) * 0.6 + 0.1).astype(jnp.bfloat16)
    decay = (jax.random.normal(keys[4], (b, s, hv)) * 0.08 - 0.35).astype(jnp.bfloat16)
    if wide:
        # One chunk crosses the slow-path threshold only in the upper half.
        # Keep other heads narrow to check warp-uniform, per-head decisions.
        decay = decay.at[:, 32:62, 1].set(-2.25).at[:, 62:64, 1].set(0.125)

    def run(fn, *args):
        y, state = fn(*args, use_chunked=True, chunk_size=64, use_qk_l2norm=True)
        return y, state, 1.0, 0.125

    _check_training("gated_delta_rule", (q, k, v, beta, decay), run, 0.035, 0.075)


@pytest.mark.parametrize(("normalize", "wide"), [(True, False), (False, False), (True, True)])
def test_kda_chunk_bf16(normalize, wide):
    b, h, s, d = 1, 4, 256, 128
    keys = jax.random.split(jax.random.key(_SEED + 919 + int(normalize)), 6)
    q, k, v = (_randn(keys[i], (b, h, s, d), jnp.bfloat16, 0.25) for i in range(3))
    beta = jax.random.uniform(keys[3], (b, h, s)) * 0.6 + 0.1
    decay = -jax.random.uniform(keys[4], (b, h, s, d)) * 0.5 - 0.05
    if wide:
        # Channel 111 must participate in the 128-channel fast-exp guard.
        decay = decay.at[:, :, 64:128, 111].set(-1.125)
    h0 = _randn(keys[5], (b, h, d, d), jnp.float32)

    def run(fn, *args):
        y, state = fn(*args, chunk_size=64, use_qk_l2norm=normalize, precision="default")
        return y, state, 1.0, 0.125

    _check_training("kda_chunk", (q, k, v, beta, decay, h0), run, 0.03, 0.06)


def test_kda_packed_chunk_states_bf16():
    # A run boundary inside a chunk, a live initial state, a final partial
    # chunk and cotangents for both the intermediate and the final states.
    b, h, s, d = 2, 2, 205, 128
    keys = jax.random.split(jax.random.key(_SEED + 924), 7)
    q, k, v = (_randn(keys[i], (b, h, s, d), jnp.bfloat16, 0.2) for i in range(3))
    beta = 0.6 * jax.random.uniform(keys[3], (b, h, s)) + 0.1
    decay = -0.5 * jax.random.uniform(keys[4], (b, h, s, d)) - 0.05
    h0 = _randn(keys[5], (b, h, d, d), jnp.float32, 0.1)
    dy = _randn(keys[6], (b, h, s, d), jnp.float32, 0.25)
    segments = jnp.arange(s)[None, :] // jnp.array([[79], [131]])

    def run(fn, *args):
        y, final, post = fn(
            *args,
            segment_ids=segments,
            chunk_size=128,
            continue_initial_state=True,
            return_chunk_states=True,
            precision="default",
        )
        assert post.shape == (b, 2, h, d, d)
        return y, jnp.concatenate((final[:, None], post), axis=1), dy, 0.0625

    _check_training("kda_chunk", (q, k, v, beta, decay, h0), run, 0.03, 0.06)


@pytest.mark.parametrize("packed", [True, False])
def test_nemotron_ssm_bf16(packed):
    b, s, h, p, g, n = 1, 256, 64, 64, 8, 128
    keys = jax.random.split(jax.random.key(_SEED + 902 + 10 * int(packed)), 10)
    x = _randn(keys[0], (b, s, h, p), jnp.bfloat16, 0.08)
    a = -(jax.random.uniform(keys[1], (h,)) * 0.4 + 0.05)
    bp, c = (_randn(keys[i], (b, s, g, n), jnp.bfloat16, 0.08) for i in (2, 3))
    d = _randn(keys[4], (h,), jnp.float32, 0.25)
    dt = _randn(keys[5], (b, s, h), jnp.float32, 1.5) - 1.5
    bias = _randn(keys[6], (h,), jnp.float32, 0.5) - 0.5
    gate = _randn(keys[7], (b, s, h * p), jnp.bfloat16, 0.3)
    h0 = _randn(keys[8], (b, h, p, n), jnp.float32, 0.05)
    dy = _randn(keys[9], (b, s, h * p), jnp.float32, 0.05)
    pos = jnp.arange(s, dtype=jnp.int32)[None, :]
    segments = jnp.where(pos < 240, pos // 90, -1) if packed else None

    def run(fn, x, a, bp, c, d, dt, bias, gate, h0):
        step = jnp.clip(jax.nn.softplus(dt + bias), 0.01, 0.35)
        y, state, _ = fn(
            x,
            a,
            bp,
            c,
            d,
            step,
            gate=gate,
            initial_state=h0,
            n_groups=g,
            segment_ids=segments,
            use_gated_rmsnorm=True,
            rmsnorm_eps=1e-5,
            chunk_size=128,
        )
        return y, state, dy, 0.05

    _check_training("state_space_v2", (x, a, bp, c, d, dt, bias, gate, h0), run, 0.035, 0.15, rel_tol=0.05)
