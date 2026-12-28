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

"""Forward and custom-VJP backward parity tests for :class:`RMSNormGated`."""

from __future__ import annotations

import jax
import numpy as np
import pytest
import spectrax as spx
from easydel.layers.norms import RMSNormGated
from easydel.layers.norms._norms import _rmsnorm_gated_fn, _rmsnorm_gated_fwd
from jax import lax
from jax import numpy as jnp


def _naive_rmsnorm_gated(
    hidden_states: jax.Array,
    gate: jax.Array | None,
    weight: jax.Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> jax.Array:
    """Plain-autograd reference matching the original ``RMSNormGated.forward``."""
    input_dtype = hidden_states.dtype
    hs = hidden_states.astype(jnp.float32)
    gate_fn = jax.nn.silu if activation == "silu" else jax.nn.sigmoid
    activated_gate = None if gate is None else gate_fn(gate.astype(jnp.float32))
    if activated_gate is not None and not norm_before_gate:
        hs = hs * activated_gate

    orig_shape = hs.shape
    if n_groups > 1:
        hs = hs.reshape(*orig_shape[:-1], n_groups, orig_shape[-1] // n_groups)
    if not rms_norm:
        hs = hs - jnp.mean(hs, axis=-1, keepdims=True)
    hs = hs * lax.rsqrt(jnp.mean(jnp.square(hs), axis=-1, keepdims=True) + eps)
    if n_groups > 1:
        hs = hs.reshape(orig_shape)

    hs = weight.astype(jnp.float32) * hs
    if activated_gate is not None and norm_before_gate:
        hs = hs * activated_gate
    return hs.astype(input_dtype)


def _make_inputs(
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    *,
    with_gate: bool = True,
    weight_dtype: jnp.dtype | None = None,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal(shape), dtype=dtype)
    gate = jnp.asarray(rng.standard_normal(shape), dtype=dtype) if with_gate else None
    w_dtype = dtype if weight_dtype is None else weight_dtype
    weight = jnp.asarray(rng.standard_normal((shape[-1],)) * 0.5 + 1.0, dtype=w_dtype)
    cotangent = jnp.asarray(rng.standard_normal(shape), dtype=jnp.float32)
    return x, gate, weight, cotangent


def _tolerances(dtype: jnp.dtype) -> tuple[float, float]:
    if dtype == jnp.float32:
        return 1e-5, 1e-5
    return 2e-2, 2e-2


def _assert_close(actual: jax.Array, expected: jax.Array, dtype: jnp.dtype) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    rtol, atol = _tolerances(dtype)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("rms_norm", [False, True])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("n_groups", [1, 8])
@pytest.mark.parametrize("with_gate", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_rmsnorm_gated_vjp_parity_all_modes(
    norm_before_gate: bool,
    rms_norm: bool,
    activation: str,
    n_groups: int,
    with_gate: bool,
    dtype: jnp.dtype,
):
    """Forward and ``(dx, dgate, dweight)`` match naive autograd across every flag combination."""
    eps = 1e-5
    x, gate, weight, cotangent = _make_inputs((2, 8, 64), dtype, with_gate=with_gate, seed=7)

    def _loss(fn, h, g, w):
        out = fn(h, g, w, eps, activation, n_groups, norm_before_gate, rms_norm)
        return jnp.sum(out.astype(jnp.float32) * cotangent), out

    (_, actual_out), actual_grads = jax.jit(
        jax.value_and_grad(lambda h, g, w: _loss(_rmsnorm_gated_fn, h, g, w), argnums=(0, 1, 2), has_aux=True)
    )(x, gate, weight)
    (_, ref_out), ref_grads = jax.jit(
        jax.value_and_grad(lambda h, g, w: _loss(_naive_rmsnorm_gated, h, g, w), argnums=(0, 1, 2), has_aux=True)
    )(x, gate, weight)

    _assert_close(actual_out, ref_out, dtype)
    _assert_close(actual_grads[0], ref_grads[0], dtype)
    if with_gate:
        assert actual_grads[1] is not None and ref_grads[1] is not None
        _assert_close(actual_grads[1], ref_grads[1], dtype)
    else:
        assert actual_grads[1] is None
        assert ref_grads[1] is None
    _assert_close(actual_grads[2], ref_grads[2], dtype)


@pytest.mark.parametrize("shape", [(32,), (6, 32), (2, 5, 32), (2, 3, 4, 32)])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_rmsnorm_gated_vjp_arbitrary_leading_dims(shape: tuple[int, ...], norm_before_gate: bool):
    """Works for 1-D through 4-D inputs with grouped normalization."""
    eps = 1e-6
    x, gate, weight, cotangent = _make_inputs(shape, jnp.float32, with_gate=True, seed=13)

    def _run(fn):
        return jax.value_and_grad(
            lambda h, g, w: jnp.sum(fn(h, g, w, eps, "silu", 4, norm_before_gate, False) * cotangent),
            argnums=(0, 1, 2),
        )(x, gate, weight)

    actual_val, actual_grads = _run(_rmsnorm_gated_fn)
    ref_val, ref_grads = _run(_naive_rmsnorm_gated)

    np.testing.assert_allclose(np.asarray(actual_val), np.asarray(ref_val), rtol=1e-5, atol=1e-5)
    for actual, expected in zip(actual_grads, ref_grads, strict=True):
        _assert_close(actual, expected, jnp.float32)


@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("rms_norm", [False, True])
def test_rmsnorm_gated_vjp_mixed_bf16_activation_fp32_weight(norm_before_gate: bool, rms_norm: bool):
    """BF16 activations with FP32 norm weights preserve each primal's dtype in gradients."""
    eps = 1e-5
    x, gate, weight, cotangent = _make_inputs(
        (2, 6, 32), jnp.bfloat16, with_gate=True, weight_dtype=jnp.float32, seed=29
    )

    def _run(fn):
        return jax.value_and_grad(
            lambda h, g, w: jnp.sum(
                fn(h, g, w, eps, "silu", 8, norm_before_gate, rms_norm).astype(jnp.float32) * cotangent
            ),
            argnums=(0, 1, 2),
        )(x, gate, weight)

    actual_val, actual_grads = _run(_rmsnorm_gated_fn)
    ref_val, ref_grads = _run(_naive_rmsnorm_gated)

    np.testing.assert_allclose(np.asarray(actual_val), np.asarray(ref_val), rtol=2e-2, atol=2e-2)
    _assert_close(actual_grads[0], ref_grads[0], jnp.bfloat16)
    assert actual_grads[1] is not None and ref_grads[1] is not None
    _assert_close(actual_grads[1], ref_grads[1], jnp.bfloat16)
    assert actual_grads[2].dtype == jnp.float32
    _assert_close(actual_grads[2], ref_grads[2], jnp.float32)


@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("rms_norm", [False, True])
@pytest.mark.parametrize("with_gate", [False, True])
def test_rmsnorm_gated_module_jit_and_spx_value_and_grad(norm_before_gate: bool, rms_norm: bool, with_gate: bool):
    """``RMSNormGated`` matches naive autograd through ``spx.value_and_grad`` and ``jax.jit``."""
    hidden_size, n_groups, eps = 64, 8, 1e-5
    norm = RMSNormGated(
        hidden_size,
        eps=eps,
        dtype=jnp.bfloat16,
        param_dtype=jnp.float32,
        activation="silu",
        n_groups=n_groups,
        norm_before_gate=norm_before_gate,
        rms_norm=rms_norm,
        rngs=spx.Rngs(0),
    )
    x, gate, weight, cotangent = _make_inputs(
        (2, 8, hidden_size), jnp.bfloat16, with_gate=with_gate, weight_dtype=jnp.float32, seed=41
    )
    norm.weight.value = weight

    def _module_loss(model: RMSNormGated, h: jax.Array, g: jax.Array | None):
        out = model(h, g)
        return jnp.sum(out.astype(jnp.float32) * cotangent), out

    (actual_loss, actual_out), mod_grads = spx.jit(spx.value_and_grad(_module_loss, has_aux=True))(norm, x, gate)
    dx, dg = spx.jit(
        lambda model, h, g: jax.grad(
            lambda hi, gi: jnp.sum(model(hi, gi).astype(jnp.float32) * cotangent),
            argnums=(0, 1),
        )(h, g)
    )(norm, x, gate)

    def _ref_loss(w: jax.Array, h: jax.Array, g: jax.Array | None):
        out = _naive_rmsnorm_gated(h, g, w, eps, "silu", n_groups, norm_before_gate, rms_norm)
        return jnp.sum(out.astype(jnp.float32) * cotangent), out

    (ref_loss, ref_out), (ref_dw, ref_dx, ref_dg) = jax.jit(
        jax.value_and_grad(_ref_loss, argnums=(0, 1, 2), has_aux=True)
    )(weight, x, gate)

    np.testing.assert_allclose(np.asarray(actual_loss), np.asarray(ref_loss), rtol=2e-2, atol=2e-2)
    _assert_close(actual_out, ref_out, jnp.bfloat16)
    _assert_close(dx, ref_dx, jnp.bfloat16)
    _assert_close(mod_grads["parameters"]["weight"], ref_dw, jnp.float32)
    if with_gate:
        assert dg is not None and ref_dg is not None
        _assert_close(dg, ref_dg, jnp.bfloat16)
    else:
        assert dg is None and ref_dg is None


@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("rms_norm", [False, True])
@pytest.mark.parametrize("mode", ["shared_weight", "batched_weight", "unbatched_gate", "no_gate"])
def test_rmsnorm_gated_vjp_under_vmap(norm_before_gate: bool, rms_norm: bool, mode: str):
    """Both ``grad(vmap(...))`` and ``vmap(grad(...))`` match naive autograd across ``in_axes`` patterns."""
    eps, n_groups, hidden_size = 1e-5, 8, 32
    batch, seq = 4, 6
    rng = np.random.default_rng(53)
    x = jnp.asarray(rng.standard_normal((batch, seq, hidden_size)), dtype=jnp.float32)
    cotangent = jnp.asarray(rng.standard_normal((batch, seq, hidden_size)), dtype=jnp.float32)

    if mode == "shared_weight":
        gate = jnp.asarray(rng.standard_normal((batch, seq, hidden_size)), dtype=jnp.float32)
        weight = jnp.asarray(rng.standard_normal((hidden_size,)) * 0.5 + 1.0, dtype=jnp.float32)
        in_axes = (0, 0, None)
    elif mode == "batched_weight":
        gate = jnp.asarray(rng.standard_normal((batch, seq, hidden_size)), dtype=jnp.float32)
        weight = jnp.asarray(rng.standard_normal((batch, hidden_size)) * 0.5 + 1.0, dtype=jnp.float32)
        in_axes = (0, 0, 0)
    elif mode == "unbatched_gate":
        gate = jnp.asarray(rng.standard_normal((seq, hidden_size)), dtype=jnp.float32)
        weight = jnp.asarray(rng.standard_normal((hidden_size,)) * 0.5 + 1.0, dtype=jnp.float32)
        in_axes = (0, None, None)
    else:
        gate = None
        weight = jnp.asarray(rng.standard_normal((hidden_size,)) * 0.5 + 1.0, dtype=jnp.float32)
        in_axes = (0, None, None)

    def _vmapped(fn, h, g, w):
        return jax.vmap(
            lambda hi, gi, wi: fn(hi, gi, wi, eps, "silu", n_groups, norm_before_gate, rms_norm),
            in_axes=in_axes,
        )(h, g, w)

    # 1. grad(vmap(...))
    actual_out = _vmapped(_rmsnorm_gated_fn, x, gate, weight)
    ref_out = _vmapped(_naive_rmsnorm_gated, x, gate, weight)
    _assert_close(actual_out, ref_out, jnp.float32)

    actual_grads = jax.grad(
        lambda h, g, w: jnp.sum(_vmapped(_rmsnorm_gated_fn, h, g, w) * cotangent), argnums=(0, 1, 2)
    )(x, gate, weight)
    ref_grads = jax.grad(
        lambda h, g, w: jnp.sum(_vmapped(_naive_rmsnorm_gated, h, g, w) * cotangent), argnums=(0, 1, 2)
    )(x, gate, weight)

    _assert_close(actual_grads[0], ref_grads[0], jnp.float32)
    if gate is not None:
        assert actual_grads[1] is not None and ref_grads[1] is not None
        _assert_close(actual_grads[1], ref_grads[1], jnp.float32)
    else:
        assert actual_grads[1] is None and ref_grads[1] is None
    _assert_close(actual_grads[2], ref_grads[2], jnp.float32)

    # 2. vmap(grad(...))
    def _per_sample_grad(fn):
        return jax.vmap(
            jax.grad(
                lambda hi, gi, wi, ci: jnp.sum(fn(hi, gi, wi, eps, "silu", n_groups, norm_before_gate, rms_norm) * ci),
                argnums=(0, 1, 2),
            ),
            in_axes=(*in_axes, 0),
        )(x, gate, weight, cotangent)

    actual_vgrad = _per_sample_grad(_rmsnorm_gated_fn)
    ref_vgrad = _per_sample_grad(_naive_rmsnorm_gated)

    _assert_close(actual_vgrad[0], ref_vgrad[0], jnp.float32)
    if gate is not None:
        assert actual_vgrad[1] is not None and ref_vgrad[1] is not None
        _assert_close(actual_vgrad[1], ref_vgrad[1], jnp.float32)
    else:
        assert actual_vgrad[1] is None and ref_vgrad[1] is None
    _assert_close(actual_vgrad[2], ref_vgrad[2], jnp.float32)


@pytest.mark.parametrize("with_gate", [False, True])
@pytest.mark.parametrize("argnums", [0, (0, 2), (0, 1, 2)])
def test_rmsnorm_gated_vjp_partial_argnums(with_gate: bool, argnums):
    """Differentiating any subset of ``(hidden_states, gate, weight)`` works for both gated and ungated calls."""
    eps = 1e-5
    x, gate, weight, cotangent = _make_inputs((2, 4, 32), jnp.float32, with_gate=with_gate, seed=67)

    def _run(fn):
        return jax.grad(
            lambda h, g, w: jnp.sum(fn(h, g, w, eps, "sigmoid", 4, False, True) * cotangent),
            argnums=argnums,
        )(x, gate, weight)

    actual = _run(_rmsnorm_gated_fn)
    expected = _run(_naive_rmsnorm_gated)
    for a, e in zip(jax.tree_util.tree_leaves(actual), jax.tree_util.tree_leaves(expected), strict=True):
        _assert_close(a, e, jnp.float32)


@pytest.mark.parametrize("rms_norm", [True, False])
@pytest.mark.parametrize("with_gate", [True, False])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_rmsnorm_gated_vjp_residual_memory_contract(rms_norm: bool, with_gate: bool, norm_before_gate: bool):
    """Forward residuals keep only original-dtype inputs, 1-D weight, and compact per-group fp32 stats."""
    batch, seq, hidden_size, n_groups = 2, 16, 64, 8
    x, gate, weight, cotangent = _make_inputs((batch, seq, hidden_size), jnp.bfloat16, with_gate=with_gate, seed=79)

    out, residuals = _rmsnorm_gated_fwd(x, gate, weight, 1e-5, "silu", n_groups, norm_before_gate, rms_norm)
    res_hs, res_gate, res_weight, res_rstd, res_mean = residuals

    assert out.shape == (batch, seq, hidden_size)
    assert out.dtype == jnp.bfloat16

    # Inputs are saved in original bf16 (never promoted to full-shape fp32).
    assert res_hs.shape == (batch, seq, hidden_size)
    assert res_hs.dtype == jnp.bfloat16
    if with_gate:
        assert res_gate is not None
        assert res_gate.shape == (batch, seq, hidden_size)
        assert res_gate.dtype == jnp.bfloat16
    else:
        assert res_gate is None
    assert res_weight.shape == (hidden_size,)
    assert res_weight.dtype == jnp.bfloat16

    # Only compact per-group statistics are float32.
    assert res_rstd.shape == (batch, seq, n_groups, 1)
    assert res_rstd.dtype == jnp.float32
    if rms_norm:
        assert res_mean is None
    else:
        assert res_mean is not None
        assert res_mean.shape == (batch, seq, n_groups, 1)
        assert res_mean.dtype == jnp.float32

    # Ensure zero full-size float32 tensors appear anywhere in the residual pytree.
    for leaf in jax.tree_util.tree_leaves(residuals):
        assert not (leaf.dtype == jnp.float32 and leaf.shape == (batch, seq, hidden_size))

    # Backward jaxpr must insert an optimization_barrier so XLA HloCSE cannot pin
    # forward's float32 upcasts/silu intermediates across layers.
    jaxpr = jax.make_jaxpr(
        jax.value_and_grad(
            lambda h, g, w: jnp.sum(
                _rmsnorm_gated_fn(h, g, w, 1e-5, "silu", n_groups, norm_before_gate, rms_norm).astype(jnp.float32)
                * cotangent
            ),
            argnums=(0, 1, 2),
        )
    )(x, gate, weight)
    assert "optimization_barrier" in str(jaxpr)


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("rms_norm", [False, True])
def test_rmsnorm_gated_vjp_zero_inputs_are_finite(activation: str, norm_before_gate: bool, rms_norm: bool):
    """Exact-zero hidden states and gates produce finite outputs and gradients matching naive autograd."""
    shape = (2, 4, 32)
    x = jnp.zeros(shape, dtype=jnp.float32)
    gate = jnp.zeros(shape, dtype=jnp.float32)
    weight = jnp.ones((32,), dtype=jnp.float32)
    cotangent = jnp.asarray(np.random.default_rng(91).standard_normal(shape), dtype=jnp.float32)

    def _run(fn):
        return jax.value_and_grad(
            lambda h, g, w: jnp.sum(fn(h, g, w, 1e-5, activation, 4, norm_before_gate, rms_norm) * cotangent),
            argnums=(0, 1, 2),
        )(x, gate, weight)

    actual_val, actual_grads = _run(_rmsnorm_gated_fn)
    ref_val, ref_grads = _run(_naive_rmsnorm_gated)

    assert np.isfinite(np.asarray(actual_val))
    np.testing.assert_allclose(np.asarray(actual_val), np.asarray(ref_val), rtol=1e-5, atol=1e-5)
    for actual, expected in zip(actual_grads, ref_grads, strict=True):
        assert np.all(np.isfinite(np.asarray(actual)))
        _assert_close(actual, expected, jnp.float32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
