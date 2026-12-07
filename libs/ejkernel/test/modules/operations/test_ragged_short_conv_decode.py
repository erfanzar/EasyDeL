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

"""Tests for ``ragged_short_conv_decode`` (XLA reference, Pallas TPU parity, and contracts)."""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules.operations import ragged_short_conv_decode


def _numpy_reference(
    x: np.ndarray,
    conv_state: np.ndarray,
    token_slots: np.ndarray,
    weight: np.ndarray | None = None,
    *,
    dynamic_weight: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    residual_scale: np.ndarray | float | None = None,
    output_scale: float | None = None,
    valid_mask: np.ndarray | None = None,
    activation: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy fp32 reference matching the documented chronological contract."""
    num_tokens, channels = x.shape
    max_slots, _, d_conv = conv_state.shape
    out = np.zeros((num_tokens, channels), dtype=np.float32)
    new_state = np.array(conv_state, copy=True)

    for t in range(num_tokens):
        slot = int(token_slots[t])
        is_valid = 0 <= slot < max_slots and (valid_mask is None or bool(valid_mask[t]))
        if not is_valid:
            continue
        x_t = x[t].astype(np.float32)
        if d_conv > 1:
            hist = conv_state[slot, :, 1:].astype(np.float32)
            win = np.concatenate([hist, x_t[:, None]], axis=-1)
            new_state[slot, :, :-1] = conv_state[slot, :, 1:]
            new_state[slot, :, -1] = x[t].astype(conv_state.dtype)
        else:
            win = x_t[:, None]
            new_state[slot, :, 0] = x[t].astype(conv_state.dtype)

        eff_w = np.zeros((channels, d_conv), dtype=np.float32)
        if weight is not None:
            eff_w = eff_w + weight.astype(np.float32)
        if dynamic_weight is not None:
            num_heads = dynamic_weight.shape[1]
            head_dim = channels // num_heads
            dw_rep = np.repeat(dynamic_weight[t].astype(np.float32), head_dim, axis=0)
            eff_w = eff_w + dw_rep

        acc = win[:, 0] * eff_w[:, 0]
        for j in range(1, d_conv):
            acc = acc + win[:, j] * eff_w[:, j]

        if bias is not None:
            acc = acc + bias.astype(np.float32)
        if activation in ("silu", "swish"):
            acc = acc / (1.0 + np.exp(-acc))
        if residual_scale is not None:
            scale_val = (
                np.float32(residual_scale)
                if isinstance(residual_scale, (int, float))
                else residual_scale.astype(np.float32)
            )
            acc = x_t + scale_val * acc
        if output_scale is not None:
            acc = acc * np.float32(output_scale)
        out[t] = acc

    return out, new_state


@pytest.mark.cpu_ok
def test_ragged_short_conv_decode_registry_and_signatures():
    """Both XLA and TPU Pallas backends are registered with matching signatures."""
    xla_impl = kernel_registry.get("ragged_short_conv_decode", platform=Platform.XLA, backend=Backend.ANY)
    pallas_impl = kernel_registry.get("ragged_short_conv_decode", platform=Platform.PALLAS, backend=Backend.TPU)
    assert callable(xla_impl)
    assert callable(pallas_impl)
    assert kernel_registry.validate_signatures("ragged_short_conv_decode") is True

    sig = inspect.signature(ragged_short_conv_decode)
    assert list(sig.parameters) == [
        "x",
        "conv_state",
        "token_slots",
        "weight",
        "dynamic_weight",
        "bias",
        "residual_scale",
        "output_scale",
        "valid_mask",
        "activation",
        "platform",
        "cfg",
    ]


@pytest.mark.parametrize("channels", [1024, 2304])
@pytest.mark.parametrize("num_tokens", [1, 16, 32, 64])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_ragged_short_conv_decode_static_parity(channels, num_tokens, dtype, activation):
    """Static depthwise taps (Inkling 2 Mini C=1024/2304, d_conv=4) match NumPy ref and TPU Pallas == XLA."""
    rng = np.random.default_rng(17 + channels + num_tokens)
    max_slots = max(128, num_tokens + 16)
    d_conv = 4
    x_np = rng.standard_normal((num_tokens, channels)).astype(np.float32) * 0.5
    state_np = rng.standard_normal((max_slots, channels, d_conv)).astype(np.float32) * 0.5
    w_np = rng.standard_normal((channels, d_conv)).astype(np.float32) * 0.25
    b_np = rng.standard_normal((channels,)).astype(np.float32) * 0.1
    rs_np = rng.standard_normal((channels,)).astype(np.float32) * 0.3

    slots_np = rng.choice(max_slots, size=num_tokens, replace=False).astype(np.int32)
    if num_tokens >= 4:
        slots_np[-1] = -1
        slots_np[-2] = max_slots + 3
    valid_np = np.ones((num_tokens,), dtype=bool)
    if num_tokens >= 8:
        valid_np[0] = False

    x = jnp.asarray(x_np, dtype=dtype)
    state = jnp.asarray(state_np, dtype=dtype)
    slots = jnp.asarray(slots_np, dtype=jnp.int32)
    weight = jnp.asarray(w_np, dtype=dtype)
    bias = jnp.asarray(b_np, dtype=dtype)
    res_scale = jnp.asarray(rs_np, dtype=dtype)
    valid_mask = jnp.asarray(valid_np, dtype=jnp.bool_)

    ref_out, ref_state = _numpy_reference(
        np.asarray(x, np.float32),
        np.asarray(state),
        slots_np,
        np.asarray(weight, np.float32),
        bias=np.asarray(bias, np.float32),
        residual_scale=np.asarray(res_scale, np.float32),
        valid_mask=valid_np,
        activation=activation,
    )

    out_xla, st_xla = ragged_short_conv_decode(
        x,
        jnp.array(state, copy=True),
        slots,
        weight,
        bias=bias,
        residual_scale=res_scale,
        valid_mask=valid_mask,
        activation=activation,
        platform="xla",
    )
    tol = 2e-2 if dtype == jnp.bfloat16 else 1e-5
    assert out_xla.shape == (num_tokens, channels)
    assert out_xla.dtype == dtype
    assert st_xla.shape == state.shape
    assert st_xla.dtype == dtype
    np.testing.assert_allclose(np.asarray(out_xla, np.float32), ref_out, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(st_xla, np.float32), ref_state.astype(np.float32), atol=1e-5)

    # Inactive rows must be exact zeros.
    inactive = (slots_np < 0) | (slots_np >= max_slots) | (~valid_np)
    if np.any(inactive):
        np.testing.assert_array_equal(np.asarray(out_xla, np.float32)[inactive], 0.0)

    if jax.devices()[0].platform == "tpu":
        out_pallas, st_pallas = ragged_short_conv_decode(
            x,
            jnp.array(state, copy=True),
            slots,
            weight,
            bias=bias,
            residual_scale=res_scale,
            valid_mask=valid_mask,
            activation=activation,
            platform="pallas",
        )
        np.testing.assert_allclose(
            np.asarray(out_pallas, np.float32),
            np.asarray(out_xla, np.float32),
            atol=1e-5 if dtype == jnp.float32 else 2e-2,
            rtol=1e-5 if dtype == jnp.float32 else 2e-2,
        )
        np.testing.assert_array_equal(np.asarray(st_pallas), np.asarray(st_xla))


@pytest.mark.parametrize(("channels", "num_heads"), [(1024, 8), (256, 2)])
@pytest.mark.parametrize("with_static", [False, True])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_ragged_short_conv_decode_dynamic_parity(channels, num_heads, with_static, dtype):
    """Dynamic per-head taps (Inkling 2 Mini C=1024/H=8 and TP4 C=256/H=2) match NumPy ref and TPU Pallas == XLA."""
    rng = np.random.default_rng(42 + channels + int(with_static))
    num_tokens = 32
    max_slots = 128
    d_conv = 4
    x = jnp.asarray(rng.standard_normal((num_tokens, channels)) * 0.5, dtype=dtype)
    state = jnp.asarray(rng.standard_normal((max_slots, channels, d_conv)) * 0.5, dtype=dtype)
    weight = jnp.asarray(rng.standard_normal((channels, d_conv)) * 0.2, dtype=dtype) if with_static else None
    dyn_weight = jnp.asarray(rng.standard_normal((num_tokens, num_heads, d_conv)) * 0.25, dtype=dtype)
    slots_np = rng.choice(max_slots, size=num_tokens, replace=False).astype(np.int32)
    slots_np[3] = -1
    slots_np[19] = -5
    slots = jnp.asarray(slots_np, dtype=jnp.int32)

    ref_out, ref_state = _numpy_reference(
        np.asarray(x, np.float32),
        np.asarray(state),
        slots_np,
        np.asarray(weight, np.float32) if weight is not None else None,
        dynamic_weight=np.asarray(dyn_weight, np.float32),
    )

    out_xla, st_xla = ragged_short_conv_decode(
        x,
        jnp.array(state, copy=True),
        slots,
        weight,
        dynamic_weight=dyn_weight,
        platform="xla",
    )
    tol = 2e-2 if dtype == jnp.bfloat16 else 1e-5
    np.testing.assert_allclose(np.asarray(out_xla, np.float32), ref_out, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(st_xla, np.float32), ref_state.astype(np.float32), atol=1e-5)

    if jax.devices()[0].platform == "tpu":
        out_pallas, st_pallas = ragged_short_conv_decode(
            x,
            jnp.array(state, copy=True),
            slots,
            weight,
            dynamic_weight=dyn_weight,
            platform="pallas",
        )
        np.testing.assert_allclose(
            np.asarray(out_pallas, np.float32),
            np.asarray(out_xla, np.float32),
            atol=1e-5 if dtype == jnp.float32 else 2e-2,
            rtol=1e-5 if dtype == jnp.float32 else 2e-2,
        )
        np.testing.assert_array_equal(np.asarray(st_pallas), np.asarray(st_xla))


def test_ragged_short_conv_decode_scalar_residual_and_output_scale_parity():
    """Verify residual_scale=1.0 + output_scale matches Inkling 2 (conv_out + x) * out_scale and scalar==vector."""
    rng = np.random.default_rng(2026)
    num_tokens, channels, num_heads, max_slots, d_conv = 16, 1024, 8, 64, 4
    out_scale_static = float(1.0 / np.sqrt(d_conv + 1))
    out_scale_dyn = float(1.0 / np.sqrt(2 * d_conv + 1))

    x = jnp.asarray(rng.standard_normal((num_tokens, channels)) * 0.5, jnp.float32)
    state = jnp.asarray(rng.standard_normal((max_slots, channels, d_conv)) * 0.5, jnp.bfloat16)
    weight = jnp.asarray(rng.standard_normal((channels, d_conv)) * 0.25, jnp.float32)
    dyn_weight = jnp.asarray(rng.standard_normal((num_tokens, num_heads, d_conv)) * 0.25, jnp.float32)
    slots_np = rng.choice(max_slots, size=num_tokens, replace=False).astype(np.int32)
    slots_np[-1] = -1
    slots = jnp.asarray(slots_np, dtype=jnp.int32)

    for dw, scale in ((None, out_scale_static), (dyn_weight, out_scale_dyn)):
        ref_out, ref_state = _numpy_reference(
            np.asarray(x, np.float32),
            np.asarray(state),
            slots_np,
            np.asarray(weight, np.float32),
            dynamic_weight=np.asarray(dw, np.float32) if dw is not None else None,
            residual_scale=1.0,
            output_scale=scale,
        )
        out_xla, st_xla = ragged_short_conv_decode(
            x,
            jnp.array(state, copy=True),
            slots,
            weight,
            dynamic_weight=dw,
            residual_scale=1.0,
            output_scale=scale,
            platform="xla",
        )
        np.testing.assert_allclose(np.asarray(out_xla), ref_out, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(np.asarray(st_xla), ref_state)

        # Scalar 0-D array residual_scale must match 1-D constant vector exactly (no silent semantic flip).
        out_arr0, _ = ragged_short_conv_decode(
            x,
            jnp.array(state, copy=True),
            slots,
            weight,
            dynamic_weight=dw,
            residual_scale=jnp.asarray(0.75, dtype=jnp.float32),
            output_scale=scale,
            platform="xla",
        )
        out_vec, _ = ragged_short_conv_decode(
            x,
            jnp.array(state, copy=True),
            slots,
            weight,
            dynamic_weight=dw,
            residual_scale=jnp.full((channels,), 0.75, dtype=jnp.float32),
            output_scale=scale,
            platform="xla",
        )
        np.testing.assert_allclose(np.asarray(out_arr0), np.asarray(out_vec), atol=1e-5, rtol=1e-5)

        if jax.devices()[0].platform == "tpu":
            out_pallas, st_pallas = ragged_short_conv_decode(
                x,
                jnp.array(state, copy=True),
                slots,
                weight,
                dynamic_weight=dw,
                residual_scale=1.0,
                output_scale=scale,
                platform="pallas",
            )
            np.testing.assert_allclose(np.asarray(out_pallas), np.asarray(out_xla), atol=1e-5, rtol=1e-5)
            np.testing.assert_array_equal(np.asarray(st_pallas), np.asarray(st_xla))


def test_ragged_short_conv_decode_unaligned_channels_fallback():
    """Channels not divisible by 128 cleanly fall back to XLA on Pallas TPU and match reference."""
    rng = np.random.default_rng(99)
    num_tokens, channels, max_slots, d_conv = 8, 96, 32, 4
    x = jnp.asarray(rng.standard_normal((num_tokens, channels)), jnp.float32)
    state = jnp.asarray(rng.standard_normal((max_slots, channels, d_conv)), jnp.float32)
    weight = jnp.asarray(rng.standard_normal((channels, d_conv)), jnp.float32)
    slots_np = np.array([0, 3, -1, 7, 15, 2, 31, 40], dtype=np.int32)
    slots = jnp.asarray(slots_np, dtype=jnp.int32)

    ref_out, ref_state = _numpy_reference(
        np.asarray(x),
        np.asarray(state),
        slots_np,
        np.asarray(weight),
    )
    out, updated_state = ragged_short_conv_decode(
        x,
        jnp.array(state, copy=True),
        slots,
        weight,
        platform="auto",
    )
    np.testing.assert_allclose(np.asarray(out), ref_out, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(updated_state), ref_state, atol=1e-5, rtol=1e-5)


def test_ragged_short_conv_decode_d_conv_1_and_mixed_dtypes():
    """Verify d_conv=1 and fp32 x with bf16 conv_state (Inkling 2 _short_conv.py dtype pair)."""
    rng = np.random.default_rng(123)
    num_tokens, channels, max_slots, d_conv = 16, 256, 32, 1
    x = jnp.asarray(rng.standard_normal((num_tokens, channels)), jnp.float32)
    state = jnp.asarray(rng.standard_normal((max_slots, channels, d_conv)), jnp.bfloat16)
    weight = jnp.asarray(rng.standard_normal((channels, d_conv)), jnp.float32)
    slots_np = np.arange(num_tokens, dtype=np.int32)
    slots = jnp.asarray(slots_np, dtype=jnp.int32)

    ref_out, ref_state = _numpy_reference(np.asarray(x), np.asarray(state), slots_np, np.asarray(weight))
    out_xla, st_xla = ragged_short_conv_decode(x, jnp.array(state, copy=True), slots, weight, platform="xla")
    np.testing.assert_allclose(np.asarray(out_xla), ref_out, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(st_xla), ref_state)

    if jax.devices()[0].platform == "tpu":
        out_pallas, st_pallas = ragged_short_conv_decode(
            x, jnp.array(state, copy=True), slots, weight, platform="pallas"
        )
        np.testing.assert_allclose(np.asarray(out_pallas), np.asarray(out_xla), atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(np.asarray(st_pallas), np.asarray(st_xla))
