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

"""Public-module tests for causal_conv1d."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules import CausalConv1D, CausalConv1DConfig, causal_conv1d
from jax import numpy as jnp


def _numpy_causal_conv1d(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    conv_state: np.ndarray | None = None,
    segment_ids: np.ndarray | None = None,
    *,
    dilation: int = 1,
    activation: str | None = None,
) -> np.ndarray:
    """Independent float64 NumPy reference for causal depthwise 1D convolution."""
    batch, seq_len, dim = x.shape
    width = weight.shape[1]
    max_lag = (width - 1) * dilation
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    out = np.zeros((batch, seq_len, dim), dtype=np.float64)

    halo = None
    if conv_state is not None and max_lag > 0:
        st = conv_state.astype(np.float64).transpose(0, 2, 1)  # [B, state_len, D]
        if st.shape[1] >= max_lag:
            halo = st[:, -max_lag:, :]
        else:
            halo = np.pad(st, ((0, 0), (max_lag - st.shape[1], 0), (0, 0)))

    for b in range(batch):
        first_seg = int(segment_ids[b, 0]) if (segment_ids is not None and seq_len > 0) else 0
        for t in range(seq_len):
            if segment_ids is not None and int(segment_ids[b, t]) < 0:
                continue
            acc = np.zeros((dim,), dtype=np.float64)
            for k in range(width):
                lag = dilation * (width - 1 - k)
                src_t = t - lag
                if src_t >= 0:
                    if segment_ids is not None and int(segment_ids[b, src_t]) != int(segment_ids[b, t]):
                        continue
                    acc += x64[b, src_t] * w64[:, k]
                elif halo is not None:
                    if segment_ids is not None and first_seg != int(segment_ids[b, t]):
                        continue
                    acc += halo[b, max_lag + src_t] * w64[:, k]
            if bias is not None:
                acc += bias.astype(np.float64)
            if activation in ("silu", "swish"):
                acc = acc / (1.0 + np.exp(-acc))
            out[b, t] = acc
    return out


@pytest.mark.cpu_ok
def test_causal_conv1d_config_and_registry():
    cfg = CausalConv1DConfig(platform="xla", backend="any")
    assert CausalConv1DConfig.from_json(cfg.to_json()).platform == "xla"
    assert CausalConv1D().op_id == "causal_conv1d"
    assert "create_shard_map_wrapper" in CausalConv1D.__dict__
    assert kernel_registry.validate_signatures("causal_conv1d")
    assert kernel_registry.get("causal_conv1d", platform=Platform.XLA, backend=Backend.ANY) is not None


@pytest.mark.parametrize("width", [1, 3, 4, 12])
@pytest.mark.parametrize("dilation", [1, 2])
@pytest.mark.parametrize("activation", [None, "silu", "swish"])
def test_causal_conv1d_matches_numpy_reference(width, dilation, activation):
    rng = np.random.default_rng(100 + width * 10 + dilation)
    x_np = rng.standard_normal((2, 19, 16)).astype(np.float32)
    w_np = rng.standard_normal((16, width)).astype(np.float32)
    b_np = rng.standard_normal((16,)).astype(np.float32)

    got = np.asarray(
        causal_conv1d(
            jnp.asarray(x_np),
            jnp.asarray(w_np),
            bias=jnp.asarray(b_np),
            dilation=dilation,
            activation=activation,
            platform="xla",
        )
    )
    ref = _numpy_causal_conv1d(x_np, w_np, b_np, dilation=dilation, activation=activation)
    assert got.shape == x_np.shape
    assert np.allclose(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dilation", [1, 2])
def test_causal_conv1d_segment_isolation_and_padding(dilation):
    rng = np.random.default_rng(7 + dilation)
    x_np = rng.standard_normal((2, 16, 8)).astype(np.float32)
    w_np = rng.standard_normal((8, 4)).astype(np.float32)
    b_np = rng.standard_normal((8,)).astype(np.float32)
    seg_np = np.array(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, -1, -1, -1],
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, -1, -1],
        ],
        dtype=np.int32,
    )

    got = np.asarray(
        causal_conv1d(
            jnp.asarray(x_np),
            jnp.asarray(w_np),
            bias=jnp.asarray(b_np),
            segment_ids=jnp.asarray(seg_np),
            dilation=dilation,
            activation="silu",
            platform="xla",
        )
    )
    ref = _numpy_causal_conv1d(x_np, w_np, b_np, segment_ids=seg_np, dilation=dilation, activation="silu")
    assert np.allclose(got, ref, atol=1e-4, rtol=1e-4)
    assert np.all(got[seg_np < 0] == 0.0)


@pytest.mark.parametrize("state_len", [3, 4])
@pytest.mark.parametrize("split_at", [1, 2, 5, 9])
def test_causal_conv1d_streaming_state_equivalence(state_len, split_at):
    rng = np.random.default_rng(42 + state_len * 10 + split_at)
    x_np = rng.standard_normal((2, 14, 12)).astype(np.float32)
    w_np = rng.standard_normal((12, 4)).astype(np.float32)
    b_np = rng.standard_normal((12,)).astype(np.float32)

    full_out, full_state = causal_conv1d(
        jnp.asarray(x_np),
        jnp.asarray(w_np),
        bias=jnp.asarray(b_np),
        conv_state=jnp.zeros((2, 12, state_len), jnp.float32),
        activation="silu",
        return_conv_state=True,
        platform="xla",
    )

    # Chunk 1 + Chunk 2 + single-token decode steps
    out1, st1 = causal_conv1d(
        jnp.asarray(x_np[:, :split_at, :]),
        jnp.asarray(w_np),
        bias=jnp.asarray(b_np),
        conv_state=jnp.zeros((2, 12, state_len), jnp.float32),
        activation="silu",
        return_conv_state=True,
        platform="xla",
    )
    outs = [np.asarray(out1)]
    st = st1
    for t in range(split_at, x_np.shape[1]):
        ot, st = causal_conv1d(
            jnp.asarray(x_np[:, t : t + 1, :]),
            jnp.asarray(w_np),
            bias=jnp.asarray(b_np),
            conv_state=st,
            activation="silu",
            return_conv_state=True,
            platform="xla",
        )
        outs.append(np.asarray(ot))
    streamed = np.concatenate(outs, axis=1)
    assert np.allclose(streamed, np.asarray(full_out), atol=1e-4, rtol=1e-4)
    assert np.allclose(np.asarray(st), np.asarray(full_state), atol=1e-5, rtol=1e-5)


def test_causal_conv1d_is_differentiable():
    rng = np.random.default_rng(99)
    x = jnp.asarray(rng.standard_normal((2, 12, 8)), jnp.float32)
    w = jnp.asarray(rng.standard_normal((8, 4)), jnp.float32)
    b = jnp.asarray(rng.standard_normal((8,)), jnp.float32)

    def _loss(xx, ww, bb):
        y = causal_conv1d(xx, ww, bias=bb, activation="silu", platform="xla")
        return jnp.sum(y**2)

    dx, dw, db = jax.grad(_loss, argnums=(0, 1, 2))(x, w, b)
    assert jnp.isfinite(dx).all() and jnp.isfinite(dw).all() and jnp.isfinite(db).all()
    assert float(jnp.max(jnp.abs(dx))) > 0.0
    assert float(jnp.max(jnp.abs(dw))) > 0.0
    assert float(jnp.max(jnp.abs(db))) > 0.0
