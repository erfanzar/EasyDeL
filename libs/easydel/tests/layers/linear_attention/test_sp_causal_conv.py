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

"""SP-safe length-preserving causal conv tests across ChannelMajorConv1D, _conv_state, sequence_packing, and Qwen3Next."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import spectrax as spx
from easydel.infra.sequence_packing import (
    _segmented_depthwise_causal_conv1d_scan,
    causal_depthwise_conv1d_sp,
    resolve_sp_halo_context,
    segmented_depthwise_causal_conv1d,
)
from easydel.layers.linear_attention import ChannelMajorConv1D, apply_conv_with_state
from easydel.modules.qwen3_next import Qwen3NextConfig
from easydel.modules.qwen3_next.modeling_qwen3_next import Qwen3NextLinearAttention
from jax import numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from spectrax import nn


def _reference_causal_depthwise_bcl(
    x_bcl: np.ndarray,
    weight_k1c: np.ndarray,
    bias_c: np.ndarray | None = None,
) -> np.ndarray:
    """Independent NumPy reference for causal depthwise conv on ``[B, C, L]``."""
    x_f32 = x_bcl.astype(np.float32)
    w = weight_k1c.astype(np.float32)[:, 0, :]  # [K, C], K-1 weights lag 0
    k = w.shape[0]
    seq_len = x_f32.shape[2]
    padded = np.pad(x_f32, ((0, 0), (0, 0), (k - 1, 0)))
    acc = np.zeros_like(x_f32)
    for lag in range(k):
        start = (k - 1) - lag
        acc += padded[:, :, start : start + seq_len] * w[k - 1 - lag][None, :, None]
    if bias_c is not None:
        acc += bias_c.astype(np.float32)[None, :, None]
    return acc.astype(x_bcl.dtype)


@pytest.mark.cpu_ok
def test_sp_causal_conv_public_signatures_and_channel_major_explicit_guard(monkeypatch):
    """Pure-Python contract checks for Slice B APIs without running JAX array compute."""
    cm_sig = inspect.signature(ChannelMajorConv1D.__init__)
    assert cm_sig.parameters["sequence_axis_name"].default == "sp"

    cs_sig = inspect.signature(apply_conv_with_state)
    assert cs_sig.parameters["sp_axis"].default == "sp"

    seg_sig = inspect.signature(segmented_depthwise_causal_conv1d)
    assert seg_sig.parameters["sp_axis"].default == "sp"

    with pytest.raises(ValueError, match="seq_dim"):
        causal_depthwise_conv1d_sp(SimpleNamespace(), SimpleNamespace(), seq_dim=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="segmented_depthwise_causal_conv1d"):
        causal_depthwise_conv1d_sp(
            SimpleNamespace(),
            SimpleNamespace(),
            prefix=SimpleNamespace(),  # type: ignore[arg-type]
            segment_ids=SimpleNamespace(),  # type: ignore[arg-type]
        )

    # Channel-major (seq_dim=2) Explicit-mesh guard verifies dim 2 carries "sp".
    empty_ambient = jax.sharding.AbstractMesh((), ())
    monkeypatch.setattr(jax.sharding, "get_abstract_mesh", lambda: empty_ambient)
    explicit_sp4 = jax.sharding.AbstractMesh((1, 4), ("dp", "sp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    monkeypatch.setattr("easydel.infra.sequence_packing.pick_array_mesh", lambda *_a: explicit_sp4)
    monkeypatch.setattr("easydel.infra.sequence_packing.resolve_stage_mesh", lambda mesh, **_kw: mesh)

    wrong_dim = SimpleNamespace(sharding=SimpleNamespace(spec=PartitionSpec(None, "sp", None)))
    right_dim = SimpleNamespace(sharding=SimpleNamespace(spec=PartitionSpec(None, None, "sp")))
    assert resolve_sp_halo_context(wrong_dim, seq_len=16, halo_len=3, seq_dim=2) == (None, None, 1, False)
    mesh, axis, sp_size, already_manual = resolve_sp_halo_context(right_dim, seq_len=16, halo_len=3, seq_dim=2)
    assert mesh is explicit_sp4
    assert axis == "sp"
    assert sp_size == 4
    assert already_manual is False


@pytest.mark.parametrize("use_bias", [False, True])
def test_channel_major_conv1d_length_preserving_and_sp_halo_parity(use_bias: bool):
    """``ChannelMajorConv1D`` preserves length ``L`` (no ``L+K-1`` pad) and matches unsharded under ``sp > 1``."""
    rng = np.random.default_rng(801 + int(use_bias))
    batch_size, channels, seq_len, kernel_size = 2, 16, 16, 4
    conv = ChannelMajorConv1D(
        features=channels,
        kernel_size=kernel_size,
        groups=channels,
        padding=kernel_size - 1,
        use_bias=use_bias,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(0),
    )
    w_np = rng.standard_normal((kernel_size, 1, channels)).astype(np.float32) * 0.25
    conv.weight.value = jnp.asarray(w_np)
    b_np = None
    if use_bias:
        b_np = rng.standard_normal((channels,)).astype(np.float32) * 0.1
        conv.bias.value = jnp.asarray(b_np)

    x_np = rng.standard_normal((batch_size, channels, seq_len)).astype(np.float32)
    x = jnp.asarray(x_np)
    y_unsharded = conv(x)
    assert y_unsharded.shape == (batch_size, channels, seq_len)
    expected = _reference_causal_depthwise_bcl(x_np, w_np, bias_c=b_np)
    np.testing.assert_allclose(np.asarray(y_unsharded), expected, rtol=1e-5, atol=1e-5)

    ndev = jax.device_count()
    if ndev < 2:
        return
    sp_size = 4 if ndev >= 4 else 2
    sp_mesh = Mesh(np.asarray(jax.devices()[:sp_size]).reshape(1, sp_size), axis_names=("dp", "sp"))

    gd, state = spx.export(conv)
    cotangent = jnp.asarray(rng.standard_normal((batch_size, channels, seq_len)).astype(np.float32))

    def _val_and_grad(x_in, state_in, cot_in):
        def _loss(xa, st):
            y = spx.bind(gd, st)(xa)
            return jnp.sum(y * cot_in), y

        (loss_v, y_v), grads = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(x_in, state_in)
        return loss_v, y_v, grads

    ref_loss, ref_y, (ref_gx, ref_gst) = jax.jit(_val_and_grad)(x, state, cotangent)
    x_sh = jax.device_put(x, NamedSharding(sp_mesh, PartitionSpec(None, None, "sp")))
    cot_sh = jax.device_put(cotangent, NamedSharding(sp_mesh, PartitionSpec(None, None, "sp")))

    with sp_mesh:
        jitted = jax.jit(_val_and_grad)
        ir_text = jitted.lower(x_sh, state, cot_sh).as_text()
        assert f"x{seq_len + kernel_size - 1}x" not in ir_text
        assert "collective_permute" in ir_text
        sp_loss, sp_y, (sp_gx, sp_gst) = jitted(x_sh, state, cot_sh)

    np.testing.assert_allclose(np.asarray(sp_loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_gx), np.asarray(ref_gx), rtol=1e-5, atol=1e-5)
    for k_name, ref_leaf in ref_gst.flatten().items():
        np.testing.assert_allclose(np.asarray(sp_gst.flatten()[k_name]), np.asarray(ref_leaf), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("with_prefix", [False, True])
def test_apply_conv_with_state_length_preserving_and_sp_halo(with_prefix: bool):
    """``apply_conv_with_state`` avoids ``L + d_conv - 1`` concat and matches unsharded under ``sp > 1``."""
    rng = np.random.default_rng(810 + int(with_prefix))
    batch_size, seq_len, channels, d_conv = 2, 16, 16, 4
    conv = nn.Conv1d(
        in_channels=channels,
        out_channels=channels,
        kernel_size=d_conv,
        groups=channels,
        padding=((d_conv - 1, 0),),
        use_bias=False,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(1),
    )
    conv.weight.value = jnp.asarray(rng.standard_normal((d_conv, 1, channels)).astype(np.float32) * 0.25)
    x = jnp.asarray(rng.standard_normal((batch_size, seq_len, channels)).astype(np.float32))
    conv_state = (
        jnp.asarray(rng.standard_normal((batch_size, channels, d_conv)).astype(np.float32)) if with_prefix else None
    )
    cotangent = jnp.asarray(rng.standard_normal((batch_size, seq_len, channels)).astype(np.float32))

    # Verify lowered StableHLO never concatenates prefix onto x to create L + d_conv - 1.
    gd, state = spx.export(conv)

    def _run(x_in, state_in, cstate_in):
        mod = spx.bind(gd, state_in)
        return apply_conv_with_state(
            x_in,
            mod,
            cstate_in,
            is_inference=False,
            d_conv=d_conv,
            output_dtype=jnp.float32,
        )

    ir_local = jax.jit(_run).lower(x, state, conv_state).as_text()
    assert f"{batch_size}x{seq_len + d_conv - 1}x{channels}" not in ir_local

    # Parity vs explicit prefix concatenation reference.
    y_got, st_got = _run(x, state, conv_state)
    if conv_state is not None:
        concat_in = jnp.concatenate((conv_state[:, :, 1:].transpose(0, 2, 1), x), axis=1)
        y_ref = jax.nn.silu(conv(concat_in))[:, -seq_len:, :]
    else:
        y_ref = jax.nn.silu(conv(x))
    np.testing.assert_allclose(np.asarray(y_got), np.asarray(y_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(st_got), np.asarray(x[:, -d_conv:, :].transpose(0, 2, 1)), rtol=0.0, atol=0.0)

    ndev = jax.device_count()
    if ndev < 2:
        return
    sp_size = 4 if ndev >= 4 else 2
    sp_mesh = Mesh(np.asarray(jax.devices()[:sp_size]).reshape(1, sp_size), axis_names=("dp", "sp"))

    def _val_and_grad(x_in, state_in, cstate_in, cot_in):
        def _loss(xa, st, cs):
            y, _ = _run(xa, st, cs)
            return jnp.sum(y * cot_in), y

        argnums = (0, 1, 2) if cstate_in is not None else (0, 1)
        (loss_v, y_v), grads = jax.value_and_grad(_loss, argnums=argnums, has_aux=True)(x_in, state_in, cstate_in)
        return loss_v, y_v, grads

    ref_loss, ref_y, ref_grads = jax.jit(_val_and_grad)(x, state, conv_state, cotangent)
    x_sh = jax.device_put(x, NamedSharding(sp_mesh, PartitionSpec(None, "sp", None)))
    cot_sh = jax.device_put(cotangent, NamedSharding(sp_mesh, PartitionSpec(None, "sp", None)))

    with sp_mesh:
        jitted = jax.jit(_val_and_grad)
        ir_sp = jitted.lower(x_sh, state, conv_state, cot_sh).as_text()
        assert f"{batch_size}x{seq_len + d_conv - 1}x{channels}" not in ir_sp
        assert "collective_permute" in ir_sp
        sp_loss, sp_y, sp_grads = jitted(x_sh, state, conv_state, cot_sh)

    np.testing.assert_allclose(np.asarray(sp_loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_grads[0]), np.asarray(ref_grads[0]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(sp_grads[1].flatten()["parameters/weight"]),
        np.asarray(ref_grads[1].flatten()["parameters/weight"]),
        rtol=1e-5,
        atol=1e-5,
    )
    if with_prefix:
        np.testing.assert_allclose(np.asarray(sp_grads[2]), np.asarray(ref_grads[2]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("with_initial_state", [False, True])
def test_segmented_depthwise_causal_conv1d_sp_halo_matches_scan_and_grad(with_initial_state: bool):
    """``segmented_depthwise_causal_conv1d`` under ``sp > 1`` matches token-serial scan in forward & grad."""
    ndev = jax.device_count()
    if ndev < 2:
        pytest.skip("Requires at least 2 accelerator devices for sequence-parallel segmented conv test.")

    sp_size = 4 if ndev >= 4 else 2
    sp_mesh = Mesh(np.asarray(jax.devices()[:sp_size]).reshape(1, sp_size), axis_names=("dp", "sp"))

    rng = np.random.default_rng(820 + int(with_initial_state))
    seq_len, channels, kernel_size = 16, 12, 4
    # 4 packed rows covering cross-SP-rank continuation, SP-edge reset, middle pad, and non-contiguous repeated IDs.
    seg_np = np.asarray(
        [
            [0] * 16,
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            [-1, 0, 0, -1, 0, 0, 0, 0, 1, 1, -1, 1, 1, 1, -1, -1],
            [3, 3, 5, 3, 3, 3, 5, 5, 5, 3, 3, 3, 5, 5, 3, 3],
        ],
        dtype=np.int32,
    )
    batch_size = seg_np.shape[0]
    x = jnp.asarray(rng.standard_normal((batch_size, seq_len, channels)).astype(np.float32))
    kernel = jnp.asarray(rng.standard_normal((channels, kernel_size)).astype(np.float32) * 0.25)
    bias = jnp.asarray(rng.standard_normal((channels,)).astype(np.float32) * 0.1)
    init_state = (
        jnp.asarray(rng.standard_normal((batch_size, channels, kernel_size)).astype(np.float32))
        if with_initial_state
        else None
    )
    seg = jnp.asarray(seg_np)
    cotangent = jnp.asarray(rng.standard_normal((batch_size, seq_len, channels)).astype(np.float32))

    scan_y, scan_st = _segmented_depthwise_causal_conv1d_scan(
        x, kernel, seg, bias=bias, initial_state=init_state, activation=jax.nn.silu
    )

    def _val_and_grad(x_in, k_in, b_in, s_in, st_in, cot_in):
        def _loss(xa, ka, ba):
            y, final_st = segmented_depthwise_causal_conv1d(
                xa, ka, s_in, bias=ba, initial_state=st_in, activation=jax.nn.silu
            )
            return jnp.sum(y * cot_in), (y, final_st)

        (loss_v, aux), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(x_in, k_in, b_in)
        return loss_v, aux[0], aux[1], grads

    ref_loss, ref_y, ref_st, ref_grads = jax.jit(_val_and_grad)(x, kernel, bias, seg, init_state, cotangent)
    np.testing.assert_allclose(np.asarray(ref_y), np.asarray(scan_y), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(ref_st), np.asarray(scan_st))

    x_sh = jax.device_put(x, NamedSharding(sp_mesh, PartitionSpec(None, "sp", None)))
    seg_sh = jax.device_put(seg, NamedSharding(sp_mesh, PartitionSpec(None, "sp")))
    cot_sh = jax.device_put(cotangent, NamedSharding(sp_mesh, PartitionSpec(None, "sp", None)))

    with sp_mesh:
        jitted = jax.jit(_val_and_grad)
        ir_sp = jitted.lower(x_sh, kernel, bias, seg_sh, init_state, cot_sh).as_text()
        assert "collective_permute" in ir_sp
        sp_loss, sp_y, sp_st, sp_grads = jitted(x_sh, kernel, bias, seg_sh, init_state, cot_sh)

    np.testing.assert_allclose(np.asarray(sp_loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_y), np.asarray(scan_y), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(sp_st), np.asarray(scan_st))
    for gs, gr in zip(sp_grads, ref_grads, strict=True):
        np.testing.assert_allclose(np.asarray(gs), np.asarray(gr), rtol=1e-5, atol=1e-5)


def test_qwen3_next_segment_aware_conv_length_preserving_and_sp_halo():
    """``Qwen3NextLinearAttention._segment_aware_depthwise_conv`` drops ``L+K-1`` pad and matches under ``sp > 1``."""
    cfg = Qwen3NextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention"],
    )
    gdn = Qwen3NextLinearAttention(config=cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(7), layer_idx=0)
    rng = np.random.default_rng(830)
    batch_size, seq_len = 2, 16
    conv_dim = gdn.conv_dim
    k_size = cfg.linear_conv_kernel_dim

    w_np = rng.standard_normal((k_size, 1, conv_dim)).astype(np.float32) * 0.2
    gdn.conv1d.weight.value = jnp.asarray(w_np)
    x_np = rng.standard_normal((batch_size, seq_len, conv_dim)).astype(np.float32)
    seg_np = np.asarray([[0] * 16, [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2]], dtype=np.int32)
    x = jnp.asarray(x_np)
    seg = jnp.asarray(seg_np)

    # Independent padded reference matching original Qwen3NextGatedDeltaNet._segment_aware_depthwise_conv.
    padded = np.pad(x_np, ((0, 0), (k_size - 1, 0), (0, 0)))
    seg_pad = np.pad(seg_np, ((0, 0), (k_size - 1, 0)), constant_values=-2)
    w2 = w_np[:, 0, :]
    pos = np.arange(seq_len)[None, :]
    ref = x_np * w2[k_size - 1][None, None, :]
    for shift in range(1, k_size):
        start = (k_size - 1) - shift
        same = (pos >= shift) & (seg_pad[:, start : start + seq_len] == seg_np)
        ref += np.where(same[..., None], padded[:, start : start + seq_len, :] * w2[k_size - 1 - shift], 0.0)

    got = gdn._segment_aware_depthwise_conv(x, seg)
    np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-5, atol=1e-5)

    ir_local = jax.jit(gdn._segment_aware_depthwise_conv).lower(x, seg).as_text()
    assert f"{batch_size}x{seq_len + k_size - 1}x{conv_dim}" not in ir_local

    ndev = jax.device_count()
    if ndev < 2:
        return
    sp_size = 4 if ndev >= 4 else 2
    sp_mesh = Mesh(np.asarray(jax.devices()[:sp_size]).reshape(1, sp_size), axis_names=("dp", "sp"))
    x_sh = jax.device_put(x, NamedSharding(sp_mesh, PartitionSpec(None, "sp", None)))
    seg_sh = jax.device_put(seg, NamedSharding(sp_mesh, PartitionSpec(None, "sp")))

    with sp_mesh:
        jitted = jax.jit(gdn._segment_aware_depthwise_conv)
        ir_sp = jitted.lower(x_sh, seg_sh).as_text()
        assert f"{batch_size}x{seq_len + k_size - 1}x{conv_dim}" not in ir_sp
        assert "collective_permute" in ir_sp
        sp_got = jitted(x_sh, seg_sh)
    np.testing.assert_allclose(np.asarray(sp_got), ref, rtol=1e-5, atol=1e-5)
