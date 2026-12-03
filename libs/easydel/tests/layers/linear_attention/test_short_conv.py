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

"""Parity and SP-halo tests for ``ResidualShortConvolution`` and ``DynamicResidualShortConvolution``."""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import spectrax as spx
from easydel.caching.conv_kv import ConvKVCacheConfig, ConvKVCacheView
from easydel.infra.sequence_packing import resolve_sp_halo_context
from easydel.layers.linear_attention import (
    DynamicResidualShortConvolution,
    ResidualShortConvolution,
)
from jax import numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec


def _reference_static_short_conv(
    x: np.ndarray,
    weight_k1c: np.ndarray,
    conv_mask: np.ndarray | None = None,
    seq_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Independent NumPy reference for ``ResidualShortConvolution``."""
    x_f32 = x.astype(np.float32)
    residual = x_f32.copy()
    masked = x_f32 * conv_mask[:, :, None].astype(np.float32) if conv_mask is not None else x_f32
    k = weight_k1c.shape[0]
    w = weight_k1c.astype(np.float32)[:, 0, :]  # (K, C), index K-1 weights lag 0
    batch_size, seq_len, _ = masked.shape
    padded = np.pad(masked, ((0, 0), (k - 1, 0), (0, 0)))

    acc = np.zeros_like(masked)
    if seq_idx is not None:
        ctx_seq = np.concatenate([np.broadcast_to(seq_idx[:, :1], (batch_size, k - 1)), seq_idx], axis=1)
        for lag in range(k):
            start = (k - 1) - lag
            shifted = padded[:, start : start + seq_len, :]
            same_seg = (ctx_seq[:, start : start + seq_len] == seq_idx)[:, :, None]
            acc += np.where(same_seg, shifted, 0.0) * w[k - 1 - lag]
    else:
        for lag in range(k):
            start = (k - 1) - lag
            acc += padded[:, start : start + seq_len, :] * w[k - 1 - lag]

    return ((acc + residual) / math.sqrt(k + 1)).astype(x.dtype)


def _reference_dynamic_short_conv(
    x: np.ndarray,
    dynamic_input: np.ndarray,
    static_weight_kc: np.ndarray,
    weight_proj_kernel: np.ndarray,
    num_heads: int,
    conv_mask: np.ndarray | None = None,
    seq_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Independent NumPy reference for ``DynamicResidualShortConvolution`` (5-D explicit windows)."""
    batch_size, seq_len, hidden_size = x.shape
    head_dim = hidden_size // num_heads
    k = static_weight_kc.shape[0]

    dyn = (dynamic_input.astype(np.float32) @ weight_proj_kernel.astype(np.float32)).reshape(
        batch_size, seq_len, num_heads, 1, k
    )
    static_w = static_weight_kc.astype(np.float32).T.reshape(1, 1, num_heads, head_dim, k)
    weights = static_w + dyn

    x_f32 = x.astype(np.float32)
    residual = x_f32.copy()
    masked = x_f32 * conv_mask[:, :, None].astype(np.float32) if conv_mask is not None else x_f32
    padded = np.pad(masked, ((0, 0), (k - 1, 0), (0, 0)))
    windows = np.stack(
        [padded[:, (k - 1 - lag) : (k - 1 - lag + seq_len), :] for lag in range(k)],
        axis=-1,
    ).reshape(batch_size, seq_len, num_heads, head_dim, k)

    if seq_idx is not None:
        ctx_seq = np.concatenate([np.broadcast_to(seq_idx[:, :1], (batch_size, k - 1)), seq_idx], axis=1)
        win_seq = np.stack(
            [ctx_seq[:, (k - 1 - lag) : (k - 1 - lag + seq_len)] for lag in range(k)],
            axis=-1,
        )
        windows = np.where((win_seq == seq_idx[..., None])[:, :, None, None, :], windows, 0.0)

    out = np.sum(windows * weights, axis=-1).reshape(batch_size, seq_len, hidden_size)
    return ((out + residual) / math.sqrt(2 * k + 1)).astype(x.dtype)


@pytest.mark.cpu_ok
def test_short_conv_public_signatures_and_reform_param_contract():
    """Verify backward-compatible constructor/forward signatures without running array compute."""
    static_sig = inspect.signature(ResidualShortConvolution.__init__)
    assert list(static_sig.parameters)[1:5] == ["hidden_size", "conv_kernel_size", "layer_idx", "conv_idx"]
    assert static_sig.parameters["sequence_axis_name"].default == "sp"

    dyn_sig = inspect.signature(DynamicResidualShortConvolution.__init__)
    assert list(dyn_sig.parameters)[1:7] == [
        "hidden_size",
        "input_size",
        "num_heads",
        "conv_kernel_size",
        "layer_idx",
        "conv_idx",
    ]
    assert dyn_sig.parameters["sequence_axis_name"].default == "sp"

    reform = DynamicResidualShortConvolution.reform_param.fget(object())
    assert "static_weight$" in reform
    assert reform["static_weight$"]["splits"][0]["name"] == "static_weight"


@pytest.mark.cpu_ok
def test_resolve_sp_halo_context_predicates(monkeypatch):
    """Verify SP halo activation guards using lightweight pure-Python mesh stubs."""
    stub_arr = SimpleNamespace(sharding=None)
    empty_ambient = jax.sharding.AbstractMesh((), ())
    monkeypatch.setattr(jax.sharding, "get_abstract_mesh", lambda: empty_ambient)

    sp4_mesh = jax.sharding.AbstractMesh((1, 4), ("dp", "sp"), axis_types=(AxisType.Auto, AxisType.Auto))
    monkeypatch.setattr(
        "easydel.infra.sequence_packing.pick_array_mesh",
        lambda *_args: sp4_mesh,
    )
    monkeypatch.setattr(
        "easydel.infra.sequence_packing.resolve_stage_mesh",
        lambda mesh, **_kw: mesh,
    )

    # halo_len <= 0 (kernel_size <= 1) or non-manual seq_len <= 1 never activates halo exchange.
    assert resolve_sp_halo_context(stub_arr, seq_len=16, halo_len=0) == (None, None, 1, False)
    assert resolve_sp_halo_context(stub_arr, seq_len=1, halo_len=3) == (None, None, 1, False)

    # Non-divisible seq_len or local_len < halo_len falls back cleanly when sp is non-manual.
    assert resolve_sp_halo_context(stub_arr, seq_len=14, halo_len=3) == (None, None, 1, False)
    assert resolve_sp_halo_context(stub_arr, seq_len=8, halo_len=3) == (None, None, 1, False)

    # Valid Auto sp=4 with local_len >= halo_len activates halo exchange.
    mesh, axis, sp_size, already_manual = resolve_sp_halo_context(stub_arr, seq_len=131072, halo_len=3)
    assert mesh is sp4_mesh
    assert axis == "sp"
    assert sp_size == 4
    assert already_manual is False

    # Explicit sp=4 requires sequence-carrying arrays to declare "sp" on seq_dim.
    explicit_sp4_mesh = jax.sharding.AbstractMesh(
        (1, 4), ("dp", "sp"), axis_types=(AxisType.Explicit, AxisType.Explicit)
    )
    monkeypatch.setattr(
        "easydel.infra.sequence_packing.pick_array_mesh",
        lambda *_args: explicit_sp4_mesh,
    )
    assert resolve_sp_halo_context(stub_arr, seq_len=131072, halo_len=3) == (None, None, 1, False)
    sharded_stub = SimpleNamespace(sharding=SimpleNamespace(spec=PartitionSpec(None, "sp", None)))
    mesh_e, axis_e, sp_size_e, manual_e = resolve_sp_halo_context(sharded_stub, seq_len=131072, halo_len=3)
    assert mesh_e is explicit_sp4_mesh
    assert axis_e == "sp"
    assert sp_size_e == 4
    assert manual_e is False

    # sp=1 never activates halo exchange.
    sp1_mesh = jax.sharding.AbstractMesh((4, 1), ("dp", "sp"), axis_types=(AxisType.Auto, AxisType.Auto))
    monkeypatch.setattr(
        "easydel.infra.sequence_packing.pick_array_mesh",
        lambda *_args: sp1_mesh,
    )
    assert resolve_sp_halo_context(stub_arr, seq_len=131072, halo_len=3) == (None, None, 1, False)

    # Already-manual ambient sp axis runs body directly when local_len >= halo_len, and raises
    # ValueError when 0 < local_len < halo_len rather than silently dropping cross-rank tokens.
    manual_ambient = jax.sharding.AbstractMesh((1, 4), ("dp", "sp"), axis_types=(AxisType.Auto, AxisType.Manual))
    monkeypatch.setattr(jax.sharding, "get_abstract_mesh", lambda: manual_ambient)
    assert resolve_sp_halo_context(stub_arr, seq_len=3, halo_len=3) == (None, "sp", 4, True)
    assert resolve_sp_halo_context(stub_arr, seq_len=0, halo_len=3) == (None, None, 1, False)
    with pytest.raises(ValueError, match="local sequence length >= 3"):
        resolve_sp_halo_context(stub_arr, seq_len=1, halo_len=3)
    with pytest.raises(ValueError, match="local sequence length >= 3"):
        resolve_sp_halo_context(stub_arr, seq_len=2, halo_len=3)


@pytest.mark.parametrize("kernel_size", [1, 4])
@pytest.mark.parametrize("seq_len", [2, 11])
@pytest.mark.parametrize("use_mask_and_segments", [False, True])
def test_residual_short_conv_matches_reference_and_grad(kernel_size: int, seq_len: int, use_mask_and_segments: bool):
    rng = np.random.default_rng(100 + kernel_size * 10 + seq_len)
    batch_size, hidden_size = 2, 16
    layer = ResidualShortConvolution(
        hidden_size=hidden_size,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=0,
        rngs=spx.Rngs(0),
    )
    w_np = rng.standard_normal((kernel_size, 1, hidden_size)).astype(np.float32) * 0.2
    layer.conv1d.weight.value = jnp.asarray(w_np)

    x_np = rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32)
    conv_mask_np = None
    seq_idx_np = None
    if use_mask_and_segments:
        conv_mask_np = np.ones((batch_size, seq_len), dtype=bool)
        conv_mask_np[0, -1] = False
        seq_idx_np = np.zeros((batch_size, seq_len), dtype=np.int32)
        if seq_len > 3:
            seq_idx_np[0, seq_len // 2 :] = 1
            seq_idx_np[1, 1 : seq_len // 2 + 1] = 1
            seq_idx_np[1, seq_len // 2 + 1 :] = 2

    x = jnp.asarray(x_np)
    conv_mask = jnp.asarray(conv_mask_np) if conv_mask_np is not None else None
    seq_idx = jnp.asarray(seq_idx_np) if seq_idx_np is not None else None

    out, cache_view = layer(x, conv_mask=conv_mask, seq_idx=seq_idx)
    assert cache_view is None
    expected = _reference_static_short_conv(x_np, w_np, conv_mask=conv_mask_np, seq_idx=seq_idx_np)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5, atol=1e-5)

    # Pure functional gradient parity against padded JAX reference (via spx.export/bind).
    cotangent = jnp.asarray(rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32))
    graphdef, state = spx.export(layer)

    def _new_loss(x_in, state_in):
        mod = spx.bind(graphdef, state_in)
        y, _ = mod(x_in, conv_mask=conv_mask, seq_idx=seq_idx)
        return jnp.sum(y * cotangent)

    def _ref_loss(x_in, w_in):
        xf = x_in.astype(jnp.float32)
        masked = xf * conv_mask[:, :, None].astype(jnp.float32) if conv_mask is not None else xf
        padded = jnp.pad(masked, ((0, 0), (kernel_size - 1, 0), (0, 0)))
        w2 = w_in[:, 0, :]
        acc = jnp.zeros_like(masked)
        ctx_seq = (
            jnp.concatenate([jnp.broadcast_to(seq_idx[:, :1], (batch_size, kernel_size - 1)), seq_idx], axis=1)
            if seq_idx is not None
            else None
        )
        for lag in range(kernel_size):
            start = (kernel_size - 1) - lag
            shifted = padded[:, start : start + seq_len, :]
            if ctx_seq is not None:
                same = (ctx_seq[:, start : start + seq_len] == seq_idx)[:, :, None]
                shifted = jnp.where(same, shifted, 0.0)
            acc = acc + shifted * w2[kernel_size - 1 - lag]
        y = (acc + xf) / math.sqrt(kernel_size + 1)
        return jnp.sum(y * cotangent)

    gx_new, gstate_new = jax.grad(_new_loss, argnums=(0, 1))(x, state)
    gx_ref, gw_ref = jax.grad(_ref_loss, argnums=(0, 1))(x, jnp.asarray(w_np))
    np.testing.assert_allclose(np.asarray(gx_new), np.asarray(gx_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(gstate_new.flatten()["parameters/conv1d/weight"]), np.asarray(gw_ref), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("kernel_size", [1, 4])
@pytest.mark.parametrize("seq_len", [2, 11])
@pytest.mark.parametrize("use_mask_and_segments", [False, True])
def test_dynamic_residual_short_conv_matches_reference_and_grad(
    kernel_size: int, seq_len: int, use_mask_and_segments: bool
):
    rng = np.random.default_rng(200 + kernel_size * 10 + seq_len)
    batch_size, input_size, num_heads, head_dim = 2, 12, 4, 8
    hidden_size = num_heads * head_dim
    layer = DynamicResidualShortConvolution(
        hidden_size=hidden_size,
        input_size=input_size,
        num_heads=num_heads,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=0,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(0),
    )
    static_w_np = rng.standard_normal((kernel_size, hidden_size)).astype(np.float32) * 0.2
    proj_w_np = rng.standard_normal((input_size, num_heads * kernel_size)).astype(np.float32) * 0.2
    layer.static_weight.value = jnp.asarray(static_w_np)
    layer.weight_proj.weight.value = jnp.asarray(proj_w_np)

    x_np = rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32)
    dyn_in_np = rng.standard_normal((batch_size, seq_len, input_size)).astype(np.float32)
    conv_mask_np = None
    seq_idx_np = None
    if use_mask_and_segments:
        conv_mask_np = np.ones((batch_size, seq_len), dtype=bool)
        conv_mask_np[1, 0] = False
        seq_idx_np = np.zeros((batch_size, seq_len), dtype=np.int32)
        if seq_len > 3:
            seq_idx_np[0, 3:] = 1
            seq_idx_np[1, 2:6] = 1
            seq_idx_np[1, 6:] = 2

    x = jnp.asarray(x_np)
    dyn_in = jnp.asarray(dyn_in_np)
    conv_mask = jnp.asarray(conv_mask_np) if conv_mask_np is not None else None
    seq_idx = jnp.asarray(seq_idx_np) if seq_idx_np is not None else None

    out, cache_view = layer(x, dynamic_input=dyn_in, conv_mask=conv_mask, seq_idx=seq_idx)
    assert cache_view is None
    expected = _reference_dynamic_short_conv(
        x_np,
        dyn_in_np,
        static_w_np,
        proj_w_np,
        num_heads=num_heads,
        conv_mask=conv_mask_np,
        seq_idx=seq_idx_np,
    )
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5, atol=1e-5)

    # Pure functional gradient parity against explicit 5-D reference.
    cotangent = jnp.asarray(rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32))
    graphdef, state = spx.export(layer)

    def _new_loss(x_in, d_in, state_in):
        mod = spx.bind(graphdef, state_in)
        y, _ = mod(x_in, dynamic_input=d_in, conv_mask=conv_mask, seq_idx=seq_idx)
        return jnp.sum(y * cotangent)

    def _ref_loss(x_in, d_in, sw_in, pw_in):
        dyn = jnp.matmul(d_in, pw_in, precision=jax.lax.Precision.HIGHEST).reshape(
            batch_size, seq_len, num_heads, 1, kernel_size
        )
        weights = sw_in.T.reshape(1, 1, num_heads, head_dim, kernel_size) + dyn
        masked = x_in * conv_mask[:, :, None].astype(jnp.float32) if conv_mask is not None else x_in
        padded = jnp.pad(masked, ((0, 0), (kernel_size - 1, 0), (0, 0)))
        windows = jnp.stack(
            [padded[:, (kernel_size - 1 - lag) : (kernel_size - 1 - lag + seq_len), :] for lag in range(kernel_size)],
            axis=-1,
        ).reshape(batch_size, seq_len, num_heads, head_dim, kernel_size)
        if seq_idx is not None:
            ctx_seq = jnp.concatenate([jnp.broadcast_to(seq_idx[:, :1], (batch_size, kernel_size - 1)), seq_idx], axis=1)
            win_seq = jnp.stack(
                [ctx_seq[:, (kernel_size - 1 - lag) : (kernel_size - 1 - lag + seq_len)] for lag in range(kernel_size)],
                axis=-1,
            )
            windows = jnp.where((win_seq == seq_idx[..., None])[:, :, None, None, :], windows, 0.0)
        y = (jnp.sum(windows * weights, axis=-1).reshape(batch_size, seq_len, hidden_size) + x_in) / math.sqrt(
            2 * kernel_size + 1
        )
        return jnp.sum(y * cotangent)

    gx_new, gd_new, gstate_new = jax.grad(_new_loss, argnums=(0, 1, 2))(x, dyn_in, state)
    gx_ref, gd_ref, gsw_ref, gpw_ref = jax.grad(_ref_loss, argnums=(0, 1, 2, 3))(
        x, dyn_in, jnp.asarray(static_w_np), jnp.asarray(proj_w_np)
    )
    gstate_flat = gstate_new.flatten()
    np.testing.assert_allclose(np.asarray(gx_new), np.asarray(gx_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gd_new), np.asarray(gd_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(gstate_flat["parameters/static_weight"]), np.asarray(gsw_ref), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(gstate_flat["parameters/weight_proj/weight"]), np.asarray(gpw_ref), rtol=1e-5, atol=1e-5
    )


def test_short_conv_cached_prefill_and_decode_matches_uncached():
    """Cached prefill + token-by-token decode matches uncached forward for both conv variants."""
    rng = np.random.default_rng(303)
    batch_size, prefill_len, decode_steps = 2, 5, 4
    total_len = prefill_len + decode_steps
    num_heads, head_dim, input_size, kernel_size = 4, 8, 16, 4
    hidden_size = num_heads * head_dim

    static_conv = ResidualShortConvolution(
        hidden_size=hidden_size,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=0,
        rngs=spx.Rngs(1),
    )
    static_conv.conv1d.weight.value = jnp.asarray(
        rng.standard_normal((kernel_size, 1, hidden_size)).astype(np.float32) * 0.2
    )

    dyn_conv = DynamicResidualShortConvolution(
        hidden_size=hidden_size,
        input_size=input_size,
        num_heads=num_heads,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=1,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(2),
    )
    dyn_conv.static_weight.value = jnp.asarray(rng.standard_normal((kernel_size, hidden_size)).astype(np.float32) * 0.2)
    dyn_conv.weight_proj.weight.value = jnp.asarray(
        rng.standard_normal((input_size, num_heads * kernel_size)).astype(np.float32) * 0.2
    )

    x = jnp.asarray(rng.standard_normal((batch_size, total_len, hidden_size)).astype(np.float32))
    dyn_in = jnp.asarray(rng.standard_normal((batch_size, total_len, input_size)).astype(np.float32))

    full_static, _ = static_conv(x)
    full_dyn, _ = dyn_conv(x, dynamic_input=dyn_in)

    mesh = Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1, 1, 1, 1, 1),
        axis_names=("pp", "dp", "fsdp", "ep", "tp", "sp"),
    )
    cache_cfg = ConvKVCacheConfig(
        batch_size=batch_size,
        sequence_length=total_len + 4,
        num_hidden_layers=1,
        layer_kv_heads=(num_heads,),
        layer_head_dims=(head_dim,),
        layer_sliding_windows=(None,),
        layer_conv_dims=((hidden_size, hidden_size),),
        conv_kernel_size=kernel_size,
    )
    from easydel.infra.sharding import coerce_runtime_sharding_resolver
    from spectrax import PartitionAxis

    resolver = coerce_runtime_sharding_resolver(PartitionAxis(), mesh=mesh)
    view = ConvKVCacheView.init(
        metadata=cache_cfg,
        layer_index=0,
        mesh=mesh,
        dtype=jnp.float32,
        runtime_sharding_resolver=resolver,
    )

    prefill_static, view = static_conv(x[:, :prefill_len, :], cache_view=view)
    prefill_dyn, view = dyn_conv(x[:, :prefill_len, :], dynamic_input=dyn_in[:, :prefill_len, :], cache_view=view)
    static_chunks = [prefill_static]
    dyn_chunks = [prefill_dyn]
    for t in range(prefill_len, total_len):
        s_t, view = static_conv(x[:, t : t + 1, :], cache_view=view)
        d_t, view = dyn_conv(x[:, t : t + 1, :], dynamic_input=dyn_in[:, t : t + 1, :], cache_view=view)
        static_chunks.append(s_t)
        dyn_chunks.append(d_t)

    np.testing.assert_allclose(
        np.asarray(jnp.concatenate(static_chunks, axis=1)),
        np.asarray(full_static),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(jnp.concatenate(dyn_chunks, axis=1)),
        np.asarray(full_dyn),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("use_seq_idx", [False, True])
def test_short_conv_sp_halo_matches_unsharded_forward_grad_and_hlo(use_seq_idx: bool):
    """Multi-device ``sp > 1`` ``ppermute`` halo matches ``sp=1`` in forward & grad with no ``L+K-1`` pad."""
    ndev = jax.device_count()
    if ndev < 2:
        pytest.skip("Requires at least 2 accelerator devices for sequence-parallel halo test.")

    sp_size = 4 if ndev >= 4 else 2
    tp_size = 2 if ndev >= sp_size * 2 else 1
    used_devices = np.asarray(jax.devices()[: tp_size * sp_size]).reshape(tp_size, sp_size)
    sp_mesh = Mesh(used_devices, axis_names=("tp", "sp"))

    rng = np.random.default_rng(404 + int(use_seq_idx))
    batch_size, seq_len = 2, 16  # local_len = 4 or 8 >= kernel_size - 1 = 3
    num_heads, head_dim, input_size, kernel_size = 4, 8, 16, 4
    hidden_size = num_heads * head_dim

    static_conv = ResidualShortConvolution(
        hidden_size=hidden_size,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=0,
        rngs=spx.Rngs(3),
    )
    static_conv.conv1d.weight.value = jnp.asarray(
        rng.standard_normal((kernel_size, 1, hidden_size)).astype(np.float32) * 0.2
    )
    static_gd, static_state = spx.export(static_conv)

    dyn_conv = DynamicResidualShortConvolution(
        hidden_size=hidden_size,
        input_size=input_size,
        num_heads=num_heads,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=1,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(4),
    )
    dyn_conv.static_weight.value = jnp.asarray(rng.standard_normal((kernel_size, hidden_size)).astype(np.float32) * 0.2)
    dyn_conv.weight_proj.weight.value = jnp.asarray(
        rng.standard_normal((input_size, num_heads * kernel_size)).astype(np.float32) * 0.2
    )
    dyn_gd, dyn_state = spx.export(dyn_conv)

    x = jnp.asarray(rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32))
    dyn_in = jnp.asarray(rng.standard_normal((batch_size, seq_len, input_size)).astype(np.float32))
    cotangent = jnp.asarray(rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32))
    seq_idx = None
    if use_seq_idx:
        # Row 0: single segment crossing all SP rank boundaries.
        # Row 1: segment boundary right at an SP chunk boundary AND mid-chunk.
        chunk = seq_len // sp_size
        seq_idx_np = np.zeros((batch_size, seq_len), dtype=np.int32)
        seq_idx_np[1, chunk : chunk + 2] = 1
        seq_idx_np[1, chunk + 2 :] = 2
        seq_idx = jnp.asarray(seq_idx_np)

    def _static_val_and_grad(x_in, state_in, s_in, cot_in):
        def _loss(xa, st):
            mod = spx.bind(static_gd, st)
            y, _ = mod(xa, seq_idx=s_in)
            return jnp.sum(y * cot_in), y

        (loss_val, y_val), grads = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(x_in, state_in)
        return loss_val, y_val, grads

    def _dyn_val_and_grad(x_in, d_in, state_in, s_in, cot_in):
        def _loss(xa, da, st):
            mod = spx.bind(dyn_gd, st)
            y, _ = mod(xa, dynamic_input=da, seq_idx=s_in)
            return jnp.sum(y * cot_in), y

        (loss_val, y_val), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(x_in, d_in, state_in)
        return loss_val, y_val, grads

    # Unsharded baseline (outside sp_mesh).
    ref_s_loss, ref_s_y, (ref_s_gx, ref_s_gst) = jax.jit(_static_val_and_grad)(x, static_state, seq_idx, cotangent)
    ref_d_loss, ref_d_y, (ref_d_gx, ref_d_gd, ref_d_gst) = jax.jit(_dyn_val_and_grad)(
        x, dyn_in, dyn_state, seq_idx, cotangent
    )

    # Sharded over sp_mesh with dim-1 sharded on "sp" and trailing feature dim on "tp".
    x_sh = jax.device_put(x, NamedSharding(sp_mesh, PartitionSpec(None, "sp", "tp")))
    cot_sh = jax.device_put(cotangent, NamedSharding(sp_mesh, PartitionSpec(None, "sp", "tp")))
    dyn_in_sh = jax.device_put(dyn_in, NamedSharding(sp_mesh, PartitionSpec(None, "sp", None)))
    seq_sh = jax.device_put(seq_idx, NamedSharding(sp_mesh, PartitionSpec(None, "sp"))) if seq_idx is not None else None
    static_state_sh = jax.tree.map(
        lambda leaf: jax.device_put(leaf, NamedSharding(sp_mesh, PartitionSpec(*(None,) * (leaf.ndim - 1), "tp"))),
        static_state,
    )
    dyn_state_sh = jax.tree.map(
        lambda leaf: jax.device_put(leaf, NamedSharding(sp_mesh, PartitionSpec(*(None,) * (leaf.ndim - 1), "tp"))),
        dyn_state,
    )

    with sp_mesh:
        jitted_static = jax.jit(_static_val_and_grad)
        jitted_dyn = jax.jit(_dyn_val_and_grad)

        # Verify lowered StableHLO uses collective_permute halo without padding to seq_len + k - 1.
        ir_static = jitted_static.lower(x_sh, static_state_sh, seq_sh, cot_sh).as_text()
        ir_dyn = jitted_dyn.lower(x_sh, dyn_in_sh, dyn_state_sh, seq_sh, cot_sh).as_text()
        padded_dim = f"{batch_size}x{seq_len + kernel_size - 1}x"
        assert padded_dim not in ir_static
        assert padded_dim not in ir_dyn
        assert "collective_permute" in ir_static
        assert "collective_permute" in ir_dyn

        sp_s_loss, sp_s_y, (sp_s_gx, sp_s_gst) = jitted_static(x_sh, static_state_sh, seq_sh, cot_sh)
        sp_d_loss, sp_d_y, (sp_d_gx, sp_d_gd, sp_d_gst) = jitted_dyn(x_sh, dyn_in_sh, dyn_state_sh, seq_sh, cot_sh)

    np.testing.assert_allclose(np.asarray(sp_s_loss), np.asarray(ref_s_loss), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_s_y), np.asarray(ref_s_y), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_s_gx), np.asarray(ref_s_gx), rtol=1e-5, atol=1e-5)
    sp_s_flat, ref_s_flat = sp_s_gst.flatten(), ref_s_gst.flatten()
    np.testing.assert_allclose(
        np.asarray(sp_s_flat["parameters/conv1d/weight"]),
        np.asarray(ref_s_flat["parameters/conv1d/weight"]),
        rtol=1e-5,
        atol=1e-5,
    )

    np.testing.assert_allclose(np.asarray(sp_d_loss), np.asarray(ref_d_loss), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_d_y), np.asarray(ref_d_y), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_d_gx), np.asarray(ref_d_gx), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(sp_d_gd), np.asarray(ref_d_gd), rtol=1e-5, atol=1e-5)
    sp_d_flat, ref_d_flat = sp_d_gst.flatten(), ref_d_gst.flatten()
    np.testing.assert_allclose(
        np.asarray(sp_d_flat["parameters/static_weight"]),
        np.asarray(ref_d_flat["parameters/static_weight"]),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(sp_d_flat["parameters/weight_proj/weight"]),
        np.asarray(ref_d_flat["parameters/weight_proj/weight"]),
        rtol=1e-5,
        atol=1e-5,
    )
