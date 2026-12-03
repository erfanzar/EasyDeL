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
from easydel.caching.hybrid import ParallelHybridCacheView
from easydel.caching.ragged_page import RaggedPagesMetadata
from easydel.caching.recurrent import RecurrentCacheConfig, RecurrentCacheView
from easydel.inference.esurge.runners.slot_contract import declared_slot_contract, lowest_slot_contract
from easydel.infra.sequence_packing import resolve_sp_halo_context
from easydel.layers.linear_attention import (
    DynamicResidualShortConvolution,
    ResidualShortConvolution,
)
from easydel.layers.linear_attention._short_conv import (
    _create_ragged_conv_op,
    _extract_recurrent_view,
    _is_packed_ragged_mode,
    _resolve_conv_slice,
)
from easydel.operations._base_operation import BaseOperation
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


@pytest.mark.cpu_ok
def test_short_conv_esurge_slot_contract_and_cache_discovery_contracts():
    """Verify eSurge slot contract, ragged_conv_op registration, slice layout, and mode predicates (zero array compute)."""
    assert ResidualShortConvolution.esurge_recurrent_slot_contract == "slots"
    assert DynamicResidualShortConvolution.esurge_recurrent_slot_contract == "slots"

    static_stub = object.__new__(ResidualShortConvolution)
    dyn_stub = object.__new__(DynamicResidualShortConvolution)
    assert declared_slot_contract(static_stub) == "slots"
    assert declared_slot_contract(dyn_stub) == "slots"
    assert lowest_slot_contract(["slots"] * 4, num_recurrent_layers=2) == "slots"

    # Constructor and forward signatures accept optional config and cache_metadata.
    assert inspect.signature(ResidualShortConvolution.__init__).parameters["config"].default is None
    assert inspect.signature(DynamicResidualShortConvolution.__init__).parameters["config"].default is None
    assert inspect.signature(ResidualShortConvolution.forward).parameters["cache_metadata"].default is None
    assert inspect.signature(DynamicResidualShortConvolution.forward).parameters["cache_metadata"].default is None

    # Registered BaseOperation instance with zero spx.Module / Parameter leaves.
    op = _create_ragged_conv_op(None)
    assert isinstance(op, BaseOperation)
    assert not isinstance(op, spx.Module)
    assert op.get_impl_name() == "ragged_causal_conv1d"

    # ParallelHybridCacheView unwrapping reads conv_slices from .recurrent.metadata (not .transformer.metadata).
    rec_meta = SimpleNamespace(conv_slices=((0, 8), (8, 16), (16, 48), (48, 80)))
    rec_view = SimpleNamespace(metadata=rec_meta, conv_state=SimpleNamespace(shape=(4, 80, 4)))
    hybrid_view = SimpleNamespace(
        transformer=SimpleNamespace(metadata=SimpleNamespace()),
        recurrent=rec_view,
        is_ragged=True,
    )
    assert _extract_recurrent_view(hybrid_view) is rec_view
    assert _extract_recurrent_view(rec_view) is rec_view
    assert _resolve_conv_slice(rec_view, 0, 8, rec_view.conv_state) == (0, 8)
    assert _resolve_conv_slice(rec_view, 2, 32, rec_view.conv_state) == (16, 48)
    with pytest.raises(ValueError, match="does not match hidden_size"):
        _resolve_conv_slice(rec_view, 0, 12, rec_view.conv_state)

    single_rec = SimpleNamespace(
        metadata=SimpleNamespace(conv_slices=None), conv_state=SimpleNamespace(shape=(4, 16, 4))
    )
    assert _resolve_conv_slice(single_rec, 0, 16, single_rec.conv_state) == (0, 16)
    with pytest.raises(ValueError, match="missing `conv_slices`"):
        _resolve_conv_slice(single_rec, 1, 16, single_rec.conv_state)

    # Dense vs packed ragged continuous-batching mode detection.
    assert _is_packed_ragged_mode(hybrid_view, None, batch_size=1) is False
    dense_meta = SimpleNamespace(starts=None)
    assert _is_packed_ragged_mode(hybrid_view, dense_meta, batch_size=2) is False
    ragged_meta_1d = SimpleNamespace(
        query_start_loc=SimpleNamespace(ndim=1),
        num_seqs=SimpleNamespace(),
        request_distribution=SimpleNamespace(),
    )
    assert _is_packed_ragged_mode(hybrid_view, ragged_meta_1d, batch_size=1) is True
    assert _is_packed_ragged_mode(rec_view, ragged_meta_1d, batch_size=1) is True
    assert _is_packed_ragged_mode(rec_view, ragged_meta_1d, batch_size=2) is False
    ragged_meta_2d = SimpleNamespace(
        query_start_loc=SimpleNamespace(ndim=2),
        num_seqs=SimpleNamespace(),
        request_distribution=None,
    )
    assert _is_packed_ragged_mode(rec_view, ragged_meta_2d, batch_size=2) is True


def test_short_conv_parallel_hybrid_dense_matches_uncached():
    """Dense ``ParallelHybridCacheView`` multi-conv chunked prefill + decode matches uncached forward."""
    rng = np.random.default_rng(901)
    batch_size, input_size, kernel_size = 2, 16, 4
    k_dim, v_dim, h_dim = 16, 16, 24
    conv_dims = (k_dim, v_dim, h_dim, h_dim)
    conv_slices = ((0, 16), (16, 32), (32, 56), (56, 80))
    total_conv_dim = sum(conv_dims)
    total_len = 11  # split into chunks of 5, 2 (< K), 1, 1, 1, 1

    c0 = DynamicResidualShortConvolution(
        hidden_size=k_dim,
        input_size=input_size,
        num_heads=2,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=0,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(10),
    )
    c1 = DynamicResidualShortConvolution(
        hidden_size=v_dim,
        input_size=input_size,
        num_heads=2,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=1,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(11),
    )
    c2 = ResidualShortConvolution(
        hidden_size=h_dim, conv_kernel_size=kernel_size, layer_idx=0, conv_idx=2, rngs=spx.Rngs(12)
    )
    c3 = ResidualShortConvolution(
        hidden_size=h_dim, conv_kernel_size=kernel_size, layer_idx=0, conv_idx=3, rngs=spx.Rngs(13)
    )

    # Verify self.ragged_conv_op adds zero extra parameter/state leaves to GraphDef/State.
    assert set(spx.export(c2)[1].flatten().keys()) == {"parameters/conv1d/weight"}
    assert set(spx.export(c0)[1].flatten().keys()) == {"parameters/static_weight", "parameters/weight_proj/weight"}

    for mod in (c0, c1):
        mod.static_weight.value = jnp.asarray(
            rng.standard_normal(mod.static_weight.value.shape).astype(np.float32) * 0.25
        )
        mod.weight_proj.weight.value = jnp.asarray(
            rng.standard_normal(mod.weight_proj.weight.shape).astype(np.float32) * 0.25
        )
    for mod in (c2, c3):
        mod.conv1d.weight.value = jnp.asarray(
            rng.standard_normal(mod.conv1d.weight.value.shape).astype(np.float32) * 0.25
        )

    xs = [jnp.asarray(rng.standard_normal((batch_size, total_len, d)).astype(np.float32)) for d in conv_dims]
    dyn_in = jnp.asarray(rng.standard_normal((batch_size, total_len, input_size)).astype(np.float32))

    refs = [
        c0(xs[0], dynamic_input=dyn_in)[0],
        c1(xs[1], dynamic_input=dyn_in)[0],
        c2(xs[2])[0],
        c3(xs[3])[0],
    ]

    rec_cfg = RecurrentCacheConfig.create(
        num_hidden_layers=1,
        partition_axis=spx.PartitionAxis(),
        batch_size=batch_size,
        conv_dim=total_conv_dim,
        conv_kernel_size=kernel_size,
        recurrent_state_shape=None,
        conv_shard_head_axis=False,
        conv_slices=conv_slices,
    )
    rec_view = RecurrentCacheView(
        conv_state=jnp.zeros((batch_size, total_conv_dim, kernel_size), dtype=jnp.float32),
        recurrent_state=None,
        positions=jnp.zeros((batch_size,), dtype=jnp.int32),
        metadata=rec_cfg,
        layer_index=0,
    )
    hybrid_view = ParallelHybridCacheView(transformer=None, recurrent=rec_view, layer_index=0)

    chunk_bounds = [(0, 5), (5, 7), (7, 8), (8, 9), (9, 10), (10, 11)]
    collected = [[] for _ in range(4)]
    for s_tok, e_tok in chunk_bounds:
        y0, hybrid_view = c0(xs[0][:, s_tok:e_tok, :], dynamic_input=dyn_in[:, s_tok:e_tok, :], cache_view=hybrid_view)
        y1, hybrid_view = c1(xs[1][:, s_tok:e_tok, :], dynamic_input=dyn_in[:, s_tok:e_tok, :], cache_view=hybrid_view)
        y2, hybrid_view = c2(xs[2][:, s_tok:e_tok, :], cache_view=hybrid_view)
        y3, hybrid_view = c3(xs[3][:, s_tok:e_tok, :], cache_view=hybrid_view)
        for idx, y_chunk in enumerate((y0, y1, y2, y3)):
            collected[idx].append(y_chunk)
        assert hybrid_view.conv_state is hybrid_view.recurrent.conv_state

    for idx in range(4):
        got = jnp.concatenate(collected[idx], axis=1)
        np.testing.assert_allclose(np.asarray(got), np.asarray(refs[idx]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kernel_size", [1, 4])
def test_short_conv_esurge_packed_continuous_batching_parity(kernel_size: int):
    """eSurge packed ``(1, T)`` static + dynamic convs match per-request dense reference across mixed batches."""
    rng = np.random.default_rng(950 + kernel_size)
    num_heads, head_dim, input_size = 2, 8, 12
    dyn_dim = num_heads * head_dim  # 16
    static_dim = 20
    conv_slices = ((0, dyn_dim), (dyn_dim, dyn_dim + static_dim))
    total_conv_dim = dyn_dim + static_dim
    num_pool_slots = 6
    max_reqs = 4

    dyn_conv = DynamicResidualShortConvolution(
        hidden_size=dyn_dim,
        input_size=input_size,
        num_heads=num_heads,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=0,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(20 + kernel_size),
    )
    static_conv = ResidualShortConvolution(
        hidden_size=static_dim,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=1,
        rngs=spx.Rngs(30 + kernel_size),
    )
    dyn_conv.static_weight.value = jnp.asarray(rng.standard_normal((kernel_size, dyn_dim)).astype(np.float32) * 0.25)
    dyn_conv.weight_proj.weight.value = jnp.asarray(
        rng.standard_normal((input_size, num_heads * kernel_size)).astype(np.float32) * 0.25
    )
    static_conv.conv1d.weight.value = jnp.asarray(
        rng.standard_normal((kernel_size, 1, static_dim)).astype(np.float32) * 0.25
    )

    # Four independent requests with distinct schedules (prefill, sub-K chunked prefill, mixed continuation, decode).
    # Req A (slot 4): 6 + 1 + 1 = 8 tokens
    # Req B (slot 1): 2 + 3 + 1 = 6 tokens  (starts < K!)
    # Req C (slot 5): 5 + 1 + 1 = 7 tokens
    # Req D (slot 0): 0 + 4 + 1 = 5 tokens  (admitted at step 2!)
    req_lens = {"A": 8, "B": 6, "C": 7, "D": 5}
    req_slots = {"A": 4, "B": 1, "C": 5, "D": 0}
    unused_slots = (2, 3)

    req_x_dyn = {
        name: jnp.asarray(rng.standard_normal((1, length, dyn_dim)).astype(np.float32))
        for name, length in req_lens.items()
    }
    req_din = {
        name: jnp.asarray(rng.standard_normal((1, length, input_size)).astype(np.float32))
        for name, length in req_lens.items()
    }
    req_x_static = {
        name: jnp.asarray(rng.standard_normal((1, length, static_dim)).astype(np.float32))
        for name, length in req_lens.items()
    }

    ref_dyn = {name: dyn_conv(req_x_dyn[name], dynamic_input=req_din[name])[0][0] for name in req_lens}
    ref_static = {name: static_conv(req_x_static[name])[0][0] for name in req_lens}

    # Initialize pool with sentinel 999.0 in unused slots (2, 3) to verify strict slot isolation.
    init_pool = np.zeros((num_pool_slots, total_conv_dim, kernel_size), dtype=np.float32)
    for slot in unused_slots:
        init_pool[slot] = 999.0

    rec_cfg = RecurrentCacheConfig.create(
        num_hidden_layers=1,
        partition_axis=spx.PartitionAxis(),
        batch_size=num_pool_slots,
        conv_dim=total_conv_dim,
        conv_kernel_size=kernel_size,
        recurrent_state_shape=None,
        conv_shard_head_axis=False,
        conv_slices=conv_slices,
    )
    rec_view = RecurrentCacheView(
        conv_state=jnp.asarray(init_pool),
        recurrent_state=None,
        positions=jnp.zeros((num_pool_slots,), dtype=jnp.int32),
        metadata=rec_cfg,
        layer_index=0,
    )
    hybrid_view = ParallelHybridCacheView(transformer=None, recurrent=rec_view, layer_index=0)

    # 3 packed continuous-batching steps with row permutations + trailing garbage pad tokens.
    steps = [
        # Step 1: 3 active requests (prefill + sub-K chunk) in 16-token bucket (3 trailing pad tokens).
        ([("A", 0, 6), ("B", 0, 2), ("C", 0, 5)], 16),
        # Step 2: Reordered rows, mixed chunk continuation + decode + newly admitted Req D (16-token bucket).
        ([("B", 2, 5), ("A", 6, 7), ("D", 0, 4), ("C", 5, 6)], 16),
        # Step 3: Pure decode for all 4 requests in another permutation (8-token bucket, 4 pad tokens).
        ([("D", 4, 5), ("C", 6, 7), ("B", 5, 6), ("A", 7, 8)], 8),
    ]

    for active_entries, bucket_tokens in steps:
        x_dyn_parts = [req_x_dyn[name][0, s:e, :] for name, s, e in active_entries]
        din_parts = [req_din[name][0, s:e, :] for name, s, e in active_entries]
        x_stat_parts = [req_x_static[name][0, s:e, :] for name, s, e in active_entries]
        valid_tokens = sum(e - s for _, s, e in active_entries)
        pad_tokens = bucket_tokens - valid_tokens

        # Fill trailing pad tokens with non-zero garbage to verify zeroing past query_start_loc[num_reqs].
        x_dyn_buf = jnp.concatenate([*x_dyn_parts, jnp.full((pad_tokens, dyn_dim), 77.0, dtype=jnp.float32)], axis=0)[
            None, ...
        ]
        din_buf = jnp.concatenate([*din_parts, jnp.full((pad_tokens, input_size), 55.0, dtype=jnp.float32)], axis=0)[
            None, ...
        ]
        x_stat_buf = jnp.concatenate(
            [*x_stat_parts, jnp.full((pad_tokens, static_dim), 88.0, dtype=jnp.float32)], axis=0
        )[None, ...]

        qsl_list = [0]
        slot_list = []
        for name, s, e in active_entries:
            qsl_list.append(qsl_list[-1] + (e - s))
            slot_list.append(req_slots[name])
        while len(qsl_list) < max_reqs + 1:
            qsl_list.append(qsl_list[-1])
            slot_list.append(0)  # inactive trailing row points at slot 0 (must NOT clobber slot 0!)

        num_reqs = len(active_entries)
        meta = RaggedPagesMetadata(
            pages_tables=jnp.zeros((max_reqs, 1), dtype=jnp.int32),
            context_lens=jnp.zeros((max_reqs,), dtype=jnp.int32),
            query_start_loc=jnp.asarray(qsl_list, dtype=jnp.int32),
            num_seqs=jnp.asarray([num_reqs], dtype=jnp.int32),
            request_distribution=jnp.asarray([0, 0, num_reqs], dtype=jnp.int32),
            recurrent_state_indices=jnp.asarray(slot_list, dtype=jnp.int32),
            version="v3",
        )

        out_dyn, hybrid_view = dyn_conv(x_dyn_buf, dynamic_input=din_buf, cache_view=hybrid_view, cache_metadata=meta)
        out_stat, hybrid_view = static_conv(x_stat_buf, cache_view=hybrid_view, cache_metadata=meta)

        # Verify every active request token matches dense per-request reference.
        cursor = 0
        for name, s, e in active_entries:
            n_tok = e - s
            np.testing.assert_allclose(
                np.asarray(out_dyn[0, cursor : cursor + n_tok, :]),
                np.asarray(ref_dyn[name][s:e, :]),
                rtol=1e-5,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                np.asarray(out_stat[0, cursor : cursor + n_tok, :]),
                np.asarray(ref_static[name][s:e, :]),
                rtol=1e-5,
                atol=1e-5,
            )
            cursor += n_tok

        # Verify trailing pad tokens are strictly zeroed.
        np.testing.assert_array_equal(np.asarray(out_dyn[0, valid_tokens:, :]), 0.0)
        np.testing.assert_array_equal(np.asarray(out_stat[0, valid_tokens:, :]), 0.0)

        # Verify unused pool slots (2, 3) are completely untouched.
        pool_now = np.asarray(hybrid_view.conv_state)
        for slot in unused_slots:
            np.testing.assert_array_equal(pool_now[slot], 999.0)


def test_short_conv_esurge_rank_major_dp_packed_parity():
    """Rank-major 2-D ``query_start_loc`` DP packed mode matches per-request dense reference.

    Covers per-rank pooled slots larger than ``rows_per_rank`` (``slots_per_rank > rows_per_rank``),
    unmodified inactive-slot isolation, multi-step continuation, 1-D flattened ``recurrent_state_indices``,
    and global ``(1,)`` ``num_seqs`` fallback when ``request_distribution`` is omitted.
    """
    rng = np.random.default_rng(977)
    dp_size, rows_per_rank, slots_per_rank, tokens_per_rank = 2, 2, 3, 8
    total_slots = dp_size * slots_per_rank
    num_heads, head_dim, input_size, kernel_size = 2, 4, 8, 4
    dyn_dim = num_heads * head_dim
    static_dim = 12
    conv_slices = ((0, dyn_dim), (dyn_dim, dyn_dim + static_dim))
    total_conv_dim = dyn_dim + static_dim

    dyn_conv = DynamicResidualShortConvolution(
        hidden_size=dyn_dim,
        input_size=input_size,
        num_heads=num_heads,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=0,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(41),
    )
    static_conv = ResidualShortConvolution(
        hidden_size=static_dim,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=1,
        rngs=spx.Rngs(42),
    )
    dyn_conv.static_weight.value = jnp.asarray(rng.standard_normal((kernel_size, dyn_dim)).astype(np.float32) * 0.2)
    dyn_conv.weight_proj.weight.value = jnp.asarray(
        rng.standard_normal((input_size, num_heads * kernel_size)).astype(np.float32) * 0.2
    )
    static_conv.conv1d.weight.value = jnp.asarray(
        rng.standard_normal((kernel_size, 1, static_dim)).astype(np.float32) * 0.2
    )

    # Full uncached trajectories for 3 requests: (rank 0 req A len 7, rank 0 req B len 4, rank 1 req C len 8).
    req_specs = {
        "r0_a": (0, 2, 7),  # (rank, local_slot, total_len)
        "r0_b": (0, 0, 4),
        "r1_c": (1, 2, 8),
    }
    full_xd = {
        k: jnp.asarray(rng.standard_normal((1, n, dyn_dim)).astype(np.float32)) for k, (_, _, n) in req_specs.items()
    }
    full_di = {
        k: jnp.asarray(rng.standard_normal((1, n, input_size)).astype(np.float32)) for k, (_, _, n) in req_specs.items()
    }
    full_xs = {
        k: jnp.asarray(rng.standard_normal((1, n, static_dim)).astype(np.float32)) for k, (_, _, n) in req_specs.items()
    }
    ref_d = {k: np.asarray(dyn_conv(full_xd[k], dynamic_input=full_di[k])[0][0]) for k in req_specs}
    ref_s = {k: np.asarray(static_conv(full_xs[k])[0][0]) for k in req_specs}

    # Seed unused pool slots with sentinel 777.0 (rank 0 slot 1 -> global 1; rank 1 slots 0, 1 -> global 3, 4).
    init_pool = np.zeros((total_slots, total_conv_dim, kernel_size), dtype=np.float32)
    unused_global_slots = (1, 3, 4)
    for gslot in unused_global_slots:
        init_pool[gslot] = 777.0

    rec_cfg = RecurrentCacheConfig.create(
        num_hidden_layers=1,
        partition_axis=spx.PartitionAxis(),
        batch_size=total_slots,
        conv_dim=total_conv_dim,
        conv_kernel_size=kernel_size,
        recurrent_state_shape=None,
        conv_shard_head_axis=False,
        conv_slices=conv_slices,
    )
    rec_view = RecurrentCacheView(
        conv_state=jnp.asarray(init_pool),
        recurrent_state=None,
        positions=jnp.zeros((total_slots,), dtype=jnp.int32),
        metadata=rec_cfg,
        layer_index=0,
    )
    hybrid_view = ParallelHybridCacheView(transformer=None, recurrent=rec_view, layer_index=0)

    # Step 1: 2-D request_distribution + 2-D rank-local slots reaching into local slot 2 (> rows_per_rank - 1).
    x_dyn_1 = np.full((dp_size, tokens_per_rank, dyn_dim), 42.0, dtype=np.float32)
    din_1 = np.full((dp_size, tokens_per_rank, input_size), 42.0, dtype=np.float32)
    x_stat_1 = np.full((dp_size, tokens_per_rank, static_dim), 42.0, dtype=np.float32)
    x_dyn_1[0, 0:5], din_1[0, 0:5], x_stat_1[0, 0:5] = (
        full_xd["r0_a"][0, 0:5],
        full_di["r0_a"][0, 0:5],
        full_xs["r0_a"][0, 0:5],
    )
    x_dyn_1[0, 5:7], din_1[0, 5:7], x_stat_1[0, 5:7] = (
        full_xd["r0_b"][0, 0:2],
        full_di["r0_b"][0, 0:2],
        full_xs["r0_b"][0, 0:2],
    )
    x_dyn_1[1, 0:6], din_1[1, 0:6], x_stat_1[1, 0:6] = (
        full_xd["r1_c"][0, 0:6],
        full_di["r1_c"][0, 0:6],
        full_xs["r1_c"][0, 0:6],
    )

    meta_1 = RaggedPagesMetadata(
        pages_tables=jnp.zeros((dp_size * rows_per_rank, 1), dtype=jnp.int32),
        context_lens=jnp.asarray([5, 2, 6, 0], dtype=jnp.int32),
        query_start_loc=jnp.asarray([[0, 5, 7], [0, 6, 6]], dtype=jnp.int32),
        num_seqs=jnp.asarray([3], dtype=jnp.int32),
        request_distribution=jnp.asarray([[0, 0, 2], [0, 0, 1]], dtype=jnp.int32),
        recurrent_state_indices=jnp.asarray([[2, 0], [2, 1]], dtype=jnp.int32),
        version="v3",
    )
    out_d1, hybrid_view = dyn_conv(
        jnp.asarray(x_dyn_1), dynamic_input=jnp.asarray(din_1), cache_view=hybrid_view, cache_metadata=meta_1
    )
    out_s1, hybrid_view = static_conv(jnp.asarray(x_stat_1), cache_view=hybrid_view, cache_metadata=meta_1)

    np.testing.assert_allclose(np.asarray(out_d1[0, 0:5]), ref_d["r0_a"][0:5], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_d1[0, 5:7]), ref_d["r0_b"][0:2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_d1[1, 0:6]), ref_d["r1_c"][0:6], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_s1[0, 0:5]), ref_s["r0_a"][0:5], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_s1[0, 5:7]), ref_s["r0_b"][0:2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_s1[1, 0:6]), ref_s["r1_c"][0:6], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(out_d1[0, 7:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_s1[0, 7:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_d1[1, 6:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_s1[1, 6:]), 0.0)

    # Step 2: continuation with request_distribution=None, global (1,) num_seqs, and 1-D flat recurrent_state_indices
    # (plus swapped row order on rank 0: r0_b in row 0, r0_a in row 1).
    x_dyn_2 = np.full((dp_size, tokens_per_rank, dyn_dim), -17.0, dtype=np.float32)
    din_2 = np.full((dp_size, tokens_per_rank, input_size), -17.0, dtype=np.float32)
    x_stat_2 = np.full((dp_size, tokens_per_rank, static_dim), -17.0, dtype=np.float32)
    x_dyn_2[0, 0:2], din_2[0, 0:2], x_stat_2[0, 0:2] = (
        full_xd["r0_b"][0, 2:4],
        full_di["r0_b"][0, 2:4],
        full_xs["r0_b"][0, 2:4],
    )
    x_dyn_2[0, 2:4], din_2[0, 2:4], x_stat_2[0, 2:4] = (
        full_xd["r0_a"][0, 5:7],
        full_di["r0_a"][0, 5:7],
        full_xs["r0_a"][0, 5:7],
    )
    x_dyn_2[1, 0:2], din_2[1, 0:2], x_stat_2[1, 0:2] = (
        full_xd["r1_c"][0, 6:8],
        full_di["r1_c"][0, 6:8],
        full_xs["r1_c"][0, 6:8],
    )

    meta_2 = RaggedPagesMetadata(
        pages_tables=jnp.zeros((dp_size * rows_per_rank, 1), dtype=jnp.int32),
        context_lens=jnp.asarray([4, 7, 8, 0], dtype=jnp.int32),
        query_start_loc=jnp.asarray([[0, 2, 4], [0, 2, 0]], dtype=jnp.int32),
        num_seqs=jnp.asarray([3], dtype=jnp.int32),
        request_distribution=None,
        recurrent_state_indices=jnp.asarray([0, 2, 2, 0], dtype=jnp.int32),
        version="v3",
    )
    out_d2, hybrid_view = dyn_conv(
        jnp.asarray(x_dyn_2), dynamic_input=jnp.asarray(din_2), cache_view=hybrid_view, cache_metadata=meta_2
    )
    out_s2, hybrid_view = static_conv(jnp.asarray(x_stat_2), cache_view=hybrid_view, cache_metadata=meta_2)

    np.testing.assert_allclose(np.asarray(out_d2[0, 0:2]), ref_d["r0_b"][2:4], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_d2[0, 2:4]), ref_d["r0_a"][5:7], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_d2[1, 0:2]), ref_d["r1_c"][6:8], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_s2[0, 0:2]), ref_s["r0_b"][2:4], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_s2[0, 2:4]), ref_s["r0_a"][5:7], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_s2[1, 0:2]), ref_s["r1_c"][6:8], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(out_d2[0, 4:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_s2[0, 4:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_d2[1, 2:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_s2[1, 2:]), 0.0)

    pool_now = np.asarray(hybrid_view.conv_state)
    for gslot in unused_global_slots:
        np.testing.assert_array_equal(pool_now[gslot], 777.0)
