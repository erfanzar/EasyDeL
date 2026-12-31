# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""GPU capability checks without initializing an accelerator."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from easydel.layers import _gpu_dispatch as dispatch
from ejkernel.callib import _tilelang_ffi


@pytest.mark.cpu_ok
@pytest.mark.parametrize(("manual_axes", "constrain"), [((), True), (("fsdp",), False), (("tp",), True)])
def test_rope_table_keeps_the_ambient_manual_mesh(monkeypatch, manual_axes, constrain):
    from easydel import layers
    from easydel.infra import base_config, utils

    ambient = SimpleNamespace(
        empty=False, axis_names=("fsdp", "tp"), shape={"fsdp": 2, "tp": 1}, manual_axes=manual_axes
    )
    cfg = SimpleNamespace(
        head_dim=128,
        granted_freq_max_position_embedding=4096,
        rope_theta=10000.0,
        _get_rope_config=MagicMock(),
        mesh=object(),
    )
    freq, constraint = MagicMock(), MagicMock()
    monkeypatch.setattr(layers, "get_frequencies", freq)
    monkeypatch.setattr(base_config.jax.sharding, "get_abstract_mesh", lambda: ambient)
    monkeypatch.setattr(base_config.spx, "with_sharding_constraint", constraint)
    monkeypatch.setattr(utils, "ModuleCaches", lambda value: value)
    table = base_config.EasyDeLBaseConfig.get_basic_frequencies(cfg)
    raw = freq.return_value.astype.return_value
    if constrain:
        constraint.assert_called_once_with(raw, base_config.Ps(), mesh=cfg.mesh, ignore_mpmd=True)
        assert table is constraint.return_value
    else:
        constraint.assert_not_called()
        assert table is raw


@pytest.mark.cpu_ok
@pytest.mark.parametrize("manual_axes", [("fsdp",), ("tp",), ()])
def test_lm_head_does_not_pregather_manual_fsdp(monkeypatch, manual_axes):
    from easydel.infra import base_module

    mesh = SimpleNamespace(shape={"fsdp": 2, "tp": 1})
    paxis = MagicMock()
    paxis.resolve_axis.return_value = ("fsdp",)
    module = MagicMock(
        config=SimpleNamespace(mesh=mesh, partition_axis=paxis), _LM_HEAD_PREGATHER_MAX_SHARD_BYTES=1 << 30
    )
    module._lm_head_kernel_spec.return_value = base_module.PartitionSpec("fsdp", None)
    weight = MagicMock(spec=base_module.jax.core.Tracer, shape=(2048, 248320), ndim=2, dtype=base_module.jnp.bfloat16)
    head = SimpleNamespace(dtype=weight.dtype, weight=SimpleNamespace(value=weight))
    ambient = SimpleNamespace(manual_axes=manual_axes)
    monkeypatch.setattr(base_module.jax.sharding, "get_abstract_mesh", lambda: ambient)
    constraint = MagicMock()
    monkeypatch.setattr(base_module.spx, "with_sharding_constraint", constraint)
    result = base_module.EasyDeLBaseModule._pregather_lm_head_weight(module, head, None)
    if "fsdp" in manual_axes:
        constraint.assert_not_called()
        assert result is None
    else:
        constraint.assert_called_once_with(weight, base_module.PartitionSpec(None, None), mesh=mesh)
        assert result is constraint.return_value


@pytest.mark.cpu_ok
def test_ce_does_not_reshard_an_already_local_batch(monkeypatch):
    mesh = SimpleNamespace(size=2, shape={"fsdp": 2})
    pm = MagicMock()
    pm.return_value.resolve.side_effect = [("fsdp", None), ("fsdp", None, None)]
    monkeypatch.setattr(dispatch.spx, "PartitionManager", pm)
    monkeypatch.setattr(dispatch, "ambient_manual_mesh_state", lambda: (True, True))
    assert dispatch.resolve_gpu_ce_sharding(object(), mesh, 3, (2, 4096)) == (None, None, None)
    pm.assert_not_called()


@pytest.mark.cpu_ok
def test_tilelang_only_dispatch_uses_the_ffi_probe(monkeypatch):
    monkeypatch.setattr(dispatch.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(dispatch, "check_bool_flag", lambda *args: False)
    monkeypatch.setattr(_tilelang_ffi, "has_tilelang_ffi_support", lambda: True)
    assert dispatch.has_gpu_ffi_support(cute=False, tilelang=True)
    monkeypatch.setattr(_tilelang_ffi, "has_tilelang_ffi_support", lambda: False)
    assert not dispatch.has_gpu_ffi_support(cute=False, tilelang=True)


@pytest.mark.cpu_ok
def test_ple_stateless_gpu_conv_requests_silu(monkeypatch):
    from easydel.layers.embeddings._ple import PLELayer

    conv = MagicMock()
    monkeypatch.setattr(dispatch, "dispatch_gpu_conv1d", conv)
    layer = SimpleNamespace(short_conv_state_len=2, conv_kernel_size=2, conv_dilation=2, conv1d=MagicMock(), config=None)
    hidden = MagicMock(shape=(1, 16, 64))
    out, _ = PLELayer._short_conv(layer, hidden)
    assert out is conv.return_value
    assert conv.call_args.kwargs["activation"] == "silu"


@pytest.mark.cpu_ok
@pytest.mark.parametrize("active_axis", [None, "sp"])
def test_conv_dispatch_respects_halo_axis(monkeypatch, active_axis):
    from easydel import operations
    from easydel.infra import sequence_packing

    op = MagicMock()
    monkeypatch.setattr(operations, "resolve_operation", lambda name: op)
    monkeypatch.setattr(dispatch, "has_gpu_ffi_support", lambda **kw: True)
    monkeypatch.setattr(dispatch, "is_gpu_float", lambda value: True)
    monkeypatch.setattr(dispatch, "resolve_gpu_conv_sharding", lambda *a, **kw: (True, None, None, None, None))
    context = (None, active_axis, 2 if active_axis else 1, bool(active_axis))
    halo = MagicMock(return_value=context)
    monkeypatch.setattr(sequence_packing, "resolve_sp_halo_context", halo)
    x, w, segments = MagicMock(shape=(2, 128, 64)), MagicMock(shape=(64, 4)), MagicMock()
    result = dispatch.dispatch_gpu_conv1d(x, w, segment_ids=segments, dilation=2)
    halo.assert_called_once_with(x, 128, 6, seq_dim=1, sp_axis="sp", extra_seq_arrays=((segments, 1),))
    if active_axis:
        op.assert_not_called()
        assert result is None
    else:
        assert result is op.return_value
