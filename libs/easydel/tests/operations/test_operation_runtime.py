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

"""Pure-Python contract tests for EasyDeL's operation runtime, caching, and discovery."""

from __future__ import annotations

import copy
import gc
import pickle
import weakref
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import spectrax as spx
from easydel.caching import RecurrentCache
from easydel.infra import EasyDeLBaseConfig, EasyDeLBaseModule
from easydel.infra.elarge import eLargeModel
from easydel.infra.mixins.operation_cache import LayerOperationInfo, OperationCacheMixin
from easydel.operations import (
    FusedMlpOp,
    OperationMetadata,
    OperationRegistry,
    active_operation_config,
    invalidate_operation_cache,
    resolve_operation,
    resolve_operation_metadata,
)
from easydel.operations import runtime as op_runtime
from easydel.operations.requirements import CacheType, OperationRequirements
from ejkernel.modules.operations.configs import BaseOperationConfig, FusedMlpConfig, GatedDeltaRuleConfig
from jax import numpy as jnp
from spectrax import PartitionAxis

pytestmark = pytest.mark.cpu_ok


def test_resolve_operation_does_not_mutate_config_dict_hash_or_equality():
    cfg = EasyDeLBaseConfig()
    before_dict = dict(cfg.__dict__)
    before_hash = hash(cfg)
    cfg_copy = copy.deepcopy(cfg)

    meta = resolve_operation_metadata(cfg)
    op_direct = resolve_operation("fused_mlp", cfg)
    op_method = cfg.get_operation("fused_mlp")
    op_ssm = cfg.get_operation("ssm2", runtime_dtype=jnp.float32)

    assert isinstance(op_direct, FusedMlpOp)
    assert op_direct is op_method
    assert op_direct.metadata is meta
    assert op_ssm.metadata.runtime_dtype == jnp.float32

    assert cfg.__dict__ == before_dict
    assert hash(cfg) == before_hash
    assert cfg == cfg_copy
    assert pickle.loads(pickle.dumps(cfg)) == cfg_copy


def test_operation_cache_hits_and_invalidation_on_config_mutations():
    cfg = EasyDeLBaseConfig(attn_dtype=jnp.bfloat16, attn_softmax_dtype=jnp.float32)
    op1 = cfg.get_operation("fused_mlp")
    op2 = resolve_operation("fused_mlp", cfg)
    op3 = resolve_operation("fused_mlp", cfg, runtime_dtype=jnp.bfloat16)
    assert op1 is op2
    assert op1 is op3

    # Instance-level requires_cache overrides stay distinct and do not leak.
    conv_default = cfg.get_operation("ragged_causal_conv1d")
    conv_cacheless = cfg.get_operation("ragged_causal_conv1d", requires_cache=False)
    conv_cacheless_hit = cfg.get_operation("ragged_causal_conv1d", requires_cache=False)
    assert conv_default is not conv_cacheless
    assert conv_cacheless is conv_cacheless_hit
    assert conv_default.get_instance_requirements().cache.requires_cache is True
    assert conv_cacheless.get_instance_requirements().cache.requires_cache is False

    # set_operation_config invalidates and propagates the new override.
    mlp_cfg1 = FusedMlpConfig(platform="xla", backend="any", tile_i=1024)
    cfg.set_operation_config("fused_mlp", mlp_cfg1)
    op4 = cfg.get_operation("fused_mlp")
    assert op4 is not op1
    assert op4.metadata.get_operation_config("fused_mlp") is mlp_cfg1

    # set_operation_configs invalidates and supports clearing via None.
    mlp_cfg2 = FusedMlpConfig(platform="auto", backend="any", tile_i=2048)
    cfg.set_operation_configs(fused_mlp=mlp_cfg2)
    op5 = cfg.get_operation("fused_mlp")
    assert op5 is not op4
    assert op5.metadata.get_operation_config("fused_mlp") is mlp_cfg2

    cfg.set_operation_config("fused_mlp", None)
    op6 = cfg.get_operation("fused_mlp")
    assert op6 is not op5
    assert op6.metadata.get_operation_config("fused_mlp") is None

    # Mutating platform, attn_dtype, attn_softmax_dtype, partition_axis, and mesh all invalidate.
    cfg.platform = "pallas"
    op7 = cfg.get_operation("fused_mlp")
    assert op7 is not op6
    assert op7.metadata.platform == "pallas"

    cfg.attn_dtype = jnp.float32
    op8 = cfg.get_operation("fused_mlp")
    assert op8 is not op7
    assert op8.metadata.runtime_dtype == jnp.float32

    cfg.attn_softmax_dtype = jnp.bfloat16
    op9 = cfg.get_operation("fused_mlp")
    assert op9 is not op8
    assert op9.metadata.runtime_softmax_dtype == jnp.bfloat16

    cfg.partition_axis = PartitionAxis(batch_axis="dp")
    op10 = cfg.get_operation("fused_mlp")
    assert op10 is not op9

    device = jax.devices()[0]
    mesh1 = jax.sharding.Mesh(np.array([device]), ("dp",))
    mesh2 = jax.sharding.Mesh(np.array([device]), ("tp",))
    cfg.set_model_mesh(mesh1)
    op11 = cfg.get_operation("fused_mlp")
    assert op11 is not op10
    assert op11.metadata.mesh.axis_names == ("dp",)

    cfg.set_model_mesh(mesh2)
    op12 = cfg.get_operation("fused_mlp")
    assert op12 is not op11
    assert op12.metadata.mesh.axis_names == ("tp",)

    invalidate_operation_cache(cfg)
    op13 = cfg.get_operation("fused_mlp")
    assert op13 is not op12


def test_weakref_cache_eviction_on_config_gc():
    def _populate() -> int:
        temp_cfg = EasyDeLBaseConfig()
        _ = resolve_operation("fused_mlp", temp_cfg)
        cid = id(temp_cfg)
        assert cid in op_runtime._OP_CACHE
        return cid

    config_id = _populate()
    gc.collect()
    assert config_id not in op_runtime._OP_CACHE


def test_weakref_cache_eviction_on_non_slot_config_gc():
    class _NonSlotConfig:
        def __init__(self):
            self.attn_dtype = jnp.float32
            self.attn_softmax_dtype = jnp.float32

    def _populate() -> tuple[weakref.ReferenceType[_NonSlotConfig], int]:
        temp_cfg = _NonSlotConfig()
        assert op_runtime._has_cache_slot(temp_cfg) is False
        before_dict = dict(temp_cfg.__dict__)
        op1 = resolve_operation("fused_mlp", temp_cfg)
        op2 = resolve_operation("fused_mlp", temp_cfg)
        assert op1 is op2
        assert temp_cfg.__dict__ == before_dict
        cid = id(temp_cfg)
        assert cid in op_runtime._OP_CACHE
        # Also verify cyclic references between config and resolved op remain collectible.
        temp_cfg._cycle_ref = op1
        return weakref.ref(temp_cfg), cid

    cfg_ref, config_id = _populate()
    gc.collect()
    assert cfg_ref() is None
    assert config_id not in op_runtime._OP_CACHE


def test_operation_metadata_mesh_honors_ambient_and_missing_mesh_without_mutation():
    device = jax.devices()[0]
    custom_mesh = jax.sharding.Mesh(np.array([device]), ("dp",))
    other_mesh = jax.sharding.Mesh(np.array([device]), ("tp",))

    # On EasyDeLBaseConfig with _hidden_mesh=None inside an ambient mesh context,
    # OperationMetadata.mesh must return the captured ambient mesh without mutating config.__dict__.
    cfg = EasyDeLBaseConfig()
    before_dict = dict(cfg.__dict__)
    with custom_mesh:
        meta = resolve_operation_metadata(cfg, require_mesh=False)
        assert meta.mesh is not None
        assert meta.mesh.axis_names == ("dp",)
    assert meta.mesh is not None
    assert meta.mesh.axis_names == ("dp",)
    assert cfg.__dict__ == before_dict
    assert cfg.__dict__.get("_hidden_mesh") is None

    # Once a config mesh is explicitly bound, OperationMetadata.mesh reflects it.
    cfg.set_model_mesh(other_mesh)
    meta_bound = resolve_operation_metadata(cfg, require_mesh=False)
    assert meta_bound.mesh is not None
    assert meta_bound.mesh.axis_names == ("tp",)

    # On a lightweight config object without a .mesh attribute, from_config(..., require_mesh=False)
    # must neither raise AttributeError nor lose an active ambient mesh.
    lightweight_cfg = SimpleNamespace(attn_dtype=jnp.bfloat16, attn_softmax_dtype=jnp.float32)
    meta_meshless = OperationMetadata.from_config(lightweight_cfg, require_mesh=False)
    assert meta_meshless.mesh is None

    with custom_mesh:
        meta_ambient = OperationMetadata.from_config(lightweight_cfg, require_mesh=False)
        assert meta_ambient.mesh is not None
        assert meta_ambient.mesh.axis_names == ("dp",)
    assert meta_ambient.mesh is not None
    assert meta_ambient.mesh.axis_names == ("dp",)


def test_meshless_and_with_mesh_context_switching():
    invalidate_operation_cache(None)

    with pytest.raises(ValueError, match="mesh"):
        OperationMetadata()

    meshless = OperationMetadata(require_mesh=False)
    assert meshless.mesh is None
    assert meshless.runtime_dtype == jnp.float32

    op_no_mesh_1 = resolve_operation("fused_mlp")
    op_no_mesh_2 = resolve_operation("fused_mlp")
    assert op_no_mesh_1 is op_no_mesh_2
    assert op_no_mesh_1.metadata.mesh is None

    device = jax.devices()[0]
    mesh1 = jax.sharding.Mesh(np.array([device]), ("dp",))
    mesh2 = jax.sharding.Mesh(np.array([device]), ("tp",))

    with mesh1:
        op_m1_a = resolve_operation("fused_mlp")
        op_m1_b = resolve_operation("fused_mlp")
        assert op_m1_a is op_m1_b
        assert op_m1_a is not op_no_mesh_1
        assert op_m1_a.metadata.mesh is not None
        assert op_m1_a.metadata.mesh.axis_names == ("dp",)

    with mesh2:
        op_m2 = resolve_operation("fused_mlp")
        assert op_m2 is not op_m1_a
        assert op_m2.metadata.mesh is not None
        assert op_m2.metadata.mesh.axis_names == ("tp",)

    invalidate_operation_cache(None)


def test_operation_cache_mixin_skips_cache_free_ops_and_preserves_recurrent_discovery():
    cfg = EasyDeLBaseConfig()

    class _RecurrentBlock(spx.Module):
        def __init__(self, config: EasyDeLBaseConfig):
            super().__init__()
            # Place cache-free ops BEFORE the true cache-bearing SSM op to verify
            # Phase 2 skips them via `continue` (without triggering `break`).
            self.mlp_op = config.get_operation("fused_mlp")
            self.conv_op = config.get_operation("ragged_causal_conv1d", requires_cache=False)
            self.ssm_op = config.get_operation("ssm2")

    class _RecurrentModel(spx.Module, OperationCacheMixin):
        def __init__(self, config: EasyDeLBaseConfig):
            super().__init__()
            self.config = config
            self.layers = spx.nn.ModuleList([_RecurrentBlock(config) for _ in range(2)])

    recurrent_model = _RecurrentModel(cfg)
    # Both layers share the cached SSM2Op instance; discovery must still find both layers.
    assert recurrent_model.layers[0].ssm_op is recurrent_model.layers[1].ssm_op

    cache_info = recurrent_model.get_operations_cache_info_dynamic()
    assert len(cache_info.layers) == 2
    assert [layer.layer_index for layer in cache_info.layers] == [0, 1]
    assert all(layer.operation_name == "ssm2" for layer in cache_info.layers)
    assert cache_info.is_hybrid_model is False
    assert cache_info.num_attention_layers == 0
    assert cache_info.num_recurrent_layers == 2
    assert recurrent_model.get_required_cache_class() is RecurrentCache

    # Pure attention module carrying FusedMlpOp must NOT register FusedMlpOp or flip hybrid.
    class _AttnBlock(spx.Module):
        def __init__(self, config: EasyDeLBaseConfig):
            super().__init__()
            self.mlp_op = config.get_operation("fused_mlp")
            self.attn_op = config.get_operation("vanilla")

    class _AttnModel(spx.Module, OperationCacheMixin):
        def __init__(self, config: EasyDeLBaseConfig):
            super().__init__()
            self.config = config
            self.layers = spx.nn.ModuleList([_AttnBlock(config) for _ in range(2)])

    attn_model = _AttnModel(cfg)
    attn_info = attn_model.get_operations_cache_info_dynamic()
    assert len(attn_info.layers) == 2
    assert all(layer.operation_name == "vanilla" for layer in attn_info.layers)
    assert attn_info.is_hybrid_model is False
    assert attn_info.num_attention_layers == 2
    assert attn_info.num_recurrent_layers == 0

    # LayerOperationInfo properties must respect requires_cache=False even with CacheType.any().
    cacheless_any_reqs = OperationRequirements.create(
        name="fused_mlp",
        supported_cache=CacheType.any(),
        requires_cache=False,
    )
    cacheless_layer = LayerOperationInfo(
        layer_index=0,
        slot=None,
        layer_type="full_attention",
        operation_name="fused_mlp",
        requirements=cacheless_any_reqs,
        supported_cache_types=cacheless_any_reqs.cache.supported,
    )
    assert cacheless_layer.is_attention_layer is False
    assert cacheless_layer.is_recurrent_layer is False

    cacheless_rec_reqs = OperationRequirements.create(
        name="ragged_causal_conv1d",
        supported_cache=CacheType.RECURRENT | CacheType.HYBRID,
        requires_cache=False,
    )
    cacheless_rec_layer = LayerOperationInfo(
        layer_index=0,
        slot=None,
        layer_type="linear_attention",
        operation_name="ragged_causal_conv1d",
        requirements=cacheless_rec_reqs,
        supported_cache_types=cacheless_rec_reqs.cache.supported,
    )
    assert cacheless_rec_layer.is_attention_layer is False
    assert cacheless_rec_layer.is_recurrent_layer is False


def test_base_module_get_operation_and_active_operation_config_contextvar():
    mlp_cfg = FusedMlpConfig(platform="xla", backend="any", tile_i=512)
    cfg = EasyDeLBaseConfig(
        attn_dtype=jnp.float32,
        attn_softmax_dtype=jnp.float32,
        operation_configs={"fused_mlp": mlp_cfg},
    )

    class _ConfiglessChild(spx.Module):
        def __init__(self):
            super().__init__()
            self.init_op = resolve_operation("fused_mlp")

        def forward(self, *, fail: bool = False):
            op = resolve_operation("fused_mlp")
            if fail:
                raise RuntimeError("boom")
            return op

    class _ParentModule(EasyDeLBaseModule):
        _model_type = "test_parent"
        _model_task = "base-module"

        def __init__(self, config: EasyDeLBaseConfig, dtype=jnp.bfloat16):
            super().__init__(
                config=config,
                dtype=dtype,
                param_dtype=dtype,
                precision=jax.lax.Precision.DEFAULT,
                rngs=SimpleNamespace(),
            )
            self.child = _ConfiglessChild()

        def forward(self, *, fail: bool = False):
            return self.child(fail=fail)

    assert op_runtime._ACTIVE_OP_CONFIG.get() is None
    module = _ParentModule(cfg, dtype=jnp.bfloat16)
    assert op_runtime._ACTIVE_OP_CONFIG.get() is None

    # Child created inside __init__ resolved against parent's config via active_operation_config.
    assert module.child.init_op.metadata.base_config is cfg
    assert module.child.init_op.metadata.get_operation_config("fused_mlp") is mlp_cfg

    # Child invoked inside __call__ resolves against parent's config and hits the cache.
    forward_op = module()
    assert forward_op is module.child.init_op
    assert op_runtime._ACTIVE_OP_CONFIG.get() is None

    # ContextVar resets cleanly even if forward raises.
    with pytest.raises(RuntimeError, match="boom"):
        module(fail=True)
    assert op_runtime._ACTIVE_OP_CONFIG.get() is None

    # EasyDeLBaseModule.get_operation defaults runtime_dtype to self.dtype (bfloat16 != config.attn_dtype float32).
    mod_op = module.get_operation("fused_mlp")
    assert mod_op.metadata.runtime_dtype == jnp.bfloat16
    assert mod_op is module.get_operation("fused_mlp")
    mod_op_fp32 = module.get_operation("fused_mlp", runtime_dtype=jnp.float32)
    assert mod_op_fp32 is forward_op

    # Explicit nested active_operation_config restores prior binding on exit.
    other_cfg = EasyDeLBaseConfig(attn_dtype=jnp.float16)
    with active_operation_config(cfg):
        assert resolve_operation("fused_mlp").metadata.base_config is cfg
        with active_operation_config(other_cfg):
            assert resolve_operation("fused_mlp").metadata.base_config is other_cfg
        assert resolve_operation("fused_mlp").metadata.base_config is cfg
    assert op_runtime._ACTIVE_OP_CONFIG.get() is None


def test_get_operation_config_alias_resolution():
    gdr_cfg = GatedDeltaRuleConfig(platform="xla", backend="any", chunk_size=64)
    cfg_short = EasyDeLBaseConfig(operation_configs={"gdr": gdr_cfg})
    meta_short = OperationMetadata.from_config(cfg_short)
    assert meta_short.get_operation_config("gated_delta_rule") is gdr_cfg
    assert meta_short.get_operation_config("gdr") is gdr_cfg
    assert meta_short.get_operation_config(("gated_delta_rule", "gdr")) is gdr_cfg

    cfg_long = EasyDeLBaseConfig(operation_configs={"gated_delta_rule": gdr_cfg})
    meta_long = OperationMetadata.from_config(cfg_long)
    assert meta_long.get_operation_config("gdr") is gdr_cfg
    assert meta_long.get_operation_config("gated_delta_rule") is gdr_cfg

    ssm_cfg = BaseOperationConfig(platform="xla")
    cfg_ssm = EasyDeLBaseConfig(operation_configs={"mamba": ssm_cfg})
    meta_ssm = OperationMetadata.from_config(cfg_ssm)
    assert meta_ssm.get_operation_config("ssm1") is ssm_cfg
    assert meta_ssm.get_operation_config("mamba1") is ssm_cfg
    assert meta_ssm.get_operation_config("nonexistent_op") is None


def test_resolve_ejkernel_platform_precedence_and_force_native_runtime(monkeypatch):
    monkeypatch.delenv("FORCE_NATIVE_RUNTIME", raising=False)
    meta = OperationMetadata(runtime_dtype=jnp.float32, platform="pallas", require_mesh=False)
    op = OperationRegistry.create("fused_mlp", meta)

    cfg_triton = BaseOperationConfig(platform="triton")
    cfg_none = BaseOperationConfig(platform=None)

    assert op.resolve_ejkernel_platform(cfg=cfg_triton, explicit_platform="cute") == "cute"
    assert op.resolve_ejkernel_platform(cfg=cfg_triton) == "triton"
    assert op.resolve_ejkernel_platform(cfg={"platform": "cuda"}) == "cuda"
    assert op.resolve_ejkernel_platform(cfg=cfg_none) == "pallas"
    assert op.resolve_ejkernel_platform() == "pallas"

    meta_none = OperationMetadata(runtime_dtype=jnp.float32, platform=None, require_mesh=False)
    op_none = OperationRegistry.create("fused_mlp", meta_none)
    assert op_none.resolve_ejkernel_platform() is None

    monkeypatch.setenv("FORCE_NATIVE_RUNTIME", "1")
    assert op.resolve_ejkernel_platform(cfg=cfg_triton, explicit_platform="pallas") == "xla"
    assert op_none.resolve_ejkernel_platform() == "xla"


def test_add_basic_configurations_preserves_operation_configs_and_elarge_accepts_any_op():
    mlp_cfg = FusedMlpConfig(platform="xla", backend="any", tile_i=512)
    gdr_cfg = GatedDeltaRuleConfig(platform="xla", backend="any", chunk_size=32)

    cfg = EasyDeLBaseConfig(operation_configs={"fused_mlp": mlp_cfg})
    cfg.add_basic_configurations()
    assert cfg.operation_configs == {"fused_mlp": mlp_cfg}

    cfg2 = EasyDeLBaseConfig()
    cfg2.add_basic_configurations(operation_configs={"gdr": gdr_cfg})
    assert cfg2.operation_configs == {"gdr": gdr_cfg}

    elm = eLargeModel({"model": {"name_or_path": "dummy"}, "base_config": {"operation_configs": None}})
    elm.set_operation_configs({"fused_mlp": mlp_cfg, "gdr": gdr_cfg}, ssm2=BaseOperationConfig(platform="xla"))
    saved = elm.config["base_config"]["operation_configs"]
    assert saved["fused_mlp"] is mlp_cfg
    assert saved["gdr"] is gdr_cfg
    assert saved["ssm2"].platform == "xla"
