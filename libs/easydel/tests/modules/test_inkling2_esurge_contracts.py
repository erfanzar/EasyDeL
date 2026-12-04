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

"""Pure-Python eSurge & HybridCache contract tests for Inkling 2 / Inkling 2 Loop.

These tests execute zero JAX array computation and validate static configuration,
operation-cache auto-discovery, MPMD slot placement, serving vocab/logits contracts,
``_esurge_target_attention`` rewriting, and VLM ``image_embeds`` / expander contracts.
Accelerator numerical parity tests live in ``spmd/test_inkling2_esurge_parity.py``.
"""

from __future__ import annotations

import inspect
import types

import numpy as np
import pytest
import spectrax as spx
from easydel.caching import ParallelHybridCacheView, RaggedPagesCacheView, RecurrentCacheView, TransformerCacheView
from easydel.inference.esurge.core.interface import (
    FullAttentionSpec,
    SlidingWindowSpec,
    create_kv_cache_specs_from_config,
)
from easydel.inference.esurge.engine.core_driver import runner_has_recurrent_state
from easydel.inference.esurge.runners.executors.model_executor import resolve_serving_vocab_size
from easydel.inference.esurge.runners.vlm_prefill import _declares_parameter
from easydel.infra.mixins.generation import EasyGenerationMixin
from easydel.infra.mixins.operation_cache import OperationCacheMixin
from easydel.layers.linear_attention import DynamicResidualShortConvolution, ResidualShortConvolution
from easydel.modules.inkling2 import (
    Inkling2Config,
    Inkling2ForCausalLM,
    Inkling2ForConditionalGeneration,
    Inkling2LoopConfig,
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopModel,
    Inkling2LoopTextConfig,
    Inkling2LoopTextModel,
    Inkling2Model,
    Inkling2TextConfig,
    Inkling2TextModel,
    Inkling2VisionConfig,
)
from easydel.modules.inkling2.modeling_inkling2 import (
    Inkling2ImageExpander,
    _resolve_inkling2_attn_impl,
)
from easydel.operations import OperationMetadata, OperationRegistry
from easydel.operations._base_operation import BaseOperation
from easydel.operations.requirements import CacheType, ExecutionMode, MetadataField, RequirementsBuilder

pytestmark = pytest.mark.cpu_ok


class _StubAttentionOp(BaseOperation):
    """Lightweight BaseOperation stub advertising either dense or paged relative-bias attention."""

    def __init__(self, impl_name: str, cache_view_cls: type):
        self._impl_name = impl_name
        self._cache_view_cls = cache_view_cls

    def get_impl_name(self) -> str:
        return self._impl_name

    def get_impl_metadata(self):
        return None

    def get_requirements(self, mode: ExecutionMode = ExecutionMode.MIXED):
        del mode
        cache_type = (
            CacheType.RAGGED_PAGES | CacheType.HYBRID
            if self._cache_view_cls is RaggedPagesCacheView
            else CacheType.TRANSFORMER | CacheType.HYBRID
        )
        return (
            RequirementsBuilder(self._impl_name)
            .require_metadata(MetadataField.basic())
            .support_cache(cache_type)
            .use_cache_view(self._cache_view_cls)
            .build()
        )

    def forward_native(self, *args, **kwargs):
        raise NotImplementedError


class _StubConvOp(BaseOperation):
    """Lightweight BaseOperation stub matching RaggedCausalConv1D's RecurrentCacheView contract."""

    def get_impl_name(self) -> str:
        return "ragged_causal_conv1d"

    def get_impl_metadata(self):
        return None

    def get_requirements(self, mode: ExecutionMode = ExecutionMode.MIXED):
        del mode
        return (
            RequirementsBuilder("ragged_causal_conv1d")
            .require_metadata(MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.STATE_INDICES)
            .support_cache(CacheType.RECURRENT | CacheType.HYBRID)
            .use_cache_view(RecurrentCacheView)
            .build()
        )

    def forward_native(self, *args, **kwargs):
        raise NotImplementedError


class _StubShortConvModule(spx.Module):
    def __init__(self, conv_op_factory):
        self.ragged_conv_op = conv_op_factory()


class _StubAttnModule(spx.Module):
    def __init__(self, attn_op_factory, conv_op_factory):
        self.attention_op = attn_op_factory()
        self.k_proj = _StubShortConvModule(conv_op_factory)
        self.v_proj = _StubShortConvModule(conv_op_factory)


class _StubDecoderLayer(spx.Module):
    def __init__(self, attn_op_factory, conv_op_factory):
        self.self_attn = _StubAttnModule(attn_op_factory, conv_op_factory)
        self.post_attention_convolution = _StubShortConvModule(conv_op_factory)
        self.post_mlp_convolution = _StubShortConvModule(conv_op_factory)


class _StubBackbone(spx.Module):
    def __init__(self, num_layers: int, attn_op_factory, conv_op_factory):
        self.layers = spx.nn.ModuleList([_StubDecoderLayer(attn_op_factory, conv_op_factory) for _ in range(num_layers)])


class _StubInkling2Model(spx.Module, OperationCacheMixin, EasyGenerationMixin):
    """Zero-allocation model shell mirroring Inkling2ForCausalLM / Inkling2LoopForCausalLM."""

    def __init__(self, config: Inkling2TextConfig | Inkling2Config, attn_op_factory, conv_op_factory):
        self.config = config
        text_cfg = config.get_text_config()
        self.model = _StubBackbone(text_cfg.num_hidden_layers, attn_op_factory, conv_op_factory)


class TestInkling2ConfigAndScheduleContracts:
    """Verify Inkling 2 / Loop / Vision config contracts for eSurge and HybridCache."""

    def test_text_config_recurrent_dtype_and_conv_slices(self):
        cfg = Inkling2TextConfig(
            hidden_size=256,
            num_hidden_layers=4,
            n_layers_per_attn_res_block=2,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=32,
            swa_num_attention_heads=8,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            conv_kernel_size=4,
        )
        assert cfg.recurrent_cache_dtype == "float32"
        assert cfg.is_looped is False
        assert cfg.num_cache_layers == 4
        assert cfg.layer_types == ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"]

        # Sliding slot (0, 2): kv_dim = 2 * 16 = 32
        assert cfg.layer_conv_dims(0) == (32, 32, 256, 256)
        assert cfg.layer_conv_slices(0) == ((0, 32), (32, 64), (64, 320), (320, 576))
        # Full slot (1, 3): kv_dim = 4 * 32 = 128
        assert cfg.layer_conv_dims(1) == (128, 128, 256, 256)
        assert cfg.layer_conv_slices(1) == ((0, 128), (128, 256), (256, 512), (512, 768))

    def test_loop_config_48_slot_schedule_and_single_pass_edge_case(self):
        cfg = Inkling2LoopTextConfig()
        assert cfg.recurrent_cache_dtype == "float32"
        assert cfg.is_looped is True
        assert cfg.num_hidden_layers == 24
        assert cfg.num_cache_layers == 48
        assert cfg.total_num_hidden_layers == 48

        schedule = cfg.loop_layer_schedule
        assert len(schedule) == 48
        assert schedule[:24] == tuple((i, 0) for i in range(24))
        assert schedule[24:36] == tuple((i, 1) for i in range(6, 18))
        assert schedule[36:48] == tuple((i, 2) for i in range(6, 18))
        assert [cfg.layer_types[phys] for phys, _ in schedule] == cfg.effective_layer_types

        # Verify heterogeneous conv dims follow effective_layer_types across all 48 slots.
        het = Inkling2LoopTextConfig(
            hidden_size=128,
            num_hidden_layers=6,
            n_layers_per_attn_res_block=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=3,
            num_key_value_heads=4,
            head_dim=16,
            swa_num_key_value_heads=2,
            swa_head_dim=8,
        )
        assert het.num_cache_layers == 10
        for slot_idx, (phys_idx, _pass_idx) in enumerate(het.loop_layer_schedule):
            assert het.layer_conv_dims(slot_idx) == het.layer_conv_dims(phys_idx)
            assert het.layer_conv_slices(slot_idx) == het.layer_conv_slices(phys_idx)

        single_pass = Inkling2LoopTextConfig(loop_num_passes=1)
        assert single_pass.is_looped is False
        assert single_pass.num_cache_layers == 24
        assert single_pass.loop_layer_schedule == tuple((i, 0) for i in range(24))

    def test_vision_config_in_channels_alias(self):
        vcfg = Inkling2VisionConfig()
        assert vcfg.in_channels == 3
        assert vcfg.in_channels == vcfg.num_channels

        vcfg_rgba = Inkling2VisionConfig(in_channels=4)
        assert vcfg_rgba.num_channels == 4
        assert vcfg_rgba.in_channels == 4


class TestInkling2LoopMPMDStageAssignment:
    """Verify MPMD physical stage placement for all 48 logical slots across all 4 loop model classes."""

    @pytest.mark.parametrize(
        "model_cls,cfg_factory",
        [
            (Inkling2LoopTextModel, Inkling2LoopTextConfig),
            (Inkling2LoopForCausalLM, Inkling2LoopTextConfig),
            (Inkling2LoopModel, Inkling2LoopConfig),
            (Inkling2LoopForConditionalGeneration, Inkling2LoopConfig),
        ],
    )
    def test_all_48_slots_place_extra_passes_on_loop_stage(self, model_cls, cfg_factory, monkeypatch):
        cfg = cfg_factory()
        # 24 physical layers: pre=[0..5] (6 units), loop=[6..17] (1 unit at 6), post=[18..23] (6 units) => 13 units.
        # With pp=3: units 0..4 -> rank 0, 5..8 -> rank 1 (contains loop unit 6!), 9..12 -> rank 2.
        fake_mesh = types.SimpleNamespace(shape={"pp": 3})
        monkeypatch.setattr(type(cfg), "mesh", property(lambda _self: fake_mesh))

        stub = object.__new__(model_cls)
        object.__setattr__(stub, "config", cfg)

        loop_stage, pp_count = stub._layer_physical_stage_assignment(6, 48)
        assert pp_count == 3
        post_stage, _ = stub._layer_physical_stage_assignment(23, 48)
        assert loop_stage != post_stage

        # Every physical loop layer 6..17 and every extra-pass virtual slot 24..47 must share loop_stage.
        for slot in (*range(6, 18), *range(24, 48)):
            rank, pp = stub._layer_physical_stage_assignment(slot, 48)
            assert pp == 3
            assert rank == loop_stage, (
                f"{model_cls.__name__} placed virtual slot {slot} on rank {rank}, expected {loop_stage}"
            )

        # Pass-0 physical slots must match their own physical layer assignment.
        for phys in range(24):
            assert stub._layer_physical_stage_assignment(phys, 48) == stub._layer_physical_stage_assignment(phys, 24)


class TestInkling2HybridCacheAndOperationDiscovery:
    """Verify native HybridCache/ParallelHybridCacheView discovery, _esurge_target_attention, and eSurge specs."""

    def test_no_custom_init_cache_override_on_inkling2_models(self):
        for cls in (
            Inkling2TextModel,
            Inkling2LoopTextModel,
            Inkling2ForCausalLM,
            Inkling2LoopForCausalLM,
            Inkling2Model,
            Inkling2LoopModel,
            Inkling2ForConditionalGeneration,
            Inkling2LoopForConditionalGeneration,
        ):
            assert "init_cache" not in cls.__dict__, f"{cls.__name__} must inherit EasyGenerationMixin.init_cache"
        assert "init_cache" not in Inkling2ForCausalLM.__mro__[1].__dict__

    def test_attention_impl_selection_never_vanilla(self):
        for mech in (None, "auto", "vanilla", "flash_attn2", "sdpa", "relative_bias_attention"):
            cfg = Inkling2TextConfig(attn_mechanism=mech) if mech is not None else Inkling2TextConfig()
            assert _resolve_inkling2_attn_impl(cfg) == "relative_bias_attention"
        cfg_paged = Inkling2TextConfig(attn_mechanism="relative_bias_ragged_page_attention")
        assert _resolve_inkling2_attn_impl(cfg_paged) == "relative_bias_ragged_page_attention"

    def test_short_conv_declares_slots_contract(self):
        assert ResidualShortConvolution.esurge_recurrent_slot_contract == "slots"
        assert DynamicResidualShortConvolution.esurge_recurrent_slot_contract == "slots"

    @pytest.mark.parametrize("use_loop", [False, True])
    @pytest.mark.parametrize(
        "attn_impl,attn_view_cls",
        [
            ("relative_bias_attention", TransformerCacheView),
            ("relative_bias_ragged_page_attention", RaggedPagesCacheView),
        ],
    )
    def test_operation_cache_auto_discovery_yields_parallel_hybrid_views(self, use_loop, attn_impl, attn_view_cls):
        cfg = (
            Inkling2LoopTextConfig(
                hidden_size=64,
                num_hidden_layers=6,
                n_layers_per_attn_res_block=2,
                loop_layer_index_start=2,
                loop_layer_index_end=4,
                loop_num_passes=3,
                num_key_value_heads=4,
                head_dim=16,
                swa_num_key_value_heads=2,
                swa_head_dim=8,
                attn_mechanism=attn_impl,
            )
            if use_loop
            else Inkling2TextConfig(
                hidden_size=64,
                num_hidden_layers=4,
                n_layers_per_attn_res_block=2,
                num_key_value_heads=4,
                head_dim=16,
                swa_num_key_value_heads=2,
                swa_head_dim=8,
                attn_mechanism=attn_impl,
            )
        )
        stub = _StubInkling2Model(
            cfg,
            lambda: _StubAttentionOp(attn_impl, attn_view_cls),
            lambda: _StubConvOp(),
        )

        view_map = stub.get_operations_cache_view()
        expected_slots = cfg.num_cache_layers
        assert set(view_map.keys()) == set(range(expected_slots))
        assert all(view_cls is ParallelHybridCacheView for view_cls in view_map.values())
        assert stub.get_inference_cache_type() == "hybrid"

        # Per-layer create_recurrent_cache_config matches conv_dims / conv_slices with recurrent_state_shape=None.
        for slot in range(expected_slots):
            r_cfg = stub.create_recurrent_cache_config(batch_size=4, layer_idx=slot)
            assert r_cfg.num_hidden_layers == expected_slots
            assert r_cfg.recurrent_state_shape is None
            assert r_cfg.conv_shard_head_axis is False
            assert r_cfg.conv_dim == sum(cfg.layer_conv_dims(slot))
            assert r_cfg.conv_slices == cfg.layer_conv_slices(slot)
            assert r_cfg.conv_kernel_size == cfg.conv_kernel_size

    @pytest.mark.parametrize(
        "attn_impl,expected_attn_view",
        [
            ("relative_bias_attention", TransformerCacheView),
            ("relative_bias_ragged_page_attention", RaggedPagesCacheView),
        ],
    )
    def test_real_registry_relative_bias_attention_discovery(self, attn_impl, expected_attn_view):
        """Real registered ``relative_bias*_attention`` + ``ragged_causal_conv1d`` auto-discover ParallelHybridCacheView."""
        cfg = Inkling2LoopTextConfig(
            num_hidden_layers=6,
            n_layers_per_attn_res_block=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=3,
            attn_mechanism=attn_impl,
        )
        meta = OperationMetadata.from_config(cfg)
        attn_op = OperationRegistry.create(attn_impl, meta)
        assert attn_op.get_requirements().cache.cache_view_class is expected_attn_view

        conv_op = OperationRegistry.create("ragged_causal_conv1d", meta)
        assert conv_op.get_requirements().cache.cache_view_class is RecurrentCacheView

        stub = _StubInkling2Model(
            cfg,
            lambda: OperationRegistry.create(attn_impl, meta),
            lambda: OperationRegistry.create("ragged_causal_conv1d", meta),
        )
        view_map = stub.get_operations_cache_view()
        assert view_map == dict.fromkeys(range(cfg.num_cache_layers), ParallelHybridCacheView)
        assert stub.get_inference_cache_type() == "hybrid"

    def test_esurge_target_attention_rewrite(self):
        cfg = Inkling2TextConfig(num_hidden_layers=2, n_layers_per_attn_res_block=2, attn_mechanism="auto")
        stub = _StubInkling2Model(
            cfg,
            lambda: _StubAttentionOp("relative_bias_attention", TransformerCacheView),
            lambda: _StubConvOp(),
        )
        compatible, updates = stub._esurge_target_attention()
        assert compatible is False
        assert updates["attn_mechanism"] == "relative_bias_ragged_page_attention"
        assert updates["decode_attn_mechanism"] == "relative_bias_ragged_page_attention"
        assert updates["recursive_update"] is True

        cfg_ready = Inkling2TextConfig(
            num_hidden_layers=2,
            n_layers_per_attn_res_block=2,
            attn_mechanism="relative_bias_ragged_page_attention",
        )
        stub_ready = _StubInkling2Model(
            cfg_ready,
            lambda: _StubAttentionOp("relative_bias_ragged_page_attention", RaggedPagesCacheView),
            lambda: _StubConvOp(),
        )
        compatible_ready, updates_ready = stub_ready._esurge_target_attention()
        assert compatible_ready is True
        assert updates_ready["attn_mechanism"] == "relative_bias_ragged_page_attention"

    def test_esurge_kv_cache_specs_and_recurrent_detection_for_flat_and_loop(self):
        cfg = Inkling2LoopTextConfig(
            num_hidden_layers=6,
            n_layers_per_attn_res_block=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=3,
            num_key_value_heads=4,
            head_dim=128,
            swa_num_key_value_heads=2,
            swa_head_dim=64,
            sliding_window_size=512,
        )
        groups = create_kv_cache_specs_from_config(
            cfg,
            page_size=16,
            num_kv_heads=cfg.num_key_value_heads,
            head_size=cfg.head_dim,
            dtype="bfloat16",
        )
        assert len(groups) == 2
        by_layer = {name: grp.kv_cache_spec for grp in groups for name in grp.layer_names}
        assert len(by_layer) == 10
        for slot, lt in enumerate(cfg.effective_layer_types):
            spec = by_layer[f"layer.{slot}"]
            if lt == "hybrid_sliding":
                assert isinstance(spec, SlidingWindowSpec)
                assert spec.sliding_window == 512
                assert spec.num_kv_heads == 2
                assert spec.head_size == 64
            else:
                assert isinstance(spec, FullAttentionSpec)
                assert spec.num_kv_heads == 4
                assert spec.head_size == 128

        # All-sliding config must still be detected as carrying recurrent conv state.
        all_sliding = Inkling2TextConfig(
            num_hidden_layers=2,
            layer_types=["hybrid_sliding", "hybrid_sliding"],
        )
        fake_runner = types.SimpleNamespace(
            model=types.SimpleNamespace(config=all_sliding),
            num_recurrent_layers=0,
        )
        assert runner_has_recurrent_state(fake_runner) is True


class TestInkling2ServingVocabLogitsAndVLMContracts:
    """Verify unpadded_vocab_size, fp32 logit postprocess, causal forward kwargs, and VLM expander."""

    def test_serving_vocab_size_prefers_unpadded_vocab_size(self):
        for cfg in (
            Inkling2TextConfig(),
            Inkling2LoopTextConfig(),
            Inkling2Config(),
            Inkling2LoopConfig(),
        ):
            assert resolve_serving_vocab_size(cfg) == 200_058

        custom = Inkling2TextConfig(vocab_size=128, unpadded_vocab_size=100)
        assert resolve_serving_vocab_size(custom) == 100

    def test_lm_logit_postprocess_exists_on_all_heads(self):
        for head_cls in (
            Inkling2ForCausalLM,
            Inkling2LoopForCausalLM,
            Inkling2ForConditionalGeneration,
            Inkling2LoopForConditionalGeneration,
        ):
            stub = object.__new__(head_cls)
            object.__setattr__(stub, "_final_logit_softcapping", 30.0)
            postprocess = stub.get_lm_logit_postprocess()
            assert callable(postprocess)
            sig = inspect.signature(head_cls.forward)
            for required_kw in ("past_key_values", "cache_metadata", "position_ids", "apply_lm_head"):
                assert required_kw in sig.parameters, f"{head_cls.__name__}.forward missing {required_kw}"

    def test_vlm_declares_image_embeds_and_expander_builder(self):
        assert _declares_parameter(Inkling2Model.compute_embedding, "image_embeds")
        assert _declares_parameter(Inkling2ForConditionalGeneration.compute_embedding, "image_embeds")
        assert _declares_parameter(Inkling2ForConditionalGeneration.compute_embedding_with_info, "image_embeds")
        assert _declares_parameter(Inkling2Model.forward, "image_embeds")
        assert _declares_parameter(Inkling2ForConditionalGeneration.forward, "image_embeds")
        assert _declares_parameter(Inkling2Model.prepare_inputs_for_generation, "image_embeds")

        # update_inputs_for_generation drops both image_features and image_embeds.
        vlm_stub = object.__new__(Inkling2Model)
        object.__setattr__(
            vlm_stub,
            "language_model",
            types.SimpleNamespace(update_inputs_for_generation=lambda _out, kw: dict(kw)),
        )
        updated = vlm_stub.update_inputs_for_generation(
            None,
            {
                "pixel_values": object(),
                "image_grid_thw": object(),
                "image_features": object(),
                "image_embeds": object(),
                "image_features_valid_length": 4,
                "attention_mask": "keep",
            },
        )
        assert list(updated.keys()) == ["attention_mask"]

        # Both flat and looped VLMs build a working Inkling2ImageExpander.
        for vlm_cls, cfg_cls in (
            (Inkling2ForConditionalGeneration, Inkling2Config),
            (Inkling2LoopForConditionalGeneration, Inkling2LoopConfig),
        ):
            vlm_cfg = cfg_cls(
                vision_config=Inkling2VisionConfig(
                    patch_size=4,
                    spatial_merge_size=2,
                    num_channels=3,
                    text_hidden_size=4608 if cfg_cls is Inkling2Config else 2304,
                ),
                image_token_id=77,
            )
            stub = object.__new__(vlm_cls)
            object.__setattr__(stub, "config", vlm_cfg)
            expander = stub.esurge_image_expander_builder()
            assert isinstance(expander, Inkling2ImageExpander)

            # Cell = patch_size * spatial_merge_size = 8.
            img0 = np.full((8, 16, 3), 255, dtype=np.uint8)  # 1x2 = 2 merged tokens
            img1 = np.zeros((10, 6, 3), dtype=np.uint8)  # ceil(10/8)xceil(6/8) = 2x1 = 2 merged tokens
            expanded = expander.expand([1, 77, 5, 77, 9], [img0, img1])

            assert expanded.token_ids == [1, 77, 77, 5, 77, 77, 9]
            assert expanded.spans == [(1, 3), (4, 6)]
            assert expanded.token_types.shape == (7,)
            assert np.all(expanded.token_types == -1)
            assert len(expanded.features) == 2

            f0, f1 = expanded.features
            assert f0.pixel_values.shape == (2, 8, 8, 3)
            np.testing.assert_array_equal(f0.grid_thw, np.asarray([[1, 1, 2]], dtype=np.int32))
            assert (f0.placeholder_range.offset, f0.placeholder_range.length) == (1, 2)
            np.testing.assert_allclose(f0.pixel_values, 1.0, atol=1e-6)

            assert f1.pixel_values.shape == (2, 8, 8, 3)
            np.testing.assert_array_equal(f1.grid_thw, np.asarray([[1, 2, 1]], dtype=np.int32))
            assert (f1.placeholder_range.offset, f1.placeholder_range.length) == (4, 2)

            with pytest.raises(ValueError, match="image tokens"):
                expander.expand([1, 77, 9], [img0, img1])
            with pytest.raises(ValueError, match="image array"):
                expander.expand([1, 77, 9], [np.zeros((8, 8), dtype=np.uint8)])
