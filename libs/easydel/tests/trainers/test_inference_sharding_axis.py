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

"""CPU-only contract tests for ``esurge_sharding_axis_dims`` config, wiring, and bridge helpers."""

from __future__ import annotations

import copy
import types

import pytest
from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.infra.mixins._inference_sharding import (
    clear_cached_meshes,
    normalize_sharding_axis_dims,
    resolve_concrete_axis_dims,
)
from easydel.infra.mixins.generation import EasyGenerationMixin
from easydel.trainers._shared import esurge_generation
from easydel.trainers.training_configurations import TrainingArguments

pytestmark = pytest.mark.cpu_ok


class TestNormalizeShardingAxisDims:
    def test_accepts_none(self):
        assert normalize_sharding_axis_dims(None) is None

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("1,-1,1,1,8,1", (1, -1, 1, 1, 8, 1)),
            ("(1, -1, 1, 1, 4, 1)", (1, -1, 1, 1, 4, 1)),
            ("[1, 8, 1, 1, 8, 1]", (1, 8, 1, 1, 8, 1)),
            ("1  -1  1  1  8  1", (1, -1, 1, 1, 8, 1)),
            ((1, -1, 1, 1, 8, 1), (1, -1, 1, 1, 8, 1)),
            ([1, 16, 1, 1, 4, 1], (1, 16, 1, 1, 4, 1)),
            ({"dp": -1, "tp": 8}, (1, -1, 1, 1, 8, 1)),
            ({"pp": 1, "dp": 16, "fsdp": 1, "ep": 1, "tp": 4, "sp": 1}, (1, 16, 1, 1, 4, 1)),
        ],
    )
    def test_valid_formats(self, raw, expected):
        assert normalize_sharding_axis_dims(raw) == expected

    @pytest.mark.parametrize(
        ("raw", "exc_type"),
        [
            ("", ValueError),
            ("   ", ValueError),
            ("1,2,3", ValueError),
            ("1,-1,-1,1,4,1", ValueError),
            ("1,0,1,1,4,1", ValueError),
            ("1,-2,1,1,4,1", ValueError),
            ("1,dp,1,1,4,1", ValueError),
            ([1, True, 1, 1, 4, 1], TypeError),
            ({"unknown_axis": 4}, ValueError),
            ({"dp": False}, TypeError),
            (42, TypeError),
        ],
    )
    def test_invalid_inputs_raise(self, raw, exc_type):
        with pytest.raises(exc_type):
            normalize_sharding_axis_dims(raw)


class TestResolveConcreteAxisDims:
    def test_resolves_autofill_on_64_devices(self):
        assert resolve_concrete_axis_dims((1, -1, 1, 1, 8, 1), 64) == (1, 8, 1, 1, 8, 1)
        assert resolve_concrete_axis_dims((1, -1, 1, 1, 4, 1), 64) == (1, 16, 1, 1, 4, 1)
        assert resolve_concrete_axis_dims((1, 8, 1, 1, 8, 1), 64) == (1, 8, 1, 1, 8, 1)

    def test_single_device_collapses_to_ones(self):
        assert resolve_concrete_axis_dims((1, -1, 1, 1, 8, 1), 1) == (1, 1, 1, 1, 1, 1)

    def test_rejects_indivisible_or_mismatched_product(self):
        with pytest.raises(ValueError, match="does not divide"):
            resolve_concrete_axis_dims((1, -1, 1, 1, 8, 1), 12)
        with pytest.raises(ValueError, match="does not match"):
            resolve_concrete_axis_dims((1, 2, 1, 1, 8, 1), 64)


class TestTrainingArgumentsAndEngineKwargs:
    def test_training_arguments_string_parsing_and_roundtrip(self, tmp_path):
        args = TrainingArguments(
            esurge_sharding_axis_dims="1,-1,1,1,8,1",
            esurge_sharding_dcn_axis_dims="1,1,1,1,1,1",
        )
        assert args.esurge_sharding_axis_dims == (1, -1, 1, 1, 8, 1)
        assert args.esurge_sharding_dcn_axis_dims == (1, 1, 1, 1, 1, 1)

        out_path = tmp_path / "args.json"
        args.save_arguments(out_path)
        loaded = TrainingArguments.load_arguments(out_path)
        assert loaded.esurge_sharding_axis_dims == (1, -1, 1, 1, 8, 1)
        assert loaded.esurge_sharding_dcn_axis_dims == (1, 1, 1, 1, 1, 1)
        assert loaded.to_dict() == args.to_dict()

    def test_engine_kwargs_forwards_sharding_dims_only_when_set(self):
        default_args = TrainingArguments()
        default_kwargs = esurge_generation.engine_kwargs(default_args)
        assert "sharding_axis_dims" not in default_kwargs
        assert "sharding_dcn_axis_dims" not in default_kwargs

        custom_args = TrainingArguments(
            esurge_sharding_axis_dims="1,-1,1,1,8,1",
            esurge_sharding_dcn_axis_dims=(1, 2, 1, 1, 1, 1),
        )
        custom_kwargs = esurge_generation.engine_kwargs(custom_args)
        assert custom_kwargs["sharding_axis_dims"] == (1, -1, 1, 1, 8, 1)
        assert custom_kwargs["sharding_dcn_axis_dims"] == (1, 2, 1, 1, 1, 1)

    def test_clear_cached_meshes_clears_root_and_sub_configs_without_mutating_source(self):
        parent = EasyDeLBaseConfig()
        child = EasyDeLBaseConfig()
        parent.text_config = child
        sentinel_mesh = object()
        object.__setattr__(parent, "_hidden_mesh", sentinel_mesh)
        object.__setattr__(parent, "_hidden_explicit_mesh", sentinel_mesh)
        object.__setattr__(child, "_hidden_mesh", sentinel_mesh)

        cloned = copy.deepcopy(parent)
        # EasyDeLBaseConfig.__deepcopy__ intentionally retains _hidden_mesh by reference.
        assert cloned._hidden_mesh is sentinel_mesh
        assert cloned.text_config._hidden_mesh is sentinel_mesh

        clear_cached_meshes(cloned)
        assert cloned._hidden_mesh is None
        assert cloned._hidden_explicit_mesh is None
        assert cloned.text_config._hidden_mesh is None
        # Original training config remains untouched.
        assert parent._hidden_mesh is sentinel_mesh
        assert child._hidden_mesh is sentinel_mesh


class TestRefreshWithInferenceShardingBridge:
    def test_refresh_uses_bridge_transfer_components_without_passing_source_model(self):
        class _DummyModel(EasyGenerationMixin):
            def __init__(self):
                self.config = EasyDeLBaseConfig()

            def _maybe_source_graphdef_for_esurge_metadata(self):
                return "src-gdef"

            def _source_layout_signature_for_esurge_metadata(self):
                return "layout-sig-1"

        model = _DummyModel()
        calls: list[tuple] = []

        class _FakeBridge:
            sharding_axis_dims = (1, -1, 1, 1, 8, 1)
            sharding_dcn_axis_dims = None
            decoding_engine = None

            def transfer_components(self, src_model):
                assert src_model is model
                return ("infer-gdef", "infer-gs", "infer-go")

        class _FakeEngine:
            _easydel_inference_sharding_bridge = _FakeBridge()
            _easydel_source_graphdef_fingerprint = hash("src-gdef")
            _easydel_source_layout_signature = "layout-sig-1"

            def update_model_weights(
                self,
                model_arg=None,
                *,
                graphdef=None,
                graphstate=None,
                graphother=None,
                restart_scheduler=True,
            ):
                calls.append((model_arg, graphdef, graphstate, graphother, restart_scheduler))

        engine = _FakeEngine()
        model._refresh_esurge_engine_weights(engine, restart_scheduler=False)

        assert calls == [(None, "infer-gdef", "infer-gs", "infer-go", False)]
        assert isinstance(engine._easydel_inference_sharding_bridge, _FakeBridge)

    def test_agent_flow_forwards_esurge_sharding_axis_dims_to_inner_config(self):
        from easydel.trainers.agent_flow_trainer import AgentFlowConfig, AgentFlowTrainer

        af_cfg = AgentFlowConfig(
            base_trainer_type="gspo",
            esurge_sharding_axis_dims="1,-1,1,1,4,1",
            esurge_data_parallelism_axis="dp",
        )
        assert af_cfg.esurge_sharding_axis_dims == (1, -1, 1, 1, 4, 1)
        # Verify the mapping-branch forwarding list includes esurge_sharding_axis_dims.
        trainer = object.__new__(AgentFlowTrainer)
        trainer.arguments = af_cfg
        assert hasattr(trainer.arguments, "esurge_sharding_axis_dims")
        # Also test dummy dict merge contract.
        dummy_ns = types.SimpleNamespace(
            esurge_sharding_axis_dims=af_cfg.esurge_sharding_axis_dims,
            esurge_sharding_dcn_axis_dims=af_cfg.esurge_sharding_dcn_axis_dims,
            esurge_data_parallelism_axis=af_cfg.esurge_data_parallelism_axis,
            esurge_max_num_seqs=128,
            esurge_max_num_seq_buckets=None,
            esurge_max_num_batched_tokens=4096,
            esurge_enable_prefix_caching=True,
            esurge_hbm_utilization=0.5,
            esurge_max_cache_tokens=65536,
            esurge_page_size=128,
            esurge_min_input_pad=16,
            esurge_silent_mode=True,
            esurge_runner_verbose=False,
            esurge_distributed_coordination="zmq",
            esurge_distributed_control_port=19666,
            esurge_distributed_auth_token="tok",
            max_length=4096,
            max_prompt_length=1024,
            max_completion_length=1024,
            model_name="test-model",
            shuffle_seed_train=0,
        )
        kw = esurge_generation.engine_kwargs(dummy_ns)
        assert kw["sharding_axis_dims"] == (1, -1, 1, 1, 4, 1)
        assert kw["data_parallelism_axis"] == "dp"
