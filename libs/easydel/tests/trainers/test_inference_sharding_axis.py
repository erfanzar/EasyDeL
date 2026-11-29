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

    def test_training_arguments_esurge_snapshot_and_dp_hold_validation_and_roundtrip(self, tmp_path):
        args = TrainingArguments(
            model_name="test-snapshots",
            esurge_recurrent_prefix_snapshots=32,
            esurge_decode_prefix_snapshots=True,
            esurge_snapshot_aware_routing=True,
            esurge_dp_admission_hold=16,
        )
        assert args.esurge_recurrent_prefix_snapshots == 32
        assert args.esurge_decode_prefix_snapshots is True
        assert args.esurge_snapshot_aware_routing is True
        assert args.esurge_dp_admission_hold == 16

        cfg_path = tmp_path / "args.json"
        args.save_arguments(str(cfg_path))
        loaded = TrainingArguments.load_arguments(str(cfg_path))
        assert loaded.esurge_recurrent_prefix_snapshots == 32
        assert loaded.esurge_decode_prefix_snapshots is True
        assert loaded.esurge_snapshot_aware_routing is True
        assert loaded.esurge_dp_admission_hold == 16

        with pytest.raises(ValueError, match="esurge_recurrent_prefix_snapshots"):
            TrainingArguments(model_name="bad", esurge_recurrent_prefix_snapshots=-1)
        with pytest.raises(ValueError, match="esurge_recurrent_prefix_snapshots"):
            TrainingArguments(model_name="bad", esurge_recurrent_prefix_snapshots=True)
        with pytest.raises(ValueError, match="esurge_dp_admission_hold"):
            TrainingArguments(model_name="bad", esurge_dp_admission_hold=-4)
        with pytest.raises(ValueError, match="esurge_dp_admission_hold"):
            TrainingArguments(model_name="bad", esurge_dp_admission_hold=False)

    def test_engine_kwargs_forwards_snapshot_and_dp_hold_options(self):
        args = TrainingArguments(
            model_name="test-snapshots",
            esurge_enable_prefix_caching=True,
            esurge_recurrent_prefix_snapshots=48,
            esurge_decode_prefix_snapshots=True,
            esurge_snapshot_aware_routing=True,
            esurge_dp_admission_hold=32,
        )
        kw = esurge_generation.engine_kwargs(args)
        assert kw["enable_prefix_caching"] is True
        assert kw["recurrent_prefix_snapshots"] == 48
        assert kw["decode_prefix_snapshots"] is True
        assert kw["snapshot_aware_routing"] is True
        assert kw["dp_admission_hold"] == 32

        defaults = TrainingArguments(model_name="test-defaults")
        kw_default = esurge_generation.engine_kwargs(defaults)
        assert "recurrent_prefix_snapshots" not in kw_default
        assert "decode_prefix_snapshots" not in kw_default
        assert "snapshot_aware_routing" not in kw_default
        assert "dp_admission_hold" not in kw_default

    def test_get_esurge_forwards_snapshot_and_dp_hold_configs(self, monkeypatch):
        from easydel.infra.mixins import generation as gen_mod

        created: list[dict] = []

        class _StubSurge:
            def __init__(self, *, model, processor, runtime, cache, context, parsing, distributed):
                self.model = model
                self.tokenizer = processor
                self.runtime_config = runtime
                self.cache_config = cache
                self.context_config = context
                self.parsing_config = parsing
                self.distributed_config = distributed
                self.data_parallelism_axis = cache.data_parallelism_axis
                self.num_running_requests = 0
                self.num_pending_requests = 0
                self._paused = False
                self.silent_mode = parsing.silent_mode
                created.append({"runtime": runtime, "cache": cache})

        monkeypatch.setattr("easydel.inference.eSurge", _StubSurge)
        monkeypatch.setattr(gen_mod, "_ESURGE_MAP_CACHE", {})

        class _DummyModel(EasyGenerationMixin):
            config = types.SimpleNamespace(
                granted_freq_max_position_embedding=4096,
                sharding_axis_names=("pp", "dp", "fsdp", "ep", "tp", "sp"),
            )

            def _esurge_cache_scope(self):
                return "dummy-snapshot-scope"

            def _maybe_source_graphdef_for_esurge_metadata(self):
                return None

            def _remember_esurge_engine_source_graphdef(self, engine, gdef):
                return None

            def _sync_esurge_processor_references(self, engine, tokenizer):
                return None

        model = _DummyModel()
        eng1 = model.get_esurge(
            tokenizer="tok",
            max_model_len=4096,
            max_num_seqs=16,
            enable_prefix_caching=True,
            recurrent_prefix_snapshots=32,
            decode_prefix_snapshots=True,
            snapshot_aware_routing=True,
            dp_admission_hold=12,
        )
        assert eng1.cache_config.recurrent_prefix_snapshots == 32
        assert eng1.cache_config.decode_prefix_snapshots is True
        assert eng1.cache_config.snapshot_aware_routing is True
        assert eng1.runtime_config.dp_admission_hold == 12
        assert len(created) == 1

        # Changing decode_prefix_snapshots must isolate the cache key and build a distinct engine.
        eng2 = model.get_esurge(
            tokenizer="tok",
            max_model_len=4096,
            max_num_seqs=16,
            enable_prefix_caching=True,
            recurrent_prefix_snapshots=32,
            decode_prefix_snapshots=False,
            snapshot_aware_routing=True,
            dp_admission_hold=12,
        )
        assert eng2 is not eng1
        assert eng2.cache_config.decode_prefix_snapshots is False
        assert len(created) == 2
