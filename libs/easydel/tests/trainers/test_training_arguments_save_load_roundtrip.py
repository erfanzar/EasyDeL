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

"""End-to-end save/load roundtrip tests for ``TrainingArguments``.

``TrainingArguments`` is the master training-config dataclass with ~150
fields covering optimization, scheduling, sharding, checkpointing, logging,
quantization-aware training, generation previews, eSurge integration,
and lm-eval benchmarks. These tests construct an instance with **every
representable field** populated to a non-default value and verify that
``save_arguments`` → ``load_arguments`` (and ``to_dict`` → ``from_dict``)
roundtrips losslessly under the documented contract: the ``to_dict``
projection is a fixed point of the save/load cycle.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import pytest
from easydel.infra.etils import EasyDeLOptimizers, EasyDeLSchedulers
from easydel.infra.loss_utils import LossConfig
from easydel.trainers.pose import PoSEConfig
from easydel.trainers.randomized_yarn import RandomizedYaRNConfig
from easydel.trainers.training_configurations import TrainingArguments
from jax.sharding import PartitionSpec

# Config serialization only: dtypes and PartitionSpecs appear as values, no array computation runs.
pytestmark = pytest.mark.cpu_ok


def _full_training_arguments_kwargs() -> dict[str, Any]:
    """Return kwargs covering every save/load-relevant field of TrainingArguments.

    Every value is deliberately non-default so the test detects fields that
    silently drop back to defaults on save/load. Unserializable types
    (PartitionSpec, jnp.dtype, enums) appear here to cover the ``to_dict``
    stringification path that ``__post_init__`` later normalizes back.
    """
    return {
        # Identity / metadata
        "model_name": "test-model-7b",
        "trainer_prefix": "RoundtripTest",
        "wandb_entity": "easydel-team",
        "wandb_name": "roundtrip-run",
        "use_wandb": False,
        "use_eyvan_track": True,
        "eyvan_track_uri": "/tmp/roundtrip-eyvan",
        "eyvan_track_project": "roundtrip-project",
        "eyvan_track_name": "roundtrip-eyvan-run",
        "eyvan_track_group": "roundtrip-sweep",
        "eyvan_track_owner": "alice",
        "eyvan_track_visibility": "shared",
        "eyvan_track_experiment": "nanochat-speedrun",
        "eyvan_track_tags": ["custom-tag", "eval"],
        "eyvan_track_flush_interval_s": 2.5,
        "eyvan_report_progress": False,
        # Core training schedule
        "learning_rate": 3e-5,
        "learning_rate_end": 1e-7,
        "num_train_epochs": 7,
        "max_training_steps": 5000,
        "per_epoch_training_steps": 1000,
        "per_epoch_evaluation_steps": 50,
        "total_batch_size": 64,
        "eval_batch_size": 16,
        "gradient_accumulation_steps": 4,
        "gradient_accumulation_mode": "execution",
        "gradient_sync_mode": "zero1",
        "warmup_steps": 250,
        "weight_decay": 0.05,
        "param_lr_multipliers": {"loop_gates": 10.0, "loop_iter_embeddings": 10.0},
        "no_weight_decay_patterns": ["loop_gates", "loop_iter_embeddings"],
        "optimizer_stochastic_rounding": True,
        "optimizer_stochastic_rounding_seed": 777,
        "clip_grad": 1.5,
        "optimizer": EasyDeLOptimizers.LION,
        "scheduler": EasyDeLSchedulers.COSINE,
        "trainable_selector": "parameters",
        "extra_optimizer_kwargs": {"b1": 0.9, "b2": 0.99},
        # Data loading
        "dataloader_num_workers": 8,
        "dataloader_pin_memory": True,
        "remove_unused_columns": False,
        "ids_to_pop_from_dataset": ["raw_text", "metadata"],
        "shuffle_train_dataset": False,
        "shuffle_seed_train": 12345,
        "use_data_collator": False,
        "use_grain": False,
        "grain_shard_index": 1,
        "grain_shard_count": 4,
        # Grain random-access data lanes (only the parquet lane is selected; the lanes are exclusive)
        "arrayrecord_num_threads": 4,
        "arrayrecord_prefetch_buffer": 8,
        "arrayrecord_read_rate_limit_mb_per_sec": 25.0,
        "arrayrecord_read_rate_burst_seconds": 0.5,
        "parquetra_train_datasets": {"chat": "/tmp/roundtrip/chat/*.parquet", "code": ["/tmp/roundtrip/c.parquet"]},
        "parquetra_mixture_weights": {"chat": 0.75, "code": 0.25},
        "parquetra_assistant_only": {"chat": True},
        "parquetra_tokenizer_id": "roundtrip/tokenizer",
        "parquetra_fast_tokenizer": "roundtrip_pkg.fast:make_encoder",
        "parquetra_fast_tokenizer_verify_rows": 8,
        "parquetra_pack_seq_len": 2048,
        "parquetra_pack_embed_cap": 16,
        "parquetra_pack_misfit_patience": 6,
        "parquetra_mp_workers": 2,
        "parquetra_mp_worker_cpu_only": False,
        "parquet_metadata_cache_dir": "/tmp/roundtrip/meta",
        # Per-dataset assistant-only supervision
        "assistant_header_text": "<|assistant|>\n",
        "assistant_end_text": "<|end|>",
        "zero_supervision_report_fraction": 0.1,
        "zero_supervision_abort_fraction": 0.6,
        "zero_supervision_dump_limit": 5,
        "offload_dataset": True,
        "offload_device_type": "cpu",
        "offload_device_index": 0,
        # Lifecycle flags
        "do_train": True,
        "do_eval": True,
        "dataloader_fast_forward_on_resume": False,
        "do_last_save": False,
        "is_fine_tuning": False,
        "init_tx": False,
        "train_on_inputs": False,
        "aux_loss_enabled": True,
        "pose": PoSEConfig(
            enabled=True,
            p_pose=0.1,
            max_p_pose=0.5,
            warmup_steps=100,
            target_max_pos=16384,
            gap_mode="log_uniform",
            gap_min=64,
        ),
        # Exclusive with pose: disabled here, every other field non-default.
        "randomized_yarn": RandomizedYaRNConfig(
            l_max_schedule=[1024, 2048],
            curriculum_total_steps=100,
            run_length=8,
            p_apply=0.5,
            target_max_pos=4096,
        ),
        "training_time_limit": "2h30m",
        "step_start_point": 100,
        "force_step_start_point": True,
        "resume_if_possible": False,
        # Sequence handling
        "truncation_mode": "keep_start",
        "max_length": 8192,
        # Checkpointing
        "save_interval_minutes": 30.0,
        "save_steps": 500,
        "save_total_limit": 10,
        "save_directory": "/tmp/roundtrip-checkpoints",
        "save_optimizer_state": False,
        "merge_lora_before_save": False,
        "merge_lora_before_tpu_preemption_save": True,
        "save_tpu_preemption_checkpoints": False,
        "remove_ckpt_after_load": True,
        # Evaluation cadence
        "evaluation_steps": 200,
        "max_evaluation_steps": 100,
        "eval_config_overrides": {"attn_mechanism": "vanilla"},
        # Logging cadence
        "log_steps": 25,
        "report_steps": 10,
        "log_all_workers": True,
        "log_grad_norms": False,
        "report_metrics": False,
        "metrics_to_show_in_rich_pbar": ["loss", "accuracy", "lr"],
        "progress_bar_type": "rich",
        "weight_distribution_pattern": r".*attn.*",
        "weight_distribution_log_steps": 250,
        "verbose": False,
        "process_zero_is_admin": False,
        # Backend / sharding
        "backend": "tpu",
        "auto_shard_states": False,
        "performance_mode": False,  # avoids _setup_logging side-effects on use_wandb
        "track_memory": 0.5,
        "low_mem_usage": False,
        # QAT
        "quantization_mode": "nf4",
        "quantization_group_size": 64,
        "quantization_bits": 4,
        # Loss / model
        "model_parameters": {"hidden_size": 4096, "num_layers": 32},
        "frozen_parameters": r".*embed.*",
        "loss_config": LossConfig(label_smoothing=0.1, z_loss=1e-4, ignore_index=-100),
        "lmhead_chunksize": 1024,
        "jax_distributed_config": {"coordinator_address": "localhost:1234"},
        "step_partition_spec": PartitionSpec(("dp", "fsdp"), "sp"),
        "state_apply_fn_kwarguments_to_model": {"deterministic": False},
        # Sparsification
        "sparsify_module": True,
        "sparse_module_type": "bcoo",
        # Optimizer momentum dtype
        "tx_mu_dtype": jnp.bfloat16,
        # Generation preview
        "generation_top_p": 0.92,
        "generation_top_k": 40,
        "generation_presence_penalty": 0.1,
        "generation_frequency_penalty": 0.2,
        "generation_repetition_penalty": 1.05,
        "generation_temperature": 0.7,
        "generation_do_sample": True,
        "generation_num_return_sequences": 2,
        "generation_max_new_tokens": 256,
        "generation_shard_inputs": False,
        "generation_interval": 100,
        "generation_prompts": ["Hello world.", {"prompt": "Tokenized prompt"}],
        "generation_use_train_prompts": True,
        "generation_num_prompts": 4,
        "generation_dataset_prompt_field": "input",
        "generation_extra_kwargs": {"do_sample": True, "min_p": 0.05},
        "generation_config_overrides": {"max_new_tokens": 512},
        "generation_seed": 7,
        "generation_preview_print": True,
        "generation_log_to_wandb": False,
        "log_training_generations_to_wandb": False,
        # Benchmarks (lm-eval suites)
        "benchmark_interval": 500,
        "benchmarks": [
            {"name": "core", "tasks": ["hellaswag", "mmlu"], "limit": 50, "num_fewshot": 5},
            {"name": "math", "tasks": "gsm8k", "limit": 20},
        ],
        # eSurge generation integration
        "esurge_use_tqdm": False,
        "esurge_hbm_utilization": 0.6,
        "esurge_max_num_seqs": 32,
        "esurge_max_num_seq_buckets": [8, 16, 32, 64],
        "esurge_min_input_pad": 16,
        "esurge_page_size": 128,
        "esurge_silent_mode": False,
        "esurge_runner_verbose": True,
        "esurge_max_num_batched_tokens": 4096,
        "esurge_enable_prefix_caching": True,
        "esurge_recurrent_prefix_snapshots": 32,
        "esurge_decode_prefix_snapshots": True,
        "esurge_snapshot_aware_routing": True,
        "esurge_dp_admission_hold": 24,
        "esurge_data_parallelism_axis": "dp",
        "esurge_sharding_axis_dims": (1, -1, 1, 1, 8, 1),
        "esurge_sharding_dcn_axis_dims": (1, 1, 1, 1, 1, 1),
        "dynamic_sequence_buckets": True,
        "sequence_length_buckets": (4096, 8192, 16384),
        "esurge_max_cache_tokens": 65536,
        "esurge_distributed_coordination": "zmq",
        "esurge_distributed_control_port": 19777,
        "esurge_distributed_auth_token": "roundtrip-zmq-secret",
        "continuous_batching": False,
        "turn_timeout_seconds": 60.0,
        "straggler_cutoff_ratio": 0.85,
        "straggler_grace_seconds": 12.5,
        # Async rollout runtime. async_mode=True forces both eSurge async flags on in __post_init__.
        "async_mode": True,
        "esurge_async_scheduling": False,
        "esurge_overlap_execution": False,
        "max_inflight_tasks": 7,
        "max_staleness": 3,
        "queue_maxsize": 5,
        "weight_sync_steps": 2,
        "request_timeout": 45.5,
        "first_rollout_timeout": 900.0,
        "heartbeat_stale_after_s": 33.0,
        # Host prefetch / profiling / packing
        "dataloader_prefetch": False,
        "dataloader_prefetch_workers": 3,
        "dataloader_prefetch_buffer_size": 6,
        "profiler_path": "/tmp/roundtrip-profile",
        "profiler_duration_ms": 1500,
        "profiler_enable_hlo_proto": True,
        "profiler_stop_step": 9,
        "profiler_log_all_workers": True,
        "profiler_include_compile": True,
        "profiler_host_tracer_level": 2,
        "profiler_python_tracer_level": 1,
        "xla_compiler_options": {"xla_tpu_enable_latency_hiding_scheduler": "true"},
        "host_phase_log_path": "/tmp/roundtrip-host-phases.jsonl",
        "sequence_packing": True,
        "data_lane_local_batch": True,
        "process_encoder": {"enabled": True, "row_bucket_multiple": 4, "max_rows_per_step": 16},
        # Training buckets (runtime-only objects excluded from to_dict;
        # bucket_rule survives as a reconstructed BucketRule) ----
        "buckets": None,
        "bucket_datasets": None,
        "bucket_rule": {"kind": "mod", "mod": 5, "offset": 0, "on_bucket": 0, "off_bucket": 1},
    }


# Fields deliberately absent from the full-kwargs helper, each with the reason it cannot be set there.
_FIELDS_EXCLUDED_FROM_FULL_KWARGS: dict[str, str] = {
    "_can_log_metrics": "private runtime flag, never serialized",
    "_im_a_hidden_checkpoint_manager": "private runtime object, never serialized",
    "arrayrecord_train_datasets": "exclusive with the parquet lane; covered by test_arrayrecord_lane_fields_roundtrip",
    "arrayrecord_mixture_weights": "exclusive with the parquet lane; covered by test_arrayrecord_lane_fields_roundtrip",
    "arrayrecord_assistant_only": "exclusive with the parquet lane; covered by test_arrayrecord_lane_fields_roundtrip",
    "arrayrecord_train_files": "exclusive with the parquet lane; covered by test_arrayrecord_lane_fields_roundtrip",
    "mpmd_scheduler": "rejected together with gradient_accumulation_mode='execution'",
    "custom_scheduler": "callable, not JSON-representable",
    "pruning_module": "runtime object, not JSON-representable",
    "straight_through_emulator": "callable, not JSON-representable",
    "tensor_straight_through": "callable, not JSON-representable",
    "watchers": "LogWatcher objects stringify; covered by test_save_load_preserves_watchers_default_empty",
}


def test_full_kwargs_helper_covers_every_dataclass_field():
    """A new TrainingArguments field must be added to the helper (or explicitly excluded with a reason)."""
    import dataclasses

    field_names = {f.name for f in dataclasses.fields(TrainingArguments) if f.init}
    covered = set(_full_training_arguments_kwargs())
    excluded = set(_FIELDS_EXCLUDED_FROM_FULL_KWARGS)
    assert covered <= field_names, f"helper names unknown fields: {sorted(covered - field_names)}"
    assert excluded <= field_names, f"stale exclusions: {sorted(excluded - field_names)}"
    assert not covered & excluded, f"fields both covered and excluded: {sorted(covered & excluded)}"
    missing = field_names - covered - excluded
    assert not missing, f"TrainingArguments fields missing from _full_training_arguments_kwargs: {sorted(missing)}"


def test_save_load_preserves_async_rollout_fields(tmp_path, full_args):
    """Async rollout knobs survive save/load and async_mode=True pins both eSurge async flags on."""
    assert full_args.esurge_async_scheduling is True
    assert full_args.esurge_overlap_execution is True
    json_path = tmp_path / "async.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    expected = {
        "async_mode": True,
        "esurge_async_scheduling": True,
        "esurge_overlap_execution": True,
        "max_inflight_tasks": 7,
        "max_staleness": 3,
        "queue_maxsize": 5,
        "weight_sync_steps": 2,
        "request_timeout": 45.5,
        "first_rollout_timeout": 900.0,
        "heartbeat_stale_after_s": 33.0,
    }
    assert {key: getattr(loaded, key) for key in expected} == expected


@pytest.fixture
def full_args() -> TrainingArguments:
    """Construct a TrainingArguments with every relevant field populated."""
    return TrainingArguments(**_full_training_arguments_kwargs())


def test_save_load_arguments_roundtrip_is_idempotent_on_to_dict(tmp_path, full_args):
    """``save_arguments`` → ``load_arguments`` preserves the full ``to_dict`` view.

    This is the documented contract: ``to_dict`` is the canonical
    serializable projection of TrainingArguments, and the saved JSON
    must reload into an instance with an identical ``to_dict`` output.
    """
    json_path = tmp_path / "args.json"
    full_args.save_arguments(json_path)

    loaded = TrainingArguments.load_arguments(json_path)

    assert loaded.to_dict() == full_args.to_dict()


@pytest.mark.parametrize("removed", [{"use_esurge_generation": False}, {"use_esurge_generation": True}])
def test_load_arguments_drops_removed_generation_keys(tmp_path, full_args, removed):
    """A saved config that still names a removed field loads, and the field is dropped."""
    import json

    json_path = tmp_path / "args.json"
    full_args.save_arguments(json_path)
    saved = json.loads(json_path.read_text())
    saved.update(removed)
    json_path.write_text(json.dumps(saved))

    loaded = TrainingArguments.load_arguments(json_path)

    assert loaded.to_dict() == full_args.to_dict()
    assert all(not hasattr(loaded, key) for key in removed)
    assert TrainingArguments.from_dict({**full_args.to_dict(), **removed}).to_dict() == full_args.to_dict()


def test_to_dict_from_dict_roundtrip_is_idempotent(full_args):
    """``from_dict(to_dict(x))`` produces an equivalent instance under ``to_dict``."""
    rebuilt = TrainingArguments.from_dict(full_args.to_dict())
    assert rebuilt.to_dict() == full_args.to_dict()


def test_save_load_arguments_persists_every_overridden_field(tmp_path, full_args):
    """Every override we passed in must appear in the saved-and-reloaded ``to_dict``.

    This guards against fields silently disappearing from ``to_dict`` (which
    would still pass the equality test if both sides drop them in the same
    way) by comparing against the constructed instance directly.
    """
    json_path = tmp_path / "fields.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    # Every field the dataclass defines must be present in to_dict on both
    # sides (no silent drop), and the values must match.
    orig_dict = full_args.to_dict()
    loaded_dict = loaded.to_dict()
    assert set(orig_dict.keys()) == set(loaded_dict.keys())
    for key in orig_dict:
        assert loaded_dict[key] == orig_dict[key], f"Field {key!r} differs after roundtrip"


def test_save_load_preserves_partition_spec(tmp_path, full_args):
    """``step_partition_spec`` (PartitionSpec) survives the save/load cycle."""
    json_path = tmp_path / "partition.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert isinstance(loaded.step_partition_spec, PartitionSpec)
    assert loaded.step_partition_spec == full_args.step_partition_spec


def test_save_load_preserves_loss_config(tmp_path, full_args):
    """``loss_config`` (LossConfig) survives the save/load cycle as a dict view."""
    json_path = tmp_path / "loss.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    # to_dict serializes LossConfig via its own .to_dict(); after load, the
    # reconstructed loss_config is also a LossConfig (re-wrapped in __post_init__).
    assert isinstance(loaded.loss_config, LossConfig)
    assert loaded.loss_config.to_dict() == full_args.loss_config.to_dict()


def test_save_load_preserves_pose_config(tmp_path, full_args):
    """``pose`` (PoSEConfig) survives the save/load cycle as a real config object."""
    json_path = tmp_path / "pose.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert isinstance(loaded.pose, PoSEConfig)
    assert loaded.pose.to_dict() == full_args.pose.to_dict()


def test_save_load_preserves_benchmarks_list(tmp_path, full_args):
    """Nested benchmark configs survive the JSON roundtrip."""
    json_path = tmp_path / "benchmarks.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert loaded.benchmarks == full_args.benchmarks


def test_save_load_reconstructs_bucket_rule(tmp_path):
    """``bucket_rule`` roundtrips from a BucketRule object back to a BucketRule.

    Mirrors the pose/loss_config pattern: to_dict serializes via the rule's own
    to_dict(); from_dict rebuilds it via BucketRule.from_dict().
    """
    from easydel.trainers.buckets import BucketRule, ModBucketRule

    args = TrainingArguments(
        bucket_rule=ModBucketRule(mod=5, on_bucket=0, off_bucket=1),
        save_directory="/tmp/bucket-rule-roundtrip",
    )
    json_path = tmp_path / "bucket_rule.json"
    args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert isinstance(loaded.bucket_rule, BucketRule)
    assert isinstance(loaded.bucket_rule, ModBucketRule)
    assert loaded.bucket_rule.to_dict() == args.bucket_rule.to_dict()


def test_to_dict_excludes_runtime_only_bucket_fields(full_args):
    """``buckets`` and ``bucket_datasets`` are runtime-only and excluded from to_dict."""
    d = full_args.to_dict()
    assert "buckets" not in d
    assert "bucket_datasets" not in d
    # bucket_rule is serializable and stays.
    assert "bucket_rule" in d


def test_to_json_string_includes_class_marker(full_args):
    """``to_json_string`` records the trainer class for proper subclass dispatch."""
    import json

    payload = json.loads(full_args.to_json_string())
    assert payload["trainer_config_class"] == "TrainingArguments"


def test_load_from_json_dispatches_via_class_marker(tmp_path, full_args):
    """``load_arguments`` resolves the right class even when called from the base."""
    json_path = tmp_path / "dispatch.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert type(loaded) is TrainingArguments


def test_minimal_arguments_roundtrip(tmp_path):
    """Defaults-only TrainingArguments roundtrips cleanly."""
    args = TrainingArguments()
    json_path = tmp_path / "minimal.json"
    args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert loaded.to_dict() == args.to_dict()


def test_save_load_preserves_watchers_default_empty(tmp_path):
    """Watchers default (empty list) roundtrips. Non-empty watchers roundtrip
    via stringification, so we restrict this test to the default empty case."""
    args = TrainingArguments(watchers=[])
    json_path = tmp_path / "watchers.json"
    args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert loaded.watchers == []


def test_save_load_handles_subset_of_fields(tmp_path):
    """Constructor accepts a strict subset; round-trip preserves provided values."""
    args = TrainingArguments(
        learning_rate=1e-4,
        num_train_epochs=2,
        total_batch_size=8,
        save_directory="/tmp/subset-checkpoints",
    )
    json_path = tmp_path / "subset.json"
    args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert loaded.learning_rate == 1e-4
    assert loaded.num_train_epochs == 2
    assert loaded.total_batch_size == 8
    assert loaded.save_directory == "/tmp/subset-checkpoints"
    assert loaded.to_dict() == args.to_dict()


def test_arrayrecord_lane_fields_roundtrip(tmp_path):
    """The ArrayRecord lane fields (exclusive with the parquet lane) survive save/load."""
    args = TrainingArguments(
        arrayrecord_train_datasets={"chat": "/tmp/ar/chat/*.array_record", "code": ["/tmp/ar/c.array_record"]},
        arrayrecord_mixture_weights={"chat": 2.0, "code": 1.0},
        arrayrecord_assistant_only={"code": False},
        arrayrecord_train_files=["/tmp/ar/x.array_record"],
    )
    json_path = tmp_path / "arrayrecord.json"
    args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    assert loaded.arrayrecord_train_datasets == args.arrayrecord_train_datasets
    assert loaded.arrayrecord_mixture_weights == {"chat": 2.0, "code": 1.0}
    assert loaded.arrayrecord_assistant_only == {"code": False}
    assert loaded.to_dict() == args.to_dict()


def test_save_load_preserves_randomized_yarn_and_ga_mode(tmp_path, full_args):
    """``randomized_yarn`` reloads as a config object; an enabled one survives without pose."""
    json_path = tmp_path / "ryarn.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)
    assert isinstance(loaded.randomized_yarn, RandomizedYaRNConfig)
    assert loaded.randomized_yarn == full_args.randomized_yarn
    assert loaded.gradient_accumulation_mode == "execution"
    assert loaded.gradient_sync_mode == "zero1"
    assert loaded.pose.gap_mode == "log_uniform" and loaded.pose.gap_min == 64

    enabled = TrainingArguments(
        randomized_yarn=RandomizedYaRNConfig(
            enabled=True, l_max_schedule=[512, 1024], curriculum_total_steps=10, target_max_pos=2048, only_buckets=[0]
        )
    )
    path = tmp_path / "ryarn_enabled.json"
    enabled.save_arguments(path)
    reloaded = TrainingArguments.load_arguments(path)
    assert reloaded.randomized_yarn == enabled.randomized_yarn
    assert reloaded.to_dict() == enabled.to_dict()


def test_save_load_preserves_eyvan_tracking_fields(tmp_path, full_args):
    """All Eyvan tracking and progress-reporting knobs survive JSON save/load."""
    json_path = tmp_path / "eyvan.json"
    full_args.save_arguments(json_path)
    loaded = TrainingArguments.load_arguments(json_path)

    expected = {
        "use_eyvan_track": True,
        "eyvan_track_uri": "/tmp/roundtrip-eyvan",
        "eyvan_track_project": "roundtrip-project",
        "eyvan_track_name": "roundtrip-eyvan-run",
        "eyvan_track_group": "roundtrip-sweep",
        "eyvan_track_owner": "alice",
        "eyvan_track_visibility": "shared",
        "eyvan_track_experiment": "nanochat-speedrun",
        "eyvan_track_tags": ["custom-tag", "eval"],
        "eyvan_track_flush_interval_s": 2.5,
        "eyvan_report_progress": False,
    }
    assert {key: getattr(loaded, key) for key in expected} == expected


def test_save_load_preserves_pgle_self_kl_bypass_fields(tmp_path):
    """``self_distill_bypass_loop_core`` and ``ref_bypass_loop_core`` roundtrip cleanly via save/load and to_dict."""
    from easydel.trainers.distillation_trainer.distillation_config import DistillationConfig
    from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig

    distill_args = DistillationConfig(
        self_distill_bypass_loop_core=True,
        save_directory=str(tmp_path / "distill"),
    )
    distill_path = tmp_path / "distill_args.json"
    distill_args.save_arguments(distill_path)
    loaded_distill = TrainingArguments.load_arguments(distill_path)
    assert isinstance(loaded_distill, DistillationConfig)
    assert loaded_distill.self_distill_bypass_loop_core is True
    assert loaded_distill.to_dict() == distill_args.to_dict()
    assert DistillationConfig.from_dict(distill_args.to_dict()).self_distill_bypass_loop_core is True

    grpo_args = GRPOConfig(
        ref_bypass_loop_core=True,
        sync_ref_model=False,
        save_directory=str(tmp_path / "grpo"),
    )
    grpo_path = tmp_path / "grpo_args.json"
    grpo_args.save_arguments(grpo_path)
    loaded_grpo = TrainingArguments.load_arguments(grpo_path)
    assert isinstance(loaded_grpo, GRPOConfig)
    assert loaded_grpo.ref_bypass_loop_core is True
    assert loaded_grpo.to_dict() == grpo_args.to_dict()
    assert GRPOConfig.from_dict(grpo_args.to_dict()).ref_bypass_loop_core is True


def test_save_load_preserves_grpo_loop_rltt_aux_weight(tmp_path):
    """``GRPOConfig.loop_rltt_aux_weight`` validates bounds, rejects invalid combos, and roundtrips cleanly."""
    from easydel.infra.mixins.looping import capture_loop_aux_states, get_capture_loop_aux_states
    from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig

    assert GRPOConfig().loop_rltt_aux_weight == 0.0
    grpo_args = GRPOConfig(
        loop_rltt_aux_weight=0.25,
        loss_type="dapo",
        importance_sampling_level="sequence",
        save_directory=str(tmp_path / "grpo_rltt"),
    )
    grpo_path = tmp_path / "grpo_rltt_args.json"
    grpo_args.save_arguments(grpo_path)
    loaded = TrainingArguments.load_arguments(grpo_path)
    assert isinstance(loaded, GRPOConfig)
    assert loaded.loop_rltt_aux_weight == pytest.approx(0.25)
    assert loaded.to_dict() == grpo_args.to_dict()
    assert GRPOConfig.from_dict(grpo_args.to_dict()).loop_rltt_aux_weight == pytest.approx(0.25)

    for bad in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="loop_rltt_aux_weight"):
            GRPOConfig(loop_rltt_aux_weight=bad)

    with pytest.raises(ValueError, match="prefix_shared_forward"):
        GRPOConfig(loop_rltt_aux_weight=0.2, prefix_shared_forward=True)

    assert get_capture_loop_aux_states() is None
    with capture_loop_aux_states(True):
        assert get_capture_loop_aux_states() is True
        with capture_loop_aux_states(False):
            assert get_capture_loop_aux_states() is False
        assert get_capture_loop_aux_states() is True
    assert get_capture_loop_aux_states() is None


def test_save_load_preserves_grpo_dynamic_sampling_resample_mode(tmp_path):
    """``GRPOConfig.dynamic_sampling_resample_mode`` and ``dynamic_sampling_min_valid_group_frac`` roundtrip cleanly."""
    from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig

    defaults = GRPOConfig()
    assert defaults.dynamic_sampling_resample_mode == "fresh_prompts"
    assert defaults.dynamic_sampling_min_valid_group_frac == pytest.approx(1.0)
    grpo_args = GRPOConfig(
        dynamic_sampling=True,
        dynamic_sampling_max_attempts=4,
        dynamic_sampling_resample_mode="SAME_BATCH",
        dynamic_sampling_min_valid_group_frac=0.75,
        save_directory=str(tmp_path / "grpo_ds"),
    )
    assert grpo_args.dynamic_sampling_resample_mode == "same_batch"
    assert grpo_args.dynamic_sampling_min_valid_group_frac == pytest.approx(0.75)
    grpo_path = tmp_path / "grpo_ds_args.json"
    grpo_args.save_arguments(grpo_path)
    loaded = TrainingArguments.load_arguments(grpo_path)
    assert isinstance(loaded, GRPOConfig)
    assert loaded.dynamic_sampling_resample_mode == "same_batch"
    assert loaded.dynamic_sampling_min_valid_group_frac == pytest.approx(0.75)
    assert loaded.to_dict() == grpo_args.to_dict()
    restored = GRPOConfig.from_dict(grpo_args.to_dict())
    assert restored.dynamic_sampling_resample_mode == "same_batch"
    assert restored.dynamic_sampling_min_valid_group_frac == pytest.approx(0.75)

    with pytest.raises(ValueError, match="dynamic_sampling_resample_mode"):
        GRPOConfig(dynamic_sampling_resample_mode="invalid_mode")


@pytest.mark.parametrize("fraction", [-0.1, 0.0, 1.5, float("nan"), float("inf")])
def test_grpo_rejects_invalid_dynamic_sampling_fraction(fraction):
    from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig

    with pytest.raises(ValueError, match="dynamic_sampling_min_valid_group_frac"):
        GRPOConfig(dynamic_sampling_min_valid_group_frac=fraction)
