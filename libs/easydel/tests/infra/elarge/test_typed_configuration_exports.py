"""CPU-only configuration and text-reader integration regressions."""

from dataclasses import dataclass
from threading import Lock

import pytest
from datasets import Dataset
from easydel.infra import factory
from easydel.infra.elarge import processing
from easydel.infra.elarge.builders import (
    build_dataset,
    build_sharded_source,
    normalize_esurge_sections,
    to_data_mixture_kwargs,
    to_esurge_kwargs,
)
from easydel.infra.elarge.model import eLargeModel
from easydel.layers.quantization import QuantizationConfig

pytestmark = pytest.mark.cpu_ok


def config(**sections):
    return {"model": {"name_or_path": "unused", "task": "causal_lm"}, **sections}


def source_rows(source):
    return [row for shard in source.shard_names for row in source.open_shard(shard)]


def test_typed_configuration_exports_are_independent_and_runtime_handles_shared():
    @dataclass
    class CustomConfig:
        values: list
        runtime: object

    lock = Lock()
    original = QuantizationConfig(dtype="nf4", group_size=32)
    elm = eLargeModel(config(quantization={"model": original, "kv_cache": original}, custom=CustomConfig([1], lock)))
    exported = elm.to_dict()
    exported["quantization"]["model"].group_size = 999
    exported["quantization"]["kv_cache"].group_size = 7
    exported["custom"].values.append(2)
    again = elm.to_dict()
    assert again["quantization"]["model"].group_size == 32
    assert again["quantization"]["kv_cache"].group_size == original.group_size == 32
    assert again["custom"].values == [1]
    assert again["custom"].runtime is lock


def test_elarge_task_entry_point_is_the_shared_implementation():
    assert processing.normalize_task is factory.normalize_task
    assert processing.TASK_ALIASES is factory.TASK_ALIASES


@pytest.mark.parametrize(
    "task, expected",
    [
        ("causal-language-model", factory.TaskType.CAUSAL_LM),
        ("lm", factory.TaskType.CAUSAL_LM),
        ("any_to_any", factory.TaskType.ANY_TO_ANY),
        ("seq2seq", factory.TaskType.SEQUENCE_TO_SEQUENCE),
        ("  IMAGE_TEXT_TO_TEXT  ", factory.TaskType.IMAGE_TEXT_TO_TEXT),
        ("unknown", None),
        (None, None),
    ],
)
def test_elarge_task_normalization_matches_public_values(task, expected):
    assert processing.normalize_task(task) == expected


def test_engine_options_follow_public_schema():
    cfg = config(
        esurge={
            "runtime": {"chunked_prefill_enabled": True, "include_finished_set": True, "token_safety_margin": 17},
            "distributed": {"distributed_admit_timeout_s": 23.0},
        }
    )
    normalized = normalize_esurge_sections(cfg["esurge"])
    assert normalized["runtime"]["token_safety_margin"] == 17
    kwargs = to_esurge_kwargs(cfg)
    assert kwargs["runtime"].chunked_prefill_enabled is True
    assert kwargs["runtime"].include_finished_set is True
    assert kwargs["distributed"].distributed_admit_timeout_s == 23.0


@pytest.mark.parametrize("use_fast_loader", [True, False])
def test_legacy_filter_then_cap_preserves_raw_reader_limit(tmp_path, use_fast_loader):
    path = tmp_path / "data.parquet"
    Dataset.from_list([{"content": str(i), "keep": i % 2 == 1} for i in range(8)]).to_parquet(str(path))

    def predicate(row):
        return row["keep"]

    cfg = config(
        mixture={
            "informs": [
                {
                    "type": "parquet",
                    "data_files": str(path),
                    "content_field": "content",
                    "filter_fn": predicate,
                    "max_samples": 2,
                    "num_rows": 5,
                }
            ],
            "use_fast_loader": use_fast_loader,
            "streaming": False,
            "shuffle": False,
        }
    )
    kwargs = to_data_mixture_kwargs(cfg)
    assert kwargs["use_fast_loader"] is use_fast_loader
    assert kwargs["informs"][0].filter_fn is predicate
    assert kwargs["informs"][0].num_rows == 5
    assert kwargs["informs"][0].max_samples == 2
    assert list(build_dataset(cfg)["text"]) == ["1", "3"]
    assert [row["text"] for row in source_rows(build_sharded_source(cfg))] == ["1", "3"]


@pytest.mark.parametrize("callback", ["filter_fn", "map_fn", "format_callback"])
def test_parquet_callbacks_can_read_non_content_columns(tmp_path, callback):
    path = tmp_path / "data.parquet"
    Dataset.from_list([{"content": "a", "keep": True}, {"content": "b", "keep": False}]).to_parquet(str(path))
    transform = (
        (lambda row: row["keep"])
        if callback == "filter_fn"
        else (lambda row: {**row, "content": row["content"] + str(row["keep"])})
    )
    cfg = config(
        mixture={
            "informs": [{"type": "parquet", "data_files": str(path), "content_field": "content", callback: transform}],
            "shuffle": False,
        }
    )
    actual = [row["text"] for row in source_rows(build_sharded_source(cfg))]
    assert actual == (["a"] if callback == "filter_fn" else ["aTrue", "bFalse"])


def test_slow_sharded_sources_keep_global_weights_out_of_single_reader(tmp_path):
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    for label, path in zip(("a", "b"), paths, strict=True):
        path.write_text('{"content": "' + label + '"}\n')
    cfg = config(
        mixture={
            "informs": [{"type": "json", "data_files": str(path)} for path in paths],
            "use_fast_loader": False,
            "streaming": False,
            "shuffle": False,
            "mixture_weights": [0.5, 0.5],
            "stop_strategy": "all_exhausted",
            "mixture_block_size": 2,
        }
    )
    assert sorted(row["text"] for row in source_rows(build_sharded_source(cfg))) == ["a", "b"]


def test_quantization_mapping_and_typed_defaults_match():
    typed = QuantizationConfig(dtype="nf4")
    mapping = eLargeModel(config(quantization={"model": {"dtype": "nf4"}})).get_from_pretrained_kwargs()
    obj = eLargeModel(config(quantization={"model": typed})).get_from_pretrained_kwargs()
    assert mapping["quantization_config"].to_dict() == obj["quantization_config"].to_dict() == typed.to_dict()
    raw = eLargeModel(config(quantization={"method": "nf4"})).get_from_pretrained_kwargs()["quantization_config"]
    setter = eLargeModel(config()).set_quantization("nf4").get_from_pretrained_kwargs()["quantization_config"]
    assert raw.to_dict() == setter.to_dict()
    assert raw.group_size == 128
    assert raw.pattern == typed.pattern


def test_explicit_linear_overrides_reach_typed_configuration():
    original = QuantizationConfig(dtype="nf4", group_size=32)
    elm = eLargeModel(config(quantization={"model": original, "linear_pattern": "q_proj", "linear_group_size": 16}))
    actual = elm.get_from_pretrained_kwargs()["quantization_config"]
    assert actual.pattern == "q_proj"
    assert actual.group_size == 16
    assert original.group_size == 32


def test_trainer_defaults_and_normalized_configs_are_json_and_yaml_serializable(tmp_path):
    import json

    import yaml
    from easydel.infra.elarge.types import (
        ELARGE_ONLY_TRAINER_KEYS,
        get_trainer_defaults,
        get_training_arguments_class,
        normalize_trainer_config,
    )

    for trainer_type in ("sft", "dpo", "grpo", "prm", "distillation"):
        defaults = get_trainer_defaults(trainer_type)
        normalized = normalize_trainer_config({"trainer_type": trainer_type})
        for payload in (defaults, normalized):
            json.dumps(payload)
            yaml.safe_dump(payload)
            processing.make_serializable(payload)

    normalized_sft = normalize_trainer_config({"trainer_type": "sft"})
    processing.save_elm_config(config(trainer=normalized_sft), tmp_path / "elm.json")

    args_cls = get_training_arguments_class("sft")
    args_payload = {k: v for k, v in normalized_sft.items() if k not in {"trainer_type", *ELARGE_ONLY_TRAINER_KEYS}}
    args = args_cls(**args_payload)
    assert tuple(args.step_partition_spec) == (("dp", "fsdp"), "sp")
    assert processing.make_serializable(args.step_partition_spec) == [["dp", "fsdp"], "sp"]


def test_elarge_typed_dicts_resolve_with_get_type_hints_and_clean_all_exports():
    import typing

    from easydel.infra.elarge import types as elarge_types
    from easydel.infra.elarge.types import (
        BaseTrainerCfg,
        GRPOTrainerCfg,
        LossConfig,
        TrainerConfig,
        eLMConfig,
    )

    assert elarge_types._LAZY_TRAINING_EXPORTS <= set(elarge_types.__all__)
    assert "EmbeddingTrainerCfg" in elarge_types.__all__
    assert "OnlineActorCriticTrainerCfg" in elarge_types.__all__
    assert "_TRAINERS_WITH_COMPLETION_LENGTH" not in elarge_types._LAZY_TRAINING_EXPORTS
    assert not hasattr(elarge_types, "_TRAINERS_WITH_COMPLETION_LENGTH")

    assert typing.get_type_hints(eLMConfig)["trainer"] is TrainerConfig
    assert len(typing.get_type_hints(LossConfig)) > 0
    assert len(typing.get_type_hints(BaseTrainerCfg)) > 0
    assert len(typing.get_type_hints(GRPOTrainerCfg)) > 0
    assert len(typing.get_type_hints(TrainerConfig)) > 0


def test_completion_length_derivation_excludes_offline_distillation_and_guards_negative():
    from easydel.infra.elarge.types import normalize_trainer_config
    from easydel.infra.elarge.types import training as elarge_training

    assert "distillation" not in elarge_training._TRAINERS_WITH_COMPLETION_LENGTH
    assert "gold" not in elarge_training._TRAINERS_WITH_COMPLETION_LENGTH
    assert (
        normalize_trainer_config({"trainer_type": "distillation", "max_length": 4096, "max_prompt_length": 1024})[
            "max_completion_length"
        ]
        is None
    )
    assert (
        normalize_trainer_config({"trainer_type": "dpo", "max_length": 512, "max_prompt_length": 1024})[
            "max_completion_length"
        ]
        is None
    )
    assert (
        normalize_trainer_config({"trainer_type": "dpo", "max_length": 1024, "max_prompt_length": 256})[
            "max_completion_length"
        ]
        == 768
    )


def test_partial_kwargs_wrapper_trainer_and_env_factory_none_binding():
    import inspect

    from easydel.infra.base_state import EasyDeLState
    from easydel.trainers.agent_flow_trainer import AgentFlowTrainer
    from easydel.trainers.group_relative_policy_optimization import GRPOTrainer

    class WrapperTrainer:
        def __init__(self, arguments, model, **kwargs):
            self.arguments = arguments
            self.model = model
            self.kwargs = kwargs

    class FakeState(EasyDeLState):
        def __init__(self):
            pass

        def to_state(self, *args, **kwargs):
            raise AssertionError("to_state must not be called on an existing EasyDeLState")

    class FakeModel:
        def to_state(self, state_cls=None):
            return FakeState()

    for trainer_type, expected_keys in (
        ("sft", {"processing_class", "train_dataset"}),
        ("dpo", {"processing_class", "reference_model", "train_dataset"}),
        ("grpo", {"processing_class", "reward_funcs", "train_dataset"}),
    ):
        elm = eLargeModel(config(trainer={"trainer_type": trainer_type}))
        elm._model = FakeModel()
        elm._tokenizer = object()
        trainer = elm.build_trainer(
            train_dataset=[],
            reward_funcs=(lambda *a, **kw: [1.0]) if trainer_type == "grpo" else None,
            reference_model=FakeModel() if trainer_type == "dpo" else None,
            trainer_class=WrapperTrainer,
        )
        assert expected_keys <= set(trainer.kwargs)

    grpo_sig = inspect.signature(GRPOTrainer.__init__)

    class StubGRPO(GRPOTrainer):
        pass

    def _grpo_init(self, *args, **kwargs):
        grpo_sig.bind(self, *args, **kwargs)

    _grpo_init.__signature__ = grpo_sig
    StubGRPO.__init__ = _grpo_init

    elm_grpo = eLargeModel(config(trainer={"trainer_type": "grpo"}))
    elm_grpo._model = FakeModel()
    elm_grpo._tokenizer = object()
    elm_grpo.build_trainer(
        train_dataset=[],
        reward_funcs=lambda *a, **kw: [1.0],
        env_factory=None,
        trainer_class=StubGRPO,
    )

    af_sig = inspect.signature(AgentFlowTrainer.__init__)

    class StubAF(AgentFlowTrainer):
        pass

    def _af_init(self, *args, **kwargs):
        af_sig.bind(self, *args, **kwargs)
        self.captured = kwargs

    _af_init.__signature__ = af_sig
    StubAF.__init__ = _af_init

    elm_af = eLargeModel(config(trainer={"trainer_type": "agent_flow", "base_trainer_type": "gkd"}))
    elm_af._model = FakeModel()
    elm_af._tokenizer = object()
    af_trainer = elm_af.build_trainer(
        train_dataset=[],
        teacher_model=FakeState(),
        base_state_class=FakeState,
        trainer_class=StubAF,
    )
    assert isinstance(af_trainer.captured["teacher_model"], EasyDeLState)
