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

"""Host-only checks of trainer selection, recipe defaults and rejected combinations."""

import pytest
from easydel.infra.elarge.model import eLargeModel
from easydel.infra.elarge.types import get_trainer_class, get_training_arguments_class
from easydel.utils import Registry


def _model(name, **options):
    elm = eLargeModel({"model": {"name_or_path": "unused"}})
    elm.set_trainer(name, **options)
    return elm


@pytest.mark.parametrize(
    "name",
    [
        "grpo",
        "async_grpo",
        "dppo",
        "gdpo",
        "gmpo",
        "grpo_with_replay_buffer",
        "nemo_gym",
        "papo",
        "reinforce_plus_plus",
        "minillm",
        "rloo",
        "gspo",
        "gspo_token",
        "gfpo",
    ],
)
def test_group_recipes_preserve_native_group_size(name):
    args = _model(name).build_training_arguments()
    native = get_training_arguments_class(name)()
    assert args.num_generations == args.num_return_sequences == native.num_generations
    assert args.num_generations > 1


@pytest.mark.parametrize(
    ("name", "field", "expected"),
    [
        ("sft", "truncation_mode", "keep_start"),
        ("gkd", "truncation_mode", "keep_start"),
        ("gspo", "beta", 0.0),
        ("gspo_token", "beta", 0.0),
        ("rloo", "beta", 0.05),
        ("minillm", "gamma", 1.0),
        ("prm", "center_rewards_coefficient", None),
        ("rlvr", "test_key", None),
    ],
)
def test_native_objective_defaults(name, field, expected):
    assert getattr(_model(name).build_training_arguments(), field) == expected


def test_explicit_aliases_win_over_defaults():
    assert _model("rloo", num_return_sequences=8).build_training_arguments().num_generations == 8
    gdpo = _model("gdpo", decouple_reward_normalization=False).build_training_arguments()
    assert gdpo.multi_objective_aggregation == "sum_then_normalize"
    assert not _model("rlvr", mask_truncated_completions=False).build_training_arguments().max_len_mask
    assert _model("grpo", loss_type="luspo").build_training_arguments().importance_sampling_level == "sequence_token"
    assert _model("grpo", num_generations=8).build_training_arguments().generation_num_return_sequences == 8


@pytest.mark.parametrize("name", ["sdpo", "sdft", "nash-md"])
def test_scored_sampling_defaults(name):
    args = _model(name).build_training_arguments()
    assert (args.generation_temperature, args.generation_top_p, args.generation_top_k) == (1.0, 1.0, 0)


@pytest.mark.parametrize(
    ("name", "kwargs", "message"),
    [
        ("grpo", {"loss_type": "dppo"}, "DPPOConfig"),
        ("grpo", {"loss_type": "luspo", "importance_sampling_level": "token"}, "sequence"),
        ("rloo", {"advantage_estimator": "group_mean"}, "leave_one_out"),
        ("rloo", {"num_generations_eval": 1}, "num_generations_eval"),
        ("dppo", {"divergence_type": "topk_tv", "divergence_topk": 1}, "divergence_topk"),
        ("dppo", {"divergence_type": "topk_kl", "top_entropy_quantile": 0.5}, "top_entropy_quantile"),
        ("dppo", {"divergence_type": "unknown"}, "divergence_type"),
        ("ssd", {"distillation_type": "jsd"}, "distillation_type"),
        ("embedding", {"temperature": 0.0}, "temperature"),
        ("sft", {"train_on_inputs": False, "completion_only_loss": False}, "completion_only_loss"),
    ],
)
def test_invalid_recipes_fail_before_generation(name, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _model(name, **kwargs).build_training_arguments()


@pytest.mark.parametrize(("name", "parent"), [("dppo", "grpo"), ("rloo", "grpo"), ("gspo_token", "gspo")])
def test_trainer_rejects_parent_config(name, parent):
    with pytest.raises(TypeError, match=get_training_arguments_class(name).__name__):
        get_trainer_class(name)(arguments=get_training_arguments_class(parent)(), model=None, reward_funcs=[])


def test_replay_alias_pairs_match():
    for category in ("trainer", "trainer-arguments"):
        assert Registry.get_or_raise(category, "grpo_with_replay_buffer") is Registry.get_or_raise(
            category, "grpo_replay_buffer"
        )


def test_no_unintended_training_or_freeze():
    with pytest.raises(ValueError, match="do_train"):
        _model("sft", do_train=False).train()
    args = _model("base", frozen_parameters=".*").build_training_arguments()
    with pytest.raises(ValueError, match="trainable_selector"):
        get_trainer_class("base")(arguments=args, model=None)


@pytest.mark.parametrize("name", ["cpo", "tpo", "grpo", "ppo", "vapo", "dppo", "gspo", "rlvr"])
def test_external_anchor_is_not_silently_discarded(name):
    with pytest.raises(ValueError, match="reference_model"):
        _model(name).build_trainer(reference_model=object())


class _Capture:
    def __init__(self, **kwargs):
        self.options = kwargs


def test_bema_receives_supplied_anchor():
    elm = _model("bema_dpo")
    elm._model = elm._tokenizer = object()
    anchor = object()
    trainer = elm.build_trainer(trainer_class=_Capture, reference_model=anchor)
    assert trainer.options["reference_model"] is anchor


@pytest.mark.parametrize("name", ["minillm", "sdft", "rlvr", "nemo_gym"])
def test_optional_judge_reaches_trainer(name):
    elm = _model(name)
    elm._model = elm._tokenizer = object()
    judge = object()
    trainer = elm.build_trainer(trainer_class=_Capture, reward_model=judge)
    assert trainer.options["reward_funcs"] is judge


def test_input_loss_flag_enables_sft_masking():
    args = _model("sft", train_on_inputs=False).build_training_arguments()
    assert args.completion_only_loss and args.assistant_only_loss


def test_gdpo_multi_objective_aggregation_is_case_insensitive():
    decoupled = _model("gdpo", multi_objective_aggregation="NORMALIZE_THEN_SUM").build_training_arguments()
    assert decoupled.multi_objective_aggregation == "normalize_then_sum"
    assert decoupled.decouple_reward_normalization is True

    summed = _model("gdpo", multi_objective_aggregation="SUM_THEN_NORMALIZE").build_training_arguments()
    assert summed.multi_objective_aggregation == "sum_then_normalize"
    assert summed.decouple_reward_normalization is False

    with pytest.raises(ValueError, match="multi_objective_aggregation"):
        _model("gdpo", multi_objective_aggregation="unknown_mode").build_training_arguments()
