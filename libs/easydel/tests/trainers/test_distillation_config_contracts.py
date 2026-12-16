"""Host-side validation of distillation loss and rollout choices."""

import pytest
from easydel.trainers.distillation_trainer import DistillationConfig
from easydel.trainers.gold_trainer import GOLDConfig
from easydel.trainers.on_policy_distillation_trainer import OnPolicyDistillationConfig, OnPolicyDistillationTrainer
from easydel.trainers.sdft_trainer import SDFTConfig, SDFTTrainer, SelfDistillationConfig, SelfDistillationTrainer
from easydel.trainers.self_distillation_policy_optimization import SDPOConfig, SDPOTrainer
from easydel.trainers.sparse_distillation_trainer import SparseDistillationConfig
from easydel.trainers.speculative_decoding_trainer import SpeculativeDecodingConfig
from easydel.trainers.ssd_trainer import SSDConfig

pytestmark = pytest.mark.cpu_ok


@pytest.mark.parametrize("cls", [DistillationConfig, GOLDConfig, OnPolicyDistillationConfig])
def test_distillation_requires_tail_for_single_token_support(cls):
    with pytest.raises(ValueError, match="loss_add_tail"):
        cls(loss_top_k=1)
    assert cls(loss_top_k=1, loss_add_tail=True).loss_top_k == 1


@pytest.mark.parametrize("cls", [SDPOConfig, SDFTConfig, SelfDistillationConfig])
def test_sdpo_reserves_teacher_budget_for_rollout_and_requires_tail(cls):
    config = cls(max_prompt_length=256, max_completion_length=128, max_feedback_length=96, max_length=384)
    assert config.generation_max_new_tokens == config.max_completion_length == 32
    assert (config.generation_temperature, config.generation_top_k, config.generation_top_p) == (1, 0, 1)
    with pytest.raises(ValueError, match="distillation_add_tail"):
        cls(distillation_topk=1)
    assert cls(distillation_topk=1, distillation_add_tail=True).full_logit_distillation


@pytest.mark.parametrize(
    "kwargs",
    [
        {"generation_top_k": 8},
        {"temperature": 0.8},
        {"generation_extra_kwargs": {"top_p": 0.9}},
        {"generation_config_overrides": {"do_sample": False}},
        {"presence_penalty": 0.25},
    ],
)
def test_sampled_policy_matches_scored_policy(kwargs):
    with pytest.raises(ValueError, match="Sampled SDPO"):
        SDPOConfig(**kwargs)
    assert SDPOConfig(full_logit_distillation=True, **kwargs).full_logit_distillation


@pytest.mark.parametrize("kwargs", [{"steps_per_generation": 2}, {"num_iterations": 2}, {"ref_bypass_loop_core": True}])
def test_sdpo_refuses_unavailable_rollout_paths(kwargs):
    with pytest.raises(ValueError, match="SDPO"):
        SDPOConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [{"generation_num_return_sequences": 2}, {"generation_extra_kwargs": {"n": 2}}])
def test_ssd_rejects_multiple_samples(kwargs):
    with pytest.raises(ValueError, match="SSD"):
        SSDConfig(**kwargs)


@pytest.mark.parametrize("name,value", [("loss_top_k", 4), ("beta", 0), ("beta", 1), ("cakld_gamma", 0.8)])
def test_sparse_and_trust_region_refuse_unused_selectors(name, value):
    with pytest.raises(ValueError, match=name):
        SparseDistillationConfig(**{name: value})
    with pytest.raises(ValueError, match=name):
        OnPolicyDistillationConfig(distillation_mode="trust_region", **{name: value})


@pytest.mark.parametrize("cls", [SparseDistillationConfig, OnPolicyDistillationConfig])
@pytest.mark.parametrize("name", ["hidden_state_loss_weight", "attention_loss_weight", "mtp_distillation"])
def test_rollout_kd_rejects_offline_objectives(cls, name):
    with pytest.raises(ValueError, match=name):
        cls(**{name: 1})


@pytest.mark.parametrize(
    "config_cls,trainer_cls", [(SDFTConfig, SDFTTrainer), (SelfDistillationConfig, SelfDistillationTrainer)]
)
def test_default_teacher_context_consumes_demonstration_and_resets(monkeypatch, config_cls, trainer_cls):
    def initialize(self, *, arguments, feedback_func, **kwargs):
        self.arguments = arguments
        self.feedback_func = feedback_func

    def preprocess(self, *, state, batch, is_train):
        if self._uses_rich_feedback:
            return self._get_rich_feedback(["question"], ["output"], [0.0]), {}
        return [], {}

    monkeypatch.setattr(SDPOTrainer, "__init__", initialize)
    monkeypatch.setattr(SDPOTrainer, "_preprocess_batch_input", preprocess)
    trainer = trainer_cls(config_cls(), model=None)
    for demo in ("first demonstration", "second demonstration"):
        result, _ = trainer._preprocess_batch_input(None, {"privileged_context": [demo]}, is_train=True)
        assert "question" in result[0] and demo in result[0]
    assert trainer._preprocess_batch_input(None, {}, is_train=True)[0] == []


@pytest.mark.parametrize(
    "setting", [{"allowed_token_ids": [1, 2]}, {"logit_bias": {1: 2}}, {"bad_words": ["b"]}, {"min_tokens": 5}]
)
def test_sampled_objectives_refuse_changes_to_token_support(setting):
    with pytest.raises(ValueError, match="Sampled SDPO"):
        SDPOConfig(generation_extra_kwargs=setting)
    with pytest.raises(ValueError, match="untruncated"):
        OnPolicyDistillationConfig(distillation_mode="trust_region", generation_extra_kwargs=setting)


def test_trust_region_rollout_uses_scored_sampling_temperature():
    class CapturedSampling(Exception):
        pass

    trainer = object.__new__(OnPolicyDistillationTrainer)
    trainer.arguments = OnPolicyDistillationConfig(
        distillation_mode="trust_region",
        generation_temperature=0.8,
        generation_extra_kwargs={"temperature": 0.9},
        generation_config_overrides={"temperature": 1.5},
    )

    def capture_sampling(**kwargs):
        params = trainer.resolve_rollout_sampling_params(config_overrides=kwargs.get("config_overrides"))
        raise CapturedSampling(params)

    trainer.rollout = capture_sampling
    trainer._purify_batch = lambda batch: batch
    trainer._apply_user_data_collator = lambda batch: batch
    with pytest.raises(CapturedSampling) as exc:
        trainer._preprocess_batch_input(None, {"input_ids": [[1]], "attention_mask": [[1]]}, is_train=False)
    params = exc.value.args[0]
    assert params.temperature == trainer.arguments.trust_region_sampling_temperature == 1.5
    assert (params.top_p, params.top_k) == (1, 0)


@pytest.mark.parametrize("cls", [DistillationConfig, GOLDConfig, SpeculativeDecodingConfig])
def test_train_on_inputs_exclusion_preserves_explicit_completion_only_choice(cls):
    config = cls(train_on_inputs=False)
    assert config.completion_only_loss is True
    assert config.assistant_only_loss is True
    with pytest.raises(ValueError, match="completion_only_loss"):
        cls(train_on_inputs=False, completion_only_loss=False)


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), 0.0])
def test_sdpo_requires_finite_positive_importance_cap(cap):
    with pytest.raises(ValueError, match="distillation_is_clip"):
        SDPOConfig(distillation_is_clip=cap)


def test_distillation_logging_honors_project_and_group_without_rollout_credentials(monkeypatch):
    from types import SimpleNamespace
    from uuid import uuid4

    from easydel.trainers import training_configurations

    monkeypatch.setattr(training_configurations, "wandb", SimpleNamespace(init=lambda **kwargs: kwargs))
    credential = uuid4().hex
    args = DistillationConfig(
        wandb_project="distill",
        wandb_run_group="trial",
        esurge_distributed_auth_token=credential,
        model_parameters={"runtime": [{"distributed_auth_token": credential, "enabled": True}]},
    )
    args.use_wandb = True
    args.can_log_metrics = True
    payload = args.get_wandb_init()
    assert payload["project"] == "distill" and payload["group"] == "trial"
    assert credential not in repr(payload)
    assert payload["config"]["model_parameters"] == {"runtime": [{"enabled": True}]}
    assert args.to_dict()["esurge_distributed_auth_token"] == credential
