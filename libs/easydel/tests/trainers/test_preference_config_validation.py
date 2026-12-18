"""Configuration and data guards for online and offline preference training."""

from types import SimpleNamespace

import pytest
from easydel.trainers.direct_preference_optimization_trainer import DPOConfig
from easydel.trainers.kto_trainer._fn import _build_kl_batch
from easydel.trainers.nash_md_trainer import NashMDConfig
from easydel.trainers.online_dpo_trainer import OnlineDPOConfig
from easydel.trainers.tpo_trainer import TPOConfig
from easydel.trainers.tpo_trainer._fn import tpo_concatenated_forward
from easydel.trainers.xpo_trainer import XPOConfig

pytestmark = pytest.mark.cpu_ok


@pytest.mark.parametrize("config", [XPOConfig, NashMDConfig])
@pytest.mark.parametrize(
    "overrides",
    [
        {"num_iterations": 2},
        {"steps_per_generation": 2},
        {"generation_batch_size": 4, "total_batch_size": 2},
        {"mask_truncated_completions": True},
        {"top_entropy_quantile": 0.5},
    ],
)
def test_sequence_pair_objectives_reject_incompatible_group_controls(config, overrides):
    with pytest.raises(ValueError, match="Online pairwise"):
        config(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"temperature": 0.7},
        {"generation_top_k": 1},
        {"top_p": 0.95},
        {"generation_extra_kwargs": {"temperature": 2}},
        {"generation_do_sample": False},
        {"repetition_penalty": 1.1},
        {"generation_config_overrides": {"temperature": 0.7}},
        {"generation_config_overrides": {"top_p": 0.9}},
        {"generation_config_overrides": {"top_k": 10}},
        {"generation_config_overrides": {"min_p": 0.05}},
        {"generation_config_overrides": {"do_sample": False}},
        {"generation_config_overrides": {"typical_p": 0.9}},
        {"generation_config_overrides": {"no_repeat_ngram_size": 3}},
        {"generation_config_overrides": {"min_new_tokens": 4}},
    ],
)
def test_nash_md_requires_unwarped_policy_draws(overrides):
    with pytest.raises(ValueError, match="on-policy"):
        NashMDConfig(**overrides)


def test_nash_md_default_disables_implicit_rollout_warpers():
    cfg = NashMDConfig()
    assert (cfg.generation_temperature, cfg.generation_top_k, cfg.generation_top_p) == (1, 0, 1)
    assert cfg.generation_do_sample
    neutral = NashMDConfig(
        generation_config_overrides={"temperature": 1.0, "top_p": 1.0, "top_k": 0, "do_sample": True, "typical_p": 1.0}
    )
    assert neutral.generation_config_overrides["temperature"] == 1.0


@pytest.mark.parametrize("beta", [0.0, -0.5, [0.1, 0.0], [], float("nan")])
def test_xpo_ipo_requires_positive_beta_for_entire_schedule(beta):
    with pytest.raises(ValueError, match="beta"):
        XPOConfig(loss_type="ipo", beta=beta)
    assert XPOConfig(loss_type="sigmoid", beta=0.0).beta == 0.0


@pytest.mark.parametrize("config", [DPOConfig, OnlineDPOConfig])
@pytest.mark.parametrize("value", [-0.1, 0.5, 1.1, float("nan")])
def test_sigmoid_label_smoothing_cannot_reverse_pair(config, value):
    with pytest.raises(ValueError, match="label_smoothing"):
        config(loss_type=("sft", "sigmoid"), label_smoothing=value)


@pytest.mark.parametrize("tau", [-0.1, 0.0, float("nan")])
def test_discopop_requires_positive_temperature(tau):
    with pytest.raises(ValueError, match="discopop_tau"):
        DPOConfig(loss_type="discopop", discopop_tau=tau)


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_weighting": True},
        {"loss_weights": [0.5]},
        {"ld_alpha": 0.5},
        {"f_divergence_type": "forward_kl"},
        {"rpo_alpha": 0.2},
        {"sync_ref_model": True},
    ],
)
def test_tpo_rejects_unsupported_dpo_controls(overrides):
    with pytest.raises(ValueError, match="TPO does not support"):
        TPOConfig(**overrides)


def test_tpo_requires_gold_when_enabled():
    with pytest.raises(ValueError, match="reference_input_ids"):
        tpo_concatenated_forward(None, {}, False, -100, 0, tpo_alpha=1)


def test_kto_requires_distinct_rows_for_mismatched_completions():
    with pytest.raises(ValueError, match="at least two rows"):
        _build_kl_batch({"prompt_input_ids": SimpleNamespace(shape=(1, 2))})
