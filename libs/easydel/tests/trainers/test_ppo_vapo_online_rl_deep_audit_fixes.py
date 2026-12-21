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

"""Regression tests for Iteration 3 deep RL audit fixes in PPO, VAPO, OnlineActorCritic, and eSurge rollout."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np
import optax
import pytest
import spectrax as spx
from easydel.infra.base_state import EasyDeLState
from easydel.trainers._shared.sequence_bucketing import bucket_right_padded_batch
from easydel.trainers.base_trainer import GenerationResults
from easydel.trainers.esurge_rollout.generation import generate_rollout_completions
from easydel.trainers.proximal_policy_optimization_trainer import PPOConfig, PPOTrainer
from easydel.trainers.proximal_policy_optimization_trainer._fn import ppo_step
from easydel.trainers.single_rollout_asynchronous_optimization_trainer import SAOConfig, SAOTrainer
from jax import numpy as jnp
from jax.sharding import PartitionSpec

VOCAB, HIDDEN, PROMPT = 5, 3, 2


class _TinyValueHead(spx.Module):
    def __init__(self, weight):
        self.weight = spx.Parameter(jnp.asarray(weight, dtype=jnp.float32))

    def forward(self, hidden_states):
        return hidden_states @ self.weight.value


class _TinyPolicy(spx.Module):
    def __init__(self, mesh, seed=0):
        rng = np.random.default_rng(seed)
        self.embed = spx.Parameter(jnp.asarray(rng.normal(size=(VOCAB, HIDDEN)), dtype=jnp.float32))
        self.head = spx.Parameter(jnp.asarray(rng.normal(size=(HIDDEN, VOCAB)), dtype=jnp.float32))
        self.value_head = _TinyValueHead(rng.normal(size=(HIDDEN, 1)))
        self.mesh = mesh

    def forward(self, input_ids, attention_mask, output_hidden_states=False, apply_lm_head=True):
        hidden = self.embed.value[input_ids]
        logits = hidden @ self.head.value
        return SimpleNamespace(logits=logits if apply_lm_head else None, last_hidden_state=hidden)


def test_vapo_token_level_loss_ga_invariance_includes_vf_loss_and_entropy():
    """With ``token_level_loss=True``, non-zero ``vf_coef`` and ``entropy_coef`` must stay GA-invariant."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("devices",))
    rng = np.random.default_rng(42)
    input_ids = jnp.array([[1, 2, 3, 4, 0], [0, 3, 1, 2, 4], [2, 2, 4, 1, 3], [4, 1, 0, 0, 2]], dtype=jnp.int32)
    # Deliberately unequal microbatch token counts (microbatch 0: 4 tokens, microbatch 1: 5 tokens).
    completion_mask = np.array([[1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=np.float32)
    positive = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    batch = {
        "input_ids": input_ids,
        "attention_mask": jnp.ones_like(input_ids),
        "completion_mask": jnp.asarray(completion_mask),
        "old_logps": jnp.asarray(rng.normal(size=(4, 3)), dtype=jnp.float32),
        "old_values": jnp.asarray(rng.normal(size=(4, 3)), dtype=jnp.float32),
        "advantages": jnp.asarray(rng.normal(size=(4, 3)), dtype=jnp.float32) * completion_mask,
        "returns": jnp.asarray(rng.normal(size=(4, 3)), dtype=jnp.float32),
        "positive_mask": jnp.asarray(positive),
        "num_items_in_batch": jnp.asarray(completion_mask.sum()),
        "num_positive_tokens": jnp.asarray((completion_mask * positive[:, None]).sum()),
    }

    leaves = {}
    for ga_steps in (1, 2):
        tx = optax.sgd(0.25)
        state = EasyDeLState.create(model=_TinyPolicy(mesh, seed=11))
        state = state.replace(tx=tx, opt_state=tx.init(state.graphstate))
        new_state, _ = ppo_step(
            state,
            batch,
            PROMPT,
            0.2,
            0.5,  # non-zero vf_coef!
            0.2,
            0.05,  # non-zero entropy_coef!
            None,
            partition_spec=PartitionSpec(),
            gradient_accumulation_steps=ga_steps,
            is_training=True,
            cliprange_high=0.28,
            token_level_loss=True,
            positive_nll_coef=0.1,
            value_pretrain_steps=0,
        )
        leaves[ga_steps] = {
            jax.tree_util.keystr(p): np.asarray(v) for p, v in jax.tree_util.tree_leaves_with_path(new_state.graphstate)
        }

    for key in leaves[1]:
        np.testing.assert_allclose(leaves[2][key], leaves[1][key], rtol=1e-5, atol=1e-5, err_msg=key)


def test_ppo_unscorable_nan_rows_metadata_forwarding_and_truncated_decoding_and_positive_mask():
    """PPO masks all-NaN unscorable rows, preserves unmasked text/lengths, forwards metadata, and excludes trunc from pos_mask."""
    trainer = object.__new__(PPOTrainer)
    trainer.arguments = PPOConfig(
        max_prompt_length=2,
        max_completion_length=3,
        kl_coef=0.0,
        mask_truncated_completions=True,
        positive_nll_coef=0.1,
        positive_reward_threshold=0.0,
        whiten_advantages=False,
    )
    trainer.ref_state = None
    trainer.train_is_conversational = False
    trainer.eval_is_conversational = False
    trainer._pad_token_id = 0
    trainer._eos_token_id = [2]
    trainer.processing_class = SimpleNamespace(
        pad_token_id=0,
        eos_token_id=2,
        decode=lambda row, skip_special_tokens=True: " ".join(str(int(t)) for t in row if int(t) != 0),
        batch_decode=lambda ids, skip_special_tokens=True: [
            " ".join(str(int(t)) for t in row if int(t) != 0) for row in ids
        ],
    )
    trainer._apply_user_data_collator = lambda b: b
    trainer._extract_reward_batch_sidechannels = lambda b: {}
    trainer._purify_batch = lambda b: b
    trainer._all_gather = lambda x: x
    trainer._log_training_generations_to_wandb = lambda **kw: None
    trainer.reward_weights = jnp.ones((1,), dtype=jnp.float32)
    trainer.reward_processing_classes = [None]
    trainer.reward_func_names = ["verifier"]

    captured = {}

    def verifier(
        *,
        prompts,
        prompt_texts,
        completions,
        finish_reason,
        truncated,
        completion_length,
        completion_ids,
    ):
        captured["prompt_texts"] = prompt_texts
        captured["completions"] = completions
        captured["finish_reason"] = finish_reason
        captured["truncated"] = truncated
        captured["completion_length"] = completion_length
        captured["completion_ids"] = completion_ids
        # Row 0: normal valid (+1.0); Row 1: truncated with partial (+1.0); Row 2: unscorable (None)!
        return [1.0, 1.0, None]

    trainer.reward_funcs = [verifier]
    prompt_ids = jnp.asarray([[1, 3], [1, 4], [1, 5]], dtype=jnp.int32)
    comp_ids = jnp.asarray([[6, 2, 0], [7, 8, 9], [6, 2, 0]], dtype=jnp.int32)
    comp_mask = jnp.asarray([[1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=jnp.int32)
    trainer.rollout = lambda **kw: GenerationResults(
        generation_results=None,
        prompt_ids=prompt_ids,
        prompt_mask=jnp.ones_like(prompt_ids),
        sequences=jnp.concatenate([prompt_ids, comp_ids], axis=1),
        completion_ids=comp_ids,
        completion_mask=comp_mask,
        decoded_prompts=["p0", "p1", "p2"],
        completion_prompts=["p0", "p1", "p2"],
        text=None,
        raw_text=None,
        finish_reason=["stop", "length", "stop"],
    )
    trainer._score_rollout_policy_and_values = lambda state, ids, mask, prompt_length=None: (
        jnp.zeros((3, 3), dtype=jnp.float32),
        jnp.zeros((3, 3), dtype=jnp.float32),
    )
    state = SimpleNamespace(step=jnp.asarray(1, dtype=jnp.int32))
    out_batch, metrics = trainer._preprocess_batch_input(
        state, {"input_ids": prompt_ids, "attention_mask": jnp.ones_like(prompt_ids)}, True
    )

    # Row 1 (truncated) MUST still decode non-empty text for reward callable, and metadata must arrive intact.
    assert captured["completions"][1] == "7 8 9"
    assert captured["finish_reason"] == ["stop", "length", "stop"]
    assert captured["truncated"] == [False, True, False]
    assert captured["completion_length"] == [2, 3, 2]
    assert captured["completion_ids"][1] == [7, 8, 9]
    assert captured["prompt_texts"] == ["p0", "p1", "p2"]

    # Row 0 kept; Row 1 (truncated) masked; Row 2 (unscorable None) masked out!
    np.testing.assert_array_equal(np.asarray(out_batch["completion_mask"]), [[1, 1, 0], [0, 0, 0], [0, 0, 0]])
    # positive_mask must include ONLY Row 0 (not truncated Row 1, not unscorable Row 2).
    np.testing.assert_array_equal(np.asarray(out_batch["positive_mask"]), [1.0, 0.0, 0.0])
    # completion_length logs true raw lengths (mean of [2, 3, 2] = 7/3), not masked zeros.
    assert metrics["completion_length"] == pytest.approx(7.0 / 3.0)
    assert metrics["score_mean"] == pytest.approx(1.0)


def test_online_rl_bucketing_slices_all_target_aligned_keys_and_preserves_bootstrap_value():
    """Dynamic bucketing slices all OnlineActorCritic target keys together and preserves explicit bootstrap_value."""
    # Dynamic sequence bucketing on an OnlineActorCritic batch (seq_w=16, target_w=15).
    batch = {
        "input_ids": jnp.ones((2, 16), dtype=jnp.int32),
        "attention_mask": jnp.asarray([[1] * 6 + [0] * 10, [1] * 5 + [0] * 11], dtype=jnp.int32),
        "action_mask": jnp.asarray([[0, 0, 1, 1, 1] + [0] * 10, [0, 0, 1, 1] + [0] * 11], dtype=jnp.float32),
        "behavior_logps": jnp.zeros((2, 15), dtype=jnp.float32),
        "old_values": jnp.zeros((2, 15), dtype=jnp.float32),
        "critic_returns": jnp.zeros((2, 15), dtype=jnp.float32),
        "advantages": jnp.zeros((2, 15), dtype=jnp.float32),
        "rewards": jnp.zeros((2, 15), dtype=jnp.float32),
        "done_mask": jnp.zeros((2, 15), dtype=jnp.float32),
    }
    bucketed, new_w = bucket_right_padded_batch(batch, sequence_length_buckets=(8, 16), alignment=1, pad_token_id=0)
    assert new_w == 8
    assert bucketed["input_ids"].shape == (2, 8)
    for target_key in ("action_mask", "behavior_logps", "old_values", "critic_returns", "advantages", "rewards", "done_mask"):
        assert bucketed[target_key].shape == (2, 7), f"{target_key} was not sliced to target width 7!"

    # Omitting done_mask when bootstrap_value is provided must NOT zero out bootstrap_value!
    trainer = object.__new__(SAOTrainer)
    trainer.arguments = SAOConfig(gamma=0.9, lam=0.0, policy_gae_mode="fixed", whiten_advantages=False, kl_coef=0.0)
    trainer.critic_state = SimpleNamespace(graphstate=None, graphother=None)
    trainer.compute_critic_values = lambda *a, **kw: jnp.zeros((1, 3), dtype=jnp.float32)
    trainer.compute_actor_logps_full = lambda *a, **kw: jnp.zeros((1, 3), dtype=jnp.float32)
    provider = {
        "input_ids": jnp.asarray([[1, 2, 3, 4]], dtype=jnp.int32),
        "attention_mask": jnp.ones((1, 4), dtype=jnp.int32),
        "action_mask": jnp.asarray([[0, 1, 1]], dtype=jnp.float32),
        "behavior_logps": jnp.zeros((1, 3), dtype=jnp.float32),
        "rewards": jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float32),
        "bootstrap_value": jnp.asarray([10.0], dtype=jnp.float32),
    }
    out = trainer._normalize_provider_batch(provider, scoring_state=None, is_train=True)
    # With V=0, r=0, gamma=0.9, lam=0, bootstrap_value=10 -> last action advantage must be 0.9 * 10 = 9.0 (NOT 0.0!).
    assert float(out["advantages"][0, 2]) == pytest.approx(9.0, abs=1e-5)


@pytest.mark.cpu_ok
def test_esurge_rollout_prefers_completion_only_text_over_generation_results():
    """``generate_rollout_completions`` prefers completion-only ``results.text`` over ``results.generation_results``."""
    trainer = SimpleNamespace(
        rollout=lambda **kw: SimpleNamespace(
            generation_results=["PROMPT: answer"],
            text=["answer"],
            prompt_ids=[[1, 2]],
            sequences=[[1, 2, 3]],
        )
    )
    rows = generate_rollout_completions(trainer, ["PROMPT: "])
    assert rows[0]["text"] == "answer"
