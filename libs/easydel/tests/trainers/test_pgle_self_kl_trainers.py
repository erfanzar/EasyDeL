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

"""Accelerator tests for zero-extra-HBM PGLE self-distillation and GRPO reference bypass."""

from __future__ import annotations

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from datasets import Dataset
from easydel.trainers.distillation_trainer import DistillationConfig, DistillationTrainer
from easydel.trainers.group_relative_policy_optimization import GRPOConfig, GRPOTrainer
from easydel.trainers.supervised_fine_tuning_trainer import SFTConfig, SFTTrainer
from jax.sharding import PartitionSpec


class _TinyTokenizer:
    """Minimal local tokenizer stub for self-contained trainer tests (zero Hub access)."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    pad_token = "<pad>"
    bos_token = "<bos>"
    eos_token = "<eos>"
    padding_side = "left"
    vocab_size = 128

    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            encoded = [self.encode(t) for t in text]
            max_len = max((len(row) for row in encoded), default=1)
            ids = [row + [self.pad_token_id] * (max_len - len(row)) for row in encoded]
            mask = [[1] * len(row) + [0] * (max_len - len(row)) for row in encoded]
            return {"input_ids": ids, "attention_mask": mask}
        ids = self.encode(text)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def encode(self, text, **kwargs):
        return [(ord(ch) % (self.vocab_size - 4)) + 3 for ch in str(text)] or [3]

    def decode(self, ids, **kwargs):
        return " ".join(str(int(i)) for i in ids)

    def batch_decode(self, sequences, **kwargs):
        return [self.decode(seq) for seq in sequences]


def _make_pgle_config(
    *,
    loop_mode: str = "expanded",
    loop_insert_layer: int | None = 4,
    loop_core_num_layers: int | None = 4,
    num_loop_iterations: int = 2,
    loop_freeze_base_trunk: bool = True,
) -> ed.Qwen3_5TextConfig:
    return ed.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_attention_separate_proj=True,
        attn_output_gate=True,
        mtp_num_hidden_layers=0,
        attn_mechanism="vanilla",
        attn_dtype=jnp.float32,
        kvdtype=jnp.float32,
        scan_layers=False,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        loop_mode=loop_mode,
        loop_insert_layer=loop_insert_layer,
        loop_core_num_layers=loop_core_num_layers,
        num_loop_iterations=num_loop_iterations,
        loop_use_iteration_embedding=True,
        loop_gate_type="channel",
        loop_zero_init_residual_proj=True,
        loop_freeze_base_trunk=loop_freeze_base_trunk,
    )


def _clone_base_from_pgle(pgle_model: ed.Qwen3_5ForCausalLM) -> ed.Qwen3_5ForCausalLM:
    """Create an unlooped base Qwen3.5 model with bit-identical base-trunk parameters."""
    base_cfg = _make_pgle_config(
        loop_mode="shared",
        loop_insert_layer=None,
        loop_core_num_layers=None,
        num_loop_iterations=1,
        loop_freeze_base_trunk=False,
    )
    base_model = ed.Qwen3_5ForCausalLM(
        base_cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(99),
    )
    _, pgle_params, _ = pgle_model.split_module(trainable_selector="parameters")
    b_gdef, b_params, b_other = base_model.split_module(trainable_selector="parameters")
    pgle_flat = pgle_params.flatten()
    matched = {k: jnp.copy(pgle_flat[k]) for k in b_params.flatten()}
    return base_model.merge_module(b_gdef, spx.State.from_flat(matched), b_other)


def _clone_pgle(src: ed.Qwen3_5ForCausalLM) -> ed.Qwen3_5ForCausalLM:
    """Create an independent PGLE model copy with bit-identical initial parameters."""
    dst = ed.Qwen3_5ForCausalLM(
        src.config,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(101),
    )
    _, src_params, _ = src.split_module(trainable_selector="parameters")
    d_gdef, _, d_other = dst.split_module(trainable_selector="parameters")
    copied = spx.State.from_flat({k: jnp.copy(v) for k, v in src_params.flatten().items()})
    return dst.merge_module(d_gdef, copied, d_other)


def _strip_collection(flat_key: str) -> str:
    return flat_key.split("/", 1)[-1]


@pytest.mark.parametrize("logits_chunk_size", [None, 4])
def test_distillation_self_distill_bypass_matches_explicit_base_teacher(tmp_path, logits_chunk_size: int | None):
    """DistillationTrainer(self_distill_bypass_loop_core=True) has teacher_state=None and matches explicit teacher."""
    pgle_cfg = _make_pgle_config(loop_freeze_base_trunk=True)
    student_bypass = ed.Qwen3_5ForCausalLM(
        pgle_cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(7),
    )
    student_explicit = _clone_pgle(student_bypass)
    base_teacher = _clone_base_from_pgle(student_bypass)

    rows = {
        "input_ids": [
            [3, 7, 11, 15, 19, 23, 27, 31],
            [4, 8, 12, 16, 20, 24, 28, 32],
            [5, 9, 13, 17, 21, 25, 29, 33],
            [6, 10, 14, 18, 22, 26, 30, 34],
        ],
        "attention_mask": [[1] * 8 for _ in range(4)],
    }
    ds = Dataset.from_dict(rows)

    common_cfg = dict(
        alpha=0.5,
        temperature=2.0,
        logits_chunk_size=logits_chunk_size,
        learning_rate=1e-2,
        total_batch_size=2,
        max_length=8,
        num_train_epochs=1,
        max_training_steps=4,
        optimizer="adamw",
        scheduler="none",
        use_wandb=False,
        do_last_save=False,
        performance_mode=False,
        disable_dropout=True,
        step_partition_spec=PartitionSpec(),
    )

    bypass_trainer = DistillationTrainer(
        arguments=DistillationConfig(
            self_distill_bypass_loop_core=True,
            save_directory=str(tmp_path / f"distill_bypass_{logits_chunk_size}"),
            **common_cfg,
        ),
        processing_class=_TinyTokenizer(),
        student_model=student_bypass,
        teacher_model=None,
        train_dataset=ds,
    )
    explicit_trainer = DistillationTrainer(
        arguments=DistillationConfig(
            self_distill_bypass_loop_core=False,
            save_directory=str(tmp_path / f"distill_explicit_{logits_chunk_size}"),
            **common_cfg,
        ),
        processing_class=_TinyTokenizer(),
        student_model=student_explicit,
        teacher_model=base_teacher,
        train_dataset=ds,
    )

    assert bypass_trainer.teacher_state is None
    assert explicit_trainer.teacher_state is not None

    # Verify trainer auto-honored model.trainable_selector (only core params in graphstate)
    gs_paths = {_strip_collection(k) for k in bypass_trainer.model_state.graphstate.flatten()}
    assert gs_paths and all(
        (".loop_core_layers." in p) or (".loop_gates." in p) or p.endswith(".loop_iter_embeddings") for p in gs_paths
    )
    initial_graphother = {k: np.asarray(v).copy() for k, v in bypass_trainer.model_state.graphother.flatten().items()}

    batch = {
        "input_ids": jnp.asarray(rows["input_ids"][:2], dtype=jnp.int32),
        "attention_mask": jnp.asarray(rows["attention_mask"][:2], dtype=jnp.int32),
        "labels": jnp.asarray(rows["input_ids"][:2], dtype=jnp.int32),
    }

    b_state = bypass_trainer.model_state
    e_state = explicit_trainer.model_state

    with jax.default_matmul_precision("highest"):
        for step_idx in range(3):
            b_state, b_metrics = bypass_trainer.sharded_training_step_function(
                b_state,
                batch,
                *bypass_trainer._train_shared_fn_extra_args,
                *bypass_trainer._train_shared_fn_static_args,
            )
            e_state, e_metrics = explicit_trainer.sharded_training_step_function(
                e_state,
                batch,
                *explicit_trainer._train_shared_fn_extra_args,
                *explicit_trainer._train_shared_fn_static_args,
            )
            b_kl = float(b_metrics.other_metrics["kl_loss"])
            e_kl = float(e_metrics.other_metrics["kl_loss"])
            if step_idx == 0:
                assert abs(b_kl) < 1e-5, f"Expected Step-0 self-KL ~ 0, got {b_kl}"
            else:
                assert b_kl > 1e-6, f"Expected Step-{step_idx} self-KL > 0 after core update, got {b_kl}"
            np.testing.assert_allclose(float(b_metrics.loss), float(e_metrics.loss), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(b_kl, e_kl, rtol=1e-4, atol=1e-4)

        # Eval step also matches explicit teacher at Step 3
        b_eval = bypass_trainer.sharded_evaluation_step_function(
            b_state,
            batch,
            *bypass_trainer._eval_shared_fn_extra_args,
            *bypass_trainer._eval_shared_fn_static_args,
        )
        e_eval = explicit_trainer.sharded_evaluation_step_function(
            e_state,
            batch,
            *explicit_trainer._eval_shared_fn_extra_args,
            *explicit_trainer._eval_shared_fn_static_args,
        )
        np.testing.assert_allclose(float(b_eval.loss), float(e_eval.loss), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(
            float(b_eval.other_metrics["kl_loss"]),
            float(e_eval.other_metrics["kl_loss"]),
            rtol=1e-4,
            atol=1e-4,
        )

    # Updated trainable core weights match explicit-teacher run; frozen trunk is untouched bit-for-bit
    for key, exp_val in e_state.graphstate.flatten().items():
        np.testing.assert_allclose(
            np.asarray(b_state.graphstate.flatten()[key]),
            np.asarray(exp_val),
            rtol=1e-4,
            atol=1e-4,
        )
    for key, orig_val in initial_graphother.items():
        np.testing.assert_array_equal(np.asarray(b_state.graphother.flatten()[key]), orig_val)


def test_distillation_self_distill_bypass_validation_errors(tmp_path):
    """self_distill_bypass_loop_core rejects invalid teacher/config combinations."""
    ds = Dataset.from_dict({"input_ids": [[3, 4, 5, 6]], "attention_mask": [[1, 1, 1, 1]]})
    cfg_args = DistillationConfig(
        self_distill_bypass_loop_core=True,
        total_batch_size=1,
        max_length=4,
        use_wandb=False,
        do_last_save=False,
        save_directory=str(tmp_path / "invalid_distill"),
    )
    frozen_student = ed.Qwen3_5ForCausalLM(
        _make_pgle_config(loop_freeze_base_trunk=True),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=spx.Rngs(1),
    )
    # 1. Passing both teacher_model and self_distill_bypass_loop_core=True raises ValueError
    with pytest.raises(ValueError, match="teacher_model"):
        DistillationTrainer(
            arguments=cfg_args,
            processing_class=_TinyTokenizer(),
            student_model=frozen_student,
            teacher_model=_clone_base_from_pgle(frozen_student),
            train_dataset=ds,
        )

    # 2. Student without loop_freeze_base_trunk=True raises ValueError
    unfrozen_student = ed.Qwen3_5ForCausalLM(
        _make_pgle_config(loop_freeze_base_trunk=False),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=spx.Rngs(2),
    )
    with pytest.raises(ValueError, match="loop_freeze_base_trunk"):
        DistillationTrainer(
            arguments=cfg_args,
            processing_class=_TinyTokenizer(),
            student_model=unfrozen_student,
            teacher_model=None,
            train_dataset=ds,
        )

    # 3. Non-expanded student raises ValueError
    base_student = _clone_base_from_pgle(frozen_student)
    with pytest.raises(ValueError, match="expanded"):
        DistillationTrainer(
            arguments=cfg_args,
            processing_class=_TinyTokenizer(),
            student_model=base_student,
            teacher_model=None,
            train_dataset=ds,
        )


def test_grpo_ref_bypass_loop_core_matches_explicit_ref_state(tmp_path):
    """GRPOTrainer(ref_bypass_loop_core=True) drops ref_state and matches explicit frozen reference logps/KL."""
    pgle_cfg = _make_pgle_config(loop_freeze_base_trunk=True)
    policy_bypass = ed.Qwen3_5ForCausalLM(
        pgle_cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(13),
    )
    policy_explicit = _clone_pgle(policy_bypass)

    prompt_rows = {
        "input_ids": [[3, 7, 11, 15], [4, 8, 12, 16]],
        "attention_mask": [[1, 1, 1, 1], [1, 1, 1, 1]],
    }
    grpo_ds = Dataset.from_dict(prompt_rows)

    def _dummy_reward(prompts, completions, **kwargs):
        return [1.0 for _ in completions]

    common_grpo = dict(
        beta=0.05,
        learning_rate=1e-2,
        num_generations=2,
        max_prompt_length=4,
        max_completion_length=4,
        total_batch_size=2,
        num_train_epochs=1,
        max_training_steps=4,
        optimizer="adamw",
        scheduler="none",
        use_wandb=False,
        do_last_save=False,
        performance_mode=False,
        disable_dropout=True,
        step_partition_spec=PartitionSpec(),
    )

    bypass_trainer = GRPOTrainer(
        arguments=GRPOConfig(
            ref_bypass_loop_core=True,
            save_directory=str(tmp_path / "grpo_bypass"),
            **common_grpo,
        ),
        model=policy_bypass,
        reward_funcs=_dummy_reward,
        train_dataset=grpo_ds,
        processing_class=_TinyTokenizer(),
    )
    explicit_trainer = GRPOTrainer(
        arguments=GRPOConfig(
            ref_bypass_loop_core=False,
            save_directory=str(tmp_path / "grpo_explicit"),
            **common_grpo,
        ),
        model=policy_explicit,
        reward_funcs=_dummy_reward,
        train_dataset=grpo_ds,
        processing_class=_TinyTokenizer(),
    )

    assert bypass_trainer.ref_state is None
    assert bypass_trainer.compute_refmodel_logps is not None
    assert explicit_trainer.ref_state is not None

    gs_paths = {_strip_collection(k) for k in bypass_trainer.model_state.graphstate.flatten()}
    assert gs_paths and all(
        (".loop_core_layers." in p) or (".loop_gates." in p) or p.endswith(".loop_iter_embeddings") for p in gs_paths
    )
    initial_graphother = {k: np.asarray(v).copy() for k, v in bypass_trainer.model_state.graphother.flatten().items()}

    prompt_ids = jnp.asarray([[3, 7, 11, 15], [4, 8, 12, 16]], dtype=jnp.int32)
    prompt_mask = jnp.ones_like(prompt_ids, dtype=jnp.int32)
    completion_ids = jnp.asarray(
        [[19, 23, 27, 31], [20, 24, 28, 32], [21, 25, 29, 33], [22, 26, 30, 34]],
        dtype=jnp.int32,
    )
    completion_mask = jnp.ones_like(completion_ids, dtype=jnp.int32)
    advantages = jnp.asarray([1.0, -1.0, 0.75, -0.75], dtype=jnp.float32)

    prompt_comp_ids = jnp.concatenate([prompt_ids.repeat(2, axis=0), completion_ids], axis=1)
    prompt_comp_mask = jnp.concatenate([prompt_mask.repeat(2, axis=0), completion_mask], axis=1)

    b_state = bypass_trainer.model_state
    e_state = explicit_trainer.model_state

    with jax.default_matmul_precision("highest"):
        for step_idx in range(3):
            b_ref_logps = bypass_trainer._call_compute_refmodel_logps(
                b_state.graphstate,
                b_state.graphother,
                prompt_comp_ids,
                prompt_comp_mask,
                {},
                prompt_length=4,
            )
            e_ref_logps = explicit_trainer._call_compute_refmodel_logps(
                explicit_trainer.ref_state.graphstate,
                explicit_trainer.ref_state.graphother,
                prompt_comp_ids,
                prompt_comp_mask,
                {},
                prompt_length=4,
            )
            np.testing.assert_allclose(np.asarray(b_ref_logps), np.asarray(e_ref_logps), rtol=1e-5, atol=1e-5)

            b_batch = {
                "prompt_ids": prompt_ids,
                "prompt_mask": prompt_mask,
                "completion_ids": completion_ids,
                "completion_mask": completion_mask,
                "advantages": advantages,
                "ref_per_token_logps": b_ref_logps,
                "num_items_in_batch": jnp.sum(completion_mask),
            }
            e_batch = {**b_batch, "ref_per_token_logps": e_ref_logps}

            b_state, b_metrics = bypass_trainer.sharded_training_step_function(
                b_state,
                b_batch,
                *bypass_trainer._train_shared_fn_static_args,
            )
            e_state, e_metrics = explicit_trainer.sharded_training_step_function(
                e_state,
                e_batch,
                *explicit_trainer._train_shared_fn_static_args,
            )
            b_kl = float(b_metrics.other_metrics["mean_kl"])
            e_kl = float(e_metrics.other_metrics["mean_kl"])
            if step_idx == 0:
                assert abs(b_kl) < 1e-5, f"Expected Step-0 GRPO KL ~ 0, got {b_kl}"
            else:
                assert b_kl > 1e-6, f"Expected Step-{step_idx} GRPO KL > 0 after core update, got {b_kl}"
            np.testing.assert_allclose(float(b_metrics.loss), float(e_metrics.loss), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(b_kl, e_kl, rtol=1e-4, atol=1e-4)

    for key, exp_val in e_state.graphstate.flatten().items():
        np.testing.assert_allclose(
            np.asarray(b_state.graphstate.flatten()[key]),
            np.asarray(exp_val),
            rtol=1e-4,
            atol=1e-4,
        )
    for key, orig_val in initial_graphother.items():
        np.testing.assert_array_equal(np.asarray(b_state.graphother.flatten()[key]), orig_val)


def test_grpo_ref_bypass_validation_errors(tmp_path):
    """ref_bypass_loop_core rejects sync_ref_model and non-frozen / non-expanded policies."""
    with pytest.raises(ValueError, match="sync_ref_model"):
        GRPOConfig(ref_bypass_loop_core=True, sync_ref_model=True)

    ds = Dataset.from_dict({"input_ids": [[3, 4, 5, 6]], "attention_mask": [[1, 1, 1, 1]]})
    cfg_args = GRPOConfig(
        ref_bypass_loop_core=True,
        beta=0.05,
        num_generations=2,
        max_prompt_length=4,
        max_completion_length=4,
        total_batch_size=1,
        use_wandb=False,
        do_last_save=False,
        save_directory=str(tmp_path / "invalid_grpo"),
    )

    def _dummy_reward(prompts, completions, **kwargs):
        return [1.0 for _ in completions]

    unfrozen_policy = ed.Qwen3_5ForCausalLM(
        _make_pgle_config(loop_freeze_base_trunk=False),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=spx.Rngs(3),
    )
    with pytest.raises(ValueError, match="loop_freeze_base_trunk"):
        GRPOTrainer(
            arguments=cfg_args,
            model=unfrozen_policy,
            reward_funcs=_dummy_reward,
            train_dataset=ds,
            processing_class=_TinyTokenizer(),
        )

    base_policy = _clone_base_from_pgle(unfrozen_policy)
    with pytest.raises(ValueError, match="expanded"):
        GRPOTrainer(
            arguments=cfg_args,
            model=base_policy,
            reward_funcs=_dummy_reward,
            train_dataset=ds,
            processing_class=_TinyTokenizer(),
        )


def test_sft_trainer_pgle_frozen_trunk_train_and_eval_step(tmp_path):
    """SFTTrainer honors model.trainable_selector for PGLE frozen trunk across train and eval steps."""
    pgle_cfg = _make_pgle_config(loop_freeze_base_trunk=True)
    student = ed.Qwen3_5ForCausalLM(
        pgle_cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(19),
    )

    rows = {
        "input_ids": [
            [3, 7, 11, 15, 19, 23, 27, 31],
            [4, 8, 12, 16, 20, 24, 28, 32],
            [5, 9, 13, 17, 21, 25, 29, 33],
            [6, 10, 14, 18, 22, 26, 30, 34],
        ],
        "attention_mask": [[1] * 8 for _ in range(4)],
    }
    ds = Dataset.from_dict(rows)

    trainer = SFTTrainer(
        arguments=SFTConfig(
            save_directory=str(tmp_path / "sft_pgle_frozen"),
            learning_rate=1e-2,
            total_batch_size=2,
            max_length=8,
            num_train_epochs=1,
            max_training_steps=4,
            optimizer="adamw",
            scheduler="none",
            use_wandb=False,
            do_last_save=False,
            performance_mode=False,
            step_partition_spec=PartitionSpec(),
        ),
        processing_class=_TinyTokenizer(),
        model=student,
        train_dataset=ds,
    )

    # Verify SFTTrainer honored PGLE model.trainable_selector instead of raw arguments.trainable_selector="parameters"
    gs_paths = {_strip_collection(k) for k in trainer.model_state.graphstate.flatten()}
    go_paths = {_strip_collection(k) for k in trainer.model_state.graphother.flatten()}
    assert gs_paths, "Trainable PGLE core graphstate must be non-empty"
    assert all(
        (".loop_core_layers." in p) or (".loop_gates." in p) or p.endswith(".loop_iter_embeddings") for p in gs_paths
    ), f"Base-trunk key leaked into SFTTrainer graphstate: {gs_paths}"
    assert any(".layers.0." in p for p in go_paths)
    assert any("embed_tokens" in p for p in go_paths)
    assert any("lm_head" in p for p in go_paths)
    assert trainer._eval_graphdef is not None

    initial_graphstate = {k: np.asarray(v).copy() for k, v in trainer.model_state.graphstate.flatten().items()}
    initial_graphother = {k: np.asarray(v).copy() for k, v in trainer.model_state.graphother.flatten().items()}

    batch = {
        "input_ids": jnp.asarray(rows["input_ids"][:2], dtype=jnp.int32),
        "attention_mask": jnp.asarray(rows["attention_mask"][:2], dtype=jnp.int32),
        "labels": jnp.asarray(rows["input_ids"][:2], dtype=jnp.int32),
    }

    state = trainer.model_state
    with jax.default_matmul_precision("highest"):
        for _ in range(2):
            state, metrics = trainer.sharded_training_step_function(
                state,
                batch,
                *trainer._train_shared_fn_static_args,
            )
            assert np.isfinite(float(metrics.loss))

        # Eval step exercises SFTTrainer._configure_eval_config_override's _eval_graphdef
        eval_metrics = trainer.sharded_evaluation_step_function(
            trainer._eval_state_for_compiled_step(state),
            batch,
            *trainer._eval_shared_fn_static_args,
        )
        assert np.isfinite(float(eval_metrics.loss))

    moved_core = sum(
        1
        for k, orig in initial_graphstate.items()
        if not np.array_equal(np.asarray(state.graphstate.flatten()[k]), orig)
    )
    assert moved_core > 0, "Expected trainable PGLE core weights to update during SFT"
    for k, orig in initial_graphother.items():
        np.testing.assert_array_equal(np.asarray(state.graphother.flatten()[k]), orig)
