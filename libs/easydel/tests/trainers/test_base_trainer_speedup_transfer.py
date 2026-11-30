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

"""Contract tests verifying that rollout, bucketing, and detokenize speedups live in
``BaseTrainer`` and ``eSurge`` and transfer uniformly to every trainer in EasyDeL.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from easydel.inference.esurge.engine.output_pipeline import OutputPipeline
from easydel.inference.esurge.engine.registry import RequestRecord, RequestRegistry
from easydel.inference.esurge.engine_types import EngineCoreOutput, EngineCoreOutputs, FinishReason
from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput
from easydel.inference.sampling_params import SamplingParams
from easydel.trainers._shared.sequence_bucketing import (
    bucket_right_padded_batch,
    normalize_sequence_length_buckets,
)
from easydel.trainers.agent_flow_trainer import AgentFlowConfig, AgentFlowTrainer
from easydel.trainers.agent_flow_trainer.agent_flow_trainer import AgentFlowEpisode
from easydel.trainers.direct_preference_optimization_trainer import DPOConfig
from easydel.trainers.generalized_knowledge_distillation_trainer import GKDConfig
from easydel.trainers.group_relative_policy_optimization import GRPOConfig
from easydel.trainers.group_sequence_policy_optimization import GSPOConfig
from easydel.trainers.on_policy_distillation_trainer import OnPolicyDistillationConfig
from easydel.trainers.online_dpo_trainer import OnlineDPOConfig
from easydel.trainers.proximal_policy_optimization_trainer import PPOConfig
from easydel.trainers.seq_kd_trainer import SeqKDConfig
from easydel.trainers.supervised_fine_tuning_trainer import SFTConfig
from easydel.trainers.trainer import Trainer
from easydel.trainers.training_configurations import TrainingArguments
from easydel.workers.esurge.pipeline import DetokenizerResult

pytestmark = pytest.mark.cpu_ok


class _StubBaseTrainer(Trainer):
    """Lightweight concrete Trainer instance exercising inherited BaseTrainer methods without model init."""

    def __init__(self, arguments: TrainingArguments, *, mesh_shape: dict[str, int] | None = None, pad_id: int = 0):
        self.arguments = arguments
        self._model = SimpleNamespace(mesh=SimpleNamespace(shape=mesh_shape) if mesh_shape is not None else None)
        self._pad_token_id = pad_id
        self._has_buckets = False
        self._last_dynamic_bucket_seq_length = None
        self.processing_class = None
        self.tokenizer = None
        self.model_state = None


class _FakeDetokenizer:
    """Counting detokenizer double verifying when decode_batch is invoked."""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []
        self.resets: list[str] = []

    def decode_batch(self, requests: list[dict]) -> list[DetokenizerResult]:
        self.calls.append(list(requests))
        results: list[DetokenizerResult] = []
        for req in requests:
            delta = req["tokens_delta"]
            text = " ".join(f"t{tok}" for tok in delta)
            total_tokens = int(req["token_offset"]) + len(delta)
            results.append(
                DetokenizerResult(
                    accumulated_text=None,
                    delta_text=text,
                    last_decoded_index=total_tokens,
                    finished=bool(req["finished"]),
                )
            )
        return results

    def reset(self, request_id: str) -> None:
        self.resets.append(request_id)


def test_training_arguments_bucketing_inherited_by_all_trainer_configs():
    """Every trainer config inherits dynamic_sequence_buckets and sequence_length_buckets."""
    for cfg_cls in (
        TrainingArguments,
        SFTConfig,
        DPOConfig,
        GRPOConfig,
        GSPOConfig,
        PPOConfig,
        OnlineDPOConfig,
        GKDConfig,
        OnPolicyDistillationConfig,
        SeqKDConfig,
        AgentFlowConfig,
    ):
        cfg = cfg_cls(
            dynamic_sequence_buckets=True,
            sequence_length_buckets="16384, 4096, 8192, 8192",
            esurge_sharding_axis_dims="1,-1,1,1,4,1",
        )
        assert cfg.dynamic_sequence_buckets is True
        assert cfg.sequence_length_buckets == (4096, 8192, 16384)
        assert cfg.esurge_sharding_axis_dims == (1, -1, 1, 1, 4, 1)


def test_normalize_sequence_length_buckets_validation():
    assert normalize_sequence_length_buckets(None) is None
    assert normalize_sequence_length_buckets([32768, 8192, 16384, 8192]) == (8192, 16384, 32768)
    assert normalize_sequence_length_buckets("(4096, 8192)") == (4096, 8192)
    with pytest.raises(ValueError):
        normalize_sequence_length_buckets([])
    with pytest.raises(ValueError):
        normalize_sequence_length_buckets([0, 4096])
    with pytest.raises(ValueError):
        normalize_sequence_length_buckets([True, 4096])


def test_base_trainer_supports_and_aligns_dynamic_buckets():
    # Disabled by default
    t_off = _StubBaseTrainer(TrainingArguments(dynamic_sequence_buckets=False))
    assert t_off.supports_dynamic_sequence_buckets() is False
    assert t_off.resolve_dynamic_sequence_widths(
        prompt_width=256,
        max_comp_width=16128,
        max_observed_comp_len=100,
        sync_multihost=False,
    ) == (256, 16128)

    # Enabled with automatic power-of-two ladder
    t_on = _StubBaseTrainer(TrainingArguments(dynamic_sequence_buckets=True))
    assert t_on.supports_dynamic_sequence_buckets() is True
    assert t_on.resolve_dynamic_sequence_widths(
        prompt_width=4096,
        max_comp_width=61440,
        max_observed_comp_len=5000,
        sync_multihost=False,
    ) == (4096, 12288)  # total = 16384

    # Disabled automatically for dr_grpo
    t_dr = _StubBaseTrainer(GRPOConfig(dynamic_sequence_buckets=True, loss_type="dr_grpo"))
    assert t_dr.supports_dynamic_sequence_buckets() is False

    # Disabled automatically when static dataloader multi-bucketing is active
    t_static = _StubBaseTrainer(TrainingArguments(dynamic_sequence_buckets=True))
    t_static._has_buckets = True
    assert t_static.supports_dynamic_sequence_buckets() is False

    # Sequence-parallel alignment respected automatically
    t_sp = _StubBaseTrainer(
        TrainingArguments(dynamic_sequence_buckets=True, sequence_length_buckets=(1000, 4096)),
        mesh_shape={"pp": 1, "dp": 1, "fsdp": 1, "ep": 1, "tp": 1, "sp": 16},
    )
    assert t_sp.dynamic_sequence_alignment() == 16
    assert t_sp.resolve_dynamic_sequence_length(max_length=4096, max_observed_len=900, sync_multihost=False) == 1008


def test_bucket_right_padded_batch_all_three_layouts():
    # Layout 1: RL prompt + completion batch (GRPO/GSPO/AgentFlow/SSD)
    rl_batch = {
        "prompt_ids": np.ones((2, 256), dtype=np.int32),
        "prompt_mask": np.ones((2, 256), dtype=np.int32),
        "completion_ids": np.ones((2, 1792), dtype=np.int32),
        "completion_mask": np.concatenate(
            [np.ones((2, 120), dtype=np.int32), np.zeros((2, 1672), dtype=np.int32)],
            axis=1,
        ),
        "completion_attention_mask": np.concatenate(
            [np.ones((2, 200), dtype=np.int32), np.zeros((2, 1592), dtype=np.int32)],
            axis=1,
        ),
        "old_per_token_logps": np.zeros((2, 1792), dtype=np.float32),
        "advantages": np.array([1.0, -1.0], dtype=np.float32),
    }
    bucketed_rl, eff_rl = bucket_right_padded_batch(rl_batch, sync_multihost=False)
    # prompt=256 + obs_comp=200 => 456 -> next power of two is 512 => comp=256
    assert eff_rl == 512
    assert bucketed_rl["prompt_ids"].shape == (2, 256)
    assert bucketed_rl["completion_ids"].shape == (2, 256)
    assert bucketed_rl["completion_mask"].shape == (2, 256)
    assert bucketed_rl["completion_attention_mask"].shape == (2, 256)
    assert bucketed_rl["old_per_token_logps"].shape == (2, 256)
    assert bucketed_rl["advantages"].shape == (2,)

    # Layout 2: Paired preference batch (DPO/ORPO/CPO/BCO/KTO)
    pref_batch = {
        "prompt_input_ids": np.ones((2, 128), dtype=np.int32),  # left-padded, untouched
        "chosen_input_ids": np.ones((2, 2048), dtype=np.int32),
        "chosen_attention_mask": np.concatenate(
            [np.ones((2, 180), dtype=np.int32), np.zeros((2, 1868), dtype=np.int32)],
            axis=1,
        ),
        "chosen_labels": np.concatenate(
            [np.ones((2, 180), dtype=np.int32), np.full((2, 1868), -100, dtype=np.int32)],
            axis=1,
        ),
        "rejected_input_ids": np.ones((2, 2048), dtype=np.int32),
        "rejected_attention_mask": np.concatenate(
            [np.ones((2, 310), dtype=np.int32), np.zeros((2, 1738), dtype=np.int32)],
            axis=1,
        ),
        "rejected_labels": np.concatenate(
            [np.ones((2, 310), dtype=np.int32), np.full((2, 1738), -100, dtype=np.int32)],
            axis=1,
        ),
    }
    bucketed_pref, eff_pref = bucket_right_padded_batch(pref_batch, sync_multihost=False)
    assert eff_pref == 512
    assert bucketed_pref["prompt_input_ids"].shape == (2, 128)
    assert bucketed_pref["chosen_input_ids"].shape == (2, 512)
    assert bucketed_pref["rejected_input_ids"].shape == (2, 512)
    assert bucketed_pref["chosen_labels"].shape == (2, 512)

    # Layout 3a: Standard SFT / Distillation right-padded batch
    sft_batch = {
        "input_ids": np.ones((2, 4096), dtype=np.int32),
        "attention_mask": np.concatenate(
            [np.ones((2, 600), dtype=np.int32), np.zeros((2, 3496), dtype=np.int32)],
            axis=1,
        ),
        "labels": np.concatenate(
            [np.ones((2, 600), dtype=np.int32), np.full((2, 3496), -100, dtype=np.int32)],
            axis=1,
        ),
    }
    bucketed_sft, eff_sft = bucket_right_padded_batch(sft_batch, sync_multihost=False)
    assert eff_sft == 1024
    assert bucketed_sft["input_ids"].shape == (2, 1024)
    assert bucketed_sft["attention_mask"].shape == (2, 1024)
    assert bucketed_sft["labels"].shape == (2, 1024)

    # Safety: Left-padded causal batch is NEVER truncated
    left_padded = {
        "input_ids": np.ones((2, 1024), dtype=np.int32),
        "attention_mask": np.concatenate(
            [np.zeros((2, 800), dtype=np.int32), np.ones((2, 224), dtype=np.int32)],
            axis=1,
        ),
    }
    untouched, eff_left = bucket_right_padded_batch(left_padded, sync_multihost=False)
    assert eff_left is None
    assert untouched["input_ids"].shape == (2, 1024)

    # Safety: Non-ignored label in tail blocks trimming
    unsafe_labels = dict(sft_batch)
    unsafe_labels["labels"] = np.ones((2, 4096), dtype=np.int32)
    untouched_lbl, eff_lbl = bucket_right_padded_batch(unsafe_labels, sync_multihost=False)
    assert eff_lbl is None
    assert untouched_lbl["input_ids"].shape == (2, 4096)

    # Layout 3b: PPO combined batch (input_ids=P+C, completion_mask/advantages/returns=C)
    ppo_batch = {
        "input_ids": np.ones((2, 2048), dtype=np.int32),  # P=256, C=1792
        "attention_mask": np.concatenate(
            [np.ones((2, 256 + 150), dtype=np.int32), np.zeros((2, 1792 - 150), dtype=np.int32)],
            axis=1,
        ),
        "completion_mask": np.concatenate(
            [np.ones((2, 150), dtype=np.int32), np.zeros((2, 1792 - 150), dtype=np.int32)],
            axis=1,
        ),
        "advantages": np.zeros((2, 1792), dtype=np.float32),
        "returns": np.zeros((2, 1792), dtype=np.float32),
        "old_values": np.zeros((2, 1792), dtype=np.float32),
        "old_logps": np.zeros((2, 1792), dtype=np.float32),
    }
    bucketed_ppo, eff_ppo = bucket_right_padded_batch(ppo_batch, sync_multihost=False)
    assert eff_ppo == 512
    assert bucketed_ppo["input_ids"].shape == (2, 512)
    assert bucketed_ppo["attention_mask"].shape == (2, 512)
    assert bucketed_ppo["completion_mask"].shape == (2, 256)
    assert bucketed_ppo["advantages"].shape == (2, 256)
    assert bucketed_ppo["old_values"].shape == (2, 256)


def test_base_trainer_generate_via_esurge_auto_buckets_and_uses_hooks():
    """BaseTrainer._generate_via_esurge uses get_rollout_esurge, should_detokenize_rollout, and dynamic bucketing."""
    args = GRPOConfig(
        max_prompt_length=256,
        max_completion_length=16128,
        dynamic_sequence_buckets=True,
        esurge_sharding_axis_dims=(1, -1, 1, 1, 4, 1),
    )

    captured: dict[str, object] = {}

    class _FakeEngine:
        def generate(self, *, prompts, sampling_params, use_tqdm, prompt_token_ids):
            captured["sampling_params"] = sampling_params
            return [
                RequestOutput(
                    request_id=f"req-{idx}",
                    prompt=p,
                    prompt_token_ids=list(prompt_token_ids[idx]),
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text="",
                            token_ids=[10, 11, 12],
                            logprobs=[{10: -0.1}, {11: -0.2}, {12: -0.3}],
                            finish_reason="stop",
                        )
                    ],
                    finished=True,
                )
                for idx, p in enumerate(prompts)
            ]

    class _CustomRolloutTrainer(_StubBaseTrainer):
        def should_detokenize_rollout(self, sampling_params):
            return False

        def get_rollout_esurge(
            self, *, state=None, processor=None, prompt_len=None, max_new_tokens=None, extra_kwargs=None
        ):
            captured["esurge_kwargs"] = self.build_rollout_esurge_kwargs(
                processor=processor,
                prompt_len=prompt_len,
                max_new_tokens=max_new_tokens,
                extra_kwargs=extra_kwargs,
            )
            return _FakeEngine()

        def maybe_release_generation_runtime(self, results, **_kwargs):
            return results

    trainer = _CustomRolloutTrainer(args)
    state = SimpleNamespace(model=SimpleNamespace(mesh=None))
    prompt_ids = np.ones((2, 256), dtype=np.int32)
    prompt_mask = np.ones((2, 256), dtype=np.int32)

    results = trainer.rollout(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        prompts=["p0", "p1"],
        state=state,
        use_esurge=True,
    )

    # 1. Hook get_rollout_esurge propagated esurge_sharding_axis_dims
    assert captured["esurge_kwargs"]["sharding_axis_dims"] == (1, -1, 1, 1, 4, 1)
    # 2. Hook should_detokenize_rollout applied detokenize=False and logprobs=0
    assert captured["sampling_params"].detokenize is False
    assert captured["sampling_params"].logprobs == 0
    # 3. Dynamic bucketing snapped 256 + 3 -> total=512 => comp_width=256 (not 16128!)
    assert results.prompt_ids.shape == (2, 256)
    assert results.completion_ids.shape == (2, 256)
    assert results.sequences.shape == (2, 512)
    assert results.sampling_per_token_logps.shape == (2, 256)


def test_agent_flow_delegates_dynamic_bucketing_to_inner_base_trainer_override():
    """AgentFlowTrainer delegates to inner BaseTrainer methods instead of static helpers."""
    outer_cfg = AgentFlowConfig(
        base_trainer_type="gspo",
        max_prompt_length=256,
        max_completion_length=3840,
        dynamic_sequence_buckets=True,
    )
    inner_args = GSPOConfig(
        max_prompt_length=256,
        max_completion_length=3840,
        dynamic_sequence_buckets=True,
    )
    calls: list[str] = []

    class _HackableInnerTrainer(_StubBaseTrainer):
        def supports_dynamic_sequence_buckets(self) -> bool:
            calls.append("supports")
            return True

        def resolve_dynamic_sequence_widths(
            self,
            *,
            prompt_width: int,
            max_comp_width: int,
            max_observed_comp_len: int,
            sequence_length_buckets=None,
            loss_type=None,
            sync_multihost: bool = True,
        ) -> tuple[int, int]:
            calls.append("resolve")
            return prompt_width, 768  # Custom hackable override!

    inner = _HackableInnerTrainer(inner_args)
    af = object.__new__(AgentFlowTrainer)
    af.arguments = outer_cfg
    af.trainer = inner
    af._gather_array = lambda x: np.asarray(x)
    af._gather_batch = lambda x: x
    af._is_online_dpo = lambda: False
    af._is_ppo_family = lambda: False
    af._is_ssd = lambda: True
    af._is_seq_kd = lambda: False
    af._is_on_policy_distillation = lambda: False
    af._is_gkd = lambda: False
    af._resolve_pad_token_id = lambda: 0
    af._resolve_widths = lambda: (256, 3840)

    episodes = [
        AgentFlowEpisode(
            prompt_index=0,
            group_id=0,
            prompt_token_ids=[1, 2, 3],
            completion_token_ids=[10, 11, 12],
            action_mask=[1, 1, 1],
            step_rewards=[1.0],
            episode_reward=1.0,
            turns=(),
            logprobs=[-0.1, -0.2, -0.3],
        )
        for _ in range(2)
    ]

    batch, _metrics = af._adapt_episodes_to_trainer(episodes, group_size=2, is_train=True)
    assert calls == ["supports", "resolve"]
    assert batch["completion_ids"].shape == (2, 768)


def test_output_pipeline_defers_detokenization_for_non_streaming_generate():
    """defer_detokenize_until_finish=True skips intermediate decodes and runs one batch decode on finish."""
    registry = RequestRegistry()
    detok = _FakeDetokenizer()
    pipeline = OutputPipeline(
        registry=registry,
        detokenizer_client=detok,
        eos_token_ids=[99],
        decode_interval_tokens=2,
        decode_interval_secs=0.0,
        on_stop_strings=lambda _stops: None,
        on_activity=lambda: None,
        on_fatal=lambda exc, _tb: (_ for _ in ()).throw(exc),
    )

    sp_no_stop = SamplingParams(max_tokens=16, detokenize=True)
    rd_deferred = RequestRecord(
        prompt="hi",
        prompt_token_ids=[1],
        sampling_params=sp_no_stop,
        defer_detokenize_until_finish=True,
    )
    ro_deferred = RequestOutput(
        request_id="req-deferred",
        prompt="hi",
        prompt_token_ids=[1],
        outputs=[CompletionOutput(index=0, text="", token_ids=[])],
        finished=False,
    )
    registry.register("req-deferred", rd_deferred, ro_deferred)

    # Emit 10 intermediate tokens (would trigger 5 decode_batch calls under streaming interval=2).
    for step in range(1, 11):
        pipeline._process_engine_outputs(
            {
                0: EngineCoreOutputs(
                    outputs=[
                        EngineCoreOutput(
                            request_id="req-deferred",
                            new_token_ids=[step],
                            finish_reason=None,
                        )
                    ]
                )
            }
        )
    assert len(detok.calls) == 0
    assert ro_deferred.outputs[0].text == ""

    # Final step with last token + finish_reason=STOP -> ONE batched decode call produces full exact text!
    pipeline._process_engine_outputs(
        {
            0: EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(
                        request_id="req-deferred",
                        new_token_ids=[11],
                        finish_reason=FinishReason.STOP,
                    )
                ]
            )
        }
    )
    assert len(detok.calls) == 1
    assert ro_deferred.finished is True
    assert ro_deferred.outputs[0].token_ids == list(range(1, 12))
    assert ro_deferred.outputs[0].text == " ".join(f"t{i}" for i in range(1, 12))
    assert detok.resets == ["req-deferred"]


def test_output_pipeline_keeps_incremental_decode_for_stop_strings_and_streaming():
    """Stop strings and streaming (defer_detokenize_until_finish=False) still decode incrementally."""
    registry = RequestRegistry()
    detok = _FakeDetokenizer()
    stop_hits: dict[str, str] = {}
    pipeline = OutputPipeline(
        registry=registry,
        detokenizer_client=detok,
        eos_token_ids=[99],
        decode_interval_tokens=2,
        decode_interval_secs=100.0,
        on_stop_strings=lambda stops: stop_hits.update(stops),
        on_activity=lambda: None,
        on_fatal=lambda exc, _tb: (_ for _ in ()).throw(exc),
    )

    # Case 1: defer_detokenize_until_finish=True WITH stop strings -> MUST still decode incrementally!
    sp_stop = SamplingParams(max_tokens=16, detokenize=True, stop=["t2"])
    rd_stop = RequestRecord(
        prompt="p",
        prompt_token_ids=[1],
        sampling_params=sp_stop,
        defer_detokenize_until_finish=True,
    )
    ro_stop = RequestOutput(
        request_id="req-stop",
        prompt="p",
        prompt_token_ids=[1],
        outputs=[CompletionOutput(index=0, text="", token_ids=[])],
        finished=False,
    )
    registry.register("req-stop", rd_stop, ro_stop)

    # Case 2: streaming (defer_detokenize_until_finish=False) -> MUST decode at interval=2!
    sp_stream = SamplingParams(max_tokens=16, detokenize=True)
    rd_stream = RequestRecord(
        prompt="p",
        prompt_token_ids=[1],
        sampling_params=sp_stream,
        defer_detokenize_until_finish=False,
    )
    ro_stream = RequestOutput(
        request_id="req-stream",
        prompt="p",
        prompt_token_ids=[1],
        outputs=[CompletionOutput(index=0, text="", token_ids=[])],
        finished=False,
    )
    registry.register("req-stream", rd_stream, ro_stream)

    pipeline._process_engine_outputs(
        {
            0: EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(request_id="req-stop", new_token_ids=[1, 2], finish_reason=None),
                    EngineCoreOutput(request_id="req-stream", new_token_ids=[5, 6], finish_reason=None),
                ]
            )
        }
    )

    # Call 1 decodes both req-stop and req-stream incrementally; call 2 flushes req-stop on force-finish.
    assert len(detok.calls) == 2
    assert {req["request_id"] for req in detok.calls[0]} == {"req-stop", "req-stream"}
    assert stop_hits == {"req-stop": "t2"}
    assert ro_stop.finished is True
    assert ro_stream.finished is False
    assert ro_stream.outputs[0].text == "t5 t6"


def test_trainer_execute_train_step_invokes_bucket_training_batch_for_offline_trainers():
    """Trainer._execute_train_step automatically routes every trainer's batch through bucket_training_batch."""
    from easydel.infra.loss_utils import LossMetrics

    seen_shapes: list[tuple[int, int]] = []

    class _OfflineDummyTrainer(_StubBaseTrainer):
        def __init__(self, arguments: TrainingArguments):
            super().__init__(arguments)
            self.pruning_module = None
            self._execution_accumulation = None
            self._train_shared_fn_extra_args = ()
            self._train_shared_fn_static_args = ()

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

        def sharded_training_step_function(self, state, batch, *_args):
            seen_shapes.append(tuple(batch["input_ids"].shape))
            return state, LossMetrics(loss=0.0)

    trainer = _OfflineDummyTrainer(SFTConfig(dynamic_sequence_buckets=True, max_length=4096))
    state = SimpleNamespace(step=0)
    raw_batch = {
        "input_ids": np.ones((2, 4096), dtype=np.int32),
        "attention_mask": np.concatenate(
            [np.ones((2, 300), dtype=np.int32), np.zeros((2, 3796), dtype=np.int32)],
            axis=1,
        ),
        "labels": np.concatenate(
            [np.ones((2, 300), dtype=np.int32), np.full((2, 3796), -100, dtype=np.int32)],
            axis=1,
        ),
    }

    _state, _metrics, exc = trainer._execute_train_step(state, raw_batch)
    assert exc is None
    assert seen_shapes == [(2, 512)]
    assert trainer._last_dynamic_bucket_seq_length == 512


def test_esurge_generate_batch_enables_defer_detokenize_until_finish():
    """eSurge._generate_batch admits non-streaming generate() requests with defer_detokenize_until_finish=True."""
    from easydel.inference.esurge.esurge_engine import eSurge

    captured_kwargs: list[dict] = []
    engine = object.__new__(eSurge)
    engine._registry = RequestRegistry()
    engine._scheduler_running = True
    engine._scheduler_exception = None

    def _fake_add_request(request_id, prompt, sampling_params, **kwargs):
        captured_kwargs.append(dict(kwargs))
        ro = RequestOutput(
            request_id=request_id,
            prompt=prompt,
            prompt_token_ids=list(kwargs.get("prompt_token_ids") or []),
            outputs=[CompletionOutput(index=0, text="done", token_ids=[1], finish_reason="stop")],
            finished=True,
        )
        rd = RequestRecord(
            prompt=prompt,
            prompt_token_ids=list(kwargs.get("prompt_token_ids") or []),
            sampling_params=sampling_params,
            defer_detokenize_until_finish=bool(kwargs.get("defer_detokenize_until_finish", False)),
        )
        engine._registry.register(request_id, rd, ro)
        engine._registry.mark_finished(request_id)
        return None

    engine._admission = SimpleNamespace(add_request=_fake_add_request)
    engine._prepare_sampling_params_for_request = lambda sp, **_kw: sp
    engine._ensure_scheduler_running = lambda **_kw: None
    engine._raise_if_failed = lambda: None
    engine._release_output_consumer = lambda rid: engine._registry.release_output(rid)
    engine._output_lock = engine._registry.output_lock
    engine._request_lock = engine._registry.request_lock
    engine._request_outputs = engine._registry.outputs
    engine._request_events = engine._registry.events
    engine._max_request_outputs = None

    outputs = engine.generate(
        prompts=["hello"],
        sampling_params=SamplingParams(max_tokens=8),
        request_id="req-gen-1",
        use_tqdm=False,
        prompt_token_ids=[[1, 2]],
    )
    assert len(outputs) == 1
    assert captured_kwargs and captured_kwargs[0]["defer_detokenize_until_finish"] is True
    assert captured_kwargs[0]["track_tool_call_delta_history"] is False


def test_esurge_generate_cleans_up_finish_events_on_exception():
    """eSurge.generate never leaks per-request events or finish_events when _generate_batch raises."""
    from easydel.inference.esurge.esurge_engine import eSurge

    engine = object.__new__(eSurge)
    engine._registry = RequestRegistry()
    engine._request_lock = engine._registry.request_lock
    engine._request_events = engine._registry.events
    engine._release_output_consumer = lambda rid: engine._registry.release_output(rid)

    def _boom(_prompts, _sp, req_ids, *_args):
        for rid in req_ids:
            engine._registry.register(
                rid,
                RequestRecord(prompt="p", prompt_token_ids=[1]),
                RequestOutput(request_id=rid, prompt="p", prompt_token_ids=[1], outputs=[], finished=False),
            )
        raise RuntimeError("simulated scheduler crash")

    engine._generate_batch = _boom

    with pytest.raises(RuntimeError, match="simulated scheduler crash"):
        engine.generate(prompts=["a", "b"], request_id=["r1", "r2"], use_tqdm=False)

    assert engine._registry.events == {}
    assert engine._registry.finish_events == {}


def test_agent_flow_sentinel_cache_is_bounded():
    """AgentFlowTrainer._harness_template_sentinel_cache stays capped at <= 128 entries."""
    af = object.__new__(AgentFlowTrainer)
    af.arguments = AgentFlowConfig(base_trainer_type="gspo")
    tok = SimpleNamespace(
        chat_template="tpl",
        apply_chat_template=lambda msgs, **_kw: "|".join(f"{m['role']}:{m['content']}" for m in msgs),
    )
    af.trainer = SimpleNamespace(processing_class=tok)
    af._encode_text = lambda text: [len(text)]
    af._apply_chat_template = lambda fn, msgs, **kw: fn(msgs, **kw)

    for i in range(160):
        af._resolve_chat_template_kwargs = lambda idx=i: {"tool_schema_id": idx}
        af._encode_harness_messages([{"role": "user", "content": "hi"}], tools=None)

    assert len(af._harness_template_sentinel_cache) == 128


def test_continuous_batching_config_inherited_by_all_trainer_configs():
    """Every trainer config inherits continuous_batching (default True) and straggler/timeout controls."""
    for cfg_cls in (
        TrainingArguments,
        SFTConfig,
        DPOConfig,
        GRPOConfig,
        GSPOConfig,
        PPOConfig,
        OnlineDPOConfig,
        GKDConfig,
        OnPolicyDistillationConfig,
        SeqKDConfig,
        AgentFlowConfig,
    ):
        default_cfg = cfg_cls()
        assert default_cfg.continuous_batching is True
        assert default_cfg.turn_timeout_seconds is None
        assert default_cfg.straggler_cutoff_ratio is None
        assert default_cfg.straggler_grace_seconds == 15.0

        tuned = cfg_cls(
            continuous_batching=True,
            turn_timeout_seconds=45.0,
            straggler_cutoff_ratio=0.75,
            straggler_grace_seconds=5.0,
        )
        assert tuned.turn_timeout_seconds == 45.0
        assert tuned.straggler_cutoff_ratio == 0.75
        assert tuned.straggler_grace_seconds == 5.0

    with pytest.raises(ValueError, match="turn_timeout_seconds"):
        GRPOConfig(turn_timeout_seconds=0.0)
    with pytest.raises(ValueError, match="straggler_cutoff_ratio"):
        GSPOConfig(straggler_cutoff_ratio=1.5)
    with pytest.raises(ValueError, match="straggler_grace_seconds"):
        SFTConfig(straggler_grace_seconds=-1.0)


def test_base_trainer_rollout_heterogeneous_per_prompt_continuous_and_lockstep():
    """BaseTrainer.rollout runs heterogeneous per_prompt_sampling_params in continuous and lockstep modes."""
    seen_calls: list[tuple[list[int], float, int, str | None]] = []

    class _PerPromptFakeEngine:
        def generate(self, *, prompts, sampling_params, use_tqdm, prompt_token_ids, request_id=None):
            rid = request_id[0] if isinstance(request_id, list) else request_id
            seen_calls.append(
                (
                    list(prompt_token_ids[0]),
                    float(sampling_params.temperature),
                    int(sampling_params.max_tokens),
                    rid,
                )
            )
            tok_val = int(sampling_params.max_tokens)
            return [
                RequestOutput(
                    request_id=rid or "req",
                    prompt=prompts[0],
                    prompt_token_ids=list(prompt_token_ids[0]),
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text=f"m{tok_val}",
                            token_ids=[tok_val, tok_val + 1],
                            logprobs=[{tok_val: -0.1}, {tok_val + 1: -0.2}],
                            finish_reason="stop",
                        )
                    ],
                    finished=True,
                )
            ]

    for use_cb in (True, False):
        seen_calls.clear()
        args = GSPOConfig(
            max_prompt_length=16,
            max_completion_length=32,
            continuous_batching=use_cb,
        )

        class _RolloutTrainer(_StubBaseTrainer):
            def get_rollout_esurge(self, **_kw):
                return _PerPromptFakeEngine()

            def maybe_release_generation_runtime(self, results, **_kw):
                return results

        trainer = _RolloutTrainer(args)
        state = SimpleNamespace(model=SimpleNamespace(mesh=None))
        assert trainer.can_use_continuous_rollout(state) is use_cb
        prompt_ids = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int32)
        prompt_mask = np.ones_like(prompt_ids)

        res = trainer.rollout(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            prompts=["p0", "p1"],
            state=state,
            use_esurge=True,
            per_prompt_sampling_params=[
                {"temperature": 0.2, "max_new_tokens": 12},
                {"temperature": 0.9, "max_new_tokens": 24},
            ],
        )
        assert res.completion_ids.shape == (2, 24)
        assert list(np.asarray(res.completion_ids)[0, :2]) == [12, 13]
        assert list(np.asarray(res.completion_ids)[1, :2]) == [24, 25]
        assert len(seen_calls) == 2
        if use_cb:
            assert all(call[3] is not None and call[3].startswith("ed-rollout-") for call in seen_calls)
            assert trainer._last_continuous_rollout_metrics["rollout/continuous_batching"] == 1.0
        else:
            assert all(call[3] is None for call in seen_calls)


def test_base_trainer_rollout_aborts_straggler_via_cutoff_ratio():
    """BaseTrainer.rollout honors straggler_cutoff_ratio and aborts slow tail requests cleanly."""
    import threading
    import time

    aborted_ids: list[str] = []
    abort_events: dict[str, threading.Event] = {}
    lock = threading.Lock()

    class _SlowTailEngine:
        def abort_request(self, rid: str) -> None:
            with lock:
                aborted_ids.append(rid)
                ev = abort_events.get(rid)
                if ev is not None:
                    ev.set()

        def generate(self, *, prompts, sampling_params, use_tqdm, prompt_token_ids, request_id=None):
            rid = request_id[0] if isinstance(request_id, list) else (request_id or "req")
            ev = threading.Event()
            with lock:
                abort_events[rid] = ev
            is_slow = prompt_token_ids[0][0] == 99
            if is_slow:
                ev.wait(timeout=10.0)
                if ev.is_set():
                    return [
                        RequestOutput(
                            request_id=rid,
                            prompt=prompts[0],
                            prompt_token_ids=list(prompt_token_ids[0]),
                            outputs=[
                                CompletionOutput(index=0, text="", token_ids=[], logprobs=[], finish_reason="abort")
                            ],
                            finished=True,
                        )
                    ]
            return [
                RequestOutput(
                    request_id=rid,
                    prompt=prompts[0],
                    prompt_token_ids=list(prompt_token_ids[0]),
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text="fast",
                            token_ids=[7, 8],
                            logprobs=[{7: -0.1}, {8: -0.2}],
                            finish_reason="stop",
                        )
                    ],
                    finished=True,
                )
            ]

    args = GRPOConfig(
        max_prompt_length=8,
        max_completion_length=16,
        num_generations=1,
        continuous_batching=True,
        straggler_cutoff_ratio=0.5,
        straggler_grace_seconds=0.05,
    )

    class _RolloutTrainer(_StubBaseTrainer):
        def get_rollout_esurge(self, **_kw):
            return _SlowTailEngine()

        def maybe_release_generation_runtime(self, results, **_kw):
            return results

    trainer = _RolloutTrainer(args)
    state = SimpleNamespace(model=SimpleNamespace(mesh=None))
    prompt_ids = np.array([[1, 2], [99, 2]], dtype=np.int32)
    prompt_mask = np.ones_like(prompt_ids)

    t0 = time.monotonic()
    res = trainer.rollout(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        prompts=["fast", "slow"],
        state=state,
        use_esurge=True,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"Straggler cutoff did not abort slow request ({elapsed:.2f}s)"
    assert len(aborted_ids) == 1
    assert list(np.asarray(res.completion_ids)[0, :2]) == [7, 8]
    assert res.finish_reason == ["stop", "abort"]
    assert trainer._last_continuous_rollout_metrics["rollout/aborted_stragglers"] >= 1.0


def test_base_trainer_maybe_generate_preview_forwards_heterogeneous_overrides():
    """BaseTrainer.maybe_generate extracts per-prompt sampling overrides and forwards them to rollout."""
    captured: dict[str, object] = {}

    class _PreviewTrainer(_StubBaseTrainer):
        def _collect_generation_prompts(self):
            return [
                {"prompt": "hello", "temperature": 0.1, "max_new_tokens": 16},
                {"prompt": "world", "temperature": 0.9, "max_new_tokens": 32},
            ]

        def _prepare_generation_input(self, prompt, tools=None):
            text = prompt["prompt"] if isinstance(prompt, dict) else str(prompt)
            return {
                "input_ids": np.array([[1, 2]], dtype=np.int32),
                "attention_mask": np.array([[1, 1]], dtype=np.int32),
                "prompt_text": text,
            }

        def rollout(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                text=["out0", "out1"],
                generation_results=["out0", "out1"],
                reasoning=[None, None],
                tool_calls=[None, None],
                prompt_ids=kwargs["input_ids"],
            )

        def _log_preview_results(self, **_kw):
            pass

    args = SFTConfig(generation_interval=1, generation_preview_print=False, generation_num_return_sequences=1)
    trainer = _PreviewTrainer(args)
    state = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(is_encoder_decoder=False)))
    trainer.maybe_generate(state=state, step=1)

    assert captured["per_prompt_sampling_params"] == [
        {"max_new_tokens": 16, "temperature": 0.1},
        {"max_new_tokens": 32, "temperature": 0.9},
    ]
    assert [r["completions"] for r in trainer.latest_generation_samples] == [["out0"], ["out1"]]


def test_base_trainer_rollout_heterogeneous_continuous_and_lockstep_api():
    """BaseTrainer.rollout_heterogeneous supports both continuous batching and lockstep partitioning."""
    from easydel.trainers._shared.continuous_rollout import (
        deserialize_request_outputs,
        serialize_request_outputs,
    )

    class _FakeEngine:
        def generate(self, *, prompts, sampling_params, use_tqdm, prompt_token_ids, request_id=None):
            return [
                RequestOutput(
                    request_id=request_id[0] if isinstance(request_id, list) else "r",
                    prompt=prompts[0],
                    prompt_token_ids=list(prompt_token_ids[0]),
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text="ok",
                            token_ids=[prompt_token_ids[0][0] + 10],
                            logprobs=[{prompt_token_ids[0][0] + 10: -0.25}],
                            finish_reason="stop",
                        )
                    ],
                    finished=True,
                )
            ]

    class _HeteroTrainer(_StubBaseTrainer):
        def get_rollout_esurge(self, **_kw):
            return _FakeEngine()

    trainer = _HeteroTrainer(GRPOConfig(continuous_batching=True))
    state = SimpleNamespace(model=SimpleNamespace(mesh=None))
    items = [("gw", 1), ("step", 2), ("gw", 3), ("step", 4)]
    flags = [True, False, True, False]

    # 1. Continuous-batching path
    cb_out = trainer.rollout_heterogeneous(
        items,
        state=state,
        is_gateway_flags=flags,
        continuous_runner=lambda session: [(kind, session.generate_raw([val]).token_ids[0]) for kind, val in items],
    )
    assert cb_out == [("gw", 11), ("step", 12), ("gw", 13), ("step", 14)]

    # 2. Lockstep heterogeneous partitioning preserves exact item order
    ls_out = trainer.rollout_heterogeneous(
        items,
        state=state,
        is_gateway_flags=flags,
        use_continuous=False,
        lockstep_gateway_runner=lambda idxs, sub: [(f"gw:{i}", v) for i, (_, v) in zip(idxs, sub, strict=True)],
        lockstep_step_runner=lambda idxs, sub: [(f"step:{i}", v) for i, (_, v) in zip(idxs, sub, strict=True)],
    )
    assert ls_out == [("gw:0", 1), ("step:1", 2), ("gw:2", 3), ("step:3", 4)]

    # 3. RequestOutput serialization roundtrip (multi-host ZMQ broadcast path)
    orig = [
        RequestOutput(
            request_id="r0",
            prompt="hello",
            prompt_token_ids=[1, 2],
            outputs=[
                CompletionOutput(
                    index=0,
                    text="world",
                    token_ids=[3, 4],
                    logprobs=[{3: -0.1}, {4: -0.2}],
                    finish_reason="stop",
                )
            ],
            finished=True,
        )
    ]
    restored = deserialize_request_outputs(serialize_request_outputs(orig))
    assert len(restored) == 1
    assert restored[0].request_id == "r0"
    assert restored[0].prompt == "hello"
    assert restored[0].outputs[0].token_ids == [3, 4]
    assert restored[0].outputs[0].logprobs == [{3: -0.1}, {4: -0.2}]
    assert restored[0].outputs[0].finish_reason == "stop"


def test_grpo_tool_call_loop_uses_base_trainer_continuous_batching_without_turn_barrier():
    """GRPOTrainer (and GSPO/DAPO/RLOO/RLVR) runs multi-turn tool loops concurrently via BaseTrainer."""
    import threading
    import time

    from easydel.trainers.base_trainer import GenerationResults
    from easydel.trainers.group_relative_policy_optimization.grpo_trainer import GRPOTrainer

    fast_done = threading.Event()
    slow_tool_started = threading.Event()
    turn_counts: dict[str, int] = {"fast": 0, "slow": 0}
    lock = threading.Lock()

    class _ToolFakeEngine:
        def generate(self, *, prompts, sampling_params, use_tqdm, prompt_token_ids, request_id=None):
            rid = request_id[0] if isinstance(request_id, list) else "r"
            p = prompts[0]
            key = "fast" if "FAST" in p else "slow"
            with lock:
                turn_counts[key] += 1
                step = turn_counts[key]
            # Fast sequence takes 2 tool follow-ups, slow takes 1 — fast finishes BEFORE slow's tool completes!
            more_calls = [{"name": f"{key}_tool", "arguments": {}}] if (key == "fast" and step == 1) else None
            comp = CompletionOutput(
                index=0,
                text=f"{key}-t{step}",
                token_ids=[20 + step],
                logprobs=[{20 + step: -0.15}],
                finish_reason="stop",
            )
            comp.raw_text = f"{key}-t{step}"
            comp.tool_calls = more_calls
            return [
                RequestOutput(
                    request_id=rid,
                    prompt=p,
                    prompt_token_ids=list(prompt_token_ids[0]),
                    outputs=[comp],
                    finished=True,
                )
            ]

    trainer = object.__new__(GRPOTrainer)
    trainer.arguments = GRPOConfig(
        max_prompt_length=16,
        max_completion_length=32,
        num_generations=1,
        max_tool_calling_iterations=3,
        continuous_batching=True,
    )
    trainer._model = SimpleNamespace(mesh=None)
    trainer._pad_token_id = 0
    trainer._has_buckets = False
    trainer.processing_class = None
    trainer.tokenizer = None
    trainer.model_state = None
    trainer._environment_tools = {"fast_tool": lambda: "ok", "slow_tool": lambda: "ok"}

    def _exec_tool(calls):
        name = calls[0]["name"]
        if name == "slow_tool":
            slow_tool_started.set()
            # Wait up to 2s for fast sequence to finish ALL its turns without any turn-level barrier!
            assert fast_done.wait(timeout=2.0), "Fast sequence was blocked by a turn-level barrier on slow_tool!"
            return "slow-obs"
        return "fast-obs"

    def _encode_frag(text: str) -> list[int]:
        if "fast-obs" in text and turn_counts["fast"] >= 1:
            # Mark fast as able to complete second turn while slow is still inside _exec_tool
            pass
        return [90, 91]

    orig_engine = _ToolFakeEngine()

    class _SignalingEngine(_ToolFakeEngine):
        def generate(self, **kw):
            out = super().generate(**kw)
            if "FAST" in kw["prompts"][0] and turn_counts["fast"] >= 2:
                fast_done.set()
            return out

    del orig_engine
    sig_engine = _SignalingEngine()
    trainer._execute_tool_calls_as_observation = _exec_tool
    trainer._encode_tool_loop_fragment = _encode_frag
    trainer.get_rollout_esurge = lambda **_kw: sig_engine
    trainer.release_generation_runtime = lambda **_kw: None

    init_comp_ids = np.zeros((2, 32), dtype=np.int32)
    init_comp_ids[0, 0] = 10
    init_comp_ids[1, 0] = 11
    init_comp_mask = np.zeros((2, 32), dtype=np.int32)
    init_comp_mask[:, 0] = 1
    init_comp_lps = np.zeros((2, 32), dtype=np.float32)
    init_comp_lps[0, 0] = -0.1
    init_comp_lps[1, 0] = -0.2

    init_results = GenerationResults(
        generation_results=["fast-0", "slow-0"],
        prompt_ids=np.array([[1, 2], [3, 4]], dtype=np.int32),
        prompt_mask=np.ones((2, 2), dtype=np.int32),
        sequences=np.concatenate([np.array([[1, 2], [3, 4]], dtype=np.int32), init_comp_ids], axis=1),
        completion_ids=init_comp_ids,
        completion_mask=init_comp_mask,
        decoded_prompts=["FAST:", "SLOW:"],
        completion_prompts=["FAST:", "SLOW:"],
        text=["fast-0", "slow-0"],
        raw_text=["fast-0", "slow-0"],
        tool_calls=[
            [{"name": "fast_tool", "arguments": {}}],
            [{"name": "slow_tool", "arguments": {}}],
        ],
        finish_reason=["tool_calls", "tool_calls"],
        sampling_per_token_logps=init_comp_lps,
    )
    state = SimpleNamespace(model=SimpleNamespace(mesh=None, get_esurge=lambda **_kw: sig_engine))

    t0 = time.monotonic()
    out_res, out_mask = trainer._maybe_run_tool_call_generation_loop(
        state=state,
        results=init_results,
        completion_mask=init_comp_mask,
    )
    assert time.monotonic() - t0 < 2.0
    assert slow_tool_started.is_set() and fast_done.is_set()
    assert turn_counts == {"fast": 2, "slow": 1}
    # Action mask keeps 1 on model tokens and 0 on tool observation tokens [90, 91]
    fast_ids = np.asarray(out_res.completion_ids)[0].tolist()
    fast_mask = np.asarray(out_mask)[0].tolist()
    assert fast_ids[:7] == [10, 90, 91, 21, 90, 91, 22]
    assert fast_mask[:7] == [1, 0, 0, 1, 0, 0, 1]
    assert out_res.finish_reason == ["stop", "stop"]
