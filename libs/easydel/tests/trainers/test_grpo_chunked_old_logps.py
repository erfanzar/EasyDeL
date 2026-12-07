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
"""CPU-safe regression tests for chunked ``old_per_token_logps`` computation in GRPOTrainer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from easydel.trainers.group_relative_policy_optimization.grpo_trainer import GRPOTrainer

pytestmark = pytest.mark.cpu_ok


def _make_stub_trainer(
    *,
    ref_logps_chunk_size: int | None,
    completion_chunk_size: int | None = None,
) -> tuple[GRPOTrainer, list[tuple[tuple[int, ...], dict[str, np.ndarray]]]]:
    calls: list[tuple[tuple[int, ...], dict[str, np.ndarray]]] = []

    def _fake_compute_state_logps(
        state,
        ids,
        mask,
        model_kwargs=None,
        *,
        prompt_length: int,
        logprob_vocab_chunk_size: int | None,
    ):
        del state, logprob_vocab_chunk_size
        calls.append((tuple(ids.shape), dict(model_kwargs or {})))
        return ids[:, prompt_length:].astype(np.float32) + mask[:, prompt_length:].astype(np.float32) * 0.25

    def _fake_compute_state_logps_and_topk(
        state,
        ids,
        mask,
        model_kwargs=None,
        *,
        prompt_length: int,
        topk: int,
    ):
        del state
        calls.append((tuple(ids.shape), dict(model_kwargs or {})))
        comp = ids[:, prompt_length:]
        logps = comp.astype(np.float32) + mask[:, prompt_length:].astype(np.float32) * 0.25
        idx = np.broadcast_to(np.arange(topk, dtype=np.int32)[None, None, :], (*comp.shape, topk)).copy()
        topk_logps = logps[..., None] - idx.astype(np.float32) * 0.1
        return logps, idx, topk_logps

    trainer = object.__new__(GRPOTrainer)
    trainer.ref_logps_chunk_size = ref_logps_chunk_size
    trainer.arguments = SimpleNamespace(completion_chunk_size=completion_chunk_size)
    trainer.compute_state_logps = _fake_compute_state_logps
    trainer.compute_state_logps_and_topk = _fake_compute_state_logps_and_topk
    return trainer, calls


def test_call_compute_state_logps_chunks_and_matches_unchunked():
    ids = np.arange(18 * 10, dtype=np.int32).reshape(18, 10)
    mask = np.ones((18, 10), dtype=np.int32)
    extra = np.arange(18 * 4, dtype=np.float32).reshape(18, 4)

    chunked_trainer, calls = _make_stub_trainer(ref_logps_chunk_size=8)
    got = chunked_trainer._call_compute_state_logps(
        state=None,
        ids=ids,
        mask=mask,
        model_kwargs={"pixel_values": extra},
        prompt_length=4,
        logprob_vocab_chunk_size=32768,
    )

    unchunked_trainer, unchunked_calls = _make_stub_trainer(ref_logps_chunk_size=None)
    expected = unchunked_trainer._call_compute_state_logps(
        state=None,
        ids=ids,
        mask=mask,
        model_kwargs={"pixel_values": extra},
        prompt_length=4,
        logprob_vocab_chunk_size=32768,
    )

    assert [shape for shape, _ in calls] == [(8, 10), (8, 10), (2, 10)]
    assert [kw["pixel_values"].shape for _, kw in calls] == [(8, 4), (8, 4), (2, 4)]
    assert len(unchunked_calls) == 1
    np.testing.assert_array_equal(got, expected)


def test_call_compute_state_logps_falls_back_to_completion_chunk_size():
    ids = np.arange(16 * 8, dtype=np.int32).reshape(16, 8)
    mask = np.ones((16, 8), dtype=np.int32)

    trainer, calls = _make_stub_trainer(ref_logps_chunk_size=None, completion_chunk_size=4)
    got = trainer._call_compute_state_logps(
        state=None,
        ids=ids,
        mask=mask,
        model_kwargs={},
        prompt_length=3,
        logprob_vocab_chunk_size=None,
    )
    assert [shape for shape, _ in calls] == [(4, 8)] * 4
    assert got.shape == (16, 5)


def test_call_compute_state_logps_and_topk_chunks_all_outputs():
    ids = np.arange(10 * 6, dtype=np.int32).reshape(10, 6)
    mask = np.ones((10, 6), dtype=np.int32)

    chunked_trainer, calls = _make_stub_trainer(ref_logps_chunk_size=4)
    got_logps, got_idx, got_topk = chunked_trainer._call_compute_state_logps_and_topk(
        state=None,
        ids=ids,
        mask=mask,
        model_kwargs={},
        prompt_length=2,
        topk=5,
    )

    unchunked_trainer, _ = _make_stub_trainer(ref_logps_chunk_size=None)
    exp_logps, exp_idx, exp_topk = unchunked_trainer._call_compute_state_logps_and_topk(
        state=None,
        ids=ids,
        mask=mask,
        model_kwargs={},
        prompt_length=2,
        topk=5,
    )

    assert [shape for shape, _ in calls] == [(4, 6), (4, 6), (2, 6)]
    np.testing.assert_array_equal(got_logps, exp_logps)
    np.testing.assert_array_equal(got_idx, exp_idx)
    np.testing.assert_array_equal(got_topk, exp_topk)


def test_exclude_truncated_from_advantage_config_default_and_flag():
    from easydel.trainers import GSPOConfig

    default_cfg = GSPOConfig(max_prompt_length=64, max_completion_length=64)
    assert default_cfg.exclude_truncated_from_advantage is False

    enabled_cfg = GSPOConfig(
        max_prompt_length=64,
        max_completion_length=64,
        mask_truncated_completions=True,
        exclude_truncated_from_advantage=True,
    )
    assert enabled_cfg.mask_truncated_completions is True
    assert enabled_cfg.exclude_truncated_from_advantage is True
