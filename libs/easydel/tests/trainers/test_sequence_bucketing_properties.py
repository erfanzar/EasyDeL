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

"""Property tests for dynamic sequence bucketing shape invariance across RL batches."""

from __future__ import annotations

import numpy as np
import pytest
from easydel.trainers._shared.sequence_bucketing import (
    _CAUSAL_ALIGNED_KEYS,
    _COMPLETION_ALIGNED_KEYS,
    bucket_right_padded_batch,
)
from easydel.trainers.group_relative_policy_optimization.grpo_trainer import _COMPLETION_ALIGNED_BATCH_KEYS
from hypothesis import given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.cpu_ok


def test_grpo_completion_aligned_keys_covered_by_sequence_bucketing():
    """Every sequence-shaped GRPO completion key must be trimmed by ``bucket_right_padded_batch``."""
    non_sequence_keys = {"difficulty_weights"}
    missing = (set(_COMPLETION_ALIGNED_BATCH_KEYS) - non_sequence_keys) - set(_COMPLETION_ALIGNED_KEYS)
    assert not missing, f"Completion-aligned GRPO batch keys missing from sequence_bucketing: {sorted(missing)}"


@settings(max_examples=40, deadline=None)
@given(
    batch_size=st.integers(min_value=1, max_value=8),
    prompt_width=st.sampled_from([64, 128]),
    active_len=st.integers(min_value=1, max_value=120),
    wave_a_total=st.sampled_from([512, 1024]),
    wave_b_total=st.sampled_from([1024, 2048]),
    topk=st.sampled_from([4, 8]),
)
def test_bucketed_minibatch_shapes_and_values_are_independent_of_outer_wave_width(
    batch_size: int,
    prompt_width: int,
    active_len: int,
    wave_a_total: int,
    wave_b_total: int,
    topk: int,
):
    """Trimming the same active tokens from two different outer wave buckets must yield identical shapes.

    If any completion-aligned key (e.g. ``importance_sampling_ratio`` or ``behavior_per_token_logps``)
    is left at the outer wave width, JAX recompiles ``O(num_buckets^2)`` executables instead of
    ``O(num_buckets)``.
    """
    buckets = (256, 512, 1024, 2048)
    rng = np.random.default_rng(1234 + batch_size + active_len)

    prompt_ids = rng.integers(1, 500, size=(batch_size, prompt_width), dtype=np.int32)
    prompt_mask = np.ones((batch_size, prompt_width), dtype=np.int32)
    active_comp_ids = rng.integers(1, 500, size=(batch_size, active_len), dtype=np.int32)
    active_logps = rng.normal(size=(batch_size, active_len)).astype(np.float32)
    active_is_ratio = rng.uniform(0.5, 1.5, size=(batch_size, active_len)).astype(np.float32)
    active_topk_idx = rng.integers(0, 500, size=(batch_size, active_len, topk), dtype=np.int32)
    active_topk_lps = rng.normal(size=(batch_size, active_len, topk)).astype(np.float32)
    advantages = rng.normal(size=(batch_size,)).astype(np.float32)

    def _make_wave_batch(wave_total: int) -> dict[str, np.ndarray]:
        comp_w = wave_total - prompt_width
        pad = comp_w - active_len
        comp_ids = np.pad(active_comp_ids, ((0, 0), (0, pad)), constant_values=0)
        comp_mask = np.pad(np.ones((batch_size, active_len), dtype=np.int32), ((0, 0), (0, pad)), constant_values=0)
        logps = np.pad(active_logps, ((0, 0), (0, pad)), constant_values=0.0)
        is_ratio = np.pad(active_is_ratio, ((0, 0), (0, pad)), constant_values=1.0)
        topk_idx = np.pad(active_topk_idx, ((0, 0), (0, pad), (0, 0)), constant_values=0)
        topk_lps = np.pad(active_topk_lps, ((0, 0), (0, pad), (0, 0)), constant_values=0.0)
        return {
            "prompt_ids": prompt_ids.copy(),
            "prompt_mask": prompt_mask.copy(),
            "completion_ids": comp_ids,
            "completion_mask": comp_mask,
            "completion_attention_mask": comp_mask.copy(),
            "completion_loss_mask": comp_mask.copy(),
            "old_per_token_logps": logps.copy(),
            "ref_per_token_logps": logps.copy(),
            "sampling_per_token_logps": logps.copy(),
            "behavior_per_token_logps": logps.copy(),
            "importance_sampling_ratio": is_ratio,
            "sampling_topk_indices": topk_idx,
            "sampling_topk_logps": topk_lps,
            "advantages": advantages.copy(),
            "difficulty_weights": np.ones((batch_size,), dtype=np.float32),
        }

    batch_a, eff_a = bucket_right_padded_batch(
        _make_wave_batch(wave_a_total),
        sequence_length_buckets=buckets,
        alignment=16,
        sync_multihost=False,
    )
    batch_b, eff_b = bucket_right_padded_batch(
        _make_wave_batch(wave_b_total),
        sequence_length_buckets=buckets,
        alignment=16,
        sync_multihost=False,
    )

    assert eff_a == 256
    assert eff_b == 256
    assert set(batch_a.keys()) == set(batch_b.keys())
    for key in batch_a:
        assert batch_a[key].shape == batch_b[key].shape, (
            f"Key {key!r} shape drifted across outer wave widths ({wave_a_total} vs {wave_b_total}): "
            f"{batch_a[key].shape} != {batch_b[key].shape}"
        )
        np.testing.assert_array_equal(batch_a[key], batch_b[key])


@pytest.mark.parametrize("is_shape", [(4,), (4, 1)])
def test_sequence_level_importance_sampling_ratio_shapes_preserved(is_shape: tuple[int, ...]):
    """1D ``[B]`` and 2D ``[B, 1]`` sequence-level IS ratios remain untouched during completion trimming."""
    batch = {
        "prompt_ids": np.ones((4, 64), dtype=np.int32),
        "prompt_mask": np.ones((4, 64), dtype=np.int32),
        "completion_ids": np.pad(np.ones((4, 32), dtype=np.int32), ((0, 0), (0, 416))),
        "completion_mask": np.pad(np.ones((4, 32), dtype=np.int32), ((0, 0), (0, 416))),
        "importance_sampling_ratio": np.full(is_shape, 1.05, dtype=np.float32),
    }
    bucketed, eff = bucket_right_padded_batch(
        batch,
        sequence_length_buckets=(128, 256, 512),
        alignment=16,
        sync_multihost=False,
    )
    assert eff == 128
    assert bucketed["completion_ids"].shape == (4, 64)
    assert bucketed["importance_sampling_ratio"].shape == is_shape
    np.testing.assert_array_equal(bucketed["importance_sampling_ratio"], batch["importance_sampling_ratio"])


def test_online_rl_causal_aligned_masks_trimmed_together():
    """Causal-aligned online-RL mask keys trim atomically alongside ``input_ids``/``attention_mask``."""
    seq_w = 512
    active = 40
    mask = np.pad(np.ones((2, active), dtype=np.int32), ((0, 0), (0, seq_w - active)))
    batch = {
        "input_ids": mask.copy(),
        "attention_mask": mask.copy(),
        "action_mask": mask.copy(),
        "done_mask": mask.copy(),
        "action_end_mask": mask.copy(),
        "transition_mask": mask.copy(),
        "target_attention_mask": mask.copy(),
        "target_action_mask": mask.copy(),
        "target_transition_mask": mask.copy(),
    }
    for k in (
        "done_mask",
        "action_end_mask",
        "transition_mask",
        "target_attention_mask",
        "target_action_mask",
        "target_transition_mask",
    ):
        assert k in _CAUSAL_ALIGNED_KEYS

    bucketed, eff = bucket_right_padded_batch(
        batch,
        sequence_length_buckets=(128, 256, 512),
        alignment=16,
        sync_multihost=False,
    )
    assert eff == 128
    for key, val in bucketed.items():
        assert val.shape == (2, 128), f"{key} was not trimmed: {val.shape}"
