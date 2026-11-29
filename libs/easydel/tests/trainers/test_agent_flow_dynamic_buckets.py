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

"""CPU contract tests for AgentFlow dynamic sequence-length bucketing."""

from __future__ import annotations

import json

import pytest
from easydel.trainers.agent_flow_trainer.agent_flow_config import AgentFlowConfig
from easydel.trainers.agent_flow_trainer.agent_flow_trainer import resolve_dynamic_sequence_widths

pytestmark = pytest.mark.cpu_ok


def test_resolve_dynamic_sequence_widths_auto_pow2_64k():
    """Auto buckets for (4096, 61440) snap cleanly to (8192, 16384, 32768, 65536)."""
    assert resolve_dynamic_sequence_widths(prompt_width=4096, max_comp_width=61440, max_observed_comp_len=0) == (
        4096,
        4096,
    )
    assert resolve_dynamic_sequence_widths(prompt_width=4096, max_comp_width=61440, max_observed_comp_len=4096) == (
        4096,
        4096,
    )
    assert resolve_dynamic_sequence_widths(prompt_width=4096, max_comp_width=61440, max_observed_comp_len=4097) == (
        4096,
        12288,
    )
    assert resolve_dynamic_sequence_widths(prompt_width=4096, max_comp_width=61440, max_observed_comp_len=12288) == (
        4096,
        12288,
    )
    assert resolve_dynamic_sequence_widths(prompt_width=4096, max_comp_width=61440, max_observed_comp_len=15000) == (
        4096,
        28672,
    )
    assert resolve_dynamic_sequence_widths(prompt_width=4096, max_comp_width=61440, max_observed_comp_len=40000) == (
        4096,
        61440,
    )
    assert resolve_dynamic_sequence_widths(prompt_width=4096, max_comp_width=61440, max_observed_comp_len=99999) == (
        4096,
        61440,
    )


def test_resolve_dynamic_sequence_widths_dr_grpo_guard():
    """``dr_grpo`` divides by padded completion width and must never shrink the width."""
    assert resolve_dynamic_sequence_widths(
        prompt_width=4096,
        max_comp_width=61440,
        max_observed_comp_len=500,
        loss_type="dr_grpo",
    ) == (4096, 61440)
    # Other loss variants shrink cleanly.
    for loss_type in ("gspo", "grpo", "dapo", "bnpo", "cispo", None):
        assert resolve_dynamic_sequence_widths(
            prompt_width=4096,
            max_comp_width=61440,
            max_observed_comp_len=500,
            loss_type=loss_type,
        ) == (4096, 4096)


def test_resolve_dynamic_sequence_widths_explicit_buckets():
    """Explicit bucket lists filter to (prompt_width, max_total] and always include max_total."""
    buckets = (2048, 8192, 24576, 49152)
    assert resolve_dynamic_sequence_widths(
        prompt_width=4096,
        max_comp_width=61440,
        max_observed_comp_len=3000,
        sequence_length_buckets=buckets,
    ) == (4096, 4096)
    assert resolve_dynamic_sequence_widths(
        prompt_width=4096,
        max_comp_width=61440,
        max_observed_comp_len=15000,
        sequence_length_buckets=buckets,
    ) == (4096, 20480)
    assert resolve_dynamic_sequence_widths(
        prompt_width=4096,
        max_comp_width=61440,
        max_observed_comp_len=50000,
        sequence_length_buckets=buckets,
    ) == (4096, 61440)


def test_agent_flow_config_dynamic_buckets_validation_and_roundtrip():
    """AgentFlowConfig validates, normalizes, and JSON-roundtrips bucket settings."""
    cfg = AgentFlowConfig(
        dynamic_sequence_buckets=True,
        sequence_length_buckets="16384, 8192, 32768, 65536",  # type: ignore[arg-type]
    )
    assert cfg.dynamic_sequence_buckets is True
    assert cfg.sequence_length_buckets == (8192, 16384, 32768, 65536)

    payload = json.loads(json.dumps(cfg.to_dict()))
    restored = AgentFlowConfig.from_dict(payload)
    assert restored.dynamic_sequence_buckets is True
    assert restored.sequence_length_buckets == (8192, 16384, 32768, 65536)

    with pytest.raises(ValueError, match="positive integers"):
        AgentFlowConfig(sequence_length_buckets=(0, 8192))
    with pytest.raises(ValueError, match="not bool"):
        AgentFlowConfig(sequence_length_buckets=(True, 8192))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive integers"):
        AgentFlowConfig(sequence_length_buckets=())
