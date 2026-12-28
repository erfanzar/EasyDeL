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

"""Which speculative steps may be dispatched before the previous step is drained (host-only gate)."""

from types import SimpleNamespace

import numpy as np
import pytest
from easydel.inference.esurge.runners.model_runner import eSurgeRunner

pytestmark = pytest.mark.cpu_ok

K = 3


class _ProgramDrafter:
    def spec_step(self, *args, **kwargs):
        raise AssertionError("not called by the gate")


def _runner(drafter=None, version="v3", dp=1, penalty=0.0):
    runner = object.__new__(eSurgeRunner)
    runner.async_scheduling = True
    runner.drafter = drafter if drafter is not None else _ProgramDrafter()
    runner.num_draft_tokens = K
    runner.metadata = SimpleNamespace(version=version, data_parallel_size=dp)
    runner.executor_manager = SimpleNamespace(cache_group_configs=())
    runner.model = SimpleNamespace()
    runner._model_uses_vlm_inputs = lambda: False
    runner.sequence_buffer = SimpleNamespace(
        frequency_penalties=np.full((4,), penalty, np.float32),
        presence_penalties=np.zeros((4,), np.float32),
        repetition_penalties=np.ones((4,), np.float32),
    )
    return runner


def _plan(*, async_safe=True, windows=None, drafts=None):
    windows = {"a": 1 + K, "b": 1 + K, "c": 1} if windows is None else windows
    drafts = {"a": [-1] * K, "b": [-1] * K} if drafts is None else drafts
    return SimpleNamespace(
        async_scheduling=True,
        async_safe=async_safe,
        total_num_scheduled_tokens=sum(windows.values()),
        num_scheduled_tokens=windows,
        scheduled_spec_decode_tokens=drafts,
        pending_structured_output_tokens=False,
    )


def test_verify_windows_of_one_plus_k_are_deferred():
    assert _runner().can_dispatch_next_before_async_drain(_plan())


@pytest.mark.parametrize(
    ("runner_kwargs", "plan_kwargs"),
    [
        ({}, {"async_safe": False}),  # the core did not mark the plan async-safe
        ({}, {"windows": {"a": 5}, "drafts": {}}),  # a chunk, not a verify window
        ({}, {"windows": {"a": 3}, "drafts": {"a": [-1, -1]}}),  # a trimmed window (budgeted, sync only)
        ({"drafter": SimpleNamespace()}, {}),  # a drafter that drafts on the host
        ({"version": "v2"}, {}),  # host-built position-dependent KV write map
        ({"dp": 2}, {}),  # rank-major DP rows
        ({"penalty": 0.5}, {}),  # penalties read host token history
    ],
)
def test_steps_the_device_rewrite_cannot_serve_stay_synchronous(runner_kwargs, plan_kwargs):
    assert not _runner(**runner_kwargs).can_dispatch_next_before_async_drain(_plan(**plan_kwargs))


def _plain_decode_runner(model):
    runner = object.__new__(eSurgeRunner)
    runner.async_scheduling = True
    runner.drafter = None
    runner.model = model
    runner.requests = {}
    runner._model_uses_vlm_inputs = lambda: False
    runner.sequence_buffer = SimpleNamespace(
        no_penalties=True,
        bad_words_token_ids=None,
        frequency_penalties=np.zeros((4,), np.float32),
        presence_penalties=np.zeros((4,), np.float32),
        repetition_penalties=np.ones((4,), np.float32),
    )
    return runner


def _plain_decode_plan(windows=None):
    windows = {"a": 1, "b": 1} if windows is None else windows
    return SimpleNamespace(
        async_scheduling=True,
        total_num_scheduled_tokens=sum(windows.values()),
        num_scheduled_tokens=windows,
        scheduled_new_reqs=(),
        scheduled_spec_decode_tokens={},
        pending_structured_output_tokens=False,
    )


def test_tokens_to_end_side_input_allows_async_overlap_and_delayed_repair():
    """Models requesting only ``tokens_to_end`` (e.g. DeepSeek-V4.1 CED skip without Engram)
    depend only on window offsets and ``num_tokens_no_spec``, never host ``token_ids``, so
    async overlap and delayed placeholder repair stay enabled.
    """
    from easydel.inference.esurge.multimodal.side_inputs import (
        TOKENS_TO_END,
        TokensToEndSideInputProvider,
        model_side_input_specs,
    )
    from easydel.infra.side_inputs import SideInputWindow

    model = SimpleNamespace(esurge_requires_tokens_to_end=True)
    assert list(model_side_input_specs(model)) == [TOKENS_TO_END]

    runner = _plain_decode_runner(model)
    plan = _plain_decode_plan()
    assert runner.can_dispatch_next_before_async_drain(plan)
    assert runner._can_delay_async_result_repair(
        scheduler_output=plan,
        return_async_output=True,
        is_vlm_model=False,
        frequency_penalties_cpu=runner.sequence_buffer.frequency_penalties,
        presence_penalties_cpu=runner.sequence_buffer.presence_penalties,
        repetition_penalties_cpu=runner.sequence_buffer.repetition_penalties,
    )

    provider = TokensToEndSideInputProvider()
    real_tokens = np.array([10, 20, 30, 42], dtype=np.int32)
    placeholder_tokens = np.array([10, 20, 30, 0], dtype=np.int32)
    out_real = provider.build([SideInputWindow(real_tokens, None, 3, 4, 4)], num_tokens=4)
    out_placeholder = provider.build([SideInputWindow(placeholder_tokens, None, 3, 4, 4)], num_tokens=4)
    assert np.array_equal(out_real[TOKENS_TO_END], out_placeholder[TOKENS_TO_END])
    assert int(out_placeholder[TOKENS_TO_END][0]) == 0


def test_host_token_history_side_input_stays_synchronous():
    """Models with host-token-history side inputs (e.g. Engram ``engram_hash_ids``)
    still disable async overlap and delayed repair even when ``tokens_to_end`` is also active.
    """
    from easydel.infra.side_inputs import SideInputSpec

    class _EngramModel:
        esurge_requires_tokens_to_end = True

        def esurge_side_input_specs(self):
            return {"engram_hash_ids": SideInputSpec((2, 6), np.int32, 0)}

    runner = _plain_decode_runner(_EngramModel())
    plan = _plain_decode_plan()
    assert not runner.can_dispatch_next_before_async_drain(plan)
    assert not runner._can_delay_async_result_repair(
        scheduler_output=plan,
        return_async_output=True,
        is_vlm_model=False,
        frequency_penalties_cpu=runner.sequence_buffer.frequency_penalties,
        presence_penalties_cpu=runner.sequence_buffer.presence_penalties,
        repetition_penalties_cpu=runner.sequence_buffer.repetition_penalties,
    )


def test_token_types_request_state_forces_sync_step():
    """Requests carrying ``req_state.token_types`` without vision features still force synchronous execution."""
    from easydel.inference.esurge.runners.model_runner import TOKEN_TYPES, eSurgeRunner

    model = SimpleNamespace(esurge_requires_token_types=True)
    runner = _plain_decode_runner(model)
    runner.requests = {
        "a": SimpleNamespace(
            has_vision=False,
            prefill_inputs_embeds=None,
            prefill_position_ids=None,
            prefill_rope_deltas=None,
            token_types=np.array([0, 1, 0, 1], dtype=np.int32),
        )
    }
    plan = _plain_decode_plan()
    assert TOKEN_TYPES in eSurgeRunner._model_side_input_specs_cached(runner)
    assert runner._step_requires_sync_vlm_or_side_inputs(plan) is True
    runner.requests["a"].token_types = None
    assert runner._step_requires_sync_vlm_or_side_inputs(plan) is False


def test_state_packer_budget_host_invariant_multihost(monkeypatch):
    """Multi-host GPU jobs use a host-invariant StatePacker budget to prevent collective plan divergence."""
    import jax
    from easydel.inference.esurge.runners.executors.model_executor import (
        _DEFAULT_MAX_PACKED_BYTES,
        _resolve_state_packer_budget_bytes,
    )

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    assert _resolve_state_packer_budget_bytes() == _DEFAULT_MAX_PACKED_BYTES
