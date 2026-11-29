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

from __future__ import annotations

import numpy as np
import pytest
from easydel.environments.harnesses import GatewayTurnOutput, HarnessTITOGateway
from easydel.inference.esurge.engine.output_pipeline import OutputPipeline
from easydel.inference.esurge.engine.registry import RequestRecord, RequestRegistry
from easydel.inference.esurge.engine_types import EngineCoreOutput, EngineCoreOutputs
from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput
from easydel.inference.esurge.outputs import LogprobsLists
from easydel.inference.esurge.runners.execution_manager import (
    _SNAPSHOT_DROP_INDEX,
    _pack_dp_local_snapshot_indices,
)
from easydel.inference.sampling_params import SamplingParams


@pytest.mark.cpu_ok
def test_detokenize_false_skips_detokenizer_and_preserves_tokens_logprobs_and_finish():
    """Requests with detokenize=False and no stop strings must bypass detokenizer calls."""
    registry = RequestRegistry(max_outputs=None)
    decode_calls = 0
    reset_calls: list[str] = []

    class _ExplodingDetokenizer:
        def decode_batch(self, requests):
            nonlocal decode_calls
            decode_calls += len(requests)
            raise AssertionError("detokenizer.decode_batch should not be called when detokenize=False")

        def reset(self, request_id: str) -> None:
            reset_calls.append(request_id)

    sp = SamplingParams(max_tokens=8, temperature=1.0, logprobs=0, detokenize=False)
    req_id = "rl-req-0"
    rec = RequestRecord(prompt="", prompt_token_ids=[1, 2], sampling_params=sp)
    ro = RequestOutput(
        request_id=req_id,
        prompt="",
        prompt_token_ids=[1, 2],
        outputs=[CompletionOutput(index=0, text="", token_ids=[])],
        finished=False,
    )
    registry.register(req_id, rec, ro)
    finish_ev = registry.get_finish_event(req_id)
    assert finish_ev is not None and not finish_ev.is_set()

    pipeline = OutputPipeline(
        registry=registry,
        detokenizer_client=_ExplodingDetokenizer(),
        eos_token_ids=(2,),
        decode_interval_tokens=1,
        decode_interval_secs=0.0,
        prefix_cache_page_size=128,
        on_stop_strings=lambda _stops: None,
        on_activity=lambda: None,
        on_fatal=lambda _exc, _ctx: None,
    )

    step1 = {
        0: EngineCoreOutputs(
            outputs=[
                EngineCoreOutput(
                    request_id=req_id,
                    new_token_ids=[10, 11],
                    new_logprobs=LogprobsLists([[10], [11]], [[-0.25], [-0.5]], [0, 1]),
                )
            ]
        )
    }
    pipeline._process_engine_outputs(step1)
    assert decode_calls == 0
    assert not finish_ev.is_set()
    assert list(ro.outputs[0].token_ids) == [10, 11]

    step2 = {
        0: EngineCoreOutputs(
            outputs=[
                EngineCoreOutput(
                    request_id=req_id,
                    new_token_ids=[12],
                    new_logprobs=LogprobsLists([[12]], [[-0.75]], [0]),
                    finish_reason="stop",
                )
            ]
        )
    }
    pipeline._process_engine_outputs(step2)
    assert decode_calls == 0
    assert reset_calls == []
    assert ro.finished is True
    assert finish_ev.is_set()
    assert list(ro.outputs[0].token_ids) == [10, 11, 12]
    assert ro.outputs[0].finish_reason == "stop"
    assert len(ro.outputs[0].logprobs or []) == 3
    assert [lp[tok] for tok, lp in zip([10, 11, 12], ro.outputs[0].logprobs, strict=True)] == [
        -0.25,
        -0.5,
        -0.75,
    ]


@pytest.mark.cpu_ok
def test_pack_dp_local_snapshot_indices_handles_rank_local_and_cross_rank():
    """Rank-local (row, slot) pairs pack cleanly per DP rank; cross-rank pairs fall back to None."""
    # 4 DP ranks, 4 rows/rank (16 global rows), 8 slots/rank (32 global slots).
    rows = [1, 3, 5, 14]  # ranks 0, 0, 1, 3
    slots = [2, 7, 11, 29]  # ranks 0 (2,7), 1 (3), 3 (5)
    packed_save = _pack_dp_local_snapshot_indices(
        rows,
        slots,
        dp_size=4,
        rows_per_rank=4,
        slots_per_rank=8,
        pad_rows=False,
    )
    assert packed_save is not None
    rows_np, slots_np = packed_save
    assert rows_np.shape == (4, 4)
    assert slots_np.shape == (4, 4)
    np.testing.assert_array_equal(rows_np[0], [1, 3, 0, 0])
    np.testing.assert_array_equal(slots_np[0], [2, 7, _SNAPSHOT_DROP_INDEX, _SNAPSHOT_DROP_INDEX])
    np.testing.assert_array_equal(rows_np[1], [1, 0, 0, 0])
    np.testing.assert_array_equal(slots_np[1], [3, _SNAPSHOT_DROP_INDEX, _SNAPSHOT_DROP_INDEX, _SNAPSHOT_DROP_INDEX])
    np.testing.assert_array_equal(rows_np[2], [0, 0, 0, 0])
    np.testing.assert_array_equal(slots_np[2], [_SNAPSHOT_DROP_INDEX] * 4)
    np.testing.assert_array_equal(rows_np[3], [2, 0, 0, 0])
    np.testing.assert_array_equal(slots_np[3], [5, _SNAPSHOT_DROP_INDEX, _SNAPSHOT_DROP_INDEX, _SNAPSHOT_DROP_INDEX])

    packed_restore = _pack_dp_local_snapshot_indices(
        rows,
        slots,
        dp_size=4,
        rows_per_rank=4,
        slots_per_rank=8,
        pad_rows=True,
    )
    assert packed_restore is not None
    r_rows, r_slots = packed_restore
    np.testing.assert_array_equal(r_rows[0], [1, 3, _SNAPSHOT_DROP_INDEX, _SNAPSHOT_DROP_INDEX])
    np.testing.assert_array_equal(r_slots[0], [2, 7, 0, 0])

    # Cross-rank pair (row 0 on rank 0, slot 9 on rank 1) must fall back to None.
    assert (
        _pack_dp_local_snapshot_indices(
            [0],
            [9],
            dp_size=4,
            rows_per_rank=4,
            slots_per_rank=8,
            pad_rows=False,
        )
        is None
    )


@pytest.mark.cpu_ok
def test_harness_tito_gateway_uses_high_socket_backlog():
    """HarnessTITOGateway must raise TCP listen backlog well above stdlib default 5 for high-concurrency RL."""
    gw = HarnessTITOGateway(
        generate_fn=lambda _toks, _msgs, _tools: GatewayTurnOutput(token_ids=[1], text="ok"),
        encode_messages_fn=lambda _msgs, _tools: [1],
        host="127.0.0.1",
        port=0,
    )
    try:
        assert gw._server.request_queue_size >= 256
    finally:
        gw.close()
