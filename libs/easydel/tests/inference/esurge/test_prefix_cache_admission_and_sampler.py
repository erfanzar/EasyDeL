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

"""Regression tests for coalesced async stream admission, non-power-of-two sampler layouts, and token-indexed logits."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.inference.esurge.esurge_engine import eSurge
from easydel.inference.esurge.runners.execution_manager import ExecutionManager
from easydel.inference.esurge.runners.executors.sampler_executor import SamplerRuntime
from easydel.inference.sampling_params import SamplingParams


class _FakeTokenizerClient:
    def __init__(self, *, fail_prompts: set[str] | None = None):
        self.fail_prompts = set(fail_prompts or ())
        self.batch_calls: list[list[str]] = []
        self.single_calls: list[tuple[str, str]] = []

    def tokenize(self, request_id: str, prompt: str) -> list[int]:
        self.single_calls.append((request_id, prompt))
        if prompt in self.fail_prompts:
            raise ValueError(f"bad prompt: {prompt}")
        return [1, len(prompt)]

    def tokenize_batch(self, prompts: list[str]) -> list[list[int]]:
        self.batch_calls.append(list(prompts))
        if any(p in self.fail_prompts for p in prompts):
            raise ValueError("batch contains failing prompt")
        return [[1, len(p)] for p in prompts]


def _make_astream_engine(tok_client: _FakeTokenizerClient):
    engine = eSurge.__new__(eSurge)
    engine._tokenizer_client = tok_client
    counter = {"n": 0}
    submitted_batches: list[list] = []
    released: list[str] = []
    aborted: list[str] = []

    def _gen_id() -> str:
        counter["n"] += 1
        return f"req-{counter['n']}"

    engine._generate_request_id = _gen_id
    engine._prepare_sampling_params_for_request = lambda sp, **kwargs: sp
    engine._ensure_scheduler_running = lambda **kwargs: None
    engine._release_output_consumer = lambda rid: released.append(rid)
    engine.abort_request = lambda rid: aborted.append(rid)
    engine._admission = SimpleNamespace(rollback_request=lambda rid, children: None)

    def _add_request(
        request_id,
        prompt,
        sampling_params,
        *,
        prompt_token_ids=None,
        tool_parser_request=None,
        defer_scheduler_enqueue=False,
    ):
        rec = SimpleNamespace(request_id=request_id, prompt=prompt, prompt_token_ids=prompt_token_ids)
        if defer_scheduler_enqueue:
            return [rec]
        submitted_batches.append([rec])
        return None

    engine._add_request = _add_request
    engine._submit_scheduler_requests = lambda records: submitted_batches.append(list(records))

    async def _aiter(request_id: str, *, stopped_message: str):
        yield SimpleNamespace(request_id=request_id, finished=True)

    engine._aiter_request_snapshots = _aiter
    return engine, submitted_batches, released, aborted


def test_astream_coalesces_concurrent_arrivals_into_single_batch_tokenize_and_submit():
    tok_client = _FakeTokenizerClient()
    engine, submitted_batches, released, aborted = _make_astream_engine(tok_client)

    async def _run():
        async def _consume(i: int) -> str:
            last = None
            async for out in engine.astream(f"prompt-{i}", SamplingParams(max_tokens=4), request_id=f"r-{i}"):
                last = out.request_id
            return last

        return await asyncio.gather(*(_consume(i) for i in range(16)))

    ids = asyncio.run(_run())
    assert ids == [f"r-{i}" for i in range(16)]
    assert len(tok_client.batch_calls) == 1
    assert len(tok_client.batch_calls[0]) == 16
    assert tok_client.single_calls == []
    assert len(submitted_batches) == 1
    assert len(submitted_batches[0]) == 16
    assert len(released) == 16
    assert aborted == []


def test_astream_isolates_per_request_tokenization_errors():
    tok_client = _FakeTokenizerClient(fail_prompts={"bad-prompt"})
    engine, submitted_batches, _released, _aborted = _make_astream_engine(tok_client)

    async def _run():
        async def _consume(prompt: str, rid: str):
            async for out in engine.astream(prompt, SamplingParams(max_tokens=4), request_id=rid):
                return out.request_id

        return await asyncio.gather(
            _consume("good-1", "r-1"),
            _consume("bad-prompt", "r-bad"),
            _consume("good-2", "r-2"),
            return_exceptions=True,
        )

    results = asyncio.run(_run())
    assert results[0] == "r-1"
    assert isinstance(results[1], ValueError)
    assert results[2] == "r-2"
    assert len(submitted_batches) == 1
    assert [r.request_id for r in submitted_batches[0]] == ["r-1", "r-2"]


def test_astream_cancelled_caller_does_not_leak_request():
    tok_client = _FakeTokenizerClient()
    engine, submitted_batches, _released, _aborted = _make_astream_engine(tok_client)

    async def _run():
        async def _consume(rid: str):
            async for out in engine.astream("hello", SamplingParams(max_tokens=4), request_id=rid):
                return out.request_id

        t_cancel = asyncio.create_task(_consume("r-cancel"))
        t_keep = asyncio.create_task(_consume("r-keep"))
        t_cancel.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_cancel
        kept = await t_keep
        return kept

    assert asyncio.run(_run()) == "r-keep"
    assert len(submitted_batches) == 1
    assert [r.request_id for r in submitted_batches[0]] == ["r-keep"]


def test_sampler_prefix_layout_accepts_non_power_of_two_and_token_indexed_logits():
    dev = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(dev)

    captured: dict[str, object] = {}

    class _FakeSamplerExecutor:
        _logits_sharding = sharding

        def get_compiled(self, *, num_tokens: int, padded_num_reqs: int, greedy: bool = False):
            def _fn(packed_f32, packed_i32, packed_misc_i32, compact_logits, rng_key, token_counts):
                captured["compact_logits"] = np.asarray(compact_logits)
                captured["req_num_tokens"] = np.asarray(packed_i32[6])
                tokens = jnp.argmax(compact_logits, axis=-1).astype(jnp.int32)
                valid = (jnp.arange(padded_num_reqs) < packed_misc_i32[0]) & (packed_i32[4] != 0)
                return rng_key, jnp.where(valid, tokens, -1), valid, token_counts

            return _fn

        def get_top_p_compiled(self, *, padded_num_reqs: int):
            return None

    runtime = SamplerRuntime(
        sampler_executor=_FakeSamplerExecutor(),
        vocab_size=8,
        max_num_reqs=8,
        min_input_pad=1,
        sampler_sharding=sharding,
        empty_sharding=sharding,
    )

    # 3 live rows padded to 4, with token-indexed logits of shape [6, 8]:
    # row 0 -> token 1 (argmax 5), row 1 -> token 3 (argmax 2), row 2 -> token 4 (argmax 7).
    logits_np = np.zeros((6, 8), dtype=np.float32)
    logits_np[1, 5] = 10.0
    logits_np[3, 2] = 10.0
    logits_np[4, 7] = 10.0
    logits = jax.device_put(jnp.asarray(logits_np), sharding)
    rng_key = jax.device_put(jax.random.PRNGKey(0), sharding)

    scatter_called = {"n": 0}
    orig_scatter = runtime._scatter_sampler_outputs

    def _counting_scatter(*args, **kwargs):
        scatter_called["n"] += 1
        return orig_scatter(*args, **kwargs)

    runtime._scatter_sampler_outputs = _counting_scatter

    _, out_tokens, out_valid, _ = runtime.sample_tokens(
        num_tokens=6,
        padded_num_reqs=4,
        sampler_padded_num_reqs=4,
        sampler_num_reqs=3,
        sampler_total_tokens=5,
        req_num_tokens_full_cpu=np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int32),
        logits=logits,
        rng_key=rng_key,
        gather_positions_cpu=np.array([0, 1, 2, 0], dtype=np.int32),
        sampling_seeds_cpu=np.array([0, 1, 2, 7], dtype=np.int32),
        scatter_positions_cpu=np.array([0, 1, 2, 7], dtype=np.int32),
        compact_window_row_indices_cpu=np.array([0, 1, 2, 0], dtype=np.int32),
        compact_scheduled_cpu=np.array([2, 2, 1, 0], dtype=np.int32),
        compact_seq_lens_cpu=np.array([10, 20, 30, 0], dtype=np.int32),
        compact_active_mask_cpu=np.array([True, True, True, False]),
        compact_temperature_cpu=np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32),
        compact_top_p_cpu=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        compact_top_k_cpu=np.zeros((4,), dtype=np.int32),
        compact_min_p_cpu=np.zeros((4,), dtype=np.float32),
        compact_frequency_penalties_cpu=np.zeros((4,), dtype=np.float32),
        compact_presence_penalties_cpu=np.zeros((4,), dtype=np.float32),
        compact_repetition_penalties_cpu=np.ones((4,), dtype=np.float32),
        need_penalties=False,
        logits_gather_positions_cpu=np.array([1, 3, 4, 0], dtype=np.int32),
    )

    # Non-power-of-two contiguous prefix scatter returns directly without scatter kernel.
    assert scatter_called["n"] == 0
    # req_num_tokens must stay indexed by model row [0, 1, 2], NOT token index [1, 3, 4].
    np.testing.assert_array_equal(captured["req_num_tokens"][:3], np.array([10, 20, 30], dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(out_tokens), np.array([5, 2, 7, -1], dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(out_valid), np.array([True, True, True, False]))


def test_greedy_fastpath_handles_non_power_of_two_and_sparse_windows():
    """Verify ExecutionManager takes in-step greedy fastpath for dense non-pow2 and sparse layouts."""
    dev = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(dev)

    manager = ExecutionManager.__new__(ExecutionManager)
    manager.model = SimpleNamespace(mesh=SimpleNamespace(is_mpmd=False))
    manager._model_executor = SimpleNamespace(_uses_mpmd_mesh=lambda: False, last_pipeline_stats=lambda: {})
    manager._batch_preparer = SimpleNamespace(
        _uses_spmd_dp=lambda: False,
        last_prep_stats={},
        last_logits_indices_cpu=np.arange(8, dtype=np.int32),
    )
    manager._pp_microbatch = None
    manager._slot_indexed_state = False
    manager._verbose = False
    manager._debug_mode = False
    manager.host_payloads_replicated = False
    manager.kv_pages = None
    manager.rng_key = jax.device_put(jax.random.PRNGKey(0), sharding)
    manager._empty_sharding = sharding
    manager._req_num_tokens_placeholder = jax.device_put(jnp.zeros((8,), dtype=jnp.int32), sharding)
    manager._spmd_model_req_bucket_by_tokens = {16: 8}
    manager._greedy_mask_cache = None
    manager._greedy_total_tokens_cache = {}
    manager._require_precompiled_variants = lambda **kwargs: None

    runtime = SamplerRuntime(
        sampler_executor=SimpleNamespace(),
        vocab_size=8,
        max_num_reqs=8,
        min_input_pad=1,
        sampler_sharding=sharding,
        empty_sharding=sharding,
    )
    manager.sampler_runtime = runtime
    manager._sampler_token_counts = runtime._sampler_token_counts

    bm = SimpleNamespace(input_ids_buf=jax.device_put(jnp.zeros((16,), dtype=jnp.int32), sharding))
    manager.prepare_batch_metadata = lambda **kwargs: (
        bm,
        bm.input_ids_buf,
        bm.input_ids_buf,
        jax.device_put(jnp.zeros((8,), dtype=jnp.int32), sharding),
        jax.device_put(jnp.zeros((8,), dtype=jnp.bool_), sharding),
    )

    greedy_vec = jax.device_put(jnp.array([10, 11, 12, 13, 14, 15, 16, 17], dtype=jnp.int32), sharding)
    manager.execute_model = lambda **kwargs: SimpleNamespace(
        logits=jax.device_put(jnp.zeros((8, 8), dtype=jnp.bfloat16), sharding),
        hidden_states=jax.device_put(jnp.zeros((8, 4), dtype=jnp.bfloat16), sharding),
        greedy_tokens=greedy_vec,
    )
    manager.sample_tokens = lambda **kwargs: (_ for _ in ()).throw(AssertionError("should not fall back to sampler"))

    # Sparse non-power-of-two window: active scheduled rows at indices 0, 3, 7; row 3 still prefilling (seq_len < req_len).
    out_tokens, valid_mask, _, _, _, _, metrics = manager.execute(
        num_tokens=16,
        scheduled_full_cpu=np.array([1, 0, 0, 1, 0, 0, 0, 1], dtype=np.int32),
        req_num_tokens_full_cpu=np.array([5, 5, 5, 10, 5, 5, 5, 5], dtype=np.int32),
        active_mask_full_cpu=np.array([True, True, False, True, False, False, False, True]),
        window_row_indices_cpu=np.arange(8, dtype=np.int32),
        input_ids_buf=bm.input_ids_buf,
        position_ids_buf=bm.input_ids_buf,
        padded_num_reqs=8,
        token_ids_cpu=np.zeros((8, 16), dtype=np.int32),
        num_computed_tokens_cpu=np.array([5, 0, 0, 5, 0, 0, 0, 5], dtype=np.int32),
        temperature_cpu=np.zeros((8,), dtype=np.float32),
        top_p_cpu=np.ones((8,), dtype=np.float32),
        top_k_cpu=np.zeros((8,), dtype=np.int32),
        min_p_cpu=np.zeros((8,), dtype=np.float32),
        frequency_penalties_cpu=np.zeros((8,), dtype=np.float32),
        presence_penalties_cpu=np.zeros((8,), dtype=np.float32),
        repetition_penalties_cpu=np.ones((8,), dtype=np.float32),
        page_table_cpu=np.zeros((8, 2), dtype=np.int32),
        wait_for_outputs=True,
    )

    assert metrics["greedy_argmax_fastpath"] == 1
    np.testing.assert_array_equal(
        np.asarray(valid_mask),
        np.array([True, False, False, False, False, False, False, True]),
    )
    np.testing.assert_array_equal(
        np.asarray(out_tokens),
        np.array([10, -1, -1, -1, -1, -1, -1, 17], dtype=np.int32),
    )


def test_admit_stream_request_async_aborts_and_releases_when_cancelled_after_set_result():
    """Cancelling a caller after fut.set_result(rid) ran but before await resumes must abort and release its lease."""
    tok_client = _FakeTokenizerClient()
    engine, submitted_batches, released, aborted = _make_astream_engine(tok_client)

    async def _run():
        caller_task: asyncio.Task[str] | None = None
        orig_submit = engine._submit_scheduler_requests

        def _submit_and_cancel_caller(records):
            orig_submit(records)
            # Schedule cancellation right after fut.set_result(rid) runs on this tick,
            # before caller_task resumes from `await future`.
            assert caller_task is not None
            asyncio.get_running_loop().call_soon(caller_task.cancel)

        engine._submit_scheduler_requests = _submit_and_cancel_caller

        async def _call():
            return await engine._admit_stream_request_async(
                "hello",
                SamplingParams(max_tokens=4),
                request_id="r-late-cancel",
            )

        caller_task = asyncio.create_task(_call())
        with pytest.raises(asyncio.CancelledError):
            await caller_task

    asyncio.run(_run())
    assert len(submitted_batches) == 1
    assert aborted == ["r-late-cancel"]
    assert released == ["r-late-cancel"]


def test_flush_async_stream_admissions_cancellation_clears_task_and_unblocks_pending():
    """Cancelling the flusher task must propagate CancelledError, clear state['task'], cancel unsettled futures,
    and allow subsequent admissions to run cleanly."""
    import threading

    started = threading.Event()
    release = threading.Event()

    class _BlockingTokenizerClient(_FakeTokenizerClient):
        def tokenize(self, request_id: str, prompt: str) -> list[int]:
            self.single_calls.append((request_id, prompt))
            if prompt == "block-me":
                started.set()
                release.wait(timeout=5.0)
            return [1, len(prompt)]

        def tokenize_batch(self, prompts: list[str]) -> list[list[int]]:
            self.batch_calls.append(list(prompts))
            if "block-me" in prompts:
                started.set()
                release.wait(timeout=5.0)
            return [[1, len(p)] for p in prompts]

    tok_client = _BlockingTokenizerClient()
    engine, _submitted, _released, _aborted = _make_astream_engine(tok_client)

    async def _run():
        loop = asyncio.get_running_loop()
        t_inflight = asyncio.create_task(
            engine._admit_stream_request_async("block-me", SamplingParams(max_tokens=4), request_id="r-inflight")
        )
        try:
            # Wait until the flusher has popped r-inflight and entered run_in_executor.
            deadline = loop.time() + 5.0
            while not started.is_set():
                if loop.time() >= deadline:
                    raise AssertionError("Timed out waiting for async admission flusher to enter tokenizer.")
                await asyncio.sleep(0.005)

            # Queue a second request into state["pending"] while the first is in flight.
            t_queued = asyncio.create_task(
                engine._admit_stream_request_async("queued-next", SamplingParams(max_tokens=4), request_id="r-queued")
            )
            await asyncio.sleep(0)

            state = engine._async_admission_batches[loop]
            flusher_task = state["task"]
            assert flusher_task is not None and not flusher_task.done()

            flusher_task.cancel()
        finally:
            release.set()

        with pytest.raises(asyncio.CancelledError):
            await flusher_task

        # Flusher must not have swallowed CancelledError into single-prompt retries
        # (only the initial len==1 _tokenize_prompts call should have run),
        # must have cleared state["task"], and must have unblocked both callers.
        assert tok_client.single_calls == [("r-inflight", "block-me")]
        assert state["task"] is None
        assert state["pending"] == []

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(t_inflight, timeout=1.0)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(t_queued, timeout=1.0)

        # A subsequent arrival must spawn a fresh flusher and succeed.
        admitted_id = await asyncio.wait_for(
            engine._admit_stream_request_async("fresh", SamplingParams(max_tokens=4), request_id="r-fresh"),
            timeout=1.0,
        )
        assert admitted_id == "r-fresh"

    asyncio.run(_run())


def test_api_server_native_astream_disconnect_releases_output_consumer():
    """Closing/disconnecting a native astream response in eSurgeApiServer must release the engine output lease."""
    from contextlib import asynccontextmanager

    from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput
    from easydel.inference.esurge.server.api_server import eSurgeApiServer

    tok_client = _FakeTokenizerClient()
    engine, _submitted, released, aborted = _make_astream_engine(tok_client)

    async def _aiter(request_id: str, *, stopped_message: str):
        yield RequestOutput(
            request_id=request_id,
            prompt="hello",
            prompt_token_ids=[1, 2],
            outputs=[CompletionOutput(index=0, text="tok1", token_ids=[4], finish_reason=None)],
            finished=False,
            accumulated_text="tok1",
            num_generated_tokens=1,
        )
        await asyncio.Event().wait()

    engine._aiter_request_snapshots = _aiter

    async def _run():
        server = object.__new__(eSurgeApiServer)
        server._prepare_sampling_params = lambda *_: SamplingParams(max_tokens=4)
        server._record_api_key_usage = lambda *_: None
        server._observe_api_key_stream_usage = lambda *_, **__: None
        server.metrics = SimpleNamespace(total_tokens_generated=0)

        @asynccontextmanager
        async def _slot(**_kwargs):
            yield

        server._acquire_generation_slot = _slot
        raw_request = SimpleNamespace(is_disconnected=lambda: asyncio.sleep(0, result=False))
        response = await server._handle_completion_streaming(
            SimpleNamespace(model="model"), engine, "hello", "req-sse-1", raw_request
        )
        first_chunk = await anext(response.body_iterator)
        assert "tok1" in first_chunk
        await response.body_iterator.aclose()

    asyncio.run(_run())
    assert released == ["req-sse-1"]
    assert "req-sse-1" in aborted


def test_sampler_runtime_bypasses_cache_and_preserves_replication_flag_on_multihost_broadcast(monkeypatch):
    """When host_payload_broadcast_needed is True:
    1. _sampler_host_payload_cache is neither read nor written so every process enters broadcast_one_to_all.
    2. Mutating payload_replicated after broadcasting sampler_host_payload does not mis-mark
       logits_gather_cpu, constraints, or scatter_positions_cpu as replicated.
    """
    from easydel.inference.esurge.runners.executors import sampler_executor as se_mod
    from easydel.inference.sampling_processors import SamplingConstraints

    dev = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(dev)

    class _FakeSamplerExecutor:
        _logits_sharding = sharding

        def get_compiled(self, *, num_tokens: int, padded_num_reqs: int, greedy: bool = False):
            def _fn(packed_f32, packed_i32, packed_misc_i32, compact_logits, rng_key, token_counts):
                tokens = jnp.argmax(compact_logits, axis=-1).astype(jnp.int32)
                valid = (jnp.arange(padded_num_reqs) < packed_misc_i32[0]) & (packed_i32[4] != 0)
                return rng_key, jnp.where(valid, tokens, -1), valid, token_counts

            return _fn

        def get_top_p_compiled(self, *, padded_num_reqs: int):
            return None

    broadcast_calls: list[object] = []
    put_flags: list[bool | None] = []

    monkeypatch.setattr(se_mod, "host_payload_broadcast_needed", lambda rep=None: not bool(rep))
    monkeypatch.setattr(se_mod, "device_put_equality_check_redundant", lambda rep=None: bool(rep))
    monkeypatch.setattr(
        se_mod.multihost_utils,
        "broadcast_one_to_all",
        lambda x: broadcast_calls.append(x) or x,
    )

    def _spy_put(values, shardings, *, host_payloads_replicated=None):
        put_flags.append(host_payloads_replicated)
        return jax.device_put(values, shardings)

    monkeypatch.setattr(se_mod, "put_host_payload", _spy_put)

    runtime = SamplerRuntime(
        sampler_executor=_FakeSamplerExecutor(),
        vocab_size=8,
        max_num_reqs=8,
        min_input_pad=1,
        sampler_sharding=sharding,
        empty_sharding=sharding,
        host_payloads_replicated=False,
    )

    logits_np = np.zeros((6, 8), dtype=np.float32)
    logits_np[2, 4] = 10.0
    logits_np[0, 1] = 10.0
    logits_np[1, 6] = 10.0
    logits = jax.device_put(jnp.asarray(logits_np), sharding)
    rng_key = jax.device_put(jax.random.PRNGKey(0), sharding)
    constraints = SamplingConstraints.from_entries(bias=[(0, 3, 0.5)], restricted=[], allowed=[], banned=[])

    call_kwargs = dict(
        num_tokens=6,
        padded_num_reqs=4,
        sampler_padded_num_reqs=4,
        sampler_num_reqs=3,
        sampler_total_tokens=5,
        req_num_tokens_full_cpu=np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int32),
        logits=logits,
        rng_key=rng_key,
        gather_positions_cpu=np.array([0, 1, 2, 0], dtype=np.int32),
        sampling_seeds_cpu=np.array([0, 1, 2, 0], dtype=np.int32),
        # Non-prefix scatter positions so scatter_positions_cpu hits put_host_payload.
        scatter_positions_cpu=np.array([1, 3, 2, 0], dtype=np.int32),
        compact_window_row_indices_cpu=np.array([0, 1, 2, 0], dtype=np.int32),
        compact_scheduled_cpu=np.array([2, 2, 1, 0], dtype=np.int32),
        compact_seq_lens_cpu=np.array([10, 20, 30, 0], dtype=np.int32),
        compact_active_mask_cpu=np.array([True, True, True, False]),
        compact_temperature_cpu=np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32),
        compact_top_p_cpu=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        compact_top_k_cpu=np.zeros((4,), dtype=np.int32),
        compact_min_p_cpu=np.zeros((4,), dtype=np.float32),
        compact_frequency_penalties_cpu=np.zeros((4,), dtype=np.float32),
        compact_presence_penalties_cpu=np.zeros((4,), dtype=np.float32),
        compact_repetition_penalties_cpu=np.ones((4,), dtype=np.float32),
        need_penalties=False,
        sampling_constraints=constraints,
        # Non-prefix logits gather positions so logits_gather_cpu hits put_host_payload.
        logits_gather_positions_cpu=np.array([2, 0, 1, 0], dtype=np.int32),
    )

    runtime.sample_tokens(**call_kwargs)
    runtime.sample_tokens(**call_kwargs)

    # Identical consecutive steps must still enter broadcast_one_to_all symmetrically and never populate the cache.
    assert len(broadcast_calls) == 2
    assert runtime._sampler_host_payload_cache is None
    # Per call: [sampler_host_payload (True), logits_gather_cpu (False), constraints (False), scatter_positions (False)].
    assert put_flags == [True, False, False, False, True, False, False, False]


def test_execution_manager_greedy_helpers_bypass_cache_and_broadcast_when_needed(monkeypatch):
    """_greedy_valid_mask_device and _greedy_total_tokens_device must bypass local caches and broadcast when
    host_payload_broadcast_needed is True."""
    from easydel.inference.esurge.runners import execution_manager as em_mod
    from jax.experimental import multihost_utils

    dev = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(dev)

    manager = ExecutionManager.__new__(ExecutionManager)
    manager._empty_sharding = sharding
    manager.host_payloads_replicated = False
    manager._greedy_mask_cache = None
    manager._greedy_total_tokens_cache = {}

    broadcast_calls: list[np.ndarray] = []
    put_flags: list[bool | None] = []

    monkeypatch.setattr(em_mod, "host_payload_broadcast_needed", lambda rep=None: not bool(rep))
    monkeypatch.setattr(
        multihost_utils,
        "broadcast_one_to_all",
        lambda x: broadcast_calls.append(np.asarray(x).copy()) or x,
    )

    def _spy_put(values, shardings, *, host_payloads_replicated=None):
        put_flags.append(host_payloads_replicated)
        return jax.device_put(values, shardings)

    monkeypatch.setattr(em_mod, "put_host_payload", _spy_put)

    mask = np.array([True, False, True, False], dtype=np.bool_)
    manager._greedy_valid_mask_device(mask)
    manager._greedy_valid_mask_device(mask)
    manager._greedy_total_tokens_device(16)
    manager._greedy_total_tokens_device(16)

    assert len(broadcast_calls) == 4
    assert put_flags == [True, True, True, True]
    assert manager._greedy_mask_cache is None
    assert manager._greedy_total_tokens_cache == {}


def test_batch_preparer_refreshes_last_logits_indices_after_multihost_broadcast(monkeypatch):
    """Non-zero ranks must observe broadcasted packed_i32_padded[1] in last_logits_indices_cpu for both sync and async prep."""
    from easydel.inference.esurge.runners.executors import batch_preparer as bp_mod
    from easydel.inference.esurge.runners.executors.batch_preparer import BatchMetadataPreparer

    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    n_tok, n_req, model_len, n_pages = 8, 4, 16, 2
    metadata = SimpleNamespace(
        version="v3",
        get_max_num_seqs=lambda: n_req,
        max_num_pages_per_req=n_pages,
        data_parallel_size=1,
        page_size=16,
        num_pages=0,
        num_slices_per_kv_cache_update_page=1,
        get_padded_num_slices=lambda tokens, reqs: tokens,
    )
    preparer = BatchMetadataPreparer(
        metadata=metadata,
        empty_sharding=sharding,
        max_num_tokens=n_tok,
        max_num_reqs=n_req,
        max_model_len=model_len,
        min_input_pad=1,
        input_sharding=sharding,
        host_payloads_replicated=False,
    )

    monkeypatch.setattr(bp_mod, "host_payload_broadcast_needed", lambda rep=None: not bool(rep))

    override_logits = {"vals": np.array([5, 6, 7, 1], dtype=np.int32)}

    def _fake_broadcast(host_payload):
        merged = list(host_payload)
        packed = np.array(merged[4], copy=True)
        packed[1] = override_logits["vals"]
        merged[4] = packed
        return tuple(merged)

    monkeypatch.setattr(preparer, "_broadcast_host_payload", _fake_broadcast)

    base_kwargs = dict(
        num_tokens_static=n_tok,
        scheduled_full_cpu=np.ones((n_req,), dtype=np.int32),
        active_mask_full_cpu=np.ones((n_req,), dtype=bool),
        input_ids_buf=None,
        position_ids_buf=None,
        token_ids_cpu=np.zeros((n_req, model_len), dtype=np.int32),
        num_computed_tokens_cpu=np.full((n_req,), 3, dtype=np.int32),
        temperature_cpu=np.zeros((n_req,), dtype=np.float32),
        top_p_cpu=np.ones((n_req,), dtype=np.float32),
        top_k_cpu=np.zeros((n_req,), dtype=np.int32),
        min_p_cpu=np.zeros((n_req,), dtype=np.float32),
        frequency_penalties_cpu=np.zeros((n_req,), dtype=np.float32),
        presence_penalties_cpu=np.zeros((n_req,), dtype=np.float32),
        repetition_penalties_cpu=np.ones((n_req,), dtype=np.float32),
        page_table_cpu=np.zeros((n_req, n_pages), dtype=np.int32),
        padded_num_reqs_in=n_req,
        page_table_version=1,
        window_row_indices_cpu=np.arange(n_req, dtype=np.int32),
    )

    preparer.prepare_batch_metadata(**base_kwargs)
    np.testing.assert_array_equal(preparer.last_logits_indices_cpu, np.array([5, 6, 7, 1], dtype=np.int32))
    np.testing.assert_array_equal(preparer._logits_indices_cpu, np.array([5, 6, 7, 1], dtype=np.int32))

    override_logits["vals"] = np.array([7, 4, 2, 0], dtype=np.int32)
    preparer.start_async_prep(**base_kwargs)
    res = preparer.get_async_prep_result()
    assert res is not None
    np.testing.assert_array_equal(preparer.last_logits_indices_cpu, np.array([7, 4, 2, 0], dtype=np.int32))
    np.testing.assert_array_equal(preparer._async_logits_indices_cpu, np.array([7, 4, 2, 0], dtype=np.int32))
