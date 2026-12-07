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

"""Host-only regressions for parser IDs, protocol tokens and monitoring ownership."""

import asyncio
import json
import socket
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest
from easydel.inference.esurge import monitoring
from easydel.inference.esurge.engine.monitoring_stack import MonitoringStack
from easydel.inference.esurge.engine.output_pipeline import OutputPipeline
from easydel.inference.esurge.engine.registry import RequestRecord, RequestRegistry
from easydel.inference.esurge.engine_types import EngineCoreOutput, EngineCoreOutputs, FinishReason
from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput
from easydel.inference.parsing.delegating_parser import DelegatingParser
from easydel.inference.sampling_params import SamplingParams
from easydel.inference.tools.parsers.hermes_tool_parser import HermesToolParser
from easydel.workers.esurge.pipeline import Detokenizer

pytestmark = pytest.mark.cpu_ok


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return [ord(character) for character in text]

    def decode(self, tokens, **kwargs):
        return "".join(chr(token) for token in tokens)

    def get_vocab(self):
        return {chr(value): value for value in range(128)}


class PublicParserView:
    """Expose the parser's public API without any private parser state."""

    __slots__ = ("delegate",)

    def __init__(self, delegate):
        self.delegate = delegate

    @property
    def reasoning_parser(self):
        return self.delegate.reasoning_parser

    def process_delta(self, *args):
        return self.delegate.process_delta(*args)

    def process_final(self, *args):
        return self.delegate.process_final(*args)

    def streamed_tool_call_id(self, index):
        return self.delegate.streamed_tool_call_id(index)


@pytest.mark.parametrize("call_count", [1, 2])
@pytest.mark.parametrize("stream_first", [False, True])
def test_output_pipeline_preserves_public_streamed_ids_through_finalization(call_count, stream_first):
    tokenizer = CharacterTokenizer()
    parser = PublicParserView(DelegatingParser(tool_parser=HermesToolParser(tokenizer)))
    text = "".join(
        "<tool_call>" + json.dumps({"name": f"lookup_{index}", "arguments": {"id": index}}) + "</tool_call>"
        for index in range(call_count)
    )
    tokens = tokenizer.encode(text)
    registry = RequestRegistry()
    output = RequestOutput(
        request_id="request",
        prompt="hello",
        prompt_token_ids=[1],
        outputs=[CompletionOutput(index=0, text="", token_ids=[])],
    )
    registry.register(
        "request",
        RequestRecord(
            prompt_token_ids=[1],
            sampling_params=SamplingParams(max_tokens=512, skip_special_tokens=False),
            delegating_parser=parser,
        ),
        output,
    )
    pipeline = OutputPipeline(
        registry=registry,
        detokenizer_client=Detokenizer(tokenizer, context_window=0),
        eos_token_ids=[],
        decode_interval_tokens=1 if stream_first else len(tokens) + 1,
        decode_interval_secs=1000.0,
        on_stop_strings=lambda matches: None,
        on_activity=lambda: None,
        on_fatal=lambda *args: pytest.fail("Output pipeline unexpectedly failed"),
    )
    pipeline.submit({0: EngineCoreOutputs(outputs=[EngineCoreOutput("request", tokens)], timestamp=1.0)})
    streamed_ids = {delta.index: delta.id for delta in output.delta_tool_calls or [] if delta.id}
    assert len(streamed_ids) == (call_count if stream_first else 0)
    pipeline.submit(
        {0: EngineCoreOutputs(outputs=[EngineCoreOutput("request", [], finish_reason=FinishReason.STOP)], timestamp=2.0)}
    )
    assert output.finished
    assert output.outputs[0].finish_reason == "tool_calls"
    assert len(output.tool_calls) == call_count
    assert [call.function.name for call in output.tool_calls] == [f"lookup_{index}" for index in range(call_count)]
    final_ids = [call.id for call in output.tool_calls]
    assert all(final_ids)
    assert len(set(final_ids)) == call_count
    for index, streamed_id in streamed_ids.items():
        assert final_ids[index] == streamed_id
    if not stream_first:
        assert {delta.index: delta.id for delta in output.delta_tool_calls if delta.id} == dict(enumerate(final_ids))


@pytest.mark.parametrize("tools", [None, [{"type": "function", "function": {"name": "lookup"}}]])
def test_kimi_protocol_markers_are_suppressed_only_when_tools_are_disabled(tools):
    markers = (
        "<|tool_calls_section_begin|>",
        "<|tool_calls_section_end|>",
        "<|tool_call_begin|>",
        "<|tool_call_end|>",
        "<|tool_call_argument_begin|>",
    )
    ordinary = ("tool", "stool", "toolbar", "<toolbar>", "tool_calls_section_begin", "<toolbox>")
    vocab = {token: index for index, token in enumerate((*markers, *ordinary))}
    from tests.inference.esurge.test_engine_stub_behaviors import _ChatStub

    engine = _ChatStub(SimpleNamespace(get_vocab=lambda: vocab))
    params = engine.chat([{"role": "user", "content": "hello"}], tools=tools)
    expected = {vocab[marker]: -100.0 for marker in markers} if not tools else None
    assert params.logit_bias == expected
    assert params.skip_special_tokens is (not bool(tools))


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _scrape(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        return response.read().decode()


@pytest.fixture
def clean_monitoring():
    if not monitoring.PROMETHEUS_AVAILABLE:
        pytest.skip("prometheus_client not installed")
    monitoring.stop_monitoring()
    try:
        yield
    finally:
        monitoring.stop_monitoring()


def test_disabled_stack_cannot_stop_unrelated_global_exporter(clean_monitoring):
    port = _free_port()
    server = monitoring.start_monitoring_server(prometheus_port=port)
    stack = MonitoringStack(info=lambda *args: None)
    stack.start_monitoring(enable_prometheus=False, enable_console=False, start_grafana=False)
    stack.stop_monitoring()
    assert server.running
    assert "esurge_" in _scrape(port)
    assert monitoring.start_monitoring_server(prometheus_port=port) is server


def test_stack_releases_only_its_lease_on_preexisting_exporter(clean_monitoring):
    port = _free_port()
    server = monitoring.start_monitoring_server(prometheus_port=port)
    stack = MonitoringStack(info=lambda *args: None)
    stack.start_monitoring(prometheus_port=port, enable_console=False, start_grafana=False)
    stack.stop_monitoring()
    assert server.running
    assert "esurge_" in _scrape(port)


def test_second_stack_keeps_shared_exporter_until_last_owner_stops_and_can_restart(clean_monitoring):
    port = _free_port()
    first = MonitoringStack(info=lambda *args: None)
    second = MonitoringStack(info=lambda *args: None)
    try:
        for stack in (first, second):
            stack.start_monitoring(prometheus_port=port, enable_console=False, start_grafana=False)
        first.stop_monitoring()
        assert "esurge_" in _scrape(port)
        second.stop_monitoring()
        with pytest.raises(urllib.error.URLError):
            _scrape(port)
        first.start_monitoring(prometheus_port=port, enable_console=False, start_grafana=False)
        assert "esurge_" in _scrape(port)
    finally:
        first.stop_monitoring()
        second.stop_monitoring()


def test_console_and_exporter_leases_are_independent(clean_monitoring, monkeypatch):
    class Console:
        def __init__(self, **kwargs):
            self.running = False

        def start(self):
            self.running = True

        def stop(self):
            self.running = False

    monkeypatch.setattr(monitoring, "RichConsoleMonitor", Console)
    external_console = monitoring.start_console_monitor()
    console_stack = MonitoringStack(info=lambda *args: None)
    exporter_stack = MonitoringStack(info=lambda *args: None)
    try:
        console_stack.start_monitoring(enable_prometheus=False, enable_console=True, start_grafana=False)
        port = _free_port()
        exporter_stack.start_monitoring(prometheus_port=port, enable_console=False, start_grafana=False)
        exporter_stack.stop_monitoring()
        assert external_console.running
        console_stack.stop_monitoring()
        assert external_console.running
        monitoring.stop_monitoring()
        assert not external_console.running
    finally:
        console_stack.stop_monitoring()
        exporter_stack.stop_monitoring()


def test_output_pipeline_adaptive_cadence_consistent_across_midbatch_finalization():
    """Mid-batch finalization across 64/16 concurrency thresholds must not desync planned decodes."""
    tokenizer = CharacterTokenizer()
    registry = RequestRegistry()
    n_reqs = 80
    expected_text = "abcdefghijklmnop"
    expected_tokens = tokenizer.encode(expected_text)
    outputs = {}
    for idx in range(n_reqs):
        rid = f"req-{idx}"
        out = RequestOutput(
            request_id=rid,
            prompt="p",
            prompt_token_ids=[ord("p")],
            outputs=[CompletionOutput(index=0, text="", token_ids=[])],
        )
        registry.register(
            rid,
            RequestRecord(
                prompt_token_ids=[ord("p")],
                sampling_params=SamplingParams(max_tokens=32, skip_special_tokens=False),
            ),
            out,
        )
        outputs[rid] = out

    fatal_errors = []
    pipeline = OutputPipeline(
        registry=registry,
        detokenizer_client=Detokenizer(tokenizer, context_window=0),
        eos_token_ids=[],
        decode_interval_tokens=4,
        decode_interval_secs=0.02,
        on_stop_strings=lambda matches: None,
        on_activity=lambda: None,
        on_fatal=lambda exc, tb: fatal_errors.append((exc, tb)),
        flush_first_token=True,
    )

    # Step 1: emit first token — flush_first_token decodes immediately for all 80 requests.
    pipeline.submit(
        {
            0: EngineCoreOutputs(
                outputs=[EngineCoreOutput(f"req-{idx}", [expected_tokens[0]]) for idx in range(n_reqs)],
                timestamp=1.0,
            )
        }
    )
    assert all(outputs[f"req-{idx}"].outputs[0].text == expected_text[0] for idx in range(n_reqs))

    # Step 2: emit middle tokens (14 tokens < 24 threshold for >64 active) — skipped cleanly.
    pipeline.submit(
        {
            0: EngineCoreOutputs(
                outputs=[EngineCoreOutput(f"req-{idx}", expected_tokens[1:-1]) for idx in range(n_reqs)],
                timestamp=1.05,
            )
        }
    )

    # Step 3: finalize all 80 requests in one batch (active_count drops 80 -> 0 mid-batch).
    pipeline.submit(
        {
            0: EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(f"req-{idx}", [expected_tokens[-1]], finish_reason=FinishReason.LENGTH)
                    for idx in range(n_reqs)
                ],
                timestamp=1.10,
            )
        }
    )
    assert not fatal_errors
    for idx in range(n_reqs):
        out = outputs[f"req-{idx}"]
        assert out.finished
        assert out.outputs[0].text == expected_text


def test_registry_batched_async_waiter_notification():
    """notify_requests_many wakes every async waiter in one call_soon_threadsafe batch per loop."""
    registry = RequestRegistry()

    async def _run():
        loop = asyncio.get_running_loop()
        events = {f"req-{i}": asyncio.Event() for i in range(32)}
        for rid, ev in events.items():
            registry.register_async_waiter(rid, loop, ev)

        orig_call_soon = loop.call_soon_threadsafe
        call_count = 0

        def _counting_call_soon(cb, *args):
            nonlocal call_count
            call_count += 1
            return orig_call_soon(cb, *args)

        loop.call_soon_threadsafe = _counting_call_soon  # type: ignore[method-assign]
        try:
            worker = threading.Thread(target=registry.notify_requests_many, args=(list(events),))
            worker.start()
            worker.join(timeout=5.0)
            await asyncio.gather(*(asyncio.wait_for(ev.wait(), timeout=2.0) for ev in events.values()))
        finally:
            loop.call_soon_threadsafe = orig_call_soon  # type: ignore[method-assign]
            for rid, ev in events.items():
                registry.unregister_async_waiter(rid, ev)

        assert call_count == 1
        assert not registry.async_waiters

    asyncio.run(_run())
