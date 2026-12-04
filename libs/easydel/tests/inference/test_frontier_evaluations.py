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

"""Pure-Python CPU-safe unit tests for EasyDeL's frontier evaluation suite.

Covers:
- Pure-AST extractability and lookup semantics of ``BENCHMARK_SPECS``.
- Math, MCQA, short-answer, Google IFEval, LiveCodeBench, and EvalPlus grading.
- Async streaming OpenAI SSE evaluation, metrics (``avg_at_k``, ``maj_at_k``,
  ``pass_at_k``, ``pass_given_stop``, ``trunc_pct``, ``agg_tok_per_s``),
  resumable JSONL checkpointing, retries, and live progress callbacks.
- Harbor agentic CLI command building (``claude-code``, ``mini-swe-agent``,
  ``terminus-2``), sharding/merging, safe Docker prune loop, and live trial
  progress polling.
- Live ``EvalTracker`` reporting (local store, HTTP tracker discovery, and
  graceful degradation).
- ``eLargeModel.eval()`` task partitioning, attach-to-live-endpoint mode,
  ephemeral local server lifecycle, and ``easydel.scripts.elarge`` action
  forwarding.
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import contextlib
import http.server
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from easydel.inference.evaluations import (
    BENCHMARK_SPECS,
    SUPPORTED_HARBOR_AGENTS,
    ApiBenchmarkConfig,
    BenchmarkSpec,
    DockerPruneLoop,
    EvalTracker,
    HarborEvalConfig,
    build_harbor_command,
    collect_harbor_trials,
    create_eval_tracker_from_config,
    extract_last_boxed,
    extract_math_int,
    extract_mcqa_letter,
    extract_python_code,
    get_benchmark_spec,
    grade_completion,
    grade_evalplus_code,
    grade_ifeval,
    grade_livecodebench_code,
    grade_math_expr,
    grade_short_answer,
    list_benchmarks,
    merge_shard_results,
    partition_eval_tasks,
    plan_harbor_shards,
    redact_harbor_command,
    register_benchmark,
    resolve_harbor_endpoints,
    run_api_benchmark,
    run_api_benchmarks,
    run_harbor_benchmark,
    select_task_shard,
)

pytestmark = pytest.mark.cpu_ok

_EVAL_DIR = Path(__file__).resolve().parents[2] / "easydel" / "inference" / "evaluations"


# ---------------------------------------------------------------------------
# 1. Benchmark Registry & Pure-AST Extractability
# ---------------------------------------------------------------------------


def test_benchmark_specs_are_pure_ast_extractable():
    """Every entry in BENCHMARK_SPECS must be a literal BenchmarkSpec(...) call for Eyvan's AST catalog."""
    registry_path = _EVAL_DIR / "benchmark_registry.py"
    tree = ast.parse(registry_path.read_text(encoding="utf-8"), filename=str(registry_path))

    specs_node: ast.Tuple | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "BENCHMARK_SPECS":
            assert isinstance(stmt.value, ast.Tuple)
            specs_node = stmt.value
            break
    assert specs_node is not None, "BENCHMARK_SPECS annotated tuple not found at module top level"
    assert len(specs_node.elts) == len(BENCHMARK_SPECS)

    extracted: dict[str, dict[str, Any]] = {}
    required_keys = {
        "id",
        "display_name",
        "category",
        "runner",
        "dataset",
        "description",
        "default_k",
        "default_max_tokens",
    }
    for elt in specs_node.elts:
        assert isinstance(elt, ast.Call)
        assert isinstance(elt.func, ast.Name) and elt.func.id == "BenchmarkSpec"
        assert not elt.args, "BenchmarkSpec calls must use keyword arguments for unambiguous AST extraction"
        fields: dict[str, Any] = {}
        for kw in elt.keywords:
            assert kw.arg is not None
            fields[kw.arg] = ast.literal_eval(kw.value)
        assert required_keys.issubset(fields), f"Missing required keys in {fields.get('id')}"
        extracted[fields["id"]] = fields

    expected_ids = {
        # Math
        "aime24",
        "aime25",
        "amc23",
        "math500",
        "hmmt_feb25",
        "olympiadbench_math",
        "gsm8k_cot",
        # Science & IFEval
        "gpqa_diamond",
        "mmlu_pro",
        "supergpqa",
        "hle_text",
        "ifeval",
        # Coding
        "lcb_v6",
        "livecodebench",
        "humaneval_plus",
        "mbpp_plus",
        # Agentic Harbor
        "deep_swe_1_1",
        "terminal_bench_2_1",
        "swe_bench_pro",
        "swe_bench_verified",
        # Curated lm-eval
        "mmlu",
        "hellaswag",
        "arc_challenge",
        "winogrande",
        "bbh",
        "truthfulqa_mc2",
        "gsm8k",
        "piqa",
        "boolq",
    }
    assert expected_ids.issubset(extracted)
    assert extracted["aime25"]["default_k"] == 8
    assert extracted["aime25"]["default_max_tokens"] == 32768
    assert extracted["lcb_v6"]["default_max_tokens"] == 65536
    assert extracted["deep_swe_1_1"]["runner"] == "harbor"
    assert extracted["deep_swe_1_1"]["default_agent"] == "claude-code"


def test_registry_lookup_aliases_and_task_partitioning():
    assert get_benchmark_spec("aime-2025") is get_benchmark_spec("aime25")
    assert get_benchmark_spec("MATH-500") is get_benchmark_spec("math500")
    assert get_benchmark_spec("deep-swe-1-1") is get_benchmark_spec("deep_swe_1_1")
    assert get_benchmark_spec("humaneval+") is get_benchmark_spec("humaneval_plus")
    assert get_benchmark_spec("totally_custom_lm_eval_task") is None

    assert len(list_benchmarks(runner="api")) >= 16
    assert len(list_benchmarks(runner="harbor")) >= 4
    assert len(list_benchmarks(category="math")) >= 7

    custom_task_dict = {"task": "mmlu", "alias": "custom_mmlu"}
    api_t, harbor_t, lm_t = partition_eval_tasks(
        [
            "aime-2025",
            "gpqa_diamond",
            "deep-swe-1-1",
            "swe_bench_verified",
            "gsm8k",
            "arbitrary_lm_task",
            custom_task_dict,
        ]
    )
    assert api_t == ["aime25", "gpqa_diamond"]
    assert harbor_t == ["deep_swe_1_1", "swe_bench_verified"]
    assert lm_t == ["gsm8k", "arbitrary_lm_task", custom_task_dict]

    # Dynamic registration respects duplicate protection unless overwrite=True.
    custom = BenchmarkSpec(
        id="_test_custom_bench",
        display_name="Custom",
        category="math",
        runner="api",
        dataset="custom/ds",
        description="Test custom benchmark.",
    )
    try:
        register_benchmark(custom)
        assert get_benchmark_spec("_test_custom_bench") is custom
        with pytest.raises(ValueError, match="already registered"):
            register_benchmark(custom)
    finally:
        from easydel.inference.evaluations import benchmark_registry

        benchmark_registry.BENCHMARKS_BY_ID.pop("_test_custom_bench", None)
        benchmark_registry._ALIAS_TO_ID.pop("_test_custom_bench", None)


def test_new_evaluation_modules_add_no_env_knobs_and_no_jax_imports():
    """New evaluation modules must stay pure-Python (no JAX) and introduce zero new os.environ knobs."""
    new_files = (
        "benchmark_registry.py",
        "api_benchmarks.py",
        "harbor_eval.py",
        "eval_tracker.py",
    )
    for fname in new_files:
        src = (_EVAL_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in {"jax", "torch", "spectrax", "ejkernel"}, fname
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in {"jax", "torch", "spectrax", "ejkernel"}, fname
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "getenv":
                    raise AssertionError(f"os.getenv forbidden in {fname}")
                if (
                    node.func.attr == "get"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "environ"
                ):
                    raise AssertionError(f"os.environ.get forbidden in {fname}")


# ---------------------------------------------------------------------------
# 2. Extractors & Graders (Math, MCQA, Short Answer, IFEval, Subprocess Code)
# ---------------------------------------------------------------------------


def test_math_mcqa_and_short_answer_grading():
    assert extract_last_boxed(r"Step 1 \boxed{1} then \boxed{\frac{3}{4}}.") == r"\frac{3}{4}"
    assert extract_last_boxed(r"\boxed{unclosed") is None
    assert extract_math_int(r"Therefore the answer is \boxed{042}.") == 42
    assert extract_math_int("Final number is 1,234.") == 1234

    assert grade_math_expr(r"\dfrac{3}{4}", "0.75")
    assert grade_math_expr(r"2\sqrt{4}", "4")
    assert grade_math_expr(r"25\%", "0.25")
    assert grade_math_expr(r"2\pi", ["6.2831853", r"\pi"])
    assert not grade_math_expr("42", "43")

    assert extract_mcqa_letter(r"Reasoning... \boxed{\text{B}}", valid_letters="ABCD") == "B"
    assert extract_mcqa_letter("The answer is (D).", valid_letters="ABCD") == "D"
    assert extract_mcqa_letter("Final answer: J", valid_letters="ABCDEFGHIJ") == "J"
    assert extract_mcqa_letter("Final answer: J", valid_letters="ABCD") is None

    assert grade_short_answer("  Photosynthesis. ", "photosynthesis")
    assert grade_short_answer(r"\frac{1}{2}", "0.5")
    assert not grade_short_answer("mitosis", "meiosis")

    code = extract_python_code("Here is code:\n```python\ndef f(x):\n    return x + 1\n```\nDone.")
    assert code == "def f(x):\n    return x + 1"


def test_ifeval_programmatic_instruction_grading():
    item = {
        "instruction_id_list": [
            "punctuation:no_comma",
            "detectable_format:title",
            "detectable_format:number_bullet_lists",
            "keywords:existence",
            "keywords:forbidden_words",
            "length_constraints:number_words",
        ],
        # Mirror HuggingFace google/IFEval Arrow struct rows containing None for unused fields.
        "kwargs": [
            {"num_bullets": None, "keywords": None},
            {"num_bullets": None},
            {"num_bullets": 2, "keywords": None},
            {"keywords": ["quantum", "lattice"], "forbidden_words": None},
            {"forbidden_words": ["banana", "mango"]},
            {"num_words": 8, "relation": "at least"},
        ],
    }
    good = "<<Quantum Guide>>\n* Quantum systems behave well.\n* Lattice models simplify physics."
    strict_ok, inst_acc, flags = grade_ifeval(good, item)
    assert strict_ok is True
    assert inst_acc == 1.0
    assert all(flags)

    # Introduce a comma + forbidden word -> fails 2/6 instructions.
    bad = "<<Quantum Guide>>\n* Quantum, banana systems.\n* Lattice models simplify physics."
    strict_ok_bad, inst_acc_bad, flags_bad = grade_ifeval(bad, item)
    assert strict_ok_bad is False
    assert flags_bad[0] is False
    assert flags_bad[4] is False
    assert inst_acc_bad == pytest.approx(4 / 6)

    # JSON, uppercase, quotation, and two_responses checks.
    ok_json, _, _ = grade_ifeval(
        '```json\n{"ok": true}\n```',
        {"instruction_id_list": ["detectable_format:json_format"], "kwargs": [{}]},
    )
    assert ok_json is True

    ok_two, _, _ = grade_ifeval(
        '"HELLO WORLD"\n******\n"SECOND RESPONSE"',
        {
            "instruction_id_list": [
                "change_case:english_capital",
                "startend:quotation",
                "combination:two_responses",
            ],
            "kwargs": [{}, {}, {}],
        },
    )
    assert ok_two is True


def test_isolated_subprocess_code_execution_livecodebench_and_evalplus():
    # 1. LiveCodeBench stdin/stdout mode
    lcb_stdin_item = {
        "starter_code": "",
        "metadata": {},
        "tests": [
            {"input": "3 4\n", "output": "7\n"},
            {"input": "10 -2\n", "output": "8\n"},
        ],
    }
    assert grade_livecodebench_code("a, b = map(int, input().split())\nprint(a + b)\n", lcb_stdin_item) is True
    assert grade_livecodebench_code("a, b = map(int, input().split())\nprint(a - b)\n", lcb_stdin_item) is False
    assert grade_livecodebench_code("import time; time.sleep(5)\n", lcb_stdin_item, timeout_s=0.3) is False

    # 2. LiveCodeBench LeetCode functional mode
    lcb_fn_item = {
        "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n",
        "metadata": {"func_name": "add"},
        "tests": [
            {"input": "2\n5\n", "output": "7"},
            {"input": "-3\n3\n", "output": "0"},
        ],
    }
    assert (
        grade_livecodebench_code("class Solution:\n    def add(self, a, b):\n        return a + b\n", lcb_fn_item)
        is True
    )
    assert (
        grade_livecodebench_code("class Solution:\n    def add(self, a, b):\n        return a * b\n", lcb_fn_item)
        is False
    )

    # 3. HumanEval+ (both full definition and body-only continuation)
    he_item = {
        "entry_point": "double_sum",
        "starter_code": "from typing import List\n\ndef double_sum(xs: List[int]) -> int:\n    '''Return 2 * sum(xs).'''\n",
        "test": "def check(candidate):\n    assert candidate([1, 2, 3]) == 12\n    assert candidate([]) == 0\n",
    }
    assert grade_evalplus_code("def double_sum(xs: List[int]) -> int:\n    return 2 * sum(xs)\n", he_item) is True
    assert grade_evalplus_code("    return 2 * sum(xs)\n", he_item) is True
    assert grade_evalplus_code("    return sum(xs)\n", he_item) is False

    # 4. MBPP+
    mbpp_item = {
        "test_imports": ["import math"],
        "test_list": ["assert hyp(3, 4) == 5.0", "assert hyp(5, 12) == 13.0"],
        "test": "",
    }
    assert grade_evalplus_code("def hyp(a, b):\n    return math.hypot(a, b)\n", mbpp_item) is True
    assert grade_evalplus_code("def hyp(a, b):\n    return a + b\n", mbpp_item) is False

    # 5. grade_completion dispatch
    pred, ok, _ = grade_completion(
        "humaneval_plus", "```python\ndef double_sum(xs):\n    return 2 * sum(xs)\n```", he_item
    )
    assert ok is True and pred.startswith("code_")


# ---------------------------------------------------------------------------
# 3. Async Streaming OpenAI SSE Evaluator, Metrics & Resumability
# ---------------------------------------------------------------------------


def _make_sse_body(
    *,
    content: str,
    reasoning: str = "",
    finish_reason: str = "stop",
    completion_tokens: int = 20,
) -> bytes:
    chunks = []
    if reasoning:
        chunks.append({"choices": [{"delta": {"reasoning_content": reasoning}, "finish_reason": None}]})
    if content:
        chunks.append({"choices": [{"delta": {"content": content}, "finish_reason": None}]})
    chunks.append(
        {
            "choices": [{"delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": completion_tokens,
                "total_tokens": 10 + completion_tokens,
            },
        }
    )
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_api_benchmark_streaming_metrics_retries_and_resumability(tmp_path):
    items = [
        {"id": "p0", "benchmark": "aime25", "prompt": "Solve problem 0", "answer": 42},
        {"id": "p1", "benchmark": "aime25", "prompt": "Solve problem 1", "answer": 7},
    ]
    call_counts = {"p0": 0, "p1": 0, "total": 0}
    seen_payloads: list[dict[str, Any]] = []
    injected_500_once = {"done": False}

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers.get("authorization") == "Bearer test-secret"
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        call_counts["total"] += 1

        # Simulate one transient 500 error to verify retry recovery.
        if not injected_500_once["done"]:
            injected_500_once["done"] = True
            return httpx.Response(500, text="transient overload")

        user_msg = payload["messages"][-1]["content"]
        if "problem 0" in user_msg:
            idx = call_counts["p0"]
            call_counts["p0"] += 1
            if idx < 2:
                body = _make_sse_body(
                    reasoning="thinking...",
                    content=r"Therefore \boxed{42}.",
                    finish_reason="stop",
                    completion_tokens=100,
                )
            else:
                # 3rd sample truncated at max_tokens with wrong/incomplete answer
                body = _make_sse_body(
                    reasoning="still thinking...",
                    content="partial 99",
                    finish_reason="length",
                    completion_tokens=200,
                )
        else:
            idx = call_counts["p1"]
            call_counts["p1"] += 1
            if idx == 0:
                body = _make_sse_body(content=r"\boxed{7}", finish_reason="stop", completion_tokens=50)
            else:
                body = _make_sse_body(content=r"\boxed{9}", finish_reason="stop", completion_tokens=50)

        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    progress_events: list[tuple[str, int, int, dict[str, float]]] = []

    cfg = ApiBenchmarkConfig(
        openai_url="http://mock.local/v1",
        model="qwen-test",
        api_key="test-secret",
        k=3,
        max_tokens=1024,
        reasoning_effort="xhigh",
        concurrency=1,  # Deterministic order for assertions
        max_retries=3,
        output_dir=tmp_path,
    )
    summary = asyncio.run(
        run_api_benchmark(
            "aime25",
            config=cfg,
            items=items,
            progress_callback=lambda b, done, tot, m: progress_events.append((b, done, tot, m)),
            http_transport=httpx.MockTransport(_handler),
        )
    )

    # 2 items * 3 samples = 6 samples + 1 transient 500 retry = 7 HTTP calls.
    assert call_counts["total"] == 7
    assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "xhigh"}
    assert summary["num_items"] == 2
    assert summary["k"] == 3
    # Item 0: 2/3 correct (maj=42 OK, pass=True), Item 1: 1/3 correct (maj=9 WRONG, pass=True)
    assert summary["avg_at_k"] == pytest.approx(0.5)
    assert summary["pass_at_k"] == pytest.approx(1.0)
    assert summary["maj_at_k"] == pytest.approx(0.5)
    # 5 stopped samples (3 correct -> 0.6), 1 truncated sample (16.67%)
    assert summary["stopped_samples"] == 5
    assert summary["truncated_samples"] == 1
    assert summary["pass_given_stop"] == pytest.approx(0.6)
    assert summary["trunc_pct"] == pytest.approx(16.67, abs=0.02)
    assert summary["total_output_tokens"] == 100 + 100 + 200 + 50 + 50 + 50
    assert summary["agg_tok_per_s"] > 0
    assert progress_events and progress_events[-1][1] == 6 and progress_events[-1][2] == 6

    # Resume check 1: re-running with existing summary makes ZERO HTTP calls.
    before_calls = call_counts["total"]
    resumed = asyncio.run(
        run_api_benchmark(
            "aime25",
            config=cfg,
            items=items,
            http_transport=httpx.MockTransport(_handler),
        )
    )
    assert call_counts["total"] == before_calls
    assert resumed["avg_at_k"] == summary["avg_at_k"]

    # Resume check 2: remove summary + last 2 raw lines and append an error line;
    # only the 2 missing (idx, s) pairs should be re-queried!
    (tmp_path / "aime25_summary.json").unlink()
    raw_path = tmp_path / "aime25_raw.jsonl"
    kept_lines = raw_path.read_text(encoding="utf-8").splitlines()[:4]
    kept_lines.append(json.dumps({"idx": 1, "s": 1, "content": "", "reasoning": "", "finish_reason": "error:timeout"}))
    raw_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

    resume_calls = {"n": 0}

    def _resume_handler(request: httpx.Request) -> httpx.Response:
        del request
        resume_calls["n"] += 1
        return httpx.Response(
            200,
            content=_make_sse_body(content=r"\boxed{7}", finish_reason="stop", completion_tokens=30),
            headers={"content-type": "text/event-stream"},
        )

    resumed_partial = run_api_benchmarks(
        ["aime25"],
        config=cfg,
        items_by_benchmark={"aime25": items},
        http_transport=httpx.MockTransport(_resume_handler),
    )
    assert resume_calls["n"] == 2
    assert "aime25" in resumed_partial["results"]
    assert (tmp_path / "summary.json").exists()


# ---------------------------------------------------------------------------
# 4. Harbor Agentic Evaluator (CLI, Sharding, Merge, Docker Prune, Polling)
# ---------------------------------------------------------------------------


def test_harbor_cli_construction_all_agents_and_sharding(tmp_path):
    anth, oai, host = resolve_harbor_endpoints(openai_url="http://10.0.0.12:8000/v1")
    assert anth == "http://10.0.0.12:8000"
    assert oai == "http://10.0.0.12:8000/v1"
    assert host == "10.0.0.12"

    assert set(SUPPORTED_HARBOR_AGENTS) == {"claude-code", "mini-swe-agent", "terminus-2"}

    # claude-code
    cfg_cc = HarborEvalConfig(
        openai_url="http://10.0.0.12:8000/v1",
        api_key="sk-secret-key",
        served_model="qwen3-coder",
        agent="claude-code",
        reasoning_effort="xhigh",
        concurrency=8,
        max_retries=4,
        claude_max_output_tokens=64000,
        harbor_bin="/usr/local/bin/harbor",
    )
    cmd_cc = build_harbor_command(
        benchmark="deep_swe_1_1",
        config=cfg_cc,
        output_dir=tmp_path,
        job_name="job1",
        include_task_names=["task_a", "task_b"],
    )
    assert cmd_cc[:4] == ["/usr/local/bin/harbor", "run", "--dataset", "datacurve/deep-swe-1-1"]
    assert "--max-retries" in cmd_cc and cmd_cc[cmd_cc.index("--max-retries") + 1] == "4"
    assert "--allow-agent-host" in cmd_cc and cmd_cc[cmd_cc.index("--allow-agent-host") + 1] == "10.0.0.12"
    assert "anthropic/qwen3-coder" in cmd_cc
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS=64000" in cmd_cc
    assert "ANTHROPIC_BASE_URL=http://10.0.0.12:8000" in cmd_cc
    assert "reasoning_effort=xhigh" in cmd_cc
    assert cmd_cc.count("--include-task-name") == 2

    redacted = redact_harbor_command(cmd_cc, "sk-secret-key")
    assert all("sk-secret-key" not in tok for tok in redacted)
    assert any("***" in tok for tok in redacted)

    # mini-swe-agent
    cfg_mini = HarborEvalConfig(
        anthropic_url="http://10.0.0.12:8000",
        served_model="qwen3-coder",
        agent="mini-swe-agent",
        harbor_bin="/usr/local/bin/harbor",
    )
    cmd_mini = build_harbor_command(
        benchmark="swe_bench_verified",
        config=cfg_mini,
        output_dir=tmp_path,
        job_name="job2",
    )
    assert "swebench-verified" in cmd_mini
    assert "openai/qwen3-coder" in cmd_mini
    assert "OPENAI_BASE_URL=http://10.0.0.12:8000/v1" in cmd_mini

    # terminus-2
    cfg_term = HarborEvalConfig(
        openai_url="http://10.0.0.12:8000/v1",
        served_model="qwen3-coder",
        agent="terminus-2",
        harbor_bin="/usr/local/bin/harbor",
    )
    cmd_term = build_harbor_command(
        benchmark="terminal_bench_2_1",
        config=cfg_term,
        output_dir=tmp_path,
        job_name="job3",
    )
    assert "terminal-bench/terminal-bench-2-1" in cmd_term
    assert "api_base=http://10.0.0.12:8000/v1" in cmd_term


def test_harbor_sharding_merging_and_live_polling(tmp_path, monkeypatch):
    tasks = [f"task_{i:02d}" for i in range(10)]
    shards = plan_harbor_shards(tasks, num_shards=3, exclude_tasks={"task_00"})
    flattened = sorted(t for shard in shards.values() for t in shard)
    assert flattened == tasks[1:]
    assert select_task_shard(tasks, 1, 3, exclude_tasks={"task_00"}) == shards[1]

    # Merge deduplication prefers passing > non-error > error.
    merged = merge_shard_results(
        [
            [
                {"task_name": "t1", "passed": False, "has_error": True, "reward": None, "rewards": {}},
                {"task_name": "t2", "passed": True, "has_error": False, "reward": 1.0, "rewards": {"partial": 1.0}},
            ],
            [
                {"task_name": "t1", "passed": True, "has_error": False, "reward": 1.0, "rewards": {"partial": 1.0}},
                {"task_name": "t3", "passed": False, "has_error": False, "reward": 0.0, "rewards": {"partial": 0.5}},
            ],
        ],
        benchmark="swe_bench_pro",
    )
    assert merged["total_trials"] == 3
    assert merged["passed"] == 2
    assert merged["failed"] == 1
    assert merged["errors"] == 0
    assert merged["avg_partial"] == pytest.approx((1.0 + 1.0 + 0.5) / 3, abs=1e-4)

    # DockerPruneLoop runs cleanly without errors and triggers final sweep on exit.
    prune_calls: list[tuple[str, bool]] = []
    with DockerPruneLoop(
        enabled=True,
        interval_s=0.05,
        until="10m",
        final_until="2m",
        use_sudo_docker=False,
        prune_fn=lambda *, until, use_sudo_docker: prune_calls.append((until, use_sudo_docker)),
    ):
        time.sleep(0.08)
    assert any(until == "2m" for until, _ in prune_calls)

    # Live trial-progress polling during a mock Harbor subprocess run.
    job_dir = tmp_path / "live_job"
    progress_updates: list[tuple[str, int, int, dict[str, float]]] = []

    class _FakeHarborProc:
        def __init__(self, cmd, env=None):
            del cmd, env
            self._polls = 0
            self.returncode = 0

        def poll(self):
            self._polls += 1
            if self._polls == 1:
                tdir = job_dir / "trial_1"
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "result.json").write_text(
                    json.dumps({"task_name": "t_alpha", "verifier_result": {"rewards": {"reward": 1.0}}}),
                    encoding="utf-8",
                )
                return None
            if self._polls == 2:
                tdir = job_dir / "trial_2"
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "result.json").write_text(
                    json.dumps({"task_name": "t_beta", "verifier_result": {"rewards": {"reward": 0.0}}}),
                    encoding="utf-8",
                )
                return None
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FakeHarborProc)

    cfg = HarborEvalConfig(
        openai_url="http://127.0.0.1:11556/v1",
        served_model="test-model",
        agent="claude-code",
        output_dir=tmp_path,
        job_name="live_job",
        n_tasks=2,
        enable_docker_cleanup=False,
        poll_interval_s=0.05,
    )
    summary = run_harbor_benchmark(
        "terminal_bench_2_1",
        config=cfg,
        progress_callback=lambda b, done, tot, m: progress_updates.append((b, done, tot, m)),
    )
    assert summary["total_trials"] == 2
    assert summary["passed"] == 1
    assert summary["failed"] == 1
    assert summary["pass_pct"] == pytest.approx(50.0)
    assert len(collect_harbor_trials(job_dir)) == 2
    assert len(progress_updates) >= 2
    assert progress_updates[-1][1] == 2
    assert (tmp_path / "terminal_bench_2_1_summary.json").exists()


# ---------------------------------------------------------------------------
# 5. Live EvalTracker (Local Eyvan Store, HTTP Discovery, Graceful Fallback)
# ---------------------------------------------------------------------------


def test_eval_tracker_local_store_http_discovery_and_graceful_fallback(tmp_path, monkeypatch):
    # 1. Disabled tracker is a pure no-op and writes nothing.
    disabled_dir = tmp_path / "should_not_exist"
    with EvalTracker(enabled=False, uri=str(disabled_dir)) as noop:
        assert noop.enabled is False
        noop.log_progress("aime25", completed=1, total=10)
        noop.log_benchmark_result("aime25", {"avg_at_k": 0.5})
    assert not disabled_dir.exists()

    # 2. Local Eyvan store writes real segments and indexes cleanly.
    store_dir = tmp_path / "eyvan_store"
    with EvalTracker(
        enabled=True,
        uri=str(store_dir),
        project="eval-unit-test",
        name="aime-eval-run",
        group="frontier-suite",
        experiment="exp-eval-1",
        tags=("aime25", "unit"),
        config={"model": "qwen-test"},
        flush_interval_s=0.1,
    ) as tracker:
        assert tracker.enabled is True
        tracker.log_progress("aime25", completed=4, total=8, metrics={"agg_tok_per_s": 512.0})
        tracker.log_benchmark_result("aime25", {"avg_at_k": 0.75, "pass_at_k": 0.9, "trunc_pct": 2.5})
        tracker.log_lm_eval_results({"results": {"gsm8k": {"exact_match,strict-match": 0.88}}})

    assert store_dir.exists()
    assert list(store_dir.rglob("*.ndjson.gz")), "Expected Eyvan tracking segments to be persisted"

    # 3. HTTP eyvan-tracker health discovery resolves underlying store URI.
    http_store = tmp_path / "http_discovered_store"

    class _HealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            payload = json.dumps({"status": "ok", "service": "eyvan-tracker", "store": http_store.as_uri()}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            del fmt, args

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    try:
        cfg_tracker = create_eval_tracker_from_config(
            {
                "use_eyvan_track": True,
                "eyvan_track_url": f"http://127.0.0.1:{port}",
                "eyvan_track_project": "http-eval",
                "eyvan_track_name": "discovered-run",
            },
            model_name="qwen-test",
            tasks=["aime25"],
        )
        with cfg_tracker:
            assert cfg_tracker.enabled is True
            cfg_tracker.log_benchmark_result("aime25", {"avg_at_k": 0.8})
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert list(http_store.rglob("*.ndjson.gz"))

    # 4. Unreachable HTTP tracker URL degrades gracefully to no-op without raising.
    with EvalTracker(enabled=True, url="http://127.0.0.1:1") as unreachable:
        assert unreachable.enabled is False
        unreachable.log_benchmark_result("aime25", {"avg_at_k": 0.5})

    # 5. Missing eyvan dependency degrades gracefully without raising.
    real_import = builtins.__import__

    def _no_eyvan(name, *args, **kwargs):
        if name == "eyvan.track" or name.startswith("eyvan.track."):
            raise ImportError("eyvan missing in test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_eyvan)
    with EvalTracker(enabled=True, uri=str(tmp_path / "unused_store")) as no_dep:
        assert no_dep.enabled is False
        no_dep.log_progress("aime25", completed=1, total=1)


# ---------------------------------------------------------------------------
# 6. eLargeModel.eval() Routing, Ephemeral Server & elarge.py CLI Action
# ---------------------------------------------------------------------------


def test_elarge_eval_attach_mode_skips_local_model_loading(monkeypatch, tmp_path):
    from easydel.infra.elarge import model as elarge_model_mod
    from easydel.infra.elarge.model import eLargeModel

    elm = object.__new__(eLargeModel)
    elm._config = {
        "model": {"name_or_path": "org/model-ckpt"},
        "esurge": {},
        "eval": {},
    }
    elm._tokenizer = None
    elm.build_tokenizer = lambda: (_ for _ in ()).throw(AssertionError("build_tokenizer must not run in attach mode"))
    elm.build_esurge = lambda: (_ for _ in ()).throw(AssertionError("build_esurge must not run in attach mode"))

    captured: dict[str, Any] = {}

    def _fake_run_api(benchmarks, *, config, tracker=None, **kwargs):
        del kwargs
        captured["api_benchmarks"] = list(benchmarks)
        captured["api_config"] = config
        captured["api_tracker"] = tracker
        return {"results": {b: {"avg_at_k": 0.7} for b in benchmarks}, "summaries": []}

    def _fake_run_harbor(benchmarks, *, config, tracker=None, **kwargs):
        del kwargs
        captured["harbor_benchmarks"] = list(benchmarks)
        captured["harbor_config"] = config
        captured["harbor_tracker"] = tracker
        return {"results": {b: {"pass_rate": 0.6} for b in benchmarks}, "summaries": []}

    monkeypatch.setattr("easydel.inference.evaluations.run_api_benchmarks", _fake_run_api)
    monkeypatch.setattr("easydel.inference.evaluations.run_harbor_benchmarks", _fake_run_harbor)
    monkeypatch.setattr(
        elarge_model_mod,
        "_ephemeral_esurge_api_server",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ephemeral server must not start in attach mode")),
    )

    out_file = tmp_path / "combined.json"
    res = elm.eval(
        ["aime25", "deep_swe_1_1"],
        openai_url="http://10.10.0.5:8000/v1",
        api_key="live-key",
        served_model="qwen-live",
        k=4,
        reasoning_effort="xhigh",
        agent="claude-code",
        claude_max_output_tokens=32000,
        concurrency=12,
        output_dir=str(tmp_path / "artifacts"),
        output_path=str(out_file),
        use_eyvan_track=False,
    )

    assert captured["api_benchmarks"] == ["aime25"]
    assert captured["api_config"].openai_url == "http://10.10.0.5:8000/v1"
    assert captured["api_config"].model == "qwen-live"
    assert captured["api_config"].k == 4
    assert captured["api_config"].reasoning_effort == "xhigh"
    assert captured["harbor_benchmarks"] == ["deep_swe_1_1"]
    assert captured["harbor_config"].agent == "claude-code"
    assert captured["harbor_config"].claude_max_output_tokens == 32000
    assert res["results"]["aime25"]["avg_at_k"] == 0.7
    assert res["results"]["deep_swe_1_1"]["pass_rate"] == 0.6
    assert json.loads(out_file.read_text(encoding="utf-8"))["results"]["aime25"]["avg_at_k"] == 0.7


def test_elarge_eval_ephemeral_server_mixed_tasks_and_clean_teardown(monkeypatch):
    from easydel.infra.elarge import model as elarge_model_mod
    from easydel.infra.elarge.model import eLargeModel

    class _FakeSurge:
        esurge_name = "local-esurge"

        def __init__(self):
            self.terminated = 0

        def terminate(self):
            self.terminated += 1

    surge = _FakeSurge()
    elm = object.__new__(eLargeModel)
    elm._config = {"model": {"name_or_path": "org/local-model"}, "esurge": {}, "eval": {}}
    elm._tokenizer = object()
    elm.build_tokenizer = lambda: None
    build_calls = {"n": 0}

    def _build_esurge():
        build_calls["n"] += 1
        return surge

    elm.build_esurge = _build_esurge

    events: list[str] = []

    @contextlib.contextmanager
    def _fake_ephemeral(s, *, served_model=None, startup_timeout_s=30.0):
        del startup_timeout_s
        assert s is surge
        events.append("server_up")
        try:
            yield "http://127.0.0.1:43210/v1", "http://127.0.0.1:43210", served_model or s.esurge_name
        finally:
            events.append("server_down")

    lm_eval_seen: dict[str, Any] = {}

    def _fake_api(benchmarks, *, config, tracker=None):
        del tracker
        events.append(f"api:{benchmarks}:{config.openai_url}")
        return {"results": {"aime25": {"avg_at_k": 0.8}}}

    def _fake_harbor(benchmarks, *, config, tracker=None):
        del tracker
        events.append(f"harbor:{benchmarks}:{config.anthropic_url}")
        return {"results": {"terminal_bench_2_1": {"pass_rate": 0.5}}}

    def _fake_lm_eval(**kwargs):
        lm_eval_seen.update(kwargs)
        events.append(f"lm_eval:{kwargs['tasks']}")
        return {"results": {"gsm8k": {"exact_match": 0.9}}}

    monkeypatch.setattr(elarge_model_mod, "_ephemeral_esurge_api_server", _fake_ephemeral)
    monkeypatch.setattr(elarge_model_mod, "run_lm_eval_with_esurge", _fake_lm_eval)
    monkeypatch.setattr("easydel.inference.evaluations.run_api_benchmarks", _fake_api)
    monkeypatch.setattr("easydel.inference.evaluations.run_harbor_benchmarks", _fake_harbor)

    res = elm.eval(
        ["aime25", "terminal_bench_2_1", "gsm8k"],
        k=2,
        reasoning_effort="high",
        use_eyvan_track=False,
    )

    # Single engine built once, server started -> API & Harbor -> server stopped -> lm_eval -> engine terminated.
    assert build_calls["n"] == 1
    assert surge.terminated == 1
    assert events == [
        "server_up",
        "api:['aime25']:http://127.0.0.1:43210/v1",
        "harbor:['terminal_bench_2_1']:http://127.0.0.1:43210",
        "server_down",
        "lm_eval:['gsm8k']",
    ]
    # Frontier-only keys must be stripped before reaching lm-eval.
    assert "k" not in lm_eval_seen["eval_config"]
    assert "reasoning_effort" not in lm_eval_seen["eval_config"]
    assert "use_eyvan_track" not in lm_eval_seen["eval_config"]
    assert set(res["results"]) == {"aime25", "terminal_bench_2_1", "gsm8k"}


def test_elarge_script_eval_action_forwards_all_frontier_kwargs_and_attach_yaml():
    from easydel.scripts import elarge

    captured: dict[str, Any] = {}

    class _DummyElm:
        def eval(self, *, tasks, num_fewshot=None, output_path=None, **eval_overrides):
            captured["tasks"] = tasks
            captured["num_fewshot"] = num_fewshot
            captured["output_path"] = output_path
            captured["overrides"] = eval_overrides
            return {"results": {"aime25": {"avg_at_k": 0.9}}}

    elarge._run_action(
        _DummyElm(),
        "eval",
        {
            "tasks": ["aime25", "deep_swe_1_1"],
            "openai_url": "http://10.0.0.2:8000/v1",
            "served_model": "qwen3-loop",
            "k": 8,
            "reasoning_effort": "xhigh",
            "agent": "claude-code",
            "claude_max_output_tokens": 64000,
            "max_retries": 5,
            "concurrency": 32,
            "output_dir": "/tmp/eval_out",
            "output_path": "/tmp/eval_out/final.json",
            "use_eyvan_track": True,
            "eyvan_track_name": "run-1",
            "eyvan_track_project": "eval-proj",
            "eyvan_track_tags": ["frontier", "v1"],
            "eyvan_track_url": "http://127.0.0.1:8787",
            "print_results": False,
        },
    )

    assert captured["tasks"] == ["aime25", "deep_swe_1_1"]
    assert captured["num_fewshot"] is None
    assert captured["output_path"] == "/tmp/eval_out/final.json"
    assert captured["overrides"]["openai_url"] == "http://10.0.0.2:8000/v1"
    assert captured["overrides"]["k"] == 8
    assert captured["overrides"]["reasoning_effort"] == "xhigh"
    assert captured["overrides"]["agent"] == "claude-code"
    assert captured["overrides"]["claude_max_output_tokens"] == 64000
    assert captured["overrides"]["use_eyvan_track"] is True
    assert captured["overrides"]["eyvan_track_tags"] == ["frontier", "v1"]
    assert "print_results" not in captured["overrides"]

    # Attach-mode YAML without config.model.name_or_path resolves cleanly.
    attach_name = elarge._resolve_attach_eval_model_name(
        {},
        [{"eval": {"tasks": ["aime25"], "openai_url": "http://10.0.0.2:8000/v1", "served_model": "my-served"}}],
    )
    assert attach_name == "my-served"
    assert elarge._resolve_attach_eval_model_name({}, [{"eval": {"tasks": ["aime25"]}}]) is None

    # Invalid eval param types raise SystemExit cleanly.
    with pytest.raises(SystemExit, match=r"eval\.k"):
        elarge._run_action(_DummyElm(), "eval", {"tasks": ["aime25"], "k": True})
    with pytest.raises(SystemExit, match=r"eval\.use_eyvan_track"):
        elarge._run_action(_DummyElm(), "eval", {"tasks": ["aime25"], "use_eyvan_track": "yes"})
