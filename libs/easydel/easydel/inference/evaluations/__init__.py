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

"""EasyDeL Evaluation Suite.

Provides unified benchmarking across three execution backends:

1. **Frontier API benchmarks** (:mod:`~easydel.inference.evaluations.api_benchmarks`):
   Async streaming OpenAI ``/v1/chat/completions`` evaluator for competition
   math (AIME 24/25, AMC 23, MATH-500, HMMT Feb 25, OlympiadBench, GSM8K CoT),
   PhD science & instruction following (GPQA Diamond, MMLU-Pro, SuperGPQA,
   HLE Text, IFEval), and execution-graded coding (LiveCodeBench v5/v6,
   HumanEval+, MBPP+).
2. **Harbor agentic benchmarks** (:mod:`~easydel.inference.evaluations.harbor_eval`):
   Official ``harbor`` CLI runner supporting ``claude-code``, ``mini-swe-agent``,
   and ``terminus-2`` across DeepSWE 1.1, Terminal-Bench 2.1, SWE-bench Pro,
   and SWE-bench Verified (single-host and sharded).
3. **lm-evaluation-harness adapter** (:class:`eSurgeLMEvalAdapter`):
   Direct in-process adapter over :class:`~easydel.inference.eSurge` for classic
   lm-eval tasks (MMLU, HellaSwag, ARC-Challenge, WinoGrande, BBH, GSM8K, etc.).

Plus declarative benchmark metadata (:data:`BENCHMARK_SPECS`) and optional live
Eyvan experiment tracking (:class:`EvalTracker`).
"""

from __future__ import annotations

import typing as tp

from .api_benchmarks import (
    ApiBenchmarkConfig,
    ProgressCallback,
    extract_last_boxed,
    extract_math_answer,
    extract_math_int,
    extract_mcqa_letter,
    extract_python_code,
    extract_short_answer,
    grade_completion,
    grade_evalplus_code,
    grade_ifeval,
    grade_ifeval_instruction,
    grade_livecodebench_code,
    grade_math_expr,
    grade_short_answer,
    load_benchmark_items,
    normalize_math_expr,
    run_api_benchmark,
    run_api_benchmarks,
)
from .benchmark_registry import (
    BENCHMARK_SPECS,
    BENCHMARKS_BY_ID,
    BenchmarkCategory,
    BenchmarkGrader,
    BenchmarkRunner,
    BenchmarkSpec,
    get_benchmark_spec,
    list_benchmarks,
    partition_eval_tasks,
    register_benchmark,
)
from .eval_tracker import (
    EvalTracker,
    create_eval_tracker_from_config,
)
from .harbor_eval import (
    SUPPORTED_HARBOR_AGENTS,
    DockerPruneLoop,
    HarborAgent,
    HarborEvalConfig,
    HarborProgressCallback,
    build_harbor_command,
    collect_harbor_trials,
    discover_harbor_tasks,
    find_harbor_binary,
    find_harbor_python,
    merge_shard_results,
    plan_harbor_shards,
    prune_docker_artifacts,
    redact_harbor_command,
    resolve_harbor_dataset,
    resolve_harbor_endpoints,
    run_harbor_benchmark,
    run_harbor_benchmarks,
    select_task_shard,
    summarize_harbor_trials,
)

if tp.TYPE_CHECKING:
    from .esurge_eval import eSurgeLMEvalAdapter


def __getattr__(name: str) -> tp.Any:
    """Lazily expose :class:`eSurgeLMEvalAdapter` without eagerly importing JAX."""
    if name == "eSurgeLMEvalAdapter":
        from .esurge_eval import eSurgeLMEvalAdapter

        globals()["eSurgeLMEvalAdapter"] = eSurgeLMEvalAdapter
        return eSurgeLMEvalAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = (
    "BENCHMARKS_BY_ID",
    "BENCHMARK_SPECS",
    "SUPPORTED_HARBOR_AGENTS",
    "ApiBenchmarkConfig",
    "BenchmarkCategory",
    "BenchmarkGrader",
    "BenchmarkRunner",
    "BenchmarkSpec",
    "DockerPruneLoop",
    "EvalTracker",
    "HarborAgent",
    "HarborEvalConfig",
    "HarborProgressCallback",
    "ProgressCallback",
    "build_harbor_command",
    "collect_harbor_trials",
    "create_eval_tracker_from_config",
    "discover_harbor_tasks",
    "eSurgeLMEvalAdapter",
    "extract_last_boxed",
    "extract_math_answer",
    "extract_math_int",
    "extract_mcqa_letter",
    "extract_python_code",
    "extract_short_answer",
    "find_harbor_binary",
    "find_harbor_python",
    "get_benchmark_spec",
    "grade_completion",
    "grade_evalplus_code",
    "grade_ifeval",
    "grade_ifeval_instruction",
    "grade_livecodebench_code",
    "grade_math_expr",
    "grade_short_answer",
    "list_benchmarks",
    "load_benchmark_items",
    "merge_shard_results",
    "normalize_math_expr",
    "partition_eval_tasks",
    "plan_harbor_shards",
    "prune_docker_artifacts",
    "redact_harbor_command",
    "register_benchmark",
    "resolve_harbor_dataset",
    "resolve_harbor_endpoints",
    "run_api_benchmark",
    "run_api_benchmarks",
    "run_harbor_benchmark",
    "run_harbor_benchmarks",
    "select_task_shard",
    "summarize_harbor_trials",
)
