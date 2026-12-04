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

"""Declarative benchmark registry for EasyDeL evaluations.

This module is intentionally pure Python (standard library only, no JAX or
optional evaluation dependencies) so both runtime callers and static AST
catalog generators (such as Eyvan's ``generate_easydel_catalog.py``) can read
every benchmark specification cleanly without importing heavy runtimes.

Every built-in benchmark is declared as a literal :class:`BenchmarkSpec` call
inside :data:`BENCHMARK_SPECS`.
"""

from __future__ import annotations

import collections.abc
import typing as tp
from dataclasses import dataclass

BenchmarkCategory = tp.Literal["math", "science", "coding", "agentic", "lm_eval"]
BenchmarkRunner = tp.Literal["api", "harbor", "lm_eval"]
BenchmarkGrader = tp.Literal[
    "math_int",
    "math_expr",
    "mcqa",
    "short_answer",
    "ifeval",
    "livecodebench",
    "evalplus",
    "harbor_verifier",
    "lm_eval",
]


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    """Declarative metadata for a registered EasyDeL evaluation benchmark.

    Attributes:
        id: Canonical snake_case benchmark identifier (e.g. ``"aime25"``).
        display_name: Human-readable display title (e.g. ``"AIME 2025"``).
        category: Benchmark family (``"math"``, ``"science"``, ``"coding"``,
            ``"agentic"``, or ``"lm_eval"``).
        runner: Execution backend (``"api"``, ``"harbor"``, or ``"lm_eval"``).
        dataset: Primary upstream dataset identifier (HuggingFace repo, Harbor
            dataset slug, or lm-eval task name).
        description: Concise description of what the benchmark evaluates.
        num_items: Nominal item or task count in the official full split, or
            ``None`` when dynamic/variable.
        default_k: Default number of samples or attempts per problem.
        default_max_tokens: Default maximum generation token budget per sample,
            or ``None`` when governed by the agent harness or lm-eval task.
        default_temperature: Default sampling temperature for this benchmark.
        default_top_p: Default nucleus sampling threshold for this benchmark.
        default_agent: Default Harbor agent harness (e.g. ``"claude-code"``) for
            agentic benchmarks, or ``None`` otherwise.
        grader: Grading strategy identifier used to score completions.
        primary_metric: Canonical headline metric key for summaries and charts.
        aliases: Optional alternative identifiers resolving to this benchmark.
        requires_code_execution: Whether scoring executes generated code in an
            isolated subprocess or container.
        requires_docker: Whether running this benchmark requires Docker.
    """

    id: str
    display_name: str
    category: BenchmarkCategory
    runner: BenchmarkRunner
    dataset: str
    description: str
    num_items: int | None = None
    default_k: int = 1
    default_max_tokens: int | None = 32768
    default_temperature: float = 0.6
    default_top_p: float = 0.95
    default_agent: str | None = None
    grader: BenchmarkGrader = "lm_eval"
    primary_metric: str = "avg_at_k"
    aliases: tuple[str, ...] = ()
    requires_code_execution: bool = False
    requires_docker: bool = False


# Literal tuple of BenchmarkSpec calls so pure-AST catalog generators can
# extract every registered benchmark without importing easydel or JAX.
BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = (
    # ------------------------------------------------------------------
    # Math & Competition Reasoning (runner="api")
    # ------------------------------------------------------------------
    BenchmarkSpec(
        id="aime24",
        display_name="AIME 2024",
        category="math",
        runner="api",
        dataset="HuggingFaceH4/aime_2024",
        description="30 American Invitational Mathematics Examination 2024 competition problems with integer answers.",
        num_items=30,
        default_k=8,
        default_max_tokens=32768,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="math_int",
        primary_metric="avg_at_k",
        aliases=("aime_2024", "aime-2024"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="aime25",
        display_name="AIME 2025",
        category="math",
        runner="api",
        dataset="opencompass/AIME2025",
        description="30 AIME 2025 I and II competition problems with integer answers.",
        num_items=30,
        default_k=8,
        default_max_tokens=32768,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="math_int",
        primary_metric="avg_at_k",
        aliases=("aime_2025", "aime-2025"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="amc23",
        display_name="AMC 2023",
        category="math",
        runner="api",
        dataset="math-ai/amc23",
        description="40 American Mathematics Competitions 2023 problems with symbolic and numeric answers.",
        num_items=40,
        default_k=4,
        default_max_tokens=32768,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="math_expr",
        primary_metric="avg_at_k",
        aliases=("amc_2023", "amc-23"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="math500",
        display_name="MATH-500",
        category="math",
        runner="api",
        dataset="HuggingFaceH4/MATH-500",
        description="500 competition mathematics problems spanning seven subjects from the Hendrycks MATH benchmark.",
        num_items=500,
        default_k=1,
        default_max_tokens=32768,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="math_expr",
        primary_metric="avg_at_k",
        aliases=("math_500", "math-500"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="hmmt_feb25",
        display_name="HMMT Feb 2025",
        category="math",
        runner="api",
        dataset="MathArena/hmmt_feb_2025",
        description="30 Harvard-MIT Mathematics Tournament February 2025 competition problems.",
        num_items=30,
        default_k=4,
        default_max_tokens=32768,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="math_expr",
        primary_metric="avg_at_k",
        aliases=("hmmt_feb_2025", "hmmt25"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="olympiadbench_math",
        display_name="OlympiadBench Math (EN)",
        category="math",
        runner="api",
        dataset="Hothan/OlympiadBench",
        description="English open-ended text-only competition mathematics problems (OE_TO_maths_en_COMP).",
        num_items=None,
        default_k=1,
        default_max_tokens=32768,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="math_expr",
        primary_metric="avg_at_k",
        aliases=("olympiadbench", "olympiad_bench_math"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="gsm8k_cot",
        display_name="GSM8K (CoT API)",
        category="math",
        runner="api",
        dataset="openai/gsm8k",
        description="1,319 grade-school math word problems evaluated with chain-of-thought reasoning over chat API.",
        num_items=1319,
        default_k=1,
        default_max_tokens=8192,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="math_expr",
        primary_metric="avg_at_k",
        aliases=("gsm8k-cot",),
        requires_code_execution=False,
        requires_docker=False,
    ),
    # ------------------------------------------------------------------
    # PhD Science, Knowledge & Instruction Following (runner="api")
    # ------------------------------------------------------------------
    BenchmarkSpec(
        id="gpqa_diamond",
        display_name="GPQA Diamond",
        category="science",
        runner="api",
        dataset="Idavidrein/gpqa",
        description="198 PhD-level biology, chemistry, and physics multiple-choice questions (gpqa_diamond split).",
        num_items=198,
        default_k=4,
        default_max_tokens=32768,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="mcqa",
        primary_metric="avg_at_k",
        aliases=("gpqa-diamond",),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="mmlu_pro",
        display_name="MMLU-Pro",
        category="science",
        runner="api",
        dataset="TIGER-Lab/MMLU-Pro",
        description="12,032 reasoning-focused 10-way multiple-choice questions across 14 academic disciplines.",
        num_items=12032,
        default_k=1,
        default_max_tokens=16384,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="mcqa",
        primary_metric="avg_at_k",
        aliases=("mmlu-pro",),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="supergpqa",
        display_name="SuperGPQA",
        category="science",
        runner="api",
        dataset="m-a-p/SuperGPQA",
        description="26,529 graduate-level 10-way multiple-choice questions across 285 disciplines.",
        num_items=26529,
        default_k=1,
        default_max_tokens=16384,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="mcqa",
        primary_metric="avg_at_k",
        aliases=("super_gpqa", "super-gpqa"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="hle_text",
        display_name="Humanity's Last Exam (Text)",
        category="science",
        runner="api",
        dataset="cais/hle",
        description="Text-only subset of Humanity's Last Exam frontier research questions.",
        num_items=None,
        default_k=1,
        default_max_tokens=32768,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="short_answer",
        primary_metric="avg_at_k",
        aliases=("hle", "hle-text"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="ifeval",
        display_name="IFEval",
        category="science",
        runner="api",
        dataset="google/IFEval",
        description="541 instruction-following prompts with programmatic verifiable formatting and content constraints.",
        num_items=541,
        default_k=1,
        default_max_tokens=8192,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="ifeval",
        primary_metric="avg_at_k",
        aliases=("if_eval", "if-eval"),
        requires_code_execution=False,
        requires_docker=False,
    ),
    # ------------------------------------------------------------------
    # Competitive & Practical Coding (runner="api")
    # ------------------------------------------------------------------
    BenchmarkSpec(
        id="lcb_v6",
        display_name="LiveCodeBench v6",
        category="coding",
        runner="api",
        dataset="livecodebench/code_generation_lite",
        description="175 competitive programming problems from LiveCodeBench test6.jsonl graded by real execution.",
        num_items=175,
        default_k=1,
        default_max_tokens=65536,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="livecodebench",
        primary_metric="pass_at_k",
        aliases=("livecodebench_v6", "lcb-v6"),
        requires_code_execution=True,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="livecodebench",
        display_name="LiveCodeBench (v5 + v6)",
        category="coding",
        runner="api",
        dataset="livecodebench/code_generation_lite",
        description="Combined LiveCodeBench test5.jsonl and test6.jsonl competitive programming suite with execution.",
        num_items=None,
        default_k=1,
        default_max_tokens=65536,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="livecodebench",
        primary_metric="pass_at_k",
        aliases=("lcb", "lcb_v5_v6"),
        requires_code_execution=True,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="humaneval_plus",
        display_name="HumanEval+",
        category="coding",
        runner="api",
        dataset="evalplus/humanevalplus",
        description="164 Python function synthesis problems with EvalPlus expanded unit test suites.",
        num_items=164,
        default_k=1,
        default_max_tokens=16384,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="evalplus",
        primary_metric="pass_at_k",
        aliases=("humaneval+", "humaneval-plus"),
        requires_code_execution=True,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="mbpp_plus",
        display_name="MBPP+",
        category="coding",
        runner="api",
        dataset="evalplus/mbppplus",
        description="378 practical Python programming problems with EvalPlus expanded unit test suites.",
        num_items=378,
        default_k=1,
        default_max_tokens=16384,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent=None,
        grader="evalplus",
        primary_metric="pass_at_k",
        aliases=("mbpp+", "mbpp-plus"),
        requires_code_execution=True,
        requires_docker=False,
    ),
    # ------------------------------------------------------------------
    # Agentic SWE & Terminal Benchmarks (runner="harbor")
    # ------------------------------------------------------------------
    BenchmarkSpec(
        id="deep_swe_1_1",
        display_name="DeepSWE 1.1",
        category="agentic",
        runner="harbor",
        dataset="datacurve/deep-swe-1-1",
        description="113 multi-language feature software engineering tasks executed in Docker via Harbor.",
        num_items=113,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent="claude-code",
        grader="harbor_verifier",
        primary_metric="pass_rate",
        aliases=("deep-swe-1-1", "deepswe_1_1", "deepswe"),
        requires_code_execution=True,
        requires_docker=True,
    ),
    BenchmarkSpec(
        id="terminal_bench_2_1",
        display_name="Terminal-Bench 2.1",
        category="agentic",
        runner="harbor",
        dataset="terminal-bench/terminal-bench-2-1",
        description="89 end-to-end Linux terminal, systems, and DevOps tasks executed in Docker via Harbor.",
        num_items=89,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent="claude-code",
        grader="harbor_verifier",
        primary_metric="pass_rate",
        aliases=("terminal-bench-2-1", "terminal_bench", "tbench_2_1"),
        requires_code_execution=True,
        requires_docker=True,
    ),
    BenchmarkSpec(
        id="swe_bench_pro",
        display_name="SWE-bench Pro",
        category="agentic",
        runner="harbor",
        dataset="cais/swebenchpro",
        description="731 multi-language repository-level software engineering tasks executed in Docker via Harbor.",
        num_items=731,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent="claude-code",
        grader="harbor_verifier",
        primary_metric="pass_rate",
        aliases=("swe-bench-pro", "swebenchpro", "swebench_pro"),
        requires_code_execution=True,
        requires_docker=True,
    ),
    BenchmarkSpec(
        id="swe_bench_verified",
        display_name="SWE-bench Verified",
        category="agentic",
        runner="harbor",
        dataset="swebench-verified",
        description="500 human-verified Python repository bug-fixing tasks executed in Docker via Harbor.",
        num_items=500,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.6,
        default_top_p=0.95,
        default_agent="claude-code",
        grader="harbor_verifier",
        primary_metric="pass_rate",
        aliases=("swe-bench-verified", "swebench_verified", "swebench-verified"),
        requires_code_execution=True,
        requires_docker=True,
    ),
    # ------------------------------------------------------------------
    # Curated lm-evaluation-harness presets (runner="lm_eval")
    # ------------------------------------------------------------------
    BenchmarkSpec(
        id="mmlu",
        display_name="MMLU",
        category="lm_eval",
        runner="lm_eval",
        dataset="mmlu",
        description="Massive Multitask Language Understanding 57-subject multiple-choice benchmark via lm-eval.",
        num_items=14042,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="acc",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="hellaswag",
        display_name="HellaSwag",
        category="lm_eval",
        runner="lm_eval",
        dataset="hellaswag",
        description="Commonsense natural language inference completion benchmark via lm-eval.",
        num_items=10042,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="acc_norm",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="arc_challenge",
        display_name="ARC-Challenge",
        category="lm_eval",
        runner="lm_eval",
        dataset="arc_challenge",
        description="AI2 Reasoning Challenge difficult grade-school science multiple-choice benchmark via lm-eval.",
        num_items=1172,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="acc_norm",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="winogrande",
        display_name="WinoGrande",
        category="lm_eval",
        runner="lm_eval",
        dataset="winogrande",
        description="Large-scale adversarial Winograd schema commonsense coreference benchmark via lm-eval.",
        num_items=1267,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="acc",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="bbh",
        display_name="BIG-Bench Hard",
        category="lm_eval",
        runner="lm_eval",
        dataset="bbh",
        description="23 challenging BIG-Bench reasoning tasks evaluated via lm-evaluation-harness.",
        num_items=6511,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="exact_match",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="truthfulqa_mc2",
        display_name="TruthfulQA MC2",
        category="lm_eval",
        runner="lm_eval",
        dataset="truthfulqa_mc2",
        description="TruthfulQA multi-true normalized probability truthfulness benchmark via lm-eval.",
        num_items=817,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="acc",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="gsm8k",
        display_name="GSM8K (lm-eval)",
        category="lm_eval",
        runner="lm_eval",
        dataset="gsm8k",
        description="Grade-school math word problems evaluated via lm-evaluation-harness.",
        num_items=1319,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="exact_match",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="piqa",
        display_name="PIQA",
        category="lm_eval",
        runner="lm_eval",
        dataset="piqa",
        description="Physical Interaction QA commonsense benchmark via lm-evaluation-harness.",
        num_items=1838,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="acc_norm",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
    BenchmarkSpec(
        id="boolq",
        display_name="BoolQ",
        category="lm_eval",
        runner="lm_eval",
        dataset="boolq",
        description="Yes/no reading comprehension questions from naturally occurring queries via lm-eval.",
        num_items=3270,
        default_k=1,
        default_max_tokens=None,
        default_temperature=0.0,
        default_top_p=0.95,
        default_agent=None,
        grader="lm_eval",
        primary_metric="acc",
        aliases=(),
        requires_code_execution=False,
        requires_docker=False,
    ),
)


def _normalize_lookup_key(name: str) -> str:
    """Normalize a benchmark name for case/hyphen-insensitive lookup."""
    return name.strip().lower().replace("-", "_")


BENCHMARKS_BY_ID: dict[str, BenchmarkSpec] = {spec.id: spec for spec in BENCHMARK_SPECS}
_ALIAS_TO_ID: dict[str, str] = {}
for _spec in BENCHMARK_SPECS:
    _ALIAS_TO_ID[_normalize_lookup_key(_spec.id)] = _spec.id
    for _alias in _spec.aliases:
        _ALIAS_TO_ID[_normalize_lookup_key(_alias)] = _spec.id


def register_benchmark(spec: BenchmarkSpec, *, overwrite: bool = False) -> BenchmarkSpec:
    """Register an additional :class:`BenchmarkSpec` at runtime.

    Args:
        spec: Benchmark specification to register.
        overwrite: If ``True``, replace an existing entry with the same ``id``.

    Returns:
        The registered :class:`BenchmarkSpec`.

    Raises:
        ValueError: If ``spec.id`` is already registered and ``overwrite`` is ``False``.
    """
    if spec.id in BENCHMARKS_BY_ID and not overwrite:
        raise ValueError(f"Benchmark {spec.id!r} is already registered.")
    BENCHMARKS_BY_ID[spec.id] = spec
    _ALIAS_TO_ID[_normalize_lookup_key(spec.id)] = spec.id
    for alias in spec.aliases:
        _ALIAS_TO_ID[_normalize_lookup_key(alias)] = spec.id
    return spec


def get_benchmark_spec(name: str) -> BenchmarkSpec | None:
    """Look up a registered :class:`BenchmarkSpec` by canonical id or alias.

    Args:
        name: Benchmark identifier or alias string.

    Returns:
        The matching :class:`BenchmarkSpec`, or ``None`` if unregistered.
    """
    if not isinstance(name, str) or not name.strip():
        return None
    direct = BENCHMARKS_BY_ID.get(name)
    if direct is not None:
        return direct
    canonical = _ALIAS_TO_ID.get(_normalize_lookup_key(name))
    if canonical is None:
        return None
    return BENCHMARKS_BY_ID.get(canonical)


def list_benchmarks(
    *,
    category: BenchmarkCategory | None = None,
    runner: BenchmarkRunner | None = None,
) -> list[BenchmarkSpec]:
    """Return registered benchmarks optionally filtered by category or runner.

    Args:
        category: Optional category filter (``"math"``, ``"science"``,
            ``"coding"``, ``"agentic"``, or ``"lm_eval"``).
        runner: Optional runner filter (``"api"``, ``"harbor"``, or ``"lm_eval"``).

    Returns:
        Ordered list of matching :class:`BenchmarkSpec` entries.
    """
    specs = list(BENCHMARKS_BY_ID.values())
    if category is not None:
        specs = [spec for spec in specs if spec.category == category]
    if runner is not None:
        specs = [spec for spec in specs if spec.runner == runner]
    return specs


def partition_eval_tasks(
    tasks: str | collections.abc.Sequence[tp.Any],
) -> tuple[list[str], list[str], list[tp.Any]]:
    """Partition heterogeneous eval tasks into ``(api_tasks, harbor_tasks, lm_eval_tasks)``.

    Registered ``runner="api"`` and ``runner="harbor"`` tasks resolve to their
    canonical benchmark IDs. Registered ``runner="lm_eval"`` presets and any
    unregistered task strings, dicts, or lm-eval task objects are preserved
    verbatim in ``lm_eval_tasks``.

    Args:
        tasks: Single task specification or sequence of task specifications.

    Returns:
        Three-tuple ``(api_tasks, harbor_tasks, lm_eval_tasks)``.
    """
    task_list = [tasks] if isinstance(tasks, str) else list(tasks)
    api_tasks: list[str] = []
    harbor_tasks: list[str] = []
    lm_eval_tasks: list[tp.Any] = []
    for task in task_list:
        if isinstance(task, str):
            spec = get_benchmark_spec(task)
            if spec is not None and spec.runner == "api":
                api_tasks.append(spec.id)
                continue
            if spec is not None and spec.runner == "harbor":
                harbor_tasks.append(spec.id)
                continue
        lm_eval_tasks.append(task)
    return api_tasks, harbor_tasks, lm_eval_tasks


__all__ = (
    "BENCHMARKS_BY_ID",
    "BENCHMARK_SPECS",
    "BenchmarkCategory",
    "BenchmarkGrader",
    "BenchmarkRunner",
    "BenchmarkSpec",
    "get_benchmark_spec",
    "list_benchmarks",
    "partition_eval_tasks",
    "register_benchmark",
)
