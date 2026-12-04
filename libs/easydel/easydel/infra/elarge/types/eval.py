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

"""Evaluation, benchmark, and lm-evaluation-harness TypedDict schemas.

This module owns the per-field schemas consumed by the eLarge evaluation
surface in :mod:`easydel.infra.elarge.benchmarking` and the
:meth:`eLargeModel.eval` / :meth:`eLargeModel.run_benchmarks` entry points.
Together they cover the full kwarg surface of
``lm_eval.evaluator.simple_evaluate`` plus EasyDeL-specific extensions
(sampling overrides, code-eval isolation, math normalization, thinking
tokens), and the per-benchmark suite descriptor that eLarge resolves into a
:class:`ResolvedBenchmarkConfig` before dispatching.

Public types:
    - :data:`BenchmarkTask`: single-task specification union (string, mapping, or object).
    - :data:`BenchmarkTasks`: single task or sequence of tasks.
    - :class:`EvalKwargs`: lm-eval ``simple_evaluate`` kwargs plus EasyDeL extras.
    - :class:`BenchmarkConfig`: named benchmark suite (``EvalKwargs`` + ``name`` + ``tasks``).
    - :class:`ResolvedBenchmarkConfig`: validated, dispatch-ready dataclass form.
"""

from __future__ import annotations

import collections.abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    from easydel.inference.sampling_params import SamplingParams

# A single benchmark task specification: a task name string, a task config
# dict, or an lm-eval task object.
BenchmarkTask = str | dict[str, Any] | Any

# One or more benchmark task specifications.
BenchmarkTasks = BenchmarkTask | collections.abc.Sequence[BenchmarkTask]


class EvalKwargs(TypedDict, total=False):
    """Keyword arguments passed to EasyDeL's unified evaluation pipeline.

    Covers ``lm_eval.evaluator.simple_evaluate`` kwargs, EasyDeL's eSurge
    adapter extensions, frontier OpenAI-API benchmarks, Harbor agentic
    benchmarks, and live Eyvan experiment tracking.

    Attributes:
        num_fewshot: Number of few-shot examples. None for task default.
        max_new_tokens: Maximum tokens to generate per evaluation prompt.
        hard_max_new_tokens: If True, strictly enforce *max_new_tokens* even if
            the task requests more.
        enable_thinking: Enable chain-of-thought reasoning mode during evaluation.
        chat_template_args: Extra arguments passed to the chat template formatter.
            None for defaults.
        think_start_token: Token marking the start of a thinking block. None for
            model default.
        think_end_token: Token marking the end of a thinking block. None for
            model default.
        ignore_benchmark_eos_flags: Ignore EOS flags from the benchmark task
            definitions.
        temperature: Sampling temperature for generation (0.0 = greedy).
        top_p: Nucleus sampling probability threshold.
        sampling_params: Optional fixed SamplingParams template used for all
            benchmark generations. When provided, request-local sampling
            overrides are ignored except benchmark stop strings, which are
            merged into SamplingParams.stop.
        normalize_math_answers: Whether to normalize mathematical answers before
            comparison.
        math_answer_task_hints: Task name patterns that indicate math answer
            normalization should apply.
        code_eval_num_workers: Number of parallel workers for code evaluation
            tasks. None for auto.
        code_eval_timeout: Per-sample timeout in seconds for code execution. None
            for default.
        batch_size: Evaluation batch size. Can be int or ``"auto"``. None for
            engine default.
        max_batch_size: Upper bound on auto batch size. None for no limit.
        device: Device string for lm-eval (e.g., ``"cpu"``). None for default.
        use_cache: Path to cache evaluation requests. None to disable caching.
        limit: Limit the number of evaluation examples. Float for fraction, int
            for count. None for all.
        cache_requests: Whether to cache individual evaluation requests.
        rewrite_requests_cache: Whether to overwrite existing request cache.
        delete_requests_cache: Whether to delete the request cache after
            evaluation.
        check_integrity: Whether to verify dataset integrity before evaluation.
        write_out: Whether to write detailed evaluation outputs.
        log_samples: Whether to log individual sample results.
        evaluation_tracker: Optional evaluation tracker object for logging. None
            to disable.
        system_instruction: System instruction prepended to all prompts. None for
            none.
        apply_chat_template: Whether to apply chat template formatting. Can be
            bool or template name string.
        fewshot_as_multiturn: Format few-shot examples as multi-turn conversation.
        gen_kwargs: Additional generation kwargs as string or dict. None for
            defaults.
        task_manager: Custom lm-eval TaskManager instance. None to create
            automatically.
        verbosity: Logging verbosity level for lm-eval.
        predict_only: If True, only run prediction without scoring.
        samples: Pre-computed samples dict. None to generate fresh samples.
        bootstrap_iters: Number of bootstrap iterations for confidence intervals.
        random_seed: Global random seed. None for non-deterministic.
        numpy_random_seed: NumPy random seed. None inherits from *random_seed*.
        torch_random_seed: PyTorch random seed. None inherits from *random_seed*.
        fewshot_random_seed: Seed for few-shot example selection. None inherits
            from *random_seed*.
        confirm_run_unsafe_code: Whether to allow execution of untrusted code in
            evaluation.
        metadata: Additional metadata dict attached to evaluation results. None
            for none.
        include_path: Path to additional lm-eval task definitions. None for
            built-in tasks only.
        include_defaults: Whether to include default lm-eval task definitions.
        reasoning_effort: Reasoning effort level forwarded to frontier API and
            Harbor evaluations (``"none"``, ``"low"``, ``"medium"``, ``"high"``,
            or ``"xhigh"``).
        k: Number of samples (API ``avg@k``/``maj@k``/``pass@k``) or attempts
            (Harbor ``--n-attempts``) per problem. None uses each benchmark's
            registered default.
        max_tokens: Maximum output tokens per generation for frontier API
            benchmarks. None uses each benchmark's registered default.
        concurrency: Maximum concurrent requests (API benchmarks) or concurrent
            Docker containers (Harbor benchmarks).
        agent: Harbor agent harness for agentic benchmarks (``"claude-code"``,
            ``"mini-swe-agent"``, or ``"terminus-2"``).
        openai_url: Base URL of a live OpenAI-compatible ``/v1`` endpoint. When
            provided for API/Harbor benchmarks, ``eLargeModel.eval()`` attaches
            directly to this endpoint without loading local model weights.
        anthropic_url: Base URL of a live Anthropic Messages API endpoint (used
            by Harbor ``claude-code``; derived from ``openai_url`` when omitted).
        api_key: Bearer / API key used when querying ``openai_url`` or
            ``anthropic_url``.
        served_model: Served model identifier sent in API/Harbor requests.
            Defaults to the local engine name or ``model.name_or_path``.
        max_retries: Retry attempts for transient HTTP errors (API benchmarks)
            or container/pull ``RuntimeError``s (Harbor ``--max-retries``).
        claude_max_output_tokens: Maximum output tokens exported via
            ``CLAUDE_CODE_MAX_OUTPUT_TOKENS`` when running Harbor with
            ``claude-code``.
        output_dir: Directory for resumable API JSONL checkpoints, Harbor job
            artifacts, and per-benchmark summary JSON files.
        overwrite: When True, ignore existing resumable API checkpoint/summary
            files and recompute from scratch.
        code_timeout_s: Per-test subprocess timeout in seconds for execution-
            graded API coding benchmarks (LiveCodeBench, HumanEval+, MBPP+).
        shard_index: Optional 0-based worker shard index for distributed Harbor
            runs.
        num_shards: Optional total worker shard count (>1 enables deterministic
            round-robin Harbor task sharding).
        include_task_names: Explicit sequence of Harbor task names to run.
        exclude_task_names: Explicit sequence of Harbor task names to skip.
        harbor_bin: Optional explicit path to the ``harbor`` executable.
        use_sudo_docker: Prefix Harbor and Docker cleanup commands with
            ``sudo -n`` when running without root privileges.
        enable_docker_cleanup: Enable periodic Docker image and BuildKit cache
            pruning during Harbor runs.
        docker_prune_interval_s: Seconds between periodic Docker prune sweeps.
        poll_interval_s: Seconds between live Harbor trial-progress polls.
        gcs_backup_dir: Optional local or remote (``gs://...``) directory prefix
            for archiving Harbor summary JSON files via ``ePath``.
        use_eyvan_track: Enable real-time metric streaming to Eyvan tracking
            (``eyvan-tracker`` / ``eyvan dashboard``).
        eyvan_track_name: Human-readable Eyvan tracking run name.
        eyvan_track_experiment: Optional Eyvan experiment name or ID to attach
            this evaluation run to.
        eyvan_track_group: Optional Eyvan tracking group label.
        eyvan_track_tags: Optional tags attached to the Eyvan evaluation run.
        eyvan_track_project: Eyvan project slug (defaults to ``"easydel-eval"``).
        eyvan_track_url: Optional ``eyvan-tracker`` HTTP URL (``http://...``) or
            tracking store URI (``gs://...``, ``file://...``, or local path).
        eyvan_track_uri: Optional explicit Eyvan tracking store URI (alias for
            ``eyvan_track_url`` taking precedence when both are provided).
        eyvan_track_owner: Optional owner/researcher attribution on the Eyvan run.
        eyvan_track_visibility: Optional visibility (``"private"``, ``"shared"``,
            or ``"team"``) for the Eyvan run.
        eyvan_track_flush_interval_s: Background Eyvan segment flush interval in
            seconds.
    """

    num_fewshot: NotRequired[int | None]
    max_new_tokens: NotRequired[int]
    hard_max_new_tokens: NotRequired[bool]
    enable_thinking: NotRequired[bool]
    chat_template_args: NotRequired[dict[str, Any] | None]
    think_start_token: NotRequired[str | None]
    think_end_token: NotRequired[str | None]
    ignore_benchmark_eos_flags: NotRequired[bool]
    temperature: NotRequired[float]
    top_p: NotRequired[float]
    sampling_params: NotRequired[SamplingParams | dict[str, Any] | None]
    normalize_math_answers: NotRequired[bool]
    math_answer_task_hints: NotRequired[collections.abc.Sequence[str] | str | None]
    code_eval_num_workers: NotRequired[int | None]
    code_eval_timeout: NotRequired[float | int | None]
    batch_size: NotRequired[int | str | None]
    max_batch_size: NotRequired[int | None]
    device: NotRequired[str | None]
    use_cache: NotRequired[str | None]
    limit: NotRequired[int | float | None]
    cache_requests: NotRequired[bool]
    rewrite_requests_cache: NotRequired[bool]
    delete_requests_cache: NotRequired[bool]
    check_integrity: NotRequired[bool]
    write_out: NotRequired[bool]
    log_samples: NotRequired[bool]
    evaluation_tracker: NotRequired[Any | None]
    system_instruction: NotRequired[str | None]
    apply_chat_template: NotRequired[bool | str]
    fewshot_as_multiturn: NotRequired[bool]
    gen_kwargs: NotRequired[str | dict[str, Any] | None]
    task_manager: NotRequired[Any | None]
    verbosity: NotRequired[Any]
    predict_only: NotRequired[bool]
    samples: NotRequired[dict[str, Any] | None]
    bootstrap_iters: NotRequired[int]
    random_seed: NotRequired[int | None]
    numpy_random_seed: NotRequired[int | None]
    torch_random_seed: NotRequired[int | None]
    fewshot_random_seed: NotRequired[int | None]
    confirm_run_unsafe_code: NotRequired[bool]
    metadata: NotRequired[dict[str, Any] | None]
    include_path: NotRequired[str | None]
    include_defaults: NotRequired[bool]
    # Frontier OpenAI-API & Harbor agentic evaluation options
    reasoning_effort: NotRequired[Literal["none", "low", "medium", "high", "xhigh"] | None]
    k: NotRequired[int | None]
    max_tokens: NotRequired[int | None]
    concurrency: NotRequired[int | None]
    agent: NotRequired[Literal["claude-code", "mini-swe-agent", "terminus-2"] | None]
    openai_url: NotRequired[str | None]
    anthropic_url: NotRequired[str | None]
    api_key: NotRequired[str | None]
    served_model: NotRequired[str | None]
    max_retries: NotRequired[int | None]
    claude_max_output_tokens: NotRequired[int | None]
    output_dir: NotRequired[str | None]
    overwrite: NotRequired[bool]
    code_timeout_s: NotRequired[float | int | None]
    shard_index: NotRequired[int | None]
    num_shards: NotRequired[int | None]
    include_task_names: NotRequired[collections.abc.Sequence[str] | None]
    exclude_task_names: NotRequired[collections.abc.Sequence[str] | None]
    harbor_bin: NotRequired[str | None]
    use_sudo_docker: NotRequired[bool]
    enable_docker_cleanup: NotRequired[bool]
    docker_prune_interval_s: NotRequired[float | int | None]
    poll_interval_s: NotRequired[float | int | None]
    gcs_backup_dir: NotRequired[str | None]
    # Live Eyvan experiment tracking options
    use_eyvan_track: NotRequired[bool | None]
    eyvan_track_name: NotRequired[str | None]
    eyvan_track_experiment: NotRequired[str | None]
    eyvan_track_group: NotRequired[str | None]
    eyvan_track_tags: NotRequired[collections.abc.Sequence[str] | None]
    eyvan_track_project: NotRequired[str | None]
    eyvan_track_url: NotRequired[str | None]
    eyvan_track_uri: NotRequired[str | None]
    eyvan_track_owner: NotRequired[str | None]
    eyvan_track_visibility: NotRequired[Literal["private", "shared", "team"] | None]
    eyvan_track_flush_interval_s: NotRequired[float | int | None]


class BenchmarkConfig(EvalKwargs, total=False):
    """Configuration for a single named benchmark suite.

    Inherits all evaluation keyword arguments from :class:`EvalKwargs` and adds
    benchmark-level identity and task selection fields.

    Attributes:
        name: Human-readable name for this benchmark suite.
        tasks: Task specification(s) to evaluate.
    """

    name: NotRequired[str]
    tasks: NotRequired[BenchmarkTasks]


@dataclass(slots=True)
class ResolvedBenchmarkConfig:
    """Normalized, ready-to-run form of a :class:`BenchmarkConfig` after validation.

    Attributes:
        name: Resolved benchmark name (auto-generated if not provided).
        tasks: Flat list of resolved task specifications.
        eval_kwargs: Merged evaluation keyword arguments ready for lm-eval.
    """

    name: str
    tasks: list[BenchmarkTask]
    eval_kwargs: dict[str, Any]
