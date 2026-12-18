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

"""Evaluation, benchmark, and lm-evaluation-harness TypedDict schemas."""

from __future__ import annotations

import collections.abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    from easydel.inference.sampling_params import SamplingParams

BenchmarkTask = str | dict[str, Any] | Any
BenchmarkTasks = BenchmarkTask | collections.abc.Sequence[BenchmarkTask]


class EvalKwargs(TypedDict, total=False):
    """Keyword arguments for lm-eval, frontier API, Harbor, and Eyvan-tracked evaluations."""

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
    """Named benchmark suite extending :class:`EvalKwargs` with ``name`` and ``tasks``."""

    name: NotRequired[str]
    tasks: NotRequired[BenchmarkTasks]


@dataclass(slots=True)
class ResolvedBenchmarkConfig:
    """Validated, dispatch-ready form of a :class:`BenchmarkConfig`."""

    name: str
    tasks: list[BenchmarkTask]
    eval_kwargs: dict[str, Any]
