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

"""Benchmark orchestration for ELM models via lm-evaluation-harness."""

from __future__ import annotations

import collections.abc
import contextlib
import os
import time
from typing import Any

from eformer.loggings import get_logger

from .processing import override_lm_eval_code_exec as override_lm_eval_code_exec
from .types.eval import BenchmarkConfig, BenchmarkTask, BenchmarkTasks, ResolvedBenchmarkConfig

logger = get_logger("eLargeModelBenchmarking")

_cached_task_manager: Any = None
_cached_task_manager_key: tuple | None = None


def _task_manager_key(include_path: str | list | None, include_defaults: bool) -> tuple:
    """Return a hashable cache key for an lm-eval ``TaskManager`` configuration."""
    ip = tuple(include_path) if isinstance(include_path, list) else include_path
    return (ip, include_defaults)


def _lookup_cached_task_manager(include_path: str | list | None = None, include_defaults: bool = True) -> Any:
    """Return the cached ``TaskManager`` if its key matches, else ``None``."""
    if _cached_task_manager is not None and _cached_task_manager_key == _task_manager_key(
        include_path, include_defaults
    ):
        return _cached_task_manager
    return None


def _get_or_create_task_manager(
    *,
    verbosity: str | None = None,
    include_path: str | list | None = None,
    include_defaults: bool = True,
    metadata: dict | None = None,
    summary_logger: Any = None,
) -> Any:
    """Return a cached ``lm_eval.tasks.TaskManager``, creating one on first use."""
    global _cached_task_manager, _cached_task_manager_key
    resolved_logger = summary_logger if summary_logger is not None else logger
    key = _task_manager_key(include_path, include_defaults)

    if _cached_task_manager is not None and _cached_task_manager_key == key:
        resolved_logger.info(
            "Reusing cached lm-eval TaskManager (%s indexed tasks).",
            len(getattr(_cached_task_manager, "all_tasks", []) or []),
        )
        return _cached_task_manager

    from lm_eval.tasks import TaskManager  # type:ignore

    t0 = time.perf_counter()
    resolved_logger.info("Creating lm-eval TaskManager (this is a one-time cost per process).")
    tm = TaskManager(
        verbosity=verbosity,
        include_path=include_path,
        include_defaults=include_defaults,
        metadata=metadata,
    )
    resolved_logger.info(
        "lm-eval TaskManager ready in %.2fs with %s indexed tasks.",
        time.perf_counter() - t0,
        len(getattr(tm, "all_tasks", []) or []),
    )
    _cached_task_manager = tm
    _cached_task_manager_key = key
    return tm


def _task_name_fragment(task: BenchmarkTask) -> str | None:
    """Extract a short label from a task string, mapping, or lm-eval task object."""
    if isinstance(task, str):
        return task
    if isinstance(task, collections.abc.Mapping):
        for key in ("task", "alias", "group", "dataset_path", "dataset_name"):
            value = task.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return None
    for attr in ("task", "alias", "name"):
        value = getattr(task, attr, None)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _default_benchmark_name(tasks: collections.abc.Sequence[BenchmarkTask], index: int) -> str:
    """Build an auto-generated benchmark name from up to three task fragments."""
    fragments = [frag for task in tasks if (frag := _task_name_fragment(task))]
    if not fragments:
        return f"benchmark_{index + 1}"
    head = "+".join(fragment.replace("/", "_") for fragment in fragments[:3])
    return f"{head}+{len(fragments) - 3}more" if len(fragments) > 3 else head


def _normalize_tasks(tasks: BenchmarkTasks) -> list[BenchmarkTask]:
    """Coerce a single task or sequence into a non-empty list."""
    if isinstance(tasks, str):
        return [tasks]
    if isinstance(tasks, collections.abc.Sequence):
        normalized = list(tasks)
        if not normalized:
            raise ValueError("benchmark `tasks` must not be empty.")
        return normalized
    return [tasks]


def is_benchmark_config_like(value: Any) -> bool:
    """Return ``True`` when *value* is a mapping containing a ``"tasks"`` key."""
    return isinstance(value, collections.abc.Mapping) and "tasks" in value


def normalize_benchmark_configs(
    benchmarks: BenchmarkConfig | collections.abc.Sequence[BenchmarkConfig] | None,
    *,
    default_eval_config: collections.abc.Mapping[str, Any] | None = None,
) -> list[ResolvedBenchmarkConfig]:
    """Validate and resolve benchmark specs into a list of :class:`ResolvedBenchmarkConfig`.

    Args:
        benchmarks: Single :class:`BenchmarkConfig`, sequence of them, or ``None``.
        default_eval_config: Optional base eval settings merged under each benchmark entry.

    Raises:
        TypeError: If an entry is not a mapping with ``tasks`` or uses removed ``task`` alias.
        ValueError: If ``tasks`` is ``None`` or empty.
    """
    if benchmarks is None:
        return []
    if isinstance(benchmarks, collections.abc.Mapping) and "task" in benchmarks and "tasks" not in benchmarks:
        raise TypeError("benchmark configs must use `tasks`; the `task` alias is no longer supported.")

    if is_benchmark_config_like(benchmarks):
        raw_configs = [benchmarks]
    elif isinstance(benchmarks, collections.abc.Sequence) and not isinstance(benchmarks, (str, bytes)):
        raw_configs = list(benchmarks)
    else:
        raise TypeError("benchmarks must be a BenchmarkConfig or a sequence of BenchmarkConfig values.")

    resolved: list[ResolvedBenchmarkConfig] = []
    for index, benchmark in enumerate(raw_configs):
        if isinstance(benchmark, collections.abc.Mapping) and "task" in benchmark and "tasks" not in benchmark:
            raise TypeError("benchmark configs must use `tasks`; the `task` alias is no longer supported.")
        if not is_benchmark_config_like(benchmark):
            raise TypeError("each benchmark entry must be a mapping containing `tasks`.")

        merged = dict(default_eval_config or {})
        merged.update(dict(benchmark))

        tasks_value = merged.pop("tasks", None)
        if tasks_value is None:
            raise ValueError("benchmark config must define `tasks`.")

        tasks = _normalize_tasks(tasks_value)
        name = str(merged.pop("name", "") or "").strip() or _default_benchmark_name(tasks, index)
        resolved.append(ResolvedBenchmarkConfig(name=name, tasks=tasks, eval_kwargs=merged))

    return resolved


def task_uses_code_eval(task: Any) -> bool:
    """Return ``True`` when a task specification matches Humaneval/MBPP code execution."""
    hints = ("humaneval", "mbpp")

    def _matches(value: Any) -> bool:
        return isinstance(value, str) and any(h in value.lower() for h in hints)

    if _matches(task):
        return True
    if isinstance(task, collections.abc.Mapping):
        return any(_matches(task.get(key)) for key in ("task", "alias", "group", "dataset_path", "dataset_name"))
    return any(_matches(getattr(task, attr, None)) for attr in ("task", "alias", "name"))


def auto_code_eval_num_workers() -> int:
    """Return a conservative default worker count (capped at 16) for HF ``code_eval``."""
    return max(1, min(int(os.cpu_count() or 1), 16))


def _probe_task_names(names: list[str]) -> set[str]:
    """Check which candidate task names exist in the lm-eval TaskManager."""
    try:
        tm = _lookup_cached_task_manager() or _get_or_create_task_manager()
        all_tasks = set(getattr(tm, "all_tasks", []) or [])
        return {n for n in names if n in all_tasks}
    except Exception as exc:
        logger.warning("Failed to probe lm-eval task names: %s", exc)
        return set()


def maybe_resolve_instruct_task_variants(
    tasks: collections.abc.Sequence[BenchmarkTask],
    *,
    task_manager: Any | None,
    apply_chat_template: bool | str,
    summary_logger: Any | None = None,
) -> list[BenchmarkTask]:
    """Swap raw task names for ``*_instruct`` siblings when chat templating is enabled."""
    if not apply_chat_template:
        return list(tasks)

    candidates = [
        (idx, task, f"{task}_instruct")
        for idx, task in enumerate(tasks)
        if isinstance(task, str) and not task.endswith("_instruct")
    ]
    if not candidates:
        return list(tasks)

    available_tasks = (
        set(getattr(task_manager, "all_tasks", []) or [])
        if task_manager is not None
        else _probe_task_names([c[2] for c in candidates])
    )
    resolved_tasks = list(tasks)
    resolved_logger = summary_logger or logger
    for idx, orig, instruct in candidates:
        if instruct in available_tasks:
            resolved_logger.info(
                "apply_chat_template enabled; using instruct task variant %s instead of %s.",
                instruct,
                orig,
            )
            resolved_tasks[idx] = instruct
    return resolved_tasks


def _task_declares_generation_prefix(task: BenchmarkTask, task_manager: Any | None) -> bool:
    """Return ``True`` when an lm-eval task config declares a non-empty ``gen_prefix``."""
    if not isinstance(task, str) or task_manager is None:
        return False
    get_config = getattr(task_manager, "_get_config", None)
    if not callable(get_config):
        return False
    try:
        config = get_config(task)
    except Exception:
        return False
    gen_prefix = config.get("gen_prefix") if isinstance(config, collections.abc.Mapping) else None
    return isinstance(gen_prefix, str) and bool(gen_prefix.strip())


def maybe_disable_chat_template_for_prefilled_tasks(
    tasks: collections.abc.Sequence[BenchmarkTask],
    *,
    task_manager: Any | None,
    apply_chat_template: bool | str,
    summary_logger: Any | None = None,
) -> bool | str:
    """Disable chat templating when tasks already declare an assistant-side ``gen_prefix``."""
    if not apply_chat_template:
        return apply_chat_template
    prefixed_tasks = [task for task in tasks if _task_declares_generation_prefix(task, task_manager)]
    if not prefixed_tasks:
        return apply_chat_template
    (summary_logger or logger).info(
        "Disabling apply_chat_template for tasks with lm-eval gen_prefix prefill: %s",
        prefixed_tasks,
    )
    return False


def flatten_benchmark_metrics(
    benchmark_name: str,
    results: collections.abc.Mapping[str, Any],
) -> dict[str, float]:
    """Flatten ``results["results"]`` into ``benchmark/<name>/<task>/<metric>: float`` entries."""
    flattened: dict[str, float] = {}
    result_metrics = results.get("results", {})
    if not isinstance(result_metrics, collections.abc.Mapping):
        return flattened
    for task_name, metrics in result_metrics.items():
        if not isinstance(metrics, collections.abc.Mapping):
            continue
        for metric_name, value in metrics.items():
            if isinstance(value, (bool, int, float)):
                flattened[f"benchmark/{benchmark_name}/{task_name}/{metric_name}"] = float(value)
    return flattened


def run_lm_eval_with_esurge(
    *,
    surge: Any,
    processor: Any,
    tasks: str | collections.abc.Sequence[BenchmarkTask],
    max_length: int,
    fallback_batch_size: int | str | None,
    num_fewshot: int | None = None,
    eval_config: collections.abc.Mapping[str, Any] | None = None,
    stop_engine: bool = True,
    summary_logger: Any | None = None,
) -> dict[str, Any]:
    """Run lm-evaluation-harness tasks against an :class:`~easydel.inference.eSurge` engine.

    Args:
        surge: Running ``eSurge`` engine instance.
        processor: Model tokenizer/processor.
        tasks: Single task name or sequence of task specs.
        max_length: Maximum context + generation length.
        fallback_batch_size: Default batch size when omitted from *eval_config*.
        num_fewshot: Default few-shot count when omitted from *eval_config*.
        eval_config: ELM/lm-eval settings; adapter-specific keys are consumed here.
        stop_engine: Whether to call ``eval_adapter.stop()`` on completion.
        summary_logger: Optional logger override.

    Returns:
        Result dictionary produced by ``lm_eval.evaluator.simple_evaluate``.

    Raises:
        ImportError: If ``lm-eval`` is not installed.
    """
    try:
        from lm_eval import evaluator  # type:ignore
    except ImportError as e:
        raise ImportError("lm-eval is required for evaluation. Install with: pip install easydel[torch,lm-eval]") from e

    from easydel.inference.evaluations import eSurgeLMEvalAdapter

    resolved_logger = summary_logger or logger
    task_list = [tasks] if isinstance(tasks, str) else list(tasks)
    config = dict(eval_config or {})
    config.setdefault("apply_chat_template", False)
    apply_chat_template = config.get("apply_chat_template", False)

    batch_size = config.pop("batch_size", fallback_batch_size)
    device = config.pop("device", "cpu")
    num_fewshot = config.pop("num_fewshot", num_fewshot)
    code_eval_num_workers = config.pop("code_eval_num_workers", None)
    code_eval_timeout = config.pop("code_eval_timeout", None)
    if code_eval_num_workers is None and any(task_uses_code_eval(task) for task in task_list):
        code_eval_num_workers = auto_code_eval_num_workers()
        resolved_logger.info(
            "Auto-selected code_eval_num_workers=%s (os.cpu_count()=%s).",
            code_eval_num_workers,
            int(os.cpu_count() or 1),
        )
    include_path = config.pop("include_path", None)
    include_defaults = bool(config.pop("include_defaults", True))
    task_manager = config.pop("task_manager", None)

    adapter_start = time.perf_counter()
    resolved_logger.info("Preparing eSurge lm-eval adapter.")
    eval_adapter = eSurgeLMEvalAdapter(
        surge=surge,
        processor=processor,
        max_length=max_length,
        max_new_tokens=config.pop("max_new_tokens", 8192),
        hard_max_new_tokens=bool(config.pop("hard_max_new_tokens", False)),
        enable_thinking=bool(config.pop("enable_thinking", False)),
        chat_template_args=config.pop("chat_template_args", None),
        think_start_token=config.pop("think_start_token", None),
        think_end_token=config.pop("think_end_token", None),
        ignore_benchmark_eos_flags=bool(config.pop("ignore_benchmark_eos_flags", False)),
        batch_size=batch_size,
        temperature=config.pop("temperature", 0.0),
        top_p=config.pop("top_p", 0.95),
        sampling_params=config.pop("sampling_params", None),
        normalize_math_answers=bool(config.pop("normalize_math_answers", True)),
        math_answer_task_hints=config.pop("math_answer_task_hints", None),
    )
    resolved_logger.info("eSurge lm-eval adapter ready in %.2fs.", time.perf_counter() - adapter_start)

    if task_manager is None and (include_path is not None or not include_defaults):
        task_manager = _get_or_create_task_manager(
            verbosity=config.get("verbosity"),
            include_path=include_path,
            include_defaults=include_defaults,
            metadata=config.get("metadata"),
            summary_logger=resolved_logger,
        )

    task_list = maybe_resolve_instruct_task_variants(
        task_list,
        task_manager=task_manager,
        apply_chat_template=apply_chat_template,
        summary_logger=resolved_logger,
    )
    effective_task_manager = (
        task_manager if task_manager is not None else _lookup_cached_task_manager(include_path, include_defaults)
    )
    config["apply_chat_template"] = maybe_disable_chat_template_for_prefilled_tasks(
        task_list,
        task_manager=effective_task_manager,
        apply_chat_template=apply_chat_template,
        summary_logger=resolved_logger,
    )

    code_eval_ctx = (
        override_lm_eval_code_exec(num_workers=code_eval_num_workers, timeout=code_eval_timeout)
        if code_eval_num_workers is not None or code_eval_timeout is not None
        else contextlib.nullcontext()
    )

    try:
        resolved_logger.info(f"Starting evaluation on tasks: {task_list}")
        resolved_logger.info("Using eSurge engine")
        resolved_logger.info(
            "Batch size: %s, Few-shot: %s",
            batch_size,
            num_fewshot if num_fewshot is not None else "task-default",
        )
        eval_start = time.perf_counter()
        with code_eval_ctx:
            results = evaluator.simple_evaluate(
                model=eval_adapter,
                tasks=task_list,
                num_fewshot=num_fewshot,
                batch_size=batch_size,
                device=device,
                task_manager=effective_task_manager,
                **config,
            )
        resolved_logger.info("lm_eval.simple_evaluate finished in %.2fs.", time.perf_counter() - eval_start)
        resolved_logger.info("evaluation summary:")
        for task_name, metrics in results.get("results", {}).items():
            resolved_logger.info(f"{task_name}:")
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    resolved_logger.info(
                        f"  {metric_name}: {value:.4f}" if isinstance(value, float) else f"  {metric_name}: {value}"
                    )
        return results
    finally:
        if stop_engine and hasattr(eval_adapter, "stop"):
            eval_adapter.stop()
