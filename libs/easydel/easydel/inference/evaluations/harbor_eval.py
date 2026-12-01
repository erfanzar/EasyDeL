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

"""Official Harbor agentic benchmark evaluator for EasyDeL.

Drives the unmodified ``harbor`` CLI against a live OpenAI/Anthropic-compatible
inference server (such as ``eSurgeApiServer``) for agentic SWE and terminal
benchmarks:

- ``deep_swe_1_1`` (``datacurve/deep-swe-1-1``)
- ``terminal_bench_2_1`` (``terminal-bench/terminal-bench-2-1``)
- ``swe_bench_pro`` (``cais/swebenchpro``)
- ``swe_bench_verified`` (``swebench-verified``)

Supported agents: ``claude-code`` (Anthropic ``/v1/messages``),
``mini-swe-agent`` (OpenAI ``/v1/chat/completions``), and ``terminus-2``
(OpenAI ``/v1/chat/completions``).

Supports single-host and deterministic round-robin sharded execution,
``--max-retries``, ``CLAUDE_CODE_MAX_OUTPUT_TOKENS``, safe background Docker
BuildKit/image cleanup, live trial-progress polling, and optional remote backup
via ``eformer.paths.ePath``.
"""

from __future__ import annotations

import collections.abc
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import typing as tp
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from eformer.loggings import get_logger

from .benchmark_registry import BenchmarkSpec, get_benchmark_spec

if tp.TYPE_CHECKING:
    from .eval_tracker import EvalTracker

logger = get_logger("HarborEval")

HarborAgent = tp.Literal["claude-code", "mini-swe-agent", "terminus-2"]
SUPPORTED_HARBOR_AGENTS: tuple[str, ...] = ("claude-code", "mini-swe-agent", "terminus-2")
HarborProgressCallback = tp.Callable[[str, int, int, dict[str, float]], None]

_LOCAL_FALLBACK_API_KEY = "easydel-local"


@dataclass(slots=True)
class HarborEvalConfig:
    """Configuration for executing Harbor agentic benchmarks.

    Attributes:
        openai_url: OpenAI-compatible base URL (e.g. ``"http://127.0.0.1:11556/v1"``).
            Either ``openai_url`` or ``anthropic_url`` must be supplied.
        anthropic_url: Anthropic Messages API base URL (e.g. ``"http://127.0.0.1:11556"``).
            Derived automatically by stripping ``/v1`` from ``openai_url`` when omitted.
        api_key: API key forwarded to the agent container. When empty, a local
            non-empty placeholder token is passed so agent CLIs do not reject
            unauthenticated local servers.
        served_model: Model identifier exposed by the server.
        agent: Harbor agent harness (``"claude-code"``, ``"mini-swe-agent"``, or
            ``"terminus-2"``).
        reasoning_effort: Reasoning effort forwarded to ``claude-code`` (e.g.
            ``"low"``, ``"medium"``, ``"high"``, ``"xhigh"``).
        concurrency: Number of concurrent Docker trials (``--n-concurrent``).
        n_attempts: Attempts per task (``--n-attempts``).
        max_retries: Harbor retries on transient Docker/pull ``RuntimeError``s
            (``--max-retries``).
        claude_max_output_tokens: Output token cap exported via
            ``--ae CLAUDE_CODE_MAX_OUTPUT_TOKENS=...`` for ``claude-code``.
        n_tasks: Optional cap on number of tasks (``--n-tasks``) for smoke tests.
        shard_index: Optional 0-based worker shard index for distributed runs.
        num_shards: Optional total number of shards (>1 enables deterministic
            round-robin sharding via ``--include-task-name``).
        include_task_names: Explicit list of Harbor task names to include.
        exclude_task_names: Explicit list of Harbor task names to skip.
        output_dir: Local directory for Harbor jobs and JSON summaries.
        job_name: Optional explicit Harbor ``--job-name``.
        harbor_bin: Optional explicit path to the ``harbor`` executable.
        harbor_python: Optional explicit path to Harbor's Python interpreter
            used when discovering dataset task names for sharded execution.
        use_sudo_docker: Prefix Harbor and Docker prune commands with
            ``sudo -n -E`` / ``sudo -n`` when not running as root.
        enable_docker_cleanup: Periodically prune stale Docker images and
            BuildKit cache during long multi-wave runs.
        docker_prune_interval_s: Seconds between periodic Docker prune sweeps.
        docker_prune_until: Docker ``until=<duration>`` filter for periodic sweeps.
        poll_interval_s: Seconds between live trial-progress polls while Harbor runs.
        gcs_backup_dir: Optional local or remote (e.g. ``gs://...``) directory
            prefix where summary JSON files are archived via ``ePath``.
        dry_run: Return the resolved CLI command without executing Harbor.
    """

    openai_url: str | None = None
    anthropic_url: str | None = None
    api_key: str = ""
    served_model: str = "default"
    agent: HarborAgent = "claude-code"
    reasoning_effort: str | None = "xhigh"
    concurrency: int = 16
    n_attempts: int = 1
    max_retries: int = 3
    claude_max_output_tokens: int | None = 64000
    n_tasks: int | None = None
    shard_index: int | None = None
    num_shards: int | None = None
    include_task_names: tuple[str, ...] | list[str] | None = None
    exclude_task_names: tuple[str, ...] | list[str] | None = None
    output_dir: str | Path | None = None
    job_name: str | None = None
    harbor_bin: str | None = None
    harbor_python: str | None = None
    use_sudo_docker: bool = False
    enable_docker_cleanup: bool = True
    docker_prune_interval_s: float = 300.0
    docker_prune_until: str = "10m"
    poll_interval_s: float = 10.0
    gcs_backup_dir: str | None = None
    dry_run: bool = False


def resolve_harbor_endpoints(
    *,
    openai_url: str | None = None,
    anthropic_url: str | None = None,
) -> tuple[str, str, str]:
    """Normalize ``(anthropic_url, openai_url, host_ip)`` from either URL.

    Args:
        openai_url: Optional OpenAI base URL (with or without ``/v1``).
        anthropic_url: Optional Anthropic base URL (without ``/v1``).

    Returns:
        Three-tuple ``(anthropic_base_url, openai_base_url, host_ip)``.

    Raises:
        ValueError: If neither ``openai_url`` nor ``anthropic_url`` is provided.
    """
    raw_anth = (anthropic_url or "").strip().rstrip("/")
    raw_oai = (openai_url or "").strip().rstrip("/")
    if not raw_anth and not raw_oai:
        raise ValueError("Provide either `openai_url` or `anthropic_url` for Harbor evaluation.")

    if raw_anth:
        anth = raw_anth[:-3] if raw_anth.endswith("/v1") else raw_anth
    else:
        anth = raw_oai[:-3] if raw_oai.endswith("/v1") else raw_oai

    if raw_oai:
        oai = raw_oai if raw_oai.endswith("/v1") else f"{raw_oai}/v1"
    else:
        oai = f"{anth}/v1"

    host_ip = urlparse(anth).hostname or urlparse(oai).hostname or "127.0.0.1"
    return anth, oai, host_ip


def find_harbor_binary(harbor_bin: str | None = None) -> str:
    """Locate the ``harbor`` executable without hardcoding user-specific paths."""
    if harbor_bin and str(harbor_bin).strip():
        return str(harbor_bin).strip()
    which = shutil.which("harbor")
    if which:
        return which
    local_bin = Path.home() / ".local" / "bin" / "harbor"
    if local_bin.exists():
        return str(local_bin)
    return "harbor"


def find_harbor_python(harbor_python: str | None = None) -> str:
    """Locate Harbor's Python interpreter for dataset task discovery."""
    if harbor_python and str(harbor_python).strip():
        return str(harbor_python).strip()
    uv_tool_py = Path.home() / ".local" / "share" / "uv" / "tools" / "harbor" / "bin" / "python"
    if uv_tool_py.exists():
        return str(uv_tool_py)
    return "python3"


def resolve_harbor_dataset(benchmark: str) -> tuple[str, str]:
    """Return ``(canonical_benchmark_id, harbor_dataset_slug)`` for a Harbor benchmark.

    Raises:
        ValueError: If *benchmark* is not a registered Harbor benchmark.
    """
    spec: BenchmarkSpec | None = get_benchmark_spec(benchmark)
    if spec is None or spec.runner != "harbor":
        raise ValueError(
            f"Unsupported Harbor benchmark {benchmark!r}. "
            "Use a registered Harbor benchmark (e.g. 'deep_swe_1_1', 'terminal_bench_2_1', "
            "'swe_bench_pro', 'swe_bench_verified')."
        )
    return spec.id, spec.dataset


def plan_harbor_shards(
    task_names: collections.abc.Sequence[str],
    num_shards: int,
    *,
    exclude_tasks: collections.abc.Iterable[str] | None = None,
) -> dict[int, list[str]]:
    """Deterministically round-robin shard sorted Harbor task names across workers.

    Args:
        task_names: Sequence of Harbor task identifiers.
        num_shards: Number of worker shards (must be >= 1).
        exclude_tasks: Optional collection of already-completed task names to skip.

    Returns:
        Mapping ``{shard_index: [task_name, ...]}`` for ``0 <= shard_index < num_shards``.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    excluded = {str(t) for t in (exclude_tasks or ())}
    pending = sorted({str(t) for t in task_names if str(t) not in excluded})
    shards: dict[int, list[str]] = {idx: [] for idx in range(num_shards)}
    for pos, task in enumerate(pending):
        shards[pos % num_shards].append(task)
    return shards


def select_task_shard(
    task_names: collections.abc.Sequence[str],
    shard_index: int,
    num_shards: int,
    *,
    exclude_tasks: collections.abc.Iterable[str] | None = None,
) -> list[str]:
    """Return the deterministic round-robin task slice owned by ``shard_index``."""
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index={shard_index} out of range for num_shards={num_shards}")
    return plan_harbor_shards(task_names, num_shards, exclude_tasks=exclude_tasks)[shard_index]


def discover_harbor_tasks(dataset_name: str, *, harbor_python: str | None = None) -> list[str]:
    """Query Harbor's ``DatasetConfig`` to list sorted task names for a dataset."""
    py_bin = find_harbor_python(harbor_python)
    code = "\n".join(
        [
            "import asyncio, json, sys",
            "from harbor.models.job.config import DatasetConfig",
            "async def go():",
            "    tcs = await DatasetConfig(name=sys.argv[1]).get_task_configs()",
            "    print(json.dumps(sorted(tc.get_task_id().get_name() for tc in tcs)))",
            "asyncio.run(go())",
        ]
    )
    out = subprocess.check_output([py_bin, "-c", code, dataset_name], text=True)
    lines = [line.strip() for line in out.strip().splitlines() if line.strip()]
    return list(json.loads(lines[-1])) if lines else []


def build_harbor_command(
    *,
    benchmark: str,
    config: HarborEvalConfig,
    output_dir: Path,
    job_name: str,
    include_task_names: collections.abc.Sequence[str] | None = None,
    exclude_task_names: collections.abc.Sequence[str] | None = None,
) -> list[str]:
    """Build the exact ``harbor run`` CLI invocation for a benchmark and agent.

    Args:
        benchmark: Registered Harbor benchmark identifier or alias.
        config: :class:`HarborEvalConfig` describing endpoints, agent, and limits.
        output_dir: Directory passed to ``--jobs-dir``.
        job_name: Job directory name passed to ``--job-name``.
        include_task_names: Optional explicit task allowlist (for sharded execution).
        exclude_task_names: Optional explicit task blocklist.

    Returns:
        Argv list ready for :func:`subprocess.Popen` or :func:`subprocess.run`.

    Raises:
        ValueError: On unsupported benchmark, agent, or missing endpoint URL.
    """
    _, dataset = resolve_harbor_dataset(benchmark)
    agent = str(config.agent).strip()
    if agent not in SUPPORTED_HARBOR_AGENTS:
        raise ValueError(f"Unsupported Harbor agent {agent!r}. Supported: {', '.join(SUPPORTED_HARBOR_AGENTS)}")

    anth_url, oai_url, host_ip = resolve_harbor_endpoints(
        openai_url=config.openai_url,
        anthropic_url=config.anthropic_url,
    )
    effective_key = config.api_key if config.api_key else _LOCAL_FALLBACK_API_KEY
    binary = find_harbor_binary(config.harbor_bin)

    cmd: list[str] = [
        binary,
        "run",
        "--dataset",
        dataset,
        "--job-name",
        job_name,
        "--jobs-dir",
        str(output_dir),
        "--env",
        "docker",
        "--n-concurrent",
        str(max(1, int(config.concurrency))),
        "--n-attempts",
        str(max(1, int(config.n_attempts))),
        "--allow-agent-host",
        host_ip,
    ]

    if int(config.max_retries) > 0:
        cmd.extend(["--max-retries", str(int(config.max_retries)), "--retry-include", "RuntimeError"])

    if config.n_tasks is not None and int(config.n_tasks) > 0:
        cmd.extend(["--n-tasks", str(int(config.n_tasks))])

    if agent == "claude-code":
        cmd.extend(
            [
                "--agent",
                "claude-code",
                "--model",
                f"anthropic/{config.served_model}",
                "--ak",
                f"base_url={anth_url}",
            ]
        )
        if config.reasoning_effort and str(config.reasoning_effort).strip():
            cmd.extend(["--ak", f"reasoning_effort={str(config.reasoning_effort).strip()}"])
        cmd.extend(
            [
                "--ae",
                f"ANTHROPIC_BASE_URL={anth_url}",
                "--ae",
                f"ANTHROPIC_API_KEY={effective_key}",
                "--ae",
                f"ANTHROPIC_AUTH_TOKEN={effective_key}",
            ]
        )
        if config.claude_max_output_tokens is not None and int(config.claude_max_output_tokens) > 0:
            cmd.extend(["--ae", f"CLAUDE_CODE_MAX_OUTPUT_TOKENS={int(config.claude_max_output_tokens)}"])
    elif agent == "mini-swe-agent":
        cmd.extend(
            [
                "--agent",
                "mini-swe-agent",
                "--model",
                f"openai/{config.served_model}",
                "--ae",
                f"OPENAI_API_KEY={effective_key}",
                "--ae",
                f"OPENAI_BASE_URL={oai_url}",
                "--ae",
                f"OPENAI_API_BASE={oai_url}",
            ]
        )
    elif agent == "terminus-2":
        cmd.extend(
            [
                "--agent",
                "terminus-2",
                "--model",
                f"openai/{config.served_model}",
                "--ak",
                f"api_base={oai_url}",
                "--ae",
                f"OPENAI_API_KEY={effective_key}",
                "--ae",
                f"OPENAI_BASE_URL={oai_url}",
                "--ae",
                f"OPENAI_API_BASE={oai_url}",
            ]
        )

    for task_name in include_task_names or ():
        cmd.extend(["--include-task-name", str(task_name)])
    for task_name in exclude_task_names or ():
        cmd.extend(["--exclude-task-name", str(task_name)])

    if config.use_sudo_docker and hasattr(os, "geteuid") and os.geteuid() != 0:
        cmd = ["sudo", "-n", "-E", *cmd]

    return cmd


def redact_harbor_command(cmd: collections.abc.Sequence[str], api_key: str) -> list[str]:
    """Return a log-safe copy of *cmd* with any non-empty *api_key* masked."""
    if not api_key:
        return list(cmd)
    return [arg.replace(api_key, "***") for arg in cmd]


def collect_harbor_trials(root: Path, *, worker_label: str | None = None) -> list[dict[str, tp.Any]]:
    """Collect and parse all Harbor trial ``result.json`` files under *root*."""
    trials: list[dict[str, tp.Any]] = []
    if not root.exists():
        return trials
    for result_file in sorted(root.rglob("result.json")):
        try:
            data = json.loads(result_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "task_name" not in data:
            continue
        verifier = data.get("verifier_result") or {}
        rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
        reward_val: float | None = None
        if isinstance(rewards, dict) and rewards:
            candidate = rewards.get("reward", next(iter(rewards.values())))
            if isinstance(candidate, int | float) and not isinstance(candidate, bool):
                reward_val = float(candidate)
        elif isinstance(verifier, dict):
            candidate = verifier.get("reward")
            if isinstance(candidate, int | float) and not isinstance(candidate, bool):
                reward_val = float(candidate)

        exc_info = data.get("exception_info")
        is_pass = reward_val is not None and reward_val >= 0.999
        entry: dict[str, tp.Any] = {
            "task_name": str(data["task_name"]),
            "reward": reward_val,
            "passed": bool(is_pass),
            "has_error": bool(exc_info) and not is_pass,
            "exception_type": exc_info.get("exception_type") if isinstance(exc_info, dict) else None,
            "rewards": dict(rewards) if isinstance(rewards, dict) else {},
        }
        if worker_label is not None:
            entry["worker"] = worker_label
        trials.append(entry)
    return trials


def summarize_harbor_trials(
    trials: collections.abc.Sequence[collections.abc.Mapping[str, tp.Any]],
    *,
    benchmark: str | None = None,
) -> dict[str, tp.Any]:
    """Compute official pass/fail/error/partial summary statistics from Harbor trials."""
    trial_list = [dict(t) for t in trials]
    total = len(trial_list)
    passed = sum(1 for t in trial_list if t.get("passed"))
    errors = sum(1 for t in trial_list if t.get("has_error") and not t.get("passed"))
    failed = total - passed - errors
    partials = [
        float(t["rewards"]["partial"])
        for t in trial_list
        if isinstance(t.get("rewards"), dict)
        and isinstance(t["rewards"].get("partial"), int | float)
        and not isinstance(t["rewards"].get("partial"), bool)
    ]
    summary: dict[str, tp.Any] = {
        "total_trials": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "pass_rate": round(passed / total, 6) if total else 0.0,
        "pass_pct": round(100.0 * passed / total, 2) if total else 0.0,
        "avg_partial": round(sum(partials) / len(partials), 4) if partials else None,
        "trials": trial_list,
    }
    if benchmark is not None:
        summary["benchmark"] = benchmark
    return summary


def merge_shard_results(
    shard_trial_lists: collections.abc.Sequence[collections.abc.Sequence[collections.abc.Mapping[str, tp.Any]]],
    *,
    benchmark: str,
) -> dict[str, tp.Any]:
    """Deduplicate and merge trial lists collected from multiple distributed Harbor shards.

    When the same ``task_name`` appears in multiple shards (e.g. after a worker
    retry or handoff), prefers passing trials over failing trials and non-error
    trials over error trials.
    """
    by_task: dict[str, dict[str, tp.Any]] = {}
    for shard_trials in shard_trial_lists:
        for raw_trial in shard_trials:
            trial = dict(raw_trial)
            task_name = str(trial["task_name"])
            prev = by_task.get(task_name)
            if prev is None:
                by_task[task_name] = trial
            elif not prev.get("passed") and trial.get("passed"):
                by_task[task_name] = trial
            elif prev.get("has_error") and not trial.get("has_error") and not prev.get("passed"):
                by_task[task_name] = trial
    ordered = [by_task[name] for name in sorted(by_task)]
    return summarize_harbor_trials(ordered, benchmark=benchmark)


# ---------------------------------------------------------------------------
# Safe Docker BuildKit / image cleanup loop
# ---------------------------------------------------------------------------


def prune_docker_artifacts(*, until: str = "10m", use_sudo_docker: bool = False) -> None:
    """Safely prune unused Docker images and BuildKit cache older than *until*.

    Never raises if Docker is unavailable or permission is denied.
    """
    prefix = ["sudo", "-n"] if (use_sudo_docker and hasattr(os, "geteuid") and os.geteuid() != 0) else []
    for subcmd in ("image", "builder"):
        cmd = [*prefix, "docker", subcmd, "prune", "-af", "--filter", f"until={until}"]
        try:
            subprocess.run(
                cmd,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
        except Exception:
            continue


class DockerPruneLoop:
    """Thread-safe periodic Docker image/BuildKit pruner with clean teardown.

    Unlike spawning an external shell loop, this daemon thread wakes cleanly on
    a :class:`threading.Event` and never leaves orphaned child processes behind.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        interval_s: float = 300.0,
        until: str = "10m",
        final_until: str = "2m",
        use_sudo_docker: bool = False,
        prune_fn: tp.Callable[..., None] = prune_docker_artifacts,
    ) -> None:
        self._enabled = bool(enabled) and float(interval_s) > 0.0
        self._interval_s = float(interval_s)
        self._until = str(until)
        self._final_until = str(final_until)
        self._use_sudo_docker = bool(use_sudo_docker)
        self._prune_fn = prune_fn
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._prune_fn(until=self._until, use_sudo_docker=self._use_sudo_docker)

    def __enter__(self) -> DockerPruneLoop:
        if self._enabled:
            self._thread = threading.Thread(target=self._run, name="easydel-harbor-docker-prune", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        if not self._enabled:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._prune_fn(until=self._final_until, use_sudo_docker=self._use_sudo_docker)


def _archive_summary_file(summary_path: Path, backup_dir: str | None) -> None:
    """Optionally copy a local summary JSON to a local or GCS directory via ``ePath``."""
    if not backup_dir or not str(backup_dir).strip():
        return
    try:
        from eformer.paths import ePath

        dst = ePath(str(backup_dir).rstrip("/") + "/" + summary_path.name)
        dst.write_text(summary_path.read_text(encoding="utf-8"))
        logger.info("Archived Harbor summary to %s", dst)
    except Exception as exc:
        logger.warning("Failed to archive Harbor summary to %s: %s", backup_dir, exc)


def _emit_harbor_progress(
    benchmark: str,
    completed: int,
    expected_total: int,
    summary_snapshot: collections.abc.Mapping[str, tp.Any],
    *,
    progress_callback: HarborProgressCallback | None,
    tracker: EvalTracker | None,
) -> None:
    metrics = {
        "passed": float(summary_snapshot.get("passed", 0)),
        "failed": float(summary_snapshot.get("failed", 0)),
        "errors": float(summary_snapshot.get("errors", 0)),
        "pass_rate": float(summary_snapshot.get("pass_rate", 0.0)),
        "pass_pct": float(summary_snapshot.get("pass_pct", 0.0)),
    }
    if progress_callback is not None:
        try:
            progress_callback(benchmark, completed, expected_total, dict(metrics))
        except Exception as exc:
            logger.debug("Harbor progress callback failed for %s: %s", benchmark, exc)
    if tracker is not None:
        tracker.log_progress(benchmark, completed=completed, total=expected_total, metrics=metrics)


def run_harbor_benchmark(
    benchmark: str,
    *,
    config: HarborEvalConfig,
    progress_callback: HarborProgressCallback | None = None,
    tracker: EvalTracker | None = None,
) -> dict[str, tp.Any]:
    """Run a single Harbor agentic benchmark with live trial-progress polling.

    Args:
        benchmark: Registered Harbor benchmark ID or alias.
        config: :class:`HarborEvalConfig` controlling endpoint, agent, sharding,
            retries, Docker cleanup, and output directory.
        progress_callback: Optional callback invoked whenever completed trials
            advance: ``(benchmark, completed_trials, expected_trials, metrics)``.
        tracker: Optional :class:`EvalTracker` receiving live trial progress and
            final summary scores.

    Returns:
        Summary dictionary containing ``benchmark``, ``agent``, ``model``,
        ``total_trials``, ``passed``, ``failed``, ``errors``, ``pass_rate``,
        ``pass_pct``, ``avg_partial``, ``returncode``, ``elapsed_s``, ``job_dir``,
        and ``trials``.
    """
    canonical, dataset = resolve_harbor_dataset(benchmark)
    spec = get_benchmark_spec(canonical)

    output_dir = (
        Path(config.output_dir) if config.output_dir is not None else Path(tempfile.gettempdir()) / "easydel_harbor_eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    include_tasks: list[str] | None = (
        [str(t) for t in config.include_task_names] if config.include_task_names is not None else None
    )
    exclude_tasks: list[str] = [str(t) for t in (config.exclude_task_names or ())]

    # Sharded execution: deterministically slice dataset tasks across num_shards.
    if config.num_shards is not None and int(config.num_shards) > 1:
        if config.shard_index is None:
            raise ValueError("`shard_index` must be provided when `num_shards > 1`.")
        all_tasks = (
            include_tasks
            if include_tasks is not None
            else discover_harbor_tasks(dataset, harbor_python=config.harbor_python)
        )
        include_tasks = select_task_shard(
            all_tasks,
            int(config.shard_index),
            int(config.num_shards),
            exclude_tasks=exclude_tasks,
        )
        if not include_tasks:
            empty_summary = summarize_harbor_trials([], benchmark=canonical)
            empty_summary.update(
                {
                    "agent": config.agent,
                    "model": config.served_model,
                    "reasoning_effort": config.reasoning_effort,
                    "shard_index": config.shard_index,
                    "num_shards": config.num_shards,
                    "returncode": 0,
                    "elapsed_s": 0.0,
                    "job_dir": str(output_dir),
                }
            )
            return empty_summary

    shard_suffix = f"_s{config.shard_index}of{config.num_shards}" if config.num_shards and config.num_shards > 1 else ""
    job_name = config.job_name or f"{canonical}_{config.served_model.replace('/', '_')}{shard_suffix}_{int(time.time())}"

    cmd = build_harbor_command(
        benchmark=canonical,
        config=config,
        output_dir=output_dir,
        job_name=job_name,
        include_task_names=include_tasks,
        exclude_task_names=exclude_tasks if not (config.num_shards and config.num_shards > 1) else None,
    )

    if config.dry_run:
        return {
            "benchmark": canonical,
            "agent": config.agent,
            "model": config.served_model,
            "dry_run": True,
            "cmd": redact_harbor_command(cmd, config.api_key),
        }

    job_dir = output_dir / job_name
    expected_total = (
        len(include_tasks)
        if include_tasks is not None
        else (
            int(config.n_tasks) if config.n_tasks is not None and int(config.n_tasks) > 0 else int(spec.num_items or 0)
        )
    )
    if expected_total > 0 and int(config.n_attempts) > 1:
        expected_total *= int(config.n_attempts)

    logger.info(
        "[harbor:%s] Starting agent=%s model=%s concurrency=%d max_retries=%d",
        canonical,
        config.agent,
        config.served_model,
        config.concurrency,
        config.max_retries,
    )
    t0 = time.monotonic()
    poll_s = max(0.05, float(config.poll_interval_s))
    last_reported = (-1, -1, -1)

    with DockerPruneLoop(
        enabled=config.enable_docker_cleanup,
        interval_s=config.docker_prune_interval_s,
        until=config.docker_prune_until,
        use_sudo_docker=config.use_sudo_docker,
    ):
        proc = subprocess.Popen(cmd, env=dict(os.environ))
        while proc.poll() is None:
            time.sleep(poll_s)
            scan_root = job_dir if job_dir.exists() else output_dir
            live_trials = collect_harbor_trials(scan_root)
            snap = summarize_harbor_trials(live_trials, benchmark=canonical)
            state_key = (int(snap["total_trials"]), int(snap["passed"]), int(snap["errors"]))
            if state_key != last_reported and state_key[0] > 0:
                last_reported = state_key
                _emit_harbor_progress(
                    canonical,
                    state_key[0],
                    max(expected_total, state_key[0]),
                    snap,
                    progress_callback=progress_callback,
                    tracker=tracker,
                )
        returncode = int(proc.wait())

    elapsed_s = round(time.monotonic() - t0, 2)
    worker_label = f"s{config.shard_index}" if config.shard_index is not None else None
    final_trials = collect_harbor_trials(job_dir if job_dir.exists() else output_dir, worker_label=worker_label)
    summary = summarize_harbor_trials(final_trials, benchmark=canonical)
    summary.update(
        {
            "agent": config.agent,
            "model": config.served_model,
            "reasoning_effort": config.reasoning_effort,
            "returncode": returncode,
            "elapsed_s": elapsed_s,
            "job_dir": str(job_dir),
        }
    )
    if config.num_shards is not None and int(config.num_shards) > 1:
        summary["shard_index"] = config.shard_index
        summary["num_shards"] = config.num_shards

    summary_path = output_dir / f"{canonical}{shard_suffix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _archive_summary_file(summary_path, config.gcs_backup_dir)

    if (
        int(summary["total_trials"]) > 0
        and (
            int(summary["total_trials"]),
            int(summary["passed"]),
            int(summary["errors"]),
        )
        != last_reported
    ):
        _emit_harbor_progress(
            canonical,
            int(summary["total_trials"]),
            max(expected_total, int(summary["total_trials"])),
            summary,
            progress_callback=progress_callback,
            tracker=tracker,
        )

    if tracker is not None:
        tracker.log_benchmark_result(canonical, summary)

    logger.info(
        "[harbor:%s] Done: %d/%d passed (%.2f%%), errors=%d, elapsed=%.1fs, rc=%d",
        canonical,
        summary["passed"],
        summary["total_trials"],
        summary["pass_pct"],
        summary["errors"],
        elapsed_s,
        returncode,
    )
    return summary


def run_harbor_benchmarks(
    benchmarks: str | collections.abc.Sequence[str],
    *,
    config: HarborEvalConfig,
    progress_callback: HarborProgressCallback | None = None,
    tracker: EvalTracker | None = None,
) -> dict[str, tp.Any]:
    """Run one or more Harbor agentic benchmarks sequentially and return combined results.

    Args:
        benchmarks: Benchmark name or sequence of registered Harbor benchmark IDs.
        config: :class:`HarborEvalConfig` shared across the requested benchmarks.
        progress_callback: Optional live trial-progress callback.
        tracker: Optional :class:`EvalTracker` receiving live progress and final scores.

    Returns:
        Dictionary of the form ``{"results": {bench_id: summary, ...}, "summaries": [...], "config": {...}}``.
    """
    bench_list = [benchmarks] if isinstance(benchmarks, str) else list(benchmarks)
    results_map: dict[str, dict[str, tp.Any]] = {}
    summaries: list[dict[str, tp.Any]] = []
    for bench in bench_list:
        canonical, _ = resolve_harbor_dataset(bench)
        summary = run_harbor_benchmark(
            canonical,
            config=config,
            progress_callback=progress_callback,
            tracker=tracker,
        )
        results_map[canonical] = summary
        summaries.append(summary)

    return {
        "results": results_map,
        "summaries": summaries,
        "config": {
            "agent": config.agent,
            "served_model": config.served_model,
            "reasoning_effort": config.reasoning_effort,
            "concurrency": config.concurrency,
            "max_retries": config.max_retries,
            "claude_max_output_tokens": config.claude_max_output_tokens,
            "output_dir": str(config.output_dir) if config.output_dir is not None else None,
        },
    }


__all__ = (
    "SUPPORTED_HARBOR_AGENTS",
    "DockerPruneLoop",
    "HarborAgent",
    "HarborEvalConfig",
    "HarborProgressCallback",
    "build_harbor_command",
    "collect_harbor_trials",
    "discover_harbor_tasks",
    "find_harbor_binary",
    "find_harbor_python",
    "merge_shard_results",
    "plan_harbor_shards",
    "prune_docker_artifacts",
    "redact_harbor_command",
    "resolve_harbor_dataset",
    "resolve_harbor_endpoints",
    "run_harbor_benchmark",
    "run_harbor_benchmarks",
    "select_task_shard",
    "summarize_harbor_trials",
)
