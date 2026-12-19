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

"""Harbor agentic benchmark evaluator for EasyDeL (claude-code, mini-swe-agent, terminus-2)."""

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

from ._math_utils import emit_eval_progress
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
    """Configuration for executing Harbor agentic benchmarks."""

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
    """Normalize ``(anthropic_url, openai_url, host_ip)`` from either URL."""
    raw_anth = (anthropic_url or "").strip().rstrip("/")
    raw_oai = (openai_url or "").strip().rstrip("/")
    if not raw_anth and not raw_oai:
        raise ValueError("Provide either `openai_url` or `anthropic_url` for Harbor evaluation.")
    anth_src = raw_anth or raw_oai
    anth = anth_src[:-3] if anth_src.endswith("/v1") else anth_src
    oai = (raw_oai if raw_oai.endswith("/v1") else f"{raw_oai}/v1") if raw_oai else f"{anth}/v1"
    host_ip = urlparse(anth).hostname or urlparse(oai).hostname or "127.0.0.1"
    return anth, oai, host_ip


def find_harbor_binary(harbor_bin: str | None = None) -> str:
    """Locate the ``harbor`` executable."""
    if harbor_bin and str(harbor_bin).strip():
        return str(harbor_bin).strip()
    if which := shutil.which("harbor"):
        return which
    local_bin = Path.home() / ".local" / "bin" / "harbor"
    return str(local_bin) if local_bin.exists() else "harbor"


def find_harbor_python(harbor_python: str | None = None) -> str:
    """Locate Harbor's Python interpreter for dataset task discovery."""
    if harbor_python and str(harbor_python).strip():
        return str(harbor_python).strip()
    uv_tool_py = Path.home() / ".local" / "share" / "uv" / "tools" / "harbor" / "bin" / "python"
    return str(uv_tool_py) if uv_tool_py.exists() else "python3"


def resolve_harbor_dataset(benchmark: str) -> tuple[str, str]:
    """Return ``(canonical_benchmark_id, harbor_dataset_slug)`` for a Harbor benchmark."""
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
    """Deterministically round-robin shard sorted Harbor task names across workers."""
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
    code = (
        "import asyncio, json, sys\n"
        "from harbor.models.job.config import DatasetConfig\n"
        "async def go():\n"
        "    tcs = await DatasetConfig(name=sys.argv[1]).get_task_configs()\n"
        "    print(json.dumps(sorted(tc.get_task_id().get_name() for tc in tcs)))\n"
        "asyncio.run(go())"
    )
    out = subprocess.check_output([find_harbor_python(harbor_python), "-c", code, dataset_name], text=True)
    lines = [line.strip() for line in out.strip().splitlines() if line.strip()]
    return list(json.loads(lines[-1])) if lines else []


def _needs_sudo(use_sudo_docker: bool) -> bool:
    return bool(use_sudo_docker and hasattr(os, "geteuid") and os.geteuid() != 0)


def build_harbor_command(
    *,
    benchmark: str,
    config: HarborEvalConfig,
    output_dir: Path,
    job_name: str,
    include_task_names: collections.abc.Sequence[str] | None = None,
    exclude_task_names: collections.abc.Sequence[str] | None = None,
) -> list[str]:
    """Build the exact ``harbor run`` CLI invocation for a benchmark and agent."""
    _, dataset = resolve_harbor_dataset(benchmark)
    agent = str(config.agent).strip()
    if agent not in SUPPORTED_HARBOR_AGENTS:
        raise ValueError(f"Unsupported Harbor agent {agent!r}. Supported: {', '.join(SUPPORTED_HARBOR_AGENTS)}")

    anth_url, oai_url, host_ip = resolve_harbor_endpoints(
        openai_url=config.openai_url, anthropic_url=config.anthropic_url
    )
    key = config.api_key or _LOCAL_FALLBACK_API_KEY
    cmd: list[str] = [
        find_harbor_binary(config.harbor_bin),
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

    def _add_pairs(flag: str, pairs: collections.abc.Iterable[tuple[str, str]]) -> None:
        for k, v in pairs:
            cmd.extend([flag, f"{k}={v}"])

    if agent == "claude-code":
        cmd.extend(["--agent", "claude-code", "--model", f"anthropic/{config.served_model}"])
        ak = [("base_url", anth_url)]
        if config.reasoning_effort and str(config.reasoning_effort).strip():
            ak.append(("reasoning_effort", str(config.reasoning_effort).strip()))
        _add_pairs("--ak", ak)
        ae = [("ANTHROPIC_BASE_URL", anth_url), ("ANTHROPIC_API_KEY", key), ("ANTHROPIC_AUTH_TOKEN", key)]
        if config.claude_max_output_tokens is not None and int(config.claude_max_output_tokens) > 0:
            ae.append(("CLAUDE_CODE_MAX_OUTPUT_TOKENS", str(int(config.claude_max_output_tokens))))
        _add_pairs("--ae", ae)
    else:
        cmd.extend(["--agent", agent, "--model", f"openai/{config.served_model}"])
        if agent == "terminus-2":
            _add_pairs("--ak", [("api_base", oai_url)])
        _add_pairs("--ae", [("OPENAI_API_KEY", key), ("OPENAI_BASE_URL", oai_url), ("OPENAI_API_BASE", oai_url)])

    for flag, names in (("--include-task-name", include_task_names), ("--exclude-task-name", exclude_task_names)):
        for task_name in names or ():
            cmd.extend([flag, str(task_name)])

    return ["sudo", "-n", "-E", *cmd] if _needs_sudo(config.use_sudo_docker) else cmd


def redact_harbor_command(cmd: collections.abc.Sequence[str], api_key: str) -> list[str]:
    """Return a log-safe copy of *cmd* with any non-empty *api_key* masked."""
    return [arg.replace(api_key, "***") for arg in cmd] if api_key else list(cmd)


def _as_numeric_float(value: tp.Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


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
        raw_reward = (
            rewards.get("reward", next(iter(rewards.values())))
            if isinstance(rewards, dict) and rewards
            else (verifier.get("reward") if isinstance(verifier, dict) else None)
        )
        reward_val = _as_numeric_float(raw_reward)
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
    partials = [
        val
        for t in trial_list
        if isinstance(t.get("rewards"), dict) and (val := _as_numeric_float(t["rewards"].get("partial"))) is not None
    ]
    summary: dict[str, tp.Any] = {
        "total_trials": total,
        "passed": passed,
        "failed": total - passed - errors,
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
    """Deduplicate and merge trial lists from distributed Harbor shards."""
    by_task: dict[str, dict[str, tp.Any]] = {}
    for shard_trials in shard_trial_lists:
        for raw_trial in shard_trials:
            trial = dict(raw_trial)
            task_name = str(trial["task_name"])
            prev = by_task.get(task_name)
            if (
                prev is None
                or (not prev.get("passed") and trial.get("passed"))
                or (prev.get("has_error") and not trial.get("has_error") and not prev.get("passed"))
            ):
                by_task[task_name] = trial
    return summarize_harbor_trials([by_task[name] for name in sorted(by_task)], benchmark=benchmark)


def prune_docker_artifacts(*, until: str = "10m", use_sudo_docker: bool = False) -> None:
    """Safely prune unused Docker images and BuildKit cache older than *until*."""
    prefix = ["sudo", "-n"] if _needs_sudo(use_sudo_docker) else []
    for subcmd in ("image", "builder"):
        try:
            subprocess.run(
                [*prefix, "docker", subcmd, "prune", "-af", "--filter", f"until={until}"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
        except Exception:
            continue


class DockerPruneLoop:
    """Thread-safe periodic Docker image/BuildKit pruner with clean teardown."""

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
        self._interval_s, self._until, self._final_until = float(interval_s), str(until), str(final_until)
        self._use_sudo_docker, self._prune_fn = bool(use_sudo_docker), prune_fn
        self._stop, self._thread = threading.Event(), None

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
    metrics = {k: float(summary_snapshot.get(k, 0)) for k in ("passed", "failed", "errors", "pass_rate", "pass_pct")}
    emit_eval_progress(
        benchmark,
        completed,
        expected_total,
        metrics,
        progress_callback=progress_callback,
        tracker=tracker,
        logger=logger,
        label="Harbor progress",
    )


def _summary_meta(
    config: HarborEvalConfig, *, returncode: int, elapsed_s: float, job_dir: Path, sharded: bool
) -> dict[str, tp.Any]:
    meta: dict[str, tp.Any] = {
        "agent": config.agent,
        "model": config.served_model,
        "reasoning_effort": config.reasoning_effort,
        "returncode": returncode,
        "elapsed_s": elapsed_s,
        "job_dir": str(job_dir),
    }
    if sharded:
        meta.update(shard_index=config.shard_index, num_shards=config.num_shards)
    return meta


def run_harbor_benchmark(
    benchmark: str,
    *,
    config: HarborEvalConfig,
    progress_callback: HarborProgressCallback | None = None,
    tracker: EvalTracker | None = None,
) -> dict[str, tp.Any]:
    """Run a single Harbor agentic benchmark with live trial-progress polling."""
    canonical, dataset = resolve_harbor_dataset(benchmark)
    spec = get_benchmark_spec(canonical)
    output_dir = (
        Path(config.output_dir) if config.output_dir is not None else Path(tempfile.gettempdir()) / "easydel_harbor_eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    include_tasks = [str(t) for t in config.include_task_names] if config.include_task_names is not None else None
    exclude_tasks = [str(t) for t in (config.exclude_task_names or ())]
    sharded = config.num_shards is not None and int(config.num_shards) > 1

    if sharded:
        if config.shard_index is None:
            raise ValueError("`shard_index` must be provided when `num_shards > 1`.")
        all_tasks = (
            include_tasks
            if include_tasks is not None
            else discover_harbor_tasks(dataset, harbor_python=config.harbor_python)
        )
        include_tasks = select_task_shard(
            all_tasks, int(config.shard_index), int(config.num_shards), exclude_tasks=exclude_tasks
        )
        if not include_tasks:
            return {
                **summarize_harbor_trials([], benchmark=canonical),
                **_summary_meta(config, returncode=0, elapsed_s=0.0, job_dir=output_dir, sharded=True),
            }

    shard_suffix = f"_s{config.shard_index}of{config.num_shards}" if sharded else ""
    job_name = config.job_name or f"{canonical}_{config.served_model.replace('/', '_')}{shard_suffix}_{int(time.time())}"
    cmd = build_harbor_command(
        benchmark=canonical,
        config=config,
        output_dir=output_dir,
        job_name=job_name,
        include_task_names=include_tasks,
        exclude_task_names=None if sharded else exclude_tasks,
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

    def _emit_if_changed(snap: dict[str, tp.Any], last: tuple[int, int, int]) -> tuple[int, int, int]:
        key = (int(snap["total_trials"]), int(snap["passed"]), int(snap["errors"]))
        if key[0] > 0 and key != last:
            _emit_harbor_progress(
                canonical,
                key[0],
                max(expected_total, key[0]),
                snap,
                progress_callback=progress_callback,
                tracker=tracker,
            )
            return key
        return last

    logger.info(
        "[harbor:%s] Starting agent=%s model=%s concurrency=%d max_retries=%d",
        canonical,
        config.agent,
        config.served_model,
        config.concurrency,
        config.max_retries,
    )
    t0, poll_s, last_reported = time.monotonic(), max(0.05, float(config.poll_interval_s)), (-1, -1, -1)

    with DockerPruneLoop(
        enabled=config.enable_docker_cleanup,
        interval_s=config.docker_prune_interval_s,
        until=config.docker_prune_until,
        use_sudo_docker=config.use_sudo_docker,
    ):
        proc = subprocess.Popen(cmd, env=dict(os.environ))
        while proc.poll() is None:
            time.sleep(poll_s)
            snap = summarize_harbor_trials(
                collect_harbor_trials(job_dir if job_dir.exists() else output_dir), benchmark=canonical
            )
            last_reported = _emit_if_changed(snap, last_reported)
        returncode = int(proc.wait())

    elapsed_s = round(time.monotonic() - t0, 2)
    worker_label = f"s{config.shard_index}" if config.shard_index is not None else None
    trials_dir = job_dir if job_dir.exists() else output_dir
    summary = {
        **summarize_harbor_trials(collect_harbor_trials(trials_dir, worker_label=worker_label), benchmark=canonical),
        **_summary_meta(config, returncode=returncode, elapsed_s=elapsed_s, job_dir=job_dir, sharded=sharded),
    }

    summary_path = output_dir / f"{canonical}{shard_suffix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _archive_summary_file(summary_path, config.gcs_backup_dir)
    _emit_if_changed(summary, last_reported)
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
    """Run one or more Harbor agentic benchmarks sequentially and return combined results."""
    bench_list = [benchmarks] if isinstance(benchmarks, str) else list(benchmarks)
    results_map: dict[str, dict[str, tp.Any]] = {}
    summaries: list[dict[str, tp.Any]] = []
    for bench in bench_list:
        canonical, _ = resolve_harbor_dataset(bench)
        summary = run_harbor_benchmark(canonical, config=config, progress_callback=progress_callback, tracker=tracker)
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
