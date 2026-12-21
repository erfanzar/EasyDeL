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
"""Unified telemetry, logging, profiler, progress-bar, README, and OOM-hint services."""

from __future__ import annotations

import collections.abc
import json
import os
import re
import traceback
import types
import typing as tp
import warnings
import weakref

import jax
import jax.numpy as jnp
import numpy as np
from eformer.loggings import get_logger
from eformer.paths import ePath, ePathLike
from tqdm.autonotebook import tqdm

from easydel import __version__
from easydel.infra.factory import TaskType
from easydel.utils import readme_generator

from ..eyvan_tracker import EyvanTracker, histogram_tuple_to_samples, trainer_logging_config
from ..metrics import (
    BaseProgressBar,
    JSONProgressBar,
    MetricsHistogram,
    NullProgressBar,
    RichProgressBar,
    TqdmProgressBar,
    compute_weight_stats,
    run_watchers,
)
from . import bt_attr

_FALLBACK_LOGGER = get_logger("easydel.trainers.base_trainer")


def _log():
    return bt_attr("logger", _FALLBACK_LOGGER)


def _epath():
    return bt_attr("ePath", ePath)


# ---------------------------------------------------------------------------
# Shared TrainingArguments telemetry backend (TensorBoard / W&B / Eyvan / Watchers)
# ---------------------------------------------------------------------------


def get_safe_arr(xs):
    """Convert size-1 NumPy/JAX arrays to Python scalars for safe logging."""
    if isinstance(xs, np.ndarray | np.generic | jax.Array) and xs.size == 1:
        return xs.item()
    return xs


def close_summary_writer(writer: tp.Any) -> None:
    """Flush and close a TensorBoard SummaryWriter safely."""
    if writer is None:
        return
    for method in ("flush", "close"):
        try:
            fn = getattr(writer, method, None)
            if callable(fn):
                fn()
        except Exception:
            pass


def get_or_create_tensorboard(args: tp.Any):
    """Lazily initialize and cache the SpectraX TensorBoard SummaryWriter on ``args``."""
    if not args.can_log_metrics:
        return None
    writer = args.__dict__.get("_tensorboard_writer")
    if writer is not None:
        return writer
    from easydel.utils.helpers import SummaryWriter

    path = args._get_save_directory(create=True)
    if path is None:
        return None
    writer = SummaryWriter(log_dir=str(path))
    args.__dict__["_tensorboard_writer"] = writer
    weakref.finalize(args, close_summary_writer, writer)
    return writer


def wandb_token(value: tp.Any, fallback: str = "na") -> str:
    """Normalize arbitrary config values into safe W&B name tokens."""
    if value is None:
        return fallback
    if hasattr(value, "value"):
        value = value.value
    token = str(value).strip().lower().replace("/", "-").replace(" ", "")
    token = re.sub(r"[^a-z0-9._-]", "-", token)
    token = re.sub(r"-{2,}", "-", token).strip("-")
    return token or fallback


def wandb_float_token(value: float | int | None, fallback: str = "none") -> str:
    """Format a numeric value as a compact string token for W&B run names."""
    return fallback if value is None else f"{float(value):g}".replace("+", "")


def build_wandb_run_name(args: tp.Any, model_name: str, size_in_billion: float | None = None) -> str:
    """Build a structured default W&B run name."""
    batch = int(args.total_batch_size)
    lr = args._wandb_float_token(args.learning_rate, fallback="none")
    optimizer = args._wandb_token(args.optimizer, fallback="NA")
    if size_in_billion is not None:
        size = args._wandb_float_token(size_in_billion)
        return f"{model_name}-{size}b-b{batch}-lr{lr}-tx-{optimizer}"
    return f"{model_name}-b{batch}-lr{lr}-tx-{optimizer}"


def init_wandb_run(args: tp.Any, wandb_mod: tp.Any):
    """Initialize a Weights & Biases run from ``TrainingArguments``."""
    if not args.can_log_metrics or not args.use_wandb:
        return None
    if wandb_mod is None:
        warnings.warn("you have used `use_wandb=True` but you haven't install wandb.", stacklevel=2)
        return None
    prefix = (args.trainer_prefix or "").strip()
    project_suffix = f"-{prefix}" if prefix else ""
    resolved_model_name = args.model_name if isinstance(args.model_name, str) and args.model_name else "model"
    safe_model_name = resolved_model_name.lower().replace("/", "-")
    wandb_name = (
        args.build_wandb_run_name(safe_model_name) if args.wandb_name is None else f"{args.wandb_name}-{safe_model_name}"
    )
    return wandb_mod.init(
        project=getattr(args, "wandb_project", None) or f"EasyDeL{project_suffix}",
        group=getattr(args, "wandb_run_group", None),
        config=trainer_logging_config(args.to_dict()),
        save_code=True,
        name=wandb_name,
        tags=["EasyDeL", "Jax", "Train", "LLM", "VLM"],
        entity=args.wandb_entity,
    )


def create_wandb_histogram(value: tp.Any, wandb_mod: tp.Any):
    """Convert a NumPy/JAX array to ``wandb.Histogram``, casting bfloat16 to float32."""
    try:
        if isinstance(value, jax.Array | np.ndarray | np.generic):
            arr = np.array(jax.device_get(value))
            if arr.dtype == jnp.bfloat16:
                arr = arr.astype(np.float32)
            return wandb_mod.Histogram(arr)
        return value
    except Exception as e:
        warnings.warn(f"Failed to create wandb histogram: {e}", stacklevel=2)
        return None


def log_to_wandb(
    args: tp.Any,
    metrics: dict[str, tp.Any],
    step: int,
    log_as: tp.Literal["summary", "config"] | None,
    wandb_mod: tp.Any,
) -> None:
    """Log scalar, array, or histogram metrics to W&B."""
    if not (args.use_wandb and wandb_mod is not None):
        return
    if log_as == "summary":
        wandb_mod.summary.update(metrics)
        return
    if log_as == "config":
        wandb_mod.config.update(metrics)
        return

    wandb_metrics: dict[str, tp.Any] = {}
    for key, value in metrics.items():
        try:
            if isinstance(value, tuple) and len(value) == 2:
                bin_counts, bin_edges = value
                if isinstance(bin_counts, list | np.ndarray | jax.Array) and isinstance(
                    bin_edges, list | np.ndarray | jax.Array
                ):
                    counts_np = np.asarray(
                        jax.device_get(bin_counts) if isinstance(bin_counts, jax.Array) else bin_counts
                    ).reshape(-1)
                    edges_np = np.asarray(
                        jax.device_get(bin_edges) if isinstance(bin_edges, jax.Array) else bin_edges
                    ).reshape(-1)
                    if edges_np.dtype == jnp.bfloat16:
                        edges_np = edges_np.astype(np.float32)
                    wandb_metrics[key] = wandb_mod.Histogram(np_histogram=(counts_np, edges_np))
                    continue
            wandb_metrics[key] = (
                args._create_wandb_histogram(value)
                if isinstance(value, float | int | list | tuple | np.ndarray | np.generic | jax.Array)
                else value
            )
        except Exception as e:
            warnings.warn(f"Failed to log metric {key} to wandb: {e}", stacklevel=3)

    wandb_metrics = {k: v for k, v in wandb_metrics.items() if v is not None}
    try:
        wandb_mod.log(wandb_metrics, step=step)
    except Exception as e:
        warnings.warn(f"Failed to log metrics to wandb: {e}", stacklevel=3)


def log_to_tensorboard(args: tp.Any, metrics: dict[str, tp.Any], step: int) -> None:
    """Log scalar and histogram metrics to TensorBoard."""
    summary_writer = args.get_tensorboard()
    if summary_writer is None:
        return
    try:
        for key, value in metrics.items():
            try:
                if isinstance(value, float | int | np.floating | np.integer):
                    summary_writer.add_scalar(key, float(value) if isinstance(value, np.floating) else value, step)
                elif isinstance(value, tuple) and len(value) == 2:
                    bin_counts, bin_edges = value
                    if isinstance(bin_counts, list | np.ndarray | jax.Array) and isinstance(
                        bin_edges, list | np.ndarray | jax.Array
                    ):
                        samples = histogram_tuple_to_samples(bin_counts, bin_edges)
                        if samples.size > 0:
                            summary_writer.add_histogram(key, samples, step)
                elif isinstance(value, list | np.ndarray | jax.Array):
                    arr = np.asarray(jax.device_get(value) if isinstance(value, jax.Array) else value)
                    if arr.dtype == jnp.bfloat16:
                        arr = arr.astype(np.float32)
                    summary_writer.add_histogram(key, arr, step)
            except Exception as e:
                warnings.warn(f"Failed to log metric {key} to TensorBoard: {e}", stacklevel=2)
    finally:
        summary_writer.flush()


def _host_materialize_collective(tree: tp.Any) -> tp.Any:
    """Materialize a pytree of possibly MPMD stage-local JAX arrays to host NumPy arrays in lockstep.

    Must be called by every JAX process in the same order when ``jax.process_count() > 1``.
    Uses global ``sharding.device_set`` ownership (identical on every host) so stage-local
    MPMD arrays owned by a subset of hosts are broadcast cleanly without deadlocking or
    calling ``jax.device_get`` asymmetrically on non-addressable leaves.
    """
    proc_count = int(jax.process_count())
    my_proc = int(jax.process_index())

    def _fetch_leaf(leaf: tp.Any) -> tp.Any:
        if not isinstance(leaf, jax.Array):
            return leaf
        if proc_count <= 1:
            return jax.device_get(leaf)
        sharding = getattr(leaf, "sharding", None)
        if sharding is None:
            return jax.device_get(leaf)
        owner_procs = sorted({int(d.process_index) for d in sharding.device_set})
        if not owner_procs:
            return jax.device_get(leaf)
        is_replicated = bool(getattr(leaf, "is_fully_replicated", False))
        if len(owner_procs) == proc_count and is_replicated:
            shards = getattr(leaf, "addressable_shards", None) or ()
            if shards:
                return np.asarray(shards[0].data)
            return jax.device_get(leaf)
        from jax.experimental import multihost_utils

        if len(owner_procs) < proc_count:
            if len(owner_procs) == 1 or is_replicated:
                src_proc = owner_procs[0]
                is_source = my_proc == src_proc
                if is_source:
                    shards = getattr(leaf, "addressable_shards", None) or ()
                    if is_replicated and shards:
                        local_np = np.asarray(shards[0].data)
                    else:
                        local_np = np.asarray(jax.device_get(leaf))
                else:
                    local_np = np.zeros(leaf.shape, dtype=leaf.dtype)
                return np.asarray(multihost_utils.broadcast_one_to_all(local_np, is_source=is_source))
            # Stage-local array sharded across a strict subset of hosts (1 < len(owner_procs) < proc_count):
            # assemble in lockstep across all processes without ever calling jax.device_get on a non-addressable leaf.
            assembled = np.zeros(leaf.shape, dtype=leaf.dtype)
            for owner_p in owner_procs:
                is_owner = my_proc == owner_p
                chunk = np.zeros(leaf.shape, dtype=leaf.dtype)
                mask = np.zeros(leaf.shape, dtype=np.bool_)
                if is_owner:
                    seen_indices: set[tp.Any] = set()
                    for shard in getattr(leaf, "addressable_shards", None) or ():
                        idx = getattr(shard, "index", None)
                        if idx is None or idx in seen_indices:
                            continue
                        seen_indices.add(idx)
                        chunk[idx] = np.asarray(shard.data)
                        mask[idx] = True
                b_chunk = np.asarray(multihost_utils.broadcast_one_to_all(chunk, is_source=is_owner))
                b_mask = np.asarray(multihost_utils.broadcast_one_to_all(mask, is_source=is_owner), dtype=np.bool_)
                assembled = np.where(b_mask, b_chunk, assembled)
            return assembled
        return np.asarray(multihost_utils.process_allgather(leaf, tiled=True))

    return jax.tree_util.tree_map(_fetch_leaf, tree)


def log_weight_distribution(args: tp.Any, state: tp.Any, step: int) -> None:
    """Compute and log weight histograms and summary statistics when ``step`` matches interval."""
    if args.weight_distribution_log_steps <= 0 or (step % args.weight_distribution_log_steps) != 0:
        return
    try:
        stats = _host_materialize_collective(compute_weight_stats(state.graphstate, args.weight_distribution_pattern))
        metrics: dict[str, tp.Any] = {}
        for key, histogram in stats.items():
            try:
                if isinstance(histogram, MetricsHistogram):
                    path = key.replace("/", ".")
                    metrics[f"weights-histogram/{path}"] = (
                        histogram.bin_counts.tolist(),
                        histogram.bin_edges.tolist(),
                    )
                    base_path = key.removesuffix("/histogram").replace("/", ".")
                    for stat_name in ("mean", "std", "min", "max"):
                        metrics[f"weights-information/{base_path}/{stat_name}"] = float(
                            np.asarray(getattr(histogram, stat_name)).reshape(()).item()
                        )
                else:
                    metrics[f"weights-information/{key.replace('/', '.')}"] = histogram
            except Exception:
                traceback.print_exc()
                raise
        args.log_metrics(metrics, step)
    except Exception as e:
        _log().warning(f"Failed to log weight distribution {e}...")


def log_watchers(args: tp.Any, state: tp.Any, step: int) -> None:
    """Evaluate registered ``LogWatcher`` instances and forward metrics."""
    if not args.watchers:
        return
    try:
        metrics = run_watchers(args.watchers, state.graphstate, step)
        if metrics:
            args.log_metrics(_host_materialize_collective(metrics), step)
    except Exception as e:
        _log().warning(f"Failed to log watchers: {e}...")


# ---------------------------------------------------------------------------
# OOM detection & table-driven memory optimization hints
# ---------------------------------------------------------------------------

_OOM_MARKERS = (
    "resource_exhausted",
    "compiletimehbmoom",
    "compile time hbm oom",
    "memory space hbm",
    "exceeded hbm capacity",
    "ran out of memory",
    "out of memory",
    "cuda out of memory",
    "cudnn_status_alloc_failed",
)

# (attr_name, lowered_suffix, disabled_hint_or_None)
_CHUNK_HINT_SPECS = (
    (
        "logprob_vocab_chunk_size",
        "or `512` to reduce peak memory during vocab-side log-prob and entropy computation.",
        "enable it with a value like `1024` or `2048` to chunk vocab-side log-prob and entropy computation.",
    ),
    (
        "lmhead_chunksize",
        "or `512` to chunk the LM-head projection over the sequence dimension.",
        "enable it with a value like `2048` or `4096` to chunk the LM-head projection over the sequence dimension.",
    ),
    (
        "logits_chunk_size",
        "or `2048` to compute distillation KL loss over smaller token chunks.",
        "enable it with a value like `2048` or `4096` to avoid materializing full `[batch, seq, vocab]` distillation logits.",
    ),
    (
        "ref_logps_chunk_size",
        "to chunk the reference-model log-prob pass over smaller batches.",
        "enable it with a value like `2` or `4` to chunk reference-model log-prob computation.",
    ),
    (
        "completion_chunk_size",
        "to process completion-loss batches in smaller chunks.",
        "enable it with a value like `2` or `4` to chunk completion-loss computation.",
    ),
    (
        "max_loss_completion_tokens",
        "to cap the completion tokens that participate in the loss.",
        "set it to a cap like `2048` or `4096` to truncate the loss-bearing completion window.",
    ),
)


def is_memory_oom_exception(exc: BaseException) -> bool:
    """Return True if ``exc`` matches a known JAX/XLA/CUDA/cuDNN OOM marker."""
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in message for marker in _OOM_MARKERS)


def memory_optimization_trainer_name(trainer: tp.Any) -> str:
    prefix = trainer.arguments.trainer_prefix
    return prefix.strip() if isinstance(prefix, str) and prefix.strip() else type(trainer).__name__


def memory_optimization_hints(trainer: tp.Any) -> list[str]:
    """Build actionable memory-tuning hints from ``trainer.arguments``."""
    args = trainer.arguments
    if args is None:
        return []
    hints: list[str] = []

    def _add(text: str) -> None:
        if text not in hints:
            hints.append(text)

    def _int_attr(name: str) -> int | None:
        val = getattr(args, name, None)
        return None if val is None else int(val)

    for attr, lowered_msg, disabled_msg in _CHUNK_HINT_SPECS:
        if not hasattr(args, attr):
            continue
        raw = getattr(args, attr, None)
        val = None if raw is None else int(raw)
        # Preserve original lmhead_chunksize behavior (checks raw is not None) vs > 0 for the others.
        active = (val is not None) if attr == "lmhead_chunksize" else (val is not None and val > 0)
        if active:
            lowered = max(val // 2, 1)  # type: ignore[operator]
            current_display = raw if attr == "lmhead_chunksize" else val
            _add(f"`{attr}` (current: {current_display}): lower it to `{lowered}` {lowered_msg}")
        else:
            _add(f"`{attr}` (current: disabled): {disabled_msg}")

    if (total_bs := _int_attr("total_batch_size")) is not None:
        _add(
            f"`total_batch_size` (current: {total_bs}): lower it to `{max(total_bs // 2, 1)}` "
            "to shrink per-step activation and temporary-buffer memory."
        )
    if (gacc := _int_attr("gradient_accumulation_steps")) is not None:
        _add(
            f"`gradient_accumulation_steps` (current: {gacc}): raise it to `{max(gacc + 1, 2)}` or higher "
            "after lowering `total_batch_size` if you need to preserve the effective batch size."
        )

    prompt_len = _int_attr("max_prompt_length")
    comp_len = _int_attr("max_completion_length")
    if prompt_len is not None:
        _add(
            f"`max_prompt_length` (current: {prompt_len}): lower it to `{max(prompt_len // 2, 1)}` "
            "to reduce prompt-side attention and activation memory."
        )
    if comp_len is not None:
        _add(
            f"`max_completion_length` (current: {comp_len}): lower it to `{max(comp_len // 2, 1)}` "
            "to reduce completion-side attention, logits, and loss memory."
        )
    if prompt_len is None and comp_len is None and (max_len := _int_attr("max_length")) is not None:
        _add(
            f"`max_length` (current: {max_len}): lower it to `{max(max_len // 2, 1)}` "
            "to cut sequence length and attention memory."
        )
    if (max_new := _int_attr("max_new_tokens")) is not None:
        _add(
            f"`max_new_tokens` (current: {max_new}): lower it to `{max(max_new // 2, 1)}` to shorten generated sequences."
        )

    for attr in ("num_return_sequences", "num_generations_per_prompt"):
        val = _int_attr(attr)
        if val is not None and val > 1:
            _add(
                f"`{attr}` (current: {val}): lower it to `{max(val // 2, 1)}` or `1` to generate fewer completions per prompt."
            )
    return hints


def format_memory_optimization_hints(trainer: tp.Any) -> str | None:
    hints = trainer._memory_optimization_hints()
    if not hints:
        return None
    header = f"Memory optimization techniques available for trainer `{trainer._memory_optimization_trainer_name()}`:"
    return "\n".join([header, *(f"- {h}" for h in hints)])


def augment_memory_oom_exception(trainer: tp.Any, exc: BaseException) -> RuntimeError:
    hint_text = trainer._format_memory_optimization_hints()
    parts = [str(exc)]
    if hint_text is not None:
        parts.extend(["", hint_text])
    return jax.errors.JaxRuntimeError("\n".join(parts))


# ---------------------------------------------------------------------------
# Eyvan tracker + W&B incremental tables
# ---------------------------------------------------------------------------


def get_eyvan_tracker(trainer: tp.Any) -> EyvanTracker:
    args = getattr(trainer, "arguments", None)
    cached = trainer.__dict__.get("_eyvan_tracker")
    if isinstance(cached, EyvanTracker) and cached.arguments is args:
        return cached
    tracker = EyvanTracker(args)
    trainer.__dict__["_eyvan_tracker"] = tracker
    return tracker


def bind_eyvan_context(trainer: tp.Any) -> None:
    args = getattr(trainer, "arguments", None)
    if args is None:
        return
    model = getattr(trainer, "_model", None)
    if model is None:
        cfg = getattr(trainer, "config", None)
        if cfg is not None:
            model = types.SimpleNamespace(config=cfg)
        else:
            model_state = getattr(trainer, "model_state", None)
            if model_state is not None:
                model = getattr(model_state, "model", None)
    try:
        trainer.tracker.bind_context(trainer=trainer, model=model, env_name=getattr(trainer, "_eyvan_env_name", None))
    except Exception:
        pass


def ensure_eyvan_run(trainer: tp.Any):
    args = getattr(trainer, "arguments", None)
    if args is None or not getattr(args, "can_log_metrics", False):
        return None
    existing = trainer._has_active_eyvan_run()
    if existing is not None:
        return existing
    if getattr(args, "eyvan_tracking_enabled", False):
        trainer._bind_eyvan_context()
        get_run = getattr(args, "get_eyvan_track", None)
        run = get_run() if callable(get_run) else trainer.tracker.ensure_run()
        if run is not None and not getattr(run, "finished", False):
            trainer.eyvan_run = run
            return run
    return None


def wandb_stringify_generation_value(value: tp.Any) -> str | None:
    if value is None or isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        return str(value)


def get_or_rotate_wandb_table(
    trainer: tp.Any,
    attr_name: str,
    *,
    columns: list[str],
    incoming_rows: int = 0,
    max_rows: int | None = None,
    max_increments: int | None = None,
) -> tp.Any:
    wandb_mod = bt_attr("wandb")
    row_limit = trainer._WANDB_TABLE_MAX_ROWS if max_rows is None else max(int(max_rows), 1)
    inc_limit = trainer._WANDB_TABLE_MAX_INCREMENTS if max_increments is None else max(int(max_increments), 1)
    table = getattr(trainer, attr_name, None)
    inc_attr, row_attr = f"_{attr_name}_increments", f"_{attr_name}_rows"
    increments = int(getattr(trainer, inc_attr, 0))
    tracked_rows = int(getattr(trainer, row_attr, 0))
    existing_data = getattr(table, "data", None)
    current_rows = len(existing_data) if isinstance(existing_data, collections.abc.Sized) else tracked_rows
    incoming = max(int(incoming_rows), 0)
    if table is None or increments >= inc_limit or (current_rows > 0 and current_rows + incoming > row_limit):
        table = wandb_mod.Table(columns=columns, log_mode="INCREMENTAL")
        setattr(trainer, attr_name, table)
        increments = 0
        current_rows = 0
    setattr(trainer, inc_attr, increments + 1)
    setattr(trainer, row_attr, current_rows + incoming)
    return table


def _emit_table_snapshot(
    trainer: tp.Any,
    *,
    table_attr: str,
    log_key: str,
    columns: list[str],
    rows: list[tuple[tp.Any, ...]],
    step: int,
    log_wandb: bool,
    eyvan_run: tp.Any,
) -> None:
    if log_wandb:
        wandb_mod = bt_attr("wandb")
        table = trainer._get_or_rotate_wandb_table(table_attr, columns=columns, incoming_rows=len(rows))
        for row in rows:
            table.add_data(*row)
        wandb_mod.log({log_key: table}, step=step)
    if eyvan_run is not None and rows:
        trainer._log_table_to_eyvan(log_key, columns, rows, step=step)


def log_preview_results(
    trainer: tp.Any,
    *,
    step: int,
    records: list[dict[str, tp.Any]],
    no_reasoning_message: str = "No reasoning content ...",
    no_tools_message: str = "No tools were called ...",
) -> None:
    args = getattr(trainer, "arguments", None)
    if args is None or not records or not getattr(args, "can_log_metrics", False):
        return
    wandb_mod = bt_attr("wandb")
    log_wandb = (
        wandb_mod is not None and getattr(args, "use_wandb", False) and getattr(args, "generation_log_to_wandb", True)
    )
    eyvan_run = trainer._get_active_eyvan_run()
    if not log_wandb and eyvan_run is None:
        return
    rows: list[tuple[tp.Any, ...]] = []
    for record in records:
        prompt_repr = record["prompt"] if record["prompt"] is not None else "<prompt tokens>"
        reasoning, tool_calls = record.get("reasoning", []), record.get("tool_calls", [])
        for idx, completion in enumerate(record["completions"]):
            rows.append(
                (
                    step,
                    prompt_repr,
                    idx,
                    completion,
                    reasoning[idx] if idx < len(reasoning) else no_reasoning_message,
                    tool_calls[idx] if idx < len(tool_calls) else no_tools_message,
                )
            )
    if rows:
        _emit_table_snapshot(
            trainer,
            table_attr="preview_log_table",
            log_key="preview_generations",
            columns=["step", "prompt", "completion_id", "completion", "reasoning", "tool_calls"],
            rows=rows,
            step=step,
            log_wandb=log_wandb,
            eyvan_run=eyvan_run,
        )


def log_benchmark_results_to_wandb(
    trainer: tp.Any,
    *,
    step: int,
    benchmark_results: dict[str, dict[str, tp.Any]],
) -> None:
    args = trainer.arguments
    if args is None or not args.can_log_metrics:
        return
    wandb_mod = bt_attr("wandb")
    log_wandb = wandb_mod is not None and getattr(args, "use_wandb", False)
    eyvan_run = trainer._get_active_eyvan_run()
    if not log_wandb and eyvan_run is None:
        return
    rows: list[tuple[tp.Any, ...]] = []
    for benchmark_name, result in benchmark_results.items():
        result_metrics = result.get("results", {})
        if not isinstance(result_metrics, collections.abc.Mapping):
            continue
        for task_name, metrics in result_metrics.items():
            if not isinstance(metrics, collections.abc.Mapping):
                continue
            for metric_name, value in metrics.items():
                if isinstance(value, bool | int | float):
                    rows.append((step, benchmark_name, str(task_name), str(metric_name), float(value)))
    if rows:
        _emit_table_snapshot(
            trainer,
            table_attr="benchmark_log_table",
            log_key="benchmark_results",
            columns=["step", "benchmark", "task", "metric", "value"],
            rows=rows,
            step=step,
            log_wandb=log_wandb,
            eyvan_run=eyvan_run,
        )


def log_training_generations_to_wandb(
    trainer: tp.Any,
    *,
    state: tp.Any,
    prompts: tp.Any,
    completions: list[str] | tuple[str, ...] | None = None,
    prompt_mask: jax.Array | np.ndarray | None = None,
    completion_ids: jax.Array | np.ndarray | None = None,
    completion_mask: jax.Array | np.ndarray | None = None,
    completion_lengths: jax.Array | np.ndarray | None = None,
    generation_time: float | None = None,
    reasoning: list[tp.Any] | tuple[tp.Any, ...] | None = None,
    tool_calls: list[tp.Any] | tuple[tp.Any, ...] | None = None,
    source: str = "policy",
) -> None:
    args = trainer.arguments
    if args is None or not getattr(args, "can_log_metrics", False):
        return
    wandb_mod = bt_attr("wandb")
    log_wandb = (
        wandb_mod is not None
        and getattr(args, "use_wandb", False)
        and getattr(args, "log_training_generations_to_wandb", True)
    )
    eyvan_run = trainer._get_active_eyvan_run()
    if not log_wandb and eyvan_run is None:
        return

    def _to_host(val, dtype=None):
        if isinstance(val, jax.Array) and not getattr(val, "is_fully_addressable", True):
            shards = getattr(val, "addressable_shards", None) or ()
            if not shards:
                arr = np.zeros((0, *val.shape[1:]), dtype=val.dtype) if val.ndim > 0 else np.zeros((), dtype=val.dtype)
            elif bool(getattr(val, "is_fully_replicated", False)) or val.ndim == 0:
                arr = np.asarray(shards[0].data)
            else:
                unique_shards = []
                seen_indices: set[tp.Any] = set()
                for shard in shards:
                    idx = getattr(shard, "index", None)
                    if idx is not None:
                        if idx in seen_indices:
                            continue
                        seen_indices.add(idx)
                    unique_shards.append((idx, np.asarray(shard.data)))
                if len(unique_shards) == 1:
                    arr = unique_shards[0][1]
                elif all(idx is not None and len(idx) == val.ndim for idx, _ in unique_shards):
                    # Stitch unique addressable shards preserving exact row/column placement (handles DP + SP + TP).
                    row_slices = sorted(
                        {(idx[0].start or 0, idx[0].stop or val.shape[0]) for idx, _ in unique_shards}
                    )
                    row_offsets: dict[int, int] = {}
                    total_rows = 0
                    for start, stop in row_slices:
                        row_offsets[start] = total_rows
                        total_rows += stop - start
                    arr = np.zeros((total_rows, *val.shape[1:]), dtype=val.dtype)
                    for idx, data in unique_shards:
                        r0 = row_offsets[idx[0].start or 0]
                        r1 = r0 + data.shape[0]
                        arr[(slice(r0, r1), *idx[1:])] = data
                else:
                    arr = np.concatenate([data for _, data in unique_shards], axis=0)
        else:
            arr = np.asarray(jax.device_get(val) if isinstance(val, jax.Array) else val)
        return arr.astype(dtype) if dtype is not None else arr

    def _decode_ids(ids_arr, mask_arr):
        return trainer._decode_prompt_batch(
            trainer.processing_class,
            _to_host(ids_arr),
            skip_special_tokens=True,
            pad_token_id=trainer._pad_token_id,
            pop_pad_tokens=True,
            attention_mask=None if mask_arr is None else _to_host(mask_arr, np.int32),
        )

    if hasattr(prompts, "shape"):
        prompt_rows = _decode_ids(prompts, prompt_mask)
    elif isinstance(prompts, str):
        prompt_rows = [prompts]
    else:
        prompt_rows = [trainer._wandb_stringify_generation_value(p) or "<prompt>" for p in prompts]

    if completions is None:
        if completion_ids is None:
            return
        completion_rows = _decode_ids(completion_ids, completion_mask)
    elif isinstance(completions, str):
        completion_rows = [completions]
    else:
        completion_rows = [trainer._wandb_stringify_generation_value(c) or "<completion>" for c in completions]
    if not completion_rows and completion_ids is not None:
        completion_rows = _decode_ids(completion_ids, completion_mask)

    if completion_lengths is None and completion_mask is not None:
        length_rows = np.sum(_to_host(completion_mask, np.float32), axis=-1).reshape(-1)
    else:
        length_rows = None if completion_lengths is None else _to_host(completion_lengths).reshape(-1)

    raw_step = getattr(state, "step", 0)
    cur_step = int(_to_host(raw_step).reshape(()).item())
    reasoning_list = list(reasoning or [])
    tool_calls_list = list(tool_calls or [])
    table_rows = [
        (
            cur_step,
            source,
            idx,
            prompt,
            completion,
            None if length_rows is None or idx >= len(length_rows) else float(length_rows[idx]),
            generation_time,
            trainer._wandb_stringify_generation_value(reasoning_list[idx] if idx < len(reasoning_list) else None),
            trainer._wandb_stringify_generation_value(tool_calls_list[idx] if idx < len(tool_calls_list) else None),
        )
        for idx, (prompt, completion) in enumerate(zip(prompt_rows, completion_rows, strict=False))
    ]
    _emit_table_snapshot(
        trainer,
        table_attr="training_generation_log_table",
        log_key="training_generations",
        columns=[
            "step",
            "source",
            "sample_idx",
            "prompt",
            "completion",
            "completion_length",
            "generation_time",
            "reasoning",
            "tool_calls",
        ],
        rows=table_rows,
        step=cur_step,
        log_wandb=log_wandb,
        eyvan_run=eyvan_run,
    )


# ---------------------------------------------------------------------------
# Profiler, mesh topology, device/README info, progress bar, step metrics
# ---------------------------------------------------------------------------


def maybe_start_profiler(trainer: tp.Any, current_step: int) -> None:
    if trainer._profiler_started or trainer._profiler_active:
        return
    profiler_path = getattr(trainer.arguments, "profiler_path", None)
    if profiler_path is None:
        return
    include_compile = bool(getattr(trainer.arguments, "profiler_include_compile", False))
    if current_step < 1 and not include_compile:
        return
    if jax.process_index() != 0 and not getattr(trainer.arguments, "profiler_log_all_workers", False):
        trainer._profiler_started = True
        return
    try:
        _epath()(profiler_path).mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        _log().warning(f"Could not create profiler_path={profiler_path!r}: {exc}")

    opts_vals = {
        "host_tracer_level": (getattr(trainer.arguments, "profiler_host_tracer_level", None), int),
        "python_tracer_level": (getattr(trainer.arguments, "profiler_python_tracer_level", None), int),
        "duration_ms": (getattr(trainer.arguments, "profiler_duration_ms", None), int),
        "enable_hlo_proto": (getattr(trainer.arguments, "profiler_enable_hlo_proto", None), bool),
    }
    try:
        profile_options = None
        if any(val is not None for val, _ in opts_vals.values()):
            profile_options = jax.profiler.ProfileOptions()
            for attr, (val, caster) in opts_vals.items():
                if val is not None:
                    setattr(profile_options, attr, caster(val))
        if profile_options is not None:
            jax.profiler.start_trace(str(profiler_path), profiler_options=profile_options)
        else:
            jax.profiler.start_trace(str(profiler_path))
    except Exception as exc:
        _log().warning(f"Failed to start JAX profiler trace at {profiler_path!r}: {exc}")
        trainer._profiler_started = True
        return
    trainer._profiler_started = True
    trainer._profiler_active = True
    _log().info(
        f"JAX profiler trace started at step {current_step}; writing to {profiler_path}"
        f" (host_tracer_level={opts_vals['host_tracer_level'][0]}, python_tracer_level={opts_vals['python_tracer_level'][0]})."
    )


def maybe_stop_profiler(trainer: tp.Any, current_step: int) -> None:
    if not getattr(trainer, "_profiler_active", False):
        return
    stop_step = getattr(trainer.arguments, "profiler_stop_step", None)
    if stop_step is None or current_step < int(stop_step):
        return
    _log().info(f"profiler_stop_step={stop_step} reached at step {current_step}; closing trace.")
    trainer._stop_profiler()


def stop_profiler(trainer: tp.Any) -> None:
    if not getattr(trainer, "_profiler_active", False):
        return
    try:
        jax.profiler.stop_trace()
        _log().info(f"JAX profiler trace stopped; output written under {trainer.arguments.profiler_path}.")
    except Exception as exc:
        _log().warning(f"Failed to stop JAX profiler trace: {exc}")
    finally:
        trainer._profiler_active = False


def log_mesh_topology(trainer: tp.Any) -> None:
    if jax.process_index() != 0:
        return
    mesh = getattr(getattr(trainer, "model", None), "mesh", None)
    devices = getattr(mesh, "devices", None)
    if devices is None or not hasattr(devices, "ndim"):
        return
    sample = next((d for d in devices.flat if d is not None), None)
    if sample is None or not hasattr(sample, "coords"):
        return
    try:
        lines = []
        for axis_index, name in enumerate(mesh.axis_names):
            axis_size = int(devices.shape[axis_index])
            if axis_size == 1:
                continue
            index: list = [0] * devices.ndim
            index[axis_index] = slice(None)
            coords = [tuple(d.coords) for d in np.asarray(devices[tuple(index)]).flat]
            head = ", ".join(map(str, coords[:8]))
            tail = "" if len(coords) <= 8 else f", ... ({len(coords)} total)"
            lines.append(f"  {name}[{axis_size}]: {head}{tail}")
        if lines:
            _log().debug("Mesh axis -> physical TPU coords (origin line):\n" + "\n".join(lines))
    except Exception as exc:
        _log().debug(f"mesh topology log skipped: {exc}")


def setup_initial_metrics(trainer: tp.Any, state: tp.Any) -> None:
    model_size = trainer.count_model_parameters(state.graphstate)
    config_metrics: dict[str, tp.Any] = {
        "Number of Model Parameters (Billion)": model_size / 1e9,
        "Number of Model Parameters": model_size,
        "process_count": jax.process_count(),
        "device_count": jax.device_count(),
        "local_device_count": jax.local_device_count(),
        "platform": jax.extend.backend.get_backend().platform,
        "XLA_FLAGS": os.getenv("XLA_FLAGS", ""),
        "LIBTPU_INIT_ARGS": os.getenv("LIBTPU_INIT_ARGS", ""),
    }
    for prefix in ("train", "eval"):
        num_examples = getattr(trainer, f"_{prefix}_dataset_num_examples", None)
        if num_examples is not None:
            config_metrics[f"{prefix}_dataset_num_examples"] = num_examples
            config_metrics[f"{prefix}_dataset_num_examples_exact"] = getattr(
                trainer, f"_{prefix}_dataset_num_examples_exact"
            )
            config_metrics[f"{prefix}_dataset_size_source"] = getattr(trainer, f"_{prefix}_dataset_size_source_label")
            config_metrics[f"{prefix}_steps_auto_discovered"] = getattr(
                trainer, f"_{prefix}_dataset_steps_auto_discovered"
            )
            config_metrics[f"{prefix}_steps_auto_clamped"] = getattr(trainer, f"_{prefix}_dataset_steps_auto_clamped")
    trainer.arguments.log_metrics(config_metrics, step=0, log_as="config")


def create_progress_bar(trainer: tp.Any, total: int, desc: str = "", disabled: bool = False) -> BaseProgressBar:
    if disabled:
        return NullProgressBar()
    rpr = trainer.arguments.progress_bar_type
    if rpr == "tqdm":
        ncols = int(os.getenv("TQDM_NCOLS", "0"))
        return TqdmProgressBar(tqdm(total=total, desc=desc, disable=disabled, ncols=ncols if ncols > 0 else None))
    if rpr == "rich":
        if hasattr(trainer, "_hidden_rich_pbar"):
            progress = trainer._hidden_rich_pbar
            live = getattr(progress, "live", None)
            if live is not None and not getattr(live, "is_started", True):
                progress.start()
        else:
            from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

            from ..metrics import MetricsColumn

            progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]{task.description}"),
                BarColumn(bar_width=None),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeRemainingColumn(),
                MetricsColumn(metrics_to_show=trainer.arguments.metrics_to_show_in_rich_pbar),
                expand=True,
                refresh_per_second=10,
                disable=disabled,
            )
            progress.start()
            trainer._hidden_rich_pbar = progress
        return RichProgressBar(progress, progress.add_task(desc, total=total))
    if rpr == "json":
        return JSONProgressBar(desc=desc)
    raise ValueError(f"Progress Bar type {rpr!r} is not supported.")


def log_trainer_metrics(
    trainer: tp.Any,
    metrics: dict[str, tp.Any],
    pbar: BaseProgressBar,
    step: int,
    mode: str = "train",
    *,
    update_progress: bool = True,
    log_to_backends: bool = True,
    force_report: bool = False,
    axes: tp.Mapping[str, float | int] | None = None,
) -> None:
    merged_axes = trainer._build_eyvan_axes(metrics, mode=mode, axes=axes)
    log_steps = getattr(trainer.arguments, "log_steps", 1)
    report_steps = getattr(trainer.arguments, "report_steps", 1)
    if update_progress and log_steps and log_steps > 0 and step % log_steps == 0:
        if step == 0:
            pbar.reset()
        display_metrics = {
            k.replace("train/", "").replace("eval/", ""): v
            for k, v in metrics.items()
            if not (k.startswith("train/grad_norm") or k.startswith("eval/grad_norm"))
        }
        pbar.set_postfix(**display_metrics)
        pbar.update(0 if step == 0 else log_steps)
    if log_to_backends and (force_report or (report_steps and report_steps > 0 and step % report_steps == 0)):
        if getattr(trainer.arguments, "eyvan_tracking_enabled", False):
            trainer._ensure_eyvan_run()
        trainer.arguments.log_metrics(metrics=metrics, step=step, axes=merged_axes)


def get_device_info() -> dict[str, tp.Any]:
    try:
        return {
            "platform": jax.local_devices()[0].platform.upper(),
            "device_count": jax.device_count(),
            "host_device_count": jax.local_device_count(),
        }
    except Exception as e:
        _log().error(f"Error getting device info: {e!s}")
        return {"platform": "UNKNOWN", "device_count": 0}


_TASK_TYPE_TO_AUTO_CLASS_KEY = {
    TaskType.CAUSAL_LM: "CausalLM",
    TaskType.SEQUENCE_CLASSIFICATION: "SequenceClassification",
    TaskType.IMAGE_TEXT_TO_TEXT: "ImageTextToText",
    TaskType.VISION_LM: "ImageTextToText",
    TaskType.DIFFUSION_LM: "DiffusionLM",
    TaskType.BASE_MODULE: "",
    TaskType.BASE_VISION: "",
    TaskType.SEQUENCE_TO_SEQUENCE: "sequence-to-sequence",
    TaskType.SPEECH_SEQUENCE_TO_SEQUENCE: "SpeechSeq2Seq",
    TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION: "ZeroShotImageClassification",
    TaskType.AUDIO_CLASSIFICATION: "",
    TaskType.IMAGE_CLASSIFICATION: "",
    TaskType.AUTO_BIND: "",
}


def get_trainer_information(trainer: tp.Any) -> str:
    if trainer.config is None:
        _log().warning("Model config is not available for README generation. Ensure `_configure_model` has been called.")
        return (
            f"# Partial Training Information for {trainer.arguments.model_name}\n"
            "Model configuration was not available at the time of README generation.\n"
            f"Trained with EasyDeL v{__version__}."
        )
    device_info = trainer._get_device_info()
    task_type = getattr(trainer.config, "task_type", TaskType.CAUSAL_LM)
    if not isinstance(task_type, TaskType):
        task_type = TaskType.CAUSAL_LM
    attn_val = getattr(trainer.config, "attn_mechanism", "vanilla")
    model_data = {
        "name": trainer.arguments.model_name,
        "architecture": str(getattr(trainer.config, "model_type", "N/A")),
        "device_info": device_info,
        "dtype_str": str(trainer.model.dtype) if trainer.model else "N/A",
        "param_dtype_str": str(trainer.model.param_dtype) if trainer.model else "N/A",
        "model_task_str": _TASK_TYPE_TO_AUTO_CLASS_KEY.get(task_type, ""),
        "attn_mechanism_str": str(getattr(attn_val, "value", attn_val)),
    }
    context = {
        "arguments": trainer.arguments,
        "config": trainer.config,
        "model": model_data,
        "easydel_version": __version__,
    }
    try:
        from jinja2 import Environment, FileSystemLoader

        env = Environment(loader=FileSystemLoader(os.path.dirname(os.path.dirname(__file__))), autoescape=False)
        return env.from_string(readme_generator.EASYDEL_TRAINER_README_TEMPLATE).render(context).strip()
    except ImportError:
        _log().warning(
            "Jinja2 not installed. Falling back to basic README generation. "
            "Install Jinja2 for a richer README: `pip install jinja2`"
        )
        return (
            f"\n# {trainer.arguments.model_name} - Trained with EasyDeL v{__version__}\n\n"
            f"## Training Configuration (Basic)\n"
            f"- Model Architecture: {model_data['architecture']}\n"
            f"- Platform: {device_info['platform']} ({device_info['device_count']} devices)\n"
            f"- Learning Rate: {trainer.arguments.learning_rate}\n"
            f"- Optimizer: {trainer.arguments.optimizer}\n"
            f"- Epochs: {trainer.arguments.num_train_epochs}\n"
            f"- Batch Size: {trainer.arguments.total_batch_size}\n"
            f"- Sequence Length: {trainer.arguments.max_length}\n"
            f"- Dtype: {model_data['dtype_str']}\n"
            f"- Params Dtype: {model_data['param_dtype_str']}\n\n"
            "*Install Jinja2 for a more detailed README.*\n"
        )
    except Exception as e:
        _log().error(f"Error generating README with Jinja2: {e!s}")
        return f"# Error during README generation for {trainer.arguments.model_name}"


def save_trainer_information(trainer: tp.Any, output_path: str | ePathLike) -> None:
    try:
        path = _epath()(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(trainer._get_information())
        _log().info(f"Information saved successfully to {path}")
    except Exception as e:
        _log().error(f"Error saving information: {e!s}")
        raise
