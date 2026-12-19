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

"""Runner-level performance tracking and per-step accumulation for eSurge."""

from __future__ import annotations

import typing
from collections import deque
from dataclasses import dataclass

_SAME_FLOAT_KEYS: tuple[str, ...] = tuple(
    (
        "sample_time prep_time prep_host_time prep_put_time prep_extra_put_time "
        "prep_batch_metadata_time prep_handoff_time prep_sampler_window_time "
        "prep_ensure_variants_time prep_pack_inputs_time execute_overhead_time "
        "model_enqueue_time sampler_enqueue_time greedy_argmax_time logits_wait_time "
        "exec_enqueue_time exec_wait_time sampler_wait_time pp_stage_dispatch_time "
        "pp_queue_wait_time pp_stage_compute_time pp_prepare_time pp_submit_time "
        "pp_assemble_time pp_backbone_time pp_combine_time pp_lm_head_time "
        "pp_sampler_enqueue_time pp_microbatch_scratch_time pp_microbatch_metadata_time "
        "pp_microbatch_handoff_time pp_sampler_window_time pp_ensure_variants_time"
    ).split()
)
_FLOAT_KEYS: tuple[tuple[str, str], ...] = (("exec_time", "forward_time"), *((k, k) for k in _SAME_FLOAT_KEYS))
_INT_KEYS: tuple[str, ...] = ("greedy_argmax_fastpath", "pp_stage_launches")
_STAGE_KINDS: tuple[str, ...] = ("time", "submit_time", "assemble_time", "execute_time")


def _pairs(spec: str) -> tuple[tuple[str, str], ...]:
    """Parse whitespace-separated ``label:key`` specs into tuples."""
    return tuple((label, key) for label, key in (part.split(":", 1) for part in spec.split()))


_PREP_GROUPS: tuple[tuple[tuple[str, str], ...], ...] = (
    _pairs("host:prep_host_time put:prep_put_time extra:prep_extra_put_time"),
    _pairs(
        "batch:prep_batch_metadata_time handoff:prep_handoff_time "
        "samplerwin:prep_sampler_window_time ensure:prep_ensure_variants_time pack:prep_pack_inputs_time"
    ),
)
_PPD_FIELDS = _pairs(
    "prep:pp_prepare_time submit:pp_submit_time asm:pp_assemble_time bb:pp_backbone_time "
    "comb:pp_combine_time lm:pp_lm_head_time sampq:pp_sampler_enqueue_time"
)
_PPMB_FIELDS = _pairs(
    "scratch:pp_microbatch_scratch_time meta:pp_microbatch_metadata_time handoff:pp_microbatch_handoff_time "
    "samplerwin:pp_sampler_window_time ensure:pp_ensure_variants_time"
)


def _fmt_bucket(values: set[int]) -> str:
    """Format compile-bucket sizes as ``"?"``, ``"n"``, or ``"min-max"``."""
    if not values:
        return "?"
    if len(values) == 1:
        return str(next(iter(values)))
    vals = sorted(values)
    return f"{vals[0]}-{vals[-1]}"


def _fmt_stage_map(stage_map: dict[int, float]) -> str:
    """Format per-stage millisecond timings as ``"s0=1.2ms,s1=3.4ms"``."""
    return ",".join(f"s{idx}={t * 1e3:.1f}ms" for idx, t in sorted(stage_map.items()))


def _fmt_ms_group(
    fields: dict[str, float],
    items: tuple[tuple[str, str], ...],
    *,
    sep: str,
    prec: int,
    prefix: str,
    suffix: str,
) -> str:
    """Format a labeled millisecond timing group when any component is positive."""
    if sum(fields[k] for _, k in items) <= 0:
        return ""
    body = sep.join(f"{label}={fields[k] * 1e3:.{prec}f}ms" for label, k in items)
    return f"{prefix}{body}{suffix}"


@dataclass(frozen=True)
class RunnerPerfSample:
    """One snapshot of runner-level performance counters emitted after a step."""

    iteration: int
    total_tokens: int
    num_scheduled_reqs: int
    num_new: int
    num_cached: int
    num_finished: int
    total_time: float
    agg_tps: float
    req_tps: float
    ema_tps: float


class RunnerPerfTracker:
    """Rolling performance counters and bounded step histories for :class:`eSurgeRunner`."""

    def __init__(self, *, history_maxlen: int, alpha: float = 0.2) -> None:
        self.iteration = 0
        self.tps_ema: float | None = None
        self.alpha = alpha
        self.last_agg_tps: float | None = None
        self.last_req_tps: float | None = None
        self.last_total_time: float | None = None
        self.last_total_tokens: int | None = None
        self.history: deque[RunnerPerfSample] = deque(maxlen=history_maxlen)
        self.phase_history: deque[dict[str, typing.Any]] = deque(maxlen=history_maxlen)


class StepPerfAccumulator:
    """Table-driven per-step timing accumulator spanning one or more execution windows."""

    def __init__(self) -> None:
        self.num_windows = 0
        self.floats: dict[str, float] = {dst: 0.0 for _, dst in _FLOAT_KEYS}
        self.ints: dict[str, int] = dict.fromkeys(_INT_KEYS, 0)
        self.pp_stage_max_time = 0.0
        self.stages: dict[str, dict[int, float]] = {kind: {} for kind in _STAGE_KINDS}
        self.token_buckets: set[int] = set()
        self.req_buckets: set[int] = set()
        self.step_time = self.post_proc_time = self.runner_host_time = 0.0
        self.async_copy_enqueue_time = self.token_materialize_time = 0.0
        self.spec_project_time = self.spec_argmax_sync_time = self.spec_meta_time = 0.0
        self.spec_emit_write_time = self.spec_draft_time = self.spec_commit_time = 0.0

    def add_window(
        self,
        window_metrics: dict[str, typing.Any],
        *,
        step_elapsed: float,
        num_tokens_static: int,
        padded_num_reqs: int,
    ) -> None:
        """Fold one executor window's metrics into this step's totals."""
        self.step_time += step_elapsed
        self.num_windows += 1
        for src, dst in _FLOAT_KEYS:
            self.floats[dst] += float(window_metrics.get(src, 0.0))
        for key in _INT_KEYS:
            self.ints[key] += int(window_metrics.get(key, 0))
        self.pp_stage_max_time = max(self.pp_stage_max_time, float(window_metrics.get("pp_stage_max_time", 0.0)))
        for stage_idx in range(8):
            for kind in _STAGE_KINDS:
                metric_key = f"pp_stage_{stage_idx}_{kind}"
                if metric_key in window_metrics:
                    stage_map = self.stages[kind]
                    stage_map[stage_idx] = stage_map.get(stage_idx, 0.0) + float(window_metrics[metric_key])
        self.token_buckets.add(int(window_metrics.get("token_bucket", num_tokens_static)))
        self.req_buckets.add(int(window_metrics.get("padded_num_reqs", padded_num_reqs)))

    def finalize(
        self,
        tracker: RunnerPerfTracker,
        *,
        scheduler_output: typing.Any,
        num_reqs_all: int,
        total_time: float,
        updating_states_time: float,
        prev_async_time: float,
        metrics_time: float,
        spec_suffix_time: float,
        spec_replay_time: float,
    ) -> str:
        """Commit step samples to ``tracker`` and return the formatted ``[perf]`` log line."""
        f, i = self.floats, self.ints
        tracker.iteration += 1
        total_tokens = int(scheduler_output.total_num_scheduled_tokens)
        agg_tps = total_tokens / total_time if total_time > 0 else 0.0
        num_scheduled_reqs = sum(1 for n in scheduler_output.num_scheduled_tokens.values() if int(n) > 0)
        req_tps = agg_tps / num_scheduled_reqs if num_scheduled_reqs > 0 else 0.0
        tracker.last_agg_tps, tracker.last_req_tps = agg_tps, req_tps
        tracker.last_total_time, tracker.last_total_tokens = total_time, total_tokens
        tracker.tps_ema = (
            agg_tps if tracker.tps_ema is None else tracker.alpha * agg_tps + (1.0 - tracker.alpha) * tracker.tps_ema
        )

        num_new = len(scheduler_output.scheduled_new_reqs)
        num_cached = scheduler_output.scheduled_cached_reqs.num_reqs
        num_finished = len(scheduler_output.finished_req_ids)
        tracker.history.append(
            RunnerPerfSample(
                tracker.iteration,
                total_tokens,
                num_scheduled_reqs,
                num_new,
                num_cached,
                num_finished,
                total_time,
                agg_tps,
                req_tps,
                float(tracker.tps_ema),
            )
        )

        step_gap_time = max(0.0, self.step_time - (f["prep_time"] + f["forward_time"] + f["sample_time"]))
        accounted = (
            updating_states_time
            + prev_async_time
            + self.runner_host_time
            + self.async_copy_enqueue_time
            + self.token_materialize_time
            + self.post_proc_time
            + f["prep_time"]
            + f["forward_time"]
            + f["sample_time"]
            + f["execute_overhead_time"]
            + step_gap_time
            + metrics_time
        )
        misc_time = max(0.0, total_time - accounted)

        tracker.phase_history.append(
            {
                "iteration": tracker.iteration,
                "total_tokens": total_tokens,
                "num_scheduled_reqs": num_scheduled_reqs,
                "num_new": num_new,
                "num_cached": num_cached,
                "num_finished": num_finished,
                "num_windows": self.num_windows,
                "token_buckets": sorted(int(v) for v in self.token_buckets),
                "req_buckets": sorted(int(v) for v in self.req_buckets),
                "agg_tps": agg_tps,
                "req_tps": req_tps,
                "ema_tps": float(tracker.tps_ema),
                "total_time": total_time,
                "runner_time": self.runner_host_time,
                "copy_enqueue_time": self.async_copy_enqueue_time,
                "token_materialize_time": self.token_materialize_time,
                "metrics_time": metrics_time,
                "prev_async_time": prev_async_time,
                "step_time": self.step_time,
                "step_gap_time": step_gap_time,
                "sync_time": updating_states_time,
                "post_time": self.post_proc_time,
                "spec_project_time": self.spec_project_time,
                "spec_argmax_sync_time": self.spec_argmax_sync_time,
                "spec_meta_time": self.spec_meta_time,
                "spec_emit_write_time": self.spec_emit_write_time,
                "spec_draft_time": self.spec_draft_time,
                "spec_suffix_time": spec_suffix_time,
                "spec_replay_time": spec_replay_time,
                "spec_commit_time": self.spec_commit_time,
                "misc_time": misc_time,
                "pp_stage_max_time": self.pp_stage_max_time,
                **f,
                **i,
            }
        )

        prep_detail = "".join(
            _fmt_ms_group(f, group, sep=" ", prec=2, prefix="(", suffix=") ") for group in _PREP_GROUPS
        )
        queue_detail = (
            f"q(run={int(getattr(scheduler_output, 'num_running_reqs', 0))},"
            f"wait={int(getattr(scheduler_output, 'num_waiting_reqs', 0))},"
            f"freep={getattr(scheduler_output, 'free_pages', '?')},"
            f"budget={getattr(scheduler_output, 'token_budget_remaining', '?')}/"
            f"{getattr(scheduler_output, 'token_budget_initial', '?')}) "
        )
        if f["pp_stage_compute_time"] > 0:
            stage_detail = _fmt_stage_map(self.stages["time"])
            pp_detail = (
                f"pp(stage={i['pp_stage_launches']},compute={f['pp_stage_compute_time'] * 1e3:.2f}ms,"
                f"max={self.pp_stage_max_time * 1e3:.2f}ms" + (f",{stage_detail}" if stage_detail else "") + ")"
            )
        else:
            pp_detail = (
                f"pp(stage={i['pp_stage_launches']},dispatch={f['pp_stage_dispatch_time'] * 1e3:.2f}ms,"
                f"queue={f['pp_queue_wait_time'] * 1e3:.2f}ms)"
                + _fmt_ms_group(f, _PPD_FIELDS, sep=",", prec=1, prefix=" ppd(", suffix=")")
            )
            if self.stages["submit_time"]:
                pp_detail += f" pp_submit({_fmt_stage_map(self.stages['submit_time'])})"
            if self.stages["assemble_time"] or self.stages["execute_time"]:
                pp_detail += (
                    f" pp_split(asm=[{_fmt_stage_map(self.stages['assemble_time'])}],"
                    f"jit=[{_fmt_stage_map(self.stages['execute_time'])}])"
                )
            pp_detail += _fmt_ms_group(f, _PPMB_FIELDS, sep=",", prec=1, prefix=" ppmb(", suffix=")")

        return (
            f"[perf] it={tracker.iteration:06d} win={self.num_windows} "
            f"reqs={num_reqs_all}(new={num_new},cached={num_cached},fin={num_finished},pad={_fmt_bucket(self.req_buckets)}) "
            f"tok={total_tokens}/b{_fmt_bucket(self.token_buckets)} {queue_detail}"
            f"agg_tps={agg_tps:,.0f} req_tps={req_tps:,.1f} ema={tracker.tps_ema:,.0f} {pp_detail} "
            f"runner={self.runner_host_time * 1e3:.2f}ms copyq={self.async_copy_enqueue_time * 1e3:.2f}ms "
            f"token_wait={self.token_materialize_time * 1e3:.2f}ms prep={f['prep_time'] * 1e3:.2f}ms {prep_detail}"
            f"fwd={f['forward_time'] * 1e3:.2f}ms samp={f['sample_time'] * 1e3:.2f}ms "
            f"ovh={f['execute_overhead_time'] * 1e3:.2f}ms metrics={metrics_time * 1e3:.2f}ms "
            f"async={prev_async_time * 1e3:.2f}ms step={self.step_time * 1e3:.2f}ms gap={step_gap_time * 1e3:.2f}ms "
            f"sync={updating_states_time * 1e3:.2f}ms post={self.post_proc_time * 1e3:.2f}ms misc={misc_time * 1e3:.2f}ms "
            f"total={total_time * 1e3:.2f}ms"
        )
