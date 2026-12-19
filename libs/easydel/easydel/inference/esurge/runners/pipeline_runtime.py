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

"""eSurge adapter over SpectraX's resident MPMD pipeline executor."""

from __future__ import annotations

import dataclasses
import typing as tp

import spectrax as spx
from eformer.loggings import get_logger

from .pipeline_plan import PipelineInferencePlan

logger = get_logger("eSurge-PipelineRuntime")

_MAX_LOGGED_PLAN_KEYS = 256


@dataclasses.dataclass(frozen=True)
class PipelineDispatchStats:
    """Host-side per-call SpectraX PP dispatch counters surfaced in eSurge perf logs."""

    stage_launches: int
    stage_dispatch_time: float
    queue_wait_time: float
    prepare_time: float = 0.0
    assemble_time: float = 0.0
    submit_time: float = 0.0
    stage_submit_times_ms: tuple[float, ...] = ()
    stage_assemble_times_ms: tuple[float, ...] = ()
    stage_execute_times_ms: tuple[float, ...] = ()


class PipelineStageRuntime:
    """EasyDeL-facing adapter over ``spx.MpmdPipelineExecutor``.

    Keeps an inline executor for single-microbatch steps and a resident-worker
    executor for multi-microbatch wavefront overlap.
    """

    def __init__(self, *, plan: PipelineInferencePlan) -> None:
        """Build inline and wavefront SpectraX executors for an enabled :class:`PipelineInferencePlan`."""
        if not plan.is_enabled:
            raise ValueError("PipelineStageRuntime requires an enabled PipelineInferencePlan.")
        self.plan = plan
        self._inline_executor = spx.MpmdPipelineExecutor(stage_meshes=plan.stage_meshes, use_workers=False)
        self._wavefront_executor = spx.MpmdPipelineExecutor(stage_meshes=plan.stage_meshes, use_workers=True)
        self._last_stats = PipelineDispatchStats(0, 0.0, 0.0)
        self._logged_plan_keys: set[tuple[str, tp.Hashable]] = set()

    @property
    def last_stats(self) -> PipelineDispatchStats:
        """Metrics for the most recent single-call or wavefront dispatch."""
        return self._last_stats

    def shutdown(self) -> None:
        """Stop resident SpectraX stage workers and reset visible metrics."""
        self._inline_executor.shutdown()
        self._wavefront_executor.shutdown()
        self._logged_plan_keys.clear()
        self._last_stats = PipelineDispatchStats(0, 0.0, 0.0)

    def clear_prepare_cache(self) -> None:
        """Drop cached SpectraX prepare plans after graph/cache shape changes."""
        self._inline_executor.clear_prepare_cache()
        self._wavefront_executor.clear_prepare_cache()
        self._logged_plan_keys.clear()

    def _record_stats(self, stats: tp.Any) -> None:
        """Copy executor dispatch statistics into ``self._last_stats``."""
        self._last_stats = PipelineDispatchStats(
            stage_launches=int(stats.stage_launches),
            stage_dispatch_time=float(stats.stage_dispatch_time),
            queue_wait_time=float(stats.queue_wait_time),
            prepare_time=float(stats.prepare_time),
            assemble_time=float(stats.assemble_time),
            submit_time=float(stats.submit_time),
            stage_submit_times_ms=tuple(float(x) for x in getattr(stats, "stage_submit_times_ms", ())),
            stage_assemble_times_ms=tuple(float(x) for x in getattr(stats, "stage_assemble_times_ms", ())),
            stage_execute_times_ms=tuple(float(x) for x in getattr(stats, "stage_execute_times_ms", ())),
        )

    def _dispatch_with_executor(
        self,
        mode: str,
        executor: spx.MpmdPipelineExecutor,
        sxjit_fn: tp.Callable[..., tp.Any],
        arg_batches: tuple[tuple, ...],
        *,
        carry_input_output_map: tp.Mapping[int, tp.Mapping[int, int]] | None = None,
        prepare_cache_key: tp.Hashable | None = None,
        runtime_static_argnums: tp.Iterable[int] | None = None,
    ) -> list[tp.Any]:
        """Dispatch ``arg_batches`` through ``executor``, recording stats and audit logs."""
        kwargs: dict[str, tp.Any] = {
            "prepare_cache_key": prepare_cache_key,
            "runtime_static_argnums": runtime_static_argnums,
        }
        if carry_input_output_map is not None:
            kwargs["carry_input_output_map"] = carry_input_output_map
        results = executor.dispatch_many(sxjit_fn, arg_batches, **kwargs)
        self._record_stats(executor.last_stats)
        if mode == "wavefront":
            logger.debug(
                "SpectraX MPMD wavefront dispatched %s microbatches over %s stage launches",
                int(executor.last_stats.microbatches),
                int(executor.last_stats.stage_launches),
            )
        self._maybe_log_cached_plan(mode, executor, prepare_cache_key)
        return results

    def dispatch(
        self,
        sxjit_fn: tp.Callable[..., tp.Any],
        *args: tp.Any,
        prepare_cache_key: tp.Hashable | None = None,
        runtime_static_argnums: tp.Iterable[int] | None = None,
    ) -> tp.Any:
        """Run one prepared ``sxjit`` call through the inline PP executor."""
        return self._dispatch_with_executor(
            "single",
            self._inline_executor,
            sxjit_fn,
            (args,),
            prepare_cache_key=prepare_cache_key,
            runtime_static_argnums=runtime_static_argnums,
        )[0]

    def dispatch_many(
        self,
        sxjit_fn: tp.Callable[..., tp.Any],
        arg_batches: tp.Iterable[tuple],
        *,
        carry_input_output_map: tp.Mapping[int, tp.Mapping[int, int]] | None = None,
        prepare_cache_key: tp.Hashable | None = None,
        runtime_static_argnums: tp.Iterable[int] | None = None,
    ) -> list[tp.Any]:
        """Run same-shaped microbatches through SpectraX's wavefront executor."""
        batches = tuple(arg_batches)
        executor = self._inline_executor if len(batches) <= 1 else self._wavefront_executor
        return self._dispatch_with_executor(
            "wavefront",
            executor,
            sxjit_fn,
            batches,
            carry_input_output_map=carry_input_output_map,
            prepare_cache_key=prepare_cache_key,
            runtime_static_argnums=runtime_static_argnums,
        )

    def _maybe_log_cached_plan(
        self,
        mode: str,
        executor: spx.MpmdPipelineExecutor,
        prepare_cache_key: tp.Hashable | None,
    ) -> None:
        """Log one compact audit summary for a cached SpectraX PP plan."""
        if prepare_cache_key is None:
            return
        logged_key = (str(mode), prepare_cache_key)
        if logged_key in self._logged_plan_keys:
            return
        is_model_step = (
            isinstance(prepare_cache_key, tuple) and len(prepare_cache_key) >= 1 and prepare_cache_key[0] == "model_step"
        )
        kv_argnum, metadata_argnum = (2, 3) if is_model_step else (3, 4)

        summary = executor.get_prepared_plan_summary(
            prepare_cache_key, kv_argnum=kv_argnum, metadata_argnum=metadata_argnum
        )
        if summary is None:
            return
        if len(self._logged_plan_keys) >= _MAX_LOGGED_PLAN_KEYS:
            self._logged_plan_keys.clear()
        self._logged_plan_keys.add(logged_key)

        logger.debug(
            "PP plan audit mode=%s key=%s arg_leaf_counts=%s kv_arg=%d metadata_arg=%d stages=%d "
            "kv_leaves=%d metadata_leaves=%d dynamic/stage=%s dynamic_kv/stage=%s "
            "dynamic_metadata/stage=%s stage_edges/stage=%s prev_edges/stage=%s "
            "total_invars/stage=%s donate_argnums/stage=%s kv_outputs_by_stage=%s",
            mode,
            prepare_cache_key,
            summary["arg_leaf_counts"],
            kv_argnum,
            metadata_argnum,
            summary["num_stages"],
            summary["kv_leaves"],
            summary["metadata_leaves"],
            list(summary["dynamic_slots"]),
            list(summary["dynamic_kv_slots"]),
            list(summary["dynamic_metadata_slots"]),
            list(summary["stage_slots"]),
            list(summary["prev_slots"]),
            list(summary["total_invars"]),
            summary["donated_by_stage"],
            summary["kv_outputs_by_stage"],
        )
