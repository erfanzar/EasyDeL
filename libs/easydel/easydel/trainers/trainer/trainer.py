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
"""Core EasyDeL :class:`Trainer` orchestrating distributed train and eval loops."""

import collections.abc
import json as _json
import logging
import time as _time
import typing as tp
import uuid

import jax
from eformer.paths import LocalPath, ePath

from easydel.infra.base_state import EasyDeLState
from easydel.infra.errors import EasyDeLBreakRequest, EasyDeLPreemptionSignal, EasyDeLTimerError
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.sharding import replicated_named_sharding
from easydel.utils import Registry
from easydel.utils.helpers import capture_time, get_logger  # pyright: ignore[reportPrivateLocalImportUsage]

from .._step_engine import StepEngine
from ..base_trainer import BaseTrainer, TrainerConfigureFunctionOutput  # pyright: ignore[reportPrivateLocalImportUsage]
from ..batch_prefetcher import TrainBatchPrefetcher
from ..metrics import BaseProgressBar, MetricsTracker, StepMetrics
from ..trainer_protocol import TrainerOutput
from ..training_utils import compile_trainer_step, mask_input_labels
from ._fn import evaluation_step, training_step

logger = get_logger(__name__)

_CAUSAL_LM_SEQUENCE_KEYS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "labels",
        "position_ids",
        "token_type_ids",
        "segment_ids",
        "completion_mask",
        "assistant_masks",
        "loss_mask",
        "decoder_input_ids",
        "decoder_attention_mask",
        "decoder_labels",
    }
)
_CAUSAL_LM_SEQUENCE_SUFFIXES = (
    "_input_ids",
    "_attention_mask",
    "_labels",
    "_position_ids",
    "_token_type_ids",
    "_segment_ids",
    "_completion_mask",
    "_loss_mask",
)
_CONTROL_EXCEPTIONS = (KeyboardInterrupt, EasyDeLTimerError, EasyDeLBreakRequest, EasyDeLPreemptionSignal)


def _is_causal_lm_sequence_key(key: str) -> bool:
    """Return True for token/sequence fields eligible for causal-LM sequence truncation."""
    if key == "pixel_attention_mask":
        return False
    return key in _CAUSAL_LM_SEQUENCE_KEYS or key.endswith(_CAUSAL_LM_SEQUENCE_SUFFIXES)


def _runtime_trace_enabled() -> bool:
    """Return whether DEBUG-level runtime breadcrumbs are enabled without evaluating args."""
    is_enabled = getattr(logger, "isEnabledFor", None)
    return bool(is_enabled(logging.DEBUG)) if callable(is_enabled) else False


def _identity_collator(batch):
    return batch


@Registry.register("trainer", "base")
class Trainer(BaseTrainer):
    """Main EasyDeL trainer implementing distributed SPMD/MPMD training and evaluation loops."""

    def _preprocess_batch_input(self, state, batch, is_train):
        batch, infos = super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
        if type(self) is Trainer and not getattr(self.arguments, "train_on_inputs", True):
            batch = mask_input_labels(batch)
        return batch, infos

    def create_grain_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Return the default identity Grain collator for pre-batched pipelines."""
        del max_sequence_length, truncation_mode
        return _identity_collator

    def create_tfds_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    ) -> tp.Callable:
        """Return a TFDS collator stacking per-example dicts and truncating causal-LM sequences."""

        def collate_fn(batch):
            results = {}
            is_clm = self.model.lossfn_type == "ForCausalLM"
            for key in batch[0].keys():
                if key == "tools":
                    results[key] = [example.get(key) for example in batch]
                    continue
                try:
                    data_sample = jax.numpy.array(batch[0][key])
                except TypeError:
                    continue
                if is_clm and _is_causal_lm_sequence_key(key) and data_sample.ndim >= 1:
                    if max_sequence_length <= 0:
                        seq = [jax.numpy.array(f[key])[..., :0] for f in batch]
                    elif truncation_mode == "keep_end":
                        seq = [jax.numpy.array(f[key])[..., -max_sequence_length:] for f in batch]
                    else:
                        seq = [jax.numpy.array(f[key])[..., :max_sequence_length] for f in batch]
                else:
                    seq = [jax.numpy.array(f[key]) for f in batch]
                results[key] = jax.numpy.stack(seq)
            return results

        return collate_fn

    def create_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"],
    ) -> tp.Callable:
        """Select the Grain or TFDS collect function based on ``arguments.use_grain``."""
        fn = self.create_grain_collect_function if self.arguments.use_grain else self.create_tfds_collect_function
        return fn(max_sequence_length=max_sequence_length, truncation_mode=truncation_mode)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile sharded training and evaluation steps via :class:`StepEngine`."""
        ste = StepEngine.resolve_ste(self.arguments)
        self._straight_through_emulator = ste
        return StepEngine.compile_steps(
            self,
            train_fn=training_step,
            eval_fn=evaluation_step,
            train_static_args=(
                self.arguments.loss_config,
                self.scheduler,
                self.arguments.step_partition_spec,
                self.arguments.gradient_accumulation_steps,
                ste,
            ),
            eval_static_args=(
                self.arguments.loss_config,
                self.arguments.step_partition_spec,
            ),
            train_static_argnums=(2, 3, 4, 5, 6),
            eval_static_argnums=(2, 3),
            compile_fn=compile_trainer_step,
            replicated_sharding_fn=replicated_named_sharding,
        )

    def _resolve_bucket_step_args(self, i: int) -> tuple[tuple, tuple]:
        """Append the straight-through emulator to the base 4-tuple bucket static args."""
        extra, static = super()._resolve_bucket_step_args(i)
        return extra, (*static, getattr(self, "_straight_through_emulator", None))

    def _compile_one_bucket_step(self, i: int):
        """Compile bucket ``i``'s ``training_step`` with the base Trainer kwargs."""
        return compile_trainer_step(training_step, **self._bucket_step_compile_kwargs(i))

    def _get_epoch_step_bounds(self, epoch: int) -> tuple[int, int]:
        """Return the global step range assigned to ``epoch``."""
        if self.max_training_steps is None:
            raise RuntimeError("max_training_steps must be set before training")
        total_epochs = max(int(self.arguments.num_train_epochs), 1)
        return (
            (epoch * self.max_training_steps) // total_epochs,
            ((epoch + 1) * self.max_training_steps) // total_epochs,
        )

    def _get_resume_epoch(self, step: int) -> int:
        """Map a global training step back to its epoch index."""
        if self.max_training_steps is None:
            raise RuntimeError("max_training_steps must be set before training")
        total_epochs = max(int(self.arguments.num_train_epochs), 1)
        if step >= self.max_training_steps:
            return total_epochs
        for epoch in range(total_epochs):
            _, epoch_end_step = self._get_epoch_step_bounds(epoch)
            if step < epoch_end_step:
                return epoch
        return total_epochs

    def _run_training_loop(
        self,
        state: EasyDeLState,
        metrics_tracker: MetricsTracker,
        step_metrics: StepMetrics,
    ):
        """Execute the main training loop across all epochs with resume and cleanup."""
        disabled = jax.process_index() != 0 and not self.arguments.log_all_workers
        self._runtime_trace(
            "training_loop.begin",
            max_training_steps=self.max_training_steps,
            num_train_epochs=self.arguments.num_train_epochs,
        )
        pbar = self.create_progress_bar(total=self.max_training_steps, disabled=disabled, desc="training process")

        initial_step = int(jax.device_get(state.step))
        start_epoch = 0
        self.model_state = state
        state = None  # Release frame-local reference so Step-0 buffers are not pinned across epoch 0.
        train_iter = None
        try:
            train_iter = iter(self.dataloader_train)
            self._runtime_trace("training_loop.iterator.created", initial_step=initial_step)

            if initial_step > 0:
                if self.max_training_steps is None:
                    raise RuntimeError("max_training_steps must be set before training")
                pbar.update(min(initial_step, self.max_training_steps))
                start_epoch = self._get_resume_epoch(initial_step)
                if initial_step < self.max_training_steps:
                    if getattr(self.arguments, "dataloader_fast_forward_on_resume", True):
                        steps_per_batch_fn = getattr(self, "_optimizer_steps_per_batch", None)
                        steps_per_batch = max(1, int(steps_per_batch_fn() or 1)) if callable(steps_per_batch_fn) else 1
                        batches_to_skip = initial_step // steps_per_batch
                        logger.info(
                            f"Resuming training from step {initial_step}; fast-forwarding dataloader by "
                            f"{batches_to_skip} batches (steps_per_batch={steps_per_batch})."
                        )
                        if batches_to_skip > 0:
                            train_iter = self._fast_forward_batches(
                                train_iter, self.dataloader_train, batches_to_skip
                            )
                    else:
                        logger.info(
                            f"Resuming training from step {initial_step} WITHOUT dataloader fast-forward "
                            "(dataloader_fast_forward_on_resume=False); the train stream restarts from batch 0."
                        )
                else:
                    logger.info(
                        f"Resumed state is already at step {initial_step}, which is at or beyond "
                        f"max_training_steps={self.max_training_steps}."
                    )
            run_exception = None
            self._runtime_trace("training_loop.mesh.enter")
            with self.mesh:
                self._runtime_trace("training_loop.mesh.entered")
                for epoch in range(start_epoch, self.arguments.num_train_epochs):
                    epoch_start_step, epoch_end_step = self._get_epoch_step_bounds(epoch)
                    if epoch_start_step >= epoch_end_step:
                        continue
                    self._runtime_trace(
                        "training_loop.epoch.begin",
                        epoch=epoch,
                        epoch_start_step=epoch_start_step,
                        epoch_end_step=epoch_end_step,
                    )
                    next_state, run_exception, train_iter = self._train_epoch(
                        state=self.model_state,
                        train_dataset=self.dataloader_train,
                        train_iter=train_iter,
                        metrics_tracker=metrics_tracker,
                        step_metrics=step_metrics,
                        pbar=pbar,
                        epoch=epoch,
                        epoch_start_step=epoch_start_step,
                        epoch_end_step=epoch_end_step,
                    )
                    self.model_state = next_state
                    del next_state

                    current_step = int(jax.device_get(self.model_state.step))
                    self._runtime_trace(
                        "training_loop.epoch.end",
                        epoch=epoch,
                        current_step=current_step,
                        run_exception=type(run_exception).__name__ if run_exception is not None else None,
                    )
                    if current_step >= self.max_training_steps or run_exception is not None:
                        break
            self._runtime_trace(
                "training_loop.end",
                final_step=int(jax.device_get(self.model_state.step)),
                run_exception=type(run_exception).__name__ if run_exception is not None else None,
            )
            return self._prepare_training_output(state=self.model_state, run_exception=run_exception), run_exception
        except BaseException as exc:
            self._runtime_trace("training_loop.exception", exc_type=type(exc).__name__, exc=str(exc))
            raise
        finally:
            self._stop_profiler()
            BaseTrainer._close_iterator(train_iter)
            pbar.close()

    def _run_evaluation(
        self,
        state: EasyDeLState,
        metrics_tracker: MetricsTracker,
        step_metrics: StepMetrics,
    ):
        """Run the evaluation loop on the validation dataset, yielding per-step metric dicts."""
        disabled = jax.process_index() != 0 and not self.arguments.log_all_workers
        pbar = self.create_progress_bar(total=self.max_evaluation_steps, disabled=disabled, desc="evaluation process")
        eval_iter = None
        eval_iter_handed_off = False
        try:
            eval_iter = iter(self.dataloader_eval)
            with self.mesh:
                eval_iter_handed_off = True
                yield from self._eval_epoch(
                    state=state,
                    eval_dataset=self.dataloader_eval,
                    eval_iter=eval_iter,
                    metrics_tracker=metrics_tracker,
                    step_metrics=step_metrics,
                    pbar=pbar,
                )
        finally:
            if not eval_iter_handed_off:
                BaseTrainer._close_iterator(eval_iter)
            pbar.close()

    def _train_epoch(
        self,
        state: EasyDeLState,
        train_dataset,
        train_iter,
        metrics_tracker: MetricsTracker,
        step_metrics: StepMetrics,
        pbar: BaseProgressBar,
        epoch: int,
        epoch_start_step: int | None = None,
        epoch_end_step: int | None = None,
    ):
        """Execute training for a single epoch, returning ``(state, run_exception, train_iter)``."""
        data_collator = self.data_collator or _identity_collator
        if self.max_training_steps is None:
            raise RuntimeError("max_training_steps must be set before training")
        if epoch_start_step is None or epoch_end_step is None:
            epoch_start_step, epoch_end_step = self._get_epoch_step_bounds(epoch)
        epoch_total_steps = max(epoch_end_step - epoch_start_step, 1)
        run_exception: Exception | None = None
        self._runtime_trace(
            "train_epoch.begin",
            epoch=epoch,
            epoch_start_step=epoch_start_step,
            epoch_end_step=epoch_end_step,
            epoch_total_steps=epoch_total_steps,
        )
        self._log_mesh_topology()
        prefetcher: TrainBatchPrefetcher | None = None
        bucket_prefetchers: dict[int, TrainBatchPrefetcher] = {}
        prefetch_workers = max(int(getattr(self.arguments, "dataloader_prefetch_workers", 1) or 1), 1)
        prefetch_buffer = getattr(self.arguments, "dataloader_prefetch_buffer_size", None)

        def close_prefetcher() -> collections.abc.Iterator[tp.Any]:
            nonlocal prefetcher, train_iter
            if prefetcher is not None:
                train_iter = prefetcher.data_iter
                prefetcher.close()
                prefetcher = None
            for i, bucket_prefetcher in bucket_prefetchers.items():
                self._bucket_iters[i] = bucket_prefetcher.data_iter
                bucket_prefetcher.close()
            bucket_prefetchers.clear()
            return train_iter

        trace_enabled = _runtime_trace_enabled()
        max_consecutive_skips_cfg = getattr(self.arguments, "max_consecutive_skipped_steps", None)
        max_consecutive_skips = (
            max(int(max_consecutive_skips_cfg), 1)
            if max_consecutive_skips_cfg is not None
            else max(min(int(self.max_training_steps), 100), 10)
        )
        consecutive_skipped_steps = 0
        current_step = int(jax.device_get(state.step))
        initial_train_iter = train_iter

        try:
            reuse_span_fn = getattr(self, "_generation_reuse_span", None)
            has_stateful_reuse = callable(reuse_span_fn) and int(reuse_span_fn() or 1) > 1
            if bool(getattr(self.arguments, "dataloader_prefetch", False)) and has_stateful_reuse:
                logger.info(
                    "Disabling TrainBatchPrefetcher while stateful rollout-reuse cycling is active "
                    "(reuse_span=%d) to preserve step-to-batch synchronization.",
                    int(reuse_span_fn()),
                )
            if bool(getattr(self.arguments, "dataloader_prefetch", False)) and not has_stateful_reuse:
                if self._has_buckets:
                    for i in sorted(self._bucket_loaders):
                        bucket_prefetchers[i] = TrainBatchPrefetcher(
                            fetch_fn=self._get_next_batch,
                            data_iter=self._bucket_iters[i],
                            dataloader=self._bucket_loaders[i],
                            data_collator=self._bucket_collators[i],
                            worker_count=prefetch_workers,
                            buffer_size=prefetch_buffer,
                        )
                    self._runtime_trace(
                        "train_epoch.prefetch.buckets_enabled", epoch=epoch, num_buckets=len(bucket_prefetchers)
                    )
                else:
                    prefetcher = TrainBatchPrefetcher(
                        fetch_fn=self._get_next_batch,
                        data_iter=train_iter,
                        dataloader=train_dataset,
                        data_collator=data_collator,
                        worker_count=prefetch_workers,
                        buffer_size=prefetch_buffer,
                    )
                    self._runtime_trace(
                        "train_epoch.prefetch.enabled",
                        epoch=epoch,
                        worker_count=prefetch_workers,
                        buffer_size=prefetch_buffer if prefetch_buffer is not None else prefetch_workers,
                    )

            while True:
                with capture_time() as iteration_time:
                    if current_step >= self.max_training_steps or current_step >= epoch_end_step:
                        self._runtime_trace(
                            "train_epoch.break",
                            epoch=epoch,
                            current_step=current_step,
                            max_training_steps=self.max_training_steps,
                            epoch_end_step=epoch_end_step,
                        )
                        break
                    prev_step = current_step
                    step_prefetcher = prefetcher
                    if self._has_buckets:
                        bi = self._bucket_rule.select(current_step)
                        self._bucket_for_step = bi
                        train_dataset = self._bucket_loaders[bi]
                        train_iter = self._bucket_iters[bi]
                        data_collator = self._bucket_collators[bi]
                        step_prefetcher = bucket_prefetchers.get(bi)
                    try:
                        self._runtime_trace("train_step.batch_fetch.begin", epoch=epoch, current_step=current_step)
                        prefetch_wait_time: float | None = None
                        prefetch_producer_time: float | None = None
                        with capture_time() as data_collection_time:
                            if step_prefetcher is None:
                                batch, train_iter = self._get_next_batch(train_iter, train_dataset)
                                if trace_enabled:
                                    self._runtime_trace(
                                        "train_step.batch_fetch.end",
                                        epoch=epoch,
                                        current_step=current_step,
                                        batch=self._runtime_batch_summary(batch),
                                        prefetch=False,
                                    )
                                self._runtime_trace("train_step.collate.begin", epoch=epoch, current_step=current_step)
                                batch = data_collator(batch)
                            else:
                                schedule_next = (
                                    current_step + 1 < self.max_training_steps and current_step + 1 < epoch_end_step
                                )
                                if bucket_prefetchers:
                                    batch, prefetch_wait_time, prefetch_producer_time = step_prefetcher.next(
                                        schedule_next=False
                                    )
                                    if schedule_next:
                                        bucket_prefetchers[self._bucket_rule.select(current_step + 1)].ensure_scheduled()
                                else:
                                    batch, prefetch_wait_time, prefetch_producer_time = step_prefetcher.next(
                                        schedule_next=schedule_next
                                    )
                                train_iter = step_prefetcher.data_iter
                                if trace_enabled:
                                    self._runtime_trace(
                                        "train_step.batch_fetch.end",
                                        epoch=epoch,
                                        current_step=current_step,
                                        batch=self._runtime_batch_summary(batch),
                                        prefetch=True,
                                        prefetch_wait_time=prefetch_wait_time,
                                        prefetch_producer_time=prefetch_producer_time,
                                        prefetch_next_scheduled=schedule_next,
                                    )
                            if trace_enabled:
                                self._runtime_trace(
                                    "train_step.collate.end",
                                    epoch=epoch,
                                    current_step=current_step,
                                    batch=self._runtime_batch_summary(batch),
                                    prefetch=step_prefetcher is not None,
                                )
                            batch = self._apply_pose_to_batch(batch, current_step)
                            batch = self._apply_randomized_yarn_to_batch(batch, current_step)
                            self.model_state = state
                            try:
                                batch = self._apply_process_encoder_to_batch(batch, current_step, state=state)
                            except TypeError as exc:
                                if "state" not in str(exc):
                                    raise
                                batch = self._apply_process_encoder_to_batch(batch, current_step)
                        if self._has_buckets:
                            self._bucket_iters[self._bucket_for_step] = train_iter
                        step_metrics.start_step()
                        self._runtime_trace("train_step.on_step_start.begin", epoch=epoch, current_step=current_step)
                        state = self.on_step_start(state=state, step=current_step)
                        self.model_state = state
                        self._runtime_trace("train_step.on_step_start.end", epoch=epoch, current_step=current_step)
                    except _CONTROL_EXCEPTIONS as exc:
                        self._runtime_trace(
                            "train_step.setup.interrupt",
                            epoch=epoch,
                            current_step=current_step,
                            exc_type=type(exc).__name__,
                            exc=str(exc),
                        )
                        return state, exc, close_prefetcher()

                    def _fetch_extra_train_batch(
                        _step_prefetcher=step_prefetcher,
                        _train_dataset=train_dataset,
                        _data_collator=data_collator,
                        _current_step=current_step,
                        _state=state,
                    ):
                        nonlocal train_iter
                        fetch_raw = getattr(self, "_fetch_fresh_raw_batch", self._get_next_batch)
                        if _step_prefetcher is not None:
                            extra_batch = _step_prefetcher.fetch_unbuffered(fetch_fn=fetch_raw)
                            train_iter = _step_prefetcher.data_iter
                        else:
                            extra_batch, train_iter = fetch_raw(train_iter, _train_dataset)
                            if self._has_buckets:
                                self._bucket_iters[self._bucket_for_step] = train_iter
                            extra_batch = _data_collator(extra_batch)
                        extra_batch = self._apply_pose_to_batch(extra_batch, _current_step)
                        extra_batch = self._apply_randomized_yarn_to_batch(extra_batch, _current_step)
                        try:
                            extra_batch = self._apply_process_encoder_to_batch(
                                extra_batch, _current_step, state=_state
                            )
                        except TypeError as exc:
                            if "state" not in str(exc):
                                raise
                            extra_batch = self._apply_process_encoder_to_batch(extra_batch, _current_step)
                        return extra_batch

                    self._runtime_trace("train_step.execute.begin", epoch=epoch, current_step=current_step)
                    if getattr(self.arguments, "profiler_include_compile", False):
                        self._maybe_start_profiler(current_step)
                    prev_extra_fetch_fn = getattr(self, "_dynamic_sampling_fetch_batch_fn", None)
                    self._dynamic_sampling_fetch_batch_fn = _fetch_extra_train_batch
                    try:
                        with jax.profiler.StepTraceAnnotation("train", step_num=current_step + 1):
                            with self.train_tracker.trace_compilation():
                                with capture_time() as execution_time:
                                    state, metrics, run_exception = self._execute_train_step(state=state, batch=batch)
                                    self.model_state = state
                                    metrics.execution_time = execution_time()
                                    new_step = int(jax.device_get(state.step))
                    finally:
                        self._dynamic_sampling_fetch_batch_fn = prev_extra_fetch_fn
                    step_skipped = new_step == prev_step
                    current_step = new_step
                    self._runtime_trace(
                        "train_step.execute.end",
                        epoch=epoch,
                        current_step=current_step,
                        step_skipped=step_skipped,
                        execution_time=float(execution_time()),
                        run_exception=type(run_exception).__name__ if run_exception is not None else None,
                    )
                    if run_exception is not None:
                        self._runtime_trace(
                            "train_step.execute.run_exception",
                            epoch=epoch,
                            current_step=current_step,
                            exc_type=type(run_exception).__name__,
                            exc=str(run_exception),
                        )
                        return state, run_exception, close_prefetcher()
                    self._maybe_start_profiler(current_step)
                    self._maybe_stop_profiler(current_step)
                    try:
                        self._runtime_trace("train_step.host_metrics.begin", epoch=epoch, current_step=current_step)
                        loss_value = self._metric_scalar_to_float(metrics.loss)
                        metrics = self.apply_training_hooks(metrics=metrics, loss_value=loss_value)
                        if step_skipped:
                            on_step_skipped = getattr(self, "on_step_skipped", None)
                            if callable(on_step_skipped):
                                state, metrics = on_step_skipped(state=state, metrics=metrics, step=current_step)
                                self.model_state = state
                            other_metrics = getattr(metrics, "other_metrics", None) or {}
                            off_policy_skipped_raw = other_metrics.get("off_policy/step_skipped")
                            off_policy_skipped = (
                                off_policy_skipped_raw is not None
                                and self._metric_scalar_to_float(off_policy_skipped_raw) > 0.0
                            )
                            skip_log_metrics = {
                                k: self._metric_scalar_to_float(v)
                                for k, v in other_metrics.items()
                                if isinstance(k, str) and k.startswith("off_policy/")
                            }
                            if skip_log_metrics:
                                self.log_metrics(
                                    metrics=skip_log_metrics,
                                    pbar=pbar,
                                    step=current_step,
                                    mode="train",
                                    update_progress=False,
                                )
                            if self._should_save_tpu_preemption_checkpoint(current_step):
                                if jax.process_index() == 0 or self.arguments.log_all_workers:
                                    logger.warning(
                                        f"TPU preemption sync point reached at step {current_step}. "
                                        "Saving coordinated checkpoint."
                                    )
                                self._save_tpu_preemption_checkpoint(state=state, step=current_step)
                                return state, EasyDeLPreemptionSignal("TPU preemption checkpoint saved"), close_prefetcher()
                            check_eyvan_reclaim = getattr(self, "_should_save_eyvan_reclaim_checkpoint", None)
                            if callable(check_eyvan_reclaim):
                                eyvan_notice = check_eyvan_reclaim(current_step)
                                if eyvan_notice is not None:
                                    handle_reclaim = getattr(self, "_handle_eyvan_reclaim_preemption", None)
                                    reclaim_signal = (
                                        handle_reclaim(state=state, step=current_step, notice=eyvan_notice)
                                        if callable(handle_reclaim)
                                        else EasyDeLPreemptionSignal("Eyvan reclaim requested")
                                    )
                                    return state, reclaim_signal, close_prefetcher()
                            consecutive_skipped_steps += 1
                            skip_reason = "off-policy gated" if off_policy_skipped else "non-finite"
                            logger.warning(
                                "Skipping %s optimizer update at step %d (consecutive skipped updates: %d/%d).",
                                skip_reason,
                                current_step,
                                consecutive_skipped_steps,
                                max_consecutive_skips,
                            )
                            if consecutive_skipped_steps >= max_consecutive_skips:
                                raise EasyDeLBreakRequest(
                                    f"Aborting training after {consecutive_skipped_steps} consecutive skipped "
                                    f"{skip_reason} updates at step {current_step}."
                                )
                            continue
                        consecutive_skipped_steps = 0
                        mean_loss, mean_accuracy = metrics_tracker.update(
                            loss=loss_value,
                            accuracy=metrics.accuracy,
                            step=current_step,
                        )
                        if getattr(metrics, "learning_rate", None) is not None:
                            step_lr = self._metric_scalar_to_float(metrics.learning_rate)
                        elif self.scheduler is not None:
                            step_lr = self.scheduler(prev_step)
                        else:
                            step_lr = self.arguments.learning_rate
                        step_batch_size = self.training_batch_size
                        step_seq_length = (
                            getattr(self, "_last_dynamic_bucket_seq_length", None) or self.arguments.max_length
                        )
                        if self._has_buckets:
                            buckets = getattr(self, "_buckets", None)
                            if buckets and 0 <= self._bucket_for_step < len(buckets):
                                active_bucket = buckets[self._bucket_for_step]
                                if active_bucket.total_batch_size is not None:
                                    step_batch_size = active_bucket.total_batch_size
                                step_seq_length = active_bucket.max_length
                        train_metrics = step_metrics.calculate(
                            metrics=metrics,
                            current_step=current_step,
                            learning_rate=step_lr,
                            epoch=epoch,
                            epoch_progress=min(max((current_step - epoch_start_step) / epoch_total_steps, 0.0), 1.0),
                            flops_per_token=self._backward_flops_per_token,
                            extra_flops_per_token=self._extra_backward_flops_per_token,
                            batch_size=step_batch_size,
                            seq_length=step_seq_length,
                            mean_loss=mean_loss,
                            mean_accuracy=mean_accuracy,
                            mode="train",
                        )
                        train_metrics["performance/data_collection_time"] = float(data_collection_time())
                        if prefetch_wait_time is not None:
                            train_metrics["performance/data_prefetch_wait_time"] = float(prefetch_wait_time)
                        if prefetch_producer_time is not None:
                            train_metrics["performance/data_prefetch_producer_time"] = float(prefetch_producer_time)
                        if step_prefetcher is not None:
                            if step_prefetcher.last_fetch_seconds is not None:
                                train_metrics["performance/data_fetch_time"] = float(step_prefetcher.last_fetch_seconds)
                            if step_prefetcher.last_collate_seconds is not None:
                                train_metrics["performance/data_collate_time"] = float(
                                    step_prefetcher.last_collate_seconds
                                )
                        for attr, metric in (
                            ("_last_step_preprocess_seconds", "performance/step_preprocess_time"),
                            ("_last_step_put_dispatch_seconds", "performance/step_put_dispatch_time"),
                            ("_last_step_device_sync_seconds", "performance/step_device_sync_time"),
                        ):
                            value = getattr(self, attr, None)
                            if value is not None:
                                train_metrics[metric] = float(value)
                        train_step_time = train_metrics.get("performance/train_step_time")
                        if train_step_time is not None:
                            remaining_seconds = max(self.max_training_steps - current_step, 0) * float(train_step_time)
                            train_metrics["performance/remaining_minutes"] = remaining_seconds / 60.0
                            train_metrics["performance/remaining_hours"] = remaining_seconds / 3600.0
                        state, metrics = self.on_step_end(state=state, metrics=metrics, step=current_step)
                        self.model_state = state
                        with capture_time() as logging_time:
                            self.log_metrics(metrics=train_metrics, pbar=pbar, step=current_step, mode="train")
                        if self._should_save_tpu_preemption_checkpoint(current_step):
                            if jax.process_index() == 0 or self.arguments.log_all_workers:
                                logger.warning(
                                    f"TPU preemption sync point reached at step {current_step}. "
                                    "Saving coordinated checkpoint."
                                )
                            self._save_tpu_preemption_checkpoint(state=state, step=current_step)
                            return state, EasyDeLPreemptionSignal("TPU preemption checkpoint saved"), close_prefetcher()
                        check_eyvan_reclaim = getattr(self, "_should_save_eyvan_reclaim_checkpoint", None)
                        if callable(check_eyvan_reclaim):
                            eyvan_notice = check_eyvan_reclaim(current_step)
                            if eyvan_notice is not None:
                                handle_reclaim = getattr(self, "_handle_eyvan_reclaim_preemption", None)
                                reclaim_signal = (
                                    handle_reclaim(state=state, step=current_step, notice=eyvan_notice)
                                    if callable(handle_reclaim)
                                    else EasyDeLPreemptionSignal("Eyvan reclaim requested")
                                )
                                return state, reclaim_signal, close_prefetcher()
                        with capture_time() as weight_distribution_time:
                            self.log_weight_distribution(state=state, step=current_step)
                        with capture_time() as watchers_time:
                            self.log_watchers(state=state, step=current_step)
                        with capture_time() as generation_time:
                            try:
                                self.maybe_generate(state=state, step=current_step, metrics=metrics)
                            except Exception as exc:  # pragma: no cover - preview must not interrupt training
                                logger.warning(f"Preview generation hook failed: {exc}")
                        with capture_time() as benchmark_time:
                            try:
                                self.maybe_benchmark(state=state, step=current_step)
                            except Exception as exc:  # pragma: no cover - benchmarks must not interrupt training
                                logger.warning(f"Benchmark hook failed: {exc}")
                        with capture_time() as checkpoint_time:
                            self._save_checkpoint_for_step(
                                state=state,
                                step=current_step,
                                merge_lora_before_save=self.arguments.merge_lora_before_save,
                            )
                        with capture_time() as evaluation_time:
                            if self._should_run_evaluation(current_step):
                                for _ in self.eval(model_state=state):
                                    ...
                        self.log_metrics(
                            metrics={
                                "performance/logging_time": float(logging_time()),
                                "performance/weight_distribution_time": float(weight_distribution_time()),
                                "performance/watchers_time": float(watchers_time()),
                                "performance/generation_time": float(generation_time()),
                                "performance/benchmark_time": float(benchmark_time()),
                                "performance/checkpoint_time": float(checkpoint_time()),
                                "performance/evaluation_time": float(evaluation_time()),
                                "performance/iteration_time": float(iteration_time()),
                            },
                            pbar=pbar,
                            step=current_step,
                            mode="train",
                            update_progress=False,
                        )
                        if self._profiler_should_block_until_ready():
                            self._runtime_trace(
                                "train_step.profiler_block.begin", epoch=epoch, current_step=current_step
                            )
                            state, metrics = jax.block_until_ready((state, metrics))
                            self._runtime_trace("train_step.profiler_block.end", epoch=epoch, current_step=current_step)
                        self._runtime_trace("train_step.host_metrics.end", epoch=epoch, current_step=current_step)
                    except (*_CONTROL_EXCEPTIONS, TypeError) as exc:
                        tag = "type_error" if isinstance(exc, TypeError) else "interrupt"
                        self._runtime_trace(
                            f"train_step.host_metrics.{tag}",
                            epoch=epoch,
                            current_step=current_step,
                            exc_type=type(exc).__name__,
                            exc=str(exc),
                        )
                        return state, exc, close_prefetcher()
                    if run_exception is not None:
                        break
        except BaseException:
            close_prefetcher()
            if not self._has_buckets and train_iter is not initial_train_iter:
                BaseTrainer._close_iterator(train_iter)
            raise
        finally:
            close_prefetcher()
        self._runtime_trace(
            "train_epoch.end",
            epoch=epoch,
            final_step=current_step,
            run_exception=type(run_exception).__name__ if run_exception is not None else None,
        )
        return state, run_exception, train_iter

    def _eval_epoch(
        self,
        state: EasyDeLState,
        eval_dataset,
        eval_iter,
        metrics_tracker: MetricsTracker,
        step_metrics: StepMetrics,
        pbar: BaseProgressBar,
    ):
        """Execute one evaluation epoch, yielding per-step metric dicts and logging a summary."""
        try:
            if eval_dataset is None:
                raise ValueError("Make sure to pass eval dataset to trainer or set `do_eval` to `False`.")
            data_collator = self.data_collator or _identity_collator
            global_step = int(jax.device_get(state.step))
            final_eval_metrics = None
            summary_metric_sums: dict[str, float] = {}
            summary_metric_counts: dict[str, int] = {}
            summary_metrics_helper = (
                step_metrics
                if hasattr(step_metrics, "accumulate_summary_metric") and hasattr(step_metrics, "summarize_metrics")
                else StepMetrics(self.arguments)
            )

            for current_step in range(1, self.max_evaluation_steps + 1):
                try:
                    with capture_time() as data_collection_time:
                        batch, eval_iter = self._get_next_batch(eval_iter, eval_dataset)
                        batch = data_collator(batch)
                    step_metrics.start_step()
                    with self.evalu_tracker.trace_compilation():
                        with capture_time() as execution_time:
                            metrics = self._execute_eval_step(state, batch)
                            metrics.execution_time = execution_time()
                    mean_loss, mean_accuracy = metrics_tracker.update(metrics.loss, metrics.accuracy, current_step)
                    eval_metrics = step_metrics.calculate(
                        metrics=metrics,
                        current_step=current_step,
                        learning_rate=0.000,
                        epoch=0,
                        epoch_progress=None,
                        flops_per_token=self._forward_flops_per_token,
                        extra_flops_per_token=self._extra_forward_flops_per_token,
                        batch_size=self.evaluation_batch_size,
                        seq_length=self.arguments.max_length,
                        mean_loss=mean_loss,
                        mean_accuracy=mean_accuracy,
                        mode="eval",
                    )
                    eval_metrics["performance/eval/data_collection_time"] = float(data_collection_time())
                    for metric_name, metric_value in eval_metrics.items():
                        summary_metrics_helper.accumulate_summary_metric(
                            summary_metric_sums=summary_metric_sums,
                            summary_metric_counts=summary_metric_counts,
                            metric_name=metric_name,
                            metric_value=metric_value,
                            mode="eval",
                        )
                    self.log_metrics(
                        metrics=eval_metrics,
                        pbar=pbar,
                        step=current_step,
                        mode="eval",
                        log_to_backends=False,
                    )
                    final_eval_metrics = eval_metrics
                    yield eval_metrics
                except (KeyboardInterrupt, EasyDeLTimerError, EasyDeLBreakRequest):
                    break
            if final_eval_metrics is not None:
                summary_eval_metrics = summary_metrics_helper.summarize_metrics(
                    last_metrics=final_eval_metrics,
                    summary_metric_sums=summary_metric_sums,
                    summary_metric_counts=summary_metric_counts,
                    mode="eval",
                )
                self.log_metrics(
                    metrics=summary_eval_metrics,
                    pbar=pbar,
                    step=global_step,
                    mode="eval",
                    update_progress=False,
                    force_report=True,
                )
                record_eval_summary = getattr(self, "_record_eyvan_eval_summary", None)
                if callable(record_eval_summary):
                    record_eval_summary(summary_eval_metrics)
        finally:
            BaseTrainer._close_iterator(eval_iter)

    def _execute_eval_step(self, state, batch) -> LossMetrics:
        """Run one evaluation step (preprocess + compiled eval forward + merge aux info)."""
        batch, informations = self._preprocess_batch_input(state=state, batch=batch, is_train=False)
        if not self._has_buckets:
            batch = self.bucket_training_batch(batch, is_train=False)
        eval_state = self._eval_state_for_compiled_step(state)
        metrics = self.sharded_evaluation_step_function(
            eval_state,
            batch,
            *self._eval_shared_fn_extra_args,
            *self._eval_shared_fn_static_args,
        )
        if informations:
            if metrics.other_metrics is not None:
                informations.update(metrics.other_metrics)
            metrics = metrics.replace(other_metrics=informations)
        return metrics

    def _append_host_phase_log(self) -> None:
        """Append this host's step-phase timings to ``arguments.host_phase_log_path``."""
        path = self.arguments.host_phase_log_path
        if not path:
            return
        record = (
            _json.dumps(
                {
                    "t": round(_time.time(), 3),
                    "proc": int(jax.process_index()),
                    "put": round(getattr(self, "_last_step_put_dispatch_seconds", -1.0), 3),
                    "dev": round(getattr(self, "_last_step_device_sync_seconds", -1.0), 3),
                    "pre": round(getattr(self, "_last_step_preprocess_seconds", -1.0), 3),
                }
            )
            + "\n"
        )
        try:
            log_path = ePath(path)
            if isinstance(log_path, LocalPath):
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.path.open("a", encoding="utf-8") as stream:
                    stream.write(record)
            else:
                chunk = log_path / f"{_time.time_ns():020d}-{uuid.uuid4().hex}.jsonl"
                chunk.write_text(record)
        except Exception:
            logger.warning("Could not append host phase timings to %s", path, exc_info=True)

    def _execute_train_step(
        self,
        state,
        batch,
    ) -> tuple[EasyDeLState, LossMetrics, BaseException | None]:
        """Execute a single training step with preprocessing, dispatch, pruning, and OOM diagnostics."""
        if self.pruning_module is not None:
            state = state.replace(graphstate=self.pruning_module.pre_forward_update(state.graphstate, state.opt_state))
        metrics = LossMetrics()
        try:
            trace_enabled = _runtime_trace_enabled()
            if trace_enabled:
                self._runtime_trace("execute_train_step.preprocess.begin", batch=self._runtime_batch_summary(batch))
            with capture_time() as _preprocess_time:
                batch, informations = self._preprocess_batch_input(state=state, batch=batch, is_train=True)
            self._last_step_preprocess_seconds = float(_preprocess_time())
            self._last_dynamic_bucket_seq_length = None
            if not self._has_buckets:
                batch = self.bucket_training_batch(batch, is_train=True)
            if trace_enabled:
                self._runtime_trace(
                    "execute_train_step.preprocess.end",
                    batch=self._runtime_batch_summary(batch),
                    information_keys=tuple(informations.keys()) if isinstance(informations, dict) else None,
                )

            self._runtime_trace("execute_train_step.compiled_call.begin")
            sync_device_for_host_log = bool(getattr(self.arguments, "host_phase_log_path", None))
            base_graphdef = state.graphdef if self._has_buckets else None
            with capture_time() as _put_dispatch_time:
                if self._has_buckets:
                    bi = self._bucket_for_step
                    bucket_state = state.replace(graphdef=self._bucket_graphdefs[bi])
                    _result = self._bucket_step_fns[bi](
                        bucket_state,
                        batch,
                        *self._bucket_extra_args[bi],
                        *self._bucket_static_args[bi],
                    )
                else:
                    _result = self._dispatch_train_step(state, batch)
            self._last_step_put_dispatch_seconds = float(_put_dispatch_time())
            if sync_device_for_host_log:
                with capture_time() as _device_sync_time:
                    state, metrics = jax.block_until_ready(_result)
                self._last_step_device_sync_seconds = float(_device_sync_time())
                self._append_host_phase_log()
            else:
                state, metrics = _result
                self._last_step_device_sync_seconds = None
            if base_graphdef is not None:
                state = state.replace(graphdef=base_graphdef)
            if trace_enabled:
                self._runtime_trace(
                    "execute_train_step.compiled_call.end",
                    step=int(jax.device_get(state.step)),
                    metrics_type=type(metrics).__name__,
                )

            if informations:
                if metrics.other_metrics is not None:
                    informations.update(metrics.other_metrics)
                metrics = metrics.replace(other_metrics=informations)

            if self.pruning_module is not None:
                state = state.replace(
                    graphstate=self.pruning_module.post_gradient_update(state.graphstate, state.opt_state)
                )
            return state, metrics, None
        except (*_CONTROL_EXCEPTIONS, TypeError) as run_exception:
            self._runtime_trace(
                "execute_train_step.control_exception",
                exc_type=type(run_exception).__name__,
                exc=str(run_exception),
            )
            return state, metrics, run_exception
        except Exception as run_exception:
            self._runtime_trace(
                "execute_train_step.exception",
                exc_type=type(run_exception).__name__,
                exc=str(run_exception),
            )
            if self._is_memory_oom_exception(run_exception):
                annotated_exception = self._augment_memory_oom_exception(run_exception)
                logger.error(str(annotated_exception))
                return state, metrics, annotated_exception
            raise

    def _dispatch_train_step(self, state, batch):
        """Dispatch one optimizer step without blocking (or via execution-mode grad accumulation)."""
        execution_accumulation = getattr(self, "_execution_accumulation", None)
        if execution_accumulation is not None:
            return execution_accumulation.run(
                state, batch, tuple(self._train_shared_fn_extra_args), tuple(self._train_shared_fn_static_args)
            )
        return self.sharded_training_step_function(
            state,
            batch,
            *self._train_shared_fn_extra_args,
            *self._train_shared_fn_static_args,
        )

    def _finalize_training(self, output, run_exception):
        """Run optional final evaluation, record Eyvan terminal status, and call :meth:`finish`."""
        eval_exception: BaseException | None = None
        last_eval_step_metrics = None
        try:
            if run_exception is None and self.arguments.do_eval:
                for eval_step_metrics in self.eval(output.state):
                    if isinstance(eval_step_metrics, dict):
                        last_eval_step_metrics = eval_step_metrics
        except BaseException as exc:
            eval_exception = exc
            self._eyvan_finish_status = "aborted" if isinstance(exc, KeyboardInterrupt) else "failed"
            raise
        finally:
            if eval_exception is None:
                if run_exception is None:
                    self._eyvan_finish_status = "finished"
                elif isinstance(run_exception, _CONTROL_EXCEPTIONS):
                    self._eyvan_finish_status = "aborted"
                else:
                    self._eyvan_finish_status = "failed"
            record_final_summary = getattr(self, "_record_eyvan_final_summary", None)
            if callable(record_final_summary):
                record_final_summary(
                    output=output,
                    final_eval_metrics=getattr(self, "_last_eval_summary_metrics", None) or last_eval_step_metrics,
                    run_exception=eval_exception or run_exception,
                )
            self.finish()
        return output

    def train(self) -> TrainerOutput:
        """Execute the full training pipeline from startup hooks to finalization."""
        self._runtime_trace("train.begin")
        finalized = False
        caught_exc: BaseException | None = None
        try:
            install_preemption = getattr(self, "_install_eyvan_preemption_handler", None)
            if callable(install_preemption):
                install_preemption()
            self._runtime_trace("train.start_training_hook.begin")
            self.start_training_hook()
            self._ensure_eyvan_run()
            self._runtime_trace("train.start_training_hook.end")
            metrics_tracker = MetricsTracker()
            step_metrics = StepMetrics(self.arguments)
            self._runtime_trace("train.setup_initial_metrics.begin")
            self._setup_initial_metrics(self.model_state)
            self._runtime_trace("train.setup_initial_metrics.end")
            output, run_exception = self._run_training_loop(
                state=self.model_state,
                metrics_tracker=metrics_tracker,
                step_metrics=step_metrics,
            )
            self._runtime_trace(
                "train.finalize.begin",
                run_exception=type(run_exception).__name__ if run_exception is not None else None,
            )
            try:
                output = self._finalize_training(output, run_exception)
            finally:
                finalized = True
            self._runtime_trace("train.end")
            return output
        except BaseException as exc:
            caught_exc = exc
            self._eyvan_finish_status = "aborted" if isinstance(exc, KeyboardInterrupt) else "failed"
            self._runtime_trace("train.exception", exc_type=type(exc).__name__, exc=str(exc))
            raise
        finally:
            try:
                if not finalized:
                    if caught_exc is not None:
                        record_final_summary = getattr(self, "_record_eyvan_final_summary", None)
                        if callable(record_final_summary):
                            record_final_summary(output=None, run_exception=caught_exc)
                    self.finish()
            finally:
                uninstall_preemption = getattr(self, "_uninstall_eyvan_preemption_handler", None)
                if callable(uninstall_preemption):
                    uninstall_preemption()

    def eval(self, model_state: EasyDeLState) -> collections.abc.Iterator[dict]:
        """Evaluate ``model_state`` on the evaluation dataset, yielding per-step metric dicts."""
        self.start_evaluation_hook()
        yield from self._run_evaluation(
            state=model_state,
            metrics_tracker=MetricsTracker(),
            step_metrics=StepMetrics(self.arguments),
        )
