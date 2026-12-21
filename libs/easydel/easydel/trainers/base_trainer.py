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
"""Base trainer implementation for EasyDeL.

Provides :class:`BaseTrainer`, the common foundation that every concrete
trainer inherits from. Cohesive host-side concerns (checkpointing/preemption,
data/bucketing, generation/rollout/benchmarks, and telemetry/profiling) are
factored into :mod:`easydel.trainers._services` while preserving the full
``BaseTrainer`` public and protected API.
"""

from __future__ import annotations

import collections.abc
import faulthandler
import logging
import os
import pprint
import sys
import time
import typing as tp
from abc import abstractmethod
from functools import cached_property

import contextlib2
import jax
import numpy as np
from eformer.loggings import get_logger
from eformer.paths import ePath, ePathLike  # noqa: F401
from jax import numpy as jnp
from jax._src.stages import Compiled
from jax.sharding import NamedSharding
from transformers import GenerationConfig, ProcessorMixin  # noqa: F401
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from easydel.data.core.protocols import ShardedDataSource
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.elarge.benchmarking import run_lm_eval_with_esurge  # noqa: F401
from easydel.infra.errors import EasyDeLBreakRequest, EasyDeLPreemptionSignal, EasyDeLTimerError  # noqa: F401
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import CompilationTracker
from easydel.trainers.process_encoder import EncoderProcessor, validate_process_encoder  # noqa: F401
from easydel.utils import Timers, is_remote_path  # noqa: F401
from easydel.utils.lazy_import import is_package_available  # noqa: F401
from easydel.utils.traversals import specs_to_name_sharding

from . import fused_optimizers as _fused_optimizers  # noqa: F401  registers fused_adamw/fused_lion/fused_rmsprop
from ._reward_sideband import is_reward_sideband
from ._services import checkpoint as _checkpoint
from ._services import data as _data
from ._services import generation as _generation
from ._services import telemetry as _telemetry
from ._services.checkpoint import DEFAULT_ARGS_JSON_NAME  # noqa: F401
from ._services.data import (
    _SOURCE_SHUFFLE_BUFFER_ROWS,  # noqa: F401
    _iter_sharded_source_from_example_offset,  # noqa: F401
    _iter_sharded_source_from_start,  # noqa: F401
    _ReiterableDataLoader,
    _ResolvedStepCount,  # noqa: F401
)
from ._services.generation import GenerationResults  # noqa: F401
from .buckets import BucketRule, TrainingBucket
from .eyvan_tracker import EyvanTracker, TrackedEpisode, close_eyvan_run
from .trainer_protocol import (
    BaseTrainerProtocol,
    TrainerConfigureDataloaderOutput,
    TrainerConfigureFunctionOutput,
    TrainerConfigureModelOutput,
    TrainerOutput,  # noqa: F401
)
from .training_configurations import MetricsType, TrainingArguments
from .training_utils import filter_kwargs_for_callable

try:
    import wandb
except ImportError:
    wandb = None

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.transforms.base import Transform

logger = get_logger(__name__)
log_debug_maybe = logger.debug


_DEFAULT_ATTRS: tuple[tuple[str, tp.Any], ...] = (
    ("timer", None),
    ("wandb_runtime", None),
    ("eyvan_run", None),
    ("_eyvan_finish_status", None),
    ("dataloader_train", None),
    ("dataloader_eval", None),
    ("max_training_steps", None),
    ("max_evaluation_steps", None),
    ("_train_dataset_num_examples", None),
    ("_train_dataset_num_examples_exact", False),
    ("_train_dataset_size_source_label", "unknown"),
    ("_train_dataset_steps_auto_discovered", False),
    ("_train_dataset_steps_auto_clamped", False),
    ("_eval_dataset_num_examples", None),
    ("_eval_dataset_num_examples_exact", False),
    ("_eval_dataset_size_source_label", "unknown"),
    ("_eval_dataset_steps_auto_discovered", False),
    ("_eval_dataset_steps_auto_clamped", False),
    ("scheduler", None),
    ("tx", None),
    ("_extra_forward_flops_per_token", 0),
    ("_extra_backward_flops_per_token", 0),
    ("checkpoint_manager", None),
    ("_preemption_checkpoint_path", None),
    ("_tpu_preemption_sync_available", None),
    ("_eyvan_reclaim_multihost_sync_available", None),
    ("_eyvan_reclaim_notice", None),
    ("_eyvan_resumed_from_checkpoint", None),
    ("_model", None),
    ("config", None),
    ("state_shardings", None),
    ("model_state", None),
    ("_eval_graphdef", None),
    ("_training_time_start", None),
    ("_evaluation_time_start", None),
    ("sharded_training_step_function", None),
    ("sharded_evaluation_step_function", None),
    ("_profiler_started", False),
    ("_profiler_active", False),
    ("_train_shared_fn_static_args_", ()),
    ("_eval_shared_fn_static_args_", ()),
    ("_eval_shared_fn_extra_args_", ()),
    ("generate_function", None),
    ("generate_function_with_model_kwargs", None),
    ("preview_log_table", None),
    ("training_generation_log_table", None),
    ("benchmark_log_table", None),
)


def _alias_prop(attr: str) -> property:
    return property(lambda self: getattr(self, attr), lambda self, val: setattr(self, attr, val))


def _tracker_prop(attr: str, caster: tp.Callable[[tp.Any], tp.Any]) -> property:
    return property(
        lambda self: getattr(self.tracker, attr),
        lambda self, val: setattr(self.tracker, attr, caster(val)),
    )


class BaseTrainer(BaseTrainerProtocol):
    """Base trainer class implementing core training functionality for EasyDeL models."""

    supports_async_rollout: tp.ClassVar[bool] = False
    supports_local_data_lane_batch: tp.ClassVar[bool] = True
    arguments: TrainingArguments | None
    model_state: EasyDeLState | None
    _train_source: ShardedDataSource | None
    _eval_source: ShardedDataSource | None
    supports_sequence_packing: tp.ClassVar[bool] = True

    def _optimizer_steps_per_batch(self) -> int:
        """Return how many optimizer steps one raw training batch advances on average."""
        return 1

    # Class-level fallbacks for partially constructed instances (``object.__new__(Trainer)``).
    _has_buckets = False
    _user_data_collator = False
    _encoder_processor = None
    _data_lane_resume_cursor = None
    consumes_assistant_only_carriers: tp.ClassVar[bool] = False
    _RUNTIME_MODEL_OVERRIDE_STATE_ATTRS: tp.ClassVar[frozenset[str]] = frozenset(
        {"model_state", "reference_state", "ref_state", "teacher_state"}
    )
    _WANDB_TABLE_MAX_ROWS: tp.ClassVar[int] = 1024
    _WANDB_TABLE_MAX_INCREMENTS: tp.ClassVar[int] = 50

    def __setattr__(self, name: str, value: tp.Any) -> None:
        """Set an attribute, applying runtime model config overrides for state attributes."""
        object.__setattr__(self, name, value)
        if name not in self._RUNTIME_MODEL_OVERRIDE_STATE_ATTRS or value is None:
            return
        arguments = self.__dict__.get("arguments")
        if arguments is not None:
            self._apply_runtime_model_config_overrides_to_state(value, arguments)

    def _runtime_trace(self, event: str, **details: tp.Any) -> None:
        """Emit a runtime breadcrumb at DEBUG level."""
        is_debug_enabled = getattr(logger, "isEnabledFor", None)
        if callable(is_debug_enabled) and not is_debug_enabled(logging.DEBUG):
            return
        try:
            detail_parts = []
            for key, value in details.items():
                if value is None:
                    continue
                text = repr(value)
                if len(text) > 500:
                    text = text[:497] + "..."
                detail_parts.append(f"{key}={text}")
            detail_text = " ".join(detail_parts)
            logger.debug(
                "(EasyDeLRuntimeTrace pid=%d time=%.6f trainer=%s event=%s%s)",
                os.getpid(),
                time.time(),
                self.__class__.__name__,
                event,
                f" {detail_text}" if detail_text else "",
            )
        except Exception:
            pass

    def _runtime_batch_summary(self, batch: tp.Any) -> str:
        """Return a small, safe summary of a batch without materializing values."""
        try:
            if isinstance(batch, collections.abc.Mapping):
                items = list(batch.items())
                pieces = [
                    f"{k}:shape={getattr(v, 'shape', None)},dtype={getattr(v, 'dtype', None)},type={type(v).__name__}"
                    for k, v in items[:12]
                ]
                if len(items) > 12:
                    pieces.append(f"...+{len(items) - 12} keys")
                return "{" + ", ".join(pieces) + "}"
            return (
                f"type={type(batch).__name__},shape={getattr(batch, 'shape', None)},"
                f"dtype={getattr(batch, 'dtype', None)}"
            )
        except Exception as exc:
            return f"<batch-summary-error {type(exc).__name__}: {exc}>"

    def __init__(
        self,
        arguments: TrainingArguments | None = None,
        model_state: EasyDeLState | None = None,
        model: tp.type[EasyDeLBaseModule] | None = None,
        dataset_train: Dataset | IterableDataset | ShardedDataSource | None = None,
        dataset_eval: Dataset | IterableDataset | ShardedDataSource | None = None,
        data_collator: tp.Callable | None = None,
        finetune: bool = True,
        processing_class: PreTrainedTokenizerBase | None = None,
        buckets: list[TrainingBucket] | None = None,
        bucket_rule: BucketRule | None = None,
        bucket_datasets: list | None = None,
        callbacks: collections.abc.Sequence[tp.Any] | None = None,
        hub_model_id: str | None = None,
        hub_kwargs: dict[str, tp.Any] | None = None,
        **deprecated_kwargs,
    ):
        """Initialize the BaseTrainer."""
        try:
            faulthandler.enable(file=sys.stderr, all_threads=True)
        except Exception:
            pass
        if deprecated_kwargs:
            logger.warning(
                f"{type(self).__name__} ignored unsupported keyword arguments: {sorted(deprecated_kwargs)}. "
                "They have no effect; check for misspelled or removed trainer arguments."
            )
        self._runtime_trace("__init__.begin")
        if arguments is None:
            raise ValueError("training argument must be passed to Trainers.")
        if getattr(arguments, "frozen_parameters", None) is not None:
            raise ValueError(
                "frozen_parameters regexes are unsupported. Use trainable_selector or pass a state "
                "partitioned with only trainable parameters in graphstate."
            )
        if bool(getattr(arguments, "async_mode", False)) and not self.supports_async_rollout:
            raise ValueError(
                f"{type(self).__name__} does not support `async_mode=True`. "
                "`async_mode=True` is only supported on rollout-capable trainers."
            )
        if model_state is not None and model is not None:
            raise ValueError("Either model or model_state should be passed, not both.")
        if model_state is None and model is None:
            raise ValueError("Either model or model_state should be passed.")
        if model_state is None:
            model_selector = getattr(model, "trainable_selector", "parameters")
            effective_selector = (
                model_selector
                if arguments.trainable_selector == "parameters" and model_selector != "parameters"
                else arguments.trainable_selector
            )
            model_state = model.to_state(trainable_selector=effective_selector)
        if arguments.model_name is None:
            arguments.model_name = getattr(model_state.model, "_model_type", "module")
        self.arguments = arguments
        self.callbacks: list[tp.Any] = []
        self.hub_model_id = hub_model_id
        self.hub_kwargs = dict(hub_kwargs or {})
        self._train_end_callbacks_dispatched = False
        for callback in callbacks or ():
            self.add_callback(callback)
        if getattr(self.arguments, "sequence_packing", False) and not self.supports_sequence_packing:
            logger.warning(
                f"{type(self).__name__} does not support `sequence_packing=True` "
                "(its on-policy / paired-sequence data path is incompatible); ignoring the flag."
            )
            self.arguments.sequence_packing = False

        self._preemption_checkpoint_path = None
        self._last_saved_checkpoint: tuple[int, str] | None = None
        self._tpu_preemption_sync_available = None
        self._eyvan_reclaim_multihost_sync_available = None
        self._eyvan_reclaim_notice = None
        self._eyvan_resumed_from_checkpoint = None

        self._resumed_from_checkpoint = False
        checkpoint_path, resumed_from_eyvan, discovery_failed = self._discover_resume_checkpoint_path()
        if self.arguments.resume_if_possible or resumed_from_eyvan:
            if checkpoint_path is None:
                if not discovery_failed:
                    logger.info("No checkpoints found. Starting fresh training.")
            else:
                logger.info(
                    f"Resuming from Eyvan reclaimed checkpoint: {checkpoint_path}"
                    if resumed_from_eyvan
                    else f"Found latest checkpoint: {checkpoint_path}"
                )
                try:
                    model_ref = model_state.model
                    resumed_state = EasyDeLState.load_state(
                        load_directory=checkpoint_path,
                        dtype=model_ref.dtype,
                        param_dtype=model_ref.param_dtype,
                        precision=model_ref.precision,
                        auto_shard_model=True,
                        partition_axis=model_ref.config.partition_axis,
                        sharding_axis_names=model_ref.config.sharding_axis_names,
                        sharding_axis_dims=model_ref.config.sharding_axis_dims,
                        sharding_dcn_axis_dims=model_ref.config.sharding_dcn_axis_dims,
                        model_task=model_ref.model_task,
                        verbose=True,
                        tx_template=arguments.get_tx_template(),
                        trainable_selector=self._resolve_trainable_selector(model_ref),
                    )
                    actual_step = int(jax.device_get(resumed_state.step))
                    logger.info(f"Successfully resumed from checkpoint at step {actual_step}")
                    self._load_auxiliary_states(checkpoint_path)
                    from .data_lanes import read_lane_cursor

                    self._data_lane_resume_cursor = read_lane_cursor(checkpoint_path, jax.process_index())
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to resume from checkpoint {checkpoint_path} ({type(e).__name__}: {e}). "
                        "Repair it or move it away, or set `resume_if_possible=False` to start fresh."
                    ) from e
                model_state = resumed_state
                self._resumed_from_checkpoint = True
                if resumed_from_eyvan:
                    self._eyvan_resumed_from_checkpoint = str(checkpoint_path)
                try:
                    self._maybe_remove_loaded_checkpoint(checkpoint_path)
                except Exception as e:
                    logger.warning(f"Could not remove loaded checkpoint {checkpoint_path}: {e}")

        if getattr(self.arguments, "disable_dropout", False):
            from .model_loading import disable_state_dropout

            self.model_state = disable_state_dropout(model_state)
        else:
            self.model_state = self._in_training_mode(model_state)
        self._apply_runtime_model_config_overrides()
        self._apply_step_start_point()
        self._model = jax.eval_shape(lambda: self.model_state.model)
        self.dataset_train = dataset_train
        self.dataset_eval = dataset_eval
        self._user_data_collator = data_collator is not None
        self.data_collator = data_collator
        self.finetune = finetune
        self.processing_class = processing_class
        self._pose_image_token_id, self._pose_pad_id = self._setup_pose()
        self._setup_randomized_yarn()

        if self.data_collator is None and getattr(self.arguments, "use_data_collator", True):
            base_collator = self.create_collect_function(
                max_sequence_length=self.arguments.max_length,
                truncation_mode=self.arguments.truncation_mode,
            )

            def _auto_data_collator(batch):
                if not isinstance(batch, (list, tuple)):
                    return batch
                batch_list = list(batch)
                if not batch_list:
                    return batch_list
                try:
                    return base_collator(batch_list)
                except (TypeError, AttributeError):
                    per_example = [base_collator(example) for example in batch_list]
                    stacked = self._stack_per_example_outputs(per_example)
                    return stacked if stacked else batch_list

            self.data_collator = _auto_data_collator

        self._train_source = self._to_sharded_source(dataset_train)
        self._eval_source = self._to_sharded_source(dataset_eval)

        buckets = buckets if buckets is not None else getattr(arguments, "buckets", None)
        bucket_rule = bucket_rule if bucket_rule is not None else getattr(arguments, "bucket_rule", None)
        bucket_datasets = bucket_datasets if bucket_datasets is not None else getattr(arguments, "bucket_datasets", None)
        self._buckets: list[TrainingBucket] = list(buckets) if buckets else []
        self._bucket_rule: BucketRule | None = bucket_rule
        self._has_buckets: bool = bool(self._buckets)
        self._bucket_graphdefs: dict[int, tp.Any] = {}
        self._bucket_step_fns: dict[int, tp.Any] = {}
        self._bucket_extra_args: dict[int, tuple] = {}
        self._bucket_static_args: dict[int, tuple] = {}
        self._bucket_loaders: dict[int, _ReiterableDataLoader] = {}
        self._bucket_iters: dict[int, collections.abc.Iterator] = {}
        self._bucket_collators: dict[int, tp.Callable] = {}
        self._bucket_sources: list = list(bucket_datasets) if bucket_datasets else []
        self._bucket_static_argnums: tuple = (2, 3, 4, 5, 6)
        self._bucket_for_step: int = 0
        if self._has_buckets:
            if bucket_rule is None:
                raise ValueError(
                    "`bucket_rule` must be provided when `buckets` is set; "
                    "pass a BucketRule (e.g. ModBucketRule) selecting the active bucket per step."
                )
            logger.info(
                "Training buckets enabled: %d bucket(s) %s with rule %r.",
                len(self._buckets),
                [b.name for b in self._buckets],
                bucket_rule,
            )

        pose = getattr(self.arguments, "pose", None)
        if pose is not None and pose.enabled and pose.only_buckets is not None:
            if not self._has_buckets:
                raise ValueError(
                    "pose.only_buckets is set but the trainer has no training buckets configured; "
                    "either configure `buckets`/`bucket_rule` or drop pose.only_buckets."
                )
            out_of_range = [b for b in pose.only_buckets if b >= len(self._buckets)]
            if out_of_range:
                raise ValueError(
                    f"pose.only_buckets {out_of_range} out of range for {len(self._buckets)} configured bucket(s)."
                )
        ryarn = getattr(self.arguments, "randomized_yarn", None)
        if ryarn is not None and ryarn.enabled and ryarn.only_buckets is not None:
            if not self._has_buckets or any(b >= len(self._buckets) for b in ryarn.only_buckets):
                raise ValueError(
                    f"randomized_yarn.only_buckets {ryarn.only_buckets} does not match the configured training buckets."
                )

        self._encoder_processor = self._setup_process_encoder()
        self._apply_preprocess_transforms()
        self._initialize_attributes()
        self.initialize_trainer_utils()
        self._runtime_trace("__init__.end")

    # ------------------------------------------------------------------
    # Callbacks, state runtime overrides, core properties & hooks
    # ------------------------------------------------------------------

    @staticmethod
    def _stack_per_example_outputs(per_example: list[dict[str, tp.Any]]) -> dict[str, tp.Any]:
        """Stack per-example collator outputs into batched arrays and sideband lists."""
        if not per_example or not all(isinstance(item, dict) for item in per_example):
            return {}
        ordered_keys: dict[str, None] = {}
        for item in per_example:
            for key in item.keys():
                ordered_keys.setdefault(key, None)

        stacked: dict[str, tp.Any] = {}
        for key in ordered_keys:
            values = [item.get(key) for item in per_example]
            if all(v is None for v in values):
                continue
            if key == "tools" or any(v is not None and is_reward_sideband(v) for v in values):
                stacked[key] = values
                continue
            if any(v is None for v in values):
                continue
            try:
                arrays = [jnp.asarray(v) for v in values]
            except Exception:
                continue
            first = arrays[0]
            if (
                getattr(first, "ndim", 0) >= 1
                and first.shape[0] == 1
                and all(getattr(a, "shape", None) == first.shape for a in arrays)
            ):
                stacked[key] = jnp.concatenate(arrays, axis=0)
            else:
                stacked[key] = jnp.stack(arrays, axis=0)
        return stacked

    def add_callback(self, callback: tp.Any) -> tp.Any:
        """Register a lifecycle callback instance (or no-argument class) once by identity."""
        if isinstance(callback, type):
            callback = callback()
        if not any(callable(getattr(callback, event, None)) for event in ("on_save", "on_train_end")):
            raise TypeError("A trainer callback must define on_save or on_train_end.")
        if not hasattr(self, "callbacks"):
            self.callbacks = []
        if not any(existing is callback for existing in self.callbacks):
            self.callbacks.append(callback)
        return callback

    def remove_callback(self, callback: tp.Any) -> None:
        """Unregister a callback instance without affecting other registered callbacks."""
        self.callbacks = [existing for existing in getattr(self, "callbacks", ()) if existing is not callback]

    def _dispatch_callbacks(self, event: str, state: EasyDeLState, **kwargs: tp.Any) -> None:
        """Deliver an event to compatible hooks, propagating callback failures unchanged."""
        payload = {
            "trainer": self,
            "arguments": self.arguments,
            "state": state,
            "policy_state": state,
            "hub_model_id": getattr(self, "hub_model_id", None) or getattr(self.arguments, "hub_model_id", None),
            "hub_kwargs": dict(getattr(self, "hub_kwargs", None) or getattr(self.arguments, "hub_kwargs", None) or {}),
            **kwargs,
        }
        for callback in tuple(getattr(self, "callbacks", ())):
            hook = getattr(callback, event, None)
            if callable(hook):
                hook(**filter_kwargs_for_callable(hook, payload))

    @staticmethod
    def _in_training_mode(state: EasyDeLState) -> EasyDeLState:
        """Return ``state`` with its graph in training mode."""
        import spectrax as spx

        module = state.model
        if getattr(module, "_spx_training", True):
            return state
        return state.replace(graphdef=spx.export(module.train())[0])

    @staticmethod
    def _apply_runtime_model_config_overrides_to_state(state: EasyDeLState | None, arguments: TrainingArguments) -> None:
        """Propagate training argument overrides onto a model state's config."""
        if state is None:
            return
        lmhead_chunksize = getattr(arguments, "lmhead_chunksize", None)
        if lmhead_chunksize is None:
            return
        config = getattr(getattr(state, "model", None), "config", None)
        if config is not None:
            config.lmhead_chunksize = int(lmhead_chunksize)

    def _apply_runtime_model_config_overrides(self) -> None:
        """Apply runtime model config overrides to all tracked model states."""
        self._apply_runtime_model_config_overrides_to_state(self.model_state, self.arguments)
        for attr_name in self._RUNTIME_MODEL_OVERRIDE_STATE_ATTRS - {"model_state"}:
            self._apply_runtime_model_config_overrides_to_state(getattr(self, attr_name, None), self.arguments)

    def _shard_auxiliary_model_states(self) -> None:
        """Shard frozen/helper model states on their own meshes."""
        for attr_name in self._RUNTIME_MODEL_OVERRIDE_STATE_ATTRS - {"model_state"}:
            state = getattr(self, attr_name, None)
            if not isinstance(state, EasyDeLState):
                continue
            mesh = getattr(getattr(state, "model", None), "mesh", None)
            if mesh is not None:
                object.__setattr__(self, attr_name, state.shard_state(mesh=mesh))

    @property
    def model(self):
        return self._model

    @property
    def mesh(self):
        return self.model.mesh

    @mesh.setter
    def mesh(self, val):
        return val

    @property
    def training_batch_size(self):
        return self.arguments.total_batch_size * self.arguments.gradient_accumulation_steps

    @cached_property
    def is_process_zero(self):
        return self.arguments.is_process_zero

    @cached_property
    def is_enable(self):
        return not (self.arguments.process_zero_is_admin and not self.arguments.is_process_zero)

    @property
    def evaluation_batch_size(self):
        return self.arguments.eval_batch_size

    _train_shared_fn_extra_args = _alias_prop("_train_shared_fn_extra_args_")
    _eval_shared_fn_extra_args = _alias_prop("_eval_shared_fn_extra_args_")
    _train_shared_fn_static_args = _alias_prop("_train_shared_fn_static_args_")
    _eval_shared_fn_static_args = _alias_prop("_eval_shared_fn_static_args_")

    @property
    def eval_state_shardings(self):
        """State shardings for the compiled evaluation step."""
        state_shardings = self.state_shardings
        eval_graphdef = getattr(self, "_eval_graphdef", None)
        if eval_graphdef is not None and hasattr(state_shardings, "replace"):
            state_shardings = state_shardings.replace(graphdef=eval_graphdef)
        return state_shardings

    def _eval_state_for_compiled_step(self, state):
        """Swap the eval-override graphdef into ``state`` for a compiled eval call."""
        eval_graphdef = getattr(self, "_eval_graphdef", None)
        return state if eval_graphdef is None else state.replace(graphdef=eval_graphdef)

    @cached_property
    def _pad_token_id(self):
        """Resolve the pad token ID from the processing class or fall back to EOS."""
        proc = self._get_processing_class() if hasattr(self, "_get_processing_class") else self.processing_class
        pad_token_id = None
        if proc is not None:
            if isinstance(proc, ProcessorMixin) or hasattr(proc, "tokenizer"):
                pad_token_id = getattr(getattr(proc, "tokenizer", None), "pad_token_id", None)
            if pad_token_id is None:
                pad_token_id = getattr(proc, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(getattr(self, "config", None), "pad_token_id", None)
        if pad_token_id is not None:
            return pad_token_id
        eos_ids = self._eos_token_id
        if not eos_ids:
            raise ValueError("Generation requires a pad_token_id or an eos_token_id.")
        return eos_ids[0]

    @cached_property
    def _eos_token_id(self) -> list[int]:
        """Collect all unique EOS token IDs from processor and model config."""
        eos_ids: list[int] = []
        proc = self._get_processing_class() if hasattr(self, "_get_processing_class") else self.processing_class
        proc_eos = None
        if proc is not None:
            if isinstance(proc, ProcessorMixin) or hasattr(proc, "tokenizer"):
                proc_eos = getattr(getattr(proc, "tokenizer", None), "eos_token_id", None)
            if proc_eos is None:
                proc_eos = getattr(proc, "eos_token_id", None)
        eos_ids.extend([proc_eos] if isinstance(proc_eos, int) else (proc_eos or []))
        gen_cfg = getattr(self.model, "generation_config", None)
        conf_eos = (
            gen_cfg.eos_token_id if gen_cfg is not None else getattr(getattr(self, "config", None), "eos_token_id", None)
        )
        eos_ids.extend([conf_eos] if isinstance(conf_eos, int) else (conf_eos or []))
        return list(dict.fromkeys(eos_ids))

    def _make_attn_mask(self, arr):
        """Build a causal attention mask that masks positions after the first EOS token."""
        from ._shared.rollout_consistency import match_array_sharding

        seq_len = int(arr.shape[1])
        if seq_len == 0:
            return jnp.zeros_like(arr, dtype=jnp.int32)
        eos_ids = match_array_sharding(arr, np.asarray(self._eos_token_id).reshape(-1))
        is_eos = jnp.isin(arr, eos_ids)
        batch_size = int(is_eos.shape[0])
        positions = match_array_sharding(arr, np.arange(seq_len, dtype=np.int32))[None, :]
        default_len = match_array_sharding(arr, np.full((batch_size,), seq_len, dtype=np.int32))
        first_eos = jnp.where(
            is_eos.any(axis=1),
            jnp.argmax(is_eos.astype(jnp.int32), axis=1),
            default_len,
        )
        return (positions <= first_eos[:, None]).astype(jnp.int32)

    @staticmethod
    def _resolve_generation_seed(arguments: tp.Any) -> int:
        """Return a deterministic generation seed shared across all SPMD hosts."""
        seed = getattr(arguments, "generation_seed", None)
        if seed is None:
            seed = int(getattr(arguments, "shuffle_seed_train", 0) or 0)
        return int(seed)

    def _initialize_attributes(self):
        """Initialize all trainer attributes with default values."""
        for attr_name, default in _DEFAULT_ATTRS:
            setattr(self, attr_name, getattr(self, attr_name, default))
        if self.tracker.wall_start_t is None:
            self.tracker.wall_start_t = time.monotonic()
        self._eyvan_rollout_steps = int(getattr(self, "_eyvan_rollout_steps", 0))
        self._forward_flops_per_token = getattr(
            self,
            "_forward_flops_per_token",
            self.model_state.model.flops_per_token(include_loss=True, include_backward=False),
        )
        self._backward_flops_per_token = getattr(
            self,
            "_backward_flops_per_token",
            self.model_state.model.flops_per_token(include_loss=True, include_backward=True),
        )
        self.pruning_module = self.arguments.pruning_module
        self.memory_monitor = getattr(self.arguments, "memory_monitor", None)
        self.train_tracker = getattr(self, "train_tracker", CompilationTracker())
        self.evalu_tracker = getattr(self, "evalu_tracker", CompilationTracker())
        self._train_shared_fn_extra_args_ = getattr(self, "_train_shared_fn_extra_args", ())
        self.latest_generation_samples = getattr(self, "latest_generation_samples", [])
        self.latest_benchmark_results = getattr(self, "latest_benchmark_results", {})
        rng = getattr(self, "_generation_rng", None)
        if rng is None:
            rng = np.random.default_rng(self._resolve_generation_seed(self.arguments))
        self._generation_rng = rng

    def _initialize_memory_tracking(self):
        """Initialize memory monitoring when ``performance_mode`` is False."""
        if not self.arguments.performance_mode:
            import easydel

            interval = 1.0 if self.arguments.track_memory is True else self.arguments.track_memory
            self.memory_monitor = easydel.utils.analyze_memory.SMPMemoryMonitor(interval)

    def __repr__(self):
        return pprint.pformat(self.__dict__, indent=2)

    __str__ = __repr__

    @staticmethod
    def _close_iterator(iterator: tp.Any) -> None:
        """Best-effort close of a data/prefetch iterator."""
        close_fn = getattr(iterator, "close", None) if iterator is not None else None
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:  # pragma: no cover
                log_debug_maybe(f"Failed to close data iterator: {exc}")

    def _close_rich_progress_bar(self) -> None:
        """Stop and detach any cached Rich Progress display."""
        progress = getattr(self, "_hidden_rich_pbar", None)
        if progress is not None:
            try:
                delattr(self, "_hidden_rich_pbar")
            except AttributeError:
                pass
            stop_fn = getattr(progress, "stop", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception as exc:  # pragma: no cover
                    log_debug_maybe(f"Failed to stop Rich progress bar: {exc}")

    def _close_bucket_iterators(self) -> None:
        """Close and clear all active per-bucket data iterators."""
        bucket_iters = getattr(self, "_bucket_iters", None)
        if isinstance(bucket_iters, dict) and bucket_iters:
            for iterator in list(bucket_iters.values()):
                self._close_iterator(iterator)
            bucket_iters.clear()

    def _teardown_resources(self, *, status: str | None = None) -> None:
        """Release trainer-owned host and device resources."""
        try:
            self._close_rich_progress_bar()
            self._close_bucket_iterators()
            resolved_status = status or getattr(self, "_eyvan_finish_status", None) or "finished"
            self._eyvan_finish_status = None
            args = getattr(self, "arguments", None)
            if args is not None:
                close_tb = getattr(args, "close_tensorboard", None)
                if callable(close_tb):
                    try:
                        close_tb()
                    except Exception as exc:  # pragma: no cover
                        log_debug_maybe(f"Failed to close TensorBoard SummaryWriter: {exc}")
                close_eyvan = getattr(args, "close_eyvan_track", None)
                if callable(close_eyvan):
                    try:
                        close_eyvan(status=resolved_status)
                    except TypeError:
                        try:
                            close_eyvan()
                        except Exception as exc:  # pragma: no cover
                            log_debug_maybe(f"Failed to close Eyvan tracking run: {exc}")
                    except Exception as exc:  # pragma: no cover
                        log_debug_maybe(f"Failed to close Eyvan tracking run: {exc}")
            eyvan_run = self.__dict__.pop("_eyvan_run", None)
            if eyvan_run is not None:
                close_eyvan_run(eyvan_run, status=resolved_status)
            release_fn = getattr(self, "release_generation_runtime", None)
            if callable(release_fn):
                try:
                    release_fn(clear_esurge_compiled_cache=True)
                except Exception as exc:  # pragma: no cover
                    log_debug_maybe(f"Failed to release generation runtime during teardown: {exc}")
            for attr in ("preview_log_table", "benchmark_log_table", "training_generation_log_table"):
                if hasattr(self, attr):
                    setattr(self, attr, None)
                for suffix in ("_increments", "_rows"):
                    if hasattr(self, f"_{attr}{suffix}"):
                        setattr(self, f"_{attr}{suffix}", 0)
        finally:
            self._uninstall_eyvan_preemption_handler()

    def finish(self=None, *, status: str | None = None):
        """Clean up trainer resources and finish any active logging sessions."""
        try:
            if self is not None:
                if status is not None:
                    self._eyvan_finish_status = status
                self._teardown_resources()
            if wandb is not None:
                try:
                    wandb.finish()
                except Exception:
                    ...
        finally:
            uninstall_fn = getattr(self, "_uninstall_eyvan_preemption_handler", None) if self is not None else None
            if callable(uninstall_fn):
                uninstall_fn()
            else:
                _checkpoint.uninstall_eyvan_preemption_handler()

    def on_step_start(self, state: EasyDeLState, step: int) -> EasyDeLState:
        del step
        return state

    def on_step_end(self, state: EasyDeLState, metrics: MetricsType, step: int) -> tuple[EasyDeLState, MetricsType]:
        del step
        return state, metrics

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        is_train: bool,
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Preprocess a batch of input data before feeding to the model."""
        del state, is_train
        batch = self._apply_user_data_collator(batch)
        batch = self._purify_batch(batch)
        if not self.consumes_assistant_only_carriers and isinstance(batch, dict):
            from .assistant_only_mask import SIDEBAND_CARRIER_FIELDS

            for key in SIDEBAND_CARRIER_FIELDS:
                batch.pop(key, None)
        batch = self._apply_model_host_batch_transform(batch)
        return batch, {}

    def _apply_model_host_batch_transform(self, batch: tp.Any) -> tp.Any:
        model = getattr(self, "_model", None)
        hook = getattr(type(model), "host_batch_transform", None) if model is not None else None
        if hook is None or not isinstance(batch, dict):
            return batch
        return hook(model, batch)

    def _apply_user_data_collator(self, batch: tp.Any) -> tp.Any:
        if (
            getattr(self, "_user_data_collator", False)
            and self.data_collator is not None
            and isinstance(batch, (list, tuple))
        ):
            return self.data_collator(batch)
        return batch

    def _resolve_trainable_selector(self, model: tp.Any | None = None) -> tp.Any:
        arg_sel = getattr(self.arguments, "trainable_selector", "parameters")
        if arg_sel == "parameters" and model is not None:
            model_sel = getattr(model, "trainable_selector", "parameters")
            if model_sel != "parameters":
                return model_sel
        return arg_sel

    def _ensure_functions_compiled(self):
        self.compile_aot()

    def _all_gather(self, arr: jax.Array | np.ndarray) -> jax.Array:
        """Gather array from all devices to a single replicated array."""
        target = replicated_named_sharding(self.model.mesh)
        if isinstance(arr, jax.Array):
            current = getattr(arr, "sharding", None)
            if isinstance(current, NamedSharding) and current.is_equivalent_to(target, arr.ndim):
                return arr
            current_devices = getattr(current, "device_set", None)
            target_devices = getattr(target, "device_set", None)
            if (
                current_devices is not None and target_devices is not None and current_devices == target_devices
            ) or getattr(target, "is_fully_addressable", True):
                return jax.device_put(arr, target)
            host = np.asarray(jax.device_get(arr))
            return jax.make_array_from_callback(host.shape, target, lambda index: host[index])
        host = np.asarray(arr)
        if getattr(target, "is_fully_addressable", True):
            return jax.device_put(jnp.asarray(host), target)
        return jax.make_array_from_callback(host.shape, target, lambda index: host[index])

    # ------------------------------------------------------------------
    # Orchestration: initialize_trainer_utils & configure_*
    # ------------------------------------------------------------------

    def initialize_trainer_utils(self):
        """Orchestrate initialization of all trainer components in order."""
        for name, fn in (
            ("initialize_wandb", self._initialize_wandb),
            ("initialize_timer", self._initialize_timer),
            ("configure_dataloaders", self._configure_dataloaders),
            ("configure_model", self._configure_model),
            ("configure_state", self._configure_state),
            ("bind_eyvan_context", self._bind_eyvan_context),
            ("configure_buckets", self._configure_buckets),
            ("configure_eval_config_override", self._configure_eval_config_override),
            ("configure_functions", self._configure_functions),
        ):
            self._runtime_trace(f"{name}.begin")
            try:
                fn()
            except BaseException as exc:
                self._runtime_trace(f"{name}.exception", exc_type=type(exc).__name__, exc=str(exc))
                raise
            self._runtime_trace(f"{name}.end")

    def _initialize_wandb(self):
        if getattr(self.arguments, "use_wandb", False):
            self.wandb_runtime = self.arguments.get_wandb_init()

    def _initialize_eyvan_track(self):
        return self._ensure_eyvan_run()

    def _initialize_timer(self):
        self.timer = Timers(use_wandb=False, tensorboard_writer=self.arguments.get_tensorboard())

    def _configure_dataloaders(self):
        with self.timer("configure dataloaders"):
            manager = (
                jax.default_device(jax.local_devices(backend=self.arguments.offload_device)[-1])
                if self.arguments.offload_dataset
                else contextlib2.nullcontext()
            )
            with manager:
                dataset_configurations = self.configure_dataloaders()
                self.dataloader_train = dataset_configurations.dataloader_train
                self.max_training_steps = dataset_configurations.max_training_steps
                if self.max_training_steps is not None and getattr(self, "arguments", None) is not None:
                    self.arguments.__dict__["_eyvan_total_steps"] = int(self.max_training_steps)
                self.dataloader_eval = dataset_configurations.dataloader_eval
                self.max_evaluation_steps = dataset_configurations.max_evaluation_steps
        self.timer.log("configure dataloaders")
        self._runtime_trace(
            "_configure_dataloaders.done",
            max_training_steps=self.max_training_steps,
            max_evaluation_steps=self.max_evaluation_steps,
            train_loader=type(self.dataloader_train).__name__,
            eval_loader=type(self.dataloader_eval).__name__ if self.dataloader_eval is not None else None,
        )

    def _configure_model(self):
        with self.timer("configure Model, Optimizer, Scheduler and Config"):
            model_configurations = self.configure_model()
            self._model = model_configurations.model
            self.tx = model_configurations.tx
            self.scheduler = model_configurations.scheduler
            self.config = model_configurations.config
        self.timer.log("configure Model, Optimizer, Scheduler and Config")
        self._runtime_trace(
            "_configure_model.done",
            model=type(self._model).__name__,
            tx=type(self.tx).__name__ if self.tx is not None else None,
            scheduler=type(self.scheduler).__name__ if self.scheduler is not None else None,
        )

    def _configure_functions(self):
        with self.timer("configure functions and sharding them"):
            functions = self.configure_functions()
            self.sharded_training_step_function = functions.sharded_training_step_function
            self.sharded_evaluation_step_function = functions.sharded_evaluation_step_function
            if getattr(self, "_data_lane_local_batch", False):
                from .batch_placement import BatchPlacedStep

                if isinstance(self.sharded_training_step_function, BatchPlacedStep):
                    self.sharded_training_step_function = self.sharded_training_step_function.with_global_batch_size(
                        int(self.training_batch_size)
                    )
                elif getattr(self, "_execution_accumulation", None) is None:
                    raise ValueError(
                        "`data_lane_local_batch=True` requires a BatchPlacedStep training step (SPMD mesh with "
                        "replicated batch slot); disable `data_lane_local_batch` for MPMD or custom step shardings."
                    )
            self.mesh = functions.mesh
            self.checkpoint_manager = functions.checkpoint_manager
            self.checkpointer = self._create_checkpointer()
            self._compile_bucket_step_functions()
            if (
                getattr(self.arguments, "gradient_accumulation_mode", "scan") == "execution"
                and int(getattr(self.arguments, "gradient_accumulation_steps", 1) or 1) > 1
                and getattr(self, "_execution_accumulation", None) is None
            ):
                raise ValueError(
                    f"{type(self).__name__} does not support gradient_accumulation_mode='execution'; use 'scan'."
                )
        self.timer.log("configure functions and sharding them")
        self._runtime_trace("_configure_functions.compiled")
        self._runtime_trace("_configure_generation_function.begin")
        self._configure_generation_function()
        self._runtime_trace("_configure_generation_function.end")

    def _configure_state(self):
        with self.timer("configure sharded state"):
            with self.model.mesh:
                if self._resumed_from_checkpoint and self.model_state.opt_state is not None:
                    current_step = self.model_state.step
                    self.model_state = self.model_state.replace(tx=self.tx).replace(step=current_step)
                    logger.info(f"resumed training at step {jax.device_get(current_step)}")
                elif self.arguments.init_tx and self.model_state.opt_state is None:
                    self.model_state = self.model_state.init_tx(self.tx)
                elif self.model_state.tx is None:
                    self.model_state = self.model_state.replace(tx=self.tx)

                self._apply_step_start_point_to_optimizer_state()
                self.model_state = self.model_state.shard_state(mesh=self.model.mesh)
                self.state_shardings = self.model_state.shardings
                self._shard_auxiliary_model_states()
        self.timer.log("configure sharded state")
        self._runtime_trace(
            "_configure_state.done",
            step=int(jax.device_get(self.model_state.step)),
            state_type=type(self.model_state).__name__,
        )

    def configure_dataloaders(self) -> TrainerConfigureDataloaderOutput:
        """Configure the training and evaluation dataloaders."""
        if (
            self.arguments.parquetra_train_datasets
            or self.arguments.arrayrecord_train_datasets
            or self.arguments.arrayrecord_train_files
        ):
            return self._configure_grain_lane_dataloader()
        if self.arguments.parquetra_assistant_only or self.arguments.arrayrecord_assistant_only:
            raise ValueError(
                "`parquetra_assistant_only` / `arrayrecord_assistant_only` are set but no grain lane is selected "
                "(`parquetra_train_datasets` / `arrayrecord_train_*`); the flags would be silently ignored."
            )
        return self._configure_grain_dataloader() if self.arguments.use_grain else self._configure_tfds_dataloader()

    def configure_model(self) -> TrainerConfigureModelOutput:
        """Configure the model, optimizer, scheduler, and configuration."""
        tx, scheduler = self.arguments.get_optimizer_and_scheduler(self.max_training_steps)
        if self.pruning_module is not None:
            tx = self.pruning_module.wrap_optax(tx)
        return TrainerConfigureModelOutput(model=self.model, tx=tx, scheduler=scheduler, config=self.model.config)

    @abstractmethod
    def create_grain_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"],
    ) -> tp.Callable:
        """Create a Grain collation function for training or evaluation."""

    @abstractmethod
    def create_tfds_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"],
    ) -> tp.Callable:
        """Create a TFDS collation function for training or evaluation."""

    @abstractmethod
    def create_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"],
    ) -> tp.Callable:
        """Create a collation function for training or evaluation."""

    @abstractmethod
    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Configure and JIT-compile the training and evaluation step functions."""
        raise RuntimeError(f"{type(self).__name__}.configure_functions() must be implemented by the trainer subclass.")

    def _compile_one_bucket_step(self, i: int):
        del i
        raise NotImplementedError(
            f"{type(self).__name__} must override _compile_one_bucket_step to support training buckets; "
            "the base implementation does not know which step function to compile."
        )

    def _get_preprocess_transform(self) -> Transform | None:
        return None

    def _load_auxiliary_states(self, checkpoint_path: str) -> None:
        del checkpoint_path

    def _create_checkpointer(self):
        return self.arguments.get_streaming_checkpointer()

    def _get_current_step(self, state):
        return int(jax.device_get(state.step))

    def specs_to_name_sharding(self, tree, mesh=None):
        return specs_to_name_sharding(tree, mesh or self.mesh or self.model.mesh)

    def calculate_number_total_flops(self, params, is_training=True):
        return (6 if is_training else 2) * sum(x.size for x in jax.tree_util.tree_flatten(params)[0])

    @staticmethod
    def count_model_parameters(prm):
        return sum(n.size for n in jax.tree_util.tree_flatten(prm)[0])

    @staticmethod
    def _metric_scalar_to_float(value: tp.Any) -> float:
        if isinstance(value, jax.Array):
            value = jax.device_get(value)
        return float(np.asarray(value).reshape(()).item())

    def apply_training_hooks(self, metrics: LossMetrics, loss_value: float | None = None) -> LossMetrics:
        """Check for NaN loss or training time limit and raise interruption signals."""
        if self.arguments.loss_config is not None and self.arguments.loss_config.break_on_nan:
            if loss_value is None:
                loss_value = self._metric_scalar_to_float(metrics.loss)
            if np.isnan(loss_value):
                info = "Prevent Running Model Due to NaN Loss"
                logger.info(info)
                raise EasyDeLBreakRequest(info)
        if self.arguments.training_time_seconds is not None:
            timed_out = time.time() > self.arguments.training_time_seconds + self._training_time_start
            if int(jax.process_count()) > 1:
                from jax.experimental import multihost_utils

                timed_out = bool(
                    np.asarray(
                        multihost_utils.broadcast_one_to_all(np.asarray(int(timed_out), dtype=np.int32))
                    ).item()
                )
            if timed_out:
                info = "Prevent Running Model Due to Time Limit"
                logger.info(info)
                raise EasyDeLTimerError(info)
        return metrics

    def start_training_hook(self):
        self._train_end_callbacks_dispatched = False
        self._eyvan_finish_status = None
        self._last_eval_summary_metrics = None
        self._install_eyvan_preemption_handler()
        self._setup_static_metrics()
        self._training_time_start = time.time()
        self._ensure_eyvan_run()

    def start_evaluation_hook(self):
        self._setup_static_metrics()
        self._evaluation_time_start = time.time()

    def _setup_static_metrics(self): ...

    def compile_aot(self) -> bool:
        """Compile training and evaluation functions ahead-of-time."""
        compiled = False

        def compile_function(function, dataloader, state, tag, *, is_train):
            if not isinstance(function, Compiled):
                logger.info("Compiling function: %s", tag)
                sample_iter = iter(dataloader)
                try:
                    batch, sample_iter = self._get_next_batch(sample_iter, dataloader)
                finally:
                    self._close_iterator(sample_iter)
                if self.data_collator is not None:
                    batch = self.data_collator(batch)
                batch, _ = self._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
                if is_train:
                    extra_args, static_args = self._train_shared_fn_extra_args, self._train_shared_fn_static_args
                else:
                    state = self._eval_state_for_compiled_step(state)
                    extra_args, static_args = self._eval_shared_fn_extra_args, self._eval_shared_fn_static_args
                function.lower(state, batch, *extra_args, *static_args).compile()
            return function

        if self.dataloader_train is not None and getattr(self, "_execution_accumulation", None) is None:
            self.sharded_training_step_function = compile_function(
                self.sharded_training_step_function,
                self.dataloader_train,
                self.model_state,
                "trainer.sharded_training_step_function",
                is_train=True,
            )
            compiled = True
        if self.dataloader_eval is not None:
            self.sharded_evaluation_step_function = compile_function(
                self.sharded_evaluation_step_function,
                self.dataloader_eval,
                self.model_state,
                "trainer.sharded_evaluation_step_function",
                is_train=False,
            )
            compiled = True
        return compiled

    def _profiler_should_block_until_ready(self) -> bool:
        return bool(self.arguments.profiler_path is not None and self._profiler_active)

    def _should_run_evaluation(self, current_step):
        return (
            self.arguments.evaluation_steps is not None
            and current_step > 0
            and (current_step % self.arguments.evaluation_steps) == 0
        )

    # ------------------------------------------------------------------
    # Eyvan tracker thin facade
    # ------------------------------------------------------------------

    @property
    def tracker(self) -> EyvanTracker:
        return _telemetry.get_eyvan_tracker(self)

    _eyvan_tokens_seen = _tracker_prop("tokens_seen", float)
    _eyvan_total_turns = _tracker_prop("total_turns", int)
    _eyvan_total_action_tokens = _tracker_prop("total_action_tokens", int)

    @property
    def eyvan_run(self):
        run = self.__dict__.get("_eyvan_run")
        if run is not None and not getattr(run, "finished", False):
            return run
        cached = self.tracker.active_run
        if cached is not None:
            self.__dict__["_eyvan_run"] = cached
            return cached
        return run

    @eyvan_run.setter
    def eyvan_run(self, value) -> None:
        self.__dict__["_eyvan_run"] = value

    def _has_active_eyvan_run(self):
        run = self.eyvan_run
        return run if run is not None and not getattr(run, "finished", False) else None

    def _get_active_eyvan_run(self):
        return self._ensure_eyvan_run()

    def track_summary(self, payload: tp.Mapping[str, tp.Any]) -> None:
        self.tracker.log_summary(payload)

    def track_checkpoint(self, checkpoint_path: str, step: int, *, is_temporary: bool = False) -> None:
        self.tracker.log_checkpoint(checkpoint_path, step, is_temporary=is_temporary)

    def track_table(
        self,
        key: str,
        columns: tp.Sequence[str],
        rows: tp.Sequence[tp.Sequence[tp.Any]],
        *,
        step: int,
    ) -> bool:
        if not rows or not columns:
            return False
        self._bind_eyvan_context()
        return self.tracker.log_table(key, columns, rows, step=step, stringify=self._wandb_stringify_generation_value)

    def track_histogram(
        self,
        key: str,
        values: tp.Any,
        *,
        step: int | None = None,
        bins: int = 64,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> bool:
        self._bind_eyvan_context()
        return self.tracker.log_histogram(key, values, step=step, bins=bins, axes=axes)

    def track_distributions(
        self,
        distributions: tp.Mapping[str, tp.Any],
        *,
        step: int | None = None,
        bins: int = 64,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> int:
        self._bind_eyvan_context()
        return self.tracker.log_distributions(distributions, step=step, bins=bins, axes=axes)

    def track_episode(self, *args: tp.Any, **kwargs: tp.Any) -> bool:
        self._bind_eyvan_context()
        return self.tracker.log_episode(*args, **kwargs)

    def track_episodes(self, *args: tp.Any, **kwargs: tp.Any) -> int:
        self._bind_eyvan_context()
        return self.tracker.log_episodes(*args, **kwargs)

    def track_provider_episodes(self, **kwargs: tp.Any) -> int:
        self._bind_eyvan_context()
        return self.tracker.log_provider_episodes(**kwargs)

    def track_rollout(self, *args: tp.Any, **kwargs: tp.Any) -> bool:
        self._bind_eyvan_context()
        return self.tracker.log_rollout(*args, **kwargs)

    def track_completions(self, *args: tp.Any, **kwargs: tp.Any) -> bool:
        self._bind_eyvan_context()
        return self.tracker.log_completions(*args, **kwargs)

    def track_rl_batch(self, **kwargs: tp.Any) -> None:
        self._bind_eyvan_context()
        kwargs.setdefault("stringify", self._wandb_stringify_generation_value)
        self.tracker.log_rl_batch(**kwargs)

    def track_agentic_episodes(self, episodes: tp.Sequence[TrackedEpisode], **kwargs: tp.Any) -> None:
        args = getattr(self, "arguments", None)
        if args is not None and hasattr(args, "__dict__") and "_eyvan_runtime_context" not in args.__dict__:
            self._bind_eyvan_context()
        self.tracker.log_agentic_episodes(episodes, **kwargs)

    def _record_eyvan_summary_payload(self, payload: tp.Mapping[str, tp.Any]) -> None:
        self.track_summary(payload)

    def _record_eyvan_checkpoint(self, checkpoint_path: str, step: int, *, is_temporary: bool = False) -> None:
        self.track_checkpoint(checkpoint_path, step, is_temporary=is_temporary)

    def _record_eyvan_eval_summary(self, eval_metrics: tp.Mapping[str, tp.Any]) -> None:
        self.tracker.log_eval_summary(eval_metrics)

    def _record_eyvan_final_summary(
        self,
        *,
        output: tp.Any = None,
        final_eval_metrics: tp.Mapping[str, tp.Any] | None = None,
        run_exception: BaseException | None = None,
    ) -> None:
        self.tracker.log_final_summary(output=output, final_eval_metrics=final_eval_metrics, run_exception=run_exception)

    def _log_table_to_eyvan(
        self, key: str, columns: list[str], rows: list[list[tp.Any] | tuple[tp.Any, ...]], *, step: int
    ) -> None:
        self.track_table(key, columns, rows, step=step)

    def _build_eyvan_axes(
        self, metrics: MetricsType, *, mode: str = "train", axes: tp.Mapping[str, float | int] | None = None
    ) -> dict[str, float | int]:
        return self.tracker.build_axes(metrics, mode=mode, axes=axes)

    def log_weight_distribution(self, state: EasyDeLState, step: int):
        return self.arguments.log_weight_distribution(state=state, step=step)

    def log_watchers(self, state: EasyDeLState, step: int):
        return self.arguments.log_watchers(state=state, step=step)

    # ------------------------------------------------------------------
    # Delegated services: telemetry, OOM hints, profiler, README, progress
    # ------------------------------------------------------------------

    _is_memory_oom_exception = staticmethod(_telemetry.is_memory_oom_exception)
    _memory_optimization_trainer_name = _telemetry.memory_optimization_trainer_name
    _memory_optimization_hints = _telemetry.memory_optimization_hints
    _format_memory_optimization_hints = _telemetry.format_memory_optimization_hints
    _augment_memory_oom_exception = _telemetry.augment_memory_oom_exception
    _bind_eyvan_context = _telemetry.bind_eyvan_context
    _ensure_eyvan_run = _telemetry.ensure_eyvan_run
    _wandb_stringify_generation_value = staticmethod(_telemetry.wandb_stringify_generation_value)
    _get_or_rotate_wandb_table = _telemetry.get_or_rotate_wandb_table
    _log_preview_results = _telemetry.log_preview_results
    _log_benchmark_results_to_wandb = _telemetry.log_benchmark_results_to_wandb
    _log_training_generations_to_wandb = _telemetry.log_training_generations_to_wandb
    _maybe_start_profiler = _telemetry.maybe_start_profiler
    _maybe_stop_profiler = _telemetry.maybe_stop_profiler
    _stop_profiler = _telemetry.stop_profiler
    _log_mesh_topology = _telemetry.log_mesh_topology
    _setup_initial_metrics = _telemetry.setup_initial_metrics
    create_progress_bar = _telemetry.create_progress_bar
    log_metrics = _telemetry.log_trainer_metrics
    _get_information = _telemetry.get_trainer_information
    save_information = _telemetry.save_trainer_information

    def _get_device_info(self) -> dict:
        return _telemetry.get_device_info()

    # ------------------------------------------------------------------
    # Delegated services: checkpoint, serialization, resume & preemption
    # ------------------------------------------------------------------

    _apply_step_start_point = _checkpoint.apply_step_start_point
    _apply_step_start_point_to_optimizer_state = _checkpoint.apply_step_start_point_to_optimizer_state
    _save_state = _checkpoint.save_state
    _sync_checkpointer_after_callback_save = _checkpoint.sync_checkpointer_after_callback_save
    _save_checkpoint_for_step = _checkpoint.save_checkpoint_for_step
    _maybe_remove_loaded_checkpoint = _checkpoint.maybe_remove_loaded_checkpoint
    _cleanup_old_checkpoints = _checkpoint.cleanup_old_checkpoints
    _save_readme = _checkpoint.save_readme
    save_pretrained = _checkpoint.save_pretrained
    _save_to_torch = _checkpoint.save_to_torch
    _prepare_training_output = _checkpoint.prepare_training_output
    _handle_training_interruption = _checkpoint.handle_training_interruption
    _should_enable_tpu_preemption_checkpointing = _checkpoint.should_enable_tpu_preemption_checkpointing
    _should_save_tpu_preemption_checkpoint = _checkpoint.should_save_tpu_preemption_checkpoint
    _save_tpu_preemption_checkpoint = _checkpoint.save_tpu_preemption_checkpoint
    _resolve_eyvan_resume_checkpoint_uri = staticmethod(_checkpoint.resolve_eyvan_resume_checkpoint_uri)
    _discover_resume_checkpoint_path = _checkpoint.discover_resume_checkpoint_path
    _can_use_multihost_collectives = staticmethod(_checkpoint.can_use_multihost_collectives)
    _coordinate_eyvan_reclaim_notice_multihost = _checkpoint.coordinate_eyvan_reclaim_notice_multihost
    _should_save_eyvan_reclaim_checkpoint = _checkpoint.should_save_eyvan_reclaim_checkpoint
    _resolve_eyvan_reclaim_checkpoint_target = _checkpoint.resolve_eyvan_reclaim_checkpoint_target
    _save_eyvan_reclaim_checkpoint = _checkpoint.save_eyvan_reclaim_checkpoint
    _handle_eyvan_reclaim_preemption = _checkpoint.handle_eyvan_reclaim_preemption

    def _create_hf_model_config(self, state: EasyDeLState, model_config, model_type):
        return _checkpoint.create_hf_model_config(state, model_config, model_type)

    def _install_eyvan_preemption_handler(self) -> None:
        _checkpoint.install_eyvan_preemption_handler()

    def _uninstall_eyvan_preemption_handler(self) -> None:
        _checkpoint.uninstall_eyvan_preemption_handler()

    # ------------------------------------------------------------------
    # Delegated services: data loading, packing, purification & buckets
    # ------------------------------------------------------------------

    _peek_first_example = staticmethod(_data.peek_first_example)
    _initialize_conversational_flags = _data.initialize_conversational_flags
    _discover_dataset_num_examples = _data.discover_dataset_num_examples
    _set_dataset_size_metadata = _data.set_dataset_size_metadata
    _resolve_step_count = _data.resolve_step_count
    _dataset_preprocess_workers = _data.dataset_preprocess_workers
    _preprocess_source = _data.preprocess_source
    _preprocess_transform_for_source = _data.preprocess_transform_for_source
    _apply_preprocess_transforms = _data.apply_preprocess_transforms
    _apply_sequence_packing_to_sources = _data.apply_sequence_packing_to_sources
    _pack_token_source = _data.pack_token_source
    _tokenizer_int_attr = _data.tokenizer_int_attr
    _sequence_packing_strategy = _data.sequence_packing_strategy
    _is_pretokenized = _data.is_pretokenized
    _setup_pose = _data.setup_pose
    _apply_pose_to_batch = _data.apply_pose
    _setup_randomized_yarn = _data.setup_randomized_yarn
    _apply_randomized_yarn_to_batch = _data.apply_randomized_yarn
    _setup_process_encoder = _data.setup_process_encoder
    _apply_process_encoder_to_batch = _data.apply_process_encoder
    _purify_batch = _data.purify_batch
    _get_next_batch = _data.get_next_batch
    _fast_forward_batches = _data.fast_forward_batches
    _create_dataloader_from_source = _data.create_dataloader_from_source
    _create_grain_dataloader_for_dataset = _data.create_grain_dataloader_for_dataset
    _configure_eval_dataloader = _data.configure_eval_dataloader
    _configure_grain_dataloader = _data.configure_grain_dataloader
    _configure_tfds_dataloader = _data.configure_tfds_dataloader
    _configure_grain_lane_dataloader = _data.configure_grain_lane_dataloader
    _save_data_lane_state = _data.save_data_lane_state
    _configure_buckets = _data.configure_buckets
    _build_config_override_graphdef = _data.build_config_override_graphdef
    _configure_eval_config_override = _data.configure_eval_config_override
    _prepare_bucket_source = _data.prepare_bucket_source
    _get_bucket_preprocess_transform = _data.get_bucket_preprocess_transform
    _resolve_bucket_step_args = _data.resolve_bucket_step_args
    _bucket_step_compile_kwargs = _data.bucket_step_compile_kwargs
    _compile_bucket_step_functions = _data.compile_bucket_step_functions
    _build_bucket_loader = _data.build_bucket_loader

    def _length_is_exact(self, candidate: tp.Any) -> bool:
        return _data.length_is_exact(candidate)

    def _sum_known_shard_rows(self, source: ShardedDataSource | None) -> int | None:
        return _data.sum_known_shard_rows(source)

    def _to_sharded_source(
        self, dataset: Dataset | IterableDataset | ShardedDataSource | None
    ) -> ShardedDataSource | None:
        return _data.to_sharded_source(dataset)

    def _sequence_packing_extra_fields(self, source: ShardedDataSource) -> tuple[dict[str, int], dict[str, int]]:
        return _data.sequence_packing_extra_fields(source)

    def _build_variant_module(self, *, base_model, config, eval_mode: bool = False):
        return _data.build_variant_module(base_model=base_model, config=config, eval_mode=eval_mode)

    # ------------------------------------------------------------------
    # Delegated services: generation, eSurge rollout, preview & benchmarks
    # ------------------------------------------------------------------

    _normalize_esurge_prompts = staticmethod(_generation.normalize_esurge_prompts)
    _decode_prompt_batch = staticmethod(_generation.decode_prompt_batch)
    _coerce_generation_texts = staticmethod(_generation.coerce_generation_texts)
    _coerce_optional_generation_texts = staticmethod(_generation.coerce_optional_generation_texts)
    _warn_on_ungradeable_completions = staticmethod(_generation.warn_on_ungradeable_completions)
    _coerce_generation_metadata_list = staticmethod(_generation.coerce_generation_metadata_list)
    _coerce_mapping_like = staticmethod(_generation.coerce_mapping_like)
    _extract_reward_batch_sidechannels = staticmethod(_generation.extract_reward_batch_sidechannels)
    _completion_aligned_reward_batch = staticmethod(_generation.completion_aligned_reward_batch)
    _state_leaf_signature = staticmethod(_generation.state_leaf_signature)
    _build_structured_assistant_messages = _generation.build_structured_assistant_messages
    _configure_generation_function = _generation.configure_generation_function
    _prepare_generation_config = _generation.prepare_generation_config
    _default_generation_kwargs = _generation.default_generation_kwargs
    create_generate_function = _generation.create_generate_function
    generate_aio = _generation.generate_aio
    _share_esurge_cache_scope_if_compatible = _generation.share_esurge_cache_scope_if_compatible
    release_generation_runtime = _generation.release_generation_runtime
    maybe_release_generation_runtime = _generation.maybe_release_generation_runtime
    supports_dynamic_sequence_buckets = _generation.supports_dynamic_sequence_buckets
    dynamic_sequence_alignment = _generation.dynamic_sequence_alignment
    resolve_dynamic_sequence_widths = _generation.resolve_dynamic_sequence_widths
    resolve_dynamic_sequence_length = _generation.resolve_dynamic_sequence_length
    bucket_rollout_results = _generation.bucket_rollout_results
    bucket_training_batch = _generation.bucket_training_batch
    should_detokenize_rollout = _generation.should_detokenize_rollout
    resolve_rollout_sampling_params = _generation.resolve_rollout_sampling_params
    build_rollout_esurge_kwargs = _generation.build_rollout_esurge_kwargs
    get_rollout_esurge = _generation.get_rollout_esurge
    can_use_continuous_rollout = _generation.can_use_continuous_rollout
    run_continuous_rollout_session = _generation.run_continuous_rollout_session
    rollout_heterogeneous = _generation.rollout_heterogeneous
    rollout = _generation.rollout
    _generate_via_esurge = _generation.generate_via_esurge
    _generate_via_compiled = _generation.generate_via_compiled
    _get_processing_class = _generation.get_processing_class
    _batch_decode_tokens = _generation.batch_decode_tokens
    _collect_generation_prompts = _generation.collect_generation_prompts
    _sample_prompts_from_dataset = _generation.sample_prompts_from_dataset
    _sample_random_example_from_shard = _generation.sample_random_example_from_shard
    _sample_prompts_from_sharded_source = _generation.sample_prompts_from_sharded_source
    _prepare_generation_input = _generation.prepare_generation_input
    maybe_generate = _generation.maybe_generate
    maybe_benchmark = _generation.maybe_benchmark

    @classmethod
    def _normalize_tool_call_payloads(cls, tool_calls: tp.Any) -> list[dict[str, tp.Any]]:
        return _generation.normalize_tool_call_payloads(tool_calls)

    def _reward_chat_template_tools(self) -> list[dict[str, tp.Any]] | None:
        arguments = getattr(self, "arguments", None)
        tool_schemas = getattr(arguments, "tool_schemas", None) if arguments is not None else None
        return tool_schemas if isinstance(tool_schemas, list) else None

    def _build_reward_call_kwargs(self, reward_func: tp.Callable[..., tp.Any], **kwargs: tp.Any) -> dict[str, tp.Any]:
        return _generation.build_reward_call_kwargs(reward_func, **kwargs)

    def _default_generation_config_overrides(self) -> dict[str, tp.Any] | None:
        overrides = self.arguments.generation_config_overrides
        return dict(overrides) if overrides else None

    def _auxiliary_generation_states(self) -> tuple[EasyDeLState, ...]:
        return tuple(
            s
            for attr in ("ref_state", "reference_state", "teacher_state")
            if (s := getattr(self, attr, None)) is not None
        )

    def _release_esurge_for_state(
        self, target_state: EasyDeLState | None, *, clear_esurge_compiled_cache: bool = False
    ) -> None:
        _generation.release_esurge_for_state(target_state, clear_esurge_compiled_cache=clear_esurge_compiled_cache)

    def _normalize_supported_generation_model_kwargs(
        self, state: EasyDeLState, model_kwargs: dict[str, tp.Any] | None
    ) -> tuple[dict[str, tp.Any] | None, tuple[str, ...]]:
        return _generation.normalize_supported_generation_model_kwargs(state, model_kwargs)
