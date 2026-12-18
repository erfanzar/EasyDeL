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
trainer (SFT, DPO, GRPO, distillation, ...) inherits from.  Responsibilities
include:

* Configuring model state, sharding, and the JAX device mesh.
* Building train/eval dataloaders from Hugging Face datasets, EasyDeL
  :class:`ShardedDataSource` instances, or in-memory iterables.
* Applying trainer-specific prompt-preprocessing transforms.
* Compiling and running train/eval steps, with checkpointing and
  preemption recovery.
* Optional evaluation-time generation via the eSurge inference engine and
  benchmark hooks.
* Metrics logging (W&B / progress bars), readme/HF-config emission, and
  saving to EasyDeL or Torch formats.

The accompanying :class:`GenerationResults` named tuple is the canonical
shape returned by the unified generation entry points.
"""

from __future__ import annotations

import collections.abc
import copy
import faulthandler
import gc
import inspect
import itertools
import json
import logging
import operator
import os
import pprint
import sys
import time
import types
import typing as tp
from abc import abstractmethod
from datetime import datetime
from functools import cached_property
from typing import NamedTuple

import contextlib2
import grain.python as grain  # pyright: ignore[reportMissingTypeStubs]
import jax
import jax.extend
import numpy as np
from eformer.loggings import get_logger
from eformer.paths import ePath, ePathLike
from jax import numpy as jnp
from jax._src.stages import Compiled
from jax.sharding import NamedSharding
from spectrax import common_types
from tqdm.autonotebook import tqdm
from transformers import GenerationConfig, ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from easydel import __version__

# Import ShardedDataSource for trainer integration
from easydel.data.core.protocols import ShardedDataSource
from easydel.data.sources.hf_wrapper import HFDatasetShardedSource, wrap_hf_dataset
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.elarge.benchmarking import (
    flatten_benchmark_metrics,
    normalize_benchmark_configs,
    run_lm_eval_with_esurge,
)
from easydel.infra.errors import EasyDeLBreakRequest, EasyDeLPreemptionSignal, EasyDeLTimerError
from easydel.infra.factory import TaskType
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import CompilationTracker
from easydel.trainers.pose import apply_pose_to_batch, validate_pose_target_max_pos
from easydel.trainers.process_encoder import EncoderProcessor, validate_process_encoder
from easydel.trainers.randomized_yarn import apply_randomized_yarn_to_batch, validate_randomized_yarn_target
from easydel.utils import Timers, is_remote_path, readme_generator
from easydel.utils.lazy_import import is_package_available
from easydel.utils.traversals import specs_to_name_sharding

from . import fused_optimizers as _fused_optimizers  # noqa: F401  registers fused_adamw/fused_lion/fused_rmsprop
from ._reward_sideband import is_reward_sideband
from ._shared import continuous_rollout, esurge_generation, sequence_bucketing
from .buckets import (
    BucketRule,
    CycleBucketRule,
    ModBucketRule,
    PatternBucketRule,
    PiecewiseBucketRule,
    StepThresholdRule,
    TrainingBucket,
    apply_config_overrides,
    resolve_bucket_config,
)
from .eyvan_tracker import EyvanTracker, TrackedEpisode, close_eyvan_run
from .metrics import BaseProgressBar, JSONProgressBar, NullProgressBar, RichProgressBar, TqdmProgressBar
from .trainer_protocol import (
    BaseTrainerProtocol,
    TrainerConfigureDataloaderOutput,
    TrainerConfigureFunctionOutput,
    TrainerConfigureModelOutput,
    TrainerOutput,
)
from .training_configurations import MetricsType, TrainingArguments
from .training_utils import (
    GENERATION_MODEL_INPUT_KEYS,
    compact_generation_model_kwargs,
    compile_trainer_step,
    filter_kwargs_for_callable,
    normalize_generation_model_kwargs,
    prepare_generation_model_kwargs_for_call,
)
from .utils import CollateMapTransform, HFDataSource, ToNumpy, is_numeric_dtype

try:
    import wandb
except ImportError:
    wandb = None

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.transforms.base import Transform
    from easydel.inference.esurge.esurge_engine import RequestOutput

logger = get_logger(__name__)

log_debug_maybe = logger.debug

DEFAULT_ARGS_JSON_NAME = "easydel-training-arguments.json"


_SOURCE_SHUFFLE_BUFFER_ROWS = 1000
"""Minimum reservoir size (rows) used when shuffling a ``ShardedDataSource`` for training."""


def _iter_sharded_source_from_start(source: ShardedDataSource) -> collections.abc.Iterator:
    """Yield all rows from a source in shard order."""
    for shard_name in source.shard_names:
        yield from source.open_shard(shard_name)


def _iter_sharded_source_from_example_offset(
    source: ShardedDataSource,
    start_row: int,
) -> collections.abc.Iterator:
    """Yield source rows from a global row offset, using shard metadata when available."""
    start_row = max(int(start_row), 0)
    if start_row == 0:
        yield from _iter_sharded_source_from_start(source)
        return

    shard_names = list(source.shard_names)
    if len(shard_names) == 1:
        yield from source.open_shard_at_row(shard_names[0], start_row)
        return

    if not source.delivers_all_metadata_rows:
        # The offset counts delivered examples, but num_rows can include rows
        # dropped by the decoder (e.g. guarded Parquet row groups).
        yield from itertools.islice(_iter_sharded_source_from_start(source), start_row, None)
        return

    shard_rows: list[tuple[str, int]] = []
    for shard_name in shard_names:
        try:
            info = source.get_shard_info(shard_name)
        except Exception:
            info = None
        if info is None or info.num_rows is None:
            logger.warning(
                "Cannot seek dataloader resume through %s because shard %r has no row metadata; "
                "falling back to sequential skip of %d examples.",
                type(source).__name__,
                shard_name,
                start_row,
            )
            yield from itertools.islice(_iter_sharded_source_from_start(source), start_row, None)
            return
        shard_rows.append((shard_name, int(info.num_rows)))

    remaining = start_row
    started = False
    for shard_name, rows in shard_rows:
        if not started:
            if remaining >= rows:
                remaining -= rows
                continue
            yield from source.open_shard_at_row(shard_name, remaining)
            started = True
            continue
        yield from source.open_shard(shard_name)


class _ReiterableDataLoader:
    """Small wrapper that recreates a fresh iterator on every ``iter(...)`` call.

    Some upstream iterables can only be consumed once.  Wrapping them with
    a factory and this helper turns them into reusable iterables suitable
    for multi-epoch dataloaders.

    Attributes:
        _factory: Zero-argument callable that returns a fresh iterator each time.
        _length: Optional pre-computed length for ``__len__``; ``None`` means
            length is unknown and ``len(...)`` will raise ``TypeError``.
    """

    def __init__(
        self,
        factory: tp.Callable[[], collections.abc.Iterator],
        length: int | None = None,
        skip_factory: tp.Callable[[int], collections.abc.Iterator] | None = None,
    ):
        """Store the iterator factory and optional length.

        Args:
            factory: Callable returning a fresh iterator on each call.
            length: Optional known length of the sequence; ``None`` if unknown.
            skip_factory: Optional callable returning an iterator positioned at
                a batch offset without materializing skipped batches.
        """
        self._factory = factory
        self._length = length
        self._skip_factory = skip_factory

    def __iter__(self):
        """Return a freshly constructed iterator from the stored factory."""
        return self._factory()

    def __len__(self) -> int:
        """Return the configured length.

        Raises:
            TypeError: If no length was supplied at construction time.
        """
        if self._length is None:
            raise TypeError(f"{type(self).__name__} has no len()")
        return self._length

    def iter_from_batch(self, num_batches: int):
        """Return an iterator positioned at ``num_batches`` from the start."""
        if self._skip_factory is None:
            raise NotImplementedError(f"{type(self).__name__} does not support seeked iteration")
        return self._skip_factory(max(int(num_batches), 0))


class _ResolvedStepCount(NamedTuple):
    """Result of resolving the number of training/evaluation steps.

    Attributes:
        steps: Final step count to run.
        num_examples: Total number of examples backing those steps, or
            ``None`` when the length is unknown.
        num_examples_exact: ``True`` when ``num_examples`` is exact, ``False``
            when it is an approximate lower bound.
        source_label: Human-readable label describing where the step count
            came from (e.g. argument name, dataset auto-discovery).
        auto_discovered: ``True`` if the step count was discovered from the
            dataset rather than supplied by the user.
        auto_clamped: ``True`` if the step count was clamped to the dataset
            size to avoid running past the end of the data.
    """

    steps: int
    num_examples: int | None
    num_examples_exact: bool
    source_label: str
    auto_discovered: bool
    auto_clamped: bool


class GenerationResults(NamedTuple):
    """Results from unified generation containing both text and token representations.

    Attributes:
        generation_results: The generation results from engine
        prompt_ids: Token IDs for the prompt (batch_size, max_seq_len) - left-padded
        prompt_mask: Attention mask for the prompt (batch_size, max_seq_len)
        sequences: Complete generated sequences including prompt (batch_size, max_seq_len + max_new_tokens)
        completion_ids: Token IDs for only the generated completions (batch_size, max_new_tokens) - right-padded
        completion_mask: Attention mask for completions (batch_size, max_new_tokens)
        text: Parsed visible completion text aligned with generated completions.
        reasoning: Parsed reasoning text aligned with generated completions.
        tool_calls: Parsed tool call payloads aligned with generated completions.
        raw_text: Raw unsplit completion text aligned with generated completions,
            before reasoning/tool separation and without special-token stripping.
        completion_prompts: Optional prompt objects (text or chat dicts) aligned one-to-one with completions.
        finish_reason: Per-completion generation stop reason ("stop"/"length"/"eos_token"/"abort"),
            aligned one-to-one with completions; ``None`` when the backend does not report it.
        sampling_per_token_logps: Optional float32 sampled-token log probabilities
            aligned with ``completion_ids``; padding positions are zero.
    """

    generation_results: str | list[str]
    prompt_ids: jax.Array
    prompt_mask: jax.Array
    sequences: jax.Array
    completion_ids: jax.Array
    completion_mask: jax.Array
    decoded_prompts: str | list[str]
    completion_prompts: list[str | list[dict[str, str]]] | None = None
    text: str | list[str] | None = None
    reasoning: list[str | None] | None = None
    tool_calls: list[list | None] | None = None
    raw_text: str | list[str] | None = None
    finish_reason: list[str | None] | None = None
    sampling_per_token_logps: jax.Array | None = None


class BaseTrainer(BaseTrainerProtocol):
    """
    Base trainer class implementing core training functionality for EasyDeL models.

    This class provides the foundation for training and evaluation workflows, including:
    - Checkpoint management and resumption
    - Dataloader configuration (Grain and TensorFlow datasets)
    - Model state initialization and sharding
    - Training and evaluation step compilation
    - Metrics logging and monitoring
    - Memory tracking and performance optimization

    The trainer handles distributed training across multiple devices using JAX's
    sharding capabilities and supports various optimization strategies.

    Attributes:
        arguments: Training configuration arguments
        model_state: Current state of the model including parameters and optimizer state
        dataset_train: Training dataset
        dataset_eval: Evaluation dataset
        data_collator: Function to collate batch data
        finetune: Whether this is a fine-tuning run
        mesh: Device mesh for distributed computation
        checkpoint_manager: Manager for saving/loading checkpoints
        _train_source: Internal ShardedDataSource for training data
        _eval_source: Internal ShardedDataSource for evaluation data
    """

    supports_async_rollout: tp.ClassVar[bool] = False

    # Type annotations for internal data sources
    arguments: TrainingArguments | None
    model_state: EasyDeLState | None
    _train_source: ShardedDataSource | None
    _eval_source: ShardedDataSource | None

    # Whether this trainer can honor ``arguments.sequence_packing``. Supervised/offline
    # trainers (SFT, ...) leave this True; RL/online and paired-preference trainers whose
    # data path is incompatible override it to False so the flag is warned-and-ignored.
    supports_sequence_packing: tp.ClassVar[bool] = True

    # Class-level fallbacks for flags ``__init__`` populates. Step, checkpoint, and
    # preprocessing methods are routinely exercised against partially built
    # instances (``object.__new__(Trainer)``), where reading these should mean
    # "no buckets / no user collator" rather than raising AttributeError. A real
    # ``__init__`` always overwrites both. Unannotated on purpose so subclass
    # dataclass processing cannot turn them into fields.
    _has_buckets = False
    _user_data_collator = False
    _encoder_processor = None
    _data_lane_resume_cursor = None
    # Trainers mixing in ``AssistantOnlyMaskMixin`` consume the per-dataset sideband carriers; every other
    # trainer has them dropped in ``_preprocess_batch_input`` before the model call.
    consumes_assistant_only_carriers: tp.ClassVar[bool] = False
    _RUNTIME_MODEL_OVERRIDE_STATE_ATTRS: tp.ClassVar[frozenset[str]] = frozenset(
        {
            "model_state",
            "reference_state",
            "ref_state",
            "teacher_state",
        }
    )

    def __setattr__(self, name: str, value: tp.Any) -> None:
        """Set an attribute, applying runtime model config overrides for state attributes.

        Intercepts assignments to model/reference/teacher state attributes and
        automatically applies any runtime configuration overrides from the
        training arguments.

        Args:
            name: The attribute name being set.
            value: The value to assign.
        """
        object.__setattr__(self, name, value)
        if name not in self._RUNTIME_MODEL_OVERRIDE_STATE_ATTRS or value is None:
            return

        arguments = self.__dict__.get("arguments")
        if arguments is None:
            return

        self._apply_runtime_model_config_overrides_to_state(value, arguments)

    def _runtime_trace(self, event: str, **details: tp.Any) -> None:
        """Emit a runtime breadcrumb at DEBUG level.

        Gated by the easydel logger level: set ``LOGGING_LEVEL_ED=DEBUG`` (or otherwise
        raise this module's logger to ``DEBUG``) to surface the breadcrumbs. The output
        format matches the prior ``(EasyDeLRuntimeTrace ...)`` stderr line so existing
        log parsers keep working.

        Args:
            event: Short event name, e.g. ``"train_step.execute.begin"``.
            **details: Arbitrary key/value pairs. ``None`` values are skipped; long
                ``repr``s are truncated to 500 chars.
        """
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
                pieces = []
                items = list(batch.items())
                for key, value in items[:12]:
                    shape = getattr(value, "shape", None)
                    dtype = getattr(value, "dtype", None)
                    pieces.append(f"{key}:shape={shape},dtype={dtype},type={type(value).__name__}")
                if len(items) > 12:
                    pieces.append(f"...+{len(items) - 12} keys")
                return "{" + ", ".join(pieces) + "}"
            shape = getattr(batch, "shape", None)
            dtype = getattr(batch, "dtype", None)
            return f"type={type(batch).__name__},shape={shape},dtype={dtype}"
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
        """
        Initialize the BaseTrainer.

        Args:
            arguments: Training configuration and hyperparameters
            model_state: Pre-initialized model state (mutually exclusive with model)
            model: Model class to initialize (mutually exclusive with model_state)
            dataset_train: Training dataset (HF Dataset, IterableDataset, or ShardedDataSource)
            dataset_eval: Evaluation dataset (HF Dataset, IterableDataset, or ShardedDataSource)
            data_collator: Function to collate batches of data
            finetune: Whether this is a fine-tuning run (affects initialization)
            processing_class: Tokenizer or processor for handling text encoding/decoding
            buckets: Optional list of :class:`~easydel.trainers.buckets.TrainingBucket`
                configs. When set with ``bucket_rule``, the trainer builds one compiled
                step function and one dataloader per bucket and selects which to use
                each step. ``None`` (default) disables bucketing. Falls back to
                ``arguments.buckets`` when not passed.
            bucket_rule: Optional :class:`~easydel.trainers.buckets.BucketRule` selecting
                the active bucket per step. Falls back to ``arguments.bucket_rule``.
            bucket_datasets: Optional list of datasets/Sources, one per bucket, used to
                build each bucket's dataloader. Falls back to
                ``arguments.bucket_datasets`` (and then to ``dataset_train``).
            callbacks: Optional lifecycle callbacks; callback classes are instantiated without arguments.
                Callbacks may also be attached later with ``add_callback``.
            hub_model_id: Optional explicit Hub destination passed to lifecycle callbacks.
            hub_kwargs: Optional Hub publishing keyword arguments passed to callbacks.
            **deprecated_kwargs: Deprecated keyword arguments for backward compatibility

        Raises:
            ValueError: If both model and model_state are provided, or if neither is provided
            ValueError: If arguments is None
        """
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
        elif model_state is None and model is None:
            raise ValueError("Either model or model_state should be passed.")
        elif model_state is None:
            effective_selector = (
                model.trainable_selector
                if arguments.trainable_selector == "parameters" and model.trainable_selector != "parameters"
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
        # Warn-and-ignore sequence packing on trainers whose data path can't support it
        # (RL/online rollout, paired-preference). Never crash — just disable the flag.
        if getattr(self.arguments, "sequence_packing", False) and not self.supports_sequence_packing:
            _msg = (
                f"{type(self).__name__} does not support `sequence_packing=True` "
                "(its on-policy / paired-sequence data path is incompatible); ignoring the flag."
            )
            logger.warning(_msg)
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
                if resumed_from_eyvan:
                    logger.info(f"Resuming from Eyvan reclaimed checkpoint: {checkpoint_path}")
                else:
                    logger.info(f"Found latest checkpoint: {checkpoint_path}")
                # A discovered but unloadable checkpoint (partial write, corruption) must not
                # silently restart training: later saves would overwrite the real progress.
                try:
                    model = model_state.model
                    resumed_selector = self._resolve_trainable_selector(model)
                    resumed_state = EasyDeLState.load_state(
                        load_directory=checkpoint_path,
                        dtype=model.dtype,
                        param_dtype=model.param_dtype,
                        precision=model.precision,
                        auto_shard_model=True,
                        partition_axis=model.config.partition_axis,
                        sharding_axis_names=model.config.sharding_axis_names,
                        sharding_axis_dims=model.config.sharding_axis_dims,
                        sharding_dcn_axis_dims=model.config.sharding_dcn_axis_dims,
                        model_task=model.model_task,
                        verbose=True,
                        tx_template=arguments.get_tx_template(),
                        trainable_selector=resumed_selector,
                    )
                    actual_step = int(jax.device_get(resumed_state.step))
                    logger.info(f"Successfully resumed from checkpoint at step {actual_step}")
                    self._load_auxiliary_states(checkpoint_path)
                    # Read before an optional `remove_ckpt_after_load` deletes the directory.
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
                    # The state is already restored; failing to delete the old copy is not fatal.
                    logger.warning(f"Could not remove loaded checkpoint {checkpoint_path}: {e}")

        # Restore training mode unless the trainer explicitly requests deterministic
        # preference scores. This also applies to policies restored from checkpoints.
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
                """Automatically collate a batch using the base collator.

                Tries the base collator on the full batch first. If that fails
                (e.g. for datasets that yield non-standard formats), falls back
                to collating each example individually and stacking results.

                Args:
                    batch: A list/tuple of examples or an already-collated batch.

                Returns:
                    The collated batch as a dict of arrays, or the original input
                    if collation is not applicable.
                """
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

        # Training buckets (optional)
        # Constructor kwargs take precedence over TrainingArguments fields.
        # buckets / bucket_datasets may each be None independently; bucket_rule
        # is required when buckets are set.
        buckets = buckets if buckets is not None else getattr(arguments, "buckets", None)
        bucket_rule = bucket_rule if bucket_rule is not None else getattr(arguments, "bucket_rule", None)
        bucket_datasets = bucket_datasets if bucket_datasets is not None else getattr(arguments, "bucket_datasets", None)
        self._buckets: list[TrainingBucket] = list(buckets) if buckets else []
        self._bucket_rule: BucketRule | None = bucket_rule
        # Per-bucket registries populated lazily by `_configure_buckets` /
        # `_configure_bucket_dataloaders`; kept as dicts keyed by bucket index.
        self._has_buckets: bool = bool(self._buckets)
        self._bucket_graphdefs: dict[int, tp.Any] = {}
        self._bucket_step_fns: dict[int, tp.Any] = {}
        self._bucket_extra_args: dict[int, tuple] = {}
        self._bucket_static_args: dict[int, tuple] = {}
        self._bucket_loaders: dict[int, _ReiterableDataLoader] = {}
        self._bucket_iters: dict[int, collections.abc.Iterator] = {}
        self._bucket_collators: dict[int, tp.Callable] = {}
        self._bucket_sources: list = list(bucket_datasets) if bucket_datasets else []
        # static_argnums tuple for the compiled step fn; set by each flavor's
        # configure_functions (defaults to the base Trainer's shape below).
        self._bucket_static_argnums: tuple = (2, 3, 4, 5, 6)
        # Active bucket index for the current step; read by _execute_train_step
        # and set per-step in _train_epoch. Default 0 (also the only value when
        # buckets are disabled, in which case _has_buckets short-circuits).
        self._bucket_for_step: int = 0
        if self._has_buckets:
            if bucket_rule is None:
                raise ValueError(
                    "`bucket_rule` must be provided when `buckets` is set; "
                    "pass a BucketRule (e.g. ModBucketRule) selecting the active bucket per step."
                )
            n = len(self._buckets)
            # max bucket index the rule can return; we can't validate select() bounds
            # statically for CallableBucketRule, but Mod/Step rules are bounded.
            logger.info(
                "Training buckets enabled: %d bucket(s) %s with rule %r.",
                n,
                [b.name for b in self._buckets],
                bucket_rule,
            )

        # pose.only_buckets references bucket indices — validate against the
        # resolved bucket list (pose itself is validated earlier, before buckets
        # exist). Fail loud on a restriction that could never apply.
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

        # Resolve constructor/argument buckets first: their accumulation overrides
        # must not bypass the full-batch encoder-feature slicing guard.
        self._encoder_processor = self._setup_process_encoder()
        self._apply_preprocess_transforms()

        self._initialize_attributes()
        self.initialize_trainer_utils()
        self._runtime_trace("__init__.end")

    @staticmethod
    def _stack_per_example_outputs(per_example: list[dict[str, tp.Any]]) -> dict[str, tp.Any]:
        """Stack per-example collator outputs into batched arrays and sideband lists.

        Concatenates or stacks JAX arrays from individually collated examples
        into a single batched dictionary. Arrays with a leading dimension of 1
        are concatenated; others are stacked. Reward sideband keys (``tools`` or
        keys where any example carries a JSON-like text sideband value) are
        unioned across all examples and preserved as per-example Python lists
        with ``None`` entries intact for examples that lack that key.

        Args:
            per_example: List of dicts, each from collating one example.

        Returns:
            A dict mapping keys to batched JAX arrays or sideband Python lists,
            or an empty dict if ``per_example`` is empty or contains non-dict entries.
        """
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
        """Register a lifecycle callback instance (or no-argument class) once by identity.

        Returns:
            The registered callback instance, useful for inspecting callback results.
        """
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
        """Return ``state`` with its graph in training mode (only the static graphdef changes)."""
        import spectrax as spx

        module = state.model
        if getattr(module, "_spx_training", True):
            return state
        return state.replace(graphdef=spx.export(module.train())[0])

    @staticmethod
    def _apply_runtime_model_config_overrides_to_state(
        state: EasyDeLState | None,
        arguments: TrainingArguments,
    ) -> None:
        """Propagate training argument overrides onto a model state's config.

        Certain training arguments (e.g. ``lmhead_chunksize``) need to be
        reflected in the model configuration attached to a given state so
        that the model forward pass picks them up at runtime.  This static
        method writes those values into ``state.model.config`` in-place.

        Args:
            state: The model state whose config should be updated.  If
                ``None``, the call is a no-op.
            arguments: The training arguments containing the override values.
                Currently inspects ``arguments.lmhead_chunksize``.

        Returns:
            None.  The state's config is mutated in-place.
        """
        if state is None:
            return

        lmhead_chunksize = getattr(arguments, "lmhead_chunksize", None)
        if lmhead_chunksize is None:
            return

        model = getattr(state, "model", None)
        config = getattr(model, "config", None)
        if config is None:
            return

        config.lmhead_chunksize = int(lmhead_chunksize)

    def _apply_runtime_model_config_overrides(self) -> None:
        """Apply runtime model config overrides to all tracked model states.

        Iterates over the primary ``model_state`` as well as any auxiliary
        states that may exist on the trainer (``reference_state``,
        ``ref_state``, ``teacher_state``) and delegates to
        :meth:`_apply_runtime_model_config_overrides_to_state` for each.
        This ensures that training-argument-driven config values such as
        ``lmhead_chunksize`` are consistently propagated to every model
        that participates in the training loop.
        """
        self._apply_runtime_model_config_overrides_to_state(self.model_state, self.arguments)
        for attr_name in self._RUNTIME_MODEL_OVERRIDE_STATE_ATTRS - {"model_state"}:
            self._apply_runtime_model_config_overrides_to_state(getattr(self, attr_name, None), self.arguments)

    def _shard_auxiliary_model_states(self) -> None:
        """Shard frozen/helper model states on their own meshes.

        Trainers such as DPO/GRPO/PPO keep reference or teacher states outside
        ``model_state``. Those states still participate in MPMD forwards, so
        their leaves must be placed consistently with their model stage meshes
        before any compiled auxiliary scorer sees them.
        """
        for attr_name in self._RUNTIME_MODEL_OVERRIDE_STATE_ATTRS - {"model_state"}:
            state = getattr(self, attr_name, None)
            if not isinstance(state, EasyDeLState):
                continue
            mesh = getattr(getattr(state, "model", None), "mesh", None)
            if mesh is None:
                continue
            object.__setattr__(self, attr_name, state.shard_state(mesh=mesh))

    def _apply_step_start_point(self) -> None:
        """Initialize a fresh training state from ``step_start_point`` when requested."""
        requested_step_value = self.arguments.step_start_point
        if self.model_state is None or requested_step_value is None:
            return

        requested_step = int(requested_step_value)
        force_step_start_point = self.arguments.force_step_start_point
        current_step = int(jax.device_get(self.model_state.step))
        step_dtype = getattr(self.model_state.step, "dtype", jnp.int32)
        normalized_step = jnp.asarray(requested_step, dtype=step_dtype)
        if isinstance(self.model_state.step, jax.Array):
            step_sharding = getattr(self.model_state.step, "sharding", None)
            if isinstance(step_sharding, jax.sharding.Sharding):
                normalized_step = jax.device_put(jax.device_get(normalized_step), step_sharding)
        if current_step == requested_step:
            if not isinstance(self.model_state.step, jax.Array):
                self.model_state = self.model_state.replace(step=normalized_step)
            return
        if current_step != 0 and not self._resumed_from_checkpoint and not force_step_start_point:
            logger.warning(
                f"Ignoring step_start_point={requested_step} because model_state.step is already "
                f"{current_step}. Use a fresh state, checkpoint resume, or set "
                "`force_step_start_point=True` to override it."
            )
            return

        self.model_state = self.model_state.replace(step=normalized_step)
        if self._resumed_from_checkpoint:
            logger.info(
                f"Overrode resumed checkpoint step from {current_step} to {requested_step} via step_start_point."
            )
        elif force_step_start_point and current_step != 0:
            logger.info(
                f"Force-overrode loaded state step from {current_step} to {requested_step} via `force_step_start_point`."
            )
        else:
            logger.info(f"Initialized model_state.step to {requested_step} from step_start_point.")

    def _apply_step_start_point_to_optimizer_state(self) -> None:
        """Align optimizer and scheduler counters with ``step_start_point``."""
        requested_step_value = getattr(self.arguments, "step_start_point", None)
        if (
            self.model_state is None
            or requested_step_value is None
            or getattr(self.model_state, "opt_state", None) is None
        ):
            return

        requested_step = int(requested_step_value)
        if int(jax.device_get(self.model_state.step)) != requested_step:
            return

        updated = {"changed": False}

        def _count_value_like(leaf):
            leaf_dtype = getattr(leaf, "dtype", getattr(self.model_state.step, "dtype", jnp.int32))
            value = jnp.asarray(requested_step, dtype=leaf_dtype)
            leaf_shape = tuple(getattr(leaf, "shape", ()))
            if leaf_shape != ():
                value = jnp.full(leaf_shape, requested_step, dtype=leaf_dtype)
            if isinstance(leaf, jax.Array):
                leaf_sharding = getattr(leaf, "sharding", None)
                if isinstance(leaf_sharding, jax.sharding.Sharding):
                    value = jax.device_put(jax.device_get(value), leaf_sharding)
            return value

        def _has_named_count(node) -> bool:
            return hasattr(node, "_replace") and "count" in getattr(node, "_fields", ())

        def _has_replaceable_count(node) -> bool:
            if node is None:
                return False
            if _has_named_count(node):
                return True
            inner_state = getattr(node, "inner_state", None)
            return inner_state is not None and _has_named_count(inner_state)

        def _seed_count_object(node):
            if not _has_replaceable_count(node):
                return node
            replacements = {}
            if _has_named_count(node):
                replacements["count"] = _count_value_like(node.count)
            inner_state = getattr(node, "inner_state", None)
            if inner_state is not None and _has_named_count(inner_state):
                replacements["inner_state"] = inner_state._replace(count=_count_value_like(inner_state.count))
            if not replacements:
                return node
            updated["changed"] = True
            return node._replace(**replacements)

        def _seed_count(path, leaf):
            """Replace optimizer 'count' leaves with the requested step value.

            Used as a ``tree_map_with_path`` function to walk the optimizer
            state tree and set any leaf named ``count`` to the target step,
            aligning scheduler/optimizer counters with ``step_start_point``.

            Args:
                path: The pytree path to the current leaf.
                leaf: The current leaf value in the optimizer state tree.

            Returns:
                The leaf replaced with ``requested_step`` if it is a count
                leaf, otherwise the original leaf unchanged.
            """
            if not path:
                return leaf
            key = path[-1]
            key_name = getattr(key, "name", None)
            key_name = key_name if key_name is not None else getattr(key, "key", None)
            if key_name != "count":
                return leaf
            updated["changed"] = True
            return _count_value_like(leaf)

        opt_state = jax.tree_util.tree_map(
            _seed_count_object,
            self.model_state.opt_state,
            is_leaf=_has_replaceable_count,
        )
        opt_state = jax.tree_util.tree_map_with_path(_seed_count, opt_state)
        if updated["changed"]:
            self.model_state = self.model_state.replace(opt_state=opt_state)
            logger.info(f"Aligned optimizer/scheduler counters to step_start_point={requested_step}.")

    @staticmethod
    def _is_memory_oom_exception(exc: BaseException) -> bool:
        """Determine whether an exception represents an out-of-memory error.

        The method converts the exception's type name and message to
        lowercase and checks for the presence of known OOM marker strings
        that are emitted by JAX, XLA, CUDA, and cuDNN runtimes.

        Args:
            exc: The exception instance to inspect.

        Returns:
            ``True`` if any recognised OOM marker is found in the
            exception's string representation, ``False`` otherwise.
        """
        message = f"{type(exc).__name__}: {exc}".lower()
        markers = (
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
        return any(marker in message for marker in markers)

    def _memory_optimization_trainer_name(self) -> str:
        """Return a human-readable trainer name for memory optimization messages.

        If a ``trainer_prefix`` is set in the training arguments, it is
        used as-is (after stripping whitespace).  Otherwise, the concrete
        class name of the trainer instance is returned.

        Returns:
            A string identifying the trainer, suitable for inclusion in
            user-facing hint messages.
        """
        prefix = self.arguments.trainer_prefix
        if isinstance(prefix, str) and prefix.strip():
            return prefix.strip()
        return type(self).__name__

    def _memory_optimization_hints(self) -> list[str]:
        """Inspect training arguments and build a list of memory optimization hints.

        Each hint is a human-readable string describing a chunking or
        capping parameter in :class:`TrainingArguments` that, if adjusted,
        could reduce peak memory usage.  The method examines parameters
        such as ``logprob_vocab_chunk_size``, ``lmhead_chunksize``,
        ``logits_chunk_size``, ``ref_logps_chunk_size``,
        ``completion_chunk_size``, and ``max_loss_completion_tokens``.
        For each parameter that is currently set, a suggestion to lower
        it is produced; for each parameter that is disabled, a suggestion
        to enable it is produced.

        Returns:
            A list of hint strings.  An empty list is returned when no
            actionable suggestions can be made (e.g. ``arguments`` is
            ``None``).
        """
        args = self.arguments
        if args is None:
            return []

        hints: list[str] = []

        def _add(text: str) -> None:
            """Append a hint string if it is not already present in the list."""
            if text not in hints:
                hints.append(text)

        def _int_attr(name: str) -> int | None:
            """Get an integer attribute from the training arguments by name.

            Args:
                name: The attribute name to look up on ``args``.

            Returns:
                The attribute value cast to int, or None if not set.
            """
            value = getattr(args, name, None)
            if value is None:
                return None
            return int(value)

        logprob_chunk_raw = getattr(args, "logprob_vocab_chunk_size", None)
        if hasattr(args, "logprob_vocab_chunk_size"):
            if logprob_chunk_raw is not None and int(logprob_chunk_raw) > 0:
                logprob_vocab_chunk_size = int(logprob_chunk_raw)
                lowered = max(logprob_vocab_chunk_size // 2, 1)
                _add(
                    "`logprob_vocab_chunk_size` "
                    f"(current: {logprob_vocab_chunk_size}): lower it to `{lowered}` or `512` "
                    "to reduce peak memory during vocab-side log-prob and entropy computation."
                )
            else:
                _add(
                    "`logprob_vocab_chunk_size` (current: disabled): enable it with a value like "
                    "`1024` or `2048` to chunk vocab-side log-prob and entropy computation."
                )

        lmhead_chunksize = getattr(args, "lmhead_chunksize", None)
        if lmhead_chunksize is not None:
            lowered = max(int(lmhead_chunksize) // 2, 1)
            _add(
                "`lmhead_chunksize` "
                f"(current: {lmhead_chunksize}): lower it to `{lowered}` or `512` "
                "to chunk the LM-head projection over the sequence dimension."
            )
        elif hasattr(args, "lmhead_chunksize"):
            _add(
                "`lmhead_chunksize` (current: disabled): enable it with a value like `2048` or `4096` "
                "to chunk the LM-head projection over the sequence dimension."
            )

        if hasattr(args, "logits_chunk_size"):
            logits_chunk_size = _int_attr("logits_chunk_size")
            if logits_chunk_size is not None and logits_chunk_size > 0:
                lowered = max(logits_chunk_size // 2, 1)
                _add(
                    "`logits_chunk_size` "
                    f"(current: {logits_chunk_size}): lower it to `{lowered}` or `2048` "
                    "to compute distillation KL loss over smaller token chunks."
                )
            else:
                _add(
                    "`logits_chunk_size` (current: disabled): enable it with a value like `2048` or `4096` "
                    "to avoid materializing full `[batch, seq, vocab]` distillation logits."
                )

        if hasattr(args, "ref_logps_chunk_size"):
            ref_logps_chunk_size = _int_attr("ref_logps_chunk_size")
            if ref_logps_chunk_size is not None and ref_logps_chunk_size > 0:
                lowered = max(ref_logps_chunk_size // 2, 1)
                _add(
                    "`ref_logps_chunk_size` "
                    f"(current: {ref_logps_chunk_size}): lower it to `{lowered}` to chunk the reference-model "
                    "log-prob pass over smaller batches."
                )
            else:
                _add(
                    "`ref_logps_chunk_size` (current: disabled): enable it with a value like `2` or `4` "
                    "to chunk reference-model log-prob computation."
                )

        if hasattr(args, "completion_chunk_size"):
            completion_chunk_size = _int_attr("completion_chunk_size")
            if completion_chunk_size is not None and completion_chunk_size > 0:
                lowered = max(completion_chunk_size // 2, 1)
                _add(
                    "`completion_chunk_size` "
                    f"(current: {completion_chunk_size}): lower it to `{lowered}` to process completion-loss "
                    "batches in smaller chunks."
                )
            else:
                _add(
                    "`completion_chunk_size` (current: disabled): enable it with a value like `2` or `4` "
                    "to chunk completion-loss computation."
                )

        if hasattr(args, "max_loss_completion_tokens"):
            max_loss_completion_tokens = _int_attr("max_loss_completion_tokens")
            if max_loss_completion_tokens is not None and max_loss_completion_tokens > 0:
                lowered = max(max_loss_completion_tokens // 2, 1)
                _add(
                    "`max_loss_completion_tokens` "
                    f"(current: {max_loss_completion_tokens}): lower it to `{lowered}` "
                    "to cap the completion tokens that participate in the loss."
                )
            else:
                _add(
                    "`max_loss_completion_tokens` (current: disabled): set it to a cap like `2048` or `4096` "
                    "to truncate the loss-bearing completion window."
                )

        total_batch_size = _int_attr("total_batch_size")
        if total_batch_size is not None:
            lowered = max(total_batch_size // 2, 1)
            _add(
                "`total_batch_size` "
                f"(current: {total_batch_size}): lower it to `{lowered}` "
                "to shrink per-step activation and temporary-buffer memory."
            )

        gradient_accumulation_steps = _int_attr("gradient_accumulation_steps")
        if gradient_accumulation_steps is not None:
            next_steps = max(gradient_accumulation_steps + 1, 2)
            _add(
                "`gradient_accumulation_steps` "
                f"(current: {gradient_accumulation_steps}): raise it to `{next_steps}` or higher after lowering "
                "`total_batch_size` if you need to preserve the effective batch size."
            )

        prompt_length = _int_attr("max_prompt_length")
        if prompt_length is not None:
            lowered = max(prompt_length // 2, 1)
            _add(
                "`max_prompt_length` "
                f"(current: {prompt_length}): lower it to `{lowered}` to reduce prompt-side attention and activation memory."
            )

        completion_length = _int_attr("max_completion_length")
        if completion_length is not None:
            lowered = max(completion_length // 2, 1)
            _add(
                "`max_completion_length` "
                f"(current: {completion_length}): lower it to `{lowered}` to reduce completion-side attention, logits, and loss memory."
            )

        max_length = _int_attr("max_length")
        if max_length is not None and prompt_length is None and completion_length is None:
            lowered = max(max_length // 2, 1)
            _add(
                "`max_length` "
                f"(current: {max_length}): lower it to `{lowered}` to cut sequence length and attention memory."
            )

        max_new_tokens = _int_attr("max_new_tokens")
        if max_new_tokens is not None:
            lowered = max(max_new_tokens // 2, 1)
            _add(
                f"`max_new_tokens` (current: {max_new_tokens}): lower it to `{lowered}` to shorten generated sequences."
            )

        num_return_sequences = _int_attr("num_return_sequences")
        if num_return_sequences is not None and num_return_sequences > 1:
            lowered = max(num_return_sequences // 2, 1)
            _add(
                "`num_return_sequences` "
                f"(current: {num_return_sequences}): lower it to `{lowered}` or `1` "
                "to generate fewer completions per prompt."
            )

        num_generations_per_prompt = _int_attr("num_generations_per_prompt")
        if num_generations_per_prompt is not None and num_generations_per_prompt > 1:
            lowered = max(num_generations_per_prompt // 2, 1)
            _add(
                "`num_generations_per_prompt` "
                f"(current: {num_generations_per_prompt}): lower it to `{lowered}` or `1` "
                "to generate fewer completions per prompt."
            )

        return hints

    def _format_memory_optimization_hints(self) -> str | None:
        """Format memory optimization hints into a single multiline message.

        Calls :meth:`_memory_optimization_hints` and, if any hints are
        available, assembles them into a bulleted list preceded by a
        header that includes the trainer name.

        Returns:
            A formatted string ready for display to the user, or ``None``
            if there are no hints to show.
        """
        hints = self._memory_optimization_hints()
        if not hints:
            return None
        lines = [f"Memory optimization techniques available for trainer `{self._memory_optimization_trainer_name()}`:"]
        lines.extend(f"- {hint}" for hint in hints)
        return "\n".join(lines)

    def _augment_memory_oom_exception(self, exc: BaseException) -> RuntimeError:
        """Wrap an OOM exception with actionable memory optimization hints.

        Creates a new :class:`jax.errors.JaxRuntimeError` whose message
        contains the original exception text followed by the formatted
        hint block produced by :meth:`_format_memory_optimization_hints`.
        This gives users immediate guidance on which training arguments
        to tune when they encounter an out-of-memory error.

        Args:
            exc: The original OOM exception to augment.

        Returns:
            A ``JaxRuntimeError`` containing the original message plus
            any available memory optimization suggestions.
        """
        hint_text = self._format_memory_optimization_hints()
        message = [str(exc)]
        if hint_text is not None:
            message.extend(["", hint_text])
        return jax.errors.JaxRuntimeError("\n".join(message))

    @staticmethod
    def _normalize_esurge_prompts(
        prompts: tp.Any,
        apply_chat_template: bool,
    ) -> list[str | list[dict[str, str]]]:
        """Normalize user-provided prompts into strings or chat conversations.

        Args:
            prompts: A single prompt or list of prompts in any supported
                shape (string, dict, or list of message dicts).
            apply_chat_template: When ``True``, bare strings are wrapped as
                a single ``user`` chat message so they can flow through the
                processor's chat template.

        Returns:
            A list whose elements are either plain strings (no chat
            template) or lists of role/content dicts ready for chat
            templating.
        """

        def _normalize_single(item: tp.Any) -> str | list[dict[str, str]]:
            """Normalize a single prompt item into a string or chat message list.

            Handles dicts (with ``role``/``content`` or ``prompt``/``text`` keys),
            lists of messages, and plain strings. When ``apply_chat_template`` is
            True, bare strings are wrapped as a user chat message.

            Args:
                item: A prompt in any supported format (str, dict, or list).

            Returns:
                A plain string or a list of chat-message dicts.
            """
            if isinstance(item, list):
                if not item:
                    return ""
                if isinstance(item[0], dict):
                    return item
                if len(item) == 1 and isinstance(item[0], list):
                    return _normalize_single(item[0])
                return str(item)

            if isinstance(item, dict):
                if "role" in item and "content" in item:
                    return [item]
                for key in ("prompt", "text", "content"):
                    if key in item:
                        return _normalize_single(item[key])
                return str(item)

            if apply_chat_template:
                return [{"role": "user", "content": str(item)}]
            return str(item)

        if isinstance(prompts, list):
            if not prompts:
                return []
            if isinstance(prompts[0], dict):
                return [_normalize_single(prompts)]
            return [_normalize_single(p) for p in prompts]
        return [_normalize_single(prompts)]

    @staticmethod
    def _decode_prompt_batch(
        processor: PreTrainedTokenizerBase | None,
        input_ids: jax.Array | np.ndarray,
        skip_special_tokens: bool = True,
        pad_token_id: int | None = None,
        pop_pad_tokens: bool = False,
        attention_mask: jax.Array | np.ndarray | None = None,
    ) -> list[str]:
        """Decode a batch of token IDs into prompt strings.

        Args:
            processor: Tokenizer or processor with a ``decode`` method.
            input_ids: Token ID array of shape ``(batch, seq_len)`` or ``(seq_len,)``.
            skip_special_tokens: Whether to strip special tokens during decoding.
            pad_token_id: Explicit pad token ID for stripping; inferred from
                ``processor`` if not provided and ``pop_pad_tokens`` is True.
            pop_pad_tokens: If True, remove padding tokens before decoding.
            attention_mask: Optional mask used to identify real (non-pad) tokens.

        Returns:
            A list of decoded prompt strings, one per sequence in the batch.

        Raises:
            ValueError: If ``processor`` is None or lacks a ``decode`` method.
        """
        if processor is None or not hasattr(processor, "decode"):
            raise ValueError("Cannot decode input_ids to prompts without a valid processor")
        array = np.asarray(input_ids)
        if array.ndim == 1:
            array = array[None, :]

        mask = None
        if attention_mask is not None:
            mask = np.asarray(attention_mask)
            if mask.ndim == 1:
                mask = mask[None, :]

        if pop_pad_tokens and pad_token_id is None:
            pad_token_id = (
                getattr(processor, "pad_token_id", None)
                or getattr(getattr(processor, "tokenizer", None), "pad_token_id", None)
                or 0
            )
        prompts: list[str] = []
        for i, seq in enumerate(array):
            if pop_pad_tokens:
                if mask is not None:
                    # Use attention_mask to reliably extract real tokens
                    seq = seq[mask[i].astype(bool)]
                elif pad_token_id is not None:
                    seq = seq[seq != pad_token_id]
            prompts.append(processor.decode(seq, skip_special_tokens=skip_special_tokens))
        return prompts

    @staticmethod
    def _coerce_generation_texts(
        values: str | collections.abc.Sequence[tp.Any] | None,
        *,
        fallback: str | collections.abc.Sequence[tp.Any] | None = None,
    ) -> list[str]:
        """Normalize generation text outputs into a list of strings.

        Args:
            values: The primary text value (string, sequence, or ``None``).
            fallback: Alternate value used when ``values`` is ``None``.

        Returns:
            A list of strings.  An empty list is returned when both
            ``values`` and ``fallback`` are ``None``.
        """
        source = values if values is not None else fallback
        if source is None:
            return []
        if isinstance(source, str):
            return [source]
        if isinstance(source, collections.abc.Sequence):
            return [item if isinstance(item, str) else str(item) for item in source]
        return [str(source)]

    @staticmethod
    def _coerce_optional_generation_texts(
        values: str | collections.abc.Sequence[tp.Any] | None,
        *,
        target_len: int,
    ) -> list[str | None]:
        """Normalize optional generation text metadata to a fixed-length list.

        Args:
            values: Per-sample text metadata (string, sequence, or ``None``).
            target_len: Desired output length; the result is padded with
                ``None`` or truncated to match.

        Returns:
            A list of length ``target_len`` whose elements are strings or
            ``None``.
        """
        if values is None:
            return [None] * target_len
        if isinstance(values, str):
            normalized: list[str | None] = [values]
        elif isinstance(values, collections.abc.Sequence):
            normalized = [item if isinstance(item, str) else (None if item is None else str(item)) for item in values]
        else:
            normalized = [str(values)]
        if len(normalized) < target_len:
            normalized.extend([None] * (target_len - len(normalized)))
        return normalized[:target_len]

    @staticmethod
    def _warn_on_ungradeable_completions(
        *,
        clean_texts: collections.abc.Sequence[str | None] | None,
        raw_texts: collections.abc.Sequence[str | None] | None,
        truncated: collections.abc.Sequence[tp.Any] | None,
    ) -> None:
        """Warn when rollouts cannot produce a reward signal at all.

        Reward functions score the parsed completion text. A reasoning model
        whose chat template prefills ``<think>`` and never emits ``</think>``
        within the completion budget leaves that parsed text empty, so every
        reward is 0 no matter how long training runs and no matter how good the
        underlying generation is. Nothing else surfaces this: the run looks
        healthy, gradients flow, and only a flat zero reward hints at it.

        Distinguishing empty-parsed-but-non-empty-raw is what makes the warning
        actionable, because it separates "the policy said nothing" from "the
        policy said plenty but none of it survived parsing".

        Args:
            clean_texts: Parsed per-completion text handed to reward functions.
            raw_texts: Pre-parse per-completion text, when available.
            truncated: Per-completion truncation flags (``True`` when the
                completion hit the length cap).
        """
        if not clean_texts:
            return
        total = len(clean_texts)
        empty_indices = [i for i, text in enumerate(clean_texts) if not (text or "").strip()]
        if not empty_indices:
            return
        empty_fraction = len(empty_indices) / total
        if empty_fraction < 0.5:
            return

        raw_list = list(raw_texts or [])
        nonempty_raw = sum(1 for i in empty_indices if i < len(raw_list) and (raw_list[i] or "").strip())
        truncated_list = list(truncated or [])
        truncated_count = sum(1 for i in empty_indices if i < len(truncated_list) and truncated_list[i])

        if nonempty_raw:
            logger.warn_once(
                "%.0f%% of completions (%d/%d) parsed to empty text, but %d of those generated non-empty output "
                "before parsing, and %d hit the length cap. Reward functions score the parsed text, so these "
                "rollouts are ungradeable and their reward is structurally 0 regardless of training. This is the "
                "signature of a reasoning template that opens a thinking block the completion budget is too small "
                "to close: raise the completion budget past the typical reasoning length, or disable thinking in "
                "the chat template.",
                empty_fraction * 100.0,
                len(empty_indices),
                total,
                nonempty_raw,
                truncated_count,
            )
            return
        logger.warn_once(
            "%.0f%% of completions (%d/%d) are empty, %d of them after hitting the length cap. Reward functions "
            "score completion text, so these rollouts contribute no learning signal.",
            empty_fraction * 100.0,
            len(empty_indices),
            total,
            truncated_count,
        )

    @staticmethod
    def _coerce_generation_metadata_list(
        values: collections.abc.Sequence[tp.Any] | tp.Any | None,
        *,
        target_len: int,
    ) -> list[tp.Any | None]:
        """Normalize non-text generation metadata to a fixed-length list.

        Args:
            values: Per-sample metadata (any type, sequence, or ``None``).
            target_len: Desired output length; padded with ``None`` or
                truncated as required.

        Returns:
            A list of length ``target_len``.  Scalars are wrapped into a
            singleton list before padding/truncation.
        """
        if values is None:
            return [None] * target_len
        if isinstance(values, collections.abc.Sequence) and not isinstance(values, (str, bytes)):
            normalized = list(values)
        else:
            normalized = [values]
        if len(normalized) < target_len:
            normalized.extend([None] * (target_len - len(normalized)))
        return normalized[:target_len]

    @staticmethod
    def _coerce_mapping_like(value: tp.Any) -> tp.Any:
        """Coerce JSON-string payloads into mapping-like objects when possible.

        Args:
            value: Any value; strings are attempted to be parsed as JSON.

        Returns:
            The parsed JSON object when ``value`` was a valid JSON string;
            otherwise ``value`` unchanged.
        """
        if isinstance(value, str):
            try:
                return json.loads(value)
            except Exception:
                return value
        return value

    @classmethod
    def _normalize_tool_call_payloads(cls, tool_calls: tp.Any) -> list[dict[str, tp.Any]]:
        """Normalize structured tool-call payloads for chat-template rendering.

        Accepts dicts, pydantic-style models with ``model_dump``, or objects
        with ``id``/``type``/``function`` attributes and produces a list of
        plain dicts where ``function.arguments`` is always a mapping.

        Args:
            tool_calls: Sequence of tool-call descriptors in any supported
                format.  Non-sequences and bytes/str are treated as empty.

        Returns:
            A list of normalized tool-call dicts ready for chat-template
            consumption; empty when no usable entries are found.
        """
        if not isinstance(tool_calls, collections.abc.Sequence) or isinstance(tool_calls, (str, bytes)):
            return []

        normalized_calls: list[dict[str, tp.Any]] = []
        for raw_call in tool_calls:
            if isinstance(raw_call, dict):
                call = dict(raw_call)
            elif hasattr(raw_call, "model_dump"):
                try:
                    call = dict(raw_call.model_dump(exclude_none=True))
                except Exception:
                    continue
            else:
                function_payload = getattr(raw_call, "function", None)
                call = {}
                call_id = getattr(raw_call, "id", None)
                call_type = getattr(raw_call, "type", None)
                if call_id is not None:
                    call["id"] = call_id
                if call_type is not None:
                    call["type"] = call_type
                if function_payload is not None:
                    if hasattr(function_payload, "model_dump"):
                        try:
                            call["function"] = dict(function_payload.model_dump(exclude_none=True))
                        except Exception:
                            pass
                    else:
                        function_dict: dict[str, tp.Any] = {}
                        function_name = getattr(function_payload, "name", None)
                        function_arguments = getattr(function_payload, "arguments", None)
                        if function_name is not None:
                            function_dict["name"] = function_name
                        if function_arguments is not None:
                            function_dict["arguments"] = function_arguments
                        if function_dict:
                            call["function"] = function_dict
                if not call:
                    continue

            function_payload = call.get("function")
            if isinstance(function_payload, dict):
                function_dict = dict(function_payload)
                arguments = cls._coerce_mapping_like(function_dict.get("arguments"))
                if arguments is None:
                    arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {"value": str(arguments)}
                function_dict["arguments"] = arguments
                call["function"] = function_dict
            elif isinstance(function_payload, str):
                coerced = cls._coerce_mapping_like(function_payload)
                if isinstance(coerced, dict):
                    call["function"] = coerced

            normalized_calls.append(call)
        return normalized_calls

    def _build_structured_assistant_messages(
        self,
        contents: list[str],
        *,
        tool_calls: list[tp.Any | None] | None = None,
    ) -> list[list[dict[str, tp.Any]]]:
        """Build assistant message payloads with normalized tool calls when present.

        Args:
            contents: Per-completion assistant text content.
            tool_calls: Optional per-completion list of structured tool-call
                payloads aligned one-to-one with ``contents``.  ``None``
                items signal "no tool calls".

        Returns:
            A list (one per completion) of single-message lists in the
            ``[{"role": "assistant", ...}]`` shape, with optional
            ``tool_calls`` entries appended after normalization.
        """
        if tool_calls is None:
            tool_call_records = [None] * len(contents)
        else:
            tool_call_records = self._coerce_generation_metadata_list(tool_calls, target_len=len(contents))

        messages: list[list[dict[str, tp.Any]]] = []
        for content, tool_call_payload in zip(contents, tool_call_records, strict=False):
            message: dict[str, tp.Any] = {"role": "assistant", "content": content}
            normalized_tool_calls = self._normalize_tool_call_payloads(tool_call_payload)
            if normalized_tool_calls:
                message["tool_calls"] = normalized_tool_calls
            messages.append([message])
        return messages

    def _reward_chat_template_tools(self) -> list[dict[str, tp.Any]] | None:
        """Resolve optional tool schemas for reward-side chat-template rendering.

        Returns:
            The list of tool schemas declared on ``self.arguments.tool_schemas``
            when it is a list; otherwise ``None``.
        """
        arguments = getattr(self, "arguments", None)
        if arguments is None:
            return None
        tool_schemas = getattr(arguments, "tool_schemas", None)
        return tool_schemas if isinstance(tool_schemas, list) else None

    def _build_reward_call_kwargs(
        self,
        reward_func: tp.Callable[..., tp.Any],
        *,
        prompts: tp.Any,
        completions: tp.Any,
        max_length: int,
        raw_completions: tp.Any | None = None,
        prompt_texts: list[str] | None = None,
        completion_texts: list[str] | None = None,
        raw_text: list[str] | None = None,
        reasoning: list[str | None] | None = None,
        tool_calls: list[tp.Any | None] | None = None,
        finish_reason: list[str | None] | None = None,
        truncated: list[bool | None] | None = None,
        completion_length: list[int] | None = None,
        completion_ids: list[list[int]] | None = None,
        batch: dict[str, tp.Any] | None = None,
        **extra_kwargs: tp.Any,
    ) -> dict[str, tp.Any]:
        """Build filtered kwargs for callable reward functions.

        Inspects the signature of ``reward_func`` and forwards only those
        kwargs that the function actually accepts, avoiding ``TypeError``
        for reward implementations that don't request the full payload.

        Args:
            reward_func: The reward callable whose signature is inspected.
            prompts: Tokenized or text prompts.
            completions: Tokenized or text completions.
            max_length: Maximum sequence length used during generation.
            raw_completions: Raw completion ids prior to truncation/decoding.
            prompt_texts: Decoded prompt strings (if available).
            completion_texts: Decoded completion strings (if available).
            raw_text: Raw, unstripped completion strings.
            reasoning: Per-completion reasoning text (when split out).
            tool_calls: Per-completion structured tool-call payloads.
            finish_reason: Per-completion generation stop reason
                ("stop"/"length"/"eos_token"/"abort"; ``None`` if unreported).
            truncated: Per-completion bool, ``True`` when generation hit the
                length cap (``finish_reason == "length"``); ``None`` if unknown.
            completion_length: Per-completion generated-token count.
            completion_ids: Per-completion list of generated token ids
                (padding trimmed).
            batch: The original batch dict (for side-channel access).
            **extra_kwargs: Additional fields to expose to the reward function.

        Returns:
            A dict containing only the kwargs accepted by ``reward_func``.
        """
        return filter_kwargs_for_callable(
            reward_func,
            {
                "prompts": prompts,
                "completions": completions,
                "raw_completions": raw_completions,
                "prompt_texts": prompt_texts,
                "completion_texts": completion_texts,
                "raw_text": raw_text,
                "reasoning": reasoning,
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
                "truncated": truncated,
                "completion_length": completion_length,
                "completion_ids": completion_ids,
                "max_length": max_length,
                "batch": batch,
                **extra_kwargs,
            },
        )

    @staticmethod
    def _extract_reward_batch_sidechannels(batch: tp.Any) -> dict[str, tp.Any]:
        """Preserve non-numeric batch columns needed by callable reward functions.

        ``_purify_batch`` keeps only numeric arrays, so string or structured
        columns (gold ``answer``, ``verification_info``, ``tools``, ...) would
        never reach a reward function. They are returned here as one Python
        value per example.

        Args:
            batch: The current batch (dict, list of dicts, or other shape).

        Returns:
            A dict mapping each non-numeric column to a per-example list;
            empty when there is none.
        """

        def _is_numeric(values) -> bool:
            def _numeric_dtype(arr) -> bool:
                return is_numeric_dtype(arr.dtype)

            try:
                arr = np.asarray(values)
            except (ValueError, TypeError):
                arr = None
            if arr is not None and arr.dtype != object:
                return _numeric_dtype(arr)
            # Ragged numeric rows (unpadded token ids) are still numeric columns.
            try:
                return bool(values) and all(v is not None and _numeric_dtype(np.asarray(v)) for v in values)
            except (ValueError, TypeError):
                return False

        if isinstance(batch, dict):
            out = {}
            for key, value in batch.items():
                if isinstance(value, tuple):
                    value = list(value)
                elif isinstance(value, (np.ndarray, jax.Array)):
                    if _is_numeric(value) and key != "tools":
                        continue
                    value = np.asarray(jax.device_get(value), dtype=object).tolist()
                if isinstance(value, list) and (key == "tools" or not _is_numeric(value)):
                    out[key] = value
            return out

        if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict):
            out = {}
            for key in batch[0]:
                values = [example.get(key) for example in batch]
                if all(v is None for v in values):
                    continue
                if key == "tools" or not _is_numeric(values):
                    out[key] = values
            return out
        return {}

    @staticmethod
    def _completion_aligned_reward_batch(
        reward_batch: dict[str, tp.Any],
        sidechannels: dict[str, tp.Any],
        *,
        prompt_count: int,
        completion_count: int,
    ) -> dict[str, tp.Any]:
        """Repeat prompt-level side-channel columns so they line up with the generated completions.

        Args:
            reward_batch: Purified batch merged with the side channels.
            sidechannels: Columns returned by ``_extract_reward_batch_sidechannels``.
            prompt_count: Number of prompts in the batch.
            completion_count: Number of completions scored (``prompt_count * G``).

        Returns:
            ``reward_batch`` with each side-channel column expanded to one row per completion.
        """
        if not sidechannels:
            return reward_batch
        from .reward_protocol import align_reward_sidechannels

        try:
            aligned = align_reward_sidechannels(
                {key: reward_batch[key] for key in sidechannels if key in reward_batch},
                prompt_count=int(prompt_count),
                completion_count=int(completion_count),
            )
        except ValueError as exc:
            logger.warn_once(f"reward side-channel columns left prompt-aligned: {exc}")
            return reward_batch
        return {**reward_batch, **aligned}

    @staticmethod
    def _peek_first_example(dataset: tp.Any) -> tp.Any | None:
        """Retrieve the first example from a dataset without consuming it.

        Supports HF Datasets (indexing), iterables, dicts of datasets, and
        ``ShardedDataSource`` objects. Returns None if the dataset is empty
        or the first example cannot be retrieved.

        Args:
            dataset: Any dataset-like object to peek into.

        Returns:
            The first example, or None if unavailable.
        """
        if dataset is None:
            return None
        if isinstance(dataset, dict):
            for item in dataset.values():
                return BaseTrainer._peek_first_example(item)
            return None
        try:
            return dataset[0]
        except Exception:
            pass
        try:
            return next(iter(dataset))
        except Exception:
            pass
        try:
            shard_names = getattr(dataset, "shard_names", None)
            open_shard = getattr(dataset, "open_shard", None)
            if shard_names and open_shard:
                return next(iter(open_shard(shard_names[0])))
        except Exception:
            pass
        return None

    def _initialize_conversational_flags(self, train_dataset: tp.Any, eval_dataset: tp.Any) -> None:
        """Detect whether train and eval datasets use conversational format.

        Peeks at the first example of each dataset and sets
        ``self.train_is_conversational`` and ``self.eval_is_conversational``
        accordingly.

        Args:
            train_dataset: The training dataset to inspect.
            eval_dataset: The evaluation dataset to inspect.
        """
        from .prompt_utils import is_conversational

        self.train_is_conversational = False
        self.eval_is_conversational = False

        train_sample = self._peek_first_example(train_dataset)
        if train_sample is not None:
            self.train_is_conversational = is_conversational(train_sample)

        eval_sample = self._peek_first_example(eval_dataset)
        if eval_sample is not None:
            self.eval_is_conversational = is_conversational(eval_sample)

    @property
    def model(self):
        """Get the model instance.

        Returns:
            The model instance used for training
        """
        return self._model

    @property
    def mesh(self):
        """Get the device mesh for distributed computation.

        Returns:
            The device mesh used for sharding computations
        """
        return self.model.mesh

    @mesh.setter
    def mesh(self, val):
        """No-op setter for the mesh property.

        The mesh is derived from the model and cannot be set directly.
        Assignments are silently ignored.

        Args:
            val: The value to set (ignored).
        """
        return val

    @property
    def training_batch_size(self):
        """Calculate the effective training batch size.

        Returns:
            The effective batch size including gradient accumulation

        Notes
        -----
        The effective batch size is calculated as:
        total_batch_size * gradient_accumulation_steps
        """
        return self.arguments.total_batch_size * self.arguments.gradient_accumulation_steps

    def _length_is_exact(self, candidate: tp.Any) -> bool:
        """Best-effort signal for whether ``len(candidate)`` is an exact count.

        Filters and dynamic expansions can make ``len(...)`` return only an
        upper bound, in which case downstream step-count clamping must be
        more conservative.

        Args:
            candidate: A dataset-like object that may expose a ``_transform``
                or ``_source`` attribute used for introspection.

        Returns:
            ``True`` when the reported length is believed to be exact.
        """
        if candidate is None:
            return False

        transform = getattr(candidate, "_transform", None)
        if getattr(transform, "is_filter", False) or getattr(transform, "is_expand", False):
            return False

        source_type = type(candidate).__name__
        if source_type == "PackedShardedSource":
            return False

        nested = getattr(candidate, "_source", None)
        if nested is not None and source_type in {"TokenizedShardedSource", "TransformedShardedSource"}:
            return self._length_is_exact(nested)

        return True

    def _sum_known_shard_rows(self, source: ShardedDataSource | None) -> int | None:
        """Sum ``ShardInfo.num_rows`` when every shard advertises it.

        Args:
            source: A :class:`ShardedDataSource` to inspect.  ``None`` is
                treated as "no information".

        Returns:
            The total exact row count across all shards, or ``None`` when
            any shard fails to report ``num_rows``.
        """
        if source is None:
            return None
        try:
            shard_names = list(source.shard_names)
        except Exception:
            return None

        total = 0
        for shard_name in shard_names:
            try:
                info = source.get_shard_info(shard_name)
            except Exception:
                return None
            if info is None or info.num_rows is None:
                return None
            total += int(info.num_rows)
        return total

    def _discover_dataset_num_examples(
        self,
        dataset: "Dataset | IterableDataset | ShardedDataSource | None",
        *,
        source: ShardedDataSource | None = None,
    ) -> tuple[int | None, bool, str]:
        """Discover dataset cardinality from the most informative available object.

        Tries the sharded source first, then the underlying dataset, falling
        back to summing per-shard row counts when ``len(...)`` is not
        supported.

        Args:
            dataset: The user-supplied dataset (HF Dataset, IterableDataset,
                ShardedDataSource, or ``None``).
            source: An auxiliary :class:`ShardedDataSource` that may carry
                more accurate metadata than ``dataset`` itself.

        Returns:
            A tuple ``(num_examples, exact, label)`` where ``num_examples``
            is the discovered cardinality (or ``None``), ``exact`` indicates
            whether the value is exact, and ``label`` describes which source
            it came from.
        """
        candidates: list[tuple[str, tp.Any]] = []
        if source is not None:
            candidates.append(("sharded_source", source))
        if dataset is not None and dataset is not source:
            candidates.append(("dataset", dataset))

        for label, candidate in candidates:
            try:
                return len(candidate), self._length_is_exact(candidate), label
            except (TypeError, AttributeError):
                pass

            if isinstance(candidate, ShardedDataSource):
                total = self._sum_known_shard_rows(candidate)
                if total is not None:
                    return total, self._length_is_exact(candidate), label

        return None, False, "unknown"

    def _set_dataset_size_metadata(
        self,
        *,
        is_train: bool,
        resolution: _ResolvedStepCount,
    ) -> None:
        """Persist resolved dataset/step metadata onto the trainer instance.

        Stores the fields of *resolution* under ``_train_*`` or ``_eval_*``
        attribute names so that loggers and progress bars can surface
        "auto-discovered" / "auto-clamped" diagnostics.

        Args:
            is_train: Whether the resolution is for the training split
                (``True``) or evaluation split (``False``).
            resolution: The step-count resolution to persist.
        """
        prefix = "_train" if is_train else "_eval"
        setattr(self, f"{prefix}_dataset_num_examples", resolution.num_examples)
        setattr(self, f"{prefix}_dataset_num_examples_exact", resolution.num_examples_exact)
        setattr(self, f"{prefix}_dataset_size_source_label", resolution.source_label)
        setattr(self, f"{prefix}_dataset_steps_auto_discovered", resolution.auto_discovered)
        setattr(self, f"{prefix}_dataset_steps_auto_clamped", resolution.auto_clamped)

    def _resolve_step_count(
        self,
        dataset: "Dataset | IterableDataset | ShardedDataSource | None",
        *,
        source: ShardedDataSource | None,
        is_train: bool,
        drop_remainder: bool,
    ) -> _ResolvedStepCount:
        """Resolve configured steps and clamp to discovered dataset capacity when possible.

        Combines user-supplied ``max_*_steps`` overrides with auto-discovered
        dataset cardinality and the trainer's batch size / epoch settings to
        produce the final number of steps.  When the user requests more
        steps than the dataset supports and the cardinality is exact, the
        request is clamped down with a warning.

        Args:
            dataset: The dataset under consideration (may be ``None``).
            source: Companion :class:`ShardedDataSource` for metadata.
            is_train: Whether this resolution is for the training split.
            drop_remainder: Whether the last partial batch is dropped (so a
                floor-divide step count is appropriate); if ``False`` a
                ceiling-divide is used.

        Returns:
            A populated :class:`_ResolvedStepCount` with steps and
            provenance metadata.

        Raises:
            ValueError: If ``per_epoch_*_steps`` is needed for a streaming
                dataset but is not configured, or if the batch size is
                non-positive.
        """
        forced_steps = self.arguments.max_training_steps if is_train else self.arguments.max_evaluation_steps
        num_examples, num_examples_exact, source_label = self._discover_dataset_num_examples(dataset, source=source)
        batch_size = self.training_batch_size if is_train else self.evaluation_batch_size
        num_epochs = self.arguments.num_train_epochs if is_train else 1
        if batch_size is None:
            raise ValueError("Batch size must be configured before resolving step count.")

        def _steps_from_examples(total_examples: int) -> int:
            """Compute step count from a known number of examples.

            Args:
                total_examples: Number of examples available across all
                    epochs of the current split.

            Returns:
                The step count rounded according to ``drop_remainder``.
            """
            if batch_size <= 0:
                raise ValueError("Batch size must be > 0.")
            if num_epochs <= 0:
                return 0
            per_epoch = (
                total_examples // batch_size if drop_remainder else (total_examples + batch_size - 1) // batch_size
            )
            return int(per_epoch * num_epochs)

        if num_examples is None:
            fallback_steps = (
                self.arguments.per_epoch_training_steps if is_train else self.arguments.per_epoch_evaluation_steps
            )
            if forced_steps is None:
                if fallback_steps is None:
                    raise ValueError(
                        f"Specify the number of per epoch {'training' if is_train else 'evaluation'} "
                        "steps for a generator/streaming dataset."
                    )
                steps = int(fallback_steps) * num_epochs
                return _ResolvedStepCount(
                    steps=steps,
                    num_examples=None,
                    num_examples_exact=False,
                    source_label="per_epoch_steps",
                    auto_discovered=False,
                    auto_clamped=False,
                )
            return _ResolvedStepCount(
                steps=int(forced_steps),
                num_examples=None,
                num_examples_exact=False,
                source_label=source_label,
                auto_discovered=False,
                auto_clamped=False,
            )

        auto_steps = _steps_from_examples(num_examples)

        if forced_steps is None:
            return _ResolvedStepCount(
                steps=auto_steps,
                num_examples=num_examples,
                num_examples_exact=num_examples_exact,
                source_label=source_label,
                auto_discovered=True,
                auto_clamped=False,
            )

        resolved_forced_steps = int(forced_steps)
        if resolved_forced_steps > auto_steps:
            if num_examples_exact:
                logger.warning(
                    "Requested %s=%d exceeds the discovered dataset capacity (%d steps from %d examples). "
                    "Clamping to %d.",
                    "max_training_steps" if is_train else "max_evaluation_steps",
                    resolved_forced_steps,
                    auto_steps,
                    num_examples,
                    auto_steps,
                )
                return _ResolvedStepCount(
                    steps=auto_steps,
                    num_examples=num_examples,
                    num_examples_exact=True,
                    source_label=source_label,
                    auto_discovered=False,
                    auto_clamped=True,
                )
            logger.warning(
                "Requested %s=%d exceeds the discovered dataset estimate (%d steps from ~%d examples). "
                "Keeping the configured value because the dataset length is not exact.",
                "max_training_steps" if is_train else "max_evaluation_steps",
                resolved_forced_steps,
                auto_steps,
                num_examples,
            )

        return _ResolvedStepCount(
            steps=resolved_forced_steps,
            num_examples=num_examples,
            num_examples_exact=num_examples_exact,
            source_label=source_label,
            auto_discovered=False,
            auto_clamped=False,
        )

    @cached_property
    def is_process_zero(self):
        """Check if this is the main process (rank 0).

        Returns:
            True if this is the main process, False otherwise
        """
        return self.arguments.is_process_zero

    @cached_property
    def is_enable(self):
        """Check if operations are enabled for this process.

        Returns:
            True if operations are enabled, False if restricted to main process only

        Notes
        -----
        When process_zero_is_admin is True, only the main process
        will have operations enabled.
        """
        enable = True
        if self.arguments.process_zero_is_admin and not self.arguments.is_process_zero:
            enable = False
        return enable

    @property
    def evaluation_batch_size(self):
        """Get the evaluation batch size.

        Returns:
            The batch size used for evaluation
        """
        return self.arguments.eval_batch_size

    @property
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        """Extra arguments passed to the shared training function at each step."""
        return self._train_shared_fn_extra_args_

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        """Extra arguments passed to the shared evaluation function at each step."""
        return self._eval_shared_fn_extra_args_

    @property
    def _train_shared_fn_static_args(self) -> tuple[tp.Any, ...]:
        """Static (compile-time constant) arguments for the shared training function."""
        return self._train_shared_fn_static_args_  # pyright: ignore[reportReturnType]

    @property
    def _eval_shared_fn_static_args(self) -> tuple[tp.Any, ...]:
        """Static (compile-time constant) arguments for the shared evaluation function."""
        return self._eval_shared_fn_static_args_  # pyright: ignore[reportReturnType]

    @_train_shared_fn_static_args.setter
    def _train_shared_fn_static_args(self, val):
        """Set static arguments for the shared training function."""
        self._train_shared_fn_static_args_ = val

    @_eval_shared_fn_static_args.setter
    def _eval_shared_fn_static_args(self, val):
        """Set static arguments for the shared evaluation function."""
        self._eval_shared_fn_static_args_ = val

    @_train_shared_fn_extra_args.setter
    def _train_shared_fn_extra_args(self, val):
        """Set extra arguments for the shared training function."""
        self._train_shared_fn_extra_args_ = val

    @_eval_shared_fn_extra_args.setter
    def _eval_shared_fn_extra_args(self, val):
        """Set extra arguments for the shared evaluation function."""
        self._eval_shared_fn_extra_args_ = val

    @cached_property
    def _pad_token_id(self):
        """Resolve the pad token ID from the processing class.

        Falls back to the first EOS token ID if no pad token is defined.

        Returns:
            The integer pad token ID.
        """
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
        """Collect all unique EOS token IDs from the processor and model config.

        Merges EOS IDs from the processing class and the model's generation
        config (if available), returning a deduplicated list.

        Returns:
            A list of unique EOS token IDs.
        """
        eos_ids = []
        proc = self._get_processing_class() if hasattr(self, "_get_processing_class") else self.processing_class
        proc_eos_token_id = None
        if proc is not None:
            if isinstance(proc, ProcessorMixin) or hasattr(proc, "tokenizer"):
                proc_eos_token_id = getattr(getattr(proc, "tokenizer", None), "eos_token_id", None)
            if proc_eos_token_id is None:
                proc_eos_token_id = getattr(proc, "eos_token_id", None)
        if isinstance(proc_eos_token_id, int):
            proc_eos_token_id = [proc_eos_token_id]
        eos_ids.extend(proc_eos_token_id or [])
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is not None:
            conf_eos = generation_config.eos_token_id
            if isinstance(conf_eos, int):
                conf_eos = [conf_eos]
            eos_ids.extend(conf_eos or [])
        elif getattr(self, "config", None) is not None:
            conf_eos = getattr(self.config, "eos_token_id", None)
            if isinstance(conf_eos, int):
                conf_eos = [conf_eos]
            eos_ids.extend(conf_eos or [])
        return list(dict.fromkeys(eos_ids))

    def _make_attn_mask(self, arr):
        """Build a causal attention mask that masks positions after the first EOS token.

        For each sequence in the batch, all positions up to and including the
        first EOS token are marked as 1 (attended); positions after are 0.
        If no EOS token is found in a sequence, all positions are attended.

        Args:
            arr: Token ID array of shape ``(batch_size, seq_len)``.

        Returns:
            An int32 attention mask of shape ``(batch_size, seq_len)``.
        """
        is_eos = jnp.isin(arr, jnp.asarray(self._eos_token_id).reshape(-1))
        return (
            (jnp.arange(is_eos.shape[1])[None, :].repeat(is_eos.shape[0], axis=0))
            <= jnp.where(
                is_eos.any(axis=1),
                jnp.argmax(is_eos.astype(jnp.int32), axis=1),
                jnp.full((is_eos.shape[0],), is_eos.shape[1]),
            )[:, None]
        ).astype(jnp.int32)

    def _to_sharded_source(
        self,
        dataset: "Dataset | IterableDataset | ShardedDataSource | None",
    ) -> ShardedDataSource | None:
        """Convert any dataset type to ShardedDataSource.

        This enables trainers to work with a unified data interface internally
        while accepting various input types from users.

        Args:
            dataset: Input dataset (HF Dataset, IterableDataset, or ShardedDataSource).

        Returns:
            ShardedDataSource wrapping the input, or None if input is None.

        Raises:
            TypeError: If dataset type is not supported.
        """
        if dataset is None:
            return None
        if isinstance(dataset, ShardedDataSource):
            return dataset
        # Use wrap_hf_dataset for HF datasets
        return wrap_hf_dataset(dataset)

    def _dataset_preprocess_workers(self) -> int | None:
        """Validate and return the optional process-backed preprocessing worker count."""
        workers = getattr(self.arguments, "dataset_num_proc", None)
        if workers is None:
            return None
        if isinstance(workers, bool):
            raise ValueError("`dataset_num_proc` must be a positive integer or None.")
        try:
            workers = operator.index(workers)
        except TypeError as exc:
            raise ValueError("`dataset_num_proc` must be a positive integer or None.") from exc
        if workers < 1:
            raise ValueError("`dataset_num_proc` must be a positive integer or None.")
        return workers

    def _preprocess_source(self, source: ShardedDataSource, transform: "Transform") -> ShardedDataSource:
        """Map materialized HF data with configured processes, otherwise retain lazy iteration.

        The map adapter uses the same source-transform implementation as the lazy
        path, including batched tokenization, row filtering and row expansion.
        Mapping replaces (rather than merges) each row, preserving dropped columns.
        Streaming and arbitrary sharded sources keep their original lazy behavior.
        """
        workers = self._dataset_preprocess_workers()
        if workers is not None and isinstance(source, HFDatasetShardedSource) and not source.is_streaming:
            from datasets import Dataset, Features, Value

            from easydel.data.transforms.source import transform_preserves_row_count

            dataset = source._dataset
            if isinstance(dataset, Dataset):
                variable_rows = not transform_preserves_row_count(transform)

                def map_batch(batch):
                    """Apply the ordinary source transform to one host-only HF batch."""
                    keys = list(batch)
                    rows = [
                        dict(zip(keys, values, strict=True)) for values in zip(*(batch[k] for k in keys), strict=True)
                    ]
                    mapped = list(HFDatasetShardedSource(rows).transform(transform).iter_shards())
                    if variable_rows:
                        # A stable intermediate schema lets workers emit empty
                        # batches before seeing their first non-filtered row.
                        import pickle

                        return {"_preprocessed_row": [pickle.dumps(row) for row in mapped]}
                    output_keys = dict.fromkeys(key for row in mapped for key in row)
                    return {key: [row.get(key) for row in mapped] for key in output_keys}

                mapped = dataset.map(
                    map_batch,
                    batched=True,
                    batch_size=32,
                    remove_columns=dataset.column_names,
                    num_proc=workers,
                    features=Features({"_preprocessed_row": Value("binary")}) if variable_rows else None,
                )
                if variable_rows and len(mapped):

                    def decode_batch(batch):
                        """Unpack our locally produced rows without rerunning preprocessing."""
                        import pickle

                        rows = [pickle.loads(row) for row in batch["_preprocessed_row"]]
                        keys = dict.fromkeys(key for row in rows for key in row)
                        return {key: [row.get(key) for row in rows] for key in keys}

                    mapped = mapped.map(decode_batch, batched=True, remove_columns=["_preprocessed_row"])
                name = source.shard_names[0].removesuffix(":0")
                return HFDatasetShardedSource(mapped, name=name)
        return source.transform(transform)

    def _preprocess_transform_for_source(self, source: ShardedDataSource) -> "Transform | None":
        """Resolve existing no-argument trainer hooks against this source's schema.

        Legacy hooks inspect ``_train_source`` to detect pretokenized rows. Bind
        it only while constructing the transform so evaluation is independently
        classified, including eval-only trainers and heterogeneous train/eval data.
        """
        train_source = self._train_source
        try:
            self._train_source = source
            return self._get_preprocess_transform()
        finally:
            self._train_source = train_source

    def _apply_preprocess_transforms(self) -> None:
        """Preprocess train/eval independently, then apply optional sequence packing.

        Materialized Hugging Face datasets honor ``dataset_num_proc`` through
        ``Dataset.map``. Other sources remain lazy and resume in source order.
        """
        self._dataset_preprocess_workers()
        for attr in ("_train_source", "_eval_source"):
            source = getattr(self, attr)
            if source is not None:
                transform = self._preprocess_transform_for_source(source)
                if transform is not None:
                    setattr(self, attr, self._preprocess_source(source, transform))

        self._unpacked_train_source = self._train_source
        if getattr(self.arguments, "sequence_packing", False):
            self._apply_sequence_packing_to_sources()

    def _apply_sequence_packing_to_sources(
        self,
        *,
        train_enabled: bool = True,
        eval_enabled: bool | None = None,
        strategy: str | None = None,
    ) -> None:
        """Wrap train/eval sharded sources in ``PackedShardedSource``.

        The wrapper expects tokenized rows with an ``input_ids`` field. It
        preserves token-aligned supervision fields when the upstream rows
        already expose them, avoiding fake labels for KD-only data while still
        supporting label-bearing single-stream trainers.
        """
        if eval_enabled is None:
            eval_enabled = train_enabled

        if train_enabled and self._train_source is not None:
            self._train_source = self._pack_token_source(self._train_source, strategy=strategy)
        if eval_enabled and self._eval_source is not None:
            self._eval_source = self._pack_token_source(self._eval_source, strategy=strategy)

    def _pack_token_source(
        self,
        source: ShardedDataSource,
        *,
        strategy: str | None = None,
        seq_length: int | None = None,
    ) -> ShardedDataSource:
        """Return a packed view of a tokenized source unless it is already packed to ``seq_length``."""
        target_seq_length = (
            int(seq_length) if seq_length is not None else int(getattr(self.arguments, "max_length", 0) or 0)
        )
        if type(source).__name__ == "PackedShardedSource":
            current_seq_length = getattr(source, "seq_length", getattr(source, "_seq_length", None))
            if current_seq_length == target_seq_length:
                return source
            inner_source = getattr(source, "_source", None)
            if inner_source is None:
                inner_source = getattr(source, "source", None)
            if inner_source is not None:
                source = inner_source
            else:
                return source

        from easydel.data.transforms.pack import PackedShardedSource

        if target_seq_length <= 0:
            raise ValueError("`max_length` must be positive when `sequence_packing=True`.")

        pad_token_id = self._tokenizer_int_attr("pad_token_id", 0)
        eos_token_id = self._tokenizer_int_attr("eos_token_id", pad_token_id)
        if eos_token_id is None:
            logger.warning("No eos_token_id found, using pad_token_id for sequence packing.")
            eos_token_id = pad_token_id

        extra_field_pad_values, extra_field_separator_values = self._sequence_packing_extra_fields(source)

        return PackedShardedSource(
            source=source,
            seq_length=target_seq_length,
            eos_token_id=int(eos_token_id),
            pad_token_id=int(pad_token_id),
            strategy=strategy or self._sequence_packing_strategy(),
            include_segment_ids=True,
            extra_field_pad_values=extra_field_pad_values,
            extra_field_separator_values=extra_field_separator_values,
            shuffle=False,
        )

    def _tokenizer_int_attr(self, name: str, default: int | None = None) -> int | None:
        """Read an integer tokenizer attribute from tokenizer or nested processor."""
        proc = getattr(self, "processing_class", None)
        candidates = [proc, getattr(proc, "tokenizer", None)]
        for candidate in candidates:
            value = getattr(candidate, name, None)
            if value is not None:
                return int(value)
        return default

    def _sequence_packing_strategy(self) -> str:
        """Resolve public packing strategy names to ``PackedShardedSource`` names."""
        strategy = getattr(self.arguments, "packing_strategy", None)
        return {
            "bfd": "first_fit",
            "bfd_split": "first_fit",
            "wrapped": "greedy",
            "first_fit": "first_fit",
            "greedy": "greedy",
            "pool": "pool",
        }.get(strategy, "first_fit")

    def _sequence_packing_extra_fields(self, source: ShardedDataSource) -> tuple[dict[str, int], dict[str, int]]:
        """Detect token-aligned fields that should be packed with ``input_ids``."""
        sample: dict[str, tp.Any] = {}
        try:
            sample = next(iter(source.open_shard(source.shard_names[0])))
        except (StopIteration, IndexError, KeyError, TypeError, AttributeError):
            pass

        field_pad_values = {
            "completion_mask": 0,
            "assistant_masks": 0,
            "labels": -100,
        }
        pad_values = {field: pad for field, pad in field_pad_values.items() if field in sample}
        separator_values = dict(pad_values)
        return pad_values, separator_values

    def _get_preprocess_transform(self) -> Transform | None:
        """Get trainer-specific preprocessing transform.

        Override in subclasses to return a Transform that will be applied
        to the ShardedDataSource during data loading.

        Returns:
            Transform instance or None if no preprocessing needed.
            Return None if data is already preprocessed (e.g., has input_ids).
        """
        return None

    def _is_pretokenized(self) -> bool:
        """Check if the training dataset is already tokenized.

        Returns:
            True if dataset already contains 'input_ids' field.
        """
        if self._train_source is None:
            return False
        try:
            sample = next(iter(self._train_source.open_shard(self._train_source.shard_names[0])))
            return "input_ids" in sample
        except (StopIteration, IndexError):
            return False

    def _initialize_attributes(self):
        """Initialize all trainer attributes with default values.

        Notes:
            This method initializes various trainer components including:
            - Timer and wandb runtime
            - Dataloaders for training and evaluation
            - Maximum training/evaluation steps
            - Optimizer (tx) and scheduler
            - Flops tracking for performance monitoring
            - Checkpoint manager and pruning module
            - Model state and sharding configurations
            - Compilation trackers for training and evaluation
        """
        self.timer = getattr(self, "timer", None)
        self.wandb_runtime = getattr(self, "wandb_runtime", None)
        self.eyvan_run = getattr(self, "eyvan_run", None)
        if self.tracker.wall_start_t is None:
            self.tracker.wall_start_t = time.monotonic()
        self._eyvan_rollout_steps = int(getattr(self, "_eyvan_rollout_steps", 0))
        self._eyvan_finish_status = getattr(self, "_eyvan_finish_status", None)
        self.dataloader_train = getattr(self, "dataloader_train", None)
        self.dataloader_eval = getattr(self, "dataloader_eval", None)
        self.max_training_steps = getattr(self, "max_training_steps", None)
        self.max_evaluation_steps = getattr(self, "max_evaluation_steps", None)
        self._train_dataset_num_examples = getattr(self, "_train_dataset_num_examples", None)
        self._train_dataset_num_examples_exact = getattr(self, "_train_dataset_num_examples_exact", False)
        self._train_dataset_size_source_label = getattr(self, "_train_dataset_size_source_label", "unknown")
        self._train_dataset_steps_auto_discovered = getattr(self, "_train_dataset_steps_auto_discovered", False)
        self._train_dataset_steps_auto_clamped = getattr(self, "_train_dataset_steps_auto_clamped", False)
        self._eval_dataset_num_examples = getattr(self, "_eval_dataset_num_examples", None)
        self._eval_dataset_num_examples_exact = getattr(self, "_eval_dataset_num_examples_exact", False)
        self._eval_dataset_size_source_label = getattr(self, "_eval_dataset_size_source_label", "unknown")
        self._eval_dataset_steps_auto_discovered = getattr(self, "_eval_dataset_steps_auto_discovered", False)
        self._eval_dataset_steps_auto_clamped = getattr(self, "_eval_dataset_steps_auto_clamped", False)

        self.scheduler = getattr(self, "scheduler", None)
        self.tx = getattr(self, "tx", None)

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
        self._extra_forward_flops_per_token = getattr(self, "_extra_forward_flops_per_token", 0)
        self._extra_backward_flops_per_token = getattr(self, "_extra_backward_flops_per_token", 0)

        self.checkpoint_manager = getattr(self, "checkpoint_manager", None)
        self.pruning_module = self.arguments.pruning_module
        self.memory_monitor = getattr(self.arguments, "memory_monitor", None)
        self._preemption_checkpoint_path = getattr(self, "_preemption_checkpoint_path", None)
        self._tpu_preemption_sync_available = getattr(self, "_tpu_preemption_sync_available", None)
        self._eyvan_reclaim_multihost_sync_available = getattr(self, "_eyvan_reclaim_multihost_sync_available", None)
        self._eyvan_reclaim_notice = getattr(self, "_eyvan_reclaim_notice", None)
        self._eyvan_resumed_from_checkpoint = getattr(self, "_eyvan_resumed_from_checkpoint", None)

        self._model = getattr(self, "_model", None)
        self.config = getattr(self, "config", None)

        self.state_shardings = getattr(self, "state_shardings", None)
        self.model_state = getattr(self, "model_state", None)
        # Eval-only graphdef variant built from `arguments.eval_config_overrides`
        # (None when evaluation runs with the training config).
        self._eval_graphdef = getattr(self, "_eval_graphdef", None)

        self._training_time_start = getattr(self, "_training_time_start", None)
        self._evaluation_time_start = getattr(self, "_evaluation_time_start", None)

        self.sharded_training_step_function = getattr(
            self,
            "sharded_training_step_function",
            None,
        )
        self.sharded_evaluation_step_function = getattr(
            self,
            "sharded_evaluation_step_function",
            None,
        )

        self.train_tracker = getattr(self, "train_tracker", CompilationTracker())
        self.evalu_tracker = getattr(self, "evalu_tracker", CompilationTracker())

        # JAX profiler bookkeeping. When `arguments.profiler_path` is set the
        # trainer starts a trace once, after step 1 completes (so the trace
        # excludes the initial JIT-compile of step 1), and stops it in the
        # finally block of the training loop.
        self._profiler_started = getattr(self, "_profiler_started", False)
        self._profiler_active = getattr(self, "_profiler_active", False)

        self._train_shared_fn_static_args_ = getattr(
            self,
            "_train_shared_fn_static_args_",
            (),
        )
        self._eval_shared_fn_static_args_ = getattr(
            self,
            "_eval_shared_fn_static_args_",
            (),
        )

        self._train_shared_fn_extra_args_ = getattr(
            self,
            "_train_shared_fn_extra_args",
            (),
        )
        self._eval_shared_fn_extra_args_ = getattr(
            self,
            "_eval_shared_fn_extra_args_",
            (),
        )
        self.generate_function = getattr(self, "generate_function", None)
        self.generate_function_with_model_kwargs = getattr(self, "generate_function_with_model_kwargs", None)
        self.latest_generation_samples = getattr(self, "latest_generation_samples", [])
        self.latest_benchmark_results = getattr(self, "latest_benchmark_results", {})
        self.preview_log_table = getattr(self, "preview_log_table", None)
        self.training_generation_log_table = getattr(self, "training_generation_log_table", None)
        self.benchmark_log_table = getattr(self, "benchmark_log_table", None)
        rng = getattr(self, "_generation_rng", None)
        seed = self.arguments.generation_seed
        if rng is None:
            if seed is None:
                rng = np.random.default_rng()
            else:
                rng = np.random.default_rng(seed)
        self._generation_rng = rng

    def _initialize_memory_tracking(self):
        """Initialize memory monitoring for tracking GPU/TPU memory usage.

        Notes:
            Only initializes when performance_mode is False.
            Uses SMPMemoryMonitor with configurable interval.
        """
        if not self.arguments.performance_mode:
            import easydel

            interval = 1.0 if self.arguments.track_memory is True else self.arguments.track_memory
            self.memory_monitor = easydel.utils.analyze_memory.SMPMemoryMonitor(interval)

    def __repr__(self):
        """Return string representation of the trainer.

        Returns:
            str: Pretty-formatted string of trainer attributes.
        """
        return pprint.pformat(self.__dict__, indent=2)

    __str__ = __repr__

    @staticmethod
    def _close_iterator(iterator: tp.Any) -> None:
        """Best-effort close of a data/prefetch iterator to release worker threads and shared memory."""
        if iterator is None:
            return
        close_fn = getattr(iterator, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                log_debug_maybe(f"Failed to close data iterator: {exc}")

    def _close_rich_progress_bar(self) -> None:
        """Stop and detach any cached Rich Progress display and its refresh thread."""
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
                except Exception as exc:  # pragma: no cover - best-effort cleanup
                    log_debug_maybe(f"Failed to stop Rich progress bar: {exc}")

    def _close_bucket_iterators(self) -> None:
        """Close and clear all active per-bucket data iterators."""
        bucket_iters = getattr(self, "_bucket_iters", None)
        if isinstance(bucket_iters, dict) and bucket_iters:
            for iterator in list(bucket_iters.values()):
                self._close_iterator(iterator)
            bucket_iters.clear()

    def _teardown_resources(self, *, status: str | None = None) -> None:
        """Release trainer-owned host and device resources (TensorBoard, Eyvan, Rich, iterators, eSurge, tables)."""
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
                    except Exception as exc:  # pragma: no cover - best-effort cleanup
                        log_debug_maybe(f"Failed to close TensorBoard SummaryWriter: {exc}")
                close_eyvan = getattr(args, "close_eyvan_track", None)
                if callable(close_eyvan):
                    try:
                        close_eyvan(status=resolved_status)
                    except TypeError:
                        try:
                            close_eyvan()
                        except Exception as exc:  # pragma: no cover - best-effort cleanup
                            log_debug_maybe(f"Failed to close Eyvan tracking run: {exc}")
                    except Exception as exc:  # pragma: no cover - best-effort cleanup
                        log_debug_maybe(f"Failed to close Eyvan tracking run: {exc}")

            eyvan_run = self.__dict__.pop("_eyvan_run", None)
            if eyvan_run is not None:
                close_eyvan_run(eyvan_run, status=resolved_status)

            release_fn = getattr(self, "release_generation_runtime", None)
            if callable(release_fn):
                try:
                    release_fn(clear_esurge_compiled_cache=True)
                except Exception as exc:  # pragma: no cover - best-effort cleanup
                    log_debug_maybe(f"Failed to release generation runtime during teardown: {exc}")

            for attr in ("preview_log_table", "benchmark_log_table", "training_generation_log_table"):
                if hasattr(self, attr):
                    setattr(self, attr, None)
                for suffix in ("_increments", "_rows"):
                    counter_attr = f"_{attr}{suffix}"
                    if hasattr(self, counter_attr):
                        setattr(self, counter_attr, 0)
        finally:
            self._uninstall_eyvan_preemption_handler()

    def finish(self=None, *, status: str | None = None):
        """Clean up trainer resources and finish any active logging sessions.

        Can be invoked either on a trainer instance (``self.finish()``) or
        directly on the class (``BaseTrainer.finish()``). Safe to call even
        when optional loggers are not initialized.
        """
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
                try:
                    from easydel.utils.eyvan_helpers import uninstall_preemption_handler

                    uninstall_preemption_handler()
                except Exception as exc:  # pragma: no cover - best-effort cleanup
                    log_debug_maybe(f"Failed to uninstall Eyvan preemption handler: {exc}")

    def on_step_start(
        self,
        state: EasyDeLState,
        step: int,
    ) -> EasyDeLState:
        """Hook method called at the start of each training step.

        Parameters
        ----------
        state : EasyDeLState
            The current model state
        step : int
            The current training step number

        Returns
        -------
        EasyDeLState
            The potentially modified model state

        Notes
        -----
        This method can be overridden in subclasses to implement
        custom logic at the beginning of each training step.
        """
        return state

    def on_step_end(
        self,
        state: EasyDeLState,
        metrics: MetricsType,
        step: int,
    ) -> tuple[EasyDeLState, MetricsType]:
        """Hook method called at the end of each training step.

        Parameters
        ----------
        state : EasyDeLState
            The current model state
        metrics : MetricsType
            The metrics computed for this step
        step : int
            The current training step number

        Returns
        -------
        tuple[EasyDeLState, MetricsType]
            The potentially modified model state and metrics

        Notes
        -----
        This method can be overridden in subclasses to implement
        custom logic at the end of each training step, such as
        custom logging or state modifications.
        """
        return state, metrics

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, jax.Array],
        is_train: bool,
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Preprocess a batch of input data before feeding to the model.

        Parameters
        ----------
        state : EasyDeLState
            The current model state
        batch : dict[str, jax.Array]
            The input batch data
        is_train : bool
            Whether this is a training batch (True) or evaluation batch (False)

        Returns
        -------
        tuple[dict[str, jax.Array], dict[str, float | int | str]]
            A tuple containing:
            - The preprocessed batch data
            - Additional metadata or metrics from preprocessing

        Notes
        -----
        This method can be overridden to implement custom preprocessing
        such as data augmentation, masking, or format conversion.
        The batch is automatically purified to remove non-array fields.
        """
        batch = self._apply_user_data_collator(batch)
        # Purify batch to keep only JAX-compatible array fields
        batch = self._purify_batch(batch)
        if not self.consumes_assistant_only_carriers and isinstance(batch, dict):
            # Per-dataset sideband carriers (assistant-only choice, dataset attribution) are host-side metadata;
            # trainers that do not assemble masks from them drop them so the model never receives them.
            from .assistant_only_mask import SIDEBAND_CARRIER_FIELDS

            for key in SIDEBAND_CARRIER_FIELDS:
                batch.pop(key, None)
        batch = self._apply_model_host_batch_transform(batch)
        return batch, {}

    def _apply_model_host_batch_transform(self, batch: tp.Any) -> tp.Any:
        """Run the model's optional host-side batch hook on a purified host batch.

        A model class may declare ``host_batch_transform(model, batch) -> batch`` to turn host-computable inputs into
        what its compiled forward should receive (for example, rows gathered from a host-resident table instead of
        ids looked up in-program through a host callback). The hook runs on host NumPy arrays before the batch reaches
        the device; models without it are untouched.
        """
        model = getattr(self, "_model", None)
        hook = getattr(type(model), "host_batch_transform", None) if model is not None else None
        if hook is None or not isinstance(batch, dict):
            return batch
        return hook(model, batch)

    def _apply_user_data_collator(self, batch: tp.Any) -> tp.Any:
        """Apply an explicitly supplied data collator to raw list batches."""
        if (
            getattr(self, "_user_data_collator", False)
            and self.data_collator is not None
            and isinstance(batch, (list, tuple))
        ):
            return self.data_collator(batch)
        return batch

    def _setup_pose(self) -> tuple[int | None, int | None]:
        """Validate PoSE config against the model RoPE table and resolve image/pad ids (once, at init).

        Returns ``(image_token_id, pad_id)`` for the per-microbatch hook. ``pad_id`` is the
        tokenizer pad id used to strip the padded tail. Fails loud if ``target_max_pos`` exceeds
        the model's RoPE frequency-table length, or if a multimodal model (``vision_config``
        present) exposes no ``image_token_id`` to protect image docs from PoSE.
        """
        pose = self.arguments.pose
        if not pose.enabled:
            return None, None
        who = type(self._model).__name__
        config = self._model.config
        validate_pose_target_max_pos(pose, model_max_freq_pos=config.granted_freq_max_position_embedding, who=who)
        # Resolve the image placeholder id so image docs can be excluded (Option A). Use
        # vision_config as the multimodal discriminator: a VL model with no image_token_id would
        # otherwise silently PoSE its image docs and corrupt mRoPE — fail loud instead.
        if hasattr(config, "image_token_id"):
            image_token_id = config.image_token_id
        elif hasattr(config, "vision_config"):
            raise ValueError(
                f"pose.enabled on multimodal {who} but its config exposes no image_token_id to "
                "exclude image documents from PoSE (would corrupt mRoPE)."
            )
        else:
            image_token_id = None  # genuinely text-only model
        processor = self._get_processing_class() if hasattr(self, "_get_processing_class") else self.processing_class
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        pad_id = getattr(tokenizer, "pad_token_id", None)
        return image_token_id, pad_id

    def _apply_pose_to_batch(self, batch: tp.Any, step: int) -> tp.Any:
        """Host-side, pre-forward PoSE on a collated batch's ``position_ids`` (text-only; no-op if disabled).

        Runs once per microbatch before the jitted step so a KD teacher+student share the mutated
        positions. Documents containing image tokens are left untouched (Option A). When
        ``pose.only_buckets`` is set, steps routed to any other training bucket are untouched.
        """
        pose = self.arguments.pose
        if not pose.enabled or not isinstance(batch, dict):
            return batch
        if not pose.applies_to_bucket(self._bucket_for_step if self._has_buckets else None):
            return batch
        return apply_pose_to_batch(
            batch,
            config=pose,
            step=step,
            seed=self.arguments.shuffle_seed_train,
            image_token_id=self._pose_image_token_id,
            pad_id=self._pose_pad_id,
        )

    def _setup_randomized_yarn(self) -> None:
        """Validate ``randomized_yarn`` against the RoPE table and resolve the image/pad ids it shares with PoSE."""
        ryarn = getattr(self.arguments, "randomized_yarn", None)
        if ryarn is None or not ryarn.enabled:
            return
        who = type(self._model).__name__
        config = self._model.config
        validate_randomized_yarn_target(ryarn, model_max_freq_pos=config.granted_freq_max_position_embedding, who=who)
        if hasattr(config, "image_token_id"):
            self._pose_image_token_id = config.image_token_id
        elif hasattr(config, "vision_config"):
            raise ValueError(
                f"randomized_yarn.enabled on multimodal {who} but its config exposes no image_token_id to "
                "exclude image documents (would corrupt mRoPE)."
            )
        processor = self.processing_class
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        self._pose_pad_id = getattr(tokenizer, "pad_token_id", None)

    def _apply_randomized_yarn_to_batch(self, batch: tp.Any, step: int) -> tp.Any:
        """Host-side, pre-forward Randomized YaRN on ``position_ids`` (no-op unless enabled)."""
        ryarn = getattr(self.arguments, "randomized_yarn", None)
        if ryarn is None or not ryarn.enabled or not isinstance(batch, dict):
            return batch
        if not ryarn.applies_to_bucket(self._bucket_for_step if self._has_buckets else None):
            return batch
        return apply_randomized_yarn_to_batch(
            batch,
            config=ryarn,
            step=step,
            seed=self.arguments.shuffle_seed_train,
            image_token_id=self._pose_image_token_id,
            pad_id=self._pose_pad_id,
        )

    def _resolve_trainable_selector(self, model: tp.Any | None = None) -> tp.Any:
        """Honor a narrower module-defined ``trainable_selector`` when ``arguments.trainable_selector`` is default."""
        arg_sel = getattr(self.arguments, "trainable_selector", "parameters")
        if arg_sel == "parameters" and model is not None:
            model_sel = getattr(model, "trainable_selector", "parameters")
            if model_sel != "parameters":
                return model_sel
        return arg_sel

    def _setup_process_encoder(self) -> EncoderProcessor | None:
        """Resolve the vision-encoder binding once, at construction.

        Returns ``None`` when the feature is disabled, so the full-batch preprocessing hook
        costs a single ``None`` check on text-only runs. Validation happens here rather than mid-
        training so unsupported models and incompatible full-batch feature slicing
        fail before the first step.
        """
        config = getattr(self.arguments, "process_encoder", None)
        if config is None or not config.enabled:
            return None
        model = self.model_state.model if getattr(self, "model_state", None) is not None else self.model
        binding = validate_process_encoder(
            config,
            model,
            trainable_selector=self._resolve_trainable_selector(model),
            gradient_accumulation_steps=self.arguments.gradient_accumulation_steps,
            mpmd_scheduler=self.arguments.mpmd_scheduler,
            bucket_gradient_accumulation_steps=[bucket.gradient_accumulation_steps for bucket in self._buckets],
        )
        if binding is None:
            return None
        # Pass model=None so EncoderProcessor never pins Step-0 weights in HBM;
        # the live step model is supplied per call in _apply_process_encoder_to_batch.
        return EncoderProcessor(None, config, binding=binding)

    def _apply_process_encoder_to_batch(
        self,
        batch: tp.Any,
        step: int,
        state: EasyDeLState | None = None,
    ) -> tp.Any:
        """Host-side, pre-forward vision-encoder processing on a collated batch.

        Runs the model's vision tower out of band on the batch's vision-bearing rows and
        swaps ``pixel_values`` for the precomputed patch embeddings, so the jitted step
        neither re-runs the tower nor backpropagates through it. A no-op unless
        ``arguments.process_encoder.enabled``; see
        :mod:`easydel.trainers.process_encoder` for the ordering contract that makes
        dropping text-only rows exact.

        Args:
            batch: The collated microbatch.
            step: Current global step, used for bucket routing.
            state: Active trainer state for the current step (falls back to ``self.model_state``).

        Returns:
            The batch, with vision features substituted when processing ran.
        """
        processor = getattr(self, "_encoder_processor", None)
        if processor is None:
            return batch
        active_state = state if state is not None else self.model_state
        return processor.process(
            batch,
            model=active_state.model,
            bucket_index=self._bucket_for_step if self._has_buckets else None,
        )

    def _purify_batch(self, batch: dict) -> dict:
        """Remove non-JAX-compatible fields from a batch.

        Filters out fields that cannot be passed to JAX JIT-compiled functions,
        such as strings, lists of strings, or other non-array types.

        Parameters
        ----------
        batch : dict
            The batch dictionary to purify

        Returns
        -------
        dict
            Purified batch with only JAX-compatible array fields
        """

        def _pad_value_for_batch_key(key: str, array: np.ndarray) -> int | bool | float:
            """Choose a safe padding value for trainer-side list batch collation.

            Labels must preserve the ignore index (``-100``) so padded positions do
            not suddenly contribute loss after the trainer re-collates variable-length
            examples. Other numeric sequence fields keep the legacy zero padding.
            """
            if key == "labels" or key.endswith("_labels"):
                return -100
            if key in ("assistant_only_mask", "dataset_ids"):
                # -1 is the inert "inherit / unattributed" value; 0 would mean "opted out" / dataset 0.
                return -1
            if key == "input_ids" or key.endswith("_input_ids"):
                pad_id = self._tokenizer_int_attr("pad_token_id", None)
                if pad_id is None:
                    pad_id = getattr(getattr(self, "config", None), "pad_token_id", None)
                return int(pad_id) if pad_id is not None else 0
            if np.issubdtype(array.dtype, np.bool_):
                return False
            return 0

        def _normalize_batch_array(array):
            """Keep integer batch leaves TPU-friendly after host collation."""
            dtype = getattr(array, "dtype", None)
            if dtype is None:
                return array
            if np.issubdtype(dtype, np.integer) and not np.issubdtype(dtype, np.bool_):
                if isinstance(array, jax.Array):
                    return array.astype(jnp.int32)
                return array.astype(np.int32, copy=False)
            return array

        # Handle list of dicts (uncollated batch)
        if isinstance(batch, (list, tuple)) and len(batch) > 0 and isinstance(batch[0], dict):
            # Collate list of dicts into dict of arrays with padding
            collated = {}
            for key in batch[0].keys():
                values = [example.get(key) for example in batch]
                if any(v is None for v in values):
                    continue
                try:
                    arrays = [np.asarray(v) for v in values]
                    if all(arr.shape == arrays[0].shape for arr in arrays):
                        collated[key] = _normalize_batch_array(np.stack(arrays))
                    else:
                        # Pad sequences to same length (for 1D arrays like input_ids)
                        if all(arr.ndim == 1 for arr in arrays):
                            max_len = max(len(arr) for arr in arrays)
                            pad_value = _pad_value_for_batch_key(key, arrays[0])
                            padded = []
                            for arr in arrays:
                                if len(arr) < max_len:
                                    padded.append(np.pad(arr, (0, max_len - len(arr)), constant_values=pad_value))
                                else:
                                    padded.append(arr)
                            collated[key] = _normalize_batch_array(np.stack(padded))
                        else:
                            # Can't handle multi-dimensional arrays with different shapes
                            pass
                except (ValueError, TypeError):
                    pass  # Skip non-stackable values
            batch = collated

        purified = {}
        for key, value in batch.items():
            # Keep only numeric arrays (numpy or JAX)
            if isinstance(value, (np.ndarray, jax.Array)):
                dtype = getattr(value, "dtype", None)
                if dtype is not None and is_numeric_dtype(dtype):
                    purified[key] = value if np.dtype(dtype) == np.bool_ else _normalize_batch_array(value)
                else:
                    logger.warn_once(f"_purify_batch dropped batch key {key!r} with non-numeric dtype {dtype}.")
            elif isinstance(value, (list, tuple)):
                # Try to convert to array - will fail for strings
                try:
                    arr = np.asarray(value)
                    if is_numeric_dtype(arr.dtype):
                        purified[key] = _normalize_batch_array(arr)
                except (ValueError, TypeError):
                    pass  # Skip non-convertible values
        return purified

    def _ensure_functions_compiled(self):
        """Ensure training and evaluation functions are compiled.

        Notes
        -----
        This method triggers ahead-of-time compilation of the
        training and evaluation step functions to improve performance.
        """
        self.compile_aot()

    def _configure_generation_function(self):
        """Prepare a default generation function when the model supports generation."""
        if self.generate_function is not None:
            return
        state = getattr(self, "model_state", None)
        if state is None or not hasattr(state, "model"):
            return
        model = state.model
        if not hasattr(model, "generate"):
            return
        try:
            kwargs = self._default_generation_kwargs()
            config_overrides = self._default_generation_config_overrides()
            shard_inputs = self.arguments.generation_shard_inputs
            self.generate_function = self.create_generate_function(
                shard_inputs=shard_inputs,
                config_overrides=config_overrides,
                **kwargs,
            )
        except Exception as exc:  # pragma: no cover - generation is optional
            log_debug_maybe(f"Skipping default generation function setup due to: {exc}")

    def _prepare_generation_config(
        self,
        generation_config: GenerationConfig | None,
    ) -> GenerationConfig | None:
        """Return a copy of the generation config to avoid mutating shared references."""
        _gen_config_cls: type | None = globals().get("GenerationConfig")
        if _gen_config_cls is None:
            return generation_config
        if generation_config is not None:
            return copy.deepcopy(generation_config)
        model = self.model_state.model
        base_config = getattr(model, "generation_config", None)
        if base_config is None:
            return None
        return copy.deepcopy(base_config)

    def _default_generation_kwargs(self) -> dict[str, tp.Any]:
        """Assemble default keyword arguments for `model.generate` based on training arguments."""
        args = self.arguments
        if args is None:
            return {}

        def _maybe_insert(target: dict[str, tp.Any], key: str, value: tp.Any) -> None:
            """Insert a key-value pair into target dict only if value is not None.

            Args:
                target: Dictionary to conditionally insert into.
                key: Key to set in the dictionary.
                value: Value to set; insertion is skipped when None.
            """
            if value is not None:
                target[key] = value

        kwargs: dict[str, tp.Any] = {}
        _maybe_insert(kwargs, "top_p", args.generation_top_p)
        _maybe_insert(kwargs, "top_k", args.generation_top_k)
        _maybe_insert(kwargs, "presence_penalty", getattr(args, "generation_presence_penalty", None))
        _maybe_insert(kwargs, "frequency_penalty", getattr(args, "generation_frequency_penalty", None))
        _maybe_insert(kwargs, "repetition_penalty", getattr(args, "generation_repetition_penalty", None))
        _maybe_insert(kwargs, "temperature", args.generation_temperature)
        _maybe_insert(kwargs, "do_sample", args.generation_do_sample)
        _maybe_insert(kwargs, "num_return_sequences", args.generation_num_return_sequences)
        _maybe_insert(kwargs, "max_new_tokens", args.generation_max_new_tokens)

        if "max_new_tokens" not in kwargs:
            fallback = args.max_completion_length
            if fallback is not None:
                kwargs["max_new_tokens"] = fallback

        if "num_return_sequences" not in kwargs:
            fallback = args.num_return_sequences
            if fallback is not None:
                kwargs["num_return_sequences"] = fallback

        if "do_sample" not in kwargs:
            if any(key in kwargs for key in ("top_p", "top_k", "temperature")):
                kwargs["do_sample"] = True
        if "eos_token_id" not in kwargs:
            proc = self._get_processing_class()
            eos_token_id = getattr(proc, "eos_token_id", None)
            if eos_token_id is not None:
                kwargs["eos_token_id"] = eos_token_id
            else:
                kwargs["eos_token_id"] = getattr(getattr(proc, "tokenizer", None), "eos_token_id", None)
        extra = args.generation_extra_kwargs
        if extra:
            kwargs.update(extra)

        return kwargs

    def _default_generation_config_overrides(self) -> dict[str, tp.Any] | None:
        """Return a copy of user-specified generation config overrides, or None if empty.

        Returns:
            A dict of generation config attribute overrides, or None if no
            overrides are configured.
        """
        overrides = self.arguments.generation_config_overrides
        if not overrides:
            return None
        return dict(overrides)

    def create_generate_function(
        self,
        generation_config: GenerationConfig | None = None,
        *,
        shard_inputs: bool = True,
        config_overrides: dict[str, tp.Any] | None = None,
        accept_model_kwargs: bool = False,
        **generate_kwargs,
    ) -> tp.Callable[..., tuple[jax.Array, jax.Array, jax.Array]]:
        """
        Build and return a compiled generation function that mirrors the model's `generate`.

        Parameters
        ----------
        generation_config:
            Optional generation configuration. If omitted, the model's default configuration is used.
        shard_inputs:
            Whether to shard the prompt tensors using the model's partition manager before generation.
        config_overrides:
            Optional attribute overrides applied to the copied generation configuration.
        accept_model_kwargs:
            Whether the compiled function should accept an additional ``model_kwargs``
            dictionary (e.g. multimodal inputs) alongside ``input_ids`` and ``attention_mask``.
        generate_kwargs:
            Extra keyword arguments forwarded to `module.generate`.
        """
        state = getattr(self, "model_state", None)
        if state is None:
            raise RuntimeError("Model state is not initialized; cannot create generation function.")
        if not hasattr(state.model, "generate"):
            raise TypeError("Attached model does not provide a `generate` method.")

        effective_generate_kwargs = dict(generate_kwargs)
        config_copy = self._prepare_generation_config(generation_config)
        if config_copy is not None and config_overrides:
            for key, value in config_overrides.items():
                setattr(config_copy, key, value)
        if config_copy is not None:
            for key, value in effective_generate_kwargs.items():
                if hasattr(config_copy, key):
                    setattr(config_copy, key, value)

        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)

        if accept_model_kwargs:
            model_kwargs_sharding = {key: None for key in GENERATION_MODEL_INPUT_KEYS}

            def generate(
                state: EasyDeLState,
                input_ids: jax.Array,
                attention_mask: jax.Array,
                model_kwargs: dict[str, tp.Any],
            ):
                """Run model generation with additional model kwargs (e.g., multimodal inputs).

                Args:
                    state: Current model state containing parameters and model.
                    input_ids: Tokenized input prompt IDs.
                    attention_mask: Attention mask for the input sequence.
                    model_kwargs: Extra model inputs such as pixel values for
                        multimodal models.

                Returns:
                    Tuple of (generated sequences, sharded input_ids,
                    sharded attention_mask).
                """
                module = state.model
                with module.mesh:
                    shard_input_ids = input_ids
                    shard_attention_mask = attention_mask
                    if shard_inputs:
                        runtime_sharding_resolver = getattr(module.config, "runtime_sharding_resolver", None)
                        if runtime_sharding_resolver is not None:
                            axes = [common_types.BATCH, common_types.SEQUENCE_PARALLEL]
                            shard_input_ids = runtime_sharding_resolver.shard(
                                shard_input_ids,
                                axes=axes,
                                mode=common_types.MODE_PREFILL,
                            )
                            shard_attention_mask = runtime_sharding_resolver.shard(
                                shard_attention_mask,
                                axes=axes,
                                mode=common_types.MODE_PREFILL,
                            )
                    call_model_kwargs = compact_generation_model_kwargs(model_kwargs)
                    call_model_kwargs = prepare_generation_model_kwargs_for_call(
                        call_model_kwargs,
                        target_sequence_length=shard_attention_mask.shape[-1],
                        flatten_grouped_multimodal=False,
                    )
                    generate_inputs = {
                        "input_ids": shard_input_ids,
                        "attention_mask": shard_attention_mask,
                    }

                    if config_copy is None:
                        outputs = module.generate(
                            **generate_inputs,
                            **call_model_kwargs,
                            **effective_generate_kwargs,
                        )
                    else:
                        outputs = module.generate(
                            **generate_inputs,
                            generation_config=config_copy,
                            **call_model_kwargs,
                            **effective_generate_kwargs,
                        )

                    sequences: jax.Array = outputs.sequences if hasattr(outputs, "sequences") else outputs
                    return sequences, shard_input_ids, shard_attention_mask

            return compile_trainer_step(
                generate,
                mesh=mesh,
                in_shardings=(self.state_shardings, empty_sharding, empty_sharding, model_kwargs_sharding),
                out_shardings=(empty_sharding, empty_sharding, empty_sharding),
            )

        def generate(state: EasyDeLState, input_ids: jax.Array, attention_mask: jax.Array):
            """Run model generation from input_ids and attention_mask only.

            Args:
                state: Current model state containing parameters and model.
                input_ids: Tokenized input prompt IDs.
                attention_mask: Attention mask for the input sequence.

            Returns:
                Tuple of (generated sequences, sharded input_ids,
                sharded attention_mask).
            """
            module = state.model
            with module.mesh:
                shard_input_ids = input_ids
                shard_attention_mask = attention_mask
                if shard_inputs:
                    runtime_sharding_resolver = getattr(module.config, "runtime_sharding_resolver", None)
                    if runtime_sharding_resolver is not None:
                        axes = [common_types.BATCH, common_types.SEQUENCE_PARALLEL]
                        shard_input_ids = runtime_sharding_resolver.shard(
                            shard_input_ids,
                            axes=axes,
                            mode=common_types.MODE_PREFILL,
                        )
                        shard_attention_mask = runtime_sharding_resolver.shard(
                            shard_attention_mask,
                            axes=axes,
                            mode=common_types.MODE_PREFILL,
                        )

                if config_copy is None:
                    outputs = module.generate(
                        input_ids=shard_input_ids,
                        attention_mask=shard_attention_mask,
                        **effective_generate_kwargs,
                    )
                else:
                    outputs = module.generate(
                        input_ids=shard_input_ids,
                        attention_mask=shard_attention_mask,
                        generation_config=config_copy,
                        **effective_generate_kwargs,
                    )

            sequences: jax.Array = outputs.sequences if hasattr(outputs, "sequences") else outputs
            return sequences, shard_input_ids, shard_attention_mask

        return compile_trainer_step(
            generate,
            mesh=mesh,
            in_shardings=(self.state_shardings, empty_sharding, empty_sharding),
            out_shardings=(empty_sharding, empty_sharding, empty_sharding),
        )

    def generate_aio(
        self,
        input_ids: jax.Array | np.ndarray,
        attention_mask: jax.Array | np.ndarray | None = None,
        *,
        model_kwargs: dict[str, tp.Any] | None = None,
        state: EasyDeLState | None = None,
        generation_config: GenerationConfig | None = None,
        shard_inputs: bool | None = None,
        config_overrides: dict[str, tp.Any] | None = None,
        return_metadata: bool = False,
        all_gather: bool = False,
        **generate_kwargs,
    ):
        """Convenience wrapper around the compiled generation function.

        Handles generation configuration merging, function creation/caching,
        and optional all-gather across devices.

        Args:
            input_ids: Token IDs for the prompt.
            attention_mask: Optional attention mask. Defaults to all ones.
            model_kwargs: Optional dictionary of extra model inputs (e.g. multimodal
                tensors like ``pixel_values``). Keys must be supported by the model's
                ``prepare_inputs_for_generation``.
            state: Model state to use. Defaults to self.model_state.
            generation_config: Optional generation configuration override.
            shard_inputs: Whether to shard inputs across devices.
            config_overrides: Dictionary of generation config attribute overrides.
            return_metadata: If True, returns (sequences, prompt_ids, prompt_mask).
            all_gather: Whether to gather results from all devices.
            **generate_kwargs: Additional kwargs passed to generate.

        Returns:
            jax.Array: Generated sequences if return_metadata is False.
            tuple[jax.Array, jax.Array, jax.Array]: (sequences, prompt_ids, prompt_mask)
                if return_metadata is True.

        Raises:
            RuntimeError: If model state is not initialized.
        """

        if state is None:
            state = self.model_state
        if state is None:
            raise RuntimeError("Model state is not initialized; call after trainer setup.")

        if shard_inputs is None:
            shard_inputs = self.arguments.generation_shard_inputs

        input_ids = jnp.asarray(input_ids)
        if attention_mask is None:
            attention_mask = jnp.ones_like(input_ids, dtype=jnp.int32)
        else:
            attention_mask = jnp.asarray(attention_mask)
        normalized_model_kwargs = None
        has_model_kwargs = False
        if model_kwargs:
            normalized_model_kwargs, unsupported_model_kwargs = self._normalize_supported_generation_model_kwargs(
                state,
                model_kwargs,
            )
            if unsupported_model_kwargs:
                unsupported = ", ".join(unsupported_model_kwargs)
                raise ValueError(
                    "Compiled generation received raw model kwargs that are not supported by "
                    f"`prepare_inputs_for_generation`: {unsupported}."
                )
            normalized_model_kwargs = jax.tree_util.tree_map(
                lambda x: jnp.asarray(x) if x is not None else None,
                normalized_model_kwargs,
            )
            has_model_kwargs = bool(compact_generation_model_kwargs(normalized_model_kwargs))

        needs_custom_fn = bool(generation_config or config_overrides or generate_kwargs)
        if needs_custom_fn:
            merged_kwargs = self._default_generation_kwargs()
            merged_kwargs.update(generate_kwargs)
            merged_overrides = self._default_generation_config_overrides() or {}
            if config_overrides:
                merged_overrides.update(config_overrides)
            generate_fn = self.create_generate_function(
                generation_config=generation_config,
                shard_inputs=shard_inputs,
                config_overrides=merged_overrides or None,
                accept_model_kwargs=has_model_kwargs,
                **merged_kwargs,
            )
        else:
            default_kwargs = self._default_generation_kwargs()
            default_overrides = self._default_generation_config_overrides()
            if has_model_kwargs:
                if self.generate_function_with_model_kwargs is None:
                    self.generate_function_with_model_kwargs = self.create_generate_function(
                        shard_inputs=shard_inputs,
                        config_overrides=default_overrides,
                        accept_model_kwargs=True,
                        **default_kwargs,
                    )
                generate_fn = self.generate_function_with_model_kwargs
            else:
                if self.generate_function is None:
                    self.generate_function = self.create_generate_function(
                        shard_inputs=shard_inputs,
                        config_overrides=default_overrides,
                        **default_kwargs,
                    )
                generate_fn = self.generate_function

        if has_model_kwargs:
            sequences, prompt_ids, prompt_mask = generate_fn(
                state,
                input_ids,
                attention_mask,
                normalized_model_kwargs,
            )
        else:
            sequences, prompt_ids, prompt_mask = generate_fn(state, input_ids, attention_mask)

        if all_gather:
            sequences = self._all_gather(sequences)
            prompt_ids = self._all_gather(prompt_ids)
            prompt_mask = self._all_gather(prompt_mask)

        if return_metadata:
            return sequences, prompt_ids, prompt_mask
        return sequences

    def _auxiliary_generation_states(self) -> tuple[EasyDeLState, ...]:
        """Return non-policy states (e.g. reference/teacher) that may own eSurge runtimes."""
        states: list[EasyDeLState] = []
        for attr in ("ref_state", "reference_state", "teacher_state"):
            aux_state = getattr(self, attr, None)
            if aux_state is not None:
                states.append(aux_state)
        return tuple(states)

    @staticmethod
    def _state_leaf_signature(tree: tp.Any) -> tuple[tp.Any, tuple[tuple[tp.Any, tp.Any], ...]] | None:
        """Return ``(treedef, ((shape, dtype), ...))`` metadata for compatibility checks."""
        if tree is None:
            return None
        try:
            leaves, treedef = jax.tree_util.tree_flatten(tree)
        except Exception:
            return None
        leaf_meta = tuple((getattr(leaf, "shape", None), getattr(leaf, "dtype", None)) for leaf in leaves)
        return treedef, leaf_meta

    def _share_esurge_cache_scope_if_compatible(
        self,
        aux_state: EasyDeLState | None,
        *,
        primary_state: EasyDeLState | None = None,
    ) -> EasyDeLState | None:
        """Align ``aux_state.esurge_cache_scope_key`` with ``primary_state`` when compatible.

        Sharing the eSurge cache scope key prevents explicit reference/teacher
        states that match the policy architecture from allocating a second
        persistent eSurge engine in ``_ESURGE_MAP_CACHE``. Checks either exact
        ``graphdef`` equality or matching ``_source_layout_signature_for_esurge_metadata()``
        along with identical mesh and ``graphstate``/``graphother`` leaf shapes/dtypes.
        """
        if aux_state is None:
            return None
        primary = primary_state if primary_state is not None else getattr(self, "model_state", None)
        if primary is None:
            return aux_state
        primary_scope = getattr(primary, "esurge_cache_scope_key", None)
        if not isinstance(primary_scope, str) or not primary_scope:
            return aux_state
        if getattr(aux_state, "esurge_cache_scope_key", None) == primary_scope:
            return aux_state
        if not callable(getattr(aux_state, "replace", None)):
            return aux_state

        aux_graphdef = getattr(aux_state, "graphdef", None)
        primary_graphdef = getattr(primary, "graphdef", None)
        compatible = False
        if aux_graphdef is not None and primary_graphdef is not None:
            try:
                compatible = aux_graphdef is primary_graphdef or aux_graphdef == primary_graphdef
            except Exception:
                compatible = False

        if not compatible:
            try:
                aux_model = aux_state.model
                primary_model = primary.model
                aux_sig_fn = getattr(aux_model, "_source_layout_signature_for_esurge_metadata", None)
                primary_sig_fn = getattr(primary_model, "_source_layout_signature_for_esurge_metadata", None)
                if callable(aux_sig_fn) and callable(primary_sig_fn):
                    aux_sig = aux_sig_fn()
                    primary_sig = primary_sig_fn()
                    if aux_sig is not None and aux_sig == primary_sig:
                        same_mesh = getattr(aux_model, "mesh", None) == getattr(primary_model, "mesh", None)
                        if same_mesh:
                            gs_aux = self._state_leaf_signature(getattr(aux_state, "graphstate", None))
                            gs_pri = self._state_leaf_signature(getattr(primary, "graphstate", None))
                            go_aux = self._state_leaf_signature(getattr(aux_state, "graphother", None))
                            go_pri = self._state_leaf_signature(getattr(primary, "graphother", None))
                            compatible = gs_aux is not None and gs_aux == gs_pri and go_aux == go_pri
            except Exception:
                compatible = False

        if not compatible:
            return aux_state
        return aux_state.replace(esurge_cache_scope_key=primary_scope)

    def _release_esurge_for_state(
        self,
        target_state: EasyDeLState | None,
        *,
        clear_esurge_compiled_cache: bool = False,
    ) -> None:
        """Pause and release any eSurge runtime attached to ``target_state``."""
        if target_state is None:
            return
        try:
            model = target_state.model
            pause_esurge = getattr(model, "pause_esurge", None)
            if callable(pause_esurge):
                pause_esurge(
                    release_model_state=True,
                    clear_compiled_cache=clear_esurge_compiled_cache,
                )
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            log_debug_maybe(f"Failed to release generation runtime: {exc}")

    def release_generation_runtime(
        self,
        *,
        state: EasyDeLState | None = None,
        extra_states: collections.abc.Iterable[EasyDeLState | None] = (),
        clear_esurge_compiled_cache: bool = False,
    ) -> None:
        """Pause generation runtime while reclaiming rollout KV memory.

        When ``state`` is given, pauses and releases that state (plus any
        ``extra_states``). When ``state`` is ``None``, releases
        ``self.model_state`` along with any auxiliary generation states
        returned by :meth:`_auxiliary_generation_states` (such as
        ``ref_state``, ``reference_state``, and ``teacher_state``) and
        ``extra_states``, deduplicated by object identity and cache scope key.
        """

        self.generate_function = None
        self.generate_function_with_model_kwargs = None

        targets: list[EasyDeLState] = []
        if state is not None:
            targets.append(state)
        else:
            model_state = getattr(self, "model_state", None)
            if model_state is not None:
                targets.append(model_state)
            targets.extend(self._auxiliary_generation_states())
        for extra in extra_states:
            if extra is not None:
                targets.append(extra)

        seen_ids: set[int] = set()
        seen_scopes: set[str] = set()
        for target in targets:
            target_id = id(target)
            if target_id in seen_ids:
                continue
            seen_ids.add(target_id)
            scope_key = getattr(target, "esurge_cache_scope_key", None)
            if isinstance(scope_key, str) and scope_key:
                if scope_key in seen_scopes:
                    continue
                seen_scopes.add(scope_key)
            self._release_esurge_for_state(
                target,
                clear_esurge_compiled_cache=clear_esurge_compiled_cache,
            )

        gc.collect()

    def _normalize_supported_generation_model_kwargs(
        self,
        state: EasyDeLState,
        model_kwargs: dict[str, tp.Any] | None,
    ) -> tuple[dict[str, tp.Any] | None, tuple[str, ...]]:
        """Normalize raw generation kwargs against the model's generation entrypoint."""

        if not model_kwargs:
            return None, ()

        requested_model_kwargs = compact_generation_model_kwargs(
            normalize_generation_model_kwargs(model_kwargs),
        )
        if not requested_model_kwargs:
            return None, ()

        normalized_model_kwargs = normalize_generation_model_kwargs(
            model_kwargs,
            model_callable=state.model.prepare_inputs_for_generation,
        )
        unsupported_model_kwargs = tuple(
            sorted(
                set(requested_model_kwargs.keys()) - set(compact_generation_model_kwargs(normalized_model_kwargs).keys())
            )
        )
        return normalized_model_kwargs, unsupported_model_kwargs

    def maybe_release_generation_runtime(
        self,
        results: GenerationResults,
        *,
        state: EasyDeLState | None = None,
        release_runtime_after_generation: bool = True,
        clear_esurge_compiled_cache_after_generation: bool = True,
    ) -> GenerationResults:
        """Optionally release generation runtime after materializing outputs.

        This is intentionally opt-in per generation call. Some trainers perform
        multiple back-to-back generations (for example policy then reference
        rollouts), so unconditional teardown inside `rollout` would
        introduce avoidable resume/rebuild churn.
        """
        if not release_runtime_after_generation:
            return results

        logger.info_once("Releasing generation runtime after generation step.")
        jax.block_until_ready(results.sequences)
        jax.block_until_ready(results.completion_ids)
        self.release_generation_runtime(
            state=state,
            clear_esurge_compiled_cache=clear_esurge_compiled_cache_after_generation,
        )
        return results

    def supports_dynamic_sequence_buckets(self) -> bool:
        """Return whether dynamic sequence-length bucketing is active and safe for this trainer.

        Checks ``arguments.dynamic_sequence_buckets``, disables automatically when static
        dataloader multi-bucketing (``self._has_buckets``) is active, and disables for
        ``loss_type == "dr_grpo"`` whose denominator divides by the padded completion width.

        Subclasses with fixed-width loss invariants can override this hook cleanly; all
        rollout and batch-bucketing paths consult it automatically.
        """
        args = getattr(self, "arguments", None)
        if not bool(getattr(args, "dynamic_sequence_buckets", False)):
            return False
        if bool(getattr(self, "_has_buckets", False)):
            return False
        if str(getattr(args, "loss_type", "") or "").strip().lower() == "dr_grpo":
            return False
        return True

    def dynamic_sequence_alignment(self) -> int:
        """Return the required sequence-length multiple (e.g. sequence-parallel mesh axis size).

        Subclasses can override this hook to enforce kernel- or parallelism-specific
        sequence alignment across dynamic buckets.
        """
        mesh = getattr(self, "mesh", None)
        if mesh is None:
            model = getattr(self, "_model", None) or getattr(getattr(self, "model_state", None), "model", None)
            mesh = getattr(model, "mesh", None)
        shape = getattr(mesh, "shape", None)
        if isinstance(shape, dict):
            sp_size = int(shape.get("sp", 1) or 1)
            if sp_size > 1:
                return sp_size
        return 1

    def resolve_dynamic_sequence_widths(
        self,
        *,
        prompt_width: int,
        max_comp_width: int,
        max_observed_comp_len: int,
        sequence_length_buckets: tp.Sequence[int] | None = None,
        loss_type: str | None = None,
        sync_multihost: bool = True,
    ) -> tuple[int, int]:
        """Resolve ``(prompt_width, bucket_comp_width)`` for a rollout batch or wave.

        Standard hackable hook used by :meth:`_generate_via_esurge`,
        :meth:`bucket_rollout_results`, :class:`GRPOTrainer`, and
        :class:`AgentFlowTrainer`. Keeps ``prompt_width`` fixed so causal left-padding
        positions and per-token log-probabilities stay identical while shrinking
        trailing right-padded completion tokens to the tightest valid bucket.
        """
        p_w = max(1, int(prompt_width))
        max_c_w = max(1, int(max_comp_width))
        if not self.supports_dynamic_sequence_buckets():
            return p_w, max_c_w
        args = getattr(self, "arguments", None)
        resolved_buckets = (
            sequence_length_buckets
            if sequence_length_buckets is not None
            else getattr(args, "sequence_length_buckets", None)
        )
        resolved_loss_type = loss_type if loss_type is not None else getattr(args, "loss_type", None)
        observed = int(max_observed_comp_len)
        if sync_multihost:
            observed = sequence_bucketing.sync_max_int_across_hosts(observed)
        return sequence_bucketing.resolve_dynamic_sequence_widths(
            prompt_width=p_w,
            max_comp_width=max_c_w,
            max_observed_comp_len=observed,
            sequence_length_buckets=resolved_buckets,
            loss_type=resolved_loss_type,
            alignment=self.dynamic_sequence_alignment(),
        )

    def resolve_dynamic_sequence_length(
        self,
        *,
        max_length: int,
        max_observed_len: int,
        min_length: int = 1,
        sequence_length_buckets: tp.Sequence[int] | None = None,
        sync_multihost: bool = True,
    ) -> int:
        """Resolve a single-axis dynamic bucket length for right-padded sequence batches."""
        max_l = max(1, int(max_length))
        if not self.supports_dynamic_sequence_buckets():
            return max_l
        args = getattr(self, "arguments", None)
        resolved_buckets = (
            sequence_length_buckets
            if sequence_length_buckets is not None
            else getattr(args, "sequence_length_buckets", None)
        )
        observed = int(max_observed_len)
        if sync_multihost:
            observed = sequence_bucketing.sync_max_int_across_hosts(observed)
        return sequence_bucketing.resolve_dynamic_sequence_length(
            max_length=max_l,
            max_observed_len=observed,
            min_length=min_length,
            sequence_length_buckets=resolved_buckets,
            alignment=self.dynamic_sequence_alignment(),
        )

    def bucket_rollout_results(
        self,
        results: GenerationResults,
        *,
        max_comp_width: int | None = None,
        sync_multihost: bool = True,
    ) -> GenerationResults:
        """Trim trailing completion padding on ``results`` to the tightest dynamic bucket.

        Used by compiled rollouts and multi-turn rollout hooks whenever
        :meth:`supports_dynamic_sequence_buckets` is ``True``.
        """
        supports_fn = getattr(self, "supports_dynamic_sequence_buckets", None)
        if not (supports_fn() if callable(supports_fn) else BaseTrainer.supports_dynamic_sequence_buckets(self)):
            return results
        comp_ids = getattr(results, "completion_ids", None)
        prompt_ids = getattr(results, "prompt_ids", None)
        if comp_ids is None or prompt_ids is None or getattr(comp_ids, "ndim", 0) != 2:
            return results
        prompt_w = int(prompt_ids.shape[-1])
        cur_comp_w = int(comp_ids.shape[-1])
        max_c_w = int(max_comp_width) if max_comp_width is not None else cur_comp_w
        comp_mask = getattr(results, "completion_mask", None)
        if comp_mask is not None and getattr(comp_mask, "ndim", 0) == 2 and int(comp_mask.shape[-1]) == cur_comp_w:
            max_obs = sequence_bucketing._rightmost_active_length(comp_mask)
        else:
            pad_id = getattr(self, "_pad_token_id", None)
            if pad_id is not None:
                arr = np.asarray(jax.device_get(comp_ids))
                active_cols = np.any(arr != int(pad_id), axis=0)
                nz = np.flatnonzero(active_cols)
                max_obs = int(nz[-1]) + 1 if nz.size > 0 else 1
            else:
                max_obs = cur_comp_w
        resolve_fn = getattr(self, "resolve_dynamic_sequence_widths", None)
        if callable(resolve_fn):
            _, target_comp_w = resolve_fn(
                prompt_width=prompt_w,
                max_comp_width=min(cur_comp_w, max_c_w),
                max_observed_comp_len=max_obs,
                sync_multihost=sync_multihost,
            )
        else:
            _, target_comp_w = BaseTrainer.resolve_dynamic_sequence_widths(
                self,
                prompt_width=prompt_w,
                max_comp_width=min(cur_comp_w, max_c_w),
                max_observed_comp_len=max_obs,
                sync_multihost=sync_multihost,
            )
        if target_comp_w >= cur_comp_w:
            return results
        target_total_w = prompt_w + target_comp_w
        updates: dict[str, tp.Any] = {
            "completion_ids": comp_ids[:, :target_comp_w],
        }
        if comp_mask is not None and getattr(comp_mask, "ndim", 0) == 2 and int(comp_mask.shape[-1]) == cur_comp_w:
            updates["completion_mask"] = comp_mask[:, :target_comp_w]
        sequences = getattr(results, "sequences", None)
        if sequences is not None and getattr(sequences, "ndim", 0) == 2 and int(sequences.shape[-1]) >= target_total_w:
            updates["sequences"] = sequences[:, :target_total_w]
        sampling_logps = getattr(results, "sampling_per_token_logps", None)
        if (
            sampling_logps is not None
            and getattr(sampling_logps, "ndim", 0) == 2
            and int(sampling_logps.shape[-1]) == cur_comp_w
        ):
            updates["sampling_per_token_logps"] = sampling_logps[:, :target_comp_w]
        return results._replace(**updates)

    def bucket_training_batch(
        self,
        batch: dict[str, tp.Any],
        *,
        is_train: bool = True,
    ) -> dict[str, tp.Any]:
        """Trim trailing right-padding in ``batch`` to the tightest dynamic sequence bucket.

        Called automatically by :meth:`Trainer._execute_train_step` and
        :meth:`Trainer._execute_eval_step` right after ``_preprocess_batch_input`` so
        every online and offline trainer inherits dynamic sequence bucketing uniformly.
        No-op in O(1) when :meth:`supports_dynamic_sequence_buckets` is ``False``.
        """
        if not self.supports_dynamic_sequence_buckets():
            return batch
        args = getattr(self, "arguments", None)
        bucketed, effective_seq_len = sequence_bucketing.bucket_right_padded_batch(
            batch,
            sequence_length_buckets=getattr(args, "sequence_length_buckets", None),
            alignment=self.dynamic_sequence_alignment(),
            loss_type=getattr(args, "loss_type", None),
            pad_token_id=getattr(self, "_pad_token_id", None),
            sync_multihost=True,
        )
        if is_train and effective_seq_len is not None:
            self._last_dynamic_bucket_seq_length = int(effective_seq_len)
        return bucketed

    def should_detokenize_rollout(self, sampling_params: tp.Any) -> bool:
        """Return whether eSurge should detokenize rollout completions.

        Defaults to ``True`` (while non-streaming :meth:`eSurge.generate` automatically
        defers detokenization to a single batch call on request finish when no stop
        strings are active). Subclasses whose rollouts consume token IDs directly can
        override this hook to return ``False`` when no stop strings are configured.
        """
        if getattr(sampling_params, "stop", None):
            return True
        return bool(getattr(sampling_params, "detokenize", True))

    def resolve_rollout_sampling_params(
        self,
        *,
        config_overrides: dict[str, tp.Any] | None = None,
        generate_kwargs: dict[str, tp.Any] | None = None,
        require_logprobs: bool = False,
        detokenize: bool | None = None,
    ) -> tp.Any:
        """Resolve validated rollout :class:`SamplingParams` from ``self.arguments`` and overrides.

        Single canonical entry point shared across :meth:`rollout`,
        :meth:`_generate_via_esurge`, and wrapper trainers such as
        :class:`AgentFlowTrainer`. Subclasses can override this method to apply uniform
        sampling policies across all generation paths.
        """
        args = self.arguments
        try:
            sampling_params = esurge_generation.resolve_sampling(
                args,
                config_overrides,
                generate_kwargs=generate_kwargs or None,
            )
        except TypeError:
            merged_overrides = dict(config_overrides or {})
            if generate_kwargs:
                merged_overrides.update({k: v for k, v in generate_kwargs.items() if v is not None})
            sampling_params = esurge_generation.resolve_sampling(args, merged_overrides or None)
        if require_logprobs and getattr(sampling_params, "logprobs", None) is None:
            sampling_params = copy.copy(sampling_params)
            sampling_params.logprobs = 0
        if detokenize is not None:
            if not detokenize and not getattr(sampling_params, "stop", None):
                sampling_params = copy.copy(sampling_params)
                sampling_params.detokenize = False
        elif detokenize is None:
            should_detok = getattr(self, "should_detokenize_rollout", None)
            detokenize_ok = (
                should_detok(sampling_params)
                if callable(should_detok)
                else BaseTrainer.should_detokenize_rollout(self, sampling_params)
            )
            if not detokenize_ok and not getattr(sampling_params, "stop", None):
                sampling_params = copy.copy(sampling_params)
                sampling_params.detokenize = False
        return sampling_params

    def build_rollout_esurge_kwargs(
        self,
        *,
        processor: tp.Any = None,
        prompt_len: int | None = None,
        max_new_tokens: int | None = None,
        extra_kwargs: dict[str, tp.Any] | None = None,
    ) -> dict[str, tp.Any]:
        """Build keyword arguments for :meth:`EasyGenerationMixin.get_esurge`.

        Centralizes ``esurge_sharding_axis_dims``, ``esurge_sharding_dcn_axis_dims``,
        prefix snapshot settings, and cache sizing so every trainer shares the exact
        same eSurge runtime configuration contract.
        """
        resolved_processor = processor if processor is not None else self._get_processing_class()
        esurge_kwargs = esurge_generation.engine_kwargs(
            self.arguments,
            processor=resolved_processor,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
        )
        if extra_kwargs:
            esurge_kwargs.update(extra_kwargs)
        return esurge_kwargs

    def get_rollout_esurge(
        self,
        *,
        state: EasyDeLState | None = None,
        processor: tp.Any = None,
        prompt_len: int | None = None,
        max_new_tokens: int | None = None,
        extra_kwargs: dict[str, tp.Any] | None = None,
    ) -> tp.Any:
        """Acquire or refresh the trainer's eSurge engine via :meth:`build_rollout_esurge_kwargs`.

        Standard hackable entry point used by :meth:`_generate_via_esurge`,
        :meth:`maybe_benchmark`, and wrapper trainers such as :class:`AgentFlowTrainer`.
        """
        target_state = state or self.model_state
        build_kwargs = getattr(self, "build_rollout_esurge_kwargs", None)
        if callable(build_kwargs):
            esurge_kwargs = build_kwargs(
                processor=processor,
                prompt_len=prompt_len,
                max_new_tokens=max_new_tokens,
                extra_kwargs=extra_kwargs,
            )
        else:
            esurge_kwargs = BaseTrainer.build_rollout_esurge_kwargs(
                self,
                processor=processor,
                prompt_len=prompt_len,
                max_new_tokens=max_new_tokens,
                extra_kwargs=extra_kwargs,
            )
        _log_kwargs = {k: v for k, v in esurge_kwargs.items() if k != "tokenizer"}
        logger.info_once(f"Creating eSurge {pprint.pformat(_log_kwargs)}")
        return target_state.model.get_esurge(**esurge_kwargs)

    def can_use_continuous_rollout(
        self,
        state: EasyDeLState | None = None,
        *,
        extra_args: tp.Any | None = None,
    ) -> bool:
        """Return ``True`` when non-blocking concurrent eSurge continuous batching is available.

        Shared policy inherited by every EasyDeL trainer (GRPO, GSPO, DAPO, CISPO, GFPO, RLOO,
        PPO, OnlineDPO, SDPO, SDFT, OnPolicyDistillation, GKD, SeqKD, AgentFlow, and
        :meth:`maybe_generate` previews). Returns ``True`` when ``continuous_batching`` is enabled,
        an eSurge engine factory is available, and either running single-host or multi-host with
        ``esurge_distributed_coordination='zmq'``.
        """
        args = getattr(self, "arguments", None)
        if args is not None and not bool(getattr(args, "continuous_batching", True)):
            return False
        if extra_args is not None and not bool(getattr(extra_args, "continuous_batching", True)):
            return False

        target_state = state if state is not None else getattr(self, "model_state", None)
        model = getattr(target_state, "model", None) if target_state is not None else None
        has_esurge = callable(getattr(model, "get_esurge", None)) or (
            getattr(type(self), "get_rollout_esurge", None) is not BaseTrainer.get_rollout_esurge
        )
        if not has_esurge:
            return False

        if jax.process_count() <= 1:
            return True

        raw_coord = getattr(args, "esurge_distributed_coordination", None) if args is not None else None
        if (not raw_coord or str(raw_coord).strip().lower() == "replicated") and extra_args is not None:
            outer_coord = getattr(extra_args, "esurge_distributed_coordination", None)
            if outer_coord and str(outer_coord).strip().lower() != "replicated":
                raw_coord = outer_coord
        return str(raw_coord or "replicated").strip().lower() == "zmq"

    def run_continuous_rollout_session(
        self,
        *,
        state: EasyDeLState | None = None,
        processor: tp.Any = None,
        prompt_len: int | None = None,
        max_new_tokens: int | None = None,
        sampling_params: tp.Any | None = None,
        total_length_bound: int | None = None,
        decode_raw_fn: collections.abc.Callable[[list[int]], str] | None = None,
        decode_fn: collections.abc.Callable[[list[int]], str] | None = None,
        resolve_turn_max_tokens_fn: collections.abc.Callable[[int], int | None] | None = None,
        turn_timeout_seconds: float | None = None,
        straggler_cutoff_ratio: float | None = None,
        straggler_grace_seconds: float | None = None,
        leader_fn: collections.abc.Callable[[continuous_rollout.ContinuousRolloutSession], tp.Any],
        serialize_fn: collections.abc.Callable[[tp.Any], bytes],
        deserialize_fn: collections.abc.Callable[[bytes], tp.Any],
        request_prefix: str = "ed-cb",
        extra_esurge_kwargs: dict[str, tp.Any] | None = None,
    ) -> tp.Any:
        """Acquire eSurge and run a continuous-batching session with multi-host ZMQ synchronization.

        Handles engine acquisition via :meth:`get_rollout_esurge`, thread-safe request tracking,
        per-turn timeouts, straggler cutoff timers, clean engine draining, and leader-to-worker
        broadcasting on multi-host meshes so subclasses never re-implement this lifecycle.
        """
        target_state = state or self.model_state
        args = getattr(self, "arguments", None)
        resolved_processor = processor if processor is not None else self._get_processing_class()
        get_esurge = getattr(self, "get_rollout_esurge", None)
        if callable(get_esurge):
            esurge_engine = get_esurge(
                state=target_state,
                processor=resolved_processor,
                prompt_len=prompt_len,
                max_new_tokens=max_new_tokens,
                extra_kwargs=extra_esurge_kwargs,
            )
        else:
            esurge_engine = BaseTrainer.get_rollout_esurge(
                self,
                state=target_state,
                processor=resolved_processor,
                prompt_len=prompt_len,
                max_new_tokens=max_new_tokens,
                extra_kwargs=extra_esurge_kwargs,
            )

        base_sp = sampling_params
        if base_sp is None:
            resolve_sp = getattr(self, "resolve_rollout_sampling_params", None)
            if callable(resolve_sp):
                base_sp = resolve_sp(
                    config_overrides={"num_return_sequences": 1},
                    require_logprobs=True,
                    detokenize=False,
                )
            else:
                base_sp = BaseTrainer.resolve_rollout_sampling_params(
                    self,
                    config_overrides={"num_return_sequences": 1},
                    require_logprobs=True,
                    detokenize=False,
                )

        if decode_raw_fn is None and resolved_processor is not None:

            def _default_decode_raw(ids: list[int]) -> str:
                try:
                    return str(resolved_processor.decode(ids, skip_special_tokens=False))
                except TypeError:
                    return str(resolved_processor.decode(ids))

            decode_raw_fn = _default_decode_raw

        if decode_fn is None and resolved_processor is not None:

            def _default_decode_clean(ids: list[int]) -> str:
                try:
                    return str(resolved_processor.decode(ids, skip_special_tokens=True))
                except TypeError:
                    return str(resolved_processor.decode(ids))

            decode_fn = _default_decode_clean

        resolved_timeout = (
            turn_timeout_seconds if turn_timeout_seconds is not None else getattr(args, "turn_timeout_seconds", None)
        )
        resolved_cutoff = (
            straggler_cutoff_ratio
            if straggler_cutoff_ratio is not None
            else getattr(args, "straggler_cutoff_ratio", None)
        )
        resolved_grace = (
            straggler_grace_seconds
            if straggler_grace_seconds is not None
            else getattr(args, "straggler_grace_seconds", 15.0)
        )
        resolved_bound = (
            total_length_bound
            if total_length_bound is not None
            else (esurge_generation.generation_length_bound(args) if args is not None else None)
        )

        def _run_leader() -> tp.Any:
            session = continuous_rollout.ContinuousRolloutSession(
                esurge=esurge_engine,
                base_sampling_params=base_sp,
                pad_token_id=int(getattr(self, "_pad_token_id", 0) or 0),
                total_length_bound=resolved_bound,
                turn_timeout_seconds=resolved_timeout,
                straggler_cutoff_ratio=resolved_cutoff,
                straggler_grace_seconds=float(resolved_grace or 0.0),
                decode_raw_fn=decode_raw_fn,
                decode_fn=decode_fn,
                resolve_turn_max_tokens_fn=resolve_turn_max_tokens_fn,
                request_prefix=request_prefix,
            )
            try:
                out = leader_fn(session)
            finally:
                session.drain_and_close()
            self._last_continuous_rollout_metrics = session.metrics("rollout")
            return out

        return continuous_rollout.run_coordinated_esurge_session(
            esurge_engine,
            leader_fn=_run_leader,
            serialize_fn=serialize_fn,
            deserialize_fn=deserialize_fn,
        )

    def rollout_heterogeneous(
        self,
        items: collections.abc.Sequence[tp.Any],
        *,
        state: EasyDeLState | None = None,
        is_gateway_flags: collections.abc.Sequence[bool],
        continuous_runner: collections.abc.Callable[[continuous_rollout.ContinuousRolloutSession], list[tp.Any]]
        | None = None,
        lockstep_gateway_runner: collections.abc.Callable[[list[int], list[tp.Any]], list[tp.Any]] | None = None,
        lockstep_step_runner: collections.abc.Callable[[list[int], list[tp.Any]], list[tp.Any]] | None = None,
        serialize_fn: collections.abc.Callable[[tp.Any], bytes] | None = None,
        deserialize_fn: collections.abc.Callable[[bytes], tp.Any] | None = None,
        use_continuous: bool | None = None,
        **session_kwargs: tp.Any,
    ) -> list[tp.Any]:
        """Run a homogeneous or heterogeneous rollout wave via continuous batching or lockstep fallback.

        When continuous batching is available (default on single-host or multi-host ZMQ) and
        ``continuous_runner`` is provided, executes all gateway and direct-step items concurrently
        in one barrier-free :class:`ContinuousRolloutSession`. Otherwise partitions the wave into
        gateway and direct-step subsets via :func:`run_heterogeneous_lockstep_partition` and
        reassembles outputs in exact input order.
        """
        if not items:
            return []
        can_cb = bool(use_continuous) if use_continuous is not None else self.can_use_continuous_rollout(state=state)
        if can_cb and callable(continuous_runner):
            return self.run_continuous_rollout_session(
                state=state,
                leader_fn=continuous_runner,
                serialize_fn=serialize_fn or (lambda x: json.dumps(x).encode("utf-8")),
                deserialize_fn=deserialize_fn or (lambda b: json.loads(b.decode("utf-8"))),
                **session_kwargs,
            )
        if not callable(lockstep_gateway_runner) or not callable(lockstep_step_runner):
            raise ValueError(
                "Lockstep heterogeneous rollout requires both `lockstep_gateway_runner` and `lockstep_step_runner`."
            )
        return continuous_rollout.run_heterogeneous_lockstep_partition(
            items,
            is_gateway_flags,
            gateway_runner=lockstep_gateway_runner,
            step_runner=lockstep_step_runner,
        )

    def rollout(
        self,
        input_ids: jax.Array | np.ndarray | None = None,
        attention_mask: jax.Array | np.ndarray | None = None,
        prompts: str | list[str] | None = None,
        *,
        model_kwargs: dict[str, tp.Any] | None = None,
        state: EasyDeLState | None = None,
        use_esurge: bool | None = None,
        apply_chat_template: bool = False,
        generation_config: GenerationConfig | None = None,
        shard_inputs: bool | None = None,
        config_overrides: dict[str, tp.Any] | None = None,
        release_runtime_after_generation: bool = True,
        clear_esurge_compiled_cache_after_generation: bool = False,
        all_gather: bool = False,
        **generate_kwargs,
    ) -> GenerationResults:
        """Unified generation interface supporting both compiled and eSurge generation.

        This method provides a single interface for generation that automatically handles:
        - Conversion between text prompts and token IDs
        - Selection between eSurge and compiled generation based on configuration
        - Consistent output format regardless of generation method
        - Optional chat template application

        Args:
            input_ids: Optional token IDs for the prompt. If None, must provide prompts. On the
                eSurge path each row's mask-selected ids are the request's prompt tokens, sent
                without re-tokenization.
            attention_mask: Optional attention mask for input_ids.
            prompts: Optional text prompt(s). If None, must provide input_ids.
            state: Model state to use for generation. Defaults to self.model_state.
            use_esurge: Whether to use eSurge generation. Defaults to True; only Nash-MD's mixture
                rollout passes False.
            apply_chat_template: Whether to apply chat template to prompts. Default False.
                If True and prompts is a string, wraps it in [{"role": "user", "content": prompt}].
            generation_config: Optional generation configuration.
            shard_inputs: Whether to shard inputs across devices.
            config_overrides: Optional overrides for generation config.
            model_kwargs: Optional dictionary of extra model inputs (e.g. multimodal
                tensors). Keys must be supported by the model's
                ``prepare_inputs_for_generation``.
            release_runtime_after_generation: Whether to release the eSurge runtime
                after generation completes. Defaults to True.
            clear_esurge_compiled_cache_after_generation: Whether to clear the eSurge
                compiled function cache after generation. Defaults to False.
            all_gather: Whether to gather results from all devices.
            **generate_kwargs: Additional kwargs passed to generation.

        Returns:
            GenerationResults: NamedTuple containing:
                - generation_results: The result text
                - prompt_ids: Token IDs for the prompt
                - prompt_mask: Attention mask for the prompt
                - sequences: Complete generated sequences (including prompt)

        Raises:
            ValueError: If neither input_ids nor prompts are provided.

        Example:
            >>> # Generate from token IDs (GRPO-style, no chat template)
            >>> results = trainer.rollout(
            ...     input_ids=prompt_ids,
            ...     attention_mask=mask,
            ...     apply_chat_template=False  # Raw generation
            ... )
            >>>
            >>> # Generate with chat template (preview generation)
            >>> results = trainer.rollout(
            ...     prompts="Explain quantum computing",
            ...     apply_chat_template=True  # Applies chat template
            ... )
            >>>
            >>> # eSurge with chat format
            >>> results = trainer.rollout(
            ...     prompts=[{"role": "user", "content": "Hello"}],
            ...     use_esurge=True
            ... )
        """
        if input_ids is None and prompts is None:
            raise ValueError("Must provide either input_ids or prompts")

        state = state or self.model_state
        args = self.arguments
        if shard_inputs is None:
            shard_inputs = args.generation_shard_inputs
        processor = self._get_processing_class()
        normalized_model_kwargs, unsupported_model_kwargs = self._normalize_supported_generation_model_kwargs(
            state,
            model_kwargs,
        )
        if unsupported_model_kwargs:
            unsupported = ", ".join(unsupported_model_kwargs)
            raise ValueError(
                "Raw generation model kwargs are not supported by this model's "
                f"`prepare_inputs_for_generation`: {unsupported}."
            )
        has_model_kwargs = bool(compact_generation_model_kwargs(normalized_model_kwargs))

        if use_esurge is None:
            use_esurge = True
        if has_model_kwargs and prompts is not None and input_ids is None:
            raise ValueError(
                "Raw model kwargs require pretokenized `input_ids`/`attention_mask`. "
                "Use eSurge with multimodal messages or pass tokenized prompts.",
            )
        if use_esurge and has_model_kwargs:
            logger.warning_once(
                "Disabling eSurge generation because raw model kwargs were provided; "
                "falling back to compiled generation.",
            )
            use_esurge = False
        pad_token_id = self._pad_token_id
        resolve_sp = getattr(self, "resolve_rollout_sampling_params", None)
        if callable(resolve_sp):
            sampling_params = resolve_sp(
                config_overrides=config_overrides,
                generate_kwargs=generate_kwargs or None,
                require_logprobs=False,
            )
        else:
            sampling_params = BaseTrainer.resolve_rollout_sampling_params(
                self,
                config_overrides=config_overrides,
                generate_kwargs=generate_kwargs or None,
                require_logprobs=False,
            )

        if use_esurge:
            return self._generate_via_esurge(
                input_ids=input_ids,
                attention_mask=attention_mask,
                prompts=prompts,
                processor=processor,
                pad_token_id=pad_token_id,
                sampling_params=sampling_params,
                state=state,
                apply_chat_template=apply_chat_template,
                all_gather=all_gather,
                release_runtime_after_generation=release_runtime_after_generation,
                clear_esurge_compiled_cache_after_generation=clear_esurge_compiled_cache_after_generation,
                generate_kwargs=generate_kwargs,
            )
        return self._generate_via_compiled(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompts=prompts,
            processor=processor,
            pad_token_id=pad_token_id,
            sampling_params=sampling_params,
            state=state,
            apply_chat_template=apply_chat_template,
            generation_config=generation_config,
            shard_inputs=shard_inputs,
            config_overrides=config_overrides,
            normalized_model_kwargs=normalized_model_kwargs,
            has_model_kwargs=has_model_kwargs,
            all_gather=all_gather,
            release_runtime_after_generation=release_runtime_after_generation,
            clear_esurge_compiled_cache_after_generation=clear_esurge_compiled_cache_after_generation,
            generate_kwargs=generate_kwargs,
        )

    def _generate_via_esurge(
        self,
        *,
        input_ids,
        attention_mask,
        prompts,
        processor,
        pad_token_id,
        sampling_params,
        state,
        apply_chat_template,
        all_gather,
        release_runtime_after_generation,
        clear_esurge_compiled_cache_after_generation,
        generate_kwargs: dict[str, tp.Any] | None = None,
    ) -> GenerationResults:
        """Run one rollout through eSurge and return unified results.

        Pretokenized ``input_ids`` reach the engine as token ids: each row's mask-selected ids are its request's
        prompt tokens, so the model is conditioned on exactly the trainer's prompt. The request text (the caller's
        ``prompts`` when given, else each row decoded) goes along for the output parsers and becomes the rows'
        ``completion_prompts``. Text prompts without ids are tokenized by the engine. eSurge returns outputs in
        request order, so completion ``i`` of prompt ``j`` is row ``j * n + i``; see
        :func:`~easydel.trainers._shared.esurge_generation.outputs_to_arrays`.

        The engine's ``max_model_len`` comes from :func:`~easydel.trainers._shared.esurge_generation.engine_kwargs`,
        so calls whose prompt width and token budget fit in the trainer's bound reuse one engine. See
        :meth:`rollout` for the arguments.

        Returns:
            GenerationResults: The unified generation results.

        Raises:
            ValueError: If ``apply_chat_template`` is combined with ``input_ids``, if caller prompts and
                ``input_ids`` rows differ in number, or if no prompt is available.
        """
        args = self.arguments
        prompt_token_ids = None
        if input_ids is not None:
            if apply_chat_template:
                raise ValueError(
                    "apply_chat_template applies to text prompts; pretokenized input_ids are sent to eSurge as is."
                )
            # The caller's padded prompt width P: the returned arrays keep it, and it sizes the engine.
            prompt_seq_len = int(np.shape(input_ids)[-1])
            prompt_token_ids = esurge_generation.prompt_token_id_rows(input_ids, attention_mask, pad_token_id)
            if prompts is not None:
                prompts = self._normalize_esurge_prompts(prompts, False)
                if len(prompts) != len(prompt_token_ids):
                    raise ValueError(
                        f"Got {len(prompts)} prompts for {len(prompt_token_ids)} rows of input_ids; "
                        "pass one prompt per row."
                    )
            if prompts is None or not all(isinstance(prompt, str) for prompt in prompts):
                # Each request keeps a text for the output parsers: the row decoded where the caller gave none.
                decoded = self._decode_prompt_batch(processor, input_ids, False, pad_token_id, True, attention_mask)
                if prompts is None:
                    prompts = decoded
                else:
                    prompts = [
                        prompt if isinstance(prompt, str) else text
                        for prompt, text in zip(prompts, decoded, strict=True)
                    ]
        else:
            prompt_seq_len = args.max_length or 2048
            prompts = self._normalize_esurge_prompts(prompts, apply_chat_template)
        return_prompts = prompts
        if not prompts:
            raise ValueError("No prompts available for eSurge generation")

        # Request the sampled token only (no vocabulary top-k payload). Keep
        # caller-owned params unchanged, including for follow-up tool rollouts.
        sampling_params = copy.copy(sampling_params)
        raw_per_prompt_sp = None
        if generate_kwargs:
            raw_per_prompt_sp = generate_kwargs.get("per_prompt_sampling_params")
            _direct_overrides = {
                k: v
                for k, v in generate_kwargs.items()
                if v is not None and k not in {"use_tqdm", "stream", "per_prompt_sampling_params"}
            }
            if _direct_overrides and hasattr(esurge_generation, "apply_sampling_overrides"):
                sampling_params = esurge_generation.apply_sampling_overrides(
                    sampling_params,
                    _direct_overrides,
                )
        if sampling_params.logprobs is None:
            sampling_params.logprobs = 0
        should_detok = getattr(self, "should_detokenize_rollout", None)
        detokenize_rollout = (
            should_detok(sampling_params)
            if callable(should_detok)
            else BaseTrainer.should_detokenize_rollout(self, sampling_params)
        )
        if not detokenize_rollout and not getattr(sampling_params, "stop", None):
            sampling_params.detokenize = False

        resolved_per_prompt_sp: list[tp.Any] | None = None
        if raw_per_prompt_sp is not None:
            raw_list = list(raw_per_prompt_sp)
            if len(raw_list) != len(prompts):
                raise ValueError(f"Got {len(raw_list)} per_prompt_sampling_params entries for {len(prompts)} prompts.")
            resolved_per_prompt_sp = []
            for entry in raw_list:
                if entry is None:
                    sp_i = copy.copy(sampling_params)
                elif isinstance(entry, collections.abc.Mapping):
                    sp_i = esurge_generation.apply_sampling_overrides(copy.copy(sampling_params), dict(entry))
                else:
                    sp_i = copy.copy(entry)
                if getattr(sp_i, "logprobs", None) is None:
                    sp_i.logprobs = 0
                if not detokenize_rollout and not getattr(sp_i, "stop", None):
                    sp_i.detokenize = False
                resolved_per_prompt_sp.append(sp_i)

        use_tqdm = (
            bool(generate_kwargs["use_tqdm"])
            if generate_kwargs and generate_kwargs.get("use_tqdm") is not None
            else args.esurge_use_tqdm
        )
        max_new_tokens = sampling_params.max_tokens
        if max_new_tokens is None:
            max_new_tokens = esurge_generation.DEFAULT_MAX_NEW_TOKENS
        if resolved_per_prompt_sp is not None:
            max_new_tokens = max(
                int(getattr(sp_i, "max_tokens", None) or max_new_tokens) for sp_i in resolved_per_prompt_sp
            )

        logger.info_once(
            f"SamplingParams(max_tokens={sampling_params.max_tokens},"
            f" temperature={sampling_params.temperature},"
            f" top_p={sampling_params.top_p},"
            f" top_k={sampling_params.top_k},"
            f" presence_penalty={sampling_params.presence_penalty},"
            f" frequency_penalty={sampling_params.frequency_penalty},"
            f" repetition_penalty={sampling_params.repetition_penalty},"
            f" n={sampling_params.n})"
        )
        esurge_engine = None

        def _cleanup_failed_esurge_generation() -> None:
            """Best-effort teardown of an eSurge engine after a generation failure.

            Pauses the engine and optionally releases its model state /
            compiled cache so the next training step starts from a clean
            slate.  All exceptions are swallowed since this runs on the
            error path.
            """
            if esurge_engine is None:
                try:
                    # If setup failed before returning an engine handle, release via
                    # the trainer runtime helper so model state and compiled cache flags match.
                    self.release_generation_runtime(
                        state=state,
                        clear_esurge_compiled_cache=clear_esurge_compiled_cache_after_generation,
                    )
                except Exception as cleanup_exc:  # pragma: no cover - best-effort resource cleanup
                    log_debug_maybe(f"Failed to pause eSurge engine(s) after setup failure: {cleanup_exc}")
                return

            try:
                esurge_engine.pause()
                if hasattr(esurge_engine, "release_model_state"):
                    esurge_engine.release_model_state(clear_compiled_cache=clear_esurge_compiled_cache_after_generation)
            except Exception as cleanup_exc:  # pragma: no cover - best-effort resource cleanup
                log_debug_maybe(f"Failed to pause/release eSurge engine after generation failure: {cleanup_exc}")

        outputs: list[RequestOutput]
        try:
            get_esurge = getattr(self, "get_rollout_esurge", None)
            if callable(get_esurge):
                esurge_engine = get_esurge(
                    state=state,
                    processor=processor,
                    prompt_len=prompt_seq_len,
                    max_new_tokens=max_new_tokens,
                )
            else:
                esurge_engine = BaseTrainer.get_rollout_esurge(
                    self,
                    state=state,
                    processor=processor,
                    prompt_len=prompt_seq_len,
                    max_new_tokens=max_new_tokens,
                )
            can_cb_fn = getattr(self, "can_use_continuous_rollout", None)
            can_cb = (
                bool(can_cb_fn(state)) if callable(can_cb_fn) else BaseTrainer.can_use_continuous_rollout(self, state)
            )
            has_timeout = getattr(args, "turn_timeout_seconds", None) is not None
            has_cutoff = getattr(args, "straggler_cutoff_ratio", None) is not None
            is_multihost_zmq = (
                jax.process_count() > 1
                and str(getattr(args, "esurge_distributed_coordination", "replicated") or "replicated").strip().lower()
                == "zmq"
            )
            use_continuous_session = can_cb and (
                resolved_per_prompt_sp is not None or has_timeout or has_cutoff or is_multihost_zmq
            )

            if use_continuous_session:

                def _leader_prompt_rollout() -> list[RequestOutput]:
                    session = continuous_rollout.ContinuousRolloutSession(
                        esurge=esurge_engine,
                        base_sampling_params=sampling_params,
                        pad_token_id=int(pad_token_id or 0),
                        total_length_bound=esurge_generation.generation_length_bound(args),
                        turn_timeout_seconds=getattr(args, "turn_timeout_seconds", None),
                        straggler_cutoff_ratio=getattr(args, "straggler_cutoff_ratio", None),
                        straggler_grace_seconds=float(getattr(args, "straggler_grace_seconds", 15.0) or 0.0),
                        request_prefix="ed-rollout",
                    )
                    try:
                        out_rows = continuous_rollout.run_continuous_prompt_rollout(
                            session,
                            prompts=prompts,
                            prompt_token_ids=prompt_token_ids,
                            sampling_params=sampling_params,
                            per_prompt_sampling_params=resolved_per_prompt_sp,
                            use_tqdm=use_tqdm,
                        )
                    finally:
                        session.drain_and_close()
                    self._last_continuous_rollout_metrics = session.metrics("rollout")
                    return out_rows

                outputs = continuous_rollout.run_coordinated_esurge_session(
                    esurge_engine,
                    leader_fn=_leader_prompt_rollout,
                    serialize_fn=continuous_rollout.serialize_request_outputs,
                    deserialize_fn=continuous_rollout.deserialize_request_outputs,
                )
            elif resolved_per_prompt_sp is not None:
                # Lockstep heterogeneous fallback: preserve exact per-prompt SamplingParams in order.
                outputs = []
                for idx, (prompt_item, sp_i) in enumerate(zip(prompts, resolved_per_prompt_sp, strict=True)):
                    if prompt_token_ids is None:
                        part = state.model._call_esurge_engine(
                            esurge_engine,
                            prompts=[prompt_item],
                            sampling_params=sp_i,
                            stream=False,
                            use_tqdm=False,
                        )
                    else:
                        part = esurge_engine.generate(
                            prompts=[prompt_item],
                            sampling_params=sp_i,
                            use_tqdm=False,
                            prompt_token_ids=[prompt_token_ids[idx]],
                        )
                    outputs.extend(part)
            elif prompt_token_ids is None:
                # Use the resolved engine directly to avoid a second get_esurge()/refresh pass.
                outputs = state.model._call_esurge_engine(
                    esurge_engine,
                    prompts=prompts,
                    sampling_params=sampling_params,
                    stream=False,
                    use_tqdm=use_tqdm,
                )
            else:
                outputs = esurge_engine.generate(
                    prompts=prompts,
                    sampling_params=sampling_params,
                    use_tqdm=use_tqdm,
                    prompt_token_ids=prompt_token_ids,
                )
        except BaseException:
            _cleanup_failed_esurge_generation()
            raise

        try:
            target_comp_width = max_new_tokens
            supports_buckets = getattr(self, "supports_dynamic_sequence_buckets", None)
            buckets_enabled = (
                supports_buckets() if callable(supports_buckets) else BaseTrainer.supports_dynamic_sequence_buckets(self)
            )
            if buckets_enabled:
                max_observed_comp_len = max(
                    (
                        len(getattr(completion, "token_ids", ()) or ())
                        for output in outputs
                        for completion in (getattr(output, "outputs", None) or ())
                    ),
                    default=0,
                )
                resolve_widths = getattr(self, "resolve_dynamic_sequence_widths", None)
                if callable(resolve_widths):
                    _, target_comp_width = resolve_widths(
                        prompt_width=prompt_seq_len,
                        max_comp_width=max_new_tokens,
                        max_observed_comp_len=max_observed_comp_len,
                        sync_multihost=True,
                    )
                else:
                    _, target_comp_width = BaseTrainer.resolve_dynamic_sequence_widths(
                        self,
                        prompt_width=prompt_seq_len,
                        max_comp_width=max_new_tokens,
                        max_observed_comp_len=max_observed_comp_len,
                        sync_multihost=True,
                    )
            outputs_kwargs: dict[str, tp.Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "return_prompts": return_prompts,
                "pad_token_id": pad_token_id,
                "max_seq_len": prompt_seq_len,
                "max_new_tokens": target_comp_width,
            }
            if "mesh" in inspect.signature(esurge_generation.outputs_to_arrays).parameters:
                resolved_mesh = getattr(getattr(state, "model", None), "mesh", None)
                if resolved_mesh is None:
                    model_ref = getattr(self, "_model", None)
                    if model_ref is None:
                        try:
                            model_ref = self.model
                        except AttributeError:
                            model_ref = None
                    resolved_mesh = getattr(model_ref, "mesh", None)
                outputs_kwargs["mesh"] = resolved_mesh
            arrays = esurge_generation.outputs_to_arrays(outputs, **outputs_kwargs)
            prompt_ids = arrays.prompt_ids
            prompt_mask = arrays.prompt_mask
            sequences = arrays.sequences
            completion_ids = arrays.completion_ids
            completion_mask = arrays.completion_mask
            output_records = arrays.output_records
            reasoning_records = arrays.reasoning_records
            tool_call_records = arrays.tool_call_records
            raw_output_records = arrays.raw_output_records
            finish_reason_records = arrays.finish_reason_records
            completion_prompts = arrays.completion_prompts
            sampling_per_token_logps = arrays.sampling_per_token_logps

            if all_gather:
                sequences = self._all_gather(sequences)
                prompt_ids = self._all_gather(prompt_ids)
                prompt_mask = self._all_gather(prompt_mask)
                completion_ids = self._all_gather(completion_ids)
                completion_mask = self._all_gather(completion_mask)
                if sampling_per_token_logps is not None:
                    sampling_per_token_logps = self._all_gather(sampling_per_token_logps)
            results = self.maybe_release_generation_runtime(
                GenerationResults(
                    generation_results=output_records,
                    prompt_ids=prompt_ids,
                    prompt_mask=prompt_mask,
                    sequences=sequences,
                    completion_ids=completion_ids,
                    completion_mask=completion_mask,
                    decoded_prompts=return_prompts,
                    completion_prompts=completion_prompts,
                    text=output_records,
                    reasoning=reasoning_records,
                    tool_calls=tool_call_records,
                    raw_text=raw_output_records,
                    finish_reason=finish_reason_records,
                    sampling_per_token_logps=sampling_per_token_logps,
                ),
                state=state,
                release_runtime_after_generation=release_runtime_after_generation,
                clear_esurge_compiled_cache_after_generation=clear_esurge_compiled_cache_after_generation,
            )
        except BaseException:
            _cleanup_failed_esurge_generation()
            raise
        return results

    def _generate_via_compiled(
        self,
        *,
        input_ids,
        attention_mask,
        prompts,
        processor,
        pad_token_id,
        sampling_params,
        state,
        apply_chat_template,
        generation_config,
        shard_inputs,
        config_overrides,
        normalized_model_kwargs,
        has_model_kwargs,
        all_gather,
        release_runtime_after_generation,
        clear_esurge_compiled_cache_after_generation,
        generate_kwargs,
    ) -> GenerationResults:
        """Run the compiled generation path and return unified results.

        Pure code motion of the ``else`` (compiled) branch of
        :meth:`rollout`; see that method for argument semantics.

        Returns:
            GenerationResults: The unified generation results.
        """
        args = self.arguments
        prompt_text_records: list[str] = []

        if input_ids is None:
            if prompts is None:
                raise ValueError("Must provide prompts when input_ids is None")
            if processor is None or not hasattr(processor, "encode"):
                raise ValueError("Cannot tokenize prompts without a valid processor")

            normalized_prompts = self._normalize_esurge_prompts(prompts, apply_chat_template)
            if not normalized_prompts:
                raise ValueError("No prompts provided for generation")

            max_seq_len = args.max_length or 2048

            # Ensure left-padding for RL training (prompts should align at the right)
            has_padding_side = hasattr(processor, "padding_side")
            original_padding_side = getattr(processor, "padding_side", None)
            if has_padding_side:
                processor.padding_side = "left"

            encoded_ids: list[np.ndarray] = []
            encoded_masks: list[np.ndarray] = []

            try:
                for normalized in normalized_prompts:
                    if isinstance(normalized, list):
                        if not apply_chat_template or not hasattr(processor, "apply_chat_template"):
                            raise ValueError(
                                "Chat prompts require apply_chat_template=True when using compiled generation"
                            )
                        encoding = processor.apply_chat_template(
                            normalized,
                            return_tensors="np",
                            padding="max_length",
                            max_length=max_seq_len,
                            truncation=True,
                            add_generation_prompt=True,
                            return_dict=True,
                        )
                        prompt_text_records.append(str(normalized))
                    else:
                        encoding = processor(
                            normalized,
                            return_tensors="np",
                            padding="max_length",
                            max_length=max_seq_len,
                            truncation=True,
                            add_special_tokens=True,
                        )
                        prompt_text_records.append(normalized)

                    ids = np.asarray(encoding["input_ids"], dtype=np.int32)
                    mask = encoding.get("attention_mask")
                    if mask is None:
                        mask = np.ones_like(ids, dtype=np.int32)
                    else:
                        mask = np.asarray(mask, dtype=np.int32)
                    encoded_ids.append(ids)
                    encoded_masks.append(mask)
            finally:
                if has_padding_side and original_padding_side is not None:
                    processor.padding_side = original_padding_side

            input_ids = jnp.asarray(np.concatenate(encoded_ids, axis=0), dtype=jnp.int32)
            attention_mask = jnp.asarray(np.concatenate(encoded_masks, axis=0), dtype=jnp.int32)

        # Use compiled generation (internal call, deprecation warning suppressed)
        sequences, prompt_ids, prompt_mask = self.generate_aio(
            input_ids=input_ids,
            attention_mask=attention_mask,
            model_kwargs=normalized_model_kwargs if has_model_kwargs else None,
            state=state,
            generation_config=generation_config,
            shard_inputs=shard_inputs,
            config_overrides=config_overrides,
            return_metadata=True,
            all_gather=all_gather,
            **generate_kwargs,
        )
        max_new_tokens = sampling_params.max_tokens
        prompt_len = prompt_ids.shape[1]
        completion_ids = sequences[:, prompt_len : prompt_len + max_new_tokens]
        completion_mask = self._make_attn_mask(completion_ids)
        decoded_prompt_texts = self._decode_prompt_batch(processor, prompt_ids, False, pad_token_id, True)

        # Build per-completion prompt list aligned with generated rows.
        completion_prompts: list[str | list[dict[str, str]]] = []
        repeat_factor = completion_ids.shape[0] // max(len(decoded_prompt_texts), 1)
        repeat_factor = max(repeat_factor, 1)
        for text_prompt in decoded_prompt_texts:
            completion_prompts.extend([text_prompt] * repeat_factor)
        if len(completion_prompts) < completion_ids.shape[0] and decoded_prompt_texts:
            completion_prompts.extend([decoded_prompt_texts[-1]] * (completion_ids.shape[0] - len(completion_prompts)))
        completion_prompts = completion_prompts[: completion_ids.shape[0]]

        generated_texts = self._decode_prompt_batch(
            processor,
            sequences,
            skip_special_tokens=True,
            pad_token_id=pad_token_id,
            pop_pad_tokens=True,
        )
        completion_texts = self._decode_prompt_batch(
            processor,
            completion_ids,
            skip_special_tokens=True,
            pad_token_id=pad_token_id,
            pop_pad_tokens=True,
        )
        raw_completion_texts = self._decode_prompt_batch(
            processor,
            completion_ids,
            skip_special_tokens=False,
            pad_token_id=pad_token_id,
            pop_pad_tokens=True,
        )

        raw_results = GenerationResults(
            generation_results=generated_texts,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            sequences=sequences,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            decoded_prompts=decoded_prompt_texts,
            completion_prompts=completion_prompts or None,
            text=completion_texts,
            reasoning=[None] * len(completion_texts),
            tool_calls=[None] * len(completion_texts),
            raw_text=raw_completion_texts,
        )
        bucket_fn = getattr(self, "bucket_rollout_results", None)
        results = (
            bucket_fn(raw_results, sync_multihost=True)
            if callable(bucket_fn)
            else BaseTrainer.bucket_rollout_results(self, raw_results, sync_multihost=True)
        )
        results = self.maybe_release_generation_runtime(
            results,
            state=state,
            release_runtime_after_generation=release_runtime_after_generation,
            clear_esurge_compiled_cache_after_generation=clear_esurge_compiled_cache_after_generation,
        )
        return results

    def _get_processing_class(self):
        """Resolve the tokenizer or processor associated with the trainer.

        Checks ``self.processing_class``, ``self.tokenizer``, and the model
        state in order, returning the first non-None result.

        Returns:
            The tokenizer/processor instance, or None if none is available.
        """
        proc = getattr(self, "processing_class", None)
        if proc is not None:
            return proc
        proc = getattr(self, "tokenizer", None)
        if proc is not None:
            return proc
        state = getattr(self, "model_state", None)
        if state is not None:
            model = state.model
            candidate = getattr(model, "processing_class", None)
            if candidate is not None:
                return candidate
            candidate = getattr(model, "tokenizer", None)
            if candidate is not None:
                return candidate
        return None

    def _batch_decode_tokens(self, token_ids: tp.Any) -> list[str] | None:
        """Decode a batch of token ID arrays into human-readable strings.

        Args:
            token_ids: Array-like of token IDs with shape ``(batch, seq)`` or
                ``(seq,)``.

        Returns:
            List of decoded strings, or None if no processor is available or
            decoding fails.
        """
        processor = self._get_processing_class()
        if processor is None or not hasattr(processor, "batch_decode"):
            return None
        array = np.asarray(token_ids)
        if array.ndim == 1:
            array = array[None, :]
        try:
            return processor.batch_decode(array, skip_special_tokens=True)
        except Exception as exc:  # pragma: no cover - best effort decoding
            log_debug_maybe(f"Failed to decode generation tokens: {exc}")
            return None

    def _collect_generation_prompts(self) -> list[tp.Any]:
        """Collect prompts for preview generation during training.

        Gathers prompts from ``arguments.generation_prompts`` first, then
        supplements with randomly sampled training dataset entries if more
        prompts are needed.

        Returns:
            List of prompt objects (strings, dicts, or chat message lists).
        """
        args = self.arguments
        if args is None:
            return []
        configured_prompts = list(args.generation_prompts)
        target = args.generation_num_prompts
        prompts = configured_prompts[: target or len(configured_prompts)]
        remaining = max((target or 0) - len(prompts), 0)
        if remaining > 0 and args.generation_use_train_prompts:
            prompts.extend(self._sample_prompts_from_dataset(remaining))
        return prompts

    def _sample_prompts_from_dataset(self, expected: int) -> list[tp.Any]:
        """Randomly sample prompt entries from the training dataset.

        Args:
            expected: Maximum number of samples to draw.

        Returns:
            List of raw dataset samples (up to ``expected`` items). Returns
            an empty list if the dataset is unavailable or empty.
        """
        dataset = getattr(self, "dataset_train", None)
        if dataset is None or expected <= 0:
            return []
        if isinstance(dataset, ShardedDataSource):
            return self._sample_prompts_from_sharded_source(dataset, expected)
        try:
            dataset_len = len(dataset)
        except Exception as exc:  # pragma: no cover - some datasets are not sized
            log_debug_maybe(f"Cannot sample prompts from training dataset: {exc}")
            return []
        if dataset_len == 0:
            return []
        count = min(expected, dataset_len)
        indices = self._generation_rng.choice(dataset_len, size=count, replace=False)
        prompts: list[tp.Any] = []
        for idx in np.atleast_1d(indices):
            try:
                sample = dataset[int(idx)]
            except Exception as exc:  # pragma: no cover - ignore invalid rows
                log_debug_maybe(f"Failed to sample dataset prompt at index {idx}: {exc}")
                continue
            prompts.append(sample)
        return prompts

    def _sample_random_example_from_shard(
        self,
        source: ShardedDataSource[tp.Any],
        shard_name: str,
        *,
        row_index: int | None = None,
        shard_rows: int | None = None,
    ) -> tp.Any | None:
        """Sample a single example from one shard.

        Prefers direct row seeks when a row index or row count is available.
        Falls back to reservoir sampling over ``open_shard`` when shard sizes
        are unknown.
        """
        max_preview_reservoir_scan = 1024
        try:
            if row_index is not None:
                sample = next(source.open_shard_at_row(shard_name, int(row_index)), None)
                return sample
            if shard_rows is not None and shard_rows > 0:
                random_row = int(self._generation_rng.integers(shard_rows))
                sample = next(source.open_shard_at_row(shard_name, random_row), None)
                return sample
            sampled = None
            seen = 0
            for seen, example in enumerate(source.open_shard(shard_name), start=1):
                if int(self._generation_rng.integers(seen)) == 0:
                    sampled = example
                if seen >= max_preview_reservoir_scan:
                    break
            return sampled
        except Exception as exc:  # pragma: no cover - best effort sampling for previews
            log_debug_maybe(f"Failed to sample preview prompt from shard '{shard_name}': {exc}")
            return None

    def _sample_prompts_from_sharded_source(
        self,
        source: ShardedDataSource[tp.Any],
        expected: int,
    ) -> list[tp.Any]:
        """Randomly sample raw examples from a :class:`ShardedDataSource`.

        When shard row counts are available, samples globally across the full
        source and uses ``open_shard_at_row`` for efficient random access.
        Otherwise falls back to per-shard sampling with reservoir selection.
        """
        shard_names = list(source.shard_names)
        if not shard_names or expected <= 0:
            return []

        shard_rows: list[int | None] = []
        all_shard_sizes_known = True
        for shard_name in shard_names:
            row_count: int | None = None
            try:
                info = source.get_shard_info(shard_name)
            except Exception as exc:  # pragma: no cover - metadata fetch can fail on remote sources
                log_debug_maybe(f"Failed to fetch shard info for '{shard_name}': {exc}")
                info = None
            if info is not None and info.num_rows is not None:
                row_count = max(int(info.num_rows), 0)
            else:
                all_shard_sizes_known = False
            shard_rows.append(row_count)

        prompts: list[tp.Any] = []
        if all_shard_sizes_known:
            total_rows = int(sum(row_count for row_count in shard_rows if row_count is not None))
            if total_rows <= 0:
                return []
            count = min(expected, total_rows)
            global_indices = np.asarray(self._generation_rng.choice(total_rows, size=count, replace=False))
            cumulative_rows = np.cumsum(np.asarray([int(row_count or 0) for row_count in shard_rows], dtype=np.int64))
            previous_cumulative_rows = np.concatenate((np.asarray([0], dtype=np.int64), cumulative_rows[:-1]))

            for global_idx in np.atleast_1d(global_indices):
                shard_idx = int(np.searchsorted(cumulative_rows, int(global_idx), side="right"))
                local_row = int(int(global_idx) - int(previous_cumulative_rows[shard_idx]))
                sampled = self._sample_random_example_from_shard(
                    source,
                    shard_names[shard_idx],
                    row_index=local_row,
                    shard_rows=shard_rows[shard_idx],
                )
                if sampled is not None:
                    prompts.append(sampled)
            return prompts

        nonempty_weights = np.asarray(
            [float(row_count) if row_count is not None and row_count > 0 else 0.0 for row_count in shard_rows],
            dtype=np.float64,
        )
        sampling_probs: np.ndarray | None = None
        if nonempty_weights.sum() > 0:
            sampling_probs = nonempty_weights / nonempty_weights.sum()

        attempts = 0
        max_attempts = max(expected * 4, len(shard_names))
        while len(prompts) < expected and attempts < max_attempts:
            attempts += 1
            if sampling_probs is None:
                shard_idx = int(self._generation_rng.integers(len(shard_names)))
            else:
                shard_idx = int(self._generation_rng.choice(len(shard_names), p=sampling_probs))
            sampled = self._sample_random_example_from_shard(
                source,
                shard_names[shard_idx],
                shard_rows=shard_rows[shard_idx],
            )
            if sampled is not None:
                prompts.append(sampled)

        return prompts

    def _prepare_generation_input(
        self,
        prompt: tp.Any,
        *,
        tools: tp.Any | None = None,
    ) -> dict[str, tp.Any] | None:
        """Tokenize and pad a single prompt into model-ready input arrays.

        Handles raw strings, chat-format message lists, and dict samples that
        may already contain ``input_ids``. Uses left-padding and left-truncation
        so the generation continuation is always at the right edge.

        Args:
            prompt: A string, list of chat messages, or dict with ``input_ids``
                or a text field.

        Returns:
            Dict with ``input_ids``, ``attention_mask`` (numpy arrays), and an
            optional ``prompt_text`` string, or None if the prompt could not be
            processed.
        """
        processor = self._get_processing_class()
        prompt_text: str | None = None
        prompt_max_length = getattr(self.arguments, "max_prompt_length", None)
        if prompt_max_length is None:
            prompt_max_length = self.arguments.max_length

        encode_kwargs = dict(
            truncation=True,
            truncation_side="left",
            tokenize=True,
            padding="max_length",
            max_length=prompt_max_length,
            return_attention_mask=True,
            return_tensors="np",
            return_dict=True,
            padding_side="left",
            add_generation_prompt=True,
        )

        def _apply_chat_template(messages: list[dict[str, tp.Any]], **kwargs) -> tp.Any:
            """Apply the processor's chat template, gracefully handling tool-unaware processors.

            When ``tools`` is set the call is first attempted with the
            ``tools=`` kwarg and, if the processor signature does not accept
            it, falls back to a tools-less call.

            Args:
                messages: The chat-format message list.
                **kwargs: Additional kwargs forwarded to
                    ``processor.apply_chat_template``.

            Returns:
                The processor's chat-template output (typically token ids
                plus an attention mask, or a string when ``tokenize=False``).
            """
            if tools is not None:
                try:
                    return processor.apply_chat_template(messages, tools=tools, **kwargs)
                except TypeError as exc:
                    if "tools" not in str(exc):
                        raise
            return processor.apply_chat_template(messages, **kwargs)

        if isinstance(prompt, dict):
            sample_tools = tools if tools is not None else prompt.get("tools")
            if "input_ids" in prompt:
                input_ids = prompt["input_ids"]
                attention = prompt.get("attention_mask")
                prompt_text = prompt.get("prompt") or prompt.get("text")
            else:
                field = getattr(self.arguments, "generation_dataset_prompt_field", None)
                if field and field in prompt:
                    return self._prepare_generation_input(prompt[field], tools=sample_tools)
                for key in ("prompt", "text"):
                    if key in prompt:
                        return self._prepare_generation_input(prompt[key], tools=sample_tools)
                log_debug_maybe("Dataset sample missing `input_ids`/`prompt` keys for preview generation; skipping")
                return None
        elif isinstance(prompt, list):
            if processor is None or not hasattr(processor, "apply_chat_template"):
                logger.warning("No tokenizer/processor available; cannot tokenize chat prompt.")
                return None
            if prompt and not isinstance(prompt[0], dict):
                log_debug_maybe(f"Unsupported prompt list format for preview generation: {type(prompt[0])}")
                return None

            prev_padding_side = getattr(processor, "padding_side", None)
            inner_tok = getattr(processor, "tokenizer", None)
            prev_tok_padding_side = getattr(inner_tok, "padding_side", None) if inner_tok is not None else None
            try:
                processor.padding_side = "left"
                if inner_tok is not None and hasattr(inner_tok, "padding_side"):
                    inner_tok.padding_side = "left"
                encoded = _apply_chat_template(prompt, **encode_kwargs)
                try:
                    prompt_text = _apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
                except Exception:  # pragma: no cover - best effort prompt display
                    prompt_text = str(prompt)
            except Exception as exc:  # pragma: no cover - tokenizer issues
                log_debug_maybe(f"Failed to tokenize generation chat prompt: {exc}")
                return None
            finally:
                if prev_padding_side is not None:
                    processor.padding_side = prev_padding_side
                if inner_tok is not None and prev_tok_padding_side is not None:
                    inner_tok.padding_side = prev_tok_padding_side
            input_ids = encoded["input_ids"]
            attention = encoded.get("attention_mask")
        elif isinstance(prompt, str):
            if processor is None:
                logger.warning("No tokenizer/processor available; cannot tokenize prompt text.")
                return None
            prompt_text = prompt

            prev_padding_side = getattr(processor, "padding_side", None)
            inner_tok = getattr(processor, "tokenizer", None)
            prev_tok_padding_side = getattr(inner_tok, "padding_side", None) if inner_tok is not None else None
            try:
                processor.padding_side = "left"
                if inner_tok is not None and hasattr(inner_tok, "padding_side"):
                    inner_tok.padding_side = "left"
                messages = [{"role": "user", "content": prompt}]
                encoded = _apply_chat_template(messages, **encode_kwargs)
                if tools is not None:
                    try:
                        prompt_text = _apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    except Exception:  # pragma: no cover - best effort prompt display
                        prompt_text = prompt
            except Exception as exc:  # pragma: no cover - tokenizer issues
                log_debug_maybe(f"Failed to tokenize generation prompt: {exc}")
                return None
            finally:
                if prev_padding_side is not None:
                    processor.padding_side = prev_padding_side
                if inner_tok is not None and prev_tok_padding_side is not None:
                    inner_tok.padding_side = prev_tok_padding_side
            input_ids = encoded["input_ids"]
            attention = encoded.get("attention_mask")
        else:
            log_debug_maybe(f"Unsupported prompt type for preview generation: {type(prompt)}")
            return None

        input_array = np.asarray(input_ids)
        input_array = input_array.astype(np.int32, copy=False)
        if input_array.ndim == 1:
            input_array = input_array[None, :]
        input_ids = jnp.asarray(input_array, dtype=jnp.int32)

        if attention is None:
            attention_array = np.ones_like(input_array, dtype=np.int32)
        else:
            attention_array = np.asarray(attention)
            if attention_array.ndim == 1:
                attention_array = attention_array[None, :]
            attention_array = attention_array.astype(np.int32, copy=False)
        attention_mask = jnp.asarray(attention_array, dtype=jnp.int32)

        if prompt_text is None:
            decoded = self._batch_decode_tokens(input_ids)
            if decoded:
                prompt_text = decoded[0]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "prompt_text": prompt_text,
        }

    def maybe_generate(
        self,
        state: EasyDeLState,
        step: int,
        metrics: MetricsType | None = None,
    ) -> None:
        """Optionally run preview generation to monitor training progress.

        Uses `rollout`, which generates through eSurge. Encoder-decoder models, which eSurge does not
        serve, are skipped with a one-time warning.
        """

        args = self.arguments
        if args is None:
            return

        interval = args.generation_interval

        if interval is None:
            return

        if interval <= 0 or step % interval != 0:
            return

        if getattr(getattr(getattr(state, "model", None), "config", None), "is_encoder_decoder", False):
            logger.warning_once("Skipping preview generation: eSurge does not serve encoder-decoder models.")
            return

        prompts = self._collect_generation_prompts()
        if not prompts:
            return

        results: list[dict[str, tp.Any]] = []
        no_reasoning_message = "No reasoning content ..."
        no_tools_message = "No tools were called ..."

        def _preview_reasoning_entries(
            values: str | collections.abc.Sequence[tp.Any] | None,
            *,
            target_len: int,
        ) -> list[str]:
            """Format optional reasoning text for the generation preview.

            Args:
                values: Per-completion reasoning text (string, sequence, or
                    ``None``).
                target_len: Desired output length, padded with the
                    placeholder ``no_reasoning_message`` when missing.

            Returns:
                A list of length ``target_len`` containing reasoning text or
                a friendly placeholder for empty/missing entries.
            """
            normalized = self._coerce_optional_generation_texts(values, target_len=target_len)
            return [value if value not in (None, "") else no_reasoning_message for value in normalized]

        def _preview_tool_call_entries(
            values: collections.abc.Sequence[tp.Any] | tp.Any | None,
            *,
            target_len: int,
        ) -> list[str]:
            """Pretty-format optional tool-call payloads for the generation preview.

            Args:
                values: Per-completion tool-call metadata of any shape.
                target_len: Desired output length, padded with the
                    placeholder ``no_tools_message`` when missing.

            Returns:
                A list of length ``target_len`` containing pretty-printed
                tool-call payloads or a friendly placeholder.
            """
            normalized = self._coerce_generation_metadata_list(values, target_len=target_len)
            entries: list[str] = []
            for value in normalized:
                if value in (None, "", []):
                    entries.append(no_tools_message)
                else:
                    entries.append(pprint.pformat(value, compact=True))
            return entries

        def _finalize_preview_results(records: list[dict[str, tp.Any]]) -> None:
            """Log and store completed preview generation results.

            Saves records to ``self.latest_generation_samples``, optionally
            logs them to Weights & Biases and/or Eyvan, and prints completions
            when ``generation_preview_print`` is enabled.

            Args:
                records: List of dicts, each containing ``prompt``,
                    ``completions``, and ``step`` keys.
            """
            if not records:
                return
            self.latest_generation_samples = records

            log_preview_results = getattr(self, "_log_preview_results", None)
            if callable(log_preview_results):
                log_preview_results(
                    step=step,
                    records=records,
                    no_reasoning_message=no_reasoning_message,
                    no_tools_message=no_tools_message,
                )
            if args.generation_preview_print:
                for record in records:
                    prompt_repr = record["prompt"] if record["prompt"] is not None else "<prompt tokens>"
                    logger.info(f"[preview step {step}] prompt: {prompt_repr}")
                    reasoning = record.get("reasoning", [])
                    tool_calls = record.get("tool_calls", [])
                    for idx, completion in enumerate(record["completions"]):
                        reasoning_entry = reasoning[idx] if idx < len(reasoning) else no_reasoning_message
                        tool_calls_entry = tool_calls[idx] if idx < len(tool_calls) else no_tools_message
                        logger.info(f"  completion[{idx}]: {completion}")
                        logger.info(f"  reasoning[{idx}]: {reasoning_entry}")
                        logger.info(f"  tool_calls[{idx}]: {tool_calls_entry}")

        prepared_prompts: list[dict[str, tp.Any]] = []
        _preview_sampling_keys = (
            "max_new_tokens",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "stop",
        )
        for _prompt_idx, prompt in enumerate(prompts):
            try:
                prepared = self._prepare_generation_input(prompt)
            except Exception as exc:  # pragma: no cover - preview should not break training
                log_debug_maybe(f"Preview generation failed while preparing prompt: {exc}")
                continue
            if prepared is not None:
                if isinstance(prompt, collections.abc.Mapping):
                    if "sampling_params" in prompt and prompt["sampling_params"] is not None:
                        prepared["sampling_override"] = prompt["sampling_params"]
                    else:
                        override_map: dict[str, tp.Any] = {}
                        raw_gen_kw = prompt.get("generation_kwargs")
                        if isinstance(raw_gen_kw, collections.abc.Mapping):
                            override_map.update(raw_gen_kw)
                        for key in _preview_sampling_keys:
                            if key in prompt and prompt[key] is not None:
                                override_map[key] = prompt[key]
                        if override_map:
                            prepared["sampling_override"] = override_map
                prepared_prompts.append(prepared)

        if not prepared_prompts:
            return

        pad_token_id = self._pad_token_id
        prompt_row_counts: list[int] = []
        prompt_row_offsets: list[int] = []
        input_rows: list[np.ndarray] = []
        mask_rows: list[np.ndarray] = []
        max_prompt_len = 0
        running_offset = 0
        valid_prepared_prompts: list[dict[str, tp.Any]] = []

        for prepared in prepared_prompts:
            try:
                input_np = np.asarray(prepared["input_ids"], dtype=np.int32)
                mask_np = np.asarray(prepared["attention_mask"], dtype=np.int32)

                if input_np.ndim == 1:
                    input_np = input_np[None, :]
                if mask_np.ndim == 1:
                    mask_np = mask_np[None, :]

                if input_np.shape != mask_np.shape:
                    raise ValueError(
                        f"Prompt input_ids/attention_mask shape mismatch: {input_np.shape} vs {mask_np.shape}"
                    )
            except Exception as exc:  # pragma: no cover - preview should not break training
                log_debug_maybe(f"Skipping malformed preview prompt while batching: {exc}")
                continue

            rows = int(input_np.shape[0])
            prompt_row_counts.append(rows)
            prompt_row_offsets.append(running_offset)
            running_offset += rows
            max_prompt_len = max(max_prompt_len, int(input_np.shape[1]))
            input_rows.append(input_np)
            mask_rows.append(mask_np)
            valid_prepared_prompts.append(prepared)

        if not valid_prepared_prompts:
            return
        prepared_prompts = valid_prepared_prompts

        try:
            batched_input_rows: list[np.ndarray] = []
            batched_mask_rows: list[np.ndarray] = []
            for input_np, mask_np in zip(input_rows, mask_rows, strict=False):
                prompt_len = int(input_np.shape[1])
                pad_len = max_prompt_len - prompt_len
                if pad_len > 0:
                    input_np = np.pad(
                        input_np,
                        ((0, 0), (pad_len, 0)),
                        mode="constant",
                        constant_values=pad_token_id,
                    )
                    mask_np = np.pad(mask_np, ((0, 0), (pad_len, 0)), mode="constant", constant_values=0)
                batched_input_rows.append(input_np)
                batched_mask_rows.append(mask_np)

            batched_input_ids = jnp.asarray(np.concatenate(batched_input_rows, axis=0), dtype=jnp.int32)
            batched_attention_mask = jnp.asarray(np.concatenate(batched_mask_rows, axis=0), dtype=jnp.int32)
        except Exception as exc:  # pragma: no cover - preview should not break training
            log_debug_maybe(f"Preview generation failed while batching prompts: {exc}")
            return

        per_prompt_sampling: list[tp.Any] | None = None
        if any("sampling_override" in prepared for prepared in prepared_prompts):
            per_prompt_sampling = []
            for prepared, rows in zip(prepared_prompts, prompt_row_counts, strict=True):
                per_prompt_sampling.extend([prepared.get("sampling_override")] * rows)

        rollout_extra_kwargs: dict[str, tp.Any] = {}
        if per_prompt_sampling is not None:
            rollout_extra_kwargs["per_prompt_sampling_params"] = per_prompt_sampling

        try:
            gen_results = self.rollout(
                input_ids=batched_input_ids,
                attention_mask=batched_attention_mask,
                state=state,
                apply_chat_template=False,  # Prompts are already formatted
                shard_inputs=args.generation_shard_inputs,
                all_gather=False,  # Keep on device for now
                **rollout_extra_kwargs,
            )
        except Exception as exc:  # pragma: no cover - preview should not break training
            log_debug_maybe(f"Preview generation failed: {exc}")
            for _prompt_idx, prepared in enumerate(prepared_prompts):
                try:
                    single_extra: dict[str, tp.Any] = {}
                    if "sampling_override" in prepared:
                        rows = int(np.asarray(prepared["input_ids"]).shape[0])
                        single_extra["per_prompt_sampling_params"] = [prepared["sampling_override"]] * rows
                    single_results = self.rollout(
                        input_ids=prepared["input_ids"],
                        attention_mask=prepared["attention_mask"],
                        state=state,
                        apply_chat_template=False,  # Prompts are already formatted
                        shard_inputs=args.generation_shard_inputs,
                        all_gather=False,  # Keep on device for now
                        **single_extra,
                    )
                except Exception as single_exc:  # pragma: no cover - preview should not break training
                    log_debug_maybe(f"Preview generation failed for one prompt: {single_exc}")
                    continue

                single_completions = self._coerce_generation_texts(
                    single_results.text,
                    fallback=single_results.generation_results,
                )
                single_reasoning = _preview_reasoning_entries(
                    single_results.reasoning,
                    target_len=len(single_completions),
                )
                single_tool_calls = _preview_tool_call_entries(
                    single_results.tool_calls,
                    target_len=len(single_completions),
                )

                prompt_text = prepared.get("prompt_text")
                if prompt_text is None:
                    decoded = self._batch_decode_tokens(jax.device_get(single_results.prompt_ids))
                    if decoded:
                        prompt_text = decoded[0]

                results.append(
                    {
                        "prompt": prompt_text,
                        "completions": single_completions,
                        "reasoning": single_reasoning,
                        "tool_calls": single_tool_calls,
                        "step": step,
                    }
                )

            _finalize_preview_results(results)
            return

        all_completions = self._coerce_generation_texts(gen_results.text, fallback=gen_results.generation_results)
        all_reasoning = _preview_reasoning_entries(
            gen_results.reasoning,
            target_len=len(all_completions),
        )
        all_tool_calls = _preview_tool_call_entries(
            gen_results.tool_calls,
            target_len=len(all_completions),
        )

        num_return_sequences = max(int(args.generation_num_return_sequences or 1), 1)
        expected_total = sum(count * num_return_sequences for count in prompt_row_counts)
        if len(all_completions) != expected_total:
            log_debug_maybe(
                f"Preview generation completion count mismatch: expected {expected_total}, got {len(all_completions)}"
            )

        needs_decoding = any(prepared.get("prompt_text") is None for prepared in prepared_prompts)
        decoded_prompts: list[str] | None = None
        if needs_decoding:
            decoded_prompts = self._batch_decode_tokens(jax.device_get(gen_results.prompt_ids))

        completion_cursor = 0
        for prepared, rows, row_offset in zip(prepared_prompts, prompt_row_counts, prompt_row_offsets, strict=False):
            prompt_text = prepared.get("prompt_text")
            if prompt_text is None and decoded_prompts is not None and row_offset < len(decoded_prompts):
                prompt_text = decoded_prompts[row_offset]

            completion_count = rows * num_return_sequences
            completions = all_completions[completion_cursor : completion_cursor + completion_count]
            reasoning = all_reasoning[completion_cursor : completion_cursor + completion_count]
            tool_calls = all_tool_calls[completion_cursor : completion_cursor + completion_count]
            completion_cursor += completion_count
            results.append(
                {
                    "prompt": prompt_text,
                    "completions": completions,
                    "reasoning": reasoning,
                    "tool_calls": tool_calls,
                    "step": step,
                }
            )

        _finalize_preview_results(results)

    def maybe_benchmark(
        self,
        state: EasyDeLState,
        step: int,
    ) -> None:
        """Optionally run configured lm-eval benchmark suites during training."""

        args = self.arguments
        if args is None:
            return

        interval = args.benchmark_interval
        if interval is None:
            return
        if interval <= 0 or step % interval != 0:
            return

        benchmark_cfgs = normalize_benchmark_configs(args.benchmarks)
        if not benchmark_cfgs:
            return

        processor = self._get_processing_class()
        if processor is None:
            logger.warning("Skipping benchmark hook: no tokenizer/processing_class is attached to the trainer.")
            return

        model_config = getattr(state.model, "config", None)
        max_length = getattr(model_config, "granted_freq_max_position_embedding", None)
        if max_length is None:
            max_length = getattr(model_config, "max_position_embeddings", None)
        if max_length is None:
            max_length = args.max_length or 8192

        esurge_engine = None
        benchmark_results: dict[str, dict[str, tp.Any]] = {}
        flat_metrics: dict[str, float] = {}

        try:
            esurge_engine = self.get_rollout_esurge(state=state, processor=processor)
            fallback_batch_size = args.esurge_max_num_seqs or args.eval_batch_size or args.total_batch_size
            for benchmark in benchmark_cfgs:
                logger.info(f"[benchmark step {step}] running {benchmark.name}: {benchmark.tasks}")
                result = run_lm_eval_with_esurge(
                    surge=esurge_engine,
                    processor=processor,
                    tasks=benchmark.tasks,
                    max_length=int(max_length),
                    fallback_batch_size=fallback_batch_size,
                    eval_config=benchmark.eval_kwargs,
                    stop_engine=False,
                    summary_logger=logger,
                )
                benchmark_results[benchmark.name] = result
                flat_metrics.update(flatten_benchmark_metrics(benchmark.name, result))
        finally:
            try:
                state.model.pause_esurge(release_model_state=True, clear_compiled_cache=False)
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                log_debug_maybe(f"Failed to release benchmark runtime: {exc}")

        if not benchmark_results:
            return

        self.latest_benchmark_results = benchmark_results
        self._log_benchmark_results_to_wandb(step=step, benchmark_results=benchmark_results)
        if flat_metrics:
            self.arguments.log_metrics(metrics=flat_metrics, step=step)

    _WANDB_TABLE_MAX_ROWS: tp.ClassVar[int] = 1024
    _WANDB_TABLE_MAX_INCREMENTS: tp.ClassVar[int] = 50

    @property
    def tracker(self) -> EyvanTracker:
        """Return the per-trainer :class:`EyvanTracker` bound to ``self.arguments``."""
        args = getattr(self, "arguments", None)
        cached = self.__dict__.get("_eyvan_tracker")
        if isinstance(cached, EyvanTracker) and cached.arguments is args:
            return cached
        tracker = EyvanTracker(args)
        self.__dict__["_eyvan_tracker"] = tracker
        return tracker

    @property
    def _eyvan_tokens_seen(self) -> float:
        return self.tracker.tokens_seen

    @_eyvan_tokens_seen.setter
    def _eyvan_tokens_seen(self, value: float) -> None:
        self.tracker.tokens_seen = float(value)

    @property
    def _eyvan_total_turns(self) -> int:
        return self.tracker.total_turns

    @_eyvan_total_turns.setter
    def _eyvan_total_turns(self, value: int) -> None:
        self.tracker.total_turns = int(value)

    @property
    def _eyvan_total_action_tokens(self) -> int:
        return self.tracker.total_action_tokens

    @_eyvan_total_action_tokens.setter
    def _eyvan_total_action_tokens(self, value: int) -> None:
        self.tracker.total_action_tokens = int(value)

    def _bind_eyvan_context(self) -> None:
        """Attach lightweight trainer/model/environment metadata to ``self.tracker`` for Eyvan auto-config.

        Pure host metadata only: never creates files, spawns threads, or rebuilds
        ``EasyDeLState.model`` from ``GraphDef`` when ``self._model`` or
        ``self.config`` is already available.
        """
        args = getattr(self, "arguments", None)
        if args is None:
            return
        model = getattr(self, "_model", None)
        if model is None:
            cfg = getattr(self, "config", None)
            if cfg is not None:
                model = types.SimpleNamespace(config=cfg)
            else:
                model_state = getattr(self, "model_state", None)
                if model_state is not None:
                    model = getattr(model_state, "model", None)
        env_name = getattr(self, "_eyvan_env_name", None)
        try:
            self.tracker.bind_context(trainer=self, model=model, env_name=env_name)
        except Exception:
            pass

    @property
    def eyvan_run(self):
        """Return the active Eyvan tracking run, reflecting lazy initialization on ``self.tracker``."""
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
        """Return an already-initialized live Eyvan run without triggering lazy startup."""
        run = self.eyvan_run
        if run is not None and not getattr(run, "finished", False):
            return run
        return None

    def _ensure_eyvan_run(self):
        """Lazily initialize and return the active Eyvan tracking run when tracking is enabled."""
        args = getattr(self, "arguments", None)
        if args is None or not getattr(args, "can_log_metrics", False):
            return None
        existing = self._has_active_eyvan_run()
        if existing is not None:
            return existing
        if getattr(args, "eyvan_tracking_enabled", False):
            self._bind_eyvan_context()
            get_run = getattr(args, "get_eyvan_track", None)
            run = get_run() if callable(get_run) else self.tracker.ensure_run()
            if run is not None and not getattr(run, "finished", False):
                self.eyvan_run = run
                return run
        return None

    def _get_active_eyvan_run(self):
        """Return the active Eyvan tracking run for this trainer, initializing lazily when enabled."""
        return self._ensure_eyvan_run()

    def track_summary(self, payload: tp.Mapping[str, tp.Any]) -> None:
        """Record sanitized summary key/value pairs onto the active Eyvan run without raising."""
        self.tracker.log_summary(payload)

    def track_checkpoint(
        self,
        checkpoint_path: str,
        step: int,
        *,
        is_temporary: bool = False,
    ) -> None:
        """Record checkpoint save metadata onto the active Eyvan run summary."""
        self.tracker.log_checkpoint(checkpoint_path, step, is_temporary=is_temporary)

    def track_table(
        self,
        key: str,
        columns: tp.Sequence[str],
        rows: tp.Sequence[tp.Sequence[tp.Any]],
        *,
        step: int,
    ) -> bool:
        """Record a bounded table snapshot on the active Eyvan run without raising."""
        if not rows or not columns:
            return False
        self._bind_eyvan_context()
        return self.tracker.log_table(
            key,
            columns,
            rows,
            step=step,
            stringify=self._wandb_stringify_generation_value,
        )

    def track_histogram(
        self,
        key: str,
        values: tp.Any,
        *,
        step: int | None = None,
        bins: int = 64,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> bool:
        """Record a numeric distribution histogram on the active Eyvan run."""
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
        """Record multiple numeric distribution histograms on the active Eyvan run."""
        self._bind_eyvan_context()
        return self.tracker.log_distributions(distributions, step=step, bins=bins, axes=axes)

    def track_episode(
        self,
        ret: tp.Any,
        length: int | None = None,
        *,
        success: bool | None = None,
        kind: str = "train",
        actor: str | int | None = None,
        env: str | None = None,
        seed: int | None = None,
        policy_version: int | None = None,
        learner_version: int | None = None,
        checkpoint: str | None = None,
        step: int | None = None,
        axes: tp.Mapping[str, tp.Any] | None = None,
        extra: tp.Mapping[str, tp.Any] | None = None,
    ) -> bool:
        """Record one completed RL episode on the active Eyvan run."""
        self._bind_eyvan_context()
        return self.tracker.log_episode(
            ret,
            length,
            success=success,
            kind=kind,
            actor=actor,
            env=env,
            seed=seed,
            policy_version=policy_version,
            learner_version=learner_version,
            checkpoint=checkpoint,
            step=step,
            axes=axes,
            extra=extra,
        )

    def track_episodes(
        self,
        episodes: tp.Sequence[TrackedEpisode | tp.Mapping[str, tp.Any]],
        *,
        kind: str = "train",
        env: str | None = None,
        policy_version: int | None = None,
        learner_version: int | None = None,
        step: int | None = None,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> int:
        """Record a batch of RL episodes on the active Eyvan run."""
        self._bind_eyvan_context()
        return self.tracker.log_episodes(
            episodes,
            kind=kind,
            env=env,
            policy_version=policy_version,
            learner_version=learner_version,
            step=step,
            axes=axes,
        )

    def track_provider_episodes(
        self,
        *,
        host_versions: np.ndarray,
        host_rewards: np.ndarray,
        host_action_mask: np.ndarray,
        host_scores: np.ndarray | None = None,
        host_traj_ids: np.ndarray | None = None,
        learner_version: int | None = None,
        is_train: bool = True,
        env: str | None = None,
    ) -> int:
        """Record per-row async rollout-provider episodes with policy/learner lag."""
        self._bind_eyvan_context()
        return self.tracker.log_provider_episodes(
            host_versions=host_versions,
            host_rewards=host_rewards,
            host_action_mask=host_action_mask,
            host_scores=host_scores,
            host_traj_ids=host_traj_ids,
            learner_version=learner_version,
            is_train=is_train,
            env=env,
        )

    def track_rollout(
        self,
        steps: tp.Any = None,
        *,
        tracks: tp.Mapping[str, tp.Any] | None = None,
        actions: tp.Any = None,
        action_names: tp.Any = None,
        every: int = 1,
        episode_id: str | int | None = None,
        actor: str | int | None = None,
        env: str | None = None,
        kind: str = "train",
        policy_version: int | None = None,
        step: int | None = None,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> bool:
        """Record one sampled RL trajectory on the active Eyvan run."""
        self._bind_eyvan_context()
        return self.tracker.log_rollout(
            steps,
            tracks=tracks,
            actions=actions,
            action_names=action_names,
            every=every,
            episode_id=episode_id,
            actor=actor,
            env=env,
            kind=kind,
            policy_version=policy_version,
            step=step,
            axes=axes,
        )

    def track_completions(
        self,
        prompt: str,
        responses: tp.Sequence[str],
        *,
        rewards: tp.Any = None,
        advantages: tp.Any = None,
        group: str | int | None = None,
        answer: str | None = None,
        tokens: tp.Any = None,
        kl: tp.Any = None,
        truncated: tp.Any = None,
        policy_version: int | None = None,
        step: int | None = None,
    ) -> bool:
        """Record one LLM-RL completion group on the active Eyvan run."""
        self._bind_eyvan_context()
        return self.tracker.log_completions(
            prompt,
            responses,
            rewards=rewards,
            advantages=advantages,
            group=group,
            answer=answer,
            tokens=tokens,
            kl=kl,
            truncated=truncated,
            policy_version=policy_version,
            step=step,
        )

    def track_rl_batch(self, **kwargs: tp.Any) -> None:
        """Emit single-turn RL completion groups and distributions via :meth:`EyvanTracker.log_rl_batch`."""
        self._bind_eyvan_context()
        kwargs.setdefault("stringify", self._wandb_stringify_generation_value)
        self.tracker.log_rl_batch(**kwargs)

    def track_agentic_episodes(
        self,
        episodes: tp.Sequence[TrackedEpisode],
        **kwargs: tp.Any,
    ) -> None:
        """Emit multi-turn / agentic episodes, rollouts, grouped completions, and distributions."""
        args = getattr(self, "arguments", None)
        if args is not None and hasattr(args, "__dict__") and "_eyvan_runtime_context" not in args.__dict__:
            self._bind_eyvan_context()
        self.tracker.log_agentic_episodes(episodes, **kwargs)

    def _record_eyvan_summary_payload(self, payload: tp.Mapping[str, tp.Any]) -> None:
        """Write sanitized summary key/value pairs to an already-active Eyvan run without raising."""
        self.track_summary(payload)

    def _record_eyvan_checkpoint(
        self,
        checkpoint_path: str,
        step: int,
        *,
        is_temporary: bool = False,
    ) -> None:
        """Record checkpoint save metadata onto the active Eyvan run summary."""
        self.track_checkpoint(checkpoint_path, step, is_temporary=is_temporary)

    def _record_eyvan_eval_summary(self, eval_metrics: tp.Mapping[str, tp.Any]) -> None:
        """Cache and forward finite scalar evaluation summary metrics to the active Eyvan run."""
        self.tracker.log_eval_summary(eval_metrics)

    def _record_eyvan_final_summary(
        self,
        *,
        output: tp.Any = None,
        final_eval_metrics: tp.Mapping[str, tp.Any] | None = None,
        run_exception: BaseException | None = None,
    ) -> None:
        """Record terminal step, checkpoint, throughput, and eval summary metadata before closing."""
        self.tracker.log_final_summary(
            output=output,
            final_eval_metrics=final_eval_metrics,
            run_exception=run_exception,
        )

    def _log_table_to_eyvan(
        self,
        key: str,
        columns: list[str],
        rows: list[list[tp.Any] | tuple[tp.Any, ...]],
        *,
        step: int,
    ) -> None:
        """Record a bounded table snapshot on the active Eyvan run without raising."""
        self.track_table(key, columns, rows, step=step)

    def _log_preview_results(
        self,
        *,
        step: int,
        records: list[dict[str, tp.Any]],
        no_reasoning_message: str = "No reasoning content ...",
        no_tools_message: str = "No tools were called ...",
    ) -> None:
        """Log preview generation records to Weights & Biases and/or Eyvan tables."""
        args = getattr(self, "arguments", None)
        if args is None or not records or not getattr(args, "can_log_metrics", False):
            return
        log_wandb = (
            wandb is not None and getattr(args, "use_wandb", False) and getattr(args, "generation_log_to_wandb", True)
        )
        eyvan_run = self._get_active_eyvan_run()
        if not log_wandb and eyvan_run is None:
            return
        columns = ["step", "prompt", "completion_id", "completion", "reasoning", "tool_calls"]
        rows: list[tuple[tp.Any, ...]] = []
        for record in records:
            prompt_repr = record["prompt"] if record["prompt"] is not None else "<prompt tokens>"
            reasoning = record.get("reasoning", [])
            tool_calls = record.get("tool_calls", [])
            for idx, completion in enumerate(record["completions"]):
                reasoning_entry = reasoning[idx] if idx < len(reasoning) else no_reasoning_message
                tool_calls_entry = tool_calls[idx] if idx < len(tool_calls) else no_tools_message
                rows.append(
                    (
                        step,
                        prompt_repr,
                        idx,
                        completion,
                        reasoning_entry,
                        tool_calls_entry,
                    )
                )
        if not rows:
            return
        if log_wandb:
            table = self._get_or_rotate_wandb_table(
                "preview_log_table",
                columns=columns,
                incoming_rows=len(rows),
            )
            for row in rows:
                table.add_data(*row)
            wandb.log({"preview_generations": table}, step=step)
        if eyvan_run is not None:
            self._log_table_to_eyvan("preview_generations", columns, rows, step=step)

    def _get_or_rotate_wandb_table(
        self,
        attr_name: str,
        *,
        columns: list[str],
        incoming_rows: int = 0,
        max_rows: int | None = None,
        max_increments: int | None = None,
    ) -> tp.Any:
        """Return a bounded incremental W&B table, rotating before host RAM grows unboundedly.

        ``wandb.Table(log_mode="INCREMENTAL")`` keeps every appended row in
        ``table.data`` on the host and warns/truncates past 100 increments.
        Rotating to a fresh table whenever the row or increment budget is
        reached keeps host memory strictly bounded across long runs.
        """
        row_limit = self._WANDB_TABLE_MAX_ROWS if max_rows is None else max(int(max_rows), 1)
        inc_limit = self._WANDB_TABLE_MAX_INCREMENTS if max_increments is None else max(int(max_increments), 1)
        table = getattr(self, attr_name, None)
        inc_attr = f"_{attr_name}_increments"
        row_attr = f"_{attr_name}_rows"
        increments = int(getattr(self, inc_attr, 0))
        tracked_rows = int(getattr(self, row_attr, 0))
        existing_data = getattr(table, "data", None)
        current_rows = len(existing_data) if isinstance(existing_data, collections.abc.Sized) else tracked_rows
        if (
            table is None
            or increments >= inc_limit
            or (current_rows > 0 and current_rows + max(int(incoming_rows), 0) > row_limit)
        ):
            table = wandb.Table(columns=columns, log_mode="INCREMENTAL")
            setattr(self, attr_name, table)
            increments = 0
            current_rows = 0
        setattr(self, inc_attr, increments + 1)
        setattr(self, row_attr, current_rows + max(int(incoming_rows), 0))
        return table

    def _log_benchmark_results_to_wandb(
        self,
        *,
        step: int,
        benchmark_results: dict[str, dict[str, tp.Any]],
    ) -> None:
        """Log benchmark summaries to W&B and/or Eyvan as bounded tables."""

        args = self.arguments
        if args is None or not args.can_log_metrics:
            return
        log_wandb = wandb is not None and getattr(args, "use_wandb", False)
        eyvan_run = self._get_active_eyvan_run()
        if not log_wandb and eyvan_run is None:
            return

        pending_rows: list[tuple[int, str, str, str, float]] = []
        for benchmark_name, result in benchmark_results.items():
            result_metrics = result.get("results", {})
            if not isinstance(result_metrics, collections.abc.Mapping):
                continue
            for task_name, metrics in result_metrics.items():
                if not isinstance(metrics, collections.abc.Mapping):
                    continue
                for metric_name, value in metrics.items():
                    numeric_value: float | None = None
                    if isinstance(value, bool):
                        numeric_value = float(value)
                    elif isinstance(value, int | float):
                        numeric_value = float(value)
                    if numeric_value is None:
                        continue
                    pending_rows.append((step, benchmark_name, str(task_name), str(metric_name), numeric_value))

        if pending_rows:
            columns = ["step", "benchmark", "task", "metric", "value"]
            if log_wandb:
                table = self._get_or_rotate_wandb_table(
                    "benchmark_log_table",
                    columns=columns,
                    incoming_rows=len(pending_rows),
                )
                for row in pending_rows:
                    table.add_data(*row)
                wandb.log({"benchmark_results": table}, step=step)
            if eyvan_run is not None:
                self._log_table_to_eyvan("benchmark_results", columns, pending_rows, step=step)

    @staticmethod
    def _wandb_stringify_generation_value(value: tp.Any) -> str | None:
        """Convert prompt/completion metadata into a W&B-table-friendly string."""
        if value is None:
            return None
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except TypeError:
            return str(value)

    def _log_training_generations_to_wandb(
        self,
        *,
        state: EasyDeLState,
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
        """Log rollout generations used for training to W&B and/or Eyvan tables."""
        args = self.arguments
        if args is None or not getattr(args, "can_log_metrics", False):
            return
        log_wandb = (
            wandb is not None
            and getattr(args, "use_wandb", False)
            and getattr(args, "log_training_generations_to_wandb", True)
        )
        eyvan_run = self._get_active_eyvan_run()
        if not log_wandb and eyvan_run is None:
            return

        if hasattr(prompts, "shape"):
            prompt_ids = np.asarray(jax.device_get(prompts) if isinstance(prompts, jax.Array) else prompts)
            prompt_attention_mask = (
                None
                if prompt_mask is None
                else np.asarray(
                    jax.device_get(prompt_mask) if isinstance(prompt_mask, jax.Array) else prompt_mask,
                    dtype=np.int32,
                )
            )
            prompt_rows = self._decode_prompt_batch(
                self.processing_class,
                prompt_ids,
                skip_special_tokens=True,
                pad_token_id=self._pad_token_id,
                pop_pad_tokens=True,
                attention_mask=prompt_attention_mask,
            )
        elif isinstance(prompts, str):
            prompt_rows = [prompts]
        else:
            prompt_rows = [self._wandb_stringify_generation_value(prompt) or "<prompt>" for prompt in prompts]

        if completions is None:
            if completion_ids is None:
                return
            host_completion_ids = np.asarray(
                jax.device_get(completion_ids) if isinstance(completion_ids, jax.Array) else completion_ids
            )
            host_completion_mask = (
                None
                if completion_mask is None
                else np.asarray(
                    jax.device_get(completion_mask) if isinstance(completion_mask, jax.Array) else completion_mask,
                    dtype=np.int32,
                )
            )
            completion_rows = self._decode_prompt_batch(
                self.processing_class,
                host_completion_ids,
                skip_special_tokens=True,
                pad_token_id=self._pad_token_id,
                pop_pad_tokens=True,
                attention_mask=host_completion_mask,
            )
        elif isinstance(completions, str):
            completion_rows = [completions]
        else:
            completion_rows = [
                self._wandb_stringify_generation_value(completion) or "<completion>" for completion in completions
            ]
        if not completion_rows and completion_ids is not None:
            host_completion_ids = np.asarray(
                jax.device_get(completion_ids) if isinstance(completion_ids, jax.Array) else completion_ids
            )
            host_completion_mask = (
                None
                if completion_mask is None
                else np.asarray(
                    jax.device_get(completion_mask) if isinstance(completion_mask, jax.Array) else completion_mask,
                    dtype=np.int32,
                )
            )
            completion_rows = self._decode_prompt_batch(
                self.processing_class,
                host_completion_ids,
                skip_special_tokens=True,
                pad_token_id=self._pad_token_id,
                pop_pad_tokens=True,
                attention_mask=host_completion_mask,
            )

        if completion_lengths is None and completion_mask is not None:
            completion_lengths = jnp.sum(jnp.asarray(completion_mask), axis=-1)
        length_rows = (
            None
            if completion_lengths is None
            else np.asarray(
                jax.device_get(completion_lengths) if isinstance(completion_lengths, jax.Array) else completion_lengths
            ).reshape(-1)
        )

        raw_step = getattr(state, "step", 0)
        cur_step = int(jax.device_get(raw_step) if isinstance(raw_step, jax.Array) else raw_step)
        reasoning = list(reasoning or [])
        tool_calls = list(tool_calls or [])
        paired_rows = list(zip(prompt_rows, completion_rows, strict=False))
        columns = [
            "step",
            "source",
            "sample_idx",
            "prompt",
            "completion",
            "completion_length",
            "generation_time",
            "reasoning",
            "tool_calls",
        ]
        table_rows: list[tuple[tp.Any, ...]] = []
        for idx, (prompt, completion) in enumerate(paired_rows):
            reason = reasoning[idx] if idx < len(reasoning) else None
            tools = tool_calls[idx] if idx < len(tool_calls) else None
            completion_length = None if length_rows is None or idx >= len(length_rows) else float(length_rows[idx])
            table_rows.append(
                (
                    cur_step,
                    source,
                    idx,
                    prompt,
                    completion,
                    completion_length,
                    generation_time,
                    self._wandb_stringify_generation_value(reason),
                    self._wandb_stringify_generation_value(tools),
                )
            )
        if log_wandb:
            table = self._get_or_rotate_wandb_table(
                "training_generation_log_table",
                columns=columns,
                incoming_rows=len(table_rows),
            )
            for row in table_rows:
                table.add_data(*row)
            wandb.log({"training_generations": table}, step=cur_step)
        if eyvan_run is not None and table_rows:
            self._log_table_to_eyvan("training_generations", columns, table_rows, step=cur_step)

    def _all_gather(self, arr: jax.Array | np.ndarray) -> jax.Array:
        """Gather array from all devices to a single replicated array.

        Safely handles already-global sharded JAX arrays, host ``np.ndarray``
        inputs, and process-local ``SingleDeviceSharding`` arrays on both
        single-host and multi-host meshes.

        Args:
            arr: Array to gather across devices.

        Returns:
            Array replicated across all devices of ``self.model.mesh``.
        """
        target = replicated_named_sharding(self.model.mesh)
        if isinstance(arr, jax.Array):
            current = getattr(arr, "sharding", None)
            if isinstance(current, NamedSharding) and current.is_equivalent_to(target, arr.ndim):
                return arr
            current_devices = getattr(current, "device_set", None)
            target_devices = getattr(target, "device_set", None)
            if current_devices is not None and target_devices is not None and current_devices == target_devices:
                return jax.device_put(arr, target)
            if getattr(target, "is_fully_addressable", True):
                return jax.device_put(arr, target)
            host = np.asarray(jax.device_get(arr))
            return jax.make_array_from_callback(host.shape, target, lambda index: host[index])
        host = np.asarray(arr)
        if getattr(target, "is_fully_addressable", True):
            return jax.device_put(jnp.asarray(host), target)
        return jax.make_array_from_callback(host.shape, target, lambda index: host[index])

    def initialize_trainer_utils(self):
        """
        Initializes various utilities used by the trainer.

        This method orchestrates the initialization of all trainer components in the
        correct order. It sets up:
        1. Weights & Biases logging (if enabled)
        2. Training timer for performance monitoring
        3. Dataloaders for training and evaluation
        4. Model, optimizer, and learning rate scheduler
        5. Model state sharding across devices
        6. Compiled training and evaluation functions

        The initialization order is important as later steps depend on earlier ones.
        For example, the optimizer configuration depends on the number of training
        steps determined during dataloader configuration.
        """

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
        """Initialize Weights & Biases logging if enabled.

        Notes
        -----
        This method sets up the Weights & Biases runtime for experiment
        tracking and logging when use_wandb is True in arguments.
        """
        if getattr(self.arguments, "use_wandb", False):
            self.wandb_runtime = self.arguments.get_wandb_init()

    def _initialize_eyvan_track(self):
        """Explicitly initialize Eyvan experiment tracking (normally deferred until ``train()`` / first log)."""
        return self._ensure_eyvan_run()

    def _initialize_timer(self):
        """Initialize the timer for performance monitoring.

        Notes
        -----
        Sets up a timer instance for tracking training and evaluation
        performance metrics, with optional TensorBoard integration.
        """
        self.timer = Timers(use_wandb=False, tensorboard_writer=self.arguments.get_tensorboard())

    def _configure_dataloaders(self):
        """
        Configures the dataloaders for training and evaluation.

        This method sets up data loading pipelines using either Grain or TensorFlow
        datasets based on the configuration. It handles:
        - Dataset offloading to specified devices if enabled
        - Calculation of maximum training and evaluation steps
        - Proper batch size and epoch configuration

        The configured dataloaders are stored as instance attributes and the
        time taken for configuration is logged for performance monitoring.
        """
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
        """
        Configures the model, optimizer, scheduler, and configuration.

        This method retrieves the model, optimizer, scheduler, and configuration from
        the `configure_model` method and configures LoRA (if enabled). It also logs
        the time taken for this configuration.
        """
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

    def _configure_buckets(self):
        """Build per-bucket model variants (graphdefs) and dataloaders.

        Only runs when ``self._has_buckets``. For each bucket:

        1. Resolves the bucket's model config against the base config
           (``resolve_bucket_config``), then constructs a structure-only variant
           module via ``lazy_init`` so the bucket's ``attn_mechanism`` (or any
           other config override) is baked into its own ``graphdef``.
        2. Asserts the variant's ``graphstate`` structure matches the base —
           only structure-preserving overrides are allowed, so all buckets
           share one parameter/optimizer tree.
        3. Resolves per-bucket static args (grad-accum / loss config /
           partition spec), inheriting from ``arguments`` when the bucket
           leaves them as ``None``.
        4. Builds a per-bucket dataloader from ``self._bucket_sources[i]``
           (falling back to the primary ``self._train_source``).

        No-op (and fast path) when buckets are disabled.
        """
        if not self._has_buckets:
            self._runtime_trace("_configure_buckets.skipped", reason="no buckets")
            return

        if self._resumed_from_checkpoint:
            logger.warning(
                "Training buckets are enabled and training is resuming from a checkpoint. "
                "Per-bucket dataloaders restart from batch 0 on resume (the global step "
                "counter and optimizer state are restored correctly, but each bucket's "
                "data position is not). This is a known v1 limitation."
            )

        # Validate the rule's output range against the bucket count so an
        # out-of-bounds select() fails loudly here rather than as a KeyError
        # deep inside _train_epoch / _execute_train_step. Probe a small set of
        # steps that covers the structured rules' discontinuities (modulo wrap,
        # each StepThresholdRule cutoff, and a high step) in addition to step 0.
        n_buckets = len(self._buckets)

        def rule_probe_steps(rule: BucketRule, start: int = 0) -> set[int]:
            probes = {start}
            if isinstance(rule, StepThresholdRule):
                for t in rule.thresholds:
                    probes.update((t - 1, t, t + 1))
            elif isinstance(rule, ModBucketRule):
                probes.update(range(start, start + rule.mod))
            elif isinstance(rule, CycleBucketRule):
                probes.update(range(start, start + rule.period * rule.num_buckets))
            elif isinstance(rule, PatternBucketRule):
                probes.update(range(start, start + len(rule.pattern)))
            elif isinstance(rule, PiecewiseBucketRule):
                for boundary in rule.boundaries:
                    probes.update((boundary - 1, boundary, boundary + 1))
                for seg_start, sub_rule in zip([start, *rule.boundaries], rule.rules, strict=True):
                    probes.update(rule_probe_steps(sub_rule, start=seg_start))
            return {p for p in probes if p >= 0}

        probe_steps = {0}
        rule = self._bucket_rule
        probe_steps.update(rule_probe_steps(rule))
        probe_steps.add(max(probe_steps) + 1)  # one step past the last probed
        probe_steps.add(10**9)  # a definitely-"high" step for StepThresholdRule
        for probe_step in sorted(probe_steps):
            sel = rule.select(probe_step)
            if not (0 <= sel < n_buckets):
                raise ValueError(
                    f"bucket_rule.select({probe_step}) returned {sel}, which is out of "
                    f"range for {n_buckets} bucket(s) [0, {n_buckets - 1}]."
                )

        with self.timer("configure buckets"):
            base_model = self.model_state.model
            base_gstate = self.model_state.graphstate
            base_struct = jax.tree_util.tree_structure(base_gstate)
            for i, bucket in enumerate(self._buckets):
                cfg_i = resolve_bucket_config(base_model.config, bucket)
                module_i = self._build_variant_module(
                    base_model=base_model,
                    config=cfg_i,
                    eval_mode=bool(getattr(self.arguments, "disable_dropout", False)),
                )
                gdef_i, gstate_i, _ = module_i.split_module(
                    trainable_selector=self._resolve_trainable_selector(module_i),
                )
                struct_i = jax.tree_util.tree_structure(gstate_i)
                if struct_i != base_struct:
                    raise ValueError(
                        f"Bucket {bucket.name!r} (index {i}) changes the parameter structure; "
                        "only structure-preserving config overrides (e.g. attn_mechanism) are "
                        "allowed per bucket."
                    )
                self._bucket_graphdefs[i] = gdef_i

                # Per-bucket dataloader (flavor-agnostic). Use the bucket's own
                # source when provided; otherwise fall back to the (already
                # transform-prepared) primary train source. Only apply the
                # preprocess transform to *raw* bucket sources, not the fallback,
                # so we don't double-transform. When sequence_packing is enabled
                # and the bucket length differs from arguments.max_length, pack
                # the unpacked train source to the bucket's own max_length.
                if i < len(self._bucket_sources):
                    source = self._prepare_bucket_source(self._bucket_sources[i], bucket=bucket)
                elif (
                    getattr(self.arguments, "sequence_packing", False)
                    and getattr(self, "_unpacked_train_source", None) is not None
                    and int(bucket.max_length) != int(getattr(self.arguments, "max_length", 0) or 0)
                ):
                    source = self._pack_token_source(
                        self._unpacked_train_source,
                        seq_length=int(bucket.max_length),
                    )
                else:
                    source = self._train_source
                loader, collator_i = self._build_bucket_loader(bucket=bucket, source=source)
                self._bucket_loaders[i] = loader
                self._bucket_collators[i] = collator_i
                self._close_iterator(self._bucket_iters.get(i))
                self._bucket_iters[i] = iter(loader)
                logger.info(
                    "Configured bucket %d %r: max_length=%d, dataloader=%s.",
                    i,
                    bucket.name,
                    bucket.max_length,
                    type(loader).__name__,
                )
        self.timer.log("configure buckets")
        self._runtime_trace("_configure_buckets.done", num_buckets=len(self._buckets))

    def _build_variant_module(
        self,
        *,
        base_model,
        config,
        eval_mode: bool = False,
    ):
        """Construct a lazy module variant preserving quantization, LoRA adapters, and eval mode."""
        import spectrax as spx

        module = type(base_model).lazy_init(
            config=config,
            dtype=base_model.dtype,
            param_dtype=base_model.param_dtype,
            precision=base_model.precision,
            rngs=spx.Rngs(0),
        )
        if getattr(base_model, "is_quantized", False):
            normalize_qcfg = getattr(base_model, "_normalize_rebuild_quantization_config", None)
            qcfg = normalize_qcfg(config) if callable(normalize_qcfg) else getattr(config, "quantization_config", None)
            if qcfg is not None:
                from easydel.layers import EasyQuantizer

                module = EasyQuantizer(quantization_config=qcfg).apply_quantization(module, verbose=False)
        if getattr(base_model, "lora_is_enabled", False):
            from easydel.layers.linears._lora import eLoRA
            from easydel.utils.traversals import get_module_from_path, iter_module_search, set_module_from_path

            for path, live_lora in iter_module_search(base_model, spx.nn.LoRA):
                target_sub = get_module_from_path(model=module, path=path)
                if target_sub is None or isinstance(target_sub, spx.nn.LoRA):
                    continue
                lora_a = getattr(live_lora, "lora_a", None)
                lora_a_val = getattr(lora_a, "value", lora_a)
                lora_b = getattr(live_lora, "lora_b", None)
                lora_b_val = getattr(lora_b, "value", lora_b)
                rank = getattr(live_lora, "rank", None)
                if rank is None and hasattr(lora_a_val, "shape") and len(lora_a_val.shape) >= 2:
                    rank = int(lora_a_val.shape[-1])
                d_in = (
                    getattr(live_lora, "d_in", None)
                    or getattr(live_lora, "in_features", None)
                    or getattr(target_sub, "in_features", None)
                )
                if d_in is None and hasattr(lora_a_val, "shape") and len(lora_a_val.shape) >= 2:
                    d_in = int(lora_a_val.shape[0])
                d_out = (
                    getattr(live_lora, "d_out", None)
                    or getattr(live_lora, "out_features", None)
                    or getattr(target_sub, "out_features", None)
                )
                if d_out is None and hasattr(lora_b_val, "shape") and len(lora_b_val.shape) >= 2:
                    d_out = int(lora_b_val.shape[-1])
                if rank is None or d_in is None or d_out is None:
                    continue
                wrapper_cls = type(live_lora) if issubclass(type(live_lora), spx.nn.LoRA) else eLoRA
                lora_kwargs: dict[str, tp.Any] = {
                    "base_module": target_sub,
                    "rngs": spx.Rngs(0),
                    "dtype": getattr(live_lora, "dtype", getattr(target_sub, "dtype", None)),
                }
                alpha = getattr(live_lora, "alpha", None)
                if hasattr(live_lora, "has_alpha"):
                    if getattr(live_lora, "has_alpha", False) and alpha is not None:
                        lora_kwargs["alpha"] = alpha
                elif alpha is not None:
                    lora_kwargs["alpha"] = alpha
                set_module_from_path(
                    model=module,
                    path=path,
                    new_value=wrapper_cls(int(d_in), int(rank), int(d_out), **lora_kwargs),
                )
        if eval_mode:
            module.eval()
        return module

    def _build_config_override_graphdef(
        self,
        *,
        model,
        overrides: dict[str, tp.Any],
        reference_graphstate,
        trainable_selector,
        label: str,
        eval_mode: bool = False,
    ):
        """Build a structure-matched graphdef variant of ``model`` from config overrides.

        Mirrors the per-bucket variant construction in :meth:`_configure_buckets`:
        the overridden config is baked into a fresh ``lazy_init`` module (so
        graphdef-static knobs like ``attn_mechanism`` take effect, while preserving
        LoRA adapters, quantization wrappers, and ``disable_dropout`` / eval mode)
        whose graphstate structure must match ``reference_graphstate`` — the
        variant shares the caller's parameter/optimizer buffers and never copies
        them.

        Args:
            model: The base module whose class/dtypes/config are mirrored.
            overrides: Config field overrides (applied recursively on a deep copy).
            reference_graphstate: Graphstate whose tree structure the variant
                must preserve (the state that will be run under the new graphdef).
            trainable_selector: Selector forwarded to ``split_module`` so the
                variant splits identically to the reference state.
            label: Origin tag for error messages.
            eval_mode: Put the variant module in eval mode before splitting
                (matches frozen reference/teacher states exported after
                ``.eval()``).

        Returns:
            The variant module's graphdef.

        Raises:
            ValueError: if the overrides change the parameter tree structure.
        """
        cfg = apply_config_overrides(model.config, overrides, label=label)
        should_eval = bool(eval_mode or getattr(self.arguments, "disable_dropout", False))
        module = self._build_variant_module(base_model=model, config=cfg, eval_mode=should_eval)
        graphdef, graphstate, _ = module.split_module(trainable_selector=trainable_selector)
        if jax.tree_util.tree_structure(graphstate) != jax.tree_util.tree_structure(reference_graphstate):
            raise ValueError(
                f"{label}: overrides {overrides!r} change the parameter structure; only "
                "structure-preserving config overrides (e.g. attn_mechanism) are allowed."
            )
        return graphdef

    def _configure_eval_config_override(self):
        """Build the eval-only graphdef from ``arguments.eval_config_overrides``.

        Runs after :meth:`_configure_state` (state sharded, ``state_shardings``
        set) and before :meth:`_configure_functions` so flavors can compile
        their evaluation step against :attr:`eval_state_shardings`. No-op when
        the override is unset. Flavors carrying auxiliary states through the
        eval step (e.g. distillation's teacher) extend this to build their own
        swapped variants.
        """
        overrides = getattr(self.arguments, "eval_config_overrides", None)
        if not overrides:
            self._eval_graphdef = None
            self._runtime_trace("_configure_eval_config_override.skipped", reason="no overrides")
            return
        self._eval_graphdef = self._build_config_override_graphdef(
            model=self.model_state.model,
            overrides=overrides,
            reference_graphstate=self.model_state.graphstate,
            trainable_selector=self._resolve_trainable_selector(self.model_state.model),
            label="eval_config_overrides",
            eval_mode=True,
        )
        logger.info("Evaluation config override active: %s (dedicated eval graphdef built).", overrides)
        self._runtime_trace("_configure_eval_config_override.done", overrides=tuple(overrides.keys()))

    @property
    def eval_state_shardings(self):
        """State shardings for the compiled evaluation step.

        Identical to :attr:`state_shardings` unless ``eval_config_overrides``
        is active, in which case the eval graphdef is swapped in — the
        graphdef is a static pytree field, so the sharding tree passed to the
        compile must carry the same graphdef as the state passed at call time
        (see :meth:`_bucket_step_compile_kwargs` for the matching bucket rule).
        """
        state_shardings = self.state_shardings
        eval_graphdef = getattr(self, "_eval_graphdef", None)
        if eval_graphdef is not None and hasattr(state_shardings, "replace"):
            state_shardings = state_shardings.replace(graphdef=eval_graphdef)
        return state_shardings

    def _eval_state_for_compiled_step(self, state):
        """Swap the eval-override graphdef into ``state`` for a compiled eval call.

        Cheap static swap (graphdef is ``pytree_node=False``); parameter and
        optimizer buffers are shared. The caller keeps its original state for
        training — evaluation returns metrics only, so nothing is restored.
        """
        eval_graphdef = getattr(self, "_eval_graphdef", None)
        if eval_graphdef is None:
            return state
        return state.replace(graphdef=eval_graphdef)

    def _prepare_bucket_source(
        self,
        source: "ShardedDataSource | None",
        bucket: "TrainingBucket | None" = None,
    ) -> "ShardedDataSource | None":
        """Wrap a bucket's raw source with the trainer's preprocess transform and optional packing.

        Mirrors ``_apply_preprocess_transforms`` for the primary source: convert
        to a ShardedDataSource, apply the flavor-specific tokenization transform
        classified against ``source`` itself with the bucket's ``max_length``,
        and pack to ``bucket.max_length`` when ``sequence_packing=True``.
        """
        sharded = self._to_sharded_source(source) if not isinstance(source, ShardedDataSource) else source
        if sharded is None:
            return None
        transform = self._get_bucket_preprocess_transform(sharded, bucket)
        if transform is not None:
            sharded = self._preprocess_source(sharded, transform)
        if getattr(self.arguments, "sequence_packing", False) and bucket is not None:
            sharded = self._pack_token_source(sharded, seq_length=int(bucket.max_length))
        return sharded

    def _get_bucket_preprocess_transform(
        self,
        source: "ShardedDataSource",
        bucket: "TrainingBucket | None" = None,
    ) -> "Transform | None":
        """Resolve the preprocess transform for a single bucket source.

        Temporarily binds ``self._train_source = source`` (via
        :meth:`_preprocess_transform_for_source`) and ``arguments.max_length =
        bucket.max_length`` so raw-text bucket datasets are properly tokenized
        even after the primary ``_train_source`` has already been preprocessed.
        """
        orig_max_length = getattr(self.arguments, "max_length", None)
        override_max_length = bucket is not None and orig_max_length != int(bucket.max_length)
        try:
            if override_max_length:
                self.arguments.max_length = int(bucket.max_length)
            return self._preprocess_transform_for_source(source)
        finally:
            if override_max_length:
                self.arguments.max_length = orig_max_length

    def _resolve_bucket_step_args(self, i: int) -> tuple[tuple, tuple]:
        """Resolve the (extra_args, static_args) for bucket ``i``'s compiled step.

        This is the flavor-specific hook that pairs with
        :meth:`_compile_bucket_step_functions`. Each trainer flavor overrides it
        to return the static/extra args matching its own compiled step signature
        (the base ``Trainer`` uses the 5-tuple
        ``(loss_config, scheduler, partition_spec, grad_accum, ste)``;
        distillation adds teacher-state and KD knobs, etc.).

        The default implementation resolves per-bucket overrides
        (``gradient_accumulation_steps`` / ``loss_config`` /
        ``step_partition_spec``), inheriting from ``arguments`` on ``None``,
        and returns ``((), (loss_i, scheduler, pspec_i, gacc_i))`` — matching the
        base ``Trainer.training_step`` static-arg shape. Flavors with a different
        compiled signature MUST override this.

        Args:
            i: Bucket index.

        Returns:
            ``(extra_args, static_args)`` tuples unpacked into the compiled call.
        """
        bucket = self._buckets[i]
        gacc_i = bucket.gradient_accumulation_steps
        if gacc_i is None:
            gacc_i = self.arguments.gradient_accumulation_steps
        loss_i = bucket.loss_config
        if loss_i is None:
            loss_i = self.arguments.loss_config
        pspec_i = bucket.step_partition_spec
        if pspec_i is None:
            pspec_i = self.arguments.step_partition_spec
        return (), (loss_i, self.scheduler, pspec_i, gacc_i)

    def _bucket_step_compile_kwargs(self, i: int) -> dict[str, tp.Any]:
        """Return the ``compile_trainer_step`` kwargs for bucket ``i``.

        Defaults mirror the primary training-step compile (same shardings, mesh,
        donation, schedule). Flavors whose step takes extra array inputs (e.g.
        distillation's ``teacher_state``) override this to extend
        ``in_shardings``/``out_shardings``.
        """
        empty_sharding = replicated_named_sharding(self.model.mesh)
        # The state passed at runtime carries the bucket's graphdef (swapped in by
        # _execute_train_step), and graphdef is a static pytree field — so the
        # sharding trees must be built with the same graphdef or pjit sees a
        # treedef mismatch (whose prefix-error rendering is quadratic in leaves
        # and effectively hangs large models before the error ever raises).
        state_shardings = self.state_shardings
        bucket_graphdef = self._bucket_graphdefs.get(i)
        if bucket_graphdef is not None and hasattr(state_shardings, "replace"):
            state_shardings = state_shardings.replace(graphdef=bucket_graphdef)
        return {
            "static_argnums": self._bucket_static_argnums,
            "in_shardings": (state_shardings, empty_sharding),
            "out_shardings": (state_shardings, empty_sharding),
            "donate_argnums": (0,),
            "schedule": self.arguments.mpmd_scheduler,
            "arguments": self.arguments,
            "mesh": self.mesh,
        }

    def _compile_bucket_step_functions(self):
        """Compile one training-step function per bucket.

        Called from :meth:`_configure_functions` *after* the flavor's
        :meth:`configure_functions` has run, so flavor-specific state (step fn,
        static-arg shape, shardings) is already set up. For each bucket it:

        1. Resolves ``(extra_args, static_args)`` via :meth:`_resolve_bucket_step_args`.
        2. Compiles a dedicated step function closed over those args via
           :meth:`_bucket_step_compile_kwargs`.

        No-op when buckets are disabled.
        """
        if not self._has_buckets:
            return
        for i in range(len(self._buckets)):
            extra_i, static_i = self._resolve_bucket_step_args(i)
            self._bucket_extra_args[i] = extra_i
            self._bucket_static_args[i] = static_i
            self._bucket_step_fns[i] = self._compile_one_bucket_step(i)
        self._runtime_trace("_compile_bucket_step_functions.done", num_buckets=len(self._buckets))

    def _compile_one_bucket_step(self, i: int):
        """Compile a single bucket's step function. Override per flavor.

        The default uses :func:`compile_trainer_step` on the primary
        ``sharded_training_step_function``'s underlying fn. Flavors that compile
        a different fn (e.g. distillation_step) override this to bind their own
        fn while reusing :meth:`_bucket_step_compile_kwargs`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must override _compile_one_bucket_step to support training buckets; "
            "the base implementation does not know which step function to compile."
        )

    def _build_bucket_loader(
        self,
        bucket: TrainingBucket,
        source: "ShardedDataSource | Dataset | IterableDataset | None",
    ) -> tuple[_ReiterableDataLoader, tp.Callable]:
        """Build a reusable dataloader + collator for one bucket.

        Wraps the bucket's data source in a ``_ReiterableDataLoader`` and builds
        a collator whose truncation/padding target is the bucket's
        ``max_length``. The factory matches the primary train loader's iteration
        parameters (``num_epochs``, ``shuffle``, ``batch_size``) so a bucket
        loader behaves like the real one rather than silently diverging.

        Returns:
            (loader, collator) where collator applies the bucket's max_length.
        """
        sharded = self._to_sharded_source(source) if not isinstance(source, ShardedDataSource) else source
        batch_size = bucket.total_batch_size if bucket.total_batch_size is not None else self.training_batch_size

        inner_collator = self.create_grain_collect_function(
            max_sequence_length=bucket.max_length,
            truncation_mode=self.arguments.truncation_mode,
        )
        expected_len = int(bucket.max_length)
        bucket_name = bucket.name

        def _stacked(value):
            # HF IterableDataset round-trips array rows into python lists; the
            # identity collator forwards them verbatim and the train step then
            # sees no array leaves. Stack numeric lists back into arrays.
            if isinstance(value, (list, tuple)):
                try:
                    arr = np.asarray(value)
                except Exception:
                    return value
                if arr.dtype != object:
                    return arr
            return value

        def bucket_collator(rows):
            batch = inner_collator(rows)
            if isinstance(batch, (list, tuple)) and not batch:
                raise ValueError(
                    f"Bucket {bucket_name!r}: dataloader produced an empty batch — the bucket's data "
                    "source yielded no rows (exhausted, or its row iteration is failing upstream)."
                )
            if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict) and not batch[0]:
                raise ValueError(
                    f"Bucket {bucket_name!r}: dataloader rows are EMPTY dicts — the source's columns were "
                    f"stripped upstream. raw rows sample: {repr(rows[:2])[:500]!s}"
                )
            if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict):
                batch = {key: [row[key] for row in batch] for key in batch[0]}
            if isinstance(batch, dict):
                batch = {key: _stacked(value) for key, value in batch.items()}
            # Some flavors' grain collators ignore max_sequence_length (identity
            # collation); a bucket then silently trains at the dataset's native
            # length instead of the bucket's. Refuse instead of diverging.
            ids = batch.get("input_ids") if isinstance(batch, dict) else None
            if isinstance(batch, dict) and ids is None:
                raise ValueError(
                    f"Bucket {bucket_name!r}: collated batch has no 'input_ids' (keys={sorted(batch.keys())[:8]}) — "
                    f"the bucket's dataset is not tokenized/packed. raw rows sample: {repr(rows[:1])[:600]!s}"
                )
            if ids is not None and hasattr(ids, "shape") and len(ids.shape) >= 2 and int(ids.shape[-1]) != expected_len:
                raise ValueError(
                    f"Bucket {bucket_name!r}: collated sequence length {int(ids.shape[-1])} != bucket "
                    f"max_length {expected_len}. This trainer flavor's collator does not repack to the "
                    "bucket length — provide a bucket dataset pre-packed/padded to the bucket's max_length."
                )
            return batch

        # Match the primary sharded-source loader's iteration knobs (see
        # _configure_grain_dataloader) so the bucket does not silently diverge
        # on epoch count or shuffling.
        num_epochs = self.arguments.num_train_epochs
        shuffle = self.arguments.shuffle_train_dataset

        def _factory():
            loader = self._create_dataloader_from_source(
                source=sharded,
                batch_size=batch_size,
                is_train=True,
                shuffle=shuffle,
                num_epochs=num_epochs,
                drop_remainder=True,
            )
            if bool(getattr(self.arguments, "dataloader_prefetch", False)):
                from easydel.data.execution.loader import PrefetchIterator

                # Source iteration (including on-the-fly tokenize/pack work)
                # runs on the prefetch thread, pipelined ahead of the
                # trainer-level per-bucket batch prefetcher.
                return PrefetchIterator(loader, buffer_size=2)
            return loader

        chosen_collator = bucket.data_collator if bucket.data_collator is not None else bucket_collator
        return _ReiterableDataLoader(factory=_factory, length=self.max_training_steps), chosen_collator

    def _configure_functions(self):
        """
        Configures and JIT-compiles the training and evaluation step functions.

        This method retrieves the configured functions from the `configure_functions`
        method, sets up the mesh, checkpoint manager, and state initialization
        function, and logs the time taken for this configuration.
        """
        with self.timer("configure functions and sharding them"):
            functions = self.configure_functions()
            sharded_training_step_function = functions.sharded_training_step_function
            sharded_evaluation_step_function = functions.sharded_evaluation_step_function

            self.sharded_training_step_function = sharded_training_step_function
            self.sharded_evaluation_step_function = sharded_evaluation_step_function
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
            # Compile per-bucket step fns now that the flavor's configure_functions
            # has set up its compiled-fn signature / static-arg shape.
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
        """
        Configures and shards the model state across devices.

        This method handles:
        - Optimizer state initialization or reinitialization after checkpoint resumption
        - Creation of sharding specifications based on partition rules
        - Distribution of the model state across the device mesh

        The method ensures that the optimizer state is properly initialized whether
        starting fresh training or resuming from a checkpoint. It uses the model's
        partition rules to determine how parameters should be distributed across devices.
        """
        with self.timer("configure sharded state"):
            with self.model.mesh:
                if self._resumed_from_checkpoint and self.model_state.opt_state is not None:
                    current_step = self.model_state.step
                    self.model_state = self.model_state.replace(tx=self.tx)
                    self.model_state = self.model_state.replace(step=current_step)

                    logger.info(f"resumed training at step {jax.device_get(current_step)}")
                elif self.arguments.init_tx and self.model_state.opt_state is None:
                    self.model_state = self.model_state.init_tx(self.tx)
                elif self.model_state.opt_state is None and self.model_state.tx is None:
                    self.model_state = self.model_state.replace(tx=self.tx)
                elif self.model_state.opt_state is not None and self.model_state.tx is None:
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

    @abstractmethod
    def create_grain_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"],
    ) -> tp.Callable:
        """
        Creates a function to collect and process batches of data for training or evaluation.

        This function handles padding or truncating sequences to the specified `max_sequence_length`
        based on the chosen `truncation_mode`.

        Args:
            max_sequence_length (int): The maximum allowed sequence length.
            truncation_mode (typing.tp.Literal["keep_end", "keep_start"], optional):
                The truncation mode. Defaults to "keep_end".

        Returns:
            tp.Callable: A function that takes a batch of data and returns a processed batch.
        """

    @abstractmethod
    def create_tfds_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"],
    ) -> tp.Callable:
        """
        Creates a function to collect and process batches of data for training or evaluation.

        This function handles padding or truncating sequences to the specified `max_sequence_length`
        based on the chosen `truncation_mode`.

        Args:
            max_sequence_length (int): The maximum allowed sequence length.
            truncation_mode (typing.tp.Literal["keep_end", "keep_start"], optional):
                The truncation mode. Defaults to "keep_end".

        Returns:
            tp.Callable: A function that takes a batch of data and returns a processed batch.
        """

    @abstractmethod
    def create_collect_function(
        self,
        max_sequence_length: int,
        truncation_mode: tp.Literal["keep_end", "keep_start"],
    ) -> tp.Callable:
        """
        Creates a function to collect and process batches of data for training or evaluation.

        This function handles padding or truncating sequences to the specified `max_sequence_length`
        based on the chosen `truncation_mode`.

        Args:
            max_sequence_length (int): The maximum allowed sequence length.
            truncation_mode (typing.tp.Literal["keep_end", "keep_start"], optional):
                The truncation mode. Defaults to "keep_end".

        Returns:
            tp.Callable: A function that takes a batch of data and returns a processed batch.
        """

    @abstractmethod
    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """
        Configures and JIT-compiles the training and evaluation step functions.

        This method sets up the necessary functions for training and evaluation, including:
            - Initialization of the model state.
            - Sharding of the model parameters and optimizer state.
            - JIT-compilation of the training and evaluation step functions.

        Returns:
            TrainerConfigureFunctionOutput: An object containing the configured functions and other relevant information.
        """
        raise RuntimeError(f"{type(self).__name__}.configure_functions() must be implemented by the trainer subclass.")

    def _create_dataloader_from_source(
        self,
        source: "ShardedDataSource",
        batch_size: int,
        is_train: bool = True,
        shuffle: bool = False,
        num_epochs: int = 1,
        drop_remainder: bool = True,
        skip_batches: int = 0,
    ) -> collections.abc.Iterator:
        """Create dataloader iterator from ShardedDataSource.

        Iterates over the transformed source (with tokenization applied).
        Yields lists of examples (batches) that will be collated by the
        training loop's data_collator.

        Args:
            source: ShardedDataSource to iterate over.
            batch_size: Batch size for batching examples.
            is_train: Whether this is for training (affects logging).
            shuffle: Whether to shuffle. When ``True`` the source is wrapped in a streaming
                reservoir shuffle (:meth:`ShardedDataSource.shuffle`) seeded with
                ``arguments.shuffle_seed_train`` (``0`` for non-training loaders) plus the
                epoch index, so every epoch sees a different but reproducible order and
                checkpoint resume (``skip_batches``) replays the same stream.
            num_epochs: Number of epochs to iterate.
            drop_remainder: Whether to drop the last incomplete batch.
            skip_batches: Number of yielded batches to skip across epochs,
                including partial tails when ``drop_remainder`` is ``False``.
                When supported by the source stack, this seeks instead of
                materializing skipped rows during checkpoint resume.

        Yields:
            Lists of examples (pre-tokenized dicts) to be collated.
        """
        remaining_batches = max(int(skip_batches), 0)
        # Only exact delivered-row metadata can position a batch offset across
        # epoch boundaries. Expanding/filtering/streaming sources instead replay
        # skipped batches, counting a partial tail only when it would be yielded.
        epoch_rows = None
        if remaining_batches and source.delivers_all_metadata_rows and self._length_is_exact(source):
            epoch_rows = self._sum_known_shard_rows(source)
        epoch_batches = None
        if epoch_rows is not None:
            epoch_batches = epoch_rows // batch_size if drop_remainder else (epoch_rows + batch_size - 1) // batch_size
        base_seed = int(self.arguments.shuffle_seed_train or 0) if is_train and shuffle else 0
        shuffle_buffer = max(_SOURCE_SHUFFLE_BUFFER_ROWS, int(batch_size))
        for epoch in range(num_epochs):
            if epoch_batches is not None and remaining_batches >= epoch_batches:
                remaining_batches -= epoch_batches
                continue
            skip_examples = 0
            if epoch_batches is not None:
                skip_examples = remaining_batches * batch_size
                remaining_batches = 0
            batch = []
            epoch_source = source.shuffle(buffer_size=shuffle_buffer, seed=base_seed + epoch) if shuffle else source
            for example in _iter_sharded_source_from_example_offset(epoch_source, skip_examples):
                batch.append(example)
                if len(batch) >= batch_size:
                    if remaining_batches:
                        remaining_batches -= 1
                    else:
                        yield batch
                    batch = []
            if batch and not drop_remainder:
                if remaining_batches:
                    remaining_batches -= 1
                else:
                    yield batch

    def _create_grain_dataloader_for_dataset(
        self, dataset: Dataset | IterableDataset, is_train: bool
    ) -> grain.DataLoader:
        """Create a Grain DataLoader from a Hugging Face Dataset."""
        if is_train:
            batch_size = self.training_batch_size
            shuffle = self.arguments.shuffle_train_dataset
            num_epochs = self.arguments.num_train_epochs
        else:
            batch_size = self.evaluation_batch_size
            shuffle = False
            num_epochs = 1
        shard_options = grain.ShardOptions(
            shard_index=self.arguments.grain_shard_index or 0,
            shard_count=self.arguments.grain_shard_count or 1,
            drop_remainder=True,
        )
        from datasets import IterableDataset  # pyright: ignore[reportMissingTypeStubs]

        if is_train and hasattr(self, "model_state") and self.model_state is not None:
            current_step = int(jax.device_get(self.model_state.step))
            if current_step > 0:
                logger.info(f"Note: Grain dataloader will start fresh, but model continues from step {current_step}")

        if isinstance(dataset, IterableDataset):
            data_source = HFDataSource(dataset=dataset, shard_options=shard_options, num_threads=1)
            sampler = grain.IndexSampler(
                num_records=len(data_source),
                shard_options=shard_options,
                seed=self.arguments.shuffle_seed_train if is_train else 0,
                num_epochs=num_epochs,
                shuffle=shuffle,
            )
        else:
            data_source = grain.MapDataset.source(dataset)
            sampler = grain.IndexSampler(
                num_records=len(data_source),
                shard_options=shard_options,
                seed=self.arguments.shuffle_seed_train if is_train else 0,
                num_epochs=num_epochs,
                shuffle=shuffle,
            )
        collate_fn = self.create_grain_collect_function(
            max_sequence_length=self.arguments.max_length,
            truncation_mode=self.arguments.truncation_mode,
        )
        return grain.DataLoader(
            data_source=data_source,
            sampler=sampler,
            operations=[
                ToNumpy(),
                CollateMapTransform(collate_fn=collate_fn),
                grain.Batch(batch_size=batch_size, drop_remainder=True),
            ],
            worker_count=0,
            worker_buffer_size=1,
            read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=128),
        )

    def _configure_eval_dataloader(self) -> tuple[tp.Any, int]:
        """Configure only the evaluation dataloader without touching ``dataset_train`` or train metadata."""
        if self.dataset_eval is None or not self.arguments.do_eval:
            return None, 0
        eval_resolution = self._resolve_step_count(
            self.dataset_eval,
            source=self._eval_source,
            is_train=False,
            drop_remainder=True,
        )
        self._set_dataset_size_metadata(is_train=False, resolution=eval_resolution)
        max_evaluation_steps = eval_resolution.steps
        if self._eval_source is not None:
            dataloader_eval = _ReiterableDataLoader(
                factory=lambda: self._create_dataloader_from_source(
                    source=self._eval_source,
                    batch_size=self.evaluation_batch_size,
                    is_train=False,
                    shuffle=False,
                    num_epochs=1,
                    drop_remainder=True,
                ),
                length=max_evaluation_steps,
            )
        else:
            dataloader_eval = self._create_grain_dataloader_for_dataset(self.dataset_eval, is_train=False)
        return dataloader_eval, max_evaluation_steps

    def _configure_grain_dataloader(self):
        """Configure Grain dataloaders for training and evaluation.

        Returns:
            tuple: A tuple containing:
                - dataloader_train: Grain DataLoader for training
                - max_training_steps: Maximum number of training steps
                - dataloader_eval: Grain DataLoader for evaluation (or None)
                - max_evaluation_steps: Maximum evaluation steps (or None)

        Notes:
            Grain is Google's data loading library optimized for JAX.
            Handles dataset sharding, batching, and preprocessing.
        """
        train_resolution = self._resolve_step_count(
            self.dataset_train,
            source=self._train_source,
            is_train=True,
            drop_remainder=True,
        )
        self._set_dataset_size_metadata(is_train=True, resolution=train_resolution)
        max_training_steps = train_resolution.steps

        # Use _train_source if available (has transforms applied)
        if self._train_source is not None:
            dataloader_train = _ReiterableDataLoader(
                factory=lambda: self._create_dataloader_from_source(
                    source=self._train_source,
                    batch_size=self.training_batch_size,
                    is_train=True,
                    shuffle=self.arguments.shuffle_train_dataset,
                    num_epochs=self.arguments.num_train_epochs,
                    drop_remainder=True,
                ),
                skip_factory=lambda num_batches: self._create_dataloader_from_source(
                    source=self._train_source,
                    batch_size=self.training_batch_size,
                    is_train=True,
                    shuffle=self.arguments.shuffle_train_dataset,
                    num_epochs=self.arguments.num_train_epochs,
                    drop_remainder=True,
                    skip_batches=num_batches,
                ),
                length=max_training_steps,
            )
        else:
            dataloader_train = self._create_grain_dataloader_for_dataset(self.dataset_train, is_train=True)

        dataloader_eval, max_evaluation_steps = self._configure_eval_dataloader()

        return TrainerConfigureDataloaderOutput(
            dataloader_train=dataloader_train,
            max_training_steps=max_training_steps,
            dataloader_eval=dataloader_eval,
            max_evaluation_steps=max_evaluation_steps,
        )

    def _configure_tfds_dataloader(self):
        """Configure TensorFlow Dataset dataloaders for training and evaluation.

        Returns:
            tuple: A tuple containing:
                - dataloader_train: TensorFlow Dataset for training
                - max_training_steps: Maximum number of training steps
                - dataloader_eval: TensorFlow Dataset for evaluation (or None)
                - max_evaluation_steps: Maximum evaluation steps (or None)

        Raises:
            ImportError: If tensorflow is not installed.

        Notes:
            Uses TensorFlow's tf.data API for data loading.
            Supports automatic sharding across devices.
        """
        if not is_package_available("tensorflow"):
            raise ImportError("Please install `tensorflow` to use the `tensorflow-datasets` conversion.")
        import tensorflow as tf  # type: ignore

        try:
            tf.config.set_visible_devices([], "GPU")
            visible_devices = tf.config.get_visible_devices()
            for device in visible_devices:
                if device.device_type == "GPU":
                    logger.warning("TensorFlow may be hogging GPU memory.")
                    break
        except RuntimeError as e:
            # Invalid device or cannot modify virtual devices once initialized.
            logger.error(f"Failed to disable GPU devices: {e}")

        def create_tf_dataset(dataset: Dataset, is_train: bool) -> collections.abc.Iterator[np.ndarray]:
            """
            Creates a TensorFlow dataset from a Hugging Face Dataset.

            Args:
                dataset (Dataset): The Hugging Face Dataset.
                is_train (bool): Whether the dataset is for training.

            Returns:
                collections.abc.Iterator[np.ndarray]: The TensorFlow dataset iterator.
            """

            batch_size = self.training_batch_size if is_train else self.evaluation_batch_size

            return (
                dataset.to_tf_dataset(
                    collate_fn=self.create_tfds_collect_function(
                        max_sequence_length=self.arguments.max_length,
                        truncation_mode=self.arguments.truncation_mode,
                    ),
                    batch_size=batch_size,
                    drop_remainder=True,
                    shuffle=is_train and self.arguments.shuffle_train_dataset,
                    num_workers=self.arguments.dataloader_num_workers,
                )
                .repeat(self.arguments.num_train_epochs if is_train else 1)
                .prefetch(tf.data.AUTOTUNE)
                .as_numpy_iterator()
            )

        def create_tf_dataset_from_iterable(
            dataset: IterableDataset, is_train: bool
        ) -> collections.abc.Iterator[np.ndarray]:
            """
            Creates a TensorFlow dataset from an iterable Hugging Face Dataset.

            Args:
                dataset (IterableDataset): The iterable Hugging Face Dataset.
                is_train (bool): Whether the dataset is for training.

            Returns:
                collections.abc.Iterator[np.ndarray]: The TensorFlow dataset iterator.
            """

            batch_size = self.training_batch_size if is_train else self.evaluation_batch_size
            tf_data_mapping = {
                "float16": tf.float16,
                "float32": tf.float32,
                "float64": tf.float64,
                "int16": tf.int16,
                "int32": tf.int32,
                "int64": tf.int64,
                "bool": tf.bool,
            }
            return (
                tf.data.Dataset.from_generator(
                    lambda: dataset,
                    output_signature={
                        col: tf.TensorSpec(
                            shape=(
                                vals.shape[1:]
                                if len(vals.shape) > 1 and vals.shape[0] == 1  # auto remove batch dim
                                else vals.shape
                            ),
                            dtype=tf_data_mapping[str(vals.dtype)],
                        )
                        for col, vals in next(iter(dataset)).items()
                        if hasattr(vals, "shape")
                    },
                )
                .repeat(self.arguments.num_train_epochs if is_train else 1)
                .batch(batch_size, drop_remainder=False)
                .prefetch(tf.data.AUTOTUNE)
                .as_numpy_iterator()
            )

        def to_tf_dataloader(dataset: Dataset | IterableDataset, is_train: bool) -> collections.abc.Iterator[np.ndarray]:
            """
            Converts a Hugging Face Dataset to a TensorFlow dataloader.

            Args:
                dataset (tp.Union[Dataset, IterableDataset]): The Hugging Face Dataset.
                is_train (bool): Whether the dataset is for training.

            Returns:
                collections.abc.Iterator[np.ndarray]: The TensorFlow dataloader iterator.
            """
            if hasattr(dataset, "__len__"):
                return create_tf_dataset(dataset, is_train)
            else:
                return create_tf_dataset_from_iterable(dataset, is_train)

        train_resolution = self._resolve_step_count(
            self.dataset_train,
            source=self._train_source,
            is_train=True,
            drop_remainder=self._train_source is not None or hasattr(self.dataset_train, "__len__"),
        )
        self._set_dataset_size_metadata(is_train=True, resolution=train_resolution)
        max_training_steps = train_resolution.steps

        # Use _train_source if available (has transforms applied)
        if self._train_source is not None:
            dataloader_train = _ReiterableDataLoader(
                factory=lambda: self._create_dataloader_from_source(
                    source=self._train_source,
                    batch_size=self.training_batch_size,
                    is_train=True,
                    shuffle=self.arguments.shuffle_train_dataset,
                    num_epochs=self.arguments.num_train_epochs,
                    drop_remainder=True,
                ),
                skip_factory=lambda num_batches: self._create_dataloader_from_source(
                    source=self._train_source,
                    batch_size=self.training_batch_size,
                    is_train=True,
                    shuffle=self.arguments.shuffle_train_dataset,
                    num_epochs=self.arguments.num_train_epochs,
                    drop_remainder=True,
                    skip_batches=num_batches,
                ),
                length=max_training_steps,
            )
        else:
            dataloader_train = _ReiterableDataLoader(
                factory=lambda: to_tf_dataloader(self.dataset_train, is_train=True),
                length=max_training_steps,
            )

        if self.dataset_eval is not None and self.arguments.do_eval:
            eval_resolution = self._resolve_step_count(
                self.dataset_eval,
                source=self._eval_source,
                is_train=False,
                drop_remainder=self._eval_source is not None or hasattr(self.dataset_eval, "__len__"),
            )
            self._set_dataset_size_metadata(is_train=False, resolution=eval_resolution)
            max_evaluation_steps = eval_resolution.steps
            # Use _eval_source if available (has transforms applied)
            if self._eval_source is not None:
                dataloader_eval = _ReiterableDataLoader(
                    factory=lambda: self._create_dataloader_from_source(
                        source=self._eval_source,
                        batch_size=self.evaluation_batch_size,
                        is_train=False,
                        shuffle=False,
                        num_epochs=1,
                        drop_remainder=True,
                    ),
                    length=max_evaluation_steps,
                )
            else:
                dataloader_eval = _ReiterableDataLoader(
                    factory=lambda: to_tf_dataloader(self.dataset_eval, is_train=False),
                    length=max_evaluation_steps,
                )
        else:
            dataloader_eval, max_evaluation_steps = None, 0

        return TrainerConfigureDataloaderOutput(
            dataloader_train=dataloader_train,
            max_training_steps=max_training_steps,
            dataloader_eval=dataloader_eval,
            max_evaluation_steps=max_evaluation_steps,
        )

    def configure_dataloaders(self) -> TrainerConfigureDataloaderOutput:
        """
        Configures the dataloaders for training and evaluation.

        This method creates the training and evaluation dataloaders using the provided
        datasets and data collator. It also determines the maximum number of training
        and evaluation steps based on the dataset sizes and training arguments.

        Returns:
            TrainerConfigureDataloaderOutput: An object containing the configured dataloaders and the
                                            maximum number of training and evaluation steps.
        """
        if (
            self.arguments.parquetra_train_datasets
            or self.arguments.arrayrecord_train_datasets
            or (self.arguments.arrayrecord_train_files)
        ):
            return self._configure_grain_lane_dataloader()
        if self.arguments.parquetra_assistant_only or self.arguments.arrayrecord_assistant_only:
            raise ValueError(
                "`parquetra_assistant_only` / `arrayrecord_assistant_only` are set but no grain lane is selected "
                "(`parquetra_train_datasets` / `arrayrecord_train_*`); the flags would be silently ignored."
            )
        if self.arguments.use_grain:
            return self._configure_grain_dataloader()
        else:
            return self._configure_tfds_dataloader()

    def _configure_grain_lane_dataloader(self) -> TrainerConfigureDataloaderOutput:
        """Build the random-access parquet or ArrayRecord training lane (see :mod:`.data_lanes`).

        Evaluation datasets are not served by these lanes; ``dataset_eval`` keeps its usual loader.
        """
        from .data_lanes import configure_arrayrecord_lane, configure_parquetra_lane

        if self.arguments.parquetra_train_datasets:
            loader, steps = configure_parquetra_lane(self)
            label = "parquetra"
        else:
            loader, steps = configure_arrayrecord_lane(self)
            label = "arrayrecord"
        self._set_dataset_size_metadata(
            is_train=True,
            resolution=_ResolvedStepCount(int(steps), None, False, label, False, False),
        )
        dataloader_eval, max_evaluation_steps = None, 0
        if self.dataset_eval is not None and self.arguments.do_eval:
            dataloader_eval, max_evaluation_steps = self._configure_eval_dataloader()
        return TrainerConfigureDataloaderOutput(
            dataloader_train=loader,
            max_training_steps=int(steps),
            dataloader_eval=dataloader_eval,
            max_evaluation_steps=max_evaluation_steps,
        )

    def _save_data_lane_state(self, checkpoint_dir: str, step: int) -> None:
        """Persist the packed-lane cursor for ``step`` next to a checkpoint (one file per host)."""
        from .data_lanes import PackedParquetLoader, write_lane_cursor

        loader = getattr(self, "dataloader_train", None)
        if not isinstance(loader, PackedParquetLoader):
            return
        cursor = loader.cursor_at(int(step))
        if cursor is None:
            logger.warning(
                "packed lane: no cursor recorded for step %d; a resume from this checkpoint will use the "
                "seed-shifted stream.",
                step,
            )
            return
        try:
            write_lane_cursor(checkpoint_dir, jax.process_index(), cursor)
        except Exception as exc:
            logger.warning(f"packed lane: failed to write the data cursor into {checkpoint_dir}: {exc}")

    def configure_model(self) -> TrainerConfigureModelOutput:
        """
        Configures the model, optimizer, scheduler, and configuration.

        This method retrieves the model configuration from the model state, creates
        the optimizer and scheduler using the training arguments, and returns an
        object containing the configured model, optimizer, scheduler, and configuration.

        Returns:
            TrainerConfigureModelOutput: An object containing the configured
                model, optimizer, scheduler, and configuration.
        """

        # Always create the optimizer and scheduler according to config
        # If we resumed from checkpoint, the optimizer state will be reinitialized in _configure_state
        tx, scheduler = self.arguments.get_optimizer_and_scheduler(self.max_training_steps)
        if self.pruning_module is not None:
            tx = self.pruning_module.wrap_optax(tx)

        return TrainerConfigureModelOutput(
            model=self.model,
            tx=tx,
            scheduler=scheduler,
            config=self.model.config,
        )

    def _save_state(
        self,
        state: EasyDeLState,
        save_directory: str | None = None,
        *args,
        merge_lora_before_save: bool = False,
        **kwargs,
    ) -> str:
        """
        Save the current model state to a checkpoint.

        This method handles the complete checkpoint saving process including:
        - Creating checkpoint directories with proper naming
        - Saving training arguments alongside the model
        - Generating README documentation for the checkpoint
        - Saving the actual model state with optional optimizer state

        Args:
            state: The model state to save
            save_directory: Optional override for save directory. If None, uses
                default directory based on current step.
            *args: Additional positional arguments
            **kwargs: Additional keyword arguments

        Returns:
            str: Path to the saved checkpoint directory
        """
        if save_directory is None:
            step = self._get_current_step(state)
            directory_name = self.arguments._get_save_directory_milestone(step=step, create=False)
        else:
            directory_name = save_directory

        should_single_writer = is_remote_path(directory_name)
        should_write_rank_zero_artifacts = not should_single_writer or jax.process_index() == 0
        if should_write_rank_zero_artifacts:
            directory_name = ePath(directory_name)
            logger.info(f"saving state {directory_name}.")
            directory_name.mkdir(parents=True, exist_ok=True)
            self.arguments.save_arguments(directory_name / DEFAULT_ARGS_JSON_NAME)
            self._save_readme(directory_name)
        state.save_state(
            save_directory=directory_name,
            float_dtype=self.model.param_dtype,
            save_optimizer=self.arguments.save_optimizer_state,
            merge_lora_before_save=merge_lora_before_save,
        )

        return str(directory_name)

    def _sync_checkpointer_after_callback_save(self, step: int) -> None:
        """Mirror checkpointer bookkeeping for callback-driven saves.

        EasyDeL uses ``Checkpointer.on_step(..., pytree=None, true_callbacks=[...])``
        so the external checkpointer decides *when* to save while the trainer callback
        performs the actual state serialization. In the pinned eformer implementation,
        the internal ``_last_save_step`` / ``_last_save_time`` fields are only updated
        when ``save_checkpoint`` is invoked with a real pytree. Keep those fields in
        sync here so step/time policies continue to behave correctly.
        """
        checkpointer = getattr(self, "checkpointer", None)
        if checkpointer is None:
            return
        try:
            if hasattr(checkpointer, "_last_save_step"):
                checkpointer._last_save_step = int(step)
            now_factory = getattr(checkpointer, "_dt_now_injection", None)
            if callable(now_factory) and hasattr(checkpointer, "_last_save_time"):
                checkpointer._last_save_time = now_factory()
        except Exception as exc:
            logger.warning(f"Failed to synchronize checkpointer bookkeeping after save: {exc}")

    def _save_checkpoint_for_step(
        self,
        state: EasyDeLState,
        *,
        step: int,
        force: bool = False,
        merge_lora_before_save: bool = False,
    ) -> str | None:
        """Run checkpointer policy evaluation and serialize the current trainer state."""
        saved_directory = [None]
        saved_metadata = [None]
        checkpointer_metadata = [None]

        def _restore_checkpoint_metadata(checkpoint_dir: str | os.PathLike | ePathLike) -> None:
            """Restore metadata fields that trainer-side state saves add on top of checkpointer metadata.

            ``Checkpointer.on_step(..., true_callbacks=...)`` invokes the callback
            first and then rewrites ``metadata.json`` with its own bookkeeping
            fields. That second write currently only preserves ``step``,
            ``timestamp``, and ``is_temporary``, which would otherwise discard
            the richer LoRA/resume metadata written by ``EasyDeLState.save_state``.
            """
            if jax.process_index() != 0:
                return
            extra_metadata = saved_metadata[0]
            if not isinstance(extra_metadata, dict) or not extra_metadata:
                return

            metadata_path = ePath(checkpoint_dir) / "metadata.json"
            final_metadata: dict[str, tp.Any] = {}
            if metadata_path.exists():
                try:
                    loaded = json.loads(metadata_path.read_text())
                    if isinstance(loaded, dict):
                        final_metadata = loaded
                except Exception as exc:
                    logger.warning(f"Failed to read final checkpoint metadata from {metadata_path}: {exc}")

            merged_metadata = dict(final_metadata)
            merged_metadata.update(extra_metadata)
            for key in ("step", "timestamp", "is_temporary"):
                if key in final_metadata:
                    merged_metadata[key] = final_metadata[key]
            if isinstance(checkpointer_metadata[0], dict):
                for key in ("step", "is_temporary"):
                    if key in checkpointer_metadata[0]:
                        merged_metadata[key] = checkpointer_metadata[0][key]
            try:
                metadata_path.write_text(json.dumps(merged_metadata))
            except Exception as exc:
                logger.warning(f"Failed to restore checkpoint metadata at {metadata_path}: {exc}")

        def save_callback(dest, mesh, meta, s=state):
            """Checkpointer callback that serializes trainer state to disk.

            Args:
                dest: Checkpoint destination path. The spectrax ``Checkpointer`` already
                    composes this from its ``base_path`` (= ``_get_save_directory()``) plus
                    the per-step subdir, so it is an **absolute** path here. Older
                    checkpointers may pass a relative subdir, which we still join with the
                    save directory.
                mesh: Device mesh (unused, required by checkpointer API).
                meta: Checkpoint metadata dict provided by the checkpointer. The
                    save-permanence decision from this payload is treated as
                    authoritative when we reconstruct the final metadata file.
                s: Model state to save (defaults to outer ``state``).
            """
            if isinstance(meta, dict):
                checkpointer_metadata[0] = dict(meta)
            dest_str = str(dest)
            if "://" in dest_str or dest_str.startswith("/") or dest_str.startswith("~"):
                full_path = dest_str
            else:
                save_directory = self.arguments._get_save_directory()
                save_directory_str = str(save_directory).rstrip("/") if save_directory is not None else ""
                if save_directory_str and (
                    dest_str == save_directory_str or dest_str.startswith(f"{save_directory_str}/")
                ):
                    full_path = dest_str
                else:
                    full_path = str(save_directory / dest) if save_directory is not None else dest_str
            saved_directory[0] = self._save_state(
                state=s,
                save_directory=full_path,
                merge_lora_before_save=merge_lora_before_save,
            )
            self._save_data_lane_state(full_path, step)
            if jax.process_index() == 0:
                metadata_path = ePath(full_path) / "metadata.json"
                if metadata_path.exists():
                    try:
                        loaded = json.loads(metadata_path.read_text())
                        if isinstance(loaded, dict):
                            saved_metadata[0] = loaded
                    except Exception as exc:
                        logger.warning(f"Failed to snapshot checkpoint metadata from {metadata_path}: {exc}")

        self.checkpointer.on_step(
            mesh=self.mesh,
            pytree=None,
            step=step,
            force=force,
            true_callbacks=[save_callback],
        )
        if saved_directory[0] is not None:
            meta = checkpointer_metadata[0] if isinstance(checkpointer_metadata[0], dict) else {}
            is_temp_ckpt = bool(meta.get("is_temporary", False))
            # A temporary (time-policy) checkpoint is pruned later, so it must not stand in for the final save.
            self._last_saved_checkpoint = None if is_temp_ckpt else (int(step), saved_directory[0])
            _restore_checkpoint_metadata(saved_directory[0])
            self._cleanup_old_checkpoints()
            self._sync_checkpointer_after_callback_save(step=step)
            record_eyvan_checkpoint = getattr(self, "_record_eyvan_checkpoint", None)
            if callable(record_eyvan_checkpoint):
                record_eyvan_checkpoint(saved_directory[0], step=step, is_temporary=is_temp_ckpt)
            self._dispatch_callbacks("on_save", state, checkpoint_path=saved_directory[0], step=step)
        return saved_directory[0]

    def _maybe_remove_loaded_checkpoint(self, checkpoint_path: str) -> None:
        """Delete a checkpoint after load when explicitly requested."""
        if not getattr(self.arguments, "remove_ckpt_after_load", False):
            return
        try:
            if jax.process_count() > 1:
                from jax.experimental import multihost_utils as mh

                mh.sync_global_devices("easydel.remove_ckpt_after_load.before")
            if jax.process_index() == 0:
                import fsspec

                fs, plain_path = fsspec.core.url_to_fs(str(checkpoint_path))
                logger.info(f"Removing checkpoint after load: {checkpoint_path}")
                fs.rm(plain_path, recursive=True)
            if jax.process_count() > 1:
                from jax.experimental import multihost_utils as mh

                mh.sync_global_devices("easydel.remove_ckpt_after_load.after")
        except Exception as exc:
            logger.warning(f"Failed to remove checkpoint after load {checkpoint_path}: {exc}")

    def _load_auxiliary_states(self, checkpoint_path: str) -> None:
        """Restore trainer-owned auxiliary model states from a checkpoint.

        The base trainer owns only ``model_state`` and therefore has no
        auxiliary state to restore.  Trainers with independently optimized
        models (for example, an online-RL critic) override this hook.  It is
        called after the primary actor state has loaded and before an optional
        ``remove_ckpt_after_load`` cleanup, so auxiliary files cannot be
        deleted before the subclass sees them.

        Args:
            checkpoint_path: Path to the checkpoint directory containing the
                already-restored primary model state.
        """
        del checkpoint_path

    def _create_checkpointer(self):
        """Create and configure the Checkpointer instance.

        Returns:
            Checkpointer: Configured checkpointer with policies from training arguments.

        Note:
            - Uses save_steps from TrainingArguments to create checkpoint policies
            - No time-based saving by default (can be extended via save_interval_timedelta)
            - Checkpoints are saved to the base output directory
        """
        return self.arguments.get_streaming_checkpointer()

    def _cleanup_old_checkpoints(self):
        """Clean up old permanent checkpoints based on save_total_limit.

        Only affects permanent checkpoints (run-based saves). Temporary checkpoints
        are managed automatically by Checkpointer.

        Uses Checkpointer's async deletion queue for non-blocking cleanup.

        Note:
            - Reads metadata.json to identify permanent vs temporary checkpoints
            - Keeps the N most recent permanent checkpoints (N = save_total_limit)
            - Sorts by modification time to determine which are oldest
            - Queues deletion asynchronously (non-blocking)
        """
        raw_save_dir = self.arguments._get_save_directory()
        if raw_save_dir is None:
            return
        save_dir = ePath(raw_save_dir)
        if is_remote_path(save_dir) and jax.process_index() != 0:
            return

        if self.arguments.save_total_limit is None:
            return

        from spectrax.serialization import read_checkpoint_metadata

        if not (save_dir.is_dir() or save_dir.exists()):
            return

        checkpoint_entries: list[tuple[ePathLike, dict[str, tp.Any]]] = []
        for path in save_dir.glob("run-*"):
            if path.is_dir() and (path / "metadata.json").exists():
                try:
                    metadata = read_checkpoint_metadata(str(path))
                    if not metadata.get("is_temporary", False):
                        checkpoint_entries.append((path, metadata if isinstance(metadata, dict) else {}))
                except Exception:
                    continue

        limit = int(self.arguments.save_total_limit)
        if len(checkpoint_entries) <= limit:
            return

        def _checkpoint_sort_key(entry: tuple[ePathLike, dict[str, tp.Any]]) -> tuple[int, float, float, str]:
            """Sort oldest checkpoints first using metadata step/timestamp, falling back to metadata.json mtime."""
            path, metadata = entry
            raw_step = metadata.get("step")
            step_val: int | None = None
            if raw_step is not None and not isinstance(raw_step, bool):
                try:
                    step_val = int(raw_step)
                except (TypeError, ValueError):
                    step_val = None
            if step_val is None:
                name = getattr(path, "name", str(path).rstrip("/").rsplit("/", 1)[-1])
                if name.startswith("run-"):
                    suffix = name[4:]
                    if suffix.isdigit():
                        step_val = int(suffix)
            raw_ts = metadata.get("timestamp")
            ts_val = 0.0
            if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
                ts_val = float(raw_ts)
            elif isinstance(raw_ts, str):
                try:
                    ts_val = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).timestamp()
                except ValueError:
                    try:
                        ts_val = float(raw_ts)
                    except ValueError:
                        ts_val = 0.0
            mtime_val = 0.0
            try:
                mtime_val = float((path / "metadata.json").stat().get("mtime", 0) or 0)
            except Exception:
                try:
                    mtime_val = float(path.stat().get("mtime", 0) or 0)
                except Exception:
                    mtime_val = 0.0
            if step_val is not None:
                return (1, float(step_val), ts_val or mtime_val, str(path))
            return (0, ts_val or mtime_val, mtime_val, str(path))

        checkpoint_entries.sort(key=_checkpoint_sort_key)

        # Queue oldest checkpoints for async deletion
        to_delete = [path for path, _ in (checkpoint_entries if limit <= 0 else checkpoint_entries[:-limit])]
        for old_checkpoint in to_delete:
            logger.info(f"Queueing old permanent checkpoint for deletion: {old_checkpoint}")
            self.checkpointer._queue_checkpoint_removal(str(old_checkpoint))

    def _get_current_step(self, state):
        """Get the current training step from state.

        Args:
            state: The model state containing the step counter.

        Returns:
            int: Current step number from the training state.
        """
        return int(jax.device_get(state.step))

    def _save_readme(self, save_directory):
        """Save training information as README.md in checkpoint directory.

        Args:
            save_directory: Directory where README.md will be saved.
        """
        dst = ePath(save_directory) / "README.md"
        dst.write_text(self._get_information())

    def _get_device_info(self) -> dict:
        """Get information about available devices."""
        try:
            return {
                "platform": jax.local_devices()[0].platform.upper(),
                "device_count": jax.device_count(),
                "host_device_count": jax.local_device_count(),
            }
        except Exception as e:
            logger.error(f"Error getting device info: {e!s}")
            return {"platform": "UNKNOWN", "device_count": 0}

    def _get_information(self) -> str:
        """
        Generate formatted information about the model and training setup.

        This method creates a comprehensive README document containing:
        - Model architecture and configuration details
        - Training hyperparameters and settings
        - Device and platform information
        - Partition rules for distributed training
        - Data types and precision settings

        The method attempts to use Jinja2 templates for rich formatting but
        falls back to a basic format if Jinja2 is not available.

        Returns:
            str: Formatted markdown string containing model and training information

        Note:
            - Requires Jinja2 for full formatting capabilities
            - Handles missing configuration gracefully
            - Includes EasyDeL version information
        """

        if self.config is None:
            logger.warning(
                "Model config is not available for README generation. Ensure `_configure_model` has been called."
            )
            return (
                f"# Partial Training Information for {self.arguments.model_name}\n"
                f"Model configuration was not available at the time of README generation.\n"
                f"Trained with EasyDeL v{__version__}."
            )

        device_info = self._get_device_info()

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
        model_actual_task_type = getattr(self.config, "task_type", TaskType.CAUSAL_LM)
        if not isinstance(model_actual_task_type, TaskType):
            model_actual_task_type = TaskType.CAUSAL_LM
        model_task_for_template = _TASK_TYPE_TO_AUTO_CLASS_KEY.get(model_actual_task_type, "")

        attn_config_value = getattr(self.config, "attn_mechanism", "vanilla")
        if hasattr(attn_config_value, "value"):
            attn_mechanism_for_template = str(attn_config_value.value)
        else:
            attn_mechanism_for_template = str(attn_config_value)

        model_data = {
            "name": self.arguments.model_name,
            "architecture": str(getattr(self.config, "model_type", "N/A")),
            "device_info": device_info,
            "dtype_str": str(self.model.dtype) if self.model else "N/A",
            "param_dtype_str": str(self.model.param_dtype) if self.model else "N/A",
            "model_task_str": model_task_for_template,
            "attn_mechanism_str": attn_mechanism_for_template,
        }

        context = {
            "arguments": self.arguments,
            "config": self.config,
            "model": model_data,
            "easydel_version": __version__,
        }
        try:
            from jinja2 import Environment, FileSystemLoader

            env = Environment(
                loader=FileSystemLoader(os.path.dirname(__file__)),
                autoescape=False,
            )
            template = env.from_string(readme_generator.EASYDEL_TRAINER_README_TEMPLATE)
            out = template.render(context).strip()
            return out
        except ImportError:
            logger.warning(
                "Jinja2 not installed. Falling back to basic README generation. "
                "Install Jinja2 for a richer README: `pip install jinja2`"
            )

            return f"""
# {self.arguments.model_name} - Trained with EasyDeL v{__version__}

## Training Configuration (Basic)
- Model Architecture: {model_data["architecture"]}
- Platform: {device_info["platform"]} ({device_info["device_count"]} devices)
- Learning Rate: {self.arguments.learning_rate}
- Optimizer: {self.arguments.optimizer}
- Epochs: {self.arguments.num_train_epochs}
- Batch Size: {self.arguments.total_batch_size}
- Sequence Length: {self.arguments.max_length}
- Dtype: {model_data["dtype_str"]}
- Params Dtype: {model_data["param_dtype_str"]}

*Install Jinja2 for a more detailed README.*
"""
        except Exception as e:
            logger.error(f"Error generating README with Jinja2: {e!s}")
            return f"# Error during README generation for {self.arguments.model_name}"

    def save_information(self, output_path: str | ePathLike) -> None:
        """
        Save the generated information to a markdown file.

        Args:
            output_path: Path where the markdown file should be saved
        """
        try:
            output_path = ePath(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(self._get_information())

            logger.info(f"Information saved successfully to {output_path}")
        except Exception as e:
            logger.error(f"Error saving information: {e!s}")
            raise

    def save_pretrained(
        self,
        state: EasyDeLState,
        save_directory: str | None = None,
        to_torch: bool = False,
        easystate_to_huggingface_model_kwargs: dict | None = None,
        torch_save_pretrained_kwargs: dict | None = None,
    ):
        """Save the model in either EasyDeL state format or PyTorch format.

        Args:
            state: The model state to save.
            save_directory: Directory to save to. If None, uses default from arguments.
            to_torch: If True, converts and saves as a HuggingFace PyTorch model.
            easystate_to_huggingface_model_kwargs: Extra kwargs for EasyDeL-to-HF conversion.
            torch_save_pretrained_kwargs: Extra kwargs for HF save_pretrained.

        Returns:
            str or HuggingFace model: Path to saved checkpoint (EasyDeL) or HF model instance (PyTorch).
        """
        save_directory = save_directory or self.arguments.get_path()
        save_directory = ePath(save_directory)
        if to_torch:
            return self._save_to_torch(
                state=state,
                save_directory=save_directory,
                easystate_to_huggingface_model_kwargs=easystate_to_huggingface_model_kwargs,
                torch_save_pretrained_kwargs=torch_save_pretrained_kwargs,
            )
        else:
            checkpoint_path = self._save_state(
                state=state,
                save_directory=save_directory,
                merge_lora_before_save=self.arguments.merge_lora_before_save,
            )
            self._dispatch_callbacks("on_save", state, checkpoint_path=checkpoint_path)
            return checkpoint_path

    def _save_to_torch(
        self,
        state: EasyDeLState,
        save_directory: str | os.PathLike,
        easystate_to_huggingface_model_kwargs: dict | None = None,
        torch_save_pretrained_kwargs: dict | None = None,
    ):
        """Convert the JAX model to a PyTorch HuggingFace model and save it.

        Args:
            state: Current EasyDeL model state.
            save_directory: Filesystem path where the model will be saved.
            easystate_to_huggingface_model_kwargs: Extra kwargs passed to
                ``model.to_torch()``.
            torch_save_pretrained_kwargs: Extra kwargs passed to the HF
                model's ``save_pretrained``.

        Returns:
            The converted HuggingFace PyTorch model.
        """
        easystate_to_huggingface_model_kwargs = easystate_to_huggingface_model_kwargs or {}
        torch_save_pretrained_kwargs = torch_save_pretrained_kwargs or {}
        hf_model = state.model.to_torch(**easystate_to_huggingface_model_kwargs)
        self._save_readme(save_directory)
        hf_model.save_pretrained(save_directory, **torch_save_pretrained_kwargs)
        return hf_model

    def _create_hf_model_config(
        self,
        state: EasyDeLState,
        model_config,
        model_type,
    ):
        """Create a HuggingFace ``AutoConfig`` populated from the EasyDeL model config.

        Copies compatible attributes from the EasyDeL config onto a fresh HF
        config instance, converting numeric strings to numbers.

        Args:
            state: Current EasyDeL model state.
            model_config: The EasyDeL model configuration object.
            model_type: HuggingFace model type identifier string.

        Returns:
            A HuggingFace ``PretrainedConfig`` instance.
        """
        from transformers import AutoConfig

        hf_model_config = AutoConfig.for_model(model_type=model_type)
        unsafe_dict = state.unsafe_dict(model_config.__dict__)
        blocked_statics = ["torch_dtype"]

        for k, v in unsafe_dict.items():
            if not k.startswith("_") and k in hf_model_config.__dict__ and k not in blocked_statics:
                if isinstance(v, str) and v.isnumeric():
                    v = int(float(v)) if float(v).is_integer() else float(v)
                setattr(hf_model_config, k, v)

        return hf_model_config

    def specs_to_name_sharding(self, tree, mesh=None):
        """Convert partition specs to named sharding.

        Args:
            tree: PyTree structure with partition specs.
            mesh: Device mesh for sharding (uses trainer's mesh if None).

        Returns:
            PyTree with named sharding specifications.
        """
        mesh = mesh or self.mesh or self.model.mesh
        return specs_to_name_sharding(tree, mesh)

    def calculate_number_total_flops(self, params, is_training=True):
        """Calculate total FLOPs for the model.

        Args:
            params: Model parameters.
            is_training: Whether calculating for training (includes backward pass).

        Returns:
            int: Total FLOPs count.
        """
        factor = 6 if is_training else 2
        return factor * sum(x.size for x in jax.tree_util.tree_flatten(params)[0])

    @staticmethod
    def count_model_parameters(prm):
        """Count total number of model parameters.

        Args:
            prm: Model parameters (can be frozen or unfrozen).

        Returns:
            int: Total number of parameters.
        """
        return sum(n.size for n in jax.tree_util.tree_flatten(prm)[0])

    @staticmethod
    def _metric_scalar_to_float(value: tp.Any) -> float:
        """Convert a scalar metric leaf to a Python float through a controlled host read."""
        if isinstance(value, jax.Array):
            value = jax.device_get(value)
        return float(np.asarray(value).reshape(()).item())

    def apply_training_hooks(self, metrics: LossMetrics, loss_value: float | None = None) -> LossMetrics:
        """Apply training hooks to check for stopping conditions.

        Checks for NaN loss (if configured) and time limits, raising appropriate
        exceptions to interrupt training when conditions are met.

        Args:
            metrics: The loss metrics from the current training step.
            loss_value: Optional already-hosted scalar loss value. Passing this avoids
                a second device read in the host-side NaN guard.

        Returns:
            LossMetrics: The unmodified metrics if no stopping condition is triggered.

        Raises:
            EasyDeLBreakRequest: If NaN loss is detected and break_on_nan is enabled.
            EasyDeLTimerError: If training has exceeded the configured time limit.
        """
        if self.arguments.loss_config is not None and self.arguments.loss_config.break_on_nan:
            if loss_value is None:
                loss_value = self._metric_scalar_to_float(metrics.loss)
            if np.isnan(loss_value):
                info = "Prevent Running Model Due to NaN Loss"
                logger.info(info)
                raise EasyDeLBreakRequest(info)
        if (
            self.arguments.training_time_seconds is not None
            and time.time() > self.arguments.training_time_seconds + self._training_time_start
        ):
            info = "Prevent Running Model Due to Time Limit"
            logger.info(info)
            raise EasyDeLTimerError(info)
        return metrics

    def start_training_hook(self):
        """Hook called at the start of training.

        Notes:
            Sets up static metrics, records training start time, installs the
            graceful Eyvan preemption signal handler, and lazily starts Eyvan
            experiment tracking when enabled.
        """
        self._train_end_callbacks_dispatched = False
        self._eyvan_finish_status = None
        self._last_eval_summary_metrics = None
        self._install_eyvan_preemption_handler()
        self._setup_static_metrics()
        self._training_time_start = time.time()
        self._ensure_eyvan_run()

    def start_evaluation_hook(self):
        """Hook called at the start of evaluation.

        Notes:
            Sets up static metrics and records evaluation start time.
        """
        self._setup_static_metrics()
        self._evaluation_time_start = time.time()

    def _setup_static_metrics(self):
        """Initialize static training/evaluation metrics.

        Subclasses should override this to set up metric accumulators
        before training or evaluation begins.
        """
        ...

    def compile_aot(self) -> bool:
        """
        Compile training and evaluation functions ahead-of-time.

        This method performs AOT (Ahead-Of-Time) compilation of the training
        and evaluation step functions using JAX's JIT compilation. This improves
        performance by compiling the functions once before the training loop.

        Returns:
            bool: True if any functions were compiled, False otherwise

        Note:
            - Compilation happens automatically on first call if not done AOT
            - AOT compilation can reduce first-step latency
            - Uses actual data batches to determine compilation shapes
        """
        compiled = False

        def compile_function(function, dataloader, state, tag, *, is_train):
            """Lower and AOT-compile a step function if not already compiled.

            Args:
                function: The JIT-wrapped step function to compile.
                dataloader: Dataloader providing a sample batch for shape inference.
                state: Current model state passed as the first compilation arg.
                tag: Human-readable label used in log messages.
                is_train: Select training or evaluation preprocessing and arguments.

            Returns:
                The original callable with its executable cache warmed, retaining
                the runtime step's static positional-argument contract.
            """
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
                    extra_args = self._train_shared_fn_extra_args
                    static_args = self._train_shared_fn_static_args
                else:
                    state = self._eval_state_for_compiled_step(state)
                    extra_args = self._eval_shared_fn_extra_args
                    static_args = self._eval_shared_fn_static_args
                function.lower(state, batch, *extra_args, *static_args).compile()
                # Keep the JIT wrapper: a bare Compiled callable does not accept
                # the static positional arguments supplied by normal trainer steps.
            return function

        # Execution-mode GA never calls the scan step; compiling it would allocate the stacked program it avoids.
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

    def _maybe_start_profiler(self, current_step: int) -> None:
        """Start the JAX profiler trace after step 1 has completed.

        Called from the inner training loop on every post-step iteration.
        No-ops unless ``self.arguments.profiler_path`` is set, this is the
        first call past step 1, and (by default) we are on rank 0.

        The first training step bakes the JIT compilation of the step
        function into the wall-clock time; starting the trace *after* step
        1 means the recorded profile reflects steady-state training rather
        than compilation. ``stop_trace`` is invoked from the surrounding
        training loop's ``finally`` block so it always runs.

        Args:
            current_step: Global training step *after* the most recent
                optimizer apply. The trace is started as soon as this
                reaches ``>= 1``.
        """
        if self._profiler_started or self._profiler_active:
            return
        profiler_path = getattr(self.arguments, "profiler_path", None)
        if profiler_path is None:
            return
        include_compile = bool(getattr(self.arguments, "profiler_include_compile", False))
        if current_step < 1 and not include_compile:
            return
        # Only rank 0 records the trace by default. Use a profiler-specific
        # all-worker flag so TPU profiling does not enable per-worker metrics,
        # W&B, progress bars, or checkpoint logging.
        if jax.process_index() != 0 and not getattr(self.arguments, "profiler_log_all_workers", False):
            self._profiler_started = True
            return
        try:
            ePath(profiler_path).mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # pragma: no cover - mkdir is best-effort
            logger.warning(f"Could not create profiler_path={profiler_path!r}: {exc}")
        host_level = getattr(self.arguments, "profiler_host_tracer_level", None)
        python_level = getattr(self.arguments, "profiler_python_tracer_level", None)
        duration_ms = getattr(self.arguments, "profiler_duration_ms", None)
        enable_hlo_proto = getattr(self.arguments, "profiler_enable_hlo_proto", None)
        try:
            profile_options = None
            if any(value is not None for value in (host_level, python_level, duration_ms, enable_hlo_proto)):
                profile_options = jax.profiler.ProfileOptions()
                if host_level is not None:
                    profile_options.host_tracer_level = int(host_level)
                if python_level is not None:
                    profile_options.python_tracer_level = int(python_level)
                if duration_ms is not None:
                    profile_options.duration_ms = int(duration_ms)
                if enable_hlo_proto is not None:
                    profile_options.enable_hlo_proto = bool(enable_hlo_proto)
            if profile_options is not None:
                jax.profiler.start_trace(str(profiler_path), profiler_options=profile_options)
            else:
                jax.profiler.start_trace(str(profiler_path))
        except Exception as exc:
            logger.warning(f"Failed to start JAX profiler trace at {profiler_path!r}: {exc}")
            self._profiler_started = True
            return
        self._profiler_started = True
        self._profiler_active = True
        logger.info(
            f"JAX profiler trace started at step {current_step}; writing to {profiler_path}"
            f" (host_tracer_level={host_level}, python_tracer_level={python_level})."
        )

    def _maybe_stop_profiler(self, current_step: int) -> None:
        """Stop the profiler trace early when ``profiler_stop_step`` is reached.

        Called from the inner training loop after each step. No-ops unless a
        trace is active and ``arguments.profiler_stop_step`` is set. This lets
        a production-config run record a bounded few-step trace and keep
        training instead of tracing until the run ends.

        Args:
            current_step: Global training step after the most recent
                optimizer apply.
        """
        if not getattr(self, "_profiler_active", False):
            return
        stop_step = getattr(self.arguments, "profiler_stop_step", None)
        if stop_step is None or current_step < int(stop_step):
            return
        logger.info(f"profiler_stop_step={stop_step} reached at step {current_step}; closing trace.")
        self._stop_profiler()

    def _log_mesh_topology(self) -> None:
        """Log the physical TPU coords backing each mesh axis (rank 0, once).

        For every mesh axis of size > 1, prints the ``device.coords`` of the
        devices along that axis at the origin of the other axes. This makes
        the logical-axis -> physical-torus mapping visible in the run log, so
        collective-bandwidth hypotheses (e.g. "is fsdp a wrapped 2D subgrid or
        a strided line?") can be checked from evidence. No-op on non-TPU
        backends (no ``coords``) and on non-zero ranks.
        """
        if jax.process_index() != 0:
            return
        mesh = getattr(getattr(self, "model", None), "mesh", None)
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
                logger.debug("Mesh axis -> physical TPU coords (origin line):\n" + "\n".join(lines))
        except Exception as exc:  # pragma: no cover - diagnostics only
            logger.debug(f"mesh topology log skipped: {exc}")

    def _stop_profiler(self) -> None:
        """Stop the JAX profiler trace if one is active. Idempotent / safe to call.

        Invoked from the ``finally`` block of the outer training loop so the
        trace is always closed, even when training exits via an exception
        (``KeyboardInterrupt``, timer limit, etc.).
        """
        if not getattr(self, "_profiler_active", False):
            return
        try:
            jax.profiler.stop_trace()
            logger.info(f"JAX profiler trace stopped; output written under {self.arguments.profiler_path}.")
        except Exception as exc:  # pragma: no cover - stop should rarely fail
            logger.warning(f"Failed to stop JAX profiler trace: {exc}")
        finally:
            self._profiler_active = False

    def _profiler_should_block_until_ready(self) -> bool:
        """Return whether the training loop should sync step outputs for profiling."""
        return bool(self.arguments.profiler_path is not None and self._profiler_active)

    def _should_run_evaluation(self, current_step):
        """
        Determine if evaluation should be run at current step.

        Args:
            current_step: The current training step

        Returns:
            bool: True if evaluation should be run at this step

        Note:
            Based on evaluation_steps configuration in training arguments
        """
        return (
            self.arguments.evaluation_steps is not None
            and current_step > 0
            and (current_step % self.arguments.evaluation_steps) == 0
        )

    def _prepare_training_output(
        self,
        state: EasyDeLState,
        run_exception: Exception | None = None,
    ):
        """Finalize training by handling exceptions and saving the last checkpoint.

        Processes any exception that terminated the training loop (e.g.,
        ``KeyboardInterrupt``, timer limit), performs a final checkpoint save
        if configured, and assembles the ``TrainerOutput``.

        Args:
            state: The model state at the end of training.
            run_exception: Exception that stopped training, or None for a
                clean finish.

        Returns:
            A ``TrainerOutput`` containing the final state and checkpoint path.

        Raises:
            RuntimeError: If the exception is not a recognized graceful
                interruption.
        """
        if run_exception is not None:
            if isinstance(run_exception, KeyboardInterrupt):
                logger.warning("KeyboardInterrupt: Training interrupted. Saving current state...")
            elif isinstance(run_exception, EasyDeLTimerError):
                logger.warning("Training reached maximum time limit. Saving current state...")
            elif isinstance(run_exception, EasyDeLBreakRequest):
                logger.warning(f"Training stopped early via break request ({run_exception}). Saving current state...")
            elif isinstance(run_exception, EasyDeLPreemptionSignal):
                ...  # simply just pass
            elif self._is_memory_oom_exception(run_exception):
                raise run_exception
            else:
                raise RuntimeError(f"EasyDeL Runtime dumped due to {run_exception!s}") from run_exception
        checkpoint_path = "SAVING_SKIPPED"
        filename = None

        if self._preemption_checkpoint_path is not None:
            checkpoint_path = str(self._preemption_checkpoint_path)
            filename = str(self._preemption_checkpoint_path)
        elif self.arguments.do_last_save and not isinstance(run_exception, EasyDeLPreemptionSignal):
            current_step = int(jax.device_get(state.step))
            last_saved = getattr(self, "_last_saved_checkpoint", None)
            if last_saved is not None and last_saved[0] == current_step:
                filename = last_saved[1]
            else:
                filename = self._save_checkpoint_for_step(
                    state=state,
                    step=current_step,
                    force=True,
                    merge_lora_before_save=self.arguments.merge_lora_before_save,
                )
            if filename is not None:
                checkpoint_path = str(filename)
                if self.arguments.save_directory is not None and os.path.dirname(checkpoint_path) == "":
                    checkpoint_path = str(ePath(self.arguments.save_directory) / checkpoint_path)

        if run_exception is None and not getattr(self, "_train_end_callbacks_dispatched", False):
            self._train_end_callbacks_dispatched = True
            self._dispatch_callbacks("on_train_end", state, checkpoint_path=checkpoint_path)

        return TrainerOutput(
            state=state,
            mesh=self.mesh,
            checkpoint_path=str(checkpoint_path),
            last_save_file_name=filename,
        )

    def _handle_training_interruption(
        self,
        state: EasyDeLState,
        exception: Exception,
    ):
        """Handle training interruption gracefully."""
        if isinstance(exception, KeyboardInterrupt):
            logger.warning("KeyboardInterrupt: Training interrupted. Saving current state...")
        elif isinstance(exception, EasyDeLTimerError):
            logger.warning("Training reached maximum time limit. Saving current state...")
        elif isinstance(exception, EasyDeLBreakRequest):
            logger.warning(f"Training stopped early via break request ({exception}). Saving current state...")
        elif isinstance(exception, EasyDeLPreemptionSignal):
            ...
        else:
            raise RuntimeError("EasyDeL Runtime dumped") from exception
        return self._prepare_training_output(
            state=state,
            run_exception=exception,
        )

    def _setup_initial_metrics(self, state):
        """Setup initial metrics logging.

        Args:
            state: The model state for extracting parameter count.

        Notes:
            Logs model size, parameter count, and training configuration.
        """
        model_size = self.count_model_parameters(state.graphstate)
        config_metrics = {
            "Number of Model Parameters (Billion)": model_size / 1e9,
            "Number of Model Parameters": model_size,
            "process_count": jax.process_count(),
            "device_count": jax.device_count(),
            "local_device_count": jax.local_device_count(),
            "platform": jax.extend.backend.get_backend().platform,
            "XLA_FLAGS": os.getenv("XLA_FLAGS", ""),
            "LIBTPU_INIT_ARGS": os.getenv("LIBTPU_INIT_ARGS", ""),
        }
        if self._train_dataset_num_examples is not None:
            config_metrics["train_dataset_num_examples"] = self._train_dataset_num_examples
            config_metrics["train_dataset_num_examples_exact"] = self._train_dataset_num_examples_exact
            config_metrics["train_dataset_size_source"] = self._train_dataset_size_source_label
            config_metrics["train_steps_auto_discovered"] = self._train_dataset_steps_auto_discovered
            config_metrics["train_steps_auto_clamped"] = self._train_dataset_steps_auto_clamped
        if self._eval_dataset_num_examples is not None:
            config_metrics["eval_dataset_num_examples"] = self._eval_dataset_num_examples
            config_metrics["eval_dataset_num_examples_exact"] = self._eval_dataset_num_examples_exact
            config_metrics["eval_dataset_size_source"] = self._eval_dataset_size_source_label
            config_metrics["eval_steps_auto_discovered"] = self._eval_dataset_steps_auto_discovered
            config_metrics["eval_steps_auto_clamped"] = self._eval_dataset_steps_auto_clamped
        self.arguments.log_metrics(
            config_metrics,
            step=0,
            log_as="config",
        )

    def _get_next_batch(self, data_iter, dataloader):
        """Get next batch from iterator, reinitializing if needed.

        Args:
            data_iter: Current data iterator.
            dataloader: The dataloader to reinitialize from if needed.

        Returns:
            tuple: (batch, updated_data_iter) where batch is the next data batch
                  and updated_data_iter is the potentially reinitialized iterator.

        Raises:
            RuntimeError: If the dataloader is empty and cannot provide batches.
        """
        try:
            batch = next(data_iter)
        except (StopIteration, IndexError):
            self._close_iterator(data_iter)
            data_iter = iter(dataloader)
            try:
                batch = next(data_iter)
            except StopIteration as exc:
                self._close_iterator(data_iter)
                raise RuntimeError("Dataloader is empty and cannot provide batches.") from exc

        ids_to_pop = tuple(self.arguments.ids_to_pop_from_dataset or ())
        if ids_to_pop:
            if isinstance(batch, collections.abc.MutableMapping):
                for id_to_pop in ids_to_pop:
                    _ = batch.pop(id_to_pop, None)
            elif isinstance(batch, list | tuple):
                # Sharded-source dataloaders yield lists of example dicts that the collator
                # consumes afterwards; drop the columns from each example (without mutating
                # rows owned by the source).
                batch = [
                    {key: value for key, value in example.items() if key not in ids_to_pop}
                    if isinstance(example, collections.abc.Mapping)
                    else example
                    for example in batch
                ]

        return batch, data_iter

    def _fast_forward_batches(self, data_iter, dataloader, num_batches: int):
        """Advance an iterator by discarding a fixed number of batches.

        This mirrors the normal training-time iterator semantics, including
        automatic reinitialization when a finite dataloader is exhausted.
        """
        num_batches = max(int(num_batches), 0)
        if num_batches > 10_000:
            logger.warning(
                f"Fast-forwarding dataloader by {num_batches} batches. This may take a while for large step counts."
            )
        if num_batches == 0:
            return data_iter
        iter_from_batch = getattr(dataloader, "iter_from_batch", None)
        if callable(iter_from_batch):
            logger.info(
                f"Seeking dataloader to resume at batch offset {num_batches}; skipped batches will not be materialized."
            )
            try:
                new_iter = iter_from_batch(num_batches)
                if new_iter is not data_iter:
                    self._close_iterator(data_iter)
                return new_iter
            except NotImplementedError:
                pass
        builtin_sequence_iterators = (type(iter([])), type(iter(())), type(iter(range(0))))
        if isinstance(dataloader, collections.abc.Sequence) and isinstance(data_iter, builtin_sequence_iterators):
            total_batches = len(dataloader)
            if total_batches == 0:
                raise RuntimeError("Dataloader is empty and cannot be fast-forwarded.")
            consumed_batches = total_batches - max(operator.length_hint(data_iter), 0)
            target_index = (consumed_batches + num_batches) % total_batches
            return itertools.islice(iter(dataloader), target_index, None)
        remaining = num_batches
        while remaining > 0:
            skipped = sum(1 for _ in itertools.islice(data_iter, remaining))
            remaining -= skipped
            if remaining <= 0:
                break
            self._close_iterator(data_iter)
            data_iter = iter(dataloader)
            try:
                next(data_iter)
            except StopIteration as exc:
                self._close_iterator(data_iter)
                raise RuntimeError("Dataloader is empty and cannot be fast-forwarded.") from exc
            remaining -= 1
        return data_iter

    def _should_enable_tpu_preemption_checkpointing(self) -> bool:
        """Return whether TPU preemption-triggered checkpointing is enabled."""
        if not self.arguments.save_tpu_preemption_checkpoints:
            return False
        try:
            return jax.default_backend() == "tpu"
        except Exception:
            return False

    def _should_save_tpu_preemption_checkpoint(self, step: int) -> bool:
        """Return True when JAX's preemption sync service reaches a safe save step."""
        if not self._should_enable_tpu_preemption_checkpointing():
            return False
        if self._tpu_preemption_sync_available is False:
            return False
        try:
            from jax.experimental import multihost_utils

            should_save = bool(multihost_utils.reached_preemption_sync_point(int(step)))
            self._tpu_preemption_sync_available = True
            return should_save
        except RuntimeError as exc:
            self._tpu_preemption_sync_available = False
            logger.warning_once(
                "TPU preemption checkpointing requested but JAX preemption sync is unavailable. "
                "Ensure `jax_enable_preemption_service` is enabled before distributed initialization. "
                f"Disabling feature for this run. Original error: {exc}"
            )
            return False

    def _save_tpu_preemption_checkpoint(self, state: EasyDeLState, step: int) -> str | None:
        """Save a coordinated TPU preemption checkpoint using standard trainer naming."""
        from jax.experimental import multihost_utils

        sync_prefix = f"tpu-preemption-save-{int(step)}"
        multihost_utils.sync_global_devices(sync_prefix + "-start")
        saved_path = self._save_checkpoint_for_step(
            state=state,
            step=step,
            force=True,
            merge_lora_before_save=getattr(self.arguments, "merge_lora_before_tpu_preemption_save", False),
        )
        multihost_utils.sync_global_devices(sync_prefix + "-done")
        if saved_path is not None:
            self._preemption_checkpoint_path = saved_path
        return saved_path

    def _install_eyvan_preemption_handler(self) -> None:
        """Install Eyvan's idempotent ``SIGUSR1``/``SIGTERM`` graceful preemption handler without raising."""
        try:
            from easydel.utils.eyvan_helpers import install_preemption_handler

            install_preemption_handler()
        except Exception as exc:
            log_debug_maybe(f"Failed to install Eyvan preemption handler: {exc}")

    def _uninstall_eyvan_preemption_handler(self) -> None:
        """Uninstall Eyvan's graceful preemption signal handler and clear live signal notices without raising."""
        try:
            from easydel.utils.eyvan_helpers import uninstall_preemption_handler

            uninstall_preemption_handler()
        except Exception as exc:
            log_debug_maybe(f"Failed to uninstall Eyvan preemption handler: {exc}")

    @staticmethod
    def _resolve_eyvan_resume_checkpoint_uri() -> str | None:
        """Return an explicit Eyvan reclaimed-attempt resume checkpoint URI, or ``None``."""
        try:
            from easydel.utils.eyvan_helpers import resume_checkpoint_uri

            uri = resume_checkpoint_uri()
        except Exception as exc:
            log_debug_maybe(f"Failed to resolve Eyvan resume checkpoint URI: {exc}")
            return None
        if isinstance(uri, str):
            cleaned = uri.strip()
            return cleaned or None
        return None

    def _discover_resume_checkpoint_path(self) -> tuple[str | None, bool, bool]:
        """Resolve the checkpoint path to resume from during trainer initialization.

        Prioritizes an explicit Eyvan reclaim resume handoff URI (from
        :func:`easydel.utils.eyvan_helpers.resume_checkpoint_uri`) before falling
        back to discovering the latest checkpoint under ``arguments.save_directory``.

        Returns:
            A 3-tuple ``(checkpoint_path, resumed_from_eyvan, discovery_failed)``.
        """
        eyvan_resume_uri = self._resolve_eyvan_resume_checkpoint_uri()
        if eyvan_resume_uri is not None:
            resolved_uri = eyvan_resume_uri
            try:
                from spectrax.serialization import find_latest_checkpoint

                latest_child = find_latest_checkpoint(eyvan_resume_uri)
                if isinstance(latest_child, str) and latest_child.strip():
                    resolved_uri = latest_child.strip()
            except Exception:
                # Concrete checkpoint directories (e.g. ``.../run-42``) or remote URIs
                # are passed directly to ``EasyDeLState.load_state``.
                pass
            return resolved_uri, True, False

        if not getattr(self.arguments, "resume_if_possible", False):
            return None, False, False

        try:
            from spectrax.serialization import find_latest_checkpoint

            save_dir = self.arguments._get_save_directory(create=False)
            if save_dir is None:
                return None, False, False
            return find_latest_checkpoint(str(save_dir)), False, False
        except Exception as exc:
            # Nothing was found, so nothing can be overwritten: starting fresh is safe.
            logger.warning(f"Checkpoint discovery failed: {exc}. Starting fresh training.")
            return None, False, True

    @staticmethod
    def _can_use_multihost_collectives() -> bool:
        """Return ``True`` when the active JAX backend supports multi-host collectives safely."""
        try:
            return jax.default_backend() != "cpu"
        except Exception:
            return False

    def _coordinate_eyvan_reclaim_notice_multihost(self, *, step: int, local_notice: tp.Any) -> tp.Any:
        """Synchronize an Eyvan reclaim decision and notice payload across all JAX hosts.

        Prevents rank skew at step boundaries so every host in a multi-host gang
        stops on the exact same step and receives the same ``checkpoint_uri`` /
        reclaim metadata even if the notice file arrived a few milliseconds late
        on peer hosts.
        """
        from easydel.utils.eyvan_helpers import _parse_preemption_notice_payload, _serialize_preemption_notice

        try:
            from jax.experimental import multihost_utils

            local_flag = np.asarray(1 if local_notice is not None else 0, dtype=np.int32)
            flags = np.asarray(multihost_utils.process_allgather(local_flag))
            if not bool(np.any(flags != 0)):
                return None

            source_rank = int(np.flatnonzero(flags != 0)[0])
            is_source = int(jax.process_index()) == source_rank
            if is_source and local_notice is not None:
                encoded = json.dumps(_serialize_preemption_notice(local_notice), sort_keys=True).encode("utf-8")
            else:
                encoded = b""
            length_arr = np.asarray(len(encoded), dtype=np.int64)
            synced_len = int(np.asarray(multihost_utils.broadcast_one_to_all(length_arr, is_source=is_source)))
            if synced_len > 0:
                buf = np.zeros((synced_len,), dtype=np.uint8)
                if is_source and encoded:
                    buf[:] = np.frombuffer(encoded, dtype=np.uint8)
                synced_buf = np.asarray(
                    multihost_utils.broadcast_one_to_all(buf, is_source=is_source),
                    dtype=np.uint8,
                )
                if local_notice is not None:
                    return local_notice
                decoded = json.loads(synced_buf.tobytes().decode("utf-8"))
                if isinstance(decoded, dict):
                    return _parse_preemption_notice_payload(decoded)
            return local_notice or _parse_preemption_notice_payload({"reason": "reclaim"})
        except Exception as exc:
            self._eyvan_reclaim_multihost_sync_available = False
            logger.warning_once(
                f"Eyvan multi-host reclaim coordination unavailable at step {step} "
                f"({type(exc).__name__}: {exc}); falling back to host-local notice checks."
            )
            return local_notice

    def _should_save_eyvan_reclaim_checkpoint(self, step: int) -> tp.Any:
        """Return an active Eyvan :class:`PreemptionNotice` when this step must checkpoint and exit.

        Performs an O(1) host-only check on single-host runs with zero XLA
        compilation. On multi-host Eyvan accelerator gangs (``jax.process_count() > 1``),
        coordinates across all processes to prevent step-boundary rank skew without
        affecting CPU tests or non-Eyvan multi-host jobs.
        """
        from easydel.utils.eyvan_helpers import preemption_notice

        try:
            local_notice = preemption_notice()
        except Exception as exc:
            log_debug_maybe(f"Failed to read Eyvan preemption notice at step {step}: {exc}")
            local_notice = None

        if jax.process_count() <= 1:
            return local_notice

        if not self._can_use_multihost_collectives():
            return local_notice

        if getattr(self, "_eyvan_reclaim_multihost_sync_available", None) is False:
            return local_notice

        eyvan_managed = bool(os.environ.get("EYVAN_RECLAIM_NOTICE_PATH") or os.environ.get("EYVAN_WORKLOAD_ID"))
        if not eyvan_managed:
            return local_notice

        return self._coordinate_eyvan_reclaim_notice_multihost(step=step, local_notice=local_notice)

    def _resolve_eyvan_reclaim_checkpoint_target(self, notice: tp.Any) -> tuple[str | None, bool]:
        """Resolve ``(target_directory, is_override)`` for an Eyvan graceful reclaim checkpoint.

        Prefers ``arguments.save_directory`` when configured and durable (remote
        URI or configured local directory when the notice carries no override URI).
        Falls back cleanly to ``notice.checkpoint_uri`` or
        ``arguments.resolve_eyvan_storage_path("checkpoints", run_name)`` without
        raising when storage resolution is unavailable.
        """
        raw_save_dir = getattr(self.arguments, "save_directory", None)
        save_dir = str(raw_save_dir).strip() if isinstance(raw_save_dir, str | os.PathLike) else ""
        if not save_dir:
            save_dir = None

        raw_notice_uri = getattr(notice, "checkpoint_uri", None)
        notice_uri = raw_notice_uri.strip() if isinstance(raw_notice_uri, str) and raw_notice_uri.strip() else None

        # Durable remote save_directory configured by the caller always wins.
        if save_dir is not None and is_remote_path(save_dir):
            return save_dir, False

        # Non-durable or unset save_directory defers to an explicit notice URI when provided.
        if notice_uri is not None:
            return notice_uri, True

        # Local save_directory configured with no notice URI override: use normal trainer save path.
        if save_dir is not None:
            return save_dir, False

        # Best-effort fallback to Eyvan's regional GCS checkpoint bucket.
        resolver = getattr(self.arguments, "resolve_eyvan_storage_path", None)
        if callable(resolver):
            run_name = None
            resolve_run_name = getattr(self.arguments, "resolve_eyvan_run_name", None)
            if callable(resolve_run_name):
                try:
                    run_name = resolve_run_name(trainer=self, model=getattr(self, "_model", None))
                except Exception:
                    run_name = None
            if not run_name:
                raw_name = getattr(self.arguments, "model_name", None) or "easydel-reclaim"
                run_name = str(raw_name).strip().replace("/", "-") or "easydel-reclaim"
            try:
                resolved = resolver("checkpoints", run_name)
                if isinstance(resolved, str) and resolved.strip():
                    return resolved.strip(), True
            except Exception as exc:
                log_debug_maybe(f"Best-effort Eyvan storage fallback unavailable for reclaim checkpoint: {exc}")

        return None, False

    def _save_eyvan_reclaim_checkpoint(
        self,
        *,
        state: EasyDeLState,
        step: int,
        notice: tp.Any,
    ) -> str | None:
        """Save a forced coordinated checkpoint for an active Eyvan reclaim notice."""
        target_dir, is_override = self._resolve_eyvan_reclaim_checkpoint_target(notice)
        if target_dir is None:
            logger.warning(
                f"Eyvan reclaim active at step {int(step)}, but no save_directory, notice.checkpoint_uri, "
                "or Eyvan storage bucket is available; skipping checkpoint save."
            )
            return None

        use_sync = jax.process_count() > 1 and self._can_use_multihost_collectives()
        sync_prefix = f"eyvan-reclaim-save-{int(step)}"
        if use_sync:
            try:
                from jax.experimental import multihost_utils

                multihost_utils.sync_global_devices(sync_prefix + "-start")
            except Exception as exc:
                log_debug_maybe(f"Eyvan reclaim pre-save device sync skipped: {exc}")

        merge_lora = bool(
            getattr(
                self.arguments,
                "merge_lora_before_tpu_preemption_save",
                getattr(self.arguments, "merge_lora_before_save", False),
            )
        )
        prev_checkpointer = getattr(self, "checkpointer", None)
        swapped_checkpointer = False
        resolved_target = target_dir
        if is_override and "://" not in resolved_target and not resolved_target.startswith(("/", "~")):
            resolved_target = os.path.abspath(resolved_target)

        saved_path: str | None = None
        try:
            if is_override:
                try:
                    from spectrax.serialization import Checkpointer

                    self.checkpointer = Checkpointer(
                        base_path=resolved_target,
                        save_interval=None,
                        step_policies=[],
                    )
                    swapped_checkpointer = True
                except Exception as exc:
                    log_debug_maybe(f"Failed to construct override Checkpointer for {resolved_target}: {exc}")
            elif prev_checkpointer is None:
                create_ckpt = getattr(self, "_create_checkpointer", None)
                if callable(create_ckpt):
                    try:
                        self.checkpointer = create_ckpt()
                        swapped_checkpointer = True
                    except Exception as exc:
                        log_debug_maybe(f"Failed to lazily construct Checkpointer during reclaim save: {exc}")

            if getattr(self, "checkpointer", None) is not None or not is_override:
                try:
                    saved_path = self._save_checkpoint_for_step(
                        state=state,
                        step=int(step),
                        force=True,
                        merge_lora_before_save=merge_lora,
                    )
                except Exception as exc:
                    if not is_override:
                        raise
                    log_debug_maybe(
                        f"Checkpointer reclaim save to {resolved_target} failed ({exc}); "
                        "falling back to direct _save_state."
                    )
                    direct_dir = str(ePath(resolved_target) / f"run-{int(step)}")
                    saved_path = self._save_state(
                        state=state,
                        save_directory=direct_dir,
                        merge_lora_before_save=merge_lora,
                    )
                    self._save_data_lane_state(saved_path, int(step))
                    self._record_eyvan_checkpoint(saved_path, step=int(step), is_temporary=False)
            else:
                direct_dir = str(ePath(resolved_target) / f"run-{int(step)}")
                saved_path = self._save_state(
                    state=state,
                    save_directory=direct_dir,
                    merge_lora_before_save=merge_lora,
                )
                self._save_data_lane_state(saved_path, int(step))
                self._record_eyvan_checkpoint(saved_path, step=int(step), is_temporary=False)
        finally:
            if swapped_checkpointer:
                self.checkpointer = prev_checkpointer

        if use_sync:
            try:
                from jax.experimental import multihost_utils

                multihost_utils.sync_global_devices(sync_prefix + "-done")
            except Exception as exc:
                log_debug_maybe(f"Eyvan reclaim post-save device sync skipped: {exc}")

        if saved_path is not None:
            saved_path_str = str(saved_path)
            if "://" not in saved_path_str and os.path.dirname(saved_path_str) == "":
                base = resolved_target if is_override else self.arguments._get_save_directory(create=False)
                if base is not None:
                    saved_path_str = str(ePath(base) / saved_path_str)
            saved_path = saved_path_str
            self._preemption_checkpoint_path = saved_path
        return saved_path

    def _handle_eyvan_reclaim_preemption(
        self,
        *,
        state: EasyDeLState,
        step: int,
        notice: tp.Any,
    ) -> EasyDeLPreemptionSignal:
        """Log, checkpoint, acknowledge, flush Eyvan tracking, and return a preemption signal."""
        from easydel.utils.eyvan_helpers import acknowledge_checkpoint

        self._eyvan_reclaim_notice = notice
        requested_by = getattr(notice, "requested_by", None) or "unknown"
        reason = getattr(notice, "reason", None) or "reclaim"
        policy = getattr(notice, "policy", None) or "requeue"
        try:
            remaining_s = max(0.0, float(getattr(notice, "remaining_seconds", 0.0)))
        except Exception:
            remaining_s = 0.0

        if jax.process_index() == 0 or getattr(self.arguments, "log_all_workers", False):
            logger.warning(
                f"Eyvan reclaim notice active at step {int(step)} "
                f"(requested_by={requested_by}, reason={reason}, "
                f"remaining_seconds={remaining_s:.1f}s, policy={policy}). "
                "Saving coordinated checkpoint and exiting gracefully."
            )

        saved_path: str | None = None
        save_error: Exception | None = None
        try:
            saved_path = self._save_eyvan_reclaim_checkpoint(state=state, step=int(step), notice=notice)
        except Exception as exc:
            save_error = exc
            logger.error(f"Failed to save Eyvan reclaim checkpoint at step {int(step)}: {exc}")

        if saved_path is not None:
            try:
                acknowledge_checkpoint(saved_path, step=int(step))
            except Exception as exc:
                logger.warning(f"Failed to acknowledge Eyvan reclaim checkpoint {saved_path}: {exc}")

        reclaim_summary: dict[str, tp.Any] = {
            "reclaim_step": int(step),
            "reclaimed_by": str(requested_by),
            "reclaim_reason": str(reason),
            "reclaim_policy": str(policy),
        }
        if saved_path is not None:
            reclaim_summary["reclaim_checkpoint"] = str(saved_path)
        elif save_error is not None:
            reclaim_summary["reclaim_checkpoint_error"] = f"{type(save_error).__name__}: {save_error}"

        self._eyvan_finish_status = "aborted"
        self._record_eyvan_summary_payload(reclaim_summary)
        active_run = self._has_active_eyvan_run()
        if active_run is not None and hasattr(active_run, "flush"):
            try:
                active_run.flush()
            except Exception as exc:
                log_debug_maybe(f"Failed to flush Eyvan run on reclaim exit: {exc}")

        if saved_path is not None:
            return EasyDeLPreemptionSignal(
                f"Eyvan reclaim checkpoint saved at step {int(step)} "
                f"(requested_by={requested_by}, reason={reason}, policy={policy}, path={saved_path})"
            )
        return EasyDeLPreemptionSignal(
            f"Eyvan reclaim requested at step {int(step)} "
            f"(requested_by={requested_by}, reason={reason}, policy={policy})"
        )

    def create_progress_bar(
        self,
        total: int,
        desc: str = "",
        disabled: bool = False,
    ) -> BaseProgressBar:
        """Create a progress bar of the specified type."""
        if disabled:
            return NullProgressBar()
        rpr = self.arguments.progress_bar_type
        if rpr == "tqdm":
            ncols = int(os.getenv("TQDM_NCOLS", "0"))
            return TqdmProgressBar(
                tqdm(
                    total=total,
                    desc=desc,
                    disable=disabled,
                    ncols=ncols if ncols > 0 else None,
                )
            )
        elif rpr == "rich":  # rich
            from rich.progress import Progress

            if hasattr(self, "_hidden_rich_pbar"):
                progress = self._hidden_rich_pbar
                live = getattr(progress, "live", None)
                if live is not None and not getattr(live, "is_started", True):
                    progress.start()
            else:
                from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

                from .metrics import MetricsColumn

                progress = Progress(
                    SpinnerColumn(),
                    TextColumn("[bold blue]{task.description}"),
                    BarColumn(bar_width=None),
                    TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                    TimeRemainingColumn(),
                    MetricsColumn(metrics_to_show=self.arguments.metrics_to_show_in_rich_pbar),
                    expand=True,
                    refresh_per_second=10,
                    disable=disabled,
                )
                progress.start()
                self._hidden_rich_pbar = progress
            task_id = progress.add_task(desc, total=total)
            return RichProgressBar(progress, task_id)
        elif rpr == "json":
            return JSONProgressBar(desc=desc)
        else:
            raise ValueError(f"Progress Bar type {rpr!r} is not supported.")

    def log_weight_distribution(self, state: EasyDeLState, step: int):
        """Log weight distribution statistics.

        Args:
            state: Model state containing parameters.
            step: Current training step.

        Notes:
            Delegates to arguments.log_weight_distribution method.
        """
        return self.arguments.log_weight_distribution(state=state, step=step)

    def log_watchers(self, state: EasyDeLState, step: int):
        """Run registered LogWatcher instances and log their metrics.

        Args:
            state: Model state containing parameters.
            step: Current training step.

        Notes:
            Delegates to arguments.log_watchers method.
        """
        return self.arguments.log_watchers(state=state, step=step)

    def _build_eyvan_axes(
        self,
        metrics: MetricsType,
        *,
        mode: str = "train",
        axes: tp.Mapping[str, float | int] | None = None,
    ) -> dict[str, float | int]:
        """Compute automatic ``wall_s`` and cumulative ``tokens`` axes merged with caller ``axes``."""
        return self.tracker.build_axes(metrics, mode=mode, axes=axes)

    def log_metrics(
        self,
        metrics: MetricsType,
        pbar: BaseProgressBar,
        step: int,
        mode: str = "train",
        *,
        update_progress: bool = True,
        log_to_backends: bool = True,
        force_report: bool = False,
        axes: tp.Mapping[str, float | int] | None = None,
    ):
        """Log metrics to configured backends and update the progress bar.

        Metrics are logged at intervals defined by log_steps (for progress bar)
        and report_steps (for W&B/TensorBoard/Eyvan). Gradient-norm metrics are
        filtered from the progress bar display.

        Args:
            metrics: Dictionary of metric names to values.
            pbar: Progress bar instance to update.
            step: Current training/evaluation step.
            mode: Either 'train' or 'eval' to prefix metrics.
            update_progress: Whether to update the local progress bar.
            log_to_backends: Whether to forward metrics to external trackers.
            force_report: Whether to bypass ``report_steps`` gating.
            axes: Optional extra x-axis values merged on top of automatic
                ``wall_s`` and cumulative ``tokens`` axes for Eyvan tracking.
        """

        merged_axes = self._build_eyvan_axes(metrics, mode=mode, axes=axes)
        log_steps = getattr(self.arguments, "log_steps", 1)
        report_steps = getattr(self.arguments, "report_steps", 1)
        if update_progress and log_steps and log_steps > 0 and step % log_steps == 0:
            if step == 0:
                pbar.reset()
            display_metrics = {
                k.replace("train/", "").replace("eval/", ""): v
                for k, v in metrics.items()
                if not (k.startswith("train/grad_norm") or k.startswith("eval/grad_norm"))
            }
            pbar.set_postfix(**display_metrics)
            update_size = 0 if step == 0 else log_steps
            pbar.update(update_size)
        if log_to_backends and (force_report or (report_steps and report_steps > 0 and step % report_steps == 0)):
            if getattr(self.arguments, "eyvan_tracking_enabled", False):
                self._ensure_eyvan_run()
            self.arguments.log_metrics(metrics=metrics, step=step, axes=merged_axes)
