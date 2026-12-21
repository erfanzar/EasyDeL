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
"""Data loading, preprocessing, sequence packing, batch purification, and training-bucket services."""

from __future__ import annotations

import collections.abc
import itertools
import operator
import typing as tp
from typing import NamedTuple

import grain.python as grain  # pyright: ignore[reportMissingTypeStubs]
import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.data.core.protocols import ShardedDataSource
from easydel.data.sources.hf_wrapper import HFDatasetShardedSource, wrap_hf_dataset
from easydel.infra.sharding import replicated_named_sharding
from easydel.trainers.pose import apply_pose_to_batch, validate_pose_target_max_pos
from easydel.trainers.process_encoder import EncoderProcessor, validate_process_encoder
from easydel.trainers.randomized_yarn import apply_randomized_yarn_to_batch, validate_randomized_yarn_target
from easydel.utils.lazy_import import is_package_available

from ..buckets import (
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
from ..trainer_protocol import TrainerConfigureDataloaderOutput
from ..utils import CollateMapTransform, HFDataSource, ToNumpy, is_numeric_dtype
from . import bt_attr

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.transforms.base import Transform

_logger = get_logger(__name__)

_SOURCE_SHUFFLE_BUFFER_ROWS = 1000
"""Minimum reservoir size (rows) used when shuffling a ``ShardedDataSource`` for training."""


def _log():
    return bt_attr("logger", _logger)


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
        yield from itertools.islice(_iter_sharded_source_from_start(source), start_row, None)
        return

    shard_rows: list[tuple[str, int]] = []
    for shard_name in shard_names:
        try:
            info = source.get_shard_info(shard_name)
        except Exception:
            info = None
        if info is None or info.num_rows is None:
            _log().warning(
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
    """Small wrapper that recreates a fresh iterator on every ``iter(...)`` call."""

    def __init__(
        self,
        factory: tp.Callable[[], collections.abc.Iterator],
        length: int | None = None,
        skip_factory: tp.Callable[[int], collections.abc.Iterator] | None = None,
    ):
        self._factory = factory
        self._length = length
        self._skip_factory = skip_factory

    def __iter__(self):
        return self._factory()

    def __len__(self) -> int:
        if self._length is None:
            raise TypeError(f"{type(self).__name__} has no len()")
        return self._length

    def iter_from_batch(self, num_batches: int):
        """Return an iterator positioned at ``num_batches`` from the start."""
        if self._skip_factory is None:
            raise NotImplementedError(f"{type(self).__name__} does not support seeked iteration")
        return self._skip_factory(max(int(num_batches), 0))


class _ResolvedStepCount(NamedTuple):
    """Result of resolving the number of training/evaluation steps."""

    steps: int
    num_examples: int | None
    num_examples_exact: bool
    source_label: str
    auto_discovered: bool
    auto_clamped: bool


def peek_first_example(dataset: tp.Any) -> tp.Any | None:
    """Retrieve the first example from a dataset without consuming it."""
    if dataset is None:
        return None
    if isinstance(dataset, dict):
        for item in dataset.values():
            return peek_first_example(item)
        return None
    for getter in (
        lambda ds: ds[0],
        lambda ds: next(iter(ds)),
        lambda ds: next(iter(ds.open_shard(ds.shard_names[0]))) if ds.shard_names and ds.open_shard else None,
    ):
        try:
            res = getter(dataset)
            if res is not None:
                return res
        except Exception:
            pass
    return None


def initialize_conversational_flags(trainer: tp.Any, train_dataset: tp.Any, eval_dataset: tp.Any) -> None:
    """Detect whether train and eval datasets use conversational format."""
    from ..prompt_utils import is_conversational

    train_sample = trainer._peek_first_example(train_dataset)
    eval_sample = trainer._peek_first_example(eval_dataset)
    trainer.train_is_conversational = is_conversational(train_sample) if train_sample is not None else False
    trainer.eval_is_conversational = is_conversational(eval_sample) if eval_sample is not None else False


def length_is_exact(candidate: tp.Any) -> bool:
    """Best-effort signal for whether ``len(candidate)`` is an exact count."""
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
        return length_is_exact(nested)
    return True


def sum_known_shard_rows(source: ShardedDataSource | None) -> int | None:
    """Sum ``ShardInfo.num_rows`` when every shard advertises it."""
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


def discover_dataset_num_examples(
    trainer: tp.Any,
    dataset: Dataset | IterableDataset | ShardedDataSource | None,
    *,
    source: ShardedDataSource | None = None,
) -> tuple[int | None, bool, str]:
    """Discover dataset cardinality from the most informative available object."""
    candidates: list[tuple[str, tp.Any]] = []
    if source is not None:
        candidates.append(("sharded_source", source))
    if dataset is not None and dataset is not source:
        candidates.append(("dataset", dataset))

    for label, candidate in candidates:
        try:
            return len(candidate), trainer._length_is_exact(candidate), label
        except (TypeError, AttributeError):
            pass
        if isinstance(candidate, ShardedDataSource):
            total = trainer._sum_known_shard_rows(candidate)
            if total is not None:
                return total, trainer._length_is_exact(candidate), label
    return None, False, "unknown"


def set_dataset_size_metadata(trainer: tp.Any, *, is_train: bool, resolution: _ResolvedStepCount) -> None:
    """Persist resolved dataset/step metadata onto the trainer instance."""
    prefix = "_train" if is_train else "_eval"
    setattr(trainer, f"{prefix}_dataset_num_examples", resolution.num_examples)
    setattr(trainer, f"{prefix}_dataset_num_examples_exact", resolution.num_examples_exact)
    setattr(trainer, f"{prefix}_dataset_size_source_label", resolution.source_label)
    setattr(trainer, f"{prefix}_dataset_steps_auto_discovered", resolution.auto_discovered)
    setattr(trainer, f"{prefix}_dataset_steps_auto_clamped", resolution.auto_clamped)


def resolve_step_count(
    trainer: tp.Any,
    dataset: Dataset | IterableDataset | ShardedDataSource | None,
    *,
    source: ShardedDataSource | None,
    is_train: bool,
    drop_remainder: bool,
) -> _ResolvedStepCount:
    """Resolve configured steps and clamp to discovered dataset capacity when possible."""
    forced_steps = trainer.arguments.max_training_steps if is_train else trainer.arguments.max_evaluation_steps
    num_examples, num_examples_exact, source_label = trainer._discover_dataset_num_examples(dataset, source=source)
    batch_size = trainer.training_batch_size if is_train else trainer.evaluation_batch_size
    num_epochs = trainer.arguments.num_train_epochs if is_train else 1
    if batch_size is None:
        raise ValueError("Batch size must be configured before resolving step count.")

    if num_examples is None:
        fallback_steps = (
            trainer.arguments.per_epoch_training_steps if is_train else trainer.arguments.per_epoch_evaluation_steps
        )
        if forced_steps is None:
            if fallback_steps is None:
                raise ValueError(
                    f"Specify the number of per epoch {'training' if is_train else 'evaluation'} "
                    "steps for a generator/streaming dataset."
                )
            return _ResolvedStepCount(int(fallback_steps) * num_epochs, None, False, "per_epoch_steps", False, False)
        return _ResolvedStepCount(int(forced_steps), None, False, source_label, False, False)

    if batch_size <= 0:
        raise ValueError("Batch size must be > 0.")
    if num_epochs <= 0:
        auto_steps = 0
    else:
        per_epoch = num_examples // batch_size if drop_remainder else (num_examples + batch_size - 1) // batch_size
        steps_per_batch_fn = getattr(trainer, "_optimizer_steps_per_batch", None)
        steps_per_batch = max(1, int(steps_per_batch_fn() or 1)) if is_train and callable(steps_per_batch_fn) else 1
        auto_steps = int(per_epoch * steps_per_batch * num_epochs)

    if forced_steps is None:
        return _ResolvedStepCount(auto_steps, num_examples, num_examples_exact, source_label, True, False)

    resolved_forced_steps = int(forced_steps)
    if resolved_forced_steps > auto_steps:
        flag_name = "max_training_steps" if is_train else "max_evaluation_steps"
        if num_examples_exact:
            _log().warning(
                "Requested %s=%d exceeds the discovered dataset capacity (%d steps from %d examples). Clamping to %d.",
                flag_name,
                resolved_forced_steps,
                auto_steps,
                num_examples,
                auto_steps,
            )
            return _ResolvedStepCount(auto_steps, num_examples, True, source_label, False, True)
        _log().warning(
            "Requested %s=%d exceeds the discovered dataset estimate (%d steps from ~%d examples). "
            "Keeping the configured value because the dataset length is not exact.",
            flag_name,
            resolved_forced_steps,
            auto_steps,
            num_examples,
        )

    return _ResolvedStepCount(resolved_forced_steps, num_examples, num_examples_exact, source_label, False, False)


def to_sharded_source(
    dataset: Dataset | IterableDataset | ShardedDataSource | None,
) -> ShardedDataSource | None:
    """Convert any dataset type to :class:`ShardedDataSource`."""
    if dataset is None or isinstance(dataset, ShardedDataSource):
        return dataset
    return wrap_hf_dataset(dataset)


def dataset_preprocess_workers(trainer: tp.Any) -> int | None:
    """Validate and return the optional process-backed preprocessing worker count."""
    workers = getattr(trainer.arguments, "dataset_num_proc", None)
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


def preprocess_source(trainer: tp.Any, source: ShardedDataSource, transform: Transform) -> ShardedDataSource:
    """Map materialized HF data with configured processes, otherwise retain lazy iteration."""
    workers = trainer._dataset_preprocess_workers()
    if workers is not None and isinstance(source, HFDatasetShardedSource) and not source.is_streaming:
        from datasets import Dataset, Features, Value

        from easydel.data.transforms.source import transform_preserves_row_count

        dataset = source._dataset
        if isinstance(dataset, Dataset):
            variable_rows = not transform_preserves_row_count(transform)

            def map_batch(batch):
                keys = list(batch)
                rows = [dict(zip(keys, values, strict=True)) for values in zip(*(batch[k] for k in keys), strict=True)]
                mapped = list(HFDatasetShardedSource(rows).transform(transform).iter_shards())
                if variable_rows:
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
                    import pickle

                    rows = [pickle.loads(row) for row in batch["_preprocessed_row"]]
                    keys = dict.fromkeys(key for row in rows for key in row)
                    return {key: [row.get(key) for row in rows] for key in keys}

                mapped = mapped.map(decode_batch, batched=True, remove_columns=["_preprocessed_row"])
            name = source.shard_names[0].removesuffix(":0")
            return HFDatasetShardedSource(mapped, name=name)
    return source.transform(transform)


def preprocess_transform_for_source(trainer: tp.Any, source: ShardedDataSource) -> Transform | None:
    """Resolve no-argument trainer preprocess hooks against ``source``."""
    train_source = trainer._train_source
    try:
        trainer._train_source = source
        return trainer._get_preprocess_transform()
    finally:
        trainer._train_source = train_source


def apply_preprocess_transforms(trainer: tp.Any) -> None:
    """Preprocess train/eval independently, then apply optional sequence packing."""
    trainer._dataset_preprocess_workers()
    for attr in ("_train_source", "_eval_source"):
        source = getattr(trainer, attr)
        if source is not None:
            transform = trainer._preprocess_transform_for_source(source)
            if transform is not None:
                setattr(trainer, attr, trainer._preprocess_source(source, transform))

    trainer._unpacked_train_source = trainer._train_source
    if getattr(trainer.arguments, "sequence_packing", False):
        trainer._apply_sequence_packing_to_sources()


def apply_sequence_packing_to_sources(
    trainer: tp.Any,
    *,
    train_enabled: bool = True,
    eval_enabled: bool | None = None,
    strategy: str | None = None,
) -> None:
    """Wrap train/eval sharded sources in ``PackedShardedSource``."""
    if eval_enabled is None:
        eval_enabled = train_enabled
    if train_enabled and trainer._train_source is not None:
        trainer._train_source = trainer._pack_token_source(trainer._train_source, strategy=strategy)
    if eval_enabled and trainer._eval_source is not None:
        trainer._eval_source = trainer._pack_token_source(trainer._eval_source, strategy=strategy)


def pack_token_source(
    trainer: tp.Any,
    source: ShardedDataSource,
    *,
    strategy: str | None = None,
    seq_length: int | None = None,
) -> ShardedDataSource:
    """Return a packed view of a tokenized source unless already packed to ``seq_length``."""
    target_seq_length = (
        int(seq_length) if seq_length is not None else int(getattr(trainer.arguments, "max_length", 0) or 0)
    )
    if type(source).__name__ == "PackedShardedSource":
        current_seq_length = getattr(source, "seq_length", getattr(source, "_seq_length", None))
        if current_seq_length == target_seq_length:
            return source
        inner_source = getattr(source, "_source", None)
        if inner_source is None:
            inner_source = getattr(source, "source", None)
        if inner_source is None:
            return source
        source = inner_source

    from easydel.data.transforms.pack import PackedShardedSource

    if target_seq_length <= 0:
        raise ValueError("`max_length` must be positive when `sequence_packing=True`.")

    pad_token_id = trainer._tokenizer_int_attr("pad_token_id", 0)
    eos_token_id = trainer._tokenizer_int_attr("eos_token_id", pad_token_id)
    if eos_token_id is None:
        _log().warning("No eos_token_id found, using pad_token_id for sequence packing.")
        eos_token_id = pad_token_id

    extra_field_pad_values, extra_field_separator_values = trainer._sequence_packing_extra_fields(source)
    return PackedShardedSource(
        source=source,
        seq_length=target_seq_length,
        eos_token_id=int(eos_token_id),
        pad_token_id=int(pad_token_id),
        strategy=strategy or trainer._sequence_packing_strategy(),
        include_segment_ids=True,
        extra_field_pad_values=extra_field_pad_values,
        extra_field_separator_values=extra_field_separator_values,
        shuffle=False,
    )


def tokenizer_int_attr(trainer: tp.Any, name: str, default: int | None = None) -> int | None:
    """Read an integer tokenizer attribute from tokenizer or nested processor."""
    proc = getattr(trainer, "processing_class", None)
    for candidate in (proc, getattr(proc, "tokenizer", None)):
        value = getattr(candidate, name, None)
        if value is not None:
            return int(value)
    return default


def sequence_packing_strategy(trainer: tp.Any) -> str:
    """Resolve public packing strategy names to ``PackedShardedSource`` names."""
    strategy = getattr(trainer.arguments, "packing_strategy", None)
    return {
        "bfd": "first_fit",
        "bfd_split": "first_fit",
        "wrapped": "greedy",
        "first_fit": "first_fit",
        "greedy": "greedy",
        "pool": "pool",
    }.get(strategy, "first_fit")


def sequence_packing_extra_fields(source: ShardedDataSource) -> tuple[dict[str, int], dict[str, int]]:
    """Detect token-aligned fields that should be packed with ``input_ids``."""
    sample: dict[str, tp.Any] = {}
    try:
        sample = next(iter(source.open_shard(source.shard_names[0])))
    except (StopIteration, IndexError, KeyError, TypeError, AttributeError):
        pass
    pad_values = {
        field: pad
        for field, pad in (("completion_mask", 0), ("assistant_masks", 0), ("labels", -100))
        if field in sample
    }
    return pad_values, dict(pad_values)


def is_pretokenized(trainer: tp.Any) -> bool:
    """Check if the training dataset is already tokenized."""
    if trainer._train_source is None:
        return False
    try:
        sample = next(iter(trainer._train_source.open_shard(trainer._train_source.shard_names[0])))
        return "input_ids" in sample
    except (StopIteration, IndexError):
        return False


def _resolve_pose_image_and_pad_ids(trainer: tp.Any, *, feature: str) -> tuple[int | None, int | None]:
    who = type(trainer._model).__name__
    config = trainer._model.config
    if hasattr(config, "image_token_id"):
        image_token_id = config.image_token_id
    elif hasattr(config, "vision_config"):
        if feature == "pose":
            raise ValueError(
                f"pose.enabled on multimodal {who} but its config exposes no image_token_id to "
                "exclude image documents from PoSE (would corrupt mRoPE)."
            )
        raise ValueError(
            f"randomized_yarn.enabled on multimodal {who} but its config exposes no image_token_id to "
            "exclude image documents (would corrupt mRoPE)."
        )
    else:
        image_token_id = None
    processor = (
        trainer._get_processing_class() if hasattr(trainer, "_get_processing_class") else trainer.processing_class
    )
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    return image_token_id, getattr(tokenizer, "pad_token_id", None)


def setup_pose(trainer: tp.Any) -> tuple[int | None, int | None]:
    """Validate PoSE config against the model RoPE table and resolve image/pad ids."""
    pose = trainer.arguments.pose
    if not pose.enabled:
        return None, None
    config = trainer._model.config
    validate_pose_target_max_pos(
        pose, model_max_freq_pos=config.granted_freq_max_position_embedding, who=type(trainer._model).__name__
    )
    return _resolve_pose_image_and_pad_ids(trainer, feature="pose")


def apply_pose(trainer: tp.Any, batch: tp.Any, step: int) -> tp.Any:
    """Host-side, pre-forward PoSE on a collated batch's ``position_ids``."""
    pose = trainer.arguments.pose
    if not pose.enabled or not isinstance(batch, dict):
        return batch
    if not pose.applies_to_bucket(trainer._bucket_for_step if trainer._has_buckets else None):
        return batch
    return apply_pose_to_batch(
        batch,
        config=pose,
        step=step,
        seed=trainer.arguments.shuffle_seed_train,
        image_token_id=trainer._pose_image_token_id,
        pad_id=trainer._pose_pad_id,
    )


def setup_randomized_yarn(trainer: tp.Any) -> None:
    """Validate ``randomized_yarn`` against the RoPE table and resolve image/pad ids."""
    ryarn = getattr(trainer.arguments, "randomized_yarn", None)
    if ryarn is None or not ryarn.enabled:
        return
    config = trainer._model.config
    validate_randomized_yarn_target(
        ryarn, model_max_freq_pos=config.granted_freq_max_position_embedding, who=type(trainer._model).__name__
    )
    image_token_id, pad_id = _resolve_pose_image_and_pad_ids(trainer, feature="randomized_yarn")
    if image_token_id is not None or hasattr(config, "image_token_id"):
        trainer._pose_image_token_id = image_token_id
    trainer._pose_pad_id = pad_id


def apply_randomized_yarn(trainer: tp.Any, batch: tp.Any, step: int) -> tp.Any:
    """Host-side, pre-forward Randomized YaRN on ``position_ids``."""
    ryarn = getattr(trainer.arguments, "randomized_yarn", None)
    if ryarn is None or not ryarn.enabled or not isinstance(batch, dict):
        return batch
    if not ryarn.applies_to_bucket(trainer._bucket_for_step if trainer._has_buckets else None):
        return batch
    return apply_randomized_yarn_to_batch(
        batch,
        config=ryarn,
        step=step,
        seed=trainer.arguments.shuffle_seed_train,
        image_token_id=trainer._pose_image_token_id,
        pad_id=trainer._pose_pad_id,
    )


def setup_process_encoder(trainer: tp.Any) -> EncoderProcessor | None:
    """Resolve the vision-encoder binding once, at construction."""
    config = getattr(trainer.arguments, "process_encoder", None)
    if config is None or not config.enabled:
        return None
    model = trainer.model_state.model if getattr(trainer, "model_state", None) is not None else trainer.model
    validate_fn = bt_attr("validate_process_encoder", validate_process_encoder)
    processor_cls = bt_attr("EncoderProcessor", EncoderProcessor)
    binding = validate_fn(
        config,
        model,
        trainable_selector=trainer._resolve_trainable_selector(model),
        gradient_accumulation_steps=trainer.arguments.gradient_accumulation_steps,
        mpmd_scheduler=trainer.arguments.mpmd_scheduler,
        bucket_gradient_accumulation_steps=[bucket.gradient_accumulation_steps for bucket in trainer._buckets],
    )
    if binding is None:
        return None
    return processor_cls(None, config, binding=binding)


def apply_process_encoder(trainer: tp.Any, batch: tp.Any, step: int, state: tp.Any = None) -> tp.Any:
    """Host-side, pre-forward vision-encoder processing on a collated batch."""
    del step
    processor = getattr(trainer, "_encoder_processor", None)
    if processor is None:
        return batch
    active_state = state if state is not None else trainer.model_state
    return processor.process(
        batch,
        model=active_state.model,
        bucket_index=trainer._bucket_for_step if trainer._has_buckets else None,
    )


def purify_batch(trainer: tp.Any, batch: dict) -> dict:
    """Remove non-JAX-compatible fields from a batch and normalize integer leaves to int32."""

    def _pad_value_for_batch_key(key: str, array: np.ndarray) -> int | bool | float:
        if key == "labels" or key.endswith("_labels"):
            return -100
        if key in ("assistant_only_mask", "dataset_ids"):
            return -1
        if key == "input_ids" or key.endswith("_input_ids"):
            pad_id = (
                trainer._tokenizer_int_attr("pad_token_id", None) if hasattr(trainer, "_tokenizer_int_attr") else None
            )
            if pad_id is None:
                pad_id = getattr(getattr(trainer, "config", None), "pad_token_id", None)
            return int(pad_id) if pad_id is not None else 0
        if np.issubdtype(array.dtype, np.bool_):
            return False
        return 0

    def _normalize_batch_array(array):
        dtype = getattr(array, "dtype", None)
        if dtype is None:
            return array
        if np.issubdtype(dtype, np.integer) and not np.issubdtype(dtype, np.bool_):
            return array.astype(jnp.int32) if isinstance(array, jax.Array) else array.astype(np.int32, copy=False)
        return array

    if isinstance(batch, (list, tuple)) and len(batch) > 0 and isinstance(batch[0], dict):
        collated = {}
        for key in batch[0].keys():
            values = [example.get(key) for example in batch]
            if any(v is None for v in values):
                continue
            try:
                arrays = [np.asarray(v) for v in values]
                if all(arr.shape == arrays[0].shape for arr in arrays):
                    collated[key] = _normalize_batch_array(np.stack(arrays))
                elif all(arr.ndim == 1 for arr in arrays):
                    max_len = max(len(arr) for arr in arrays)
                    pad_value = _pad_value_for_batch_key(key, arrays[0])
                    padded = [
                        np.pad(arr, (0, max_len - len(arr)), constant_values=pad_value) if len(arr) < max_len else arr
                        for arr in arrays
                    ]
                    collated[key] = _normalize_batch_array(np.stack(padded))
            except (ValueError, TypeError):
                pass
        batch = collated

    purified = {}
    log = _log()
    for key, value in batch.items():
        if isinstance(value, (np.ndarray, jax.Array)):
            dtype = getattr(value, "dtype", None)
            if dtype is not None and is_numeric_dtype(dtype):
                purified[key] = value if np.dtype(dtype) == np.bool_ else _normalize_batch_array(value)
            else:
                log.warn_once(f"_purify_batch dropped batch key {key!r} with non-numeric dtype {dtype}.")
        elif isinstance(value, (list, tuple)):
            try:
                arr = np.asarray(value)
                if is_numeric_dtype(arr.dtype):
                    purified[key] = _normalize_batch_array(arr)
            except (ValueError, TypeError):
                pass
    return purified


def get_next_batch(trainer: tp.Any, data_iter, dataloader):
    """Get next batch from iterator, reinitializing if needed and popping excluded IDs."""
    try:
        batch = next(data_iter)
    except (StopIteration, IndexError):
        trainer._close_iterator(data_iter)
        data_iter = iter(dataloader)
        try:
            batch = next(data_iter)
        except StopIteration as exc:
            trainer._close_iterator(data_iter)
            raise RuntimeError("Dataloader is empty and cannot provide batches.") from exc

    ids_to_pop = tuple(trainer.arguments.ids_to_pop_from_dataset or ())
    if ids_to_pop:
        if isinstance(batch, collections.abc.MutableMapping):
            for id_to_pop in ids_to_pop:
                batch.pop(id_to_pop, None)
        elif isinstance(batch, list | tuple):
            batch = [
                {k: v for k, v in ex.items() if k not in ids_to_pop} if isinstance(ex, collections.abc.Mapping) else ex
                for ex in batch
            ]
    return batch, data_iter


def fast_forward_batches(trainer: tp.Any, data_iter, dataloader, num_batches: int):
    """Advance an iterator by discarding a fixed number of batches."""
    num_batches = max(int(num_batches), 0)
    log = _log()
    if num_batches > 10_000:
        log.warning(f"Fast-forwarding dataloader by {num_batches} batches. This may take a while for large step counts.")
    if num_batches == 0:
        return data_iter
    iter_from_batch = getattr(dataloader, "iter_from_batch", None)
    if callable(iter_from_batch):
        log.info(
            f"Seeking dataloader to resume at batch offset {num_batches}; skipped batches will not be materialized."
        )
        try:
            new_iter = iter_from_batch(num_batches)
            if new_iter is not data_iter:
                trainer._close_iterator(data_iter)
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
        trainer._close_iterator(data_iter)
        data_iter = iter(dataloader)
        try:
            next(data_iter)
        except StopIteration as exc:
            trainer._close_iterator(data_iter)
            raise RuntimeError("Dataloader is empty and cannot be fast-forwarded.") from exc
        remaining -= 1
    return data_iter


def create_dataloader_from_source(
    trainer: tp.Any,
    source: ShardedDataSource,
    batch_size: int,
    is_train: bool = True,
    shuffle: bool = False,
    num_epochs: int = 1,
    drop_remainder: bool = True,
    skip_batches: int = 0,
) -> collections.abc.Iterator:
    """Create dataloader iterator from :class:`ShardedDataSource`."""
    remaining_batches = max(int(skip_batches), 0)
    epoch_rows = (
        trainer._sum_known_shard_rows(source)
        if remaining_batches and source.delivers_all_metadata_rows and trainer._length_is_exact(source)
        else None
    )
    epoch_batches = (
        (epoch_rows // batch_size if drop_remainder else (epoch_rows + batch_size - 1) // batch_size)
        if epoch_rows is not None
        else None
    )
    base_seed = int(trainer.arguments.shuffle_seed_train or 0) if is_train and shuffle else 0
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


def _make_source_reiterable_loader(
    trainer: tp.Any,
    *,
    source: ShardedDataSource,
    is_train: bool,
    length: int,
) -> _ReiterableDataLoader:
    if is_train:
        return _ReiterableDataLoader(
            factory=lambda: trainer._create_dataloader_from_source(
                source=source,
                batch_size=trainer.training_batch_size,
                is_train=True,
                shuffle=trainer.arguments.shuffle_train_dataset,
                num_epochs=trainer.arguments.num_train_epochs,
                drop_remainder=True,
            ),
            skip_factory=lambda num_batches: trainer._create_dataloader_from_source(
                source=source,
                batch_size=trainer.training_batch_size,
                is_train=True,
                shuffle=trainer.arguments.shuffle_train_dataset,
                num_epochs=trainer.arguments.num_train_epochs,
                drop_remainder=True,
                skip_batches=num_batches,
            ),
            length=length,
        )
    return _ReiterableDataLoader(
        factory=lambda: trainer._create_dataloader_from_source(
            source=source,
            batch_size=trainer.evaluation_batch_size,
            is_train=False,
            shuffle=False,
            num_epochs=1,
            drop_remainder=True,
        ),
        length=length,
    )


def create_grain_dataloader_for_dataset(
    trainer: tp.Any,
    dataset: Dataset | IterableDataset,
    is_train: bool,
) -> grain.DataLoader:
    """Create a Grain DataLoader from a Hugging Face Dataset."""
    batch_size = trainer.training_batch_size if is_train else trainer.evaluation_batch_size
    shuffle = trainer.arguments.shuffle_train_dataset if is_train else False
    num_epochs = trainer.arguments.num_train_epochs if is_train else 1
    shard_options = grain.ShardOptions(
        shard_index=trainer.arguments.grain_shard_index or 0,
        shard_count=trainer.arguments.grain_shard_count or 1,
        drop_remainder=True,
    )
    from datasets import IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    if is_train and hasattr(trainer, "model_state") and trainer.model_state is not None:
        current_step = int(jax.device_get(trainer.model_state.step))
        if current_step > 0:
            _log().info(f"Note: Grain dataloader will start fresh, but model continues from step {current_step}")

    data_source = (
        HFDataSource(dataset=dataset, shard_options=shard_options, num_threads=1)
        if isinstance(dataset, IterableDataset)
        else grain.MapDataset.source(dataset)
    )
    sampler = grain.IndexSampler(
        num_records=len(data_source),
        shard_options=shard_options,
        seed=trainer.arguments.shuffle_seed_train if is_train else 0,
        num_epochs=num_epochs,
        shuffle=shuffle,
    )
    collate_fn = trainer.create_grain_collect_function(
        max_sequence_length=trainer.arguments.max_length,
        truncation_mode=trainer.arguments.truncation_mode,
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


def configure_eval_dataloader(trainer: tp.Any) -> tuple[tp.Any, int]:
    """Configure only the evaluation dataloader without touching ``dataset_train``."""
    if trainer.dataset_eval is None or not trainer.arguments.do_eval:
        return None, 0
    eval_resolution = trainer._resolve_step_count(
        trainer.dataset_eval, source=trainer._eval_source, is_train=False, drop_remainder=True
    )
    trainer._set_dataset_size_metadata(is_train=False, resolution=eval_resolution)
    max_evaluation_steps = eval_resolution.steps
    if trainer._eval_source is not None:
        dataloader_eval = _make_source_reiterable_loader(
            trainer, source=trainer._eval_source, is_train=False, length=max_evaluation_steps
        )
    else:
        dataloader_eval = trainer._create_grain_dataloader_for_dataset(trainer.dataset_eval, is_train=False)
    return dataloader_eval, max_evaluation_steps


def configure_grain_dataloader(trainer: tp.Any) -> TrainerConfigureDataloaderOutput:
    """Configure Grain dataloaders for training and evaluation."""
    train_resolution = trainer._resolve_step_count(
        trainer.dataset_train, source=trainer._train_source, is_train=True, drop_remainder=True
    )
    trainer._set_dataset_size_metadata(is_train=True, resolution=train_resolution)
    max_training_steps = train_resolution.steps
    if trainer._train_source is not None:
        dataloader_train = _make_source_reiterable_loader(
            trainer, source=trainer._train_source, is_train=True, length=max_training_steps
        )
    else:
        dataloader_train = trainer._create_grain_dataloader_for_dataset(trainer.dataset_train, is_train=True)
    dataloader_eval, max_evaluation_steps = trainer._configure_eval_dataloader()
    return TrainerConfigureDataloaderOutput(
        dataloader_train=dataloader_train,
        max_training_steps=max_training_steps,
        dataloader_eval=dataloader_eval,
        max_evaluation_steps=max_evaluation_steps,
    )


def configure_tfds_dataloader(trainer: tp.Any) -> TrainerConfigureDataloaderOutput:
    """Configure TensorFlow Dataset dataloaders for training and evaluation."""
    pkg_check = bt_attr("is_package_available", is_package_available)
    if not pkg_check("tensorflow"):
        raise ImportError("Please install `tensorflow` to use the `tensorflow-datasets` conversion.")
    import tensorflow as tf  # type: ignore

    log = _log()
    try:
        tf.config.set_visible_devices([], "GPU")
        for device in tf.config.get_visible_devices():
            if device.device_type == "GPU":
                log.warning("TensorFlow may be hogging GPU memory.")
                break
    except RuntimeError as e:
        log.error(f"Failed to disable GPU devices: {e}")

    def to_tf_dataloader(dataset: Dataset | IterableDataset, is_train: bool) -> collections.abc.Iterator[np.ndarray]:
        batch_size = trainer.training_batch_size if is_train else trainer.evaluation_batch_size
        epochs = trainer.arguments.num_train_epochs if is_train else 1
        if hasattr(dataset, "__len__"):
            return (
                dataset.to_tf_dataset(
                    collate_fn=trainer.create_tfds_collect_function(
                        max_sequence_length=trainer.arguments.max_length,
                        truncation_mode=trainer.arguments.truncation_mode,
                    ),
                    batch_size=batch_size,
                    drop_remainder=True,
                    shuffle=is_train and trainer.arguments.shuffle_train_dataset,
                    num_workers=trainer.arguments.dataloader_num_workers,
                )
                .repeat(epochs)
                .prefetch(tf.data.AUTOTUNE)
                .as_numpy_iterator()
            )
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
                        shape=vals.shape[1:] if len(vals.shape) > 1 and vals.shape[0] == 1 else vals.shape,
                        dtype=tf_data_mapping[str(vals.dtype)],
                    )
                    for col, vals in next(iter(dataset)).items()
                    if hasattr(vals, "shape")
                },
            )
            .repeat(epochs)
            .batch(batch_size, drop_remainder=False)
            .prefetch(tf.data.AUTOTUNE)
            .as_numpy_iterator()
        )

    train_resolution = trainer._resolve_step_count(
        trainer.dataset_train,
        source=trainer._train_source,
        is_train=True,
        drop_remainder=trainer._train_source is not None or hasattr(trainer.dataset_train, "__len__"),
    )
    trainer._set_dataset_size_metadata(is_train=True, resolution=train_resolution)
    max_training_steps = train_resolution.steps
    dataloader_train = (
        _make_source_reiterable_loader(trainer, source=trainer._train_source, is_train=True, length=max_training_steps)
        if trainer._train_source is not None
        else _ReiterableDataLoader(
            factory=lambda: to_tf_dataloader(trainer.dataset_train, is_train=True), length=max_training_steps
        )
    )

    if trainer.dataset_eval is not None and trainer.arguments.do_eval:
        eval_resolution = trainer._resolve_step_count(
            trainer.dataset_eval,
            source=trainer._eval_source,
            is_train=False,
            drop_remainder=trainer._eval_source is not None or hasattr(trainer.dataset_eval, "__len__"),
        )
        trainer._set_dataset_size_metadata(is_train=False, resolution=eval_resolution)
        max_evaluation_steps = eval_resolution.steps
        dataloader_eval = (
            _make_source_reiterable_loader(
                trainer, source=trainer._eval_source, is_train=False, length=max_evaluation_steps
            )
            if trainer._eval_source is not None
            else _ReiterableDataLoader(
                factory=lambda: to_tf_dataloader(trainer.dataset_eval, is_train=False), length=max_evaluation_steps
            )
        )
    else:
        dataloader_eval, max_evaluation_steps = None, 0

    return TrainerConfigureDataloaderOutput(
        dataloader_train=dataloader_train,
        max_training_steps=max_training_steps,
        dataloader_eval=dataloader_eval,
        max_evaluation_steps=max_evaluation_steps,
    )


def configure_grain_lane_dataloader(trainer: tp.Any) -> TrainerConfigureDataloaderOutput:
    """Build the random-access parquet or ArrayRecord training lane."""
    from ..data_lanes import configure_arrayrecord_lane, configure_parquetra_lane

    if trainer.arguments.parquetra_train_datasets:
        loader, steps = configure_parquetra_lane(trainer)
        label = "parquetra"
    else:
        loader, steps = configure_arrayrecord_lane(trainer)
        label = "arrayrecord"
    trainer._set_dataset_size_metadata(
        is_train=True,
        resolution=_ResolvedStepCount(int(steps), None, False, label, False, False),
    )
    dataloader_eval, max_evaluation_steps = (
        trainer._configure_eval_dataloader()
        if trainer.dataset_eval is not None and trainer.arguments.do_eval
        else (None, 0)
    )
    return TrainerConfigureDataloaderOutput(
        dataloader_train=loader,
        max_training_steps=int(steps),
        dataloader_eval=dataloader_eval,
        max_evaluation_steps=max_evaluation_steps,
    )


def save_data_lane_state(trainer: tp.Any, checkpoint_dir: str, step: int) -> None:
    """Persist the packed-lane cursor for ``step`` next to a checkpoint (one file per host)."""
    from ..data_lanes import PackedParquetLoader, write_lane_cursor

    loader = getattr(trainer, "dataloader_train", None)
    if not isinstance(loader, PackedParquetLoader):
        return
    cursor = loader.cursor_at(int(step))
    log = _log()
    if cursor is None:
        log.warning(
            "packed lane: no cursor recorded for step %d; a resume from this checkpoint will use the "
            "seed-shifted stream.",
            step,
        )
        return
    try:
        write_lane_cursor(checkpoint_dir, jax.process_index(), cursor)
    except Exception as exc:
        log.warning(f"packed lane: failed to write the data cursor into {checkpoint_dir}: {exc}")


# ---------------------------------------------------------------------------
# Training-bucket & config-override graphdef services
# ---------------------------------------------------------------------------


def _rule_probe_steps(rule: BucketRule, start: int = 0) -> set[int]:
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
            probes.update(_rule_probe_steps(sub_rule, start=seg_start))
    return {p for p in probes if p >= 0}


def configure_buckets(trainer: tp.Any) -> None:
    """Build per-bucket model variants (graphdefs) and dataloaders."""
    if not trainer._has_buckets:
        trainer._runtime_trace("_configure_buckets.skipped", reason="no buckets")
        return

    log = _log()
    if trainer._resumed_from_checkpoint:
        log.warning(
            "Training buckets are enabled and training is resuming from a checkpoint. "
            "Per-bucket dataloaders restart from batch 0 on resume (the global step "
            "counter and optimizer state are restored correctly, but each bucket's "
            "data position is not). This is a known v1 limitation."
        )

    n_buckets = len(trainer._buckets)
    rule = trainer._bucket_rule
    probe_steps = {0} | _rule_probe_steps(rule)
    probe_steps.add(max(probe_steps) + 1)
    probe_steps.add(10**9)
    for probe_step in sorted(probe_steps):
        sel = rule.select(probe_step)
        if not (0 <= sel < n_buckets):
            raise ValueError(
                f"bucket_rule.select({probe_step}) returned {sel}, which is out of "
                f"range for {n_buckets} bucket(s) [0, {n_buckets - 1}]."
            )

    with trainer.timer("configure buckets"):
        base_model = trainer.model_state.model
        base_struct = jax.tree_util.tree_structure(trainer.model_state.graphstate)
        for i, bucket in enumerate(trainer._buckets):
            cfg_i = resolve_bucket_config(base_model.config, bucket)
            module_i = trainer._build_variant_module(
                base_model=base_model,
                config=cfg_i,
                eval_mode=bool(getattr(trainer.arguments, "disable_dropout", False)),
            )
            gdef_i, gstate_i, _ = module_i.split_module(trainable_selector=trainer._resolve_trainable_selector(module_i))
            if jax.tree_util.tree_structure(gstate_i) != base_struct:
                raise ValueError(
                    f"Bucket {bucket.name!r} (index {i}) changes the parameter structure; "
                    "only structure-preserving config overrides (e.g. attn_mechanism) are allowed per bucket."
                )
            trainer._bucket_graphdefs[i] = gdef_i

            should_pack_train = (
                bool(trainer._should_pack_split(is_eval=False))
                if callable(getattr(trainer, "_should_pack_split", None))
                else bool(
                    getattr(trainer.arguments, "sequence_packing", False)
                    or getattr(trainer.arguments, "packing", False)
                    or getattr(trainer.arguments, "padding_free", False)
                )
            )
            if i < len(trainer._bucket_sources):
                source = trainer._prepare_bucket_source(trainer._bucket_sources[i], bucket=bucket)
            elif (
                should_pack_train
                and getattr(trainer, "_unpacked_train_source", None) is not None
                and int(bucket.max_length) != int(getattr(trainer.arguments, "max_length", 0) or 0)
            ):
                source = trainer._pack_token_source(trainer._unpacked_train_source, seq_length=int(bucket.max_length))
            else:
                source = trainer._train_source
            loader, collator_i = trainer._build_bucket_loader(bucket=bucket, source=source)
            trainer._bucket_loaders[i] = loader
            trainer._bucket_collators[i] = collator_i
            trainer._close_iterator(trainer._bucket_iters.get(i))
            trainer._bucket_iters[i] = iter(loader)
            log.info(
                "Configured bucket %d %r: max_length=%d, dataloader=%s.",
                i,
                bucket.name,
                bucket.max_length,
                type(loader).__name__,
            )
    trainer.timer.log("configure buckets")
    trainer._runtime_trace("_configure_buckets.done", num_buckets=len(trainer._buckets))


def build_variant_module(*, base_model, config, eval_mode: bool = False):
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
            lora_a_val = getattr(getattr(live_lora, "lora_a", None), "value", getattr(live_lora, "lora_a", None))
            lora_b_val = getattr(getattr(live_lora, "lora_b", None), "value", getattr(live_lora, "lora_b", None))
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
            if (
                getattr(live_lora, "has_alpha", False) if hasattr(live_lora, "has_alpha") else True
            ) and alpha is not None:
                lora_kwargs["alpha"] = alpha
            set_module_from_path(
                model=module,
                path=path,
                new_value=wrapper_cls(int(d_in), int(rank), int(d_out), **lora_kwargs),
            )
    if eval_mode:
        module.eval()
    return module


def build_config_override_graphdef(
    trainer: tp.Any,
    *,
    model,
    overrides: dict[str, tp.Any],
    reference_graphstate,
    trainable_selector,
    label: str,
    eval_mode: bool = False,
):
    """Build a structure-matched graphdef variant of ``model`` from config overrides."""
    cfg = apply_config_overrides(model.config, overrides, label=label)
    should_eval = bool(eval_mode or getattr(trainer.arguments, "disable_dropout", False))
    module = trainer._build_variant_module(base_model=model, config=cfg, eval_mode=should_eval)
    graphdef, graphstate, _ = module.split_module(trainable_selector=trainable_selector)
    if jax.tree_util.tree_structure(graphstate) != jax.tree_util.tree_structure(reference_graphstate):
        raise ValueError(
            f"{label}: overrides {overrides!r} change the parameter structure; only "
            "structure-preserving config overrides (e.g. attn_mechanism) are allowed."
        )
    return graphdef


def configure_eval_config_override(trainer: tp.Any) -> None:
    """Build the eval-only graphdef from ``arguments.eval_config_overrides``."""
    overrides = getattr(trainer.arguments, "eval_config_overrides", None)
    if not overrides:
        trainer._eval_graphdef = None
        trainer._runtime_trace("_configure_eval_config_override.skipped", reason="no overrides")
        return
    trainer._eval_graphdef = trainer._build_config_override_graphdef(
        model=trainer.model_state.model,
        overrides=overrides,
        reference_graphstate=trainer.model_state.graphstate,
        trainable_selector=trainer._resolve_trainable_selector(trainer.model_state.model),
        label="eval_config_overrides",
        eval_mode=True,
    )
    _log().info("Evaluation config override active: %s (dedicated eval graphdef built).", overrides)
    trainer._runtime_trace("_configure_eval_config_override.done", overrides=tuple(overrides.keys()))


def prepare_bucket_source(
    trainer: tp.Any,
    source: ShardedDataSource | None,
    bucket: TrainingBucket | None = None,
) -> ShardedDataSource | None:
    """Wrap a bucket's raw source with the trainer's preprocess transform and optional packing."""
    sharded = trainer._to_sharded_source(source) if not isinstance(source, ShardedDataSource) else source
    if sharded is None:
        return None
    transform = trainer._get_bucket_preprocess_transform(sharded, bucket)
    if transform is not None:
        sharded = trainer._preprocess_source(sharded, transform)
    if getattr(trainer.arguments, "sequence_packing", False) and bucket is not None:
        sharded = trainer._pack_token_source(sharded, seq_length=int(bucket.max_length))
    return sharded


def get_bucket_preprocess_transform(
    trainer: tp.Any,
    source: ShardedDataSource,
    bucket: TrainingBucket | None = None,
) -> Transform | None:
    """Resolve the preprocess transform for a single bucket source."""
    orig_max_length = getattr(trainer.arguments, "max_length", None)
    override_max_length = bucket is not None and orig_max_length != int(bucket.max_length)
    try:
        if override_max_length:
            trainer.arguments.max_length = int(bucket.max_length)
        return trainer._preprocess_transform_for_source(source)
    finally:
        if override_max_length:
            trainer.arguments.max_length = orig_max_length


def resolve_bucket_step_args(trainer: tp.Any, i: int) -> tuple[tuple, tuple]:
    """Resolve ``(extra_args, static_args)`` for bucket ``i``'s compiled step."""
    bucket = trainer._buckets[i]
    gacc_i = (
        bucket.gradient_accumulation_steps
        if bucket.gradient_accumulation_steps is not None
        else trainer.arguments.gradient_accumulation_steps
    )
    loss_i = bucket.loss_config if bucket.loss_config is not None else trainer.arguments.loss_config
    pspec_i = (
        bucket.step_partition_spec if bucket.step_partition_spec is not None else trainer.arguments.step_partition_spec
    )
    return (), (loss_i, trainer.scheduler, pspec_i, gacc_i)


def bucket_step_compile_kwargs(trainer: tp.Any, i: int) -> dict[str, tp.Any]:
    """Return ``compile_trainer_step`` kwargs for bucket ``i``."""
    rep_sharding = bt_attr("replicated_named_sharding", replicated_named_sharding)
    empty_sharding = rep_sharding(trainer.model.mesh)
    state_shardings = trainer.state_shardings
    bucket_graphdef = trainer._bucket_graphdefs.get(i)
    if bucket_graphdef is not None and hasattr(state_shardings, "replace"):
        state_shardings = state_shardings.replace(graphdef=bucket_graphdef)
    return {
        "static_argnums": trainer._bucket_static_argnums,
        "in_shardings": (state_shardings, empty_sharding),
        "out_shardings": (state_shardings, empty_sharding),
        "donate_argnums": (0,),
        "schedule": trainer.arguments.mpmd_scheduler,
        "arguments": trainer.arguments,
        "mesh": trainer.mesh,
    }


def compile_bucket_step_functions(trainer: tp.Any) -> None:
    """Compile one training-step function per bucket."""
    if not trainer._has_buckets:
        return
    for i in range(len(trainer._buckets)):
        extra_i, static_i = trainer._resolve_bucket_step_args(i)
        trainer._bucket_extra_args[i] = extra_i
        trainer._bucket_static_args[i] = static_i
        trainer._bucket_step_fns[i] = trainer._compile_one_bucket_step(i)
    trainer._runtime_trace("_compile_bucket_step_functions.done", num_buckets=len(trainer._buckets))


def build_bucket_loader(
    trainer: tp.Any,
    bucket: TrainingBucket,
    source: ShardedDataSource | Dataset | IterableDataset | None,
) -> tuple[_ReiterableDataLoader, tp.Callable]:
    """Build a reusable dataloader + collator for one bucket."""
    sharded = trainer._to_sharded_source(source) if not isinstance(source, ShardedDataSource) else source
    batch_size = bucket.total_batch_size if bucket.total_batch_size is not None else trainer.training_batch_size
    inner_collator = trainer.create_grain_collect_function(
        max_sequence_length=bucket.max_length,
        truncation_mode=trainer.arguments.truncation_mode,
    )
    expected_len = int(bucket.max_length)
    bucket_name = bucket.name

    def _stacked(value):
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
                f"Bucket {bucket_name!r}: dataloader produced an empty batch - the bucket's data "
                "source yielded no rows (exhausted, or its row iteration is failing upstream)."
            )
        if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict) and not batch[0]:
            raise ValueError(
                f"Bucket {bucket_name!r}: dataloader rows are EMPTY dicts - the source's columns were "
                f"stripped upstream. raw rows sample: {repr(rows[:2])[:500]!s}"
            )
        if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict):
            batch = {key: [row[key] for row in batch] for key in batch[0]}
        if isinstance(batch, dict):
            batch = {key: _stacked(value) for key, value in batch.items()}
        ids = batch.get("input_ids") if isinstance(batch, dict) else None
        if isinstance(batch, dict) and ids is None:
            raise ValueError(
                f"Bucket {bucket_name!r}: collated batch has no 'input_ids' (keys={sorted(batch.keys())[:8]}) - "
                f"the bucket's dataset is not tokenized/packed. raw rows sample: {repr(rows[:1])[:600]!s}"
            )
        if ids is not None and hasattr(ids, "shape") and len(ids.shape) >= 2 and int(ids.shape[-1]) != expected_len:
            raise ValueError(
                f"Bucket {bucket_name!r}: collated sequence length {int(ids.shape[-1])} != bucket "
                f"max_length {expected_len}. This trainer flavor's collator does not repack to the "
                "bucket length - provide a bucket dataset pre-packed/padded to the bucket's max_length."
            )
        return batch

    num_epochs = trainer.arguments.num_train_epochs
    shuffle = trainer.arguments.shuffle_train_dataset

    def _factory():
        loader = trainer._create_dataloader_from_source(
            source=sharded,
            batch_size=batch_size,
            is_train=True,
            shuffle=shuffle,
            num_epochs=num_epochs,
            drop_remainder=True,
        )
        if bool(getattr(trainer.arguments, "dataloader_prefetch", False)):
            from easydel.data.execution.loader import PrefetchIterator

            return PrefetchIterator(loader, buffer_size=2)
        return loader

    chosen_collator = bucket.data_collator if bucket.data_collator is not None else bucket_collator
    return _ReiterableDataLoader(factory=_factory, length=trainer.max_training_steps), chosen_collator
