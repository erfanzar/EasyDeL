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
"""Top-level :class:`TrainingArguments` dataclass and supporting helpers.

This module defines the configuration surface shared by every concrete
EasyDeL trainer.  ``TrainingArguments`` exposes hyperparameters for the
optimizer, scheduler, sharding, dataloaders, logging/checkpointing,
generation and benchmarking, plus utility methods to construct an
optimizer/scheduler pair and resolve save directories.

Subclassed configs (DPO, GRPO, SFT, ...) extend this base with
algorithm-specific knobs while reusing the shared serialization,
checkpoint-resume, and W&B-init plumbing.
"""

from __future__ import annotations

import ast
import collections.abc
import datetime
import functools
import json
import os
import re
import traceback
import types
import typing as tp
import warnings
import weakref
from copy import deepcopy
from dataclasses import InitVar, dataclass, field, fields

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.optimizers import OptimizerFactory, SchedulerConfig
from eformer.paths import ePath, ePathLike
from jax.sharding import PartitionSpec
from optax import GradientTransformation  # pyright: ignore[reportMissingTypeStubs]
from spectrax.serialization import Checkpointer

from easydel.infra.elarge.benchmarking import normalize_benchmark_configs
from easydel.infra.elarge.types import BenchmarkConfig
from easydel.infra.errors import EasyDeLTimerError
from easydel.infra.etils import (
    AVAILABLE_OPTIMIZERS,
    AVAILABLE_SCHEDULERS,
    AVAILABLE_SPARSE_MODULE_TYPES,
    EasyDeLOptimizers,
    EasyDeLSchedulers,
    MpMdSchedulers,
)
from easydel.infra.loss_utils import LossConfig
from easydel.trainers.pose import PoSEConfig
from easydel.trainers.process_encoder import ProcessEncoderConfig
from easydel.trainers.randomized_yarn import RandomizedYaRNConfig
from easydel.utils import Registry
from easydel.utils.compiling_utils import hash_fn
from easydel.utils.eyvan_helpers import (
    is_eyvan_auto_track_enabled as is_eyvan_auto_track_enabled,
)
from easydel.utils.eyvan_helpers import (
    set_eyvan_auto_track_enabled as set_eyvan_auto_track_enabled,
)

from .eyvan_tracker import EyvanTracker, histogram_tuple_to_samples, trainer_logging_config
from .metrics import LogWatcher, MetricsHistogram, compute_weight_stats, run_watchers
from .training_utils import (
    AFFINE_SUPPORTED_BITS as AFFINE_SUPPORTED_BITS,
)
from .training_utils import (
    FIXED_QUANTIZATION_BITS_BY_MODE as FIXED_QUANTIZATION_BITS_BY_MODE,
)
from .training_utils import (
    QuantizationMode as QuantizationMode,
)
from .training_utils import (
    validate_quantization_bits,
)
from .utils import JaxDistributedConfig

try:
    import wandb
except ImportError:
    wandb = None

from easydel.utils.helpers import SummaryWriter

if tp.TYPE_CHECKING:
    from jax import Array
    from torch import Tensor
else:
    Array, Tensor = [tp.Any] * 2


MetricsType = dict[str, float | list | tuple | np.ndarray | Array | Tensor | None]
logger = get_logger(__name__)

STE_QAT_QUANTIZATION_MODES: tuple[QuantizationMode, ...] = tp.get_args(QuantizationMode)
STE_QAT_QUANTIZATION_MODES_DOC = ", ".join(f"'{mode}'" for mode in STE_QAT_QUANTIZATION_MODES)


def get_safe_arr(xs):
    """Convert single-element arrays to Python scalars for safe logging.

    Args:
        xs: Value to normalize. Can be a numpy/JAX array or scalar.

    Returns:
        Python scalar if input is a size-1 array, otherwise the original value.
    """
    if isinstance(xs, np.ndarray | np.generic | jax.Array):
        if xs.size == 1:  # Only try .item() on size-1 arrays
            return xs.item()
        return xs
    return xs


def _is_dtype_like(value: tp.Any) -> bool:
    """Return True for numpy/JAX dtype objects and scalar dtype classes (e.g. ``jnp.bfloat16``)."""
    if isinstance(value, np.dtype):
        return True
    if isinstance(value, type):
        if issubclass(value, np.generic):
            return True
        if isinstance(getattr(value, "dtype", None), np.dtype):
            return True
    return False


def _parse_dtype(value: tp.Any) -> tp.Any:
    """Normalize a serialized or string dtype representation back to a JAX dtype."""
    if value is None or _is_dtype_like(value):
        return value
    if isinstance(value, str):
        token = value.strip()
        if not token:
            return None
        if token.startswith("<class '") and token.endswith("'>"):
            token = token[len("<class '") : -len("'>")].rsplit(".", 1)[-1]
        resolved = getattr(jnp, token, None)
        if resolved is not None and _is_dtype_like(resolved):
            return resolved
        try:
            return jnp.dtype(token)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid dtype specified: {value!r}") from exc
    return value


def _is_real_number(value: tp.Any) -> bool:
    """Return True for real numeric scalars, explicitly excluding booleans."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _is_real_int(value: tp.Any) -> bool:
    """Return True for integer scalars, explicitly excluding booleans."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _expects_tuple_type(field_type: tp.Any) -> bool:
    """Return whether a type annotation is a tuple or an optional/union tuple (and not a list)."""
    if field_type is None:
        return False
    origin = tp.get_origin(field_type)
    if origin is tuple or field_type is tuple:
        return True
    if origin in (tp.Union, types.UnionType):
        args = [arg for arg in tp.get_args(field_type) if arg is not type(None)]
        has_tuple = any(tp.get_origin(arg) is tuple or arg is tuple for arg in args)
        has_list = any(tp.get_origin(arg) is list or arg is list for arg in args)
        return has_tuple and not has_list
    return False


def _close_summary_writer(writer: tp.Any) -> None:
    """Flush and close a TensorBoard SummaryWriter safely."""
    if writer is None:
        return
    try:
        if hasattr(writer, "flush"):
            writer.flush()
    except Exception:
        pass
    try:
        if hasattr(writer, "close"):
            writer.close()
    except Exception:
        pass


def _normalize_partition_spec_entry(value: tp.Any) -> tp.Any:
    """Recursively convert lists to tuples within a partition spec entry.

    Args:
        value: A partition spec entry that may contain nested lists or tuples.

    Returns:
        The entry with all lists converted to tuples, preserving other types as-is.
    """
    if isinstance(value, list):
        return tuple(_normalize_partition_spec_entry(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_normalize_partition_spec_entry(item) for item in value)
    return value


_PARTITION_SPEC_REPR_PREFIXES: tuple[str, ...] = ("PartitionSpec(", "P(")


def _parse_partition_spec(value: tp.Any) -> PartitionSpec:
    """Parse a value into a JAX PartitionSpec.

    Handles PartitionSpec instances, None, string representations (both
    ``"PartitionSpec(...)"`` and the JAX 0.10+ ``"P(...)"`` repr), and
    list/tuple inputs.

    Args:
        value: The value to parse. Can be a PartitionSpec, None, a string
            representation, or a list/tuple of axis names.

    Returns:
        A PartitionSpec constructed from the parsed value.

    Raises:
        ValueError: If a string value cannot be parsed into a valid spec.
    """
    if isinstance(value, PartitionSpec):
        return value
    if value is None:
        return PartitionSpec()

    parsed = value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return PartitionSpec()
        prefix = next((p for p in _PARTITION_SPEC_REPR_PREFIXES if stripped.startswith(p)), None)
        try:
            if prefix is not None and stripped.endswith(")"):
                inner = stripped[len(prefix) : -1].strip()
                parsed = [] if not inner else ast.literal_eval(f"[{inner}]")
            else:
                parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid `step_partition_spec` value: {value!r}") from exc

    if isinstance(parsed, PartitionSpec):
        return parsed
    if isinstance(parsed, (list, tuple)):
        return PartitionSpec(*tuple(_normalize_partition_spec_entry(item) for item in parsed))
    return PartitionSpec(_normalize_partition_spec_entry(parsed))


_REMOVED_TRAINING_ARGS: dict[str, str] = {
    "use_esurge_generation": "trainers always generate through eSurge",
}
"""Fields that saved configs may still carry, with why each was removed; loading drops them."""


def _apply_training_args_legacy_aliases(data: dict[str, tp.Any]) -> dict[str, tp.Any]:
    """Rewrite deprecated field names in a config dict to their current equivalents.

    Translates ``quantization_block`` to ``quantization_group_size`` when the
    new name is not already present, then removes the deprecated key. Keys of
    removed fields (:data:`_REMOVED_TRAINING_ARGS`) are dropped with one
    warning each.

    Args:
        data: A configuration dictionary, typically from deserialized JSON.

    Returns:
        A new dictionary with deprecated aliases replaced by current field names.
    """
    data = dict(data)
    if "max_sequence_length" in data:
        legacy_max_seq_len = data.pop("max_sequence_length")
        if legacy_max_seq_len is not None:
            warnings.warn(
                "`max_sequence_length` is deprecated; use `max_length` instead.",
                FutureWarning,
                stacklevel=2,
            )
            if data.get("max_length") is None:
                data["max_length"] = legacy_max_seq_len
            elif data["max_length"] != legacy_max_seq_len:
                warnings.warn(
                    f"Both `max_length` ({data['max_length']}) and `max_sequence_length` ({legacy_max_seq_len}) "
                    "are set; ignoring `max_sequence_length`.",
                    FutureWarning,
                    stacklevel=2,
                )
    if "quantization_block" in data:
        legacy_quant_block = data.pop("quantization_block")
        if legacy_quant_block is not None and data.get("quantization_group_size") is None:
            data["quantization_group_size"] = legacy_quant_block
    for key, reason in _REMOVED_TRAINING_ARGS.items():
        if key in data:
            value = data.pop(key)
            logger.warning(f"Ignoring removed training argument `{key}={value!r}` from a saved config: {reason}.")
    return data


AVAILABLE_BACKENDS: list[str] = ["cpu", "gpu", "tpu", None]

_OWN_OPTIMIZER_FIELD = {"steps": "max_training_steps", "mu_dtype": "tx_mu_dtype"}


def _looks_like_dtype(value: tp.Any) -> bool:
    """Return whether ``value`` can be interpreted as a dtype (and is not ``None`` or a bool)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        jnp.dtype(value)
    except (TypeError, ValueError):
        return False
    return True


def _same_optimizer_kwarg(own: tp.Any, extra: tp.Any) -> bool:
    """Return whether an extra optimizer kwarg repeats the ``TrainingArguments`` value exactly.

    Dtype-valued settings compare through ``jnp.dtype`` so ``jnp.float32`` and ``"float32"`` agree, and
    plain numbers compare by value so ``1`` and ``1.0`` agree.

    Args:
        own: The value held by the ``TrainingArguments`` field.
        extra: The value supplied through ``extra_optimizer_kwargs``.

    Returns:
        ``True`` when the two values are equivalent, ``False`` otherwise (including incomparable values).
    """
    try:
        if own is extra:
            return True
        if _looks_like_dtype(own) and _looks_like_dtype(extra):
            return jnp.dtype(own) == jnp.dtype(extra)
        numeric = (int, float)
        if (
            isinstance(own, numeric)
            and isinstance(extra, numeric)
            and not isinstance(own, bool)
            and not isinstance(extra, bool)
        ):
            return float(own) == float(extra)
        return bool(own == extra)
    except Exception:
        return False


@Registry.register("trainer-arguments", "base")
@dataclass
class TrainingArguments:
    """
    Comprehensive configuration class for training and evaluation.

    This class encapsulates all training hyperparameters, optimization settings,
    data loading configuration, logging preferences, and hardware-specific options.
    It provides a centralized way to manage the complex configuration required for
    distributed training of large models.

    The configuration covers:
    - Training hyperparameters (learning rate, batch size, epochs)
    - Optimization settings (optimizer, scheduler, gradient clipping)
    - Data loading (dataset configuration, batch collation)
    - Checkpointing (save frequency, checkpoint limits)
    - Logging (WandB, TensorBoard, metrics reporting)
    - Hardware configuration (sharding, precision, device placement)
    - Performance optimization (compilation, memory tracking)

    Example:
        >>> args = TrainingArguments(
        ...     learning_rate=1e-4,
        ...     num_train_epochs=3,
        ...     total_batch_size=32,
        ...     save_steps=1000,
        ...     use_wandb=True
        ... )
    """

    auto_shard_states: bool = field(
        default=True,
        metadata={"help": "Compatibility metadata. State placement follows the model mesh and sharding configuration."},
    )
    aux_loss_enabled: bool = field(
        default=False,
        metadata={"help": "Whether to enable the auxiliary loss."},
    )
    pose: PoSEConfig = field(
        default_factory=PoSEConfig,
        metadata={"help": "PoSE (positional skip-wise) position_ids augmentation; disabled by default."},
    )
    randomized_yarn: RandomizedYaRNConfig = field(
        default_factory=RandomizedYaRNConfig,
        metadata={
            "help": "Randomized YaRN position_ids augmentation (sorted random positions under a length "
            "curriculum); disabled by default and mutually exclusive with `pose`."
        },
    )
    process_encoder: ProcessEncoderConfig = field(
        default_factory=ProcessEncoderConfig,
        metadata={
            "help": (
                "Run a VLM vision tower out of band (frozen, vision-bearing rows only) and hand "
                "precomputed patch embeddings to the train step; disabled by default."
            )
        },
    )
    buckets: tp.Any = field(
        default=None,
        metadata={
            "help": (
                "Optional list of easydel.trainers.buckets.TrainingBucket configs. When set together with "
                "`bucket_rule`, the trainer builds one compiled step function and one dataloader per "
                "bucket and selects which to use each step via `bucket_rule.select(step)`. "
                "Each bucket is a model-config variant (e.g. attn_mechanism override) plus its own "
                "max_length/dataloader; all buckets share one parameter/optimizer tree. "
                "None (default) disables bucketing and the trainer behaves exactly as before."
            )
        },
    )
    bucket_rule: tp.Any = field(
        default=None,
        metadata={
            "help": (
                "easydel.trainers.buckets.BucketRule selecting the active bucket index per optimizer "
                "step (e.g. ModBucketRule(mod=5, on_bucket=0, off_bucket=1) for two buckets, or "
                "PatternBucketRule(pattern=[0, 0, 1, 1, 2]) for an arbitrary repeating N-way ratio). "
                "Required when `buckets` is set; ignored otherwise. Must be serializable "
                "(CallableBucketRule is not — to_dict runs on every checkpoint save)."
            )
        },
    )
    bucket_datasets: tp.Any = field(
        default=None,
        metadata={
            "help": (
                "Optional list of datasets/ShardedDataSource, one per bucket in `buckets`, used to "
                "build each bucket's dataloader. Length must match `buckets`. When None and `buckets` "
                "is set, all buckets fall back to the primary `dataset_train`."
            )
        },
    )
    backend: str | None = field(
        default=None,
        metadata={"help": "The JAX backend to use (e.g., 'cpu', 'gpu', 'tpu').  If None, JAX will choose."},
    )
    clip_grad: float | None = field(
        default=None,
        metadata={"help": "The value at which to clip the gradients."},
    )
    custom_scheduler: tp.Callable[[int], tp.Any] | None = field(
        default=None,
        metadata={"help": "A custom scheduler function that takes the current step as input."},
    )
    dataloader_num_workers: int | None = field(
        default=0,
        metadata={"help": "The number of workers to use for the dataloader."},
    )
    dataloader_pin_memory: bool | None = field(
        default=False,
        metadata={"help": "Compatibility metadata. The built-in loaders do not pin host memory."},
    )
    dataloader_prefetch: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to overlap trainer-level batch fetching and collation with the current "
                "compiled train step using background host workers. JAX preprocessing and execution "
                "remain on the main training thread."
            )
        },
    )
    dataloader_prefetch_workers: int = field(
        default=1,
        metadata={
            "help": (
                "Parallel host producer threads for the trainer-level batch prefetcher (requires "
                "`dataloader_prefetch`). Fetching from the dataloader iterator stays serialized so "
                "the stream order is deterministic; collation fans out across workers. Raise this "
                "when producing one batch (fetch + collate) takes longer than the device step — "
                "e.g. large global batches or heavy collators. The data collator must be "
                "thread-safe when set > 1."
            )
        },
    )
    dataloader_prefetch_buffer_size: int | None = field(
        default=None,
        metadata={
            "help": (
                "Maximum collated batches queued ahead by the batch prefetcher (per bucket when "
                "training buckets are enabled). Defaults to `dataloader_prefetch_workers`. Each "
                "queued batch holds one full global batch in host memory."
            )
        },
    )
    dataloader_fast_forward_on_resume: bool = field(
        default=True,
        metadata={
            "help": (
                "Fast-forward/seek the train dataloader by the resumed global step at the start of "
                "training. Disable for streaming pack-on-the-fly sources where no cheap seek exists and "
                "a sequential skip would re-render/re-pack the entire consumed prefix; the stream then "
                "restarts from batch 0 (same behavior training buckets document on resume) while the "
                "optimizer/scheduler/step state still resumes correctly."
            )
        },
    )
    do_eval: bool = field(
        default=False,
        metadata={"help": "Whether to run evaluation during training."},
    )
    do_last_save: bool = field(
        default=True,
        metadata={"help": "Whether to save the model at the end of training."},
    )
    do_train: bool = field(
        default=True,
        metadata={"help": "Whether to run training."},
    )
    eval_batch_size: int | None = field(
        default=None,
        metadata={"help": "The batch size to use for evaluation."},
    )
    eval_config_overrides: dict | None = field(
        default=None,
        metadata={
            "help": (
                "Model-config overrides applied ONLY to the evaluation forward, e.g. "
                "{'attn_mechanism': 'vanilla'} to evaluate on the reference attention kernel while "
                "training on a sparse one. Like training buckets, this builds a separate structure-"
                "preserving graphdef via lazy_init and swaps it into the state for the compiled eval "
                "step; parameter/optimizer buffers are shared, never copied, and never mutated by "
                "evaluation. Only structure-preserving keys are allowed. None (default) evaluates "
                "with the training config."
            )
        },
    )
    evaluation_steps: int | None = field(
        default=None,
        metadata={"help": "Run evaluation every X steps."},
    )
    extra_optimizer_kwargs: dict | None = field(
        default_factory=dict,
        metadata={"help": "Additional keyword arguments to pass to the optimizer."},
    )
    frozen_parameters: str | None = field(
        default=None,
        metadata={"help": "Unsupported legacy regex. Use trainable_selector to select trainable parameters."},
    )
    grain_shard_index: int | None = field(
        default=None,
        metadata={
            "help": "sharding index to be used for grain dataloaders in both train and eval steps. For the "
            "parquetra / ArrayRecord lanes, None groups hosts by the batch shards their devices hold (hosts that "
            "share a shard read the same rows); set both index and count to override."
        },
    )
    grain_shard_count: int | None = field(
        default=None,
        metadata={
            "help": "sharding count to be used for grain dataloaders in both train and eval steps (lanes: None = "
            "number of batch-shard host groups, see grain_shard_index)."
        },
    )
    data_lane_local_batch: bool = field(
        default=False,
        metadata={
            "help": "When True on the grain data lanes (`parquetra_train_datasets` / `arrayrecord_train_*`), each "
            "batch-shard host group loads and collates only its own local batch rows instead of the full global "
            "batch, and `place_batch` lifts each group's local batch into the global sharded array. Requires a "
            "`data_collator` sized to the local group batch (see `data_lanes.resolve_lane_batch_size`). Default "
            "False preserves the global-batch contract."
        },
    )
    arrayrecord_train_files: str | list[str] | None = field(
        default=None,
        metadata={
            "help": "Path/glob/list of msgpack-row `.array_record` files; selects the grain ArrayRecord "
            "training lane (one source, no mixing). `arrayrecord_train_datasets` takes precedence."
        },
    )
    arrayrecord_train_datasets: dict[str, str | list[str]] | None = field(
        default=None,
        metadata={
            "help": "Per-dataset ArrayRecord sets `{name: glob}` for weighted mixing on the grain ArrayRecord "
            "lane. A set directory may carry a `_MANIFEST.tsv` (`relpath<TAB>nbytes<TAB>nrows` per shard), "
            "which skips the per-file footer reads and meters reads by compressed bytes."
        },
    )
    arrayrecord_mixture_weights: dict[str, float] | None = field(
        default=None,
        metadata={"help": "Weights `{name: weight}` for `arrayrecord_train_datasets`; None = row-count proportional."},
    )
    arrayrecord_assistant_only: dict[str, bool] | None = field(
        default=None,
        metadata={
            "help": "Per-dataset assistant-only loss for the ArrayRecord lane, keyed like "
            "`arrayrecord_train_datasets` (partial dicts inherit `assistant_only_loss`; unknown keys raise)."
        },
    )
    arrayrecord_num_threads: int = field(
        default=16,
        metadata={"help": "grain ReadOptions.num_threads shared by the ArrayRecord and parquetra lanes."},
    )
    arrayrecord_prefetch_buffer: int = field(
        default=64,
        metadata={"help": "grain ReadOptions.prefetch_buffer_size shared by the ArrayRecord and parquetra lanes."},
    )
    arrayrecord_read_rate_limit_mb_per_sec: float | None = field(
        default=None,
        metadata={
            "help": "Per-process read-bandwidth cap (MB/s) for ArrayRecord reads, enforced by one token bucket "
            "shared by all read threads. None or 0 disables it."
        },
    )
    arrayrecord_read_rate_burst_seconds: float = field(
        default=0.25,
        metadata={"help": "Token-bucket capacity of the ArrayRecord read limiter, in seconds of the configured rate."},
    )
    parquetra_train_datasets: dict[str, str | list[str]] | None = field(
        default=None,
        metadata={
            "help": "Per-dataset parquet globs `{name: glob}` for the grain random-access parquet lane: row-level "
            "global shuffle over raw parquet, tokenized in the loader with the trainer's preprocess transform. "
            "Mutually exclusive with the ArrayRecord lane. Requires an explicit `data_collator`."
        },
    )
    parquetra_mixture_weights: dict[str, float] | None = field(
        default=None,
        metadata={"help": "Weights `{name: weight}` for `parquetra_train_datasets`; None = row-count proportional."},
    )
    parquetra_assistant_only: dict[str, bool] | None = field(
        default=None,
        metadata={
            "help": "Per-dataset assistant-only loss for the parquetra lanes, keyed like "
            "`parquetra_train_datasets` (partial dicts inherit `assistant_only_loss`; unknown keys raise)."
        },
    )
    parquetra_tokenizer_id: str | None = field(
        default=None,
        metadata={"help": "Tokenizer id for in-loop tokenization when the trainer has no processing_class."},
    )
    parquetra_fast_tokenizer: str | None = field(
        default=None,
        metadata={
            "help": "Optional `module:attr` import path of a factory `factory(hf_tokenizer) -> encode` where "
            "`encode(text) -> list[int]` reproduces `hf_tokenizer(text, add_special_tokens=False)`. Rows are "
            "rendered with the chat template and encoded by it; the first `parquetra_fast_tokenizer_verify_rows` "
            "rows of every worker are checked against the full transform and any divergence raises. Only valid "
            "without prompt masking."
        },
    )
    parquetra_fast_tokenizer_verify_rows: int = field(
        default=64,
        metadata={"help": "Rows per worker the fast tokenizer must reproduce exactly before it runs unchecked."},
    )
    parquetra_pack_seq_len: int = field(
        default=0,
        metadata={
            "help": "When > 0 the parquetra lane packs: rows are pulled from the shuffled, per-host-sharded, "
            "weight-mixed row stream until `total_batch_size` windows of this length are full (first fit, whole "
            "documents, never truncated). The data_collator receives one window-set per call as a flat row list in "
            "placement order. Resume is seed-shifted: step n starts the stream a fresh build at step_start_point=n "
            "would produce, without materializing skipped batches. Requires `max_training_steps`."
        },
    )
    parquetra_pack_embed_cap: int = field(
        default=0,
        metadata={"help": "Max image-embed rows per packed window-set (sum of `embed_n_tok`); 0 = uncapped."},
    )
    parquetra_pack_misfit_patience: int = field(
        default=10,
        metadata={
            "help": "The packer closes a window-set after this many rows failed to fit; they carry to the next set. "
            "Higher = denser windows, more host work per set."
        },
    )
    parquetra_mp_workers: int = field(
        default=0,
        metadata={
            "help": "grain mp_prefetch worker processes for the parquetra lanes (0 = thread prefetch only). Order is "
            "preserved, so seeked resume is unchanged."
        },
    )
    parquetra_mp_worker_cpu_only: bool = field(
        default=True,
        metadata={
            "help": "Configure each spawned parquetra worker process for CPU-only JAX before it unpickles the "
            "pipeline (drops TPU_/MEGASCALE_/CLOUD_TPU_ variables and sets JAX_PLATFORMS=cpu in the CHILD only), so "
            "a worker cannot try to claim accelerators held by the trainer. The trainer's environment is untouched."
        },
    )
    parquet_metadata_cache_dir: str | None = field(
        default=None,
        metadata={
            "help": "Root (local or gs://) for durable parquet footer / row-group index sidecars used by the "
            "parquetra lanes; restarts then skip the footer scan. Only process 0 writes remote sidecars."
        },
    )
    assistant_header_text: str | None = field(
        default=None,
        metadata={
            "help": "Text that opens an assistant turn, used by the per-dataset assistant-only span scan. None "
            "derives it from the tokenizer's chat template (its generation prompt)."
        },
    )
    assistant_end_text: str | None = field(
        default=None,
        metadata={
            "help": "Text that closes an assistant turn (its first token is the span terminator). None derives it "
            "from the chat template (falls back to eos_token)."
        },
    )
    zero_supervision_report_fraction: float | None = field(
        default=0.05,
        metadata={
            "help": "Warn when more than this fraction of a batch's documents end with zero supervised tokens under "
            "assistant-only masking. None disables the warning; the census metrics are always reported."
        },
    )
    zero_supervision_abort_fraction: float | None = field(
        default=0.5,
        metadata={
            "help": "Raise when more than this fraction of a batch's documents end with zero supervised tokens "
            "while per-dataset assistant-only masking is active (a misconfiguration signal). None disables it."
        },
    )
    zero_supervision_dump_limit: int = field(
        default=3,
        metadata={"help": "Zero-supervision documents logged (once per process) when the report threshold fires."},
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={"help": "The number of steps to accumulate gradients over."},
    )
    gradient_accumulation_mode: str = field(
        default="scan",
        metadata={
            "help": "'scan' (default): the microbatch loop is a lax.scan inside the compiled step. 'execution': "
            "each microbatch is its own grad-program execution into a donated fp32 accumulator, followed by one "
            "apply-program execution, so fwd/bwd and optimizer temporaries do not stack. Only trainers whose "
            "step supports it (distillation) accept 'execution'."
        },
    )
    ids_to_pop_from_dataset: list[str] | None = field(
        default_factory=list,
        metadata={"help": "A list of dataset columns to remove before training."},
    )
    is_fine_tuning: bool = field(
        default=True,
        metadata={"help": "Run metadata for callbacks. Does not select a training objective."},
    )
    init_tx: bool = field(
        default=True,
        metadata={"help": "Whether to initialize the training state."},
    )
    jax_distributed_config: dict | None = field(
        default=None,
        metadata={"help": "Configuration for JAX distributed training."},
    )
    learning_rate: float = field(
        default=5e-5,
        metadata={"help": "The learning rate."},
    )
    learning_rate_end: float | None = field(
        default=None,
        metadata={"help": "The final learning rate for linear decay schedulers."},
    )
    param_lr_multipliers: dict[str, float] | None = field(
        default=None,
        metadata={
            "help": (
                "Optional mapping of regex/substring parameter path patterns to learning-rate "
                "multipliers (e.g. {'loop_gates': 10.0, 'loop_iter_embeddings': 10.0}). "
                "Applied statelessly at the end of the optimizer chain (zero extra optimizer state)."
            )
        },
    )
    no_weight_decay_patterns: list[str] | None = field(
        default=None,
        metadata={
            "help": (
                "Optional list of regex/substring parameter path patterns excluded from weight decay "
                "(e.g. ['loop_gates', 'loop_iter_embeddings'])."
            )
        },
    )
    optimizer_stochastic_rounding: bool = field(
        default=False,
        metadata={
            "help": (
                "When True, applies unbiased IEEE/bitwise stochastic rounding when casting narrow-float "
                "(e.g. bfloat16/float16) parameter updates inside the optimizer chain, preventing sub-ULP "
                "update stagnation without requiring float32 master weights."
            )
        },
    )
    optimizer_stochastic_rounding_seed: int = field(
        default=0,
        metadata={
            "help": "Base integer seed for optimizer stochastic rounding (folded with step count and leaf index)."
        },
    )
    log_all_workers: bool = field(
        default=False,
        metadata={"help": "Whether to log metrics from all workers in a distributed setup."},
    )
    log_grad_norms: bool = field(
        default=True,
        metadata={"help": "Whether to log gradient norms."},
    )
    report_metrics: bool = field(
        default=True,
        metadata={"help": "Whether to report metrics to a logger."},
    )
    log_steps: int = field(
        default=10,
        metadata={"help": "Log metrics every X steps."},
    )
    loss_config: LossConfig | None = field(
        default=None,
        metadata={"help": "Configuration for the loss function."},
    )
    lmhead_chunksize: int | None = field(
        default=None,
        metadata={"help": "Optional token chunk size for LM-head projection during training/inference."},
    )
    quantization_mode: QuantizationMode | None = field(
        default=None,
        metadata={
            "help": (
                "Quantization mode for quantization-aware training (QAT). "
                f"Supported values: {STE_QAT_QUANTIZATION_MODES_DOC}. "
                "When set (or when a straight-through callable is provided), trainers can apply a straight-through "
                "estimator (STE) transform to `state.graphstate` for the forward pass without permanently modifying "
                "the stored parameters."
            )
        },
    )
    quantization_group_size: int | None = field(
        default=None,
        metadata={
            "help": (
                "Quantization group size for group-wise quantizers (e.g. NF4/AFFINE/MXFP*/NVFP*). "
                "If None, the default group size for the selected quantization mode is used."
            )
        },
    )
    quantization_bits: int | None = field(
        default=None,
        metadata={
            "help": (
                "Quantization bit-width for QAT/STE quantizers. For `affine`, supported bits are 2..8. "
                "For fixed-width formats (`nf4`, `mxfp4`, `nvfp4`, `mxfp8`, `nvfp8`), when provided it must "
                "match the format width."
            )
        },
    )
    tensor_straight_through: tp.Callable[[jax.Array], jax.Array] | None = field(
        default=None,
        metadata={
            "help": (
                "Per-tensor straight-through transform used for QAT (e.g. tensor -> quantize(mode) -> dequantize "
                "with identity gradients). If `straight_through_emulator` is not provided, this callable can be "
                "mapped over `state.graphstate` via `jax.tree_util.tree_map`."
            )
        },
    )
    straight_through_emulator: tp.Callable[[spx.State], spx.State] | None = field(
        default=None,
        metadata={
            "help": (
                "Callable that maps a graphstate pytree -> new graphstate pytree for the forward pass. "
                "If None, and quantization is enabled, trainers can default to applying "
                "`jax.tree_util.tree_map(tensor_straight_through, graphstate)`."
            )
        },
    )
    low_mem_usage: bool = field(
        default=True,
        metadata={"help": "Compatibility metadata. Does not enable memory optimizations in built-in trainers."},
    )
    max_evaluation_steps: int | None = field(
        default=None,
        metadata={"help": "Maximum number of evaluation steps."},
    )
    max_length: int | None = field(
        default=None,
        metadata={"help": "The maximum sequence length."},
    )
    max_sequence_length: InitVar[int | None] = None
    quantization_block: InitVar[int | None] = None
    max_training_steps: int | None = field(
        default=None,
        metadata={"help": "The maximum number of training steps."},
    )
    per_epoch_training_steps: int | None = field(
        default=None,
        metadata={"help": "The maximum number of training step per each epoch."},
    )
    per_epoch_evaluation_steps: int | None = field(
        default=None,
        metadata={"help": "The maximum number of evaluation step per each epoch."},
    )
    model_name: str | None = field(
        default=None,
        metadata={"help": "The name of the model."},
    )
    model_parameters: dict | None = field(
        default=None,
        metadata={"help": "Optional model metadata for callbacks. Configure the model before constructing the trainer."},
    )
    metrics_to_show_in_rich_pbar: list[str] | None = field(
        default=None,
        metadata={"help": "Metrics to display in the rich progress bar."},
    )
    mpmd_scheduler: MpMdSchedulers | None = field(
        default=None,
        metadata={
            "help": (
                "Optional MPMD pipeline schedule (``spx.runtime.schedules.Schedule`` instance, "
                "e.g. ``Std1F1B(microbatches=N)`` / ``GPipe(microbatches=N)``). "
                "Forwarded to ``spx.jit(schedule=...)`` when the model mesh is MPMD. "
                "If None, the trainer step runs as a forward-only marker-cluster MPMD program "
                "(no microbatch interleaving / 1F1B). Ignored on SPMD meshes."
            )
        },
    )
    generation_top_p: float | None = field(
        default=None,
        metadata={"help": "Default nucleus sampling threshold used for preview generations."},
    )
    generation_top_k: int | None = field(
        default=None,
        metadata={"help": "Default top-k sampling threshold used for preview generations."},
    )
    generation_presence_penalty: float | None = field(
        default=None,
        metadata={"help": "Default presence penalty used for preview generations."},
    )
    generation_frequency_penalty: float | None = field(
        default=None,
        metadata={"help": "Default frequency penalty used for preview generations."},
    )
    generation_repetition_penalty: float | None = field(
        default=None,
        metadata={"help": "Default repetition penalty used for preview generations."},
    )
    generation_temperature: float | None = field(
        default=None,
        metadata={"help": "Default sampling temperature for preview generations."},
    )
    generation_do_sample: bool | None = field(
        default=None,
        metadata={"help": "Whether to enable sampling when generating previews (auto-inferred when None)."},
    )
    generation_num_return_sequences: int | None = field(
        default=None,
        metadata={"help": "Number of completions to sample per prompt for preview generations."},
    )
    generation_max_new_tokens: int | None = field(
        default=None,
        metadata={"help": "Maximum number of newly generated tokens for previews."},
    )
    generation_shard_inputs: bool = field(
        default=True,
        metadata={"help": "Whether generation previews should reuse the model's sharding plan."},
    )
    generation_interval: int | None = field(
        default=None,
        metadata={"help": "Run preview generation every X training steps (disabled when None)."},
    )
    generation_prompts: list[str | dict[str, tp.Any]] = field(
        default_factory=list,
        metadata={"help": "Static prompts (text or tokenized dicts) to sample during preview generation."},
    )
    generation_use_train_prompts: bool = field(
        default=False,
        metadata={"help": "When True, sample additional prompts from the training dataset for previews."},
    )
    generation_num_prompts: int | None = field(
        default=1,
        metadata={"help": "Number of prompts to use per preview generation call."},
    )
    generation_dataset_prompt_field: str | None = field(
        default="prompt",
        metadata={"help": "Dataset field to treat as prompt text when sampling from the training set."},
    )
    generation_extra_kwargs: dict[str, tp.Any] | None = field(
        default=None,
        metadata={"help": "Additional kwargs forwarded to `model.generate` for previews."},
    )
    generation_config_overrides: dict[str, tp.Any] | None = field(
        default=None,
        metadata={"help": "Attribute overrides applied to the copied generation config for previews."},
    )
    generation_seed: int | None = field(
        default=None,
        metadata={"help": "Seed for preview prompt sampling (None uses a random seed)."},
    )
    generation_preview_print: bool = field(
        default=False,
        metadata={"help": "Whether to print preview generations to Terminal."},
    )
    generation_log_to_wandb: bool = field(
        default=True,
        metadata={"help": "Whether to log preview generations to WandB when available."},
    )
    log_training_generations_to_wandb: bool = field(
        default=True,
        metadata={"help": "Whether to log rollout/training generations to WandB when available."},
    )
    benchmark_interval: int | None = field(
        default=None,
        metadata={"help": "Run configured lm-eval benchmark suites every X training steps (disabled when None)."},
    )
    benchmarks: list[BenchmarkConfig] | BenchmarkConfig | None = field(
        default_factory=list,
        metadata={"help": "Benchmark suite definitions executed during training when benchmark_interval is set."},
    )
    esurge_use_tqdm: bool = field(
        default=True,
        metadata={"help": "Whether to use tqdm progress bars for eSurge generations."},
    )
    esurge_hbm_utilization: float | None = field(
        default=None,
        metadata={
            "help": "HBM utilization target (0.0-1.0) for eSurge KV-cache sizing. Sizing priority: "
            "(1) esurge_max_cache_tokens if set -> cap the pool to that many tokens; "
            "(2) else this hbm_utilization if set -> size the pool from that HBM fraction; "
            "(3) else (both None, default) -> the trainer auto-computes a budget from the generation batch "
            "(max_length x total_batch_size x num_generations) so it doesn't over-allocate a huge pool from a "
            "blanket HBM fraction against the model's full context window."
        },
    )
    esurge_max_num_seqs: int | None = field(
        default=None,
        metadata={
            "help": "Maximum number of concurrent sequences for eSurge batch processing. None uses eSurge default."
        },
    )
    esurge_max_num_seq_buckets: list[int] | None = field(
        default=None,
        metadata={"help": "Optional explicit sequence-capacity buckets for eSurge runner compilation."},
    )
    esurge_min_input_pad: int | None = field(
        default=None,
        metadata={"help": "Minimum input padding for eSurge sequences. None uses eSurge default."},
    )
    esurge_page_size: int | None = field(
        default=32,
        metadata={"help": "Page size for eSurge KV cache management. None uses eSurge default."},
    )
    esurge_max_cache_tokens: int | None = field(
        default=None,
        metadata={
            "help": "Hard ceiling on the total eSurge KV-cache token capacity. When set, the page pool is "
            "sized to min(esurge_hbm_utilization-derived, this), so a generous hbm_utilization can't allocate "
            "(e.g.) a 1M-token cache when the run only needs 64k. When None AND esurge_hbm_utilization is also "
            "None (both default), the trainer auto-computes the budget as max_length x total_batch_size x num_generations."
        },
    )
    esurge_silent_mode: bool = field(
        default=True,
        metadata={"help": "Silence eSurge info logs (engine start/stop/resume, cache events)."},
    )
    esurge_runner_verbose: bool = field(
        default=False,
        metadata={"help": "Enable verbose eSurge runner performance logs (including `[perf]` lines)."},
    )
    esurge_max_num_batched_tokens: int | None = field(
        default=None,
        metadata={"help": "Maximum number of tokens to batch together for eSurge generation. None uses eSurge default."},
    )
    esurge_enable_prefix_caching: bool | None = field(
        default=None,
        metadata={"help": "Enable/disable eSurge prefix caching. None keeps engine default behavior."},
    )
    esurge_recurrent_prefix_snapshots: int | None = field(
        default=None,
        metadata={
            "help": (
                "Per-rank recurrent-state prefix snapshot slots for hybrid linear-attention/SSM models "
                "(e.g. Qwen3.5/Qwen3-Next GDN, KDA, Mamba). None keeps eSurge default (16)."
            )
        },
    )
    esurge_decode_prefix_snapshots: bool | None = field(
        default=None,
        metadata={
            "help": (
                "Enable rolling recurrent-state snapshots during decode so follow-up multi-turn prompts "
                "reuse previous turns' completions without re-prefilling. None keeps eSurge default (False)."
            )
        },
    )
    esurge_snapshot_aware_routing: bool | None = field(
        default=None,
        metadata={
            "help": (
                "Under data-parallel eSurge on recurrent hybrids, route incoming requests to the DP rank "
                "holding the longest prefix hit with a ready recurrent snapshot. None keeps eSurge default (False)."
            )
        },
    )
    esurge_dp_admission_hold: int | None = field(
        default=None,
        metadata={
            "help": (
                "Data-parallel admission alignment window in scheduler steps (0 admits immediately). "
                "None keeps eSurge default (64)."
            )
        },
    )
    esurge_data_parallelism_axis: str | None = field(
        default=None,
        metadata={"help": "Mesh axis name used by eSurge as the data-parallel KV-page axis (e.g. 'dp')."},
    )
    esurge_sharding_axis_dims: tuple[int, ...] | str | None = field(
        default=None,
        metadata={
            "help": (
                "Optional inference-only sharding axis dimensions in `(pp, dp, fsdp, ep, tp, sp)` order "
                "(e.g. `(1, -1, 1, 1, 4, 1)` or `'1,-1,1,1,8,1'`). When set, eSurge runs on this mesh "
                "(decoupled from the training mesh) and weights are resharded/TP-reinterleaved cleanly "
                "without mutating training state. None inherits the training mesh."
            )
        },
    )
    esurge_sharding_dcn_axis_dims: tuple[int, ...] | str | None = field(
        default=None,
        metadata={
            "help": (
                "Optional inference-only DCN (multi-slice) sharding axis dimensions paired with "
                "`esurge_sharding_axis_dims`. None inherits the model's DCN sharding."
            )
        },
    )
    dynamic_sequence_buckets: bool = field(
        default=False,
        metadata={
            "help": (
                "Snap each rollout or right-padded training batch down to the smallest bucket in "
                "`sequence_length_buckets` (or automatic powers of two) that covers the batch's longest "
                "active sequence. Preserves exact gradients for mask-normalized RL, preference, distillation, "
                "and SFT losses while avoiding full-budget padding cost on shorter batches. Automatically "
                "disabled for `dr_grpo`."
            )
        },
    )
    sequence_length_buckets: tuple[int, ...] | None = field(
        default=None,
        metadata={
            "help": (
                "Optional explicit ascending sequence-length buckets (e.g. (8192, 16384, 32768, 65536)) "
                "used when `dynamic_sequence_buckets=True`. When None, uses automatic powers of two up to "
                "the configured sequence budget."
            )
        },
    )
    esurge_async_scheduling: bool | None = field(
        default=None,
        metadata={"help": "Enable/disable eSurge async scheduler token sampling. None keeps eSurge default behavior."},
    )
    esurge_overlap_execution: bool | None = field(
        default=None,
        metadata={
            "help": "Enable/disable eSurge double-buffered execution overlap. None keeps eSurge default behavior."
        },
    )
    esurge_distributed_coordination: tp.Literal["replicated", "zmq"] = field(
        default="replicated",
        metadata={
            "help": (
                "Multi-host eSurge step-coordination mode during rollouts: 'replicated' (default, lockstep "
                "calls across hosts) or 'zmq' (rank 0 schedules continuously and streams steps to worker "
                "ranks over ZeroMQ, enabling non-blocking continuous-batching multi-turn/harness RL)."
            )
        },
    )
    esurge_distributed_control_port: int = field(
        default=19666,
        metadata={"help": "TCP control-plane port used when `esurge_distributed_coordination='zmq'`."},
    )
    esurge_distributed_auth_token: str | None = field(
        default=None,
        repr=False,
        metadata={
            "help": (
                "Optional shared auth token for `esurge_distributed_coordination='zmq'`. When None, a "
                "deterministic per-run token is derived identically across all hosts."
            )
        },
    )
    continuous_batching: bool = field(
        default=True,
        metadata={
            "help": (
                "Enable non-blocking concurrent eSurge continuous batching for heterogeneous, multi-turn, "
                "tool-calling, preview, and single-turn rollouts on single-host setups or multi-host meshes "
                "using `esurge_distributed_coordination='zmq'`. Eliminates turn-level barriers so fast "
                "requests advance immediately while slower requests continue decoding."
            )
        },
    )
    turn_timeout_seconds: float | None = field(
        default=None,
        metadata={
            "help": (
                "Optional per-request / per-turn LLM generation timeout in seconds under continuous batching. "
                "Requests exceeding this limit are aborted cleanly via `esurge.abort_request(...)`."
            )
        },
    )
    straggler_cutoff_ratio: float | None = field(
        default=None,
        metadata={
            "help": (
                "Optional fraction in (0, 1] of launched requests/episodes that, once finished, arms "
                "`straggler_grace_seconds` before aborting remaining slow tail stragglers."
            )
        },
    )
    straggler_grace_seconds: float = field(
        default=15.0,
        metadata={
            "help": "Grace window in seconds after `straggler_cutoff_ratio` before aborting remaining tail stragglers."
        },
    )
    async_mode: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable asynchronous background rollout generation with policy snapshots and staleness "
                "control on rollout-capable trainers (GRPO/GSPO/GFPO/RLOO/RLVR/DPPO/SDPO/SDFT/SSD/PAPO/"
                "NashMD/XPO/MiniLLM/AgenticMoshPit/NeMoGym/PPO/OnlineDPO/OnPolicyDistillation/GKD/SeqKD)."
            )
        },
    )
    max_inflight_tasks: int = field(
        default=32,
        metadata={"help": "Maximum number of queued/inflight async rollout tasks when `async_mode=True`."},
    )
    max_staleness: int = field(
        default=1,
        metadata={"help": "Maximum allowed optimizer-step lag between rollout generation and consumption."},
    )
    queue_maxsize: int = field(
        default=0,
        metadata={"help": "Optional cap on buffered async rollout tasks (0 uses `max_inflight_tasks`)."},
    )
    weight_sync_steps: int = field(
        default=1,
        metadata={"help": "Optimizer steps between rollout policy snapshot refreshes when `async_mode=True`."},
    )
    request_timeout: float = field(
        default=120.0,
        metadata={"help": "Timeout in seconds waiting for a background async rollout task."},
    )
    first_rollout_timeout: float = field(
        default=3600.0,
        metadata={"help": "Timeout in seconds for the very first async rollout (covers cold XLA compile)."},
    )
    heartbeat_stale_after_s: float = field(
        default=120.0,
        metadata={"help": "Timeout in seconds before an async rollout worker is treated as stalled."},
    )
    num_train_epochs: int = field(
        default=10,
        metadata={"help": "The number of training epochs."},
    )
    offload_dataset: bool = field(
        default=False,
        metadata={"help": "Whether to offload the dataset to CPU or disk."},
    )
    offload_device_type: str = field(
        default="cpu",
        metadata={"help": "The device type to offload the dataset to (cpu or disk)."},
    )
    offload_device_index: int = field(
        default=0,
        metadata={"help": "The device index to offload the dataset to."},
    )
    optimizer: AVAILABLE_OPTIMIZERS = field(
        default=EasyDeLOptimizers.ADAMW,
        metadata={"help": "The optimizer to use."},
    )
    trainable_selector: tp.Any = field(
        default="parameters",
        metadata={
            "help": (
                "Selector used when converting models to EasyDeLState. "
                "Use 'parameters' for base weights, 'lora' for adapter-only training, "
                "or a tuple like ('parameters', 'lora') in Python code for combined training."
            )
        },
    )
    performance_mode: bool = field(
        default=False,
        metadata={"help": "Whether to enable performance mode (e.g., XLA compilation)."},
    )
    profiler_path: str | None = field(
        default=None,
        metadata={
            "help": (
                "Optional output directory for the JAX profiler trace. When set, the trainer calls "
                "`jax.profiler.start_trace(profiler_path)` immediately after the first training step "
                "completes (so the trace excludes the initial JIT-compile of step 1) and "
                "`jax.profiler.stop_trace()` when training finishes. Only rank 0 records the trace "
                "unless `profiler_log_all_workers` is True. Set to None to disable profiling."
            )
        },
    )
    xla_compiler_options: dict | None = field(
        default=None,
        metadata={
            "help": (
                "Per-compile XLA compiler option overrides forwarded to the train-step jit "
                "(e.g. {'xla_tpu_enable_latency_hiding_scheduler': 'true'}). Safer than env "
                "XLA_FLAGS: unknown options raise a catchable error at compile instead of "
                "crashing workers at libtpu load. Applies to the marker-based jit path "
                "(including bucketed steps); the scheduled MPMD path (mpmd_scheduler with a "
                "registered scheduled-loss adapter) does not forward it."
            )
        },
    )
    profiler_duration_ms: int | None = field(
        default=None,
        metadata={
            "help": (
                "Bound the JAX profiler collection window to this many milliseconds after the "
                "trace starts. Large programs (e.g. chunked-scan layers) emit millions of device "
                "op events per step and can overflow the profiler's 2GB XSpace protobuf cap when "
                "tracing whole steps; a bounded time slice keeps the trace valid. None traces "
                "until `profiler_stop_step`/end of training."
            )
        },
    )
    profiler_enable_hlo_proto: bool | None = field(
        default=None,
        metadata={
            "help": (
                "Override ProfileOptions.enable_hlo_proto (embedding compiled HLO protos in the "
                "trace). Set False to shrink traces for very large programs. None keeps the "
                "library default."
            )
        },
    )
    profiler_stop_step: int | None = field(
        default=None,
        metadata={
            "help": (
                "Stop the JAX profiler trace once the global step reaches this value, so a "
                "production run can capture a bounded few-step trace instead of tracing to the "
                "end of training. The trace starts after step 1 (see `profiler_path`); e.g. "
                "profiler_stop_step=6 captures steps 2-6. None traces until training finishes."
            )
        },
    )
    profiler_log_all_workers: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether all distributed workers should record JAX profiler traces. This is separate "
                "from `log_all_workers` so profiling TPU workers does not enable per-worker metrics, "
                "W&B, progress bars, or checkpoint logging."
            )
        },
    )
    profiler_include_compile: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to start the JAX profiler before the first training step. This captures "
                "the initial compile/HLO data needed by xprof op views, at the cost of including "
                "compile time in the trace."
            )
        },
    )
    profiler_host_tracer_level: int | None = field(
        default=None,
        metadata={
            "help": (
                "Optional `jax.profiler.ProfileOptions().host_tracer_level` override (1-4). Higher "
                "values capture more host-side detail at the cost of more overhead. Only used when "
                "`profiler_path` is set."
            )
        },
    )
    profiler_python_tracer_level: int | None = field(
        default=None,
        metadata={
            "help": (
                "Optional `jax.profiler.ProfileOptions().python_tracer_level` override for Python "
                "function-level profiling. Only used when `profiler_path` is set."
            )
        },
    )
    pruning_module: tp.Any = field(
        default=None,
        metadata={"help": "The pruning module to use."},
    )
    process_zero_is_admin: bool = field(
        default=True,
        metadata={"help": "Whether the process with rank 0 is the admin process."},
    )
    progress_bar_type: tp.Literal["tqdm", "rich", "json"] = field(
        default="tqdm",
        metadata={"help": "The type of progress bar to use."},
    )
    remove_ckpt_after_load: bool = field(
        default=False,
        metadata={"help": "Whether to remove the checkpoint after loading it."},
    )
    remove_unused_columns: bool = field(
        default=True,
        metadata={"help": "Compatibility metadata. Built-in trainers use their own collators and column filters."},
    )
    report_steps: int = field(
        default=5,
        metadata={"help": "Report metrics every X steps."},
    )
    save_interval_minutes: float | None = field(
        default=None,
        metadata={"help": "Interval Minutes to save the checkpoint for state."},
    )
    save_directory: str | None = field(
        default="EasyDeL-Checkpoints",
        metadata={"help": "The directory to save checkpoints to."},
    )
    save_optimizer_state: bool = field(
        default=True,
        metadata={"help": "Whether to save the optimizer state along with the model."},
    )
    merge_lora_before_save: bool = field(
        default=True,
        metadata={
            "help": (
                "When True, regular and final trainer checkpoints save a merged LoRA export at the checkpoint root. "
                "Merged LoRA checkpoints also keep an unmerged LoRA copy under `_resume_model` so "
                "`EasyDeLState.load_state()` can resume the original training graph with or without optimizer state."
            )
        },
    )
    merge_lora_before_tpu_preemption_save: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether TPU preemption checkpoints should also export merged LoRA weights. Defaults to False so "
                "emergency saves stay on the faster resume-focused path."
            )
        },
    )
    save_steps: int | None = field(
        default=None,
        metadata={"help": "Save a checkpoint every X steps."},
    )
    save_total_limit: int | None = field(
        default=None,
        metadata={
            "help": (
                "Maximum number of permanent checkpoints to keep. Older checkpoints are deleted. "
                "Note: Temporary checkpoints (time-based) are managed separately by Checkpointer."
            )
        },
    )
    save_tpu_preemption_checkpoints: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to force-save a standard EasyDeL checkpoint when JAX's TPU preemption "
                "sync service reaches a safe save step."
            )
        },
    )
    scheduler: AVAILABLE_SCHEDULERS = field(
        default=EasyDeLSchedulers.NONE,
        metadata={"help": "The scheduler to use."},
    )
    shuffle_seed_train: int = field(
        default=64871,
        metadata={"help": "seed used for trainer dataloader shuffle."},
    )
    sparsify_module: bool = field(
        default=False,
        metadata={"help": "Compatibility metadata. Sparsify the model before passing it to a trainer."},
    )
    sparse_module_type: AVAILABLE_SPARSE_MODULE_TYPES = field(
        default="bcoo",
        metadata={"help": "Sparse format metadata. Does not convert the model."},
    )
    state_apply_fn_kwarguments_to_model: dict | None = field(
        default=None,
        metadata={"help": "Compatibility metadata. Built-in trainers do not forward this mapping."},
    )
    step_partition_spec: PartitionSpec = field(
        default=PartitionSpec(("dp", "fsdp"), "sp"),
        metadata={"help": "The partition specification for the training step."},
    )
    step_start_point: int | None = field(
        default=None,
        metadata={"help": "The step to start training from (for resuming)."},
    )
    force_step_start_point: bool = field(
        default=False,
        metadata={
            "help": (
                "Force `step_start_point` onto a loaded nonzero state as well. "
                "When enabled, the trainer overwrites both `state.step` and optimizer/scheduler "
                "count leaves even if the incoming state was loaded manually rather than resumed "
                "through the trainer's auto-resume path."
            )
        },
    )
    resume_if_possible: bool = field(
        default=True,
        metadata={"help": "Automatically resume from the latest checkpoint if available."},
    )
    shuffle_train_dataset: bool = field(
        default=True,
        metadata={"help": "Whether to shuffle the training dataset."},
    )
    total_batch_size: int = field(
        default=32,
        metadata={"help": "The total batch size."},
    )
    training_time_limit: str | None = field(
        default=None,
        metadata={"help": "The maximum training time (e.g., '1d', '2h30m')."},
    )
    host_phase_log_path: str | None = field(
        default=None,
        kw_only=True,
        metadata={
            "help": (
                "Optional per-host timing log: a local append-only JSONL file, or a cloud prefix "
                "containing immutable per-step JSONL chunks."
            )
        },
    )
    train_on_inputs: bool = field(
        default=True,
        metadata={"help": "Whether to train on the input data."},
    )
    trainer_prefix: str | None = field(
        default=None,
        metadata={"help": "default prefix name for trainer."},
    )
    truncation_mode: tp.Literal["keep_end", "keep_start"] = field(
        default="keep_end",
        metadata={"help": "The truncation mode to use."},
    )
    tx_mu_dtype: jnp.dtype | None = field(
        default=None,
        metadata={"help": "The dtype to use for the `tx.mu` variable."},
    )
    track_memory: bool | float = field(
        default=False,
        metadata={"help": "Whether to track memory usage. If a float, it sets the memory tracking interval in seconds."},
    )
    sequence_packing: bool = field(
        default=False,
        metadata={
            "help": (
                "Pack multiple short sequences into fixed-length blocks of `max_length` tokens to cut padding "
                "waste. Documents stay isolated (block-diagonal attention + per-document position reset; "
                "linear-attention/SSM state is reset at boundaries where supported). Honored by "
                "single-stream supervised/offline trainers such as SFT, distillation, and GOLD; rollout, "
                "pairwise-preference, reward, and embedding trainers warn and ignore it."
            )
        },
    )
    use_data_collator: bool = field(
        default=True,
        metadata={"help": "Whether to use a data collator."},
    )
    use_grain: bool = field(
        default=True,
        metadata={"help": "Whether to use grain instead of `tensorflow-datasets`."},
    )
    use_wandb: bool = field(
        default=True,
        metadata={"help": "Whether to use Weights & Biases for logging."},
    )
    use_eyvan_track: bool | None = field(
        default=None,
        metadata={
            "help": (
                "Whether to log experiment metrics to Eyvan (`eyvan.track`). "
                "`None` (default) auto-enables whenever `eyvan` is installed and `performance_mode=False` "
                "(and not suppressed by test isolation via `set_eyvan_auto_track_enabled(False)`); "
                "`True` forces on; `False` disables completely. Disabled automatically when `performance_mode=True`."
            )
        },
    )
    eyvan_track_uri: str | None = field(
        default=None,
        metadata={
            "help": (
                "Explicit Eyvan tracking store URI (`gs://...`, `file://...`, or local directory). "
                "When omitted, respects `EYVAN_TRACKING_URI`, then queries `eyvan.storage.resolve_default_tracking_uri` "
                "(configured default monitoring bucket), and finally falls back to `~/.eyvan/tracking/default/<project>`."
            )
        },
    )
    eyvan_track_project: str | None = field(
        default=None,
        metadata={
            "help": (
                "Local Eyvan tracking project slug (`[A-Za-z0-9][A-Za-z0-9._-]{0,127}`) used when no "
                "explicit store URI is configured. Defaults from `EasyDeL-{trainer_prefix}` or `easydel`."
            )
        },
    )
    eyvan_track_name: str | None = field(
        default=None,
        metadata={
            "help": (
                "Human-readable run name for Eyvan tracking. Falls back to `wandb_name` or "
                "a cached W&B-style auto-generated name (e.g. `qwen3-grpo-amber-falcon-42`)."
            )
        },
    )
    eyvan_track_group: str | None = field(
        default=None,
        metadata={"help": "Optional sweep or experiment group name for Eyvan tracking."},
    )
    eyvan_track_owner: str | None = field(
        default=None,
        metadata={
            "help": (
                "Optional researcher or principal attributed to this Eyvan run. "
                "When omitted, defaults to `EYVAN_WORKLOAD_OWNER` or the local system username."
            )
        },
    )
    eyvan_track_visibility: tp.Literal["private", "shared", "team"] | None = field(
        default=None,
        metadata={
            "help": (
                "Optional initial visibility for this Eyvan run (`'private'`, `'shared'`, or `'team'`). "
                "When omitted, the Eyvan tracker treats the run as `'team'`."
            )
        },
    )
    eyvan_track_experiment: str | None = field(
        default=None,
        metadata={
            "help": ("Optional Eyvan experiment or speedrun name or ID to associate this run with at launch time.")
        },
    )
    eyvan_track_tags: list[str] | None = field(
        default=None,
        metadata={
            "help": (
                "Optional list of tags for Eyvan tracking; merged with auto-detected framework, trainer, "
                "RL/feature, model, and hardware tags, deduplicated, and clamped to Eyvan limits."
            )
        },
    )
    eyvan_track_flush_interval_s: float = field(
        default=5.0,
        metadata={"help": "Background flush interval in seconds for `eyvan.track.start(...)`."},
    )
    eyvan_report_progress: bool = field(
        default=True,
        metadata={
            "help": (
                "Forward rank-0 scalar step progress (`step`, `total`, finite scalar metrics) to "
                "`eyvan.report_progress(...)`. Acts as a fast no-op when `EYVAN_PROGRESS_URL` is absent."
            )
        },
    )
    verbose: bool = field(
        default=True,
        metadata={"help": "Compatibility metadata. Does not configure the built-in logger."},
    )
    wandb_entity: str | None = field(
        default=None,
        metadata={"help": "The Weights & Biases entity."},
    )
    wandb_name: str | None = field(
        default=None,
        metadata={"help": "The Weights & Biases run name."},
    )
    warmup_steps: int = field(
        default=0,
        metadata={"help": "The number of warmup steps for the learning rate scheduler."},
    )
    weight_decay: float = field(
        default=0.01,
        metadata={"help": "The weight decay value."},
    )
    watchers: list[LogWatcher] = field(
        default_factory=list,
        metadata={
            "help": (
                "List of LogWatcher instances that define custom per-parameter "
                "metrics to log at independent intervals during training."
            ),
        },
    )
    weight_distribution_pattern: str = field(
        default=r".*",
        metadata={"help": "The pattern to use to extract weight distribution."},
    )
    weight_distribution_log_steps: int = field(
        default=500,
        metadata={"help": "log weight distribution every X steps."},
    )

    _can_log_metrics: bool | None = None
    _im_a_hidden_checkpoint_manager: Checkpointer | None = None

    @property
    def can_log_metrics(self):
        """Whether this process should log metrics.

        Returns ``False`` when the process is not rank-zero and
        ``log_all_workers`` is disabled. Can be overridden via the setter.

        Returns:
            bool: True if metrics logging is enabled for this process.
        """
        if self._can_log_metrics is None:
            if not self.is_process_zero and not self.log_all_workers:
                return False
            return self.report_metrics
        return self._can_log_metrics

    @can_log_metrics.setter
    def can_log_metrics(self, val):
        """Override the automatic metrics-logging decision.

        Args:
            val: Explicit boolean to force metrics logging on or off,
                or None to revert to the default behavior.
        """
        self._can_log_metrics = val

    @property
    def offload_device(self):
        """Return the JAX device used for parameter offloading.

        Resolves the device from ``offload_device_type`` and
        ``offload_device_index``.

        Returns:
            jax.Device: The target offload device.
        """
        return jax.devices(self.offload_device_type)[self.offload_device_index]

    @property
    def training_time_seconds(self) -> int | None:
        """Convert ``training_time_limit`` to total seconds.

        Returns:
            The training time limit in seconds, or None if no limit is set.
        """
        if self.training_time_limit is None:
            return None
        return self._time_to_seconds(self.training_time_limit)

    @functools.cached_property
    def is_process_zero(self):
        """Whether the current process is the rank-zero (main) process.

        Returns:
            bool: True if ``jax.process_index()`` is 0.
        """
        return jax.process_index() == 0

    def _handle_deprecated_max_sequence_length(self, max_sequence_length: int | None) -> None:
        """Migrate the deprecated ``max_sequence_length`` value to ``max_length``.

        Emits a FutureWarning and sets ``max_length`` when it has not been
        explicitly provided. If both are set to conflicting values,
        ``max_length`` takes precedence and a warning is emitted.

        Args:
            max_sequence_length: The deprecated sequence-length value, or None
                if it was not supplied.
        """
        if max_sequence_length is None:
            return
        warnings.warn(
            "`max_sequence_length` is deprecated; use `max_length` instead.",
            FutureWarning,
            stacklevel=2,
        )
        if self.max_length is None:
            self.max_length = max_sequence_length
            return
        if self.max_length == max_sequence_length:
            return

        # If `max_length` is still at the class default, treat the deprecated alias as the user's intent.
        max_length_default = None
        for field_obj in fields(self):
            if field_obj.name == "max_length":
                max_length_default = field_obj.default
                break

        if self.max_length == max_length_default:
            self.max_length = max_sequence_length
            return

        warnings.warn(
            f"Both `max_length` ({self.max_length}) and `max_sequence_length` ({max_sequence_length}) are set; "
            "ignoring `max_sequence_length`.",
            FutureWarning,
            stacklevel=2,
        )

    def _handle_deprecated_quantization_block(self, quantization_block: int | None) -> None:
        """Migrate the deprecated ``quantization_block`` value to ``quantization_group_size``.

        Emits a FutureWarning and sets ``quantization_group_size`` when it has
        not been explicitly provided. If both are set to conflicting values,
        ``quantization_group_size`` takes precedence and a warning is emitted.

        Args:
            quantization_block: The deprecated quantization block size, or None
                if it was not supplied.
        """
        if quantization_block is None:
            return
        warnings.warn(
            "`quantization_block` is deprecated; use `quantization_group_size` instead.",
            FutureWarning,
            stacklevel=2,
        )
        if self.quantization_group_size is None:
            self.quantization_group_size = quantization_block
            return
        if self.quantization_group_size == quantization_block:
            return

        warnings.warn(
            f"Both `quantization_group_size` ({self.quantization_group_size}) and "
            f"`quantization_block` ({quantization_block}) are set; ignoring `quantization_block`.",
            FutureWarning,
            stacklevel=2,
        )

    def __post_init__(
        self,
        max_sequence_length: int | None,
        quantization_block: int | None,
    ):
        """
        Post-initialization setup and validation.

        This method is automatically called after dataclass initialization.
        It performs:
        1. Configuration validation to catch invalid settings early
        2. Distributed training setup based on backend and platform
        3. Optimizer and scheduler configuration
        4. Logging infrastructure initialization
        5. Variable normalization and default value setting

        Raises:
            ValueError: If configuration validation fails
            ValueError: If required conditions are not met
        """
        self._handle_deprecated_max_sequence_length(max_sequence_length)
        self._handle_deprecated_quantization_block(quantization_block)
        if self.max_length is None:
            self.max_length = 4096
        self._ensure_variables()
        self._validate_config()
        self._setup_distributed()
        self._setup_optimizer()
        self._setup_logging()

    def _validate_config(self):
        """
        Validate configuration settings for correctness and compatibility.

        This method checks:
        - Gradient accumulation steps are positive
        - Backend is supported (CPU, GPU, TPU)
        - Other configuration constraints are met

        Raises:
            ValueError: If gradient_accumulation_steps < 1 or backend is not recognized
        """
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("`gradient_accumulation_steps` can't be lower than 1.")
        if self.total_batch_size <= 0:
            raise ValueError("`total_batch_size` must be > 0.")
        if self.eval_batch_size <= 0:
            raise ValueError("`eval_batch_size` must be > 0.")
        if self.max_length <= 0:
            raise ValueError("`max_length` must be > 0.")
        if self.log_steps <= 0:
            raise ValueError("`log_steps` must be > 0.")
        if self.report_steps <= 0:
            raise ValueError("`report_steps` must be > 0.")
        if self.warmup_steps < 0:
            raise ValueError("`warmup_steps` must be >= 0.")
        if self.gradient_accumulation_mode not in ("scan", "execution"):
            raise ValueError(
                f"`gradient_accumulation_mode` must be 'scan' or 'execution', got {self.gradient_accumulation_mode!r}."
            )
        if self.gradient_accumulation_mode == "execution" and getattr(self, "mpmd_scheduler", None) is not None:
            raise ValueError("`gradient_accumulation_mode='execution'` is not supported with `mpmd_scheduler`.")
        if self.training_time_limit is not None:
            self._time_to_seconds(self.training_time_limit)

        if bool(self.async_mode):
            self.esurge_async_scheduling = True
            self.esurge_overlap_execution = True
            if self.max_inflight_tasks <= 0:
                raise ValueError("`max_inflight_tasks` must be positive.")
            if self.max_staleness < 0:
                raise ValueError("`max_staleness` must be non-negative.")
            if self.queue_maxsize < 0:
                raise ValueError("`queue_maxsize` must be non-negative.")
            if self.weight_sync_steps <= 0:
                raise ValueError("`weight_sync_steps` must be positive.")
            if self.request_timeout <= 0:
                raise ValueError("`request_timeout` must be positive.")
            if self.first_rollout_timeout <= 0:
                raise ValueError("`first_rollout_timeout` must be positive.")
            if self.heartbeat_stale_after_s <= 0:
                raise ValueError("`heartbeat_stale_after_s` must be positive.")

        self.sequence_packing = bool(self.sequence_packing)

        if self.backend not in AVAILABLE_BACKENDS:
            raise ValueError(f"Backend {self.backend} is not recognized. Available backends: {AVAILABLE_BACKENDS}")
        if self.lmhead_chunksize is not None and self.lmhead_chunksize <= 0:
            raise ValueError("`lmhead_chunksize` must be > 0 when specified.")
        if self.quantization_group_size is not None and self.quantization_group_size <= 0:
            raise ValueError("`quantization_group_size` must be > 0 when specified.")
        validate_quantization_bits(self.quantization_mode, self.quantization_bits)
        if not np.isfinite(float(self.eyvan_track_flush_interval_s)) or float(self.eyvan_track_flush_interval_s) <= 0:
            raise ValueError("`eyvan_track_flush_interval_s` must be a finite number > 0.")
        self._validate_data_lane_config()

    def _validate_data_lane_config(self) -> None:
        """Validate the grain data-lane and assistant-only supervision fields.

        Raises:
            ValueError: On out-of-range values or when both grain lanes are configured.
        """
        arrayrecord_set = bool(self.arrayrecord_train_files or self.arrayrecord_train_datasets)
        if arrayrecord_set and self.parquetra_train_datasets:
            raise ValueError(
                "`arrayrecord_train_*` and `parquetra_train_datasets` are mutually exclusive; set only one grain lane."
            )
        for name in ("zero_supervision_report_fraction", "zero_supervision_abort_fraction"):
            value = getattr(self, name)
            if value is not None and (
                not _is_real_number(value) or not np.isfinite(float(value)) or not (0.0 <= float(value) <= 1.0)
            ):
                raise ValueError(f"`{name}` must be None or within [0, 1], got {value!r}.")
        for name, min_val in (
            ("zero_supervision_dump_limit", 0),
            ("arrayrecord_num_threads", 1),
            ("arrayrecord_prefetch_buffer", 0),
            ("parquetra_pack_seq_len", 0),
            ("parquetra_pack_embed_cap", 0),
            ("parquetra_pack_misfit_patience", 1),
            ("parquetra_mp_workers", 0),
            ("parquetra_fast_tokenizer_verify_rows", 1),
        ):
            value = getattr(self, name)
            if isinstance(value, bool | np.bool_):
                raise TypeError(f"`{name}` must be an int, got {type(value).__name__}: {value!r}")
            if int(value) < min_val:
                raise ValueError(f"`{name}` must be >= {min_val}.")
        rate = self.arrayrecord_read_rate_limit_mb_per_sec
        if rate is not None:
            if not _is_real_number(rate) or rate < 0 or not np.isfinite(rate):
                raise ValueError(
                    "`arrayrecord_read_rate_limit_mb_per_sec` must be None, 0, or a positive finite number."
                )
        burst = self.arrayrecord_read_rate_burst_seconds
        if not _is_real_number(burst) or not np.isfinite(float(burst)) or float(burst) <= 0:
            raise ValueError("`arrayrecord_read_rate_burst_seconds` must be a finite number > 0.")

    def _setup_distributed(self):
        """
        Configure JAX for distributed training.

        This method initializes the JAX distributed configuration which handles:
        - Multi-host setup for distributed training
        - Device mesh creation for model parallelism
        - Communication backend configuration
        - Process coordination setup

        The actual implementation is delegated to JaxDistributedConfig.
        """

        JaxDistributedConfig.initialize(self.jax_distributed_config)

    def _build_optimizer_kwargs(self) -> dict[str, tp.Any]:
        """Build optimizer keyword arguments from the current live fields."""
        extra_optimizer_kwargs = self.extra_optimizer_kwargs if self.extra_optimizer_kwargs is not None else {}
        own_optimizer_kwargs = {
            "learning_rate": self.learning_rate,
            "learning_rate_end": self.learning_rate_end,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "warmup_steps": self.warmup_steps,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "weight_decay": self.weight_decay,
            "steps": self.max_training_steps,
            "clip_grad": self.clip_grad,
            "mu_dtype": _parse_dtype(self.tx_mu_dtype),
        }
        # Extra kwargs must not silently override TrainingArguments fields; unset tx_mu_dtype may be filled.
        colliding = {
            key: (own_optimizer_kwargs[key], value)
            for key, value in extra_optimizer_kwargs.items()
            if key in own_optimizer_kwargs
            and not (key == "mu_dtype" and own_optimizer_kwargs[key] is None)
            and not _same_optimizer_kwarg(own_optimizer_kwargs[key], value)
        }
        if colliding:
            details = "; ".join(
                f"extra_optimizer_kwargs[{key!r}]={extra!r} would override "
                f"TrainingArguments.{_OWN_OPTIMIZER_FIELD.get(key, key)}={own!r}"
                for key, (own, extra) in sorted(colliding.items())
            )
            raise ValueError(
                "extra_optimizer_kwargs collides with TrainingArguments' own optimizer settings: "
                f"{details}. Set the TrainingArguments field directly, or pass optimizer-specific settings under "
                "a name that does not shadow a TrainingArguments field."
            )
        return {**own_optimizer_kwargs, **extra_optimizer_kwargs}

    def _setup_optimizer(self):
        """
        Configure optimizer and learning rate scheduler settings.

        This method prepares the optimizer_kwargs dictionary with all necessary
        parameters for optimizer creation, including:
        - Learning rate and schedule parameters
        - Weight decay and gradient clipping
        - Optimizer-specific settings from extra_optimizer_kwargs
        - Data type specifications for optimizer states

        The actual optimizer creation is deferred until training setup.
        """
        self.optimizer_kwargs = self._build_optimizer_kwargs()

    def _setup_logging(self):
        """
        Configure logging infrastructure for training monitoring.

        This method handles the setup of various logging backends and ensures
        compatibility with performance mode:
        - Disables WandB in performance mode to reduce overhead
        - Disables metrics reporting in performance mode
        - Configures appropriate logging levels and destinations

        Performance mode prioritizes speed over detailed monitoring.
        """
        if self.use_wandb and self.performance_mode:
            logger.info("WandB logging disabled due to performance mode")
            self.use_wandb = False
        if self.performance_mode and self.use_eyvan_track is not False:
            if self.use_eyvan_track is True:
                logger.info("Eyvan tracking disabled due to performance mode")
            self.use_eyvan_track = False
        if self.report_metrics and self.performance_mode:
            logger.info("Metrics reporting disabled due to performance mode")
            self._can_log_metrics = False

    def _ensure_variables(self):
        """
        Ensure all configuration variables are properly initialized.

        This method:
        - Converts string representations to proper types (e.g., PartitionSpec)
        - Sets default values for optional parameters
        - Initializes complex configuration objects (e.g., LossConfig)
        - Normalizes configuration values for consistency

        This ensures the configuration is ready for use by the trainer.
        """

        def _coerce_float(value: tp.Any) -> tp.Any:
            """Best-effort coercion of a value to a Python float.

            Handles numeric types, NumPy scalars, and whitespace-stripped
            strings. Returns the original value unchanged if conversion is
            not possible (e.g., non-numeric strings, booleans, None).

            Args:
                value: The value to coerce.

            Returns:
                A Python float if conversion succeeds, otherwise the
                original value.
            """
            if value is None:
                return None
            if isinstance(value, bool):
                return value
            if isinstance(value, (float, int, np.floating, np.integer)):
                return float(value)
            if isinstance(value, str):
                stripped = value.strip()
                if not stripped:
                    return value
                try:
                    return float(stripped)
                except ValueError:
                    return value
            return value

        def _coerce_int(value: tp.Any) -> tp.Any:
            """Best-effort coercion of a value to a Python int.

            Handles int/float types, NumPy scalars, and whitespace-stripped
            strings. Floats are converted only when they represent whole
            numbers. Returns the original value unchanged if conversion is
            not possible.

            Args:
                value: The value to coerce.

            Returns:
                A Python int if conversion succeeds, otherwise the original
                value.
            """
            if value is None:
                return None
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, np.integer)):
                return int(value)
            if isinstance(value, float) and value.is_integer():
                return int(value)
            if isinstance(value, str):
                stripped = value.strip()
                if not stripped:
                    return value
                try:
                    return int(stripped)
                except ValueError:
                    try:
                        casted = float(stripped)
                    except ValueError:
                        return value
                    return int(casted) if casted.is_integer() else value
            return value

        self.learning_rate = _coerce_float(self.learning_rate)
        self.learning_rate_end = _coerce_float(self.learning_rate_end)
        self.weight_decay = _coerce_float(self.weight_decay)
        self.clip_grad = _coerce_float(self.clip_grad)
        self.warmup_steps = _coerce_int(self.warmup_steps)
        self.gradient_accumulation_steps = _coerce_int(self.gradient_accumulation_steps)
        self.lmhead_chunksize = _coerce_int(self.lmhead_chunksize)
        self.quantization_group_size = _coerce_int(self.quantization_group_size)
        self.quantization_bits = _coerce_int(self.quantization_bits)
        self.total_batch_size = _coerce_int(self.total_batch_size)
        self.eval_batch_size = _coerce_int(self.eval_batch_size)
        self.max_length = _coerce_int(self.max_length)
        self.log_steps = _coerce_int(self.log_steps)
        self.report_steps = _coerce_int(self.report_steps)
        self.eyvan_track_flush_interval_s = _coerce_float(self.eyvan_track_flush_interval_s)
        self.tx_mu_dtype = _parse_dtype(self.tx_mu_dtype)

        if self.use_eyvan_track is not None and not isinstance(self.use_eyvan_track, bool):
            raise TypeError(
                "`use_eyvan_track` must be a bool or None, got "
                f"{type(self.use_eyvan_track).__name__}: {self.use_eyvan_track!r}"
            )
        for name in (
            "eyvan_track_uri",
            "eyvan_track_project",
            "eyvan_track_name",
            "eyvan_track_group",
            "eyvan_track_owner",
            "eyvan_track_experiment",
        ):
            value = getattr(self, name, None)
            if value is not None:
                if not isinstance(value, str):
                    raise TypeError(f"`{name}` must be a string when provided, got {type(value).__name__}: {value!r}")
                setattr(self, name, value.strip() or None)
        from easydel.trainers.eyvan_tracker import normalize_visibility

        self.eyvan_track_visibility = normalize_visibility(
            self.eyvan_track_visibility,
            field_name="eyvan_track_visibility",
        )
        if self.eyvan_track_tags is not None:
            if isinstance(self.eyvan_track_tags, str):
                self.eyvan_track_tags = [self.eyvan_track_tags]
            elif isinstance(self.eyvan_track_tags, collections.abc.Iterable):
                self.eyvan_track_tags = [str(tag) for tag in self.eyvan_track_tags]
            else:
                raise TypeError(
                    "`eyvan_track_tags` must be a sequence of strings when provided, got "
                    f"{type(self.eyvan_track_tags).__name__}."
                )
        if not _is_real_number(self.eyvan_track_flush_interval_s):
            raise TypeError(
                "`eyvan_track_flush_interval_s` must be a number, got "
                f"{type(self.eyvan_track_flush_interval_s).__name__}: {self.eyvan_track_flush_interval_s!r}"
            )
        self.eyvan_report_progress = bool(self.eyvan_report_progress)

        for name in ("learning_rate", "weight_decay"):
            value = getattr(self, name, None)
            if not _is_real_number(value):
                raise TypeError(f"`{name}` must be a number, got {type(value).__name__}: {value!r}")

        if self.learning_rate_end is not None and not _is_real_number(self.learning_rate_end):
            raise TypeError(
                "`learning_rate_end` must be a number when provided, got "
                f"{type(self.learning_rate_end).__name__}: {self.learning_rate_end!r}"
            )

        if self.param_lr_multipliers is not None:
            if not isinstance(self.param_lr_multipliers, dict):
                raise TypeError(
                    "`param_lr_multipliers` must be a dict[str, float] when provided, got "
                    f"{type(self.param_lr_multipliers).__name__}."
                )
            self.param_lr_multipliers = {str(k): float(v) for k, v in self.param_lr_multipliers.items()}

        if self.no_weight_decay_patterns is not None:
            if isinstance(self.no_weight_decay_patterns, str):
                self.no_weight_decay_patterns = [self.no_weight_decay_patterns]
            else:
                self.no_weight_decay_patterns = [str(p) for p in self.no_weight_decay_patterns]

        self.optimizer_stochastic_rounding = bool(self.optimizer_stochastic_rounding)
        if not _is_real_int(self.optimizer_stochastic_rounding_seed):
            raise TypeError(
                "`optimizer_stochastic_rounding_seed` must be an int, got "
                f"{type(self.optimizer_stochastic_rounding_seed).__name__}: {self.optimizer_stochastic_rounding_seed!r}"
            )
        self.optimizer_stochastic_rounding_seed = int(self.optimizer_stochastic_rounding_seed)

        if self.clip_grad is not None and not _is_real_number(self.clip_grad):
            raise TypeError(
                f"`clip_grad` must be a number when provided, got {type(self.clip_grad).__name__}: {self.clip_grad!r}"
            )

        for name in (
            "warmup_steps",
            "gradient_accumulation_steps",
            "total_batch_size",
            "max_length",
            "log_steps",
            "report_steps",
        ):
            value = getattr(self, name, None)
            if not _is_real_int(value):
                raise TypeError(f"`{name}` must be an int, got {type(value).__name__}: {value!r}")

        for name in ("eval_batch_size", "lmhead_chunksize", "quantization_group_size", "quantization_bits"):
            value = getattr(self, name, None)
            if value is not None and not _is_real_int(value):
                raise TypeError(f"`{name}` must be an int when provided, got {type(value).__name__}: {value!r}")

        if isinstance(self.quantization_mode, str):
            quantization_mode = self.quantization_mode.strip().lower()
            self.quantization_mode = tp.cast(QuantizationMode | None, quantization_mode or None)
        if self.quantization_mode is not None and self.quantization_mode not in STE_QAT_QUANTIZATION_MODES:
            raise ValueError(
                f"`quantization_mode` must be one of {STE_QAT_QUANTIZATION_MODES_DOC}, got {self.quantization_mode!r}."
            )

        self.step_partition_spec = _parse_partition_spec(self.step_partition_spec)

        self.eval_batch_size = self.eval_batch_size if self.eval_batch_size is not None else self.total_batch_size
        if self.pose is None:
            self.pose = PoSEConfig()
        elif isinstance(self.pose, dict):
            self.pose = PoSEConfig.from_dict(self.pose)
        if self.randomized_yarn is None:
            self.randomized_yarn = RandomizedYaRNConfig()
        elif isinstance(self.randomized_yarn, dict):
            self.randomized_yarn = RandomizedYaRNConfig.from_dict(self.randomized_yarn)
        if self.pose.enabled and self.randomized_yarn.enabled:
            raise ValueError(
                "`pose.enabled` and `randomized_yarn.enabled` are mutually exclusive: both rewrite position_ids."
            )
        if self.process_encoder is None:
            self.process_encoder = ProcessEncoderConfig()
        elif isinstance(self.process_encoder, dict):
            self.process_encoder = ProcessEncoderConfig.from_dict(self.process_encoder)
        if self.loss_config is None:
            self.loss_config = LossConfig()
        if isinstance(self.loss_config, dict):
            self.loss_config = LossConfig(**self.loss_config)
        if self.generation_interval is not None and self.generation_interval <= 0:
            logger.warning("`generation_interval` must be positive; disabling preview generation.")
            self.generation_interval = None
        if self.benchmark_interval is not None and self.benchmark_interval <= 0:
            logger.warning("`benchmark_interval` must be positive; disabling benchmark hooks.")
            self.benchmark_interval = None
        if self.generation_num_prompts is not None:
            self.generation_num_prompts = max(1, int(self.generation_num_prompts))
        if self.benchmarks is None:
            self.benchmarks = []
        elif isinstance(self.benchmarks, collections.abc.Mapping):
            self.benchmarks = [dict(self.benchmarks)]
        elif isinstance(self.benchmarks, collections.abc.Sequence) and not isinstance(self.benchmarks, (str, bytes)):
            self.benchmarks = [dict(benchmark) for benchmark in self.benchmarks]
        else:
            raise TypeError("`benchmarks` must be a BenchmarkConfig or a sequence of BenchmarkConfig values.")
        normalize_benchmark_configs(self.benchmarks)  # early validation; resolved again at runtime
        if self.esurge_max_num_seq_buckets is not None:
            self.esurge_max_num_seq_buckets = [int(v) for v in self.esurge_max_num_seq_buckets]
        if self.esurge_recurrent_prefix_snapshots is not None:
            if (
                isinstance(self.esurge_recurrent_prefix_snapshots, bool)
                or int(self.esurge_recurrent_prefix_snapshots) < 0
            ):
                raise ValueError(
                    "`esurge_recurrent_prefix_snapshots` must be a non-negative integer when provided, "
                    f"got {self.esurge_recurrent_prefix_snapshots!r}."
                )
            self.esurge_recurrent_prefix_snapshots = int(self.esurge_recurrent_prefix_snapshots)
        if self.esurge_decode_prefix_snapshots is not None:
            self.esurge_decode_prefix_snapshots = bool(self.esurge_decode_prefix_snapshots)
        if self.esurge_snapshot_aware_routing is not None:
            self.esurge_snapshot_aware_routing = bool(self.esurge_snapshot_aware_routing)
        if self.esurge_dp_admission_hold is not None:
            if isinstance(self.esurge_dp_admission_hold, bool) or int(self.esurge_dp_admission_hold) < 0:
                raise ValueError(
                    "`esurge_dp_admission_hold` must be a non-negative integer when provided, "
                    f"got {self.esurge_dp_admission_hold!r}."
                )
            self.esurge_dp_admission_hold = int(self.esurge_dp_admission_hold)
        if self.esurge_data_parallelism_axis is not None:
            self.esurge_data_parallelism_axis = str(self.esurge_data_parallelism_axis).strip()
            if not self.esurge_data_parallelism_axis:
                raise ValueError("`esurge_data_parallelism_axis` must be a non-empty string when provided.")
        if self.esurge_sharding_axis_dims is not None or self.esurge_sharding_dcn_axis_dims is not None:
            from easydel.infra.mixins._inference_sharding import normalize_sharding_axis_dims

            if self.esurge_sharding_axis_dims is not None:
                self.esurge_sharding_axis_dims = normalize_sharding_axis_dims(
                    self.esurge_sharding_axis_dims,
                    field_name="esurge_sharding_axis_dims",
                )
            if self.esurge_sharding_dcn_axis_dims is not None:
                self.esurge_sharding_dcn_axis_dims = normalize_sharding_axis_dims(
                    self.esurge_sharding_dcn_axis_dims,
                    field_name="esurge_sharding_dcn_axis_dims",
                )
        self.dynamic_sequence_buckets = bool(self.dynamic_sequence_buckets)
        if self.sequence_length_buckets is not None:
            from ._shared.sequence_bucketing import normalize_sequence_length_buckets

            self.sequence_length_buckets = normalize_sequence_length_buckets(self.sequence_length_buckets)
        self.esurge_distributed_coordination = tp.cast(
            tp.Literal["replicated", "zmq"],
            str(self.esurge_distributed_coordination or "replicated").strip().lower(),
        )
        if self.esurge_distributed_coordination not in {"replicated", "zmq"}:
            raise ValueError(
                "`esurge_distributed_coordination` must be 'replicated' or 'zmq', "
                f"got {self.esurge_distributed_coordination!r}."
            )
        if (
            isinstance(self.esurge_distributed_control_port, bool)
            or not isinstance(self.esurge_distributed_control_port, int)
            or not 1 <= int(self.esurge_distributed_control_port) <= 65535
        ):
            raise ValueError(
                "`esurge_distributed_control_port` must be an integer in [1, 65535], "
                f"got {self.esurge_distributed_control_port!r}."
            )
        if self.esurge_distributed_auth_token is not None:
            if not isinstance(self.esurge_distributed_auth_token, str):
                raise TypeError(
                    "`esurge_distributed_auth_token` must be a string when provided, got "
                    f"{type(self.esurge_distributed_auth_token).__name__}."
                )
            self.esurge_distributed_auth_token = self.esurge_distributed_auth_token.strip() or None
        self.continuous_batching = bool(self.continuous_batching)
        if self.turn_timeout_seconds is not None:
            if isinstance(self.turn_timeout_seconds, bool) or float(self.turn_timeout_seconds) <= 0.0:
                raise ValueError(f"`turn_timeout_seconds` must be positive; got {self.turn_timeout_seconds!r}.")
            self.turn_timeout_seconds = float(self.turn_timeout_seconds)
        if self.straggler_cutoff_ratio is not None:
            if isinstance(self.straggler_cutoff_ratio, bool) or not 0.0 < float(self.straggler_cutoff_ratio) <= 1.0:
                raise ValueError(f"`straggler_cutoff_ratio` must be in (0, 1]; got {self.straggler_cutoff_ratio!r}.")
            self.straggler_cutoff_ratio = float(self.straggler_cutoff_ratio)
        if isinstance(self.straggler_grace_seconds, bool) or float(self.straggler_grace_seconds) < 0.0:
            raise ValueError(f"`straggler_grace_seconds` must be non-negative; got {self.straggler_grace_seconds!r}.")
        self.straggler_grace_seconds = float(self.straggler_grace_seconds)

        def _inherit_generation_attr(attr, fallback_name):
            """Copy a fallback attribute into a generation attribute if unset.

            Sets ``self.<attr>`` to ``self.<fallback_name>`` when the
            generation attribute is None and the fallback holds a
            non-None, non-False value.

            Args:
                attr: Name of the generation attribute to populate.
                fallback_name: Name of the legacy/alternative attribute to
                    read from.
            """
            current = getattr(self, attr, None)
            if current is None and hasattr(self, fallback_name):
                fallback_value = getattr(self, fallback_name)
                if fallback_value is not None and fallback_value is not False:
                    setattr(self, attr, fallback_value)

        _inherit_generation_attr("generation_num_return_sequences", "num_generations_per_prompt")
        _inherit_generation_attr("generation_num_return_sequences", "num_return_sequences")
        _inherit_generation_attr("generation_top_p", "top_p")
        _inherit_generation_attr("generation_top_k", "top_k")
        _inherit_generation_attr("generation_presence_penalty", "presence_penalty")
        _inherit_generation_attr("generation_frequency_penalty", "frequency_penalty")
        _inherit_generation_attr("generation_repetition_penalty", "repetition_penalty")
        _inherit_generation_attr("generation_temperature", "temperature_sampling")
        _inherit_generation_attr("generation_max_new_tokens", "max_completion_length")

        self.generation_top_p = _coerce_float(self.generation_top_p)
        self.generation_temperature = _coerce_float(self.generation_temperature)
        self.generation_top_k = _coerce_int(self.generation_top_k)
        self.generation_presence_penalty = _coerce_float(self.generation_presence_penalty)
        self.generation_frequency_penalty = _coerce_float(self.generation_frequency_penalty)
        self.generation_repetition_penalty = _coerce_float(self.generation_repetition_penalty)
        self.generation_num_return_sequences = _coerce_int(self.generation_num_return_sequences)
        self.generation_max_new_tokens = _coerce_int(self.generation_max_new_tokens)

        if self.generation_extra_kwargs is not None and not isinstance(
            self.generation_extra_kwargs, collections.abc.Mapping
        ):
            raise TypeError(
                "`generation_extra_kwargs` must be a mapping when provided, got "
                f"{type(self.generation_extra_kwargs).__name__}: {self.generation_extra_kwargs!r}"
            )
        generation_extra_kwargs = dict(self.generation_extra_kwargs or {})

        generation_kwargs = getattr(self, "generation_kwargs", None)
        if generation_kwargs is not None:
            if not isinstance(generation_kwargs, collections.abc.Mapping):
                raise TypeError(
                    "`generation_kwargs` must be a mapping when provided, got "
                    f"{type(generation_kwargs).__name__}: {generation_kwargs!r}"
                )
            generation_extra_kwargs.update(generation_kwargs)

        for attr_name, kwarg_name in (("min_p", "min_p"),):
            value = getattr(self, attr_name, None)
            if value is not None and kwarg_name not in generation_extra_kwargs:
                generation_extra_kwargs[kwarg_name] = value
        for attr_name, kwarg_name in (
            ("presence_penalty", "presence_penalty"),
            ("frequency_penalty", "frequency_penalty"),
            ("repetition_penalty", "repetition_penalty"),
        ):
            value = getattr(self, attr_name, None)
            generation_value = getattr(self, f"generation_{attr_name}", None)
            if value is not None and generation_value is None and kwarg_name not in generation_extra_kwargs:
                generation_extra_kwargs[kwarg_name] = value
        self.generation_extra_kwargs = generation_extra_kwargs or None

        if self.generation_do_sample is None:
            if any(
                getattr(self, name, None) is not None
                for name in ("generation_top_p", "generation_top_k", "generation_temperature")
            ):
                self.generation_do_sample = True
        if self.generation_do_sample is None and hasattr(self, "do_sample"):
            do_sample = getattr(self, "do_sample", None)
            if do_sample is not None:
                self.generation_do_sample = do_sample

    @staticmethod
    def _time_to_seconds(time_str: str) -> int:
        """
        Convert a human-readable time string to seconds.

        Supports various time formats:
        - Days: "1d", "2day", "3days"
        - Hours: "23h", "2hour", "3hours"
        - Minutes: "50min", "30m", "45minutes"
        - Seconds: "30s", "120sec", "60seconds"
        - Compound durations: "1d2h30m", "2 hours 30 minutes"

        Args:
            time_str: The time string to convert

        Returns:
            int: The equivalent time in seconds

        Raises:
            ValueError: If the time format is not recognized

        Example:
            >>> _time_to_seconds("2h30min")
            9000
            >>> _time_to_seconds("90min")
            5400
        """
        unit_to_seconds = {
            "d": 86400,
            "day": 86400,
            "days": 86400,
            "h": 3600,
            "hour": 3600,
            "hours": 3600,
            "min": 60,
            "m": 60,
            "minute": 60,
            "minutes": 60,
            "s": 1,
            "sec": 1,
            "second": 1,
            "seconds": 1,
        }
        units = "|".join(sorted(unit_to_seconds, key=len, reverse=True))
        token = rf"(\d+)\s*({units})"
        if not isinstance(time_str, str) or re.fullmatch(rf"\s*(?:{token}\s*)+", time_str.lower()) is None:
            raise ValueError("Invalid time format. Use a duration such as `1d`, `2h30m`, `50min`, or `30s`.")
        return sum(int(value) * unit_to_seconds[unit] for value, unit in re.findall(token, time_str.lower()))

    def get_path(self) -> ePathLike:
        """Get the path to the checkpoint directory.

        Returns:
            ePathLike: The path to the checkpoint directory, combining
                      save_directory and model_name.

        Note:
            Creates a model-specific subdirectory within the main save directory.
        """
        return ePath(self.save_directory) / self.model_name  # pyright: ignore[reportReturnType]

    def ensure_checkpoint_path(self):
        """Create the checkpoint directory if it doesn't exist.

        Ensures the full checkpoint path including parent directories
        exists on the filesystem. Safe to call multiple times.

        Note:
            Uses mkdir with parents=True to create full directory tree.
        """
        path = self.get_path()
        path.mkdir(parents=True, exist_ok=True)

    def get_tx_template(self, possible_max: int | None = None) -> GradientTransformation:
        """Get the optimizer transformation without a specific step count.

        Useful for creating a template optimizer when the total number of
        training steps is not yet known (e.g., during checkpoint loading).

        Args:
            possible_max: Maximum step count to use. Defaults to 2^63-1.

        Returns:
            GradientTransformation: The configured Optax optimizer chain.
        """
        if possible_max is None:
            possible_max = 2**63 - 1
        optimizer = self.get_optimizer_and_scheduler(possible_max)[0]
        if self.pruning_module is not None:
            optimizer = self.pruning_module.wrap_optax(optimizer)
        return optimizer

    def get_optimizer_and_scheduler(self, steps: int | None = None):
        """
        Create and return the optimizer and learning rate scheduler.

        This method uses the OptimizerFactory to create the configured optimizer
        and scheduler based on the training arguments. It handles:
        - Standard optimizers (AdamW, SGD, etc.)
        - Learning rate schedules (linear, cosine, constant)
        - Gradient clipping and weight decay
        - Custom optimizers and schedulers

        Args:
            steps: Optional override for the number of training steps.
                   If not provided, uses the value from self.optimizer_kwargs.

        Returns:
            tuple: A tuple of (optimizer, scheduler) where:
                - optimizer: Optax GradientTransformation
                - scheduler: Learning rate schedule function

        Note:
            The optimizer is an Optax transformation chain that may include
            gradient clipping, weight decay, and other transformations.
        """

        optimizer_kwargs = deepcopy(self._build_optimizer_kwargs())
        if steps is not None:
            optimizer_kwargs["steps"] = steps
        scheduler = optimizer_kwargs.pop("scheduler", None)
        if scheduler == "none":
            scheduler = None
        if scheduler == EasyDeLSchedulers.NONE:
            scheduler = None
        warmup_steps = optimizer_kwargs.pop("warmup_steps", None)
        scheduler_config = SchedulerConfig(
            scheduler_type=scheduler,
            steps=optimizer_kwargs.pop("steps"),
            learning_rate=optimizer_kwargs.pop("learning_rate"),
            learning_rate_end=optimizer_kwargs.pop("learning_rate_end"),
            warmup_steps=warmup_steps or None,
            exponent=optimizer_kwargs.pop("exponent", 1),
        )
        optimizer_kwargs.pop("gradient_accumulation_steps", 0)
        optimizer, scheduler = OptimizerFactory.create(
            optimizer_type=optimizer_kwargs.pop("optimizer"),
            scheduler_config=scheduler_config,
            clip_grad=optimizer_kwargs.pop("clip_grad"),
            weight_decay=optimizer_kwargs.pop("weight_decay"),
            no_weight_decay_patterns=self.no_weight_decay_patterns,
            param_lr_multipliers=self.param_lr_multipliers,
            stochastic_rounding=self.optimizer_stochastic_rounding,
            stochastic_rounding_seed=self.optimizer_stochastic_rounding_seed,
            custom_scheduler=self.custom_scheduler,
            **optimizer_kwargs,
        )
        return optimizer, scheduler

    def get_streaming_checkpointer(self):
        """Get the asynchronous checkpoint manager.

        Returns:
            AsyncCheckpointManager: The checkpoint manager for handling
                                   asynchronous model checkpointing.

        Note:
            The AsyncCheckpointManager allows non-blocking checkpoint
            saves during training, improving training efficiency.
        """
        if self._im_a_hidden_checkpoint_manager is not None:
            return self._im_a_hidden_checkpoint_manager

        save_directory = self._get_save_directory()
        if save_directory is None:
            raise ValueError("A save_directory and model_name are required to create a checkpoint manager.")
        self._im_a_hidden_checkpoint_manager = Checkpointer(
            base_path=str(save_directory),
            save_interval=self.get_save_interval_timedelta(),
            step_policies=self.get_checkpoint_policies(),
        )

        return self._im_a_hidden_checkpoint_manager

    def get_checkpoint_policies(self):
        """Convert save_steps configuration to CheckpointInterval policies.

        Returns:
            list[CheckpointInterval]: List of checkpoint interval policies.
                Returns empty list if save_steps is None.

        Example:
            >>> args = TrainingArguments(save_steps=1000)
            >>> policies = args.get_checkpoint_policies()
            >>> # Returns: [CheckpointInterval(every=1000, until=None)]
        """
        from spectrax.serialization import CheckpointInterval

        if self.save_steps is None:
            return []
        return [CheckpointInterval(every=self.save_steps, until=None)]

    def get_save_interval_timedelta(self):
        """Get time-based checkpoint save interval as timedelta.

        Returns:
            timedelta | None: Time interval for temporary checkpoints,
                or None if no time-based saving is configured.

        Note:
            Currently returns None. Can be extended to support
            time-based checkpoint saving via new TrainingArguments field.
        """
        if self.save_interval_minutes is not None:
            return datetime.timedelta(minutes=self.save_interval_minutes)
        return None

    @property
    def _tensorboard(self):
        """Lazy initialization of the SpectraX TensorBoard writer.

        Returns:
            SummaryWriter | None: TensorBoard writer instance, or None if the
                save path is not configured or metrics logging is disabled on
                this worker.
        """
        if not self.can_log_metrics:
            return None
        writer = self.__dict__.get("_tensorboard_writer")
        if writer is not None:
            return writer
        from easydel.utils.helpers import SummaryWriter

        path = self._get_save_directory(create=True)
        if path is None:
            return None
        writer = SummaryWriter(log_dir=str(path))
        self.__dict__["_tensorboard_writer"] = writer
        weakref.finalize(self, _close_summary_writer, writer)
        return writer

    def get_tensorboard(self) -> SummaryWriter | None:
        """Get the SpectraX TensorBoard SummaryWriter for logging metrics.

        Returns:
            SummaryWriter | None: The TensorBoard writer instance, or None if it
                is not available, not configured, or disabled for this worker.
        """
        if not self.can_log_metrics:
            return None
        try:
            return self._tensorboard
        except ModuleNotFoundError:
            return None

    def close_tensorboard(self) -> None:
        """Flush and close the cached TensorBoard SummaryWriter, if one was opened."""
        writer = self.__dict__.pop("_tensorboard_writer", None)
        _close_summary_writer(writer)

    @staticmethod
    def resolve_eyvan_storage_path(
        *parts: str,
        region: str | None = None,
        zone: str | None = None,
        create: bool | None = None,
        **kwargs: tp.Any,
    ) -> str:
        """Resolve a regional Eyvan GCS path (``gs://eyvan_<region>/...``) for checkpoints or datasets.

        Delegates lazily to :func:`easydel.utils.eyvan_helpers.storage_path` so
        calling this helper never pulls in ``eyvan.sdk``, ``fastapi``, or ``uvicorn``.

        Args:
            *parts: Relative object path segments appended under the regional bucket
                (e.g. ``args.resolve_eyvan_storage_path("checkpoints", "qwen3-8b")``).
            region: Optional GCP region override (auto-detected when omitted).
            zone: Optional GCP zone override (implies its parent region).
            create: Consent-by-default bucket creation policy (``True``, ``False``, or ``None``).
            **kwargs: Additional keyword arguments forwarded to
                :func:`easydel.utils.eyvan_helpers.storage_path`.

        Returns:
            Canonical ``gs://`` URI string.
        """
        from easydel.utils.eyvan_helpers import storage_path

        return storage_path(*parts, region=region, zone=zone, create=create, **kwargs)

    @property
    def eyvan_tracker(self) -> EyvanTracker:
        """Return the unified :class:`EyvanTracker` attached to this configuration."""
        return EyvanTracker.for_arguments(self)

    @property
    def eyvan_tracking_enabled(self) -> bool:
        """Whether Eyvan experiment tracking is active for this process."""
        return self.eyvan_tracker.enabled

    def _bind_eyvan_runtime_context(
        self,
        *,
        trainer: tp.Any = None,
        model: tp.Any = None,
        env_name: tp.Any = None,
        extra_trainer_tags: tp.Iterable[str] | None = None,
        auto_run_name: str | None = None,
    ) -> None:
        """Record lightweight trainer/model/env metadata on :attr:`eyvan_tracker`."""
        self.eyvan_tracker.bind_context(
            trainer=trainer,
            model=model,
            env_name=env_name,
            extra_trainer_tags=extra_trainer_tags,
            auto_run_name=auto_run_name,
        )

    def resolve_eyvan_run_name(
        self,
        *,
        trainer: tp.Any = None,
        model: tp.Any = None,
        trainer_slug: str | None = None,
    ) -> str:
        """Resolve and cache the human-readable Eyvan run name for this config instance."""
        return self.eyvan_tracker.resolve_run_name(trainer=trainer, model=model, trainer_slug=trainer_slug)

    def get_eyvan_track(
        self,
        *,
        trainer: tp.Any = None,
        model: tp.Any = None,
        env_name: str | None = None,
    ):
        """Lazily initialize and return the cached Eyvan tracking :class:`~eyvan.track.Run`."""
        return self.eyvan_tracker.ensure_run(trainer=trainer, model=model, env_name=env_name)

    def close_eyvan_track(self, status: str = "finished") -> None:
        """Idempotently flush, finish, and clear the cached Eyvan tracking run."""
        self.eyvan_tracker.close(status=status)

    def get_wandb_init(self):
        """
        Initialize Weights & Biases for experiment tracking.

        This method creates a new WandB run with appropriate configuration:
        - Project name based on model name and optional prefix
        - Run name with timestamp if not specified
        - Configuration dictionary from training arguments
        - Standard tags for EasyDeL experiments

        The method handles process-level initialization, ensuring only the
        main process creates the WandB run in distributed settings.

        Returns:
            wandb.Run | None: The initialized WandB run object, or None if:
                - WandB is not installed
                - use_wandb is False
                - Not the main process and log_all_workers is False

        Note:
            WandB initialization is skipped in performance mode to reduce overhead.
        """
        if self.can_log_metrics:
            if not self.use_wandb:
                return None
            if wandb is None:
                warnings.warn(
                    "you have used `use_wandb=True` but you haven't install wandb.",
                    stacklevel=1,
                )
                return None
            wandb_name = self.wandb_name
            prefix = (self.trainer_prefix or "").strip()
            project_suffix = f"-{prefix}" if prefix else ""
            resolved_model_name = self.model_name if isinstance(self.model_name, str) and self.model_name else "model"
            safe_model_name = resolved_model_name.lower().replace("/", "-")
            if wandb_name is None:
                wandb_name = self.build_wandb_run_name(safe_model_name)
            else:
                wandb_name = wandb_name + "-" + safe_model_name
            return wandb.init(
                project=getattr(self, "wandb_project", None) or f"EasyDeL{project_suffix}",
                group=getattr(self, "wandb_run_group", None),
                config=trainer_logging_config(self.to_dict()),
                save_code=True,
                name=wandb_name,
                tags=["EasyDeL", "Jax", "Train", "LLM", "VLM"],
                entity=self.wandb_entity,
            )
        return None

    @staticmethod
    def _wandb_token(value: tp.Any, fallback: str = "na") -> str:
        """Normalize arbitrary config values into safe W&B name tokens."""
        if value is None:
            return fallback
        if hasattr(value, "value"):
            value = value.value
        token = str(value).strip().lower()
        token = token.replace("/", "-").replace(" ", "")
        token = re.sub(r"[^a-z0-9._-]", "-", token)
        token = re.sub(r"-{2,}", "-", token).strip("-")
        return token or fallback

    @staticmethod
    def _wandb_float_token(value: float | int | None, fallback: str = "none") -> str:
        """Format a numeric value as a compact string token for W&B run names.

        Args:
            value: The numeric value to format, or None.
            fallback: String to return when ``value`` is None.

        Returns:
            A compact string representation (e.g., ``"5e-05"``) or the
            fallback string.
        """
        if value is None:
            return fallback
        number = float(value)
        token = f"{number:g}".replace("+", "")
        return token

    def build_wandb_run_name(
        self,
        model_name: str,
        size_in_billion: float | None = None,
    ) -> str:
        """Build a structured default W&B run name.

        Format (when size_in_billion is provided):
            ``{model_name}-{size}b-b{batch}-lr{lr}-tx-{optimizer}``
        Format (when size_in_billion is None):
            ``{model_name}-b{batch}-lr{lr}-tx-{optimizer}``
        """
        batch = int(self.total_batch_size)
        lr = self._wandb_float_token(self.learning_rate, fallback="none")
        optimizer = self._wandb_token(self.optimizer, fallback="NA")
        if size_in_billion is not None:
            size = self._wandb_float_token(size_in_billion)
            return f"{model_name}-{size}b-b{batch}-lr{lr}-tx-{optimizer}"
        return f"{model_name}-b{batch}-lr{lr}-tx-{optimizer}"

    def ensure_training_time_limit(self, time_passed):
        """Check if training has exceeded the configured time limit.

        Args:
            time_passed: Elapsed training time in seconds.

        Raises:
            EasyDeLTimerError: If elapsed time exceeds training_time_limit.
        """
        if self.training_time_limit is not None and time_passed > self._time_to_seconds(self.training_time_limit):
            raise EasyDeLTimerError("Time Out")

    def log_metrics(
        self,
        metrics: MetricsType,
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
        *,
        axes: tp.Mapping[str, float | int] | None = None,
    ):
        """
        Log metrics to configured logging backends.

        This method handles logging to multiple backends (WandB, TensorBoard,
        Eyvan) and supports various metric types including scalars, histograms,
        and distributions. It automatically filters and formats metrics for each
        backend's requirements.

        Args:
            metrics: Dictionary of metric names to values. Values can be:
                - Scalars (float, int)
                - Arrays (numpy, JAX arrays)
                - Histograms (tuple of bin_counts and bin_edges)
                - Tensors (automatically converted)
            step: The current training/evaluation step
            log_as: Special logging mode:
                - None: Regular step-based logging
                - "summary": Log as final summary
                - "config": Log as configuration
            axes: Optional extra x-axis values (e.g. ``{"tokens": ..., "wall_s": ...}``)
                forwarded to Eyvan tracking.

        Note:
            - Metrics are automatically filtered for None values
            - Array metrics are converted to appropriate formats
            - Gradient norm metrics are restructured for clarity
            - Logging only occurs if can_log_metrics is True
        """

        if self.can_log_metrics:
            filtered_metrics = {k: v for k, v in metrics.items() if v is not None}
            metrics = {self._restructure_metric_name(k): get_safe_arr(v) for k, v in filtered_metrics.items()}
            self._log_to_wandb(metrics, step, log_as)
            self._log_to_tensorboard(metrics, step, log_as)
            self._log_to_eyvan(metrics, step, log_as, axes=axes)

    def _restructure_metric_name(self, metric_name: str) -> str:
        """
        Restructures the metric name for logging.

        Args:
          metric_name (str): The original metric name.

        Returns:
          str: The restructured metric name.
        """
        if metric_name.startswith("train/grad_norm/"):
            return metric_name.replace("train/grad_norm/", "grad_norm/")
        return metric_name

    def log_weight_distribution(self, state, step: int):
        """
        Log weight distribution histograms and statistics.

        This method computes and logs detailed statistics about model weights,
        including histograms and summary statistics (mean, std, min, max).
        It's useful for monitoring training stability and detecting issues
        like gradient explosion or vanishing.

        Args:
            state: Model state containing parameters to analyze
            step: Current training step for logging

        Note:
            - Only logs at intervals defined by weight_distribution_log_steps
            - Uses weight_distribution_pattern to filter parameters
            - Computes statistics across all processes in distributed training
            - Logs both histograms and scalar statistics for each parameter
        """
        if self.weight_distribution_log_steps <= 0:
            return
        try:
            if (step % self.weight_distribution_log_steps) == 0:
                stats = compute_weight_stats(state.graphstate, self.weight_distribution_pattern)
                stats = jax.device_get(stats)

                metrics = {}
                for key, histogram in stats.items():
                    try:
                        if isinstance(histogram, MetricsHistogram):
                            path = key.replace("/", ".")
                            metrics[f"weights-histogram/{path}"] = (
                                histogram.bin_counts.tolist(),
                                histogram.bin_edges.tolist(),
                            )

                            base_path = key.removesuffix("/histogram").replace("/", ".")
                            metrics[f"weights-information/{base_path}/mean"] = float(
                                np.asarray(histogram.mean).reshape(()).item()
                            )
                            metrics[f"weights-information/{base_path}/std"] = float(
                                np.asarray(histogram.std).reshape(()).item()
                            )
                            metrics[f"weights-information/{base_path}/min"] = float(
                                np.asarray(histogram.min).reshape(()).item()
                            )
                            metrics[f"weights-information/{base_path}/max"] = float(
                                np.asarray(histogram.max).reshape(()).item()
                            )
                        else:
                            path = key.replace("/", ".")
                            metrics[f"weights-information/{path}"] = histogram
                    except Exception as e:
                        traceback.print_exc()
                        raise e

                self.log_metrics(metrics, step)

        except Exception as e:
            logger.warning(f"Failed to log weight distribution {e}...")

    def log_watchers(self, state, step: int):
        """Run all registered ``LogWatcher`` instances and log their metrics.

        Each watcher is only evaluated when ``step`` is a multiple of its
        ``interval``. Results are sent through the standard
        ``log_metrics`` pipeline (wandb / TensorBoard).

        Args:
            state: Model state whose ``graphstate`` contains the parameters.
            step: Current training step.
        """
        if not self.watchers:
            return
        try:
            metrics = run_watchers(self.watchers, state.graphstate, step)
            if metrics:
                metrics = jax.device_get(metrics)
                self.log_metrics(metrics, step)
        except Exception as e:
            logger.warning(f"Failed to log watchers: {e}...")

    def _log_to_wandb(
        self,
        metrics: dict[str, tp.Any],
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
    ):
        """
        Log metrics to Weights & Biases (wandb).

        This method processes the given metrics and logs them to wandb if it's enabled and properly initialized.

        Args:
            metrics: A dictionary of metrics to log. Keys are metric names, values are the metric values.
            step: The current step or iteration number.
            log_as: How to log the metrics
                (None for regular logging, "summary" for wandb.summary, "config" for wandb.config)
        """
        if self.use_wandb and wandb is not None:
            if log_as == "summary":
                wandb.summary.update(metrics)
            elif log_as == "config":
                wandb.config.update(metrics)
            else:
                wandb_metrics = {}
                for key, value in metrics.items():
                    try:
                        if isinstance(value, tuple) and len(value) == 2:
                            bin_counts, bin_edges = value
                            if isinstance(bin_counts, list | np.ndarray | jax.Array) and isinstance(
                                bin_edges, list | np.ndarray | jax.Array
                            ):
                                bin_counts = np.asarray(
                                    jax.device_get(bin_counts) if isinstance(bin_counts, jax.Array) else bin_counts
                                ).reshape(-1)
                                bin_edges = np.asarray(
                                    jax.device_get(bin_edges) if isinstance(bin_edges, jax.Array) else bin_edges
                                ).reshape(-1)
                                if bin_edges.dtype == jnp.bfloat16:
                                    bin_edges = bin_edges.astype(np.float32)
                                np_histogram = (bin_counts, bin_edges)

                                wandb_metrics[key] = wandb.Histogram(np_histogram=np_histogram)
                                continue

                        wandb_metrics[key] = (
                            self._create_wandb_histogram(value)
                            if isinstance(value, float | int | list | tuple | np.ndarray | np.generic | jax.Array)
                            else value
                        )

                    except Exception as e:
                        warnings.warn(f"Failed to log metric {key} to wandb: {e}", stacklevel=3)

                wandb_metrics = {k: v for k, v in wandb_metrics.items() if v is not None}

                try:
                    wandb.log(wandb_metrics, step=step)
                except Exception as e:
                    warnings.warn(f"Failed to log metrics to wandb: {e}", stacklevel=3)

    def _log_to_tensorboard(
        self,
        metrics: dict[str, tp.Any],
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
    ):
        """
        Log metrics to TensorBoard.

        Args:
            metrics: A dictionary of metrics to log
            step: The current step or iteration number
            log_as: Currently not used for TensorBoard
        """
        summary_writer = self.get_tensorboard()
        if summary_writer is not None:
            try:
                for key, value in metrics.items():
                    try:
                        if isinstance(value, float | int | np.floating | np.integer):
                            summary_writer.add_scalar(
                                key, float(value) if isinstance(value, np.floating) else value, step
                            )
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
                        warnings.warn(f"Failed to log metric {key} to TensorBoard: {e}", stacklevel=1)
            finally:
                summary_writer.flush()

    def _log_to_eyvan(
        self,
        metrics: dict[str, tp.Any],
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
        *,
        axes: tp.Mapping[str, float | int] | None = None,
    ) -> None:
        """Delegate metric logging and rank-0 progress reporting to :attr:`eyvan_tracker`."""
        self.eyvan_tracker.log_metrics(metrics, step, log_as, axes=axes)

    def log_eyvan_completions(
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
        """Record one LLM-RL completion group via :attr:`eyvan_tracker`."""
        return self.eyvan_tracker.log_completions(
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

    log_eyvan_completions._eyvan_tracker_delegate = True  # type: ignore[attr-defined]

    def log_eyvan_episode(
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
        """Record one completed RL episode via :attr:`eyvan_tracker`."""
        return self.eyvan_tracker.log_episode(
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

    log_eyvan_episode._eyvan_tracker_delegate = True  # type: ignore[attr-defined]

    def log_eyvan_rollout(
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
        """Record a sampled RL trajectory via :attr:`eyvan_tracker`."""
        return self.eyvan_tracker.log_rollout(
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

    log_eyvan_rollout._eyvan_tracker_delegate = True  # type: ignore[attr-defined]

    def log_eyvan_histogram(
        self,
        key: str,
        values: tp.Any,
        *,
        step: int | None = None,
        bins: int = 64,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> bool:
        """Record a numeric distribution histogram via :attr:`eyvan_tracker`."""
        return self.eyvan_tracker.log_histogram(key, values, step=step, bins=bins, axes=axes)

    log_eyvan_histogram._eyvan_tracker_delegate = True  # type: ignore[attr-defined]

    def _create_wandb_histogram(self, value):
        """Create a wandb.Histogram object from the given value.

        Args:
            value: The value to convert into a wandb.Histogram. Can be:
                  - JAX array
                  - NumPy array or generic
                  - Other numeric types

        Returns:
            wandb.Histogram | None: A wandb.Histogram object if successful,
                                   None if an error occurs.

        Note:
            Handles dtype conversion for bfloat16 to float32 for
            compatibility with wandb. Automatically moves JAX arrays to CPU.
        """
        try:
            if isinstance(value, jax.Array | np.ndarray | np.generic):
                value = np.array(jax.device_get(value))
                if value.dtype == jnp.bfloat16:
                    value = value.astype(np.float32)
                return wandb.Histogram(value)
            return value
        except Exception as e:
            warnings.warn(f"Failed to create wandb histogram: {e}", stacklevel=1)
            return None

    @classmethod
    def _dict_from_json_file(cls, json_file: str | os.PathLike):
        """Load a JSON file and return its contents as a dictionary.

        Args:
            json_file: Path to the JSON configuration file.

        Returns:
            dict: The parsed JSON contents.
        """
        return json.loads(ePath(json_file).read_text())

    _RUNTIME_ONLY_FIELDS: tp.ClassVar[frozenset[str]] = frozenset(
        {
            "buckets",
            "bucket_datasets",
            "watchers",
            "custom_scheduler",
            "pruning_module",
            "tensor_straight_through",
            "straight_through_emulator",
            "mpmd_scheduler",
        }
    )

    def to_dict(self) -> dict[str, tp.Any]:
        """Serializes this instance to a dictionary.

        Returns:
            dict[str, tp.Any]: A dictionary containing all serializable fields.
        """
        # Runtime-only fields (callables, live watchers, bucket objects/dataloaders,
        # pruning wrappers, MPMD schedules) are not reconstructable from JSON and
        # must not leak as stringified objects into the saved projection.
        result = {}
        for field_obj in fields(self):
            value = getattr(self, field_obj.name)
            if value is Ellipsis:
                continue
            if field_obj.name.startswith("_"):
                continue
            if field_obj.name in self._RUNTIME_ONLY_FIELDS:
                continue
            if _is_dtype_like(value):
                result[field_obj.name] = jnp.dtype(value).name
            elif isinstance(value, tuple):
                result[field_obj.name] = [jnp.dtype(v).name if _is_dtype_like(v) else v for v in value]
            elif value is None:
                result[field_obj.name] = None
            elif hasattr(value, "to_dict") and callable(value.to_dict):
                result[field_obj.name] = value.to_dict()
            else:
                candidate = (
                    {k: jnp.dtype(v).name if _is_dtype_like(v) else v for k, v in value.items()}
                    if isinstance(value, dict)
                    else value
                )
                try:
                    json.dumps(candidate)
                    result[field_obj.name] = candidate
                except (TypeError, OverflowError):
                    result[field_obj.name] = str(value)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, tp.Any]):
        """Deserializes a dictionary into a TrainingArguments instance.

        Args:
            data: Dictionary containing field names and values.

        Returns:
            TrainingArguments: A new instance created from the dictionary.
        """
        data = _apply_training_args_legacy_aliases(data)

        processed_data = {}
        try:
            type_hints = tp.get_type_hints(cls)
        except Exception:
            type_hints = {}
            for base in reversed(cls.__mro__):
                type_hints.update(getattr(base, "__annotations__", {}))

        for field_obj in fields(cls):
            field_name = field_obj.name
            if field_name not in data:
                continue

            value = data[field_name]
            field_type = type_hints.get(field_name)

            if field_name in cls._RUNTIME_ONLY_FIELDS and (
                isinstance(value, str)
                or (
                    field_name == "watchers" and isinstance(value, list) and any(isinstance(item, str) for item in value)
                )
            ):
                continue

            if field_name == "tx_mu_dtype":
                processed_data[field_name] = _parse_dtype(value)
            elif field_name == "pose" and isinstance(value, dict):
                processed_data[field_name] = PoSEConfig.from_dict(value)
            elif field_name == "randomized_yarn" and isinstance(value, dict):
                processed_data[field_name] = RandomizedYaRNConfig.from_dict(value)
            elif field_name == "process_encoder" and isinstance(value, dict):
                processed_data[field_name] = ProcessEncoderConfig.from_dict(value)
            elif field_name == "bucket_rule" and isinstance(value, dict):
                # Reconstruct the BucketRule from its discriminator-tagged dict
                # ({"kind": "mod", ...}). Deferred import avoids a cycle.
                from easydel.trainers.buckets import BucketRule

                processed_data[field_name] = BucketRule.from_dict(value)
            elif value is not None and isinstance(value, list) and _expects_tuple_type(field_type):
                processed_data[field_name] = tuple(value)
            else:
                processed_data[field_name] = value

        return cls(**processed_data)

    def to_json_string(self) -> str:
        """
        Serializes this instance to a JSON string.

        Returns:
            `str`: String containing all the attributes that make up this configuration instance in JSON format.
        """
        config_dict = self.to_dict()
        config_dict["trainer_config_class"] = self.__class__.__name__
        return json.dumps(config_dict, indent=2, sort_keys=True) + "\n"

    @classmethod
    def load_arguments(cls, json_file: str | os.PathLike):
        """
        Load training arguments from a JSON file.

        This class method reconstructs a TrainingArguments instance from a
        previously saved JSON configuration file. It handles class resolution
        and proper type conversion.

        Args:
            json_file: Path to the JSON file containing saved arguments

        Returns:
            TrainingArguments: Reconstructed configuration object with all
                              settings from the saved file

        Note:
            The JSON file should contain a 'trainer_config_class' field
            for proper class resolution when using subclasses.
        """

        config_dict = cls._dict_from_json_file(json_file)
        return cls.load_from_json(config_dict)

    @classmethod
    def load_from_json(cls, config_dict):
        """Reconstruct a TrainingArguments instance from a parsed JSON dictionary.

        Args:
            config_dict: Dictionary parsed from a JSON configuration file.
                May contain a 'trainer_config_class' key for subclass resolution.

        Returns:
            TrainingArguments: Reconstructed configuration object.

        Raises:
            ValueError: If the trainer config class cannot be resolved.
        """
        config_dict = _apply_training_args_legacy_aliases(config_dict)
        if "trainer_config_class" in config_dict.keys():
            import easydel as ed

            class_name = config_dict.pop("trainer_config_class")
            resolved_cls = getattr(ed, class_name, None) if isinstance(class_name, str) else None
            if resolved_cls is None:
                if class_name == cls.__name__:
                    resolved_cls = cls
                else:
                    raise ValueError(f"We couldn't clarify the trainer config class {class_name!r} from provided json.")
            cls = resolved_cls
        return cls.from_dict(config_dict)

    def save_arguments(self, json_file_path: str | os.PathLike | ePathLike):
        """
        Save training arguments to a JSON file.

        This method serializes the current configuration to a JSON file,
        preserving all settings for later reconstruction. The saved file
        includes class information for proper deserialization.

        Args:
            json_file_path: Path where the JSON file will be saved.
                           Parent directories are created if needed.

        Note:
            The saved JSON includes a 'trainer_config_class' field to
            ensure proper class resolution when loading.
        """
        ePath(json_file_path).write_text(self.to_json_string())

    def _get_save_directory(self, create: bool = True) -> ePathLike | None:
        """Return the base checkpoint save directory.

        Args:
            create: If True, ensure the directory exists before returning.

        Returns:
            The checkpoint directory path, or None if no path is configured.
        """
        if self.save_directory is None or self.model_name is None:
            return None
        if create:
            self.ensure_checkpoint_path()
        return self.get_path()

    def _get_save_directory_milestone(self, step, create: bool = True) -> ePathLike:
        """Return the checkpoint directory for a specific training step.

        Creates a subdirectory named ``run-{step}`` under the base save
        directory.

        Args:
            step: The training step number used to name the subdirectory.
            create: If True, create the directory (and parents) if it does
                not exist.

        Returns:
            The milestone checkpoint directory path.
        """
        directory_name = f"run-{step}"
        savedir = self._get_save_directory(create=create)
        if savedir is None:
            return ePath("/dev/null")  # pyright: ignore[reportReturnType]
        save_directory = savedir / directory_name
        if create:
            save_directory.mkdir(exist_ok=True, parents=True)
        return save_directory

    __hash__ = hash_fn


def _get_max_sequence_length(self: TrainingArguments) -> int | None:
    """Getter for the deprecated ``max_sequence_length`` property.

    Returns:
        The current ``max_length`` value.
    """
    return self.max_length


def _set_max_sequence_length(self: TrainingArguments, value: int | None) -> None:
    """Setter for the deprecated ``max_sequence_length`` property.

    Emits a FutureWarning directing users to ``max_length``, then
    forwards the value.

    Args:
        value: The sequence length to set.
    """
    warnings.warn(
        "`max_sequence_length` is deprecated; use `max_length` instead.",
        FutureWarning,
        stacklevel=2,
    )
    self.max_length = value


TrainingArguments.max_sequence_length = property(
    _get_max_sequence_length,
    _set_max_sequence_length,
    doc="Deprecated alias for `max_length`.",
)


def _get_quantization_block(self: TrainingArguments) -> int | None:
    """Getter for the deprecated ``quantization_block`` property.

    Returns:
        The current ``quantization_group_size`` value.
    """
    return self.quantization_group_size


def _set_quantization_block(self: TrainingArguments, value: int | None) -> None:
    """Setter for the deprecated ``quantization_block`` property.

    Emits a FutureWarning directing users to ``quantization_group_size``,
    then forwards the value.

    Args:
        value: The quantization block size to set.
    """
    warnings.warn(
        "`quantization_block` is deprecated; use `quantization_group_size` instead.",
        FutureWarning,
        stacklevel=2,
    )
    self.quantization_group_size = value


TrainingArguments.quantization_block = property(
    _get_quantization_block,
    _set_quantization_block,
    doc="Deprecated alias for `quantization_group_size`.",
)
