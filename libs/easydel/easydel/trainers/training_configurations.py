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
"""Top-level :class:`TrainingArguments` dataclass and supporting helpers."""

from __future__ import annotations

import ast
import collections.abc
import datetime
import functools
import json
import os
import re
import types
import typing as tp
import warnings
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
from easydel.utils.eyvan_helpers import is_eyvan_auto_track_enabled as is_eyvan_auto_track_enabled
from easydel.utils.eyvan_helpers import set_eyvan_auto_track_enabled as set_eyvan_auto_track_enabled
from easydel.utils.helpers import SummaryWriter

from ._services import telemetry as _telemetry
from ._services.telemetry import close_summary_writer as _close_summary_writer
from ._services.telemetry import get_safe_arr as get_safe_arr
from .eyvan_tracker import EyvanTracker
from .metrics import LogWatcher
from .training_utils import AFFINE_SUPPORTED_BITS as AFFINE_SUPPORTED_BITS
from .training_utils import FIXED_QUANTIZATION_BITS_BY_MODE as FIXED_QUANTIZATION_BITS_BY_MODE
from .training_utils import QuantizationMode as QuantizationMode
from .training_utils import validate_quantization_bits
from .utils import JaxDistributedConfig

try:
    import wandb
except ImportError:
    wandb = None

if tp.TYPE_CHECKING:
    from jax import Array
    from torch import Tensor
else:
    Array, Tensor = [tp.Any] * 2

MetricsType = dict[str, float | list | tuple | np.ndarray | Array | Tensor | None]
logger = get_logger(__name__)

STE_QAT_QUANTIZATION_MODES: tuple[QuantizationMode, ...] = tp.get_args(QuantizationMode)
STE_QAT_QUANTIZATION_MODES_DOC = ", ".join(f"'{mode}'" for mode in STE_QAT_QUANTIZATION_MODES)
AVAILABLE_BACKENDS: list[str] = ["cpu", "gpu", "tpu", None]
_PARTITION_SPEC_REPR_PREFIXES: tuple[str, ...] = ("PartitionSpec(", "P(")
_REMOVED_TRAINING_ARGS: dict[str, str] = {"use_esurge_generation": "trainers always generate through eSurge"}
_OWN_OPTIMIZER_FIELD = {"steps": "max_training_steps", "mu_dtype": "tx_mu_dtype"}


def _is_dtype_like(value: tp.Any) -> bool:
    """Return True for numpy/JAX dtype objects and scalar dtype classes."""
    if isinstance(value, np.dtype):
        return True
    if isinstance(value, type):
        return issubclass(value, np.generic) or isinstance(getattr(value, "dtype", None), np.dtype)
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
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _is_real_int(value: tp.Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _coerce_float(value: tp.Any) -> tp.Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (float, int, np.floating, np.integer)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value.strip())
        except ValueError:
            return value
    return value


def _coerce_int(value: tp.Any) -> tp.Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip():
        stripped = value.strip()
        try:
            return int(stripped)
        except ValueError:
            try:
                casted = float(stripped)
            except ValueError:
                return value
            return int(casted) if casted.is_integer() else value
    return value


def _expects_tuple_type(field_type: tp.Any) -> bool:
    if field_type is None:
        return False
    origin = tp.get_origin(field_type)
    if origin is tuple or field_type is tuple:
        return True
    if origin in (tp.Union, types.UnionType):
        args = [arg for arg in tp.get_args(field_type) if arg is not type(None)]
        return any(tp.get_origin(a) is tuple or a is tuple for a in args) and not any(
            tp.get_origin(a) is list or a is list for a in args
        )
    return False


def _normalize_partition_spec_entry(value: tp.Any) -> tp.Any:
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_partition_spec_entry(item) for item in value)
    return value


def _parse_partition_spec(value: tp.Any) -> PartitionSpec:
    """Parse a PartitionSpec, None, string repr, or sequence into a JAX PartitionSpec."""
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


def _apply_training_args_legacy_aliases(data: dict[str, tp.Any]) -> dict[str, tp.Any]:
    """Translate deprecated field aliases and drop removed fields from serialized configs."""
    data = dict(data)
    if "max_sequence_length" in data:
        legacy_max_seq_len = data.pop("max_sequence_length")
        if legacy_max_seq_len is not None:
            warnings.warn("`max_sequence_length` is deprecated; use `max_length` instead.", FutureWarning, stacklevel=2)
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


def _looks_like_dtype(value: tp.Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        jnp.dtype(value)
    except (TypeError, ValueError):
        return False
    return True


def _same_optimizer_kwarg(own: tp.Any, extra: tp.Any) -> bool:
    try:
        if own is extra:
            return True
        if _looks_like_dtype(own) and _looks_like_dtype(extra):
            return jnp.dtype(own) == jnp.dtype(extra)
        if _is_real_number(own) and _is_real_number(extra):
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
                "(CallableBucketRule is not - to_dict runs on every checkpoint save)."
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
                "when producing one batch (fetch + collate) takes longer than the device step - "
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
    gradient_sync_mode: str = field(
        default="per_microbatch",
        metadata={
            "help": "Controls when DP/FSDP/EP weights and gradients synchronize across gradient accumulation "
            "microbatches when gradient_accumulation_steps > 1. "
            "'per_microbatch' (default): standard per-microbatch GSPMD synchronization. "
            "'zero1': AllGather FSDP weights once per step, accumulate unreduced local gradients across "
            "microbatches inside shard_map with zero per-microbatch collectives, and ReduceScatter once at step end. "
            "'zero2': AllGather FSDP weights once per step while keeping ReduceScatter per microbatch. "
            "'ep_once': under EP > 1 with ep-carries-batch, keep MoE AllToAll per microbatch and defer "
            "replicated dense-parameter AllReduce to once per optimizer step."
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
        if self._can_log_metrics is None:
            return self.report_metrics if (self.is_process_zero or self.log_all_workers) else False
        return self._can_log_metrics

    @can_log_metrics.setter
    def can_log_metrics(self, val):
        self._can_log_metrics = val

    @property
    def offload_device(self):
        return jax.devices(self.offload_device_type)[self.offload_device_index]

    @property
    def training_time_seconds(self) -> int | None:
        return None if self.training_time_limit is None else self._time_to_seconds(self.training_time_limit)

    @functools.cached_property
    def is_process_zero(self):
        return jax.process_index() == 0

    def _handle_deprecated_max_sequence_length(self, max_sequence_length: int | None) -> None:
        if max_sequence_length is None:
            return
        warnings.warn("`max_sequence_length` is deprecated; use `max_length` instead.", FutureWarning, stacklevel=2)
        if self.max_length is None or self.max_length == max_sequence_length:
            self.max_length = max_sequence_length
            return
        max_length_default = next((f.default for f in fields(self) if f.name == "max_length"), None)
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
        if quantization_block is None:
            return
        warnings.warn(
            "`quantization_block` is deprecated; use `quantization_group_size` instead.", FutureWarning, stacklevel=2
        )
        if self.quantization_group_size is None or self.quantization_group_size == quantization_block:
            self.quantization_group_size = quantization_block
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
        """Post-initialization setup and validation."""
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
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("`gradient_accumulation_steps` can't be lower than 1.")
        for name in ("total_batch_size", "eval_batch_size", "max_length", "log_steps", "report_steps"):
            if getattr(self, name) <= 0:
                raise ValueError(f"`{name}` must be > 0.")
        if self.warmup_steps < 0:
            raise ValueError("`warmup_steps` must be >= 0.")
        if self.gradient_accumulation_mode not in ("scan", "execution"):
            raise ValueError(
                f"`gradient_accumulation_mode` must be 'scan' or 'execution', got {self.gradient_accumulation_mode!r}."
            )
        if self.gradient_sync_mode not in ("per_microbatch", "zero1", "zero2", "ep_once"):
            raise ValueError(
                "`gradient_sync_mode` must be one of ('per_microbatch', 'zero1', 'zero2', 'ep_once'), "
                f"got {self.gradient_sync_mode!r}."
            )
        if self.gradient_accumulation_mode == "execution" and getattr(self, "mpmd_scheduler", None) is not None:
            raise ValueError("`gradient_accumulation_mode='execution'` is not supported with `mpmd_scheduler`.")
        if self.training_time_limit is not None:
            self._time_to_seconds(self.training_time_limit)

        if bool(self.async_mode):
            self.esurge_async_scheduling = True
            self.esurge_overlap_execution = True
            for name in (
                "max_inflight_tasks",
                "weight_sync_steps",
                "request_timeout",
                "first_rollout_timeout",
                "heartbeat_stale_after_s",
            ):
                if getattr(self, name) <= 0:
                    raise ValueError(f"`{name}` must be positive.")
            for name in ("max_staleness", "queue_maxsize"):
                if getattr(self, name) < 0:
                    raise ValueError(f"`{name}` must be non-negative.")

        self.sequence_packing = bool(self.sequence_packing)
        if self.backend not in AVAILABLE_BACKENDS:
            raise ValueError(f"Backend {self.backend} is not recognized. Available backends: {AVAILABLE_BACKENDS}")
        for name in ("lmhead_chunksize", "quantization_group_size"):
            val = getattr(self, name)
            if val is not None and val <= 0:
                raise ValueError(f"`{name}` must be > 0 when specified.")
        validate_quantization_bits(self.quantization_mode, self.quantization_bits)
        if not np.isfinite(float(self.eyvan_track_flush_interval_s)) or float(self.eyvan_track_flush_interval_s) <= 0:
            raise ValueError("`eyvan_track_flush_interval_s` must be a finite number > 0.")
        self._validate_data_lane_config()

    def _validate_data_lane_config(self) -> None:
        if bool(self.arrayrecord_train_files or self.arrayrecord_train_datasets) and self.parquetra_train_datasets:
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
        if rate is not None and (not _is_real_number(rate) or rate < 0 or not np.isfinite(rate)):
            raise ValueError("`arrayrecord_read_rate_limit_mb_per_sec` must be None, 0, or a positive finite number.")
        burst = self.arrayrecord_read_rate_burst_seconds
        if not _is_real_number(burst) or not np.isfinite(float(burst)) or float(burst) <= 0:
            raise ValueError("`arrayrecord_read_rate_burst_seconds` must be a finite number > 0.")

    def _setup_distributed(self):
        JaxDistributedConfig.initialize(self.jax_distributed_config)

    def _build_optimizer_kwargs(self) -> dict[str, tp.Any]:
        extra = self.extra_optimizer_kwargs if self.extra_optimizer_kwargs is not None else {}
        own = {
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
        colliding = {
            k: (own[k], v)
            for k, v in extra.items()
            if k in own and not (k == "mu_dtype" and own[k] is None) and not _same_optimizer_kwarg(own[k], v)
        }
        if colliding:
            details = "; ".join(
                f"extra_optimizer_kwargs[{k!r}]={ev!r} would override "
                f"TrainingArguments.{_OWN_OPTIMIZER_FIELD.get(k, k)}={ov!r}"
                for k, (ov, ev) in sorted(colliding.items())
            )
            raise ValueError(
                "extra_optimizer_kwargs collides with TrainingArguments' own optimizer settings: "
                f"{details}. Set the TrainingArguments field directly, or pass optimizer-specific settings under "
                "a name that does not shadow a TrainingArguments field."
            )
        return {**own, **extra}

    def _setup_optimizer(self):
        self.optimizer_kwargs = self._build_optimizer_kwargs()

    def _setup_logging(self):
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
        """Coerce, normalize, and type-check configuration fields after dataclass init."""
        for attr in ("learning_rate", "learning_rate_end", "weight_decay", "clip_grad", "eyvan_track_flush_interval_s"):
            setattr(self, attr, _coerce_float(getattr(self, attr)))
        for attr in (
            "warmup_steps",
            "gradient_accumulation_steps",
            "lmhead_chunksize",
            "quantization_group_size",
            "quantization_bits",
            "total_batch_size",
            "eval_batch_size",
            "max_length",
            "log_steps",
            "report_steps",
        ):
            setattr(self, attr, _coerce_int(getattr(self, attr)))
        self.tx_mu_dtype = _parse_dtype(self.tx_mu_dtype)

        if self.use_eyvan_track is not None and not isinstance(self.use_eyvan_track, bool):
            raise TypeError(
                f"`use_eyvan_track` must be a bool or None, got {type(self.use_eyvan_track).__name__}: {self.use_eyvan_track!r}"
            )
        for name in (
            "eyvan_track_uri",
            "eyvan_track_project",
            "eyvan_track_name",
            "eyvan_track_group",
            "eyvan_track_owner",
            "eyvan_track_experiment",
        ):
            val = getattr(self, name, None)
            if val is not None:
                if not isinstance(val, str):
                    raise TypeError(f"`{name}` must be a string when provided, got {type(val).__name__}: {val!r}")
                setattr(self, name, val.strip() or None)

        from easydel.trainers.eyvan_tracker import normalize_visibility

        self.eyvan_track_visibility = normalize_visibility(
            self.eyvan_track_visibility, field_name="eyvan_track_visibility"
        )
        if self.eyvan_track_tags is not None:
            if isinstance(self.eyvan_track_tags, str):
                self.eyvan_track_tags = [self.eyvan_track_tags]
            elif isinstance(self.eyvan_track_tags, collections.abc.Iterable):
                self.eyvan_track_tags = [str(tag) for tag in self.eyvan_track_tags]
            else:
                raise TypeError(
                    f"`eyvan_track_tags` must be a sequence of strings when provided, got {type(self.eyvan_track_tags).__name__}."
                )
        self.eyvan_report_progress = bool(self.eyvan_report_progress)

        for name in ("eyvan_track_flush_interval_s", "learning_rate", "weight_decay"):
            val = getattr(self, name, None)
            if not _is_real_number(val):
                raise TypeError(f"`{name}` must be a number, got {type(val).__name__}: {val!r}")
        for name in ("learning_rate_end", "clip_grad"):
            val = getattr(self, name, None)
            if val is not None and not _is_real_number(val):
                raise TypeError(f"`{name}` must be a number when provided, got {type(val).__name__}: {val!r}")

        if self.param_lr_multipliers is not None:
            if not isinstance(self.param_lr_multipliers, dict):
                raise TypeError(
                    f"`param_lr_multipliers` must be a dict[str, float] when provided, got {type(self.param_lr_multipliers).__name__}."
                )
            self.param_lr_multipliers = {str(k): float(v) for k, v in self.param_lr_multipliers.items()}
        if self.no_weight_decay_patterns is not None:
            self.no_weight_decay_patterns = (
                [self.no_weight_decay_patterns]
                if isinstance(self.no_weight_decay_patterns, str)
                else [str(p) for p in self.no_weight_decay_patterns]
            )

        self.optimizer_stochastic_rounding = bool(self.optimizer_stochastic_rounding)
        for name in (
            "optimizer_stochastic_rounding_seed",
            "warmup_steps",
            "gradient_accumulation_steps",
            "total_batch_size",
            "max_length",
            "log_steps",
            "report_steps",
        ):
            val = getattr(self, name, None)
            if not _is_real_int(val):
                raise TypeError(f"`{name}` must be an int, got {type(val).__name__}: {val!r}")
        self.optimizer_stochastic_rounding_seed = int(self.optimizer_stochastic_rounding_seed)

        for name in ("eval_batch_size", "lmhead_chunksize", "quantization_group_size", "quantization_bits"):
            val = getattr(self, name, None)
            if val is not None and not _is_real_int(val):
                raise TypeError(f"`{name}` must be an int when provided, got {type(val).__name__}: {val!r}")

        if isinstance(self.quantization_mode, str):
            self.quantization_mode = tp.cast(QuantizationMode | None, self.quantization_mode.strip().lower() or None)
        if self.quantization_mode is not None and self.quantization_mode not in STE_QAT_QUANTIZATION_MODES:
            raise ValueError(
                f"`quantization_mode` must be one of {STE_QAT_QUANTIZATION_MODES_DOC}, got {self.quantization_mode!r}."
            )

        self.step_partition_spec = _parse_partition_spec(self.step_partition_spec)
        if self.eval_batch_size is None:
            self.eval_batch_size = self.total_batch_size

        for attr, cfg_cls in (
            ("pose", PoSEConfig),
            ("randomized_yarn", RandomizedYaRNConfig),
            ("process_encoder", ProcessEncoderConfig),
        ):
            val = getattr(self, attr)
            if val is None:
                setattr(self, attr, cfg_cls())
            elif isinstance(val, dict):
                setattr(self, attr, cfg_cls.from_dict(val))
        if self.pose.enabled and self.randomized_yarn.enabled:
            raise ValueError(
                "`pose.enabled` and `randomized_yarn.enabled` are mutually exclusive: both rewrite position_ids."
            )
        if self.loss_config is None:
            self.loss_config = LossConfig()
        elif isinstance(self.loss_config, dict):
            self.loss_config = LossConfig(**self.loss_config)

        for attr, msg in (
            ("generation_interval", "`generation_interval` must be positive; disabling preview generation."),
            ("benchmark_interval", "`benchmark_interval` must be positive; disabling benchmark hooks."),
        ):
            val = getattr(self, attr)
            if val is not None and val <= 0:
                logger.warning(msg)
                setattr(self, attr, None)
        if self.generation_num_prompts is not None:
            self.generation_num_prompts = max(1, int(self.generation_num_prompts))

        if self.benchmarks is None:
            self.benchmarks = []
        elif isinstance(self.benchmarks, collections.abc.Mapping):
            self.benchmarks = [dict(self.benchmarks)]
        elif isinstance(self.benchmarks, collections.abc.Sequence) and not isinstance(self.benchmarks, (str, bytes)):
            self.benchmarks = [dict(b) for b in self.benchmarks]
        else:
            raise TypeError("`benchmarks` must be a BenchmarkConfig or a sequence of BenchmarkConfig values.")
        normalize_benchmark_configs(self.benchmarks)

        if self.esurge_max_num_seq_buckets is not None:
            self.esurge_max_num_seq_buckets = [int(v) for v in self.esurge_max_num_seq_buckets]
        for attr in ("esurge_recurrent_prefix_snapshots", "esurge_dp_admission_hold"):
            val = getattr(self, attr)
            if val is not None:
                if isinstance(val, bool) or int(val) < 0:
                    raise ValueError(f"`{attr}` must be a non-negative integer when provided, got {val!r}.")
                setattr(self, attr, int(val))
        for attr in ("esurge_decode_prefix_snapshots", "esurge_snapshot_aware_routing"):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, bool(val))
        if self.esurge_data_parallelism_axis is not None:
            self.esurge_data_parallelism_axis = str(self.esurge_data_parallelism_axis).strip()
            if not self.esurge_data_parallelism_axis:
                raise ValueError("`esurge_data_parallelism_axis` must be a non-empty string when provided.")
        if self.esurge_sharding_axis_dims is not None or self.esurge_sharding_dcn_axis_dims is not None:
            from easydel.infra.mixins._inference_sharding import normalize_sharding_axis_dims

            for attr in ("esurge_sharding_axis_dims", "esurge_sharding_dcn_axis_dims"):
                val = getattr(self, attr)
                if val is not None:
                    setattr(self, attr, normalize_sharding_axis_dims(val, field_name=attr))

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
                f"`esurge_distributed_coordination` must be 'replicated' or 'zmq', got {self.esurge_distributed_coordination!r}."
            )
        if (
            isinstance(self.esurge_distributed_control_port, bool)
            or not isinstance(self.esurge_distributed_control_port, int)
            or not 1 <= int(self.esurge_distributed_control_port) <= 65535
        ):
            raise ValueError(
                f"`esurge_distributed_control_port` must be an integer in [1, 65535], got {self.esurge_distributed_control_port!r}."
            )
        if self.esurge_distributed_auth_token is not None:
            if not isinstance(self.esurge_distributed_auth_token, str):
                raise TypeError(
                    f"`esurge_distributed_auth_token` must be a string when provided, got {type(self.esurge_distributed_auth_token).__name__}."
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

        for attr, fallback_name in (
            ("generation_num_return_sequences", "num_generations_per_prompt"),
            ("generation_num_return_sequences", "num_return_sequences"),
            ("generation_top_p", "top_p"),
            ("generation_top_k", "top_k"),
            ("generation_presence_penalty", "presence_penalty"),
            ("generation_frequency_penalty", "frequency_penalty"),
            ("generation_repetition_penalty", "repetition_penalty"),
            ("generation_temperature", "temperature_sampling"),
            ("generation_max_new_tokens", "max_completion_length"),
        ):
            if getattr(self, attr, None) is None and hasattr(self, fallback_name):
                fb = getattr(self, fallback_name)
                if fb is not None and fb is not False:
                    setattr(self, attr, fb)

        for attr in (
            "generation_top_p",
            "generation_temperature",
            "generation_presence_penalty",
            "generation_frequency_penalty",
            "generation_repetition_penalty",
        ):
            setattr(self, attr, _coerce_float(getattr(self, attr)))
        for attr in ("generation_top_k", "generation_num_return_sequences", "generation_max_new_tokens"):
            setattr(self, attr, _coerce_int(getattr(self, attr)))

        if self.generation_extra_kwargs is not None and not isinstance(
            self.generation_extra_kwargs, collections.abc.Mapping
        ):
            raise TypeError(
                f"`generation_extra_kwargs` must be a mapping when provided, got {type(self.generation_extra_kwargs).__name__}: {self.generation_extra_kwargs!r}"
            )
        gen_extra = dict(self.generation_extra_kwargs or {})
        gen_kwargs = getattr(self, "generation_kwargs", None)
        if gen_kwargs is not None:
            if not isinstance(gen_kwargs, collections.abc.Mapping):
                raise TypeError(
                    f"`generation_kwargs` must be a mapping when provided, got {type(gen_kwargs).__name__}: {gen_kwargs!r}"
                )
            gen_extra.update(gen_kwargs)
        min_p = getattr(self, "min_p", None)
        if min_p is not None and "min_p" not in gen_extra:
            gen_extra["min_p"] = min_p
        for name in ("presence_penalty", "frequency_penalty", "repetition_penalty"):
            val = getattr(self, name, None)
            if val is not None and getattr(self, f"generation_{name}", None) is None and name not in gen_extra:
                gen_extra[name] = val
        self.generation_extra_kwargs = gen_extra or None

        if self.generation_do_sample is None:
            if any(
                getattr(self, k, None) is not None
                for k in ("generation_top_p", "generation_top_k", "generation_temperature")
            ):
                self.generation_do_sample = True
        if self.generation_do_sample is None and hasattr(self, "do_sample"):
            do_sample = getattr(self, "do_sample", None)
            if do_sample is not None:
                self.generation_do_sample = do_sample

    @staticmethod
    def _time_to_seconds(time_str: str) -> int:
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
        return ePath(self.save_directory) / self.model_name  # pyright: ignore[reportReturnType]

    def ensure_checkpoint_path(self):
        self.get_path().mkdir(parents=True, exist_ok=True)

    def get_tx_template(self, possible_max: int | None = None) -> GradientTransformation:
        optimizer = self.get_optimizer_and_scheduler(2**63 - 1 if possible_max is None else possible_max)[0]
        return self.pruning_module.wrap_optax(optimizer) if self.pruning_module is not None else optimizer

    def get_optimizer_and_scheduler(self, steps: int | None = None):
        optimizer_kwargs = deepcopy(self._build_optimizer_kwargs())
        if steps is not None:
            optimizer_kwargs["steps"] = steps
        scheduler = optimizer_kwargs.pop("scheduler", None)
        if scheduler in ("none", EasyDeLSchedulers.NONE):
            scheduler = None
        scheduler_config = SchedulerConfig(
            scheduler_type=scheduler,
            steps=optimizer_kwargs.pop("steps"),
            learning_rate=optimizer_kwargs.pop("learning_rate"),
            learning_rate_end=optimizer_kwargs.pop("learning_rate_end"),
            warmup_steps=optimizer_kwargs.pop("warmup_steps", None) or None,
            exponent=optimizer_kwargs.pop("exponent", 1),
        )
        optimizer_kwargs.pop("gradient_accumulation_steps", 0)
        return OptimizerFactory.create(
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

    def get_streaming_checkpointer(self):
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
        from spectrax.serialization import CheckpointInterval

        return [] if self.save_steps is None else [CheckpointInterval(every=self.save_steps, until=None)]

    def get_save_interval_timedelta(self):
        return None if self.save_interval_minutes is None else datetime.timedelta(minutes=self.save_interval_minutes)

    @property
    def _tensorboard(self):
        return _telemetry.get_or_create_tensorboard(self)

    def get_tensorboard(self) -> SummaryWriter | None:
        if not self.can_log_metrics:
            return None
        try:
            return self._tensorboard
        except ModuleNotFoundError:
            return None

    def close_tensorboard(self) -> None:
        _close_summary_writer(self.__dict__.pop("_tensorboard_writer", None))

    @staticmethod
    def resolve_eyvan_storage_path(
        *parts: str,
        region: str | None = None,
        zone: str | None = None,
        create: bool | None = None,
        **kwargs: tp.Any,
    ) -> str:
        from easydel.utils.eyvan_helpers import storage_path

        return storage_path(*parts, region=region, zone=zone, create=create, **kwargs)

    @property
    def eyvan_tracker(self) -> EyvanTracker:
        return EyvanTracker.for_arguments(self)

    @property
    def eyvan_tracking_enabled(self) -> bool:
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
        return self.eyvan_tracker.resolve_run_name(trainer=trainer, model=model, trainer_slug=trainer_slug)

    def get_eyvan_track(self, *, trainer: tp.Any = None, model: tp.Any = None, env_name: str | None = None):
        return self.eyvan_tracker.ensure_run(trainer=trainer, model=model, env_name=env_name)

    def close_eyvan_track(self, status: str = "finished") -> None:
        self.eyvan_tracker.close(status=status)

    def get_wandb_init(self):
        return _telemetry.init_wandb_run(self, wandb)

    @staticmethod
    def _wandb_token(value: tp.Any, fallback: str = "na") -> str:
        return _telemetry.wandb_token(value, fallback=fallback)

    @staticmethod
    def _wandb_float_token(value: float | int | None, fallback: str = "none") -> str:
        return _telemetry.wandb_float_token(value, fallback=fallback)

    def build_wandb_run_name(self, model_name: str, size_in_billion: float | None = None) -> str:
        return _telemetry.build_wandb_run_name(self, model_name, size_in_billion=size_in_billion)

    def ensure_training_time_limit(self, time_passed):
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
        if self.can_log_metrics:
            filtered = {self._restructure_metric_name(k): get_safe_arr(v) for k, v in metrics.items() if v is not None}
            self._log_to_wandb(filtered, step, log_as)
            self._log_to_tensorboard(filtered, step, log_as)
            self._log_to_eyvan(filtered, step, log_as, axes=axes)

    def _restructure_metric_name(self, metric_name: str) -> str:
        return (
            metric_name.replace("train/grad_norm/", "grad_norm/")
            if metric_name.startswith("train/grad_norm/")
            else metric_name
        )

    def log_weight_distribution(self, state, step: int):
        _telemetry.log_weight_distribution(self, state, step)

    def log_watchers(self, state, step: int):
        _telemetry.log_watchers(self, state, step)

    def _log_to_wandb(
        self,
        metrics: dict[str, tp.Any],
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
    ):
        _telemetry.log_to_wandb(self, metrics, step, log_as, wandb)

    def _log_to_tensorboard(
        self,
        metrics: dict[str, tp.Any],
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
    ):
        del log_as
        _telemetry.log_to_tensorboard(self, metrics, step)

    def _log_to_eyvan(
        self,
        metrics: dict[str, tp.Any],
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
        *,
        axes: tp.Mapping[str, float | int] | None = None,
    ) -> None:
        self.eyvan_tracker.log_metrics(metrics, step, log_as, axes=axes)

    def log_eyvan_completions(self, *args: tp.Any, **kwargs: tp.Any) -> bool:
        return self.eyvan_tracker.log_completions(*args, **kwargs)

    log_eyvan_completions._eyvan_tracker_delegate = True  # type: ignore[attr-defined]

    def log_eyvan_episode(self, *args: tp.Any, **kwargs: tp.Any) -> bool:
        return self.eyvan_tracker.log_episode(*args, **kwargs)

    log_eyvan_episode._eyvan_tracker_delegate = True  # type: ignore[attr-defined]

    def log_eyvan_rollout(self, *args: tp.Any, **kwargs: tp.Any) -> bool:
        return self.eyvan_tracker.log_rollout(*args, **kwargs)

    log_eyvan_rollout._eyvan_tracker_delegate = True  # type: ignore[attr-defined]

    def log_eyvan_histogram(self, *args: tp.Any, **kwargs: tp.Any) -> bool:
        return self.eyvan_tracker.log_histogram(*args, **kwargs)

    log_eyvan_histogram._eyvan_tracker_delegate = True  # type: ignore[attr-defined]

    def _create_wandb_histogram(self, value):
        return _telemetry.create_wandb_histogram(value, wandb)

    @classmethod
    def _dict_from_json_file(cls, json_file: str | os.PathLike):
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
        """Serialize all JSON-compatible fields to a dictionary."""
        result = {}
        for field_obj in fields(self):
            name = field_obj.name
            value = getattr(self, name)
            if value is Ellipsis or name.startswith("_") or name in self._RUNTIME_ONLY_FIELDS:
                continue
            if _is_dtype_like(value):
                result[name] = jnp.dtype(value).name
            elif isinstance(value, tuple):
                result[name] = [jnp.dtype(v).name if _is_dtype_like(v) else v for v in value]
            elif value is None:
                result[name] = None
            elif hasattr(value, "to_dict") and callable(value.to_dict):
                result[name] = value.to_dict()
            else:
                candidate = (
                    {k: jnp.dtype(v).name if _is_dtype_like(v) else v for k, v in value.items()}
                    if isinstance(value, dict)
                    else value
                )
                try:
                    json.dumps(candidate)
                    result[name] = candidate
                except (TypeError, OverflowError):
                    result[name] = str(value)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, tp.Any]):
        """Deserialize a dictionary into a ``TrainingArguments`` (or subclass) instance."""
        data = _apply_training_args_legacy_aliases(data)
        try:
            type_hints = tp.get_type_hints(cls)
        except Exception:
            type_hints = {}
            for base in reversed(cls.__mro__):
                type_hints.update(getattr(base, "__annotations__", {}))

        sub_configs = {
            "pose": PoSEConfig,
            "randomized_yarn": RandomizedYaRNConfig,
            "process_encoder": ProcessEncoderConfig,
        }
        processed_data = {}
        for field_obj in fields(cls):
            name = field_obj.name
            if name not in data:
                continue
            value = data[name]
            if name in cls._RUNTIME_ONLY_FIELDS and (
                isinstance(value, str)
                or (name == "watchers" and isinstance(value, list) and any(isinstance(x, str) for x in value))
            ):
                continue
            if name == "tx_mu_dtype":
                processed_data[name] = _parse_dtype(value)
            elif name in sub_configs and isinstance(value, dict):
                processed_data[name] = sub_configs[name].from_dict(value)
            elif name == "bucket_rule" and isinstance(value, dict):
                from easydel.trainers.buckets import BucketRule

                processed_data[name] = BucketRule.from_dict(value)
            elif value is not None and isinstance(value, list) and _expects_tuple_type(type_hints.get(name)):
                processed_data[name] = tuple(value)
            else:
                processed_data[name] = value
        return cls(**processed_data)

    def to_json_string(self) -> str:
        config_dict = self.to_dict()
        config_dict["trainer_config_class"] = self.__class__.__name__
        return json.dumps(config_dict, indent=2, sort_keys=True) + "\n"

    @classmethod
    def load_arguments(cls, json_file: str | os.PathLike):
        return cls.load_from_json(cls._dict_from_json_file(json_file))

    @classmethod
    def load_from_json(cls, config_dict):
        config_dict = _apply_training_args_legacy_aliases(config_dict)
        if "trainer_config_class" in config_dict:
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
        ePath(json_file_path).write_text(self.to_json_string())

    def _get_save_directory(self, create: bool = True) -> ePathLike | None:
        if self.save_directory is None or self.model_name is None:
            return None
        if create:
            self.ensure_checkpoint_path()
        return self.get_path()

    def _get_save_directory_milestone(self, step, create: bool = True) -> ePathLike:
        savedir = self._get_save_directory(create=create)
        if savedir is None:
            return ePath("/dev/null")  # pyright: ignore[reportReturnType]
        save_directory = savedir / f"run-{step}"
        if create:
            save_directory.mkdir(exist_ok=True, parents=True)
        return save_directory

    __hash__ = hash_fn


def _get_max_sequence_length(self: TrainingArguments) -> int | None:
    return self.max_length


def _set_max_sequence_length(self: TrainingArguments, value: int | None) -> None:
    warnings.warn("`max_sequence_length` is deprecated; use `max_length` instead.", FutureWarning, stacklevel=2)
    self.max_length = value


TrainingArguments.max_sequence_length = property(
    _get_max_sequence_length, _set_max_sequence_length, doc="Deprecated alias for `max_length`."
)


def _get_quantization_block(self: TrainingArguments) -> int | None:
    return self.quantization_group_size


def _set_quantization_block(self: TrainingArguments, value: int | None) -> None:
    warnings.warn(
        "`quantization_block` is deprecated; use `quantization_group_size` instead.", FutureWarning, stacklevel=2
    )
    self.quantization_group_size = value


TrainingArguments.quantization_block = property(
    _get_quantization_block, _set_quantization_block, doc="Deprecated alias for `quantization_group_size`."
)
