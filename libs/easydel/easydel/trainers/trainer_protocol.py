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

"""Trainer protocol interfaces and output containers for EasyDeL."""

from __future__ import annotations

import collections.abc
import os
import typing as tp
from abc import ABCMeta, abstractmethod

import jax
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
import spectrax as spx
from eformer.paths import ePathLike
from eformer.pytree import auto_pytree
from optax import GradientTransformation, Schedule  # pyright: ignore[reportMissingTypeStubs]
from spectrax.serialization import AsyncCheckpointManager

from easydel.infra.base_module import EasyDeLBaseConfig, EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossMetrics
from easydel.infra.utils import CompilationTracker
from easydel.utils import Timers

from .metrics import BaseProgressBar, MetricsTracker, StepMetrics
from .training_configurations import MetricsType, TrainingArguments

__all__ = [
    "BaseProgressBar",
    "BaseTrainerProtocol",
    "MetricsTracker",
    "StepMetrics",
    "TrainerConfigureDataloaderOutput",
    "TrainerConfigureFunctionOutput",
    "TrainerConfigureModelOutput",
    "TrainerOutput",
]

if tp.TYPE_CHECKING:
    from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]
    from jax._src.pjit import JitWrapped
else:
    JitWrapped = tp.Any
    Dataset = tp.Any


@auto_pytree
class TrainerConfigureDataloaderOutput:
    """Configured training/evaluation dataloaders and step budgets."""

    dataloader_train: collections.abc.Iterator[np.ndarray]
    max_training_steps: int
    dataloader_eval: collections.abc.Iterator[np.ndarray] | None = None
    max_evaluation_steps: int | None = None


@auto_pytree
class TrainerConfigureModelOutput:
    """Configured model, optimizer transform, learning-rate schedule, and config."""

    model: EasyDeLBaseModule
    tx: GradientTransformation
    scheduler: Schedule
    config: EasyDeLBaseConfig | None = None


@auto_pytree
class TrainerConfigureFunctionOutput:
    """Compiled training/evaluation step functions, mesh, and checkpoint manager."""

    sharded_training_step_function: JitWrapped
    mesh: spx.SpxMesh
    checkpoint_manager: AsyncCheckpointManager
    sharded_evaluation_step_function: JitWrapped | None = None


@auto_pytree
class TrainerOutput:
    """Final output returned by a trainer run."""

    state: EasyDeLState
    mesh: spx.SpxMesh | None
    last_save_file_name: str | None = None
    checkpoint_path: str | None = None
    checkpoint_manager: tp.Any = None
    shard_fns: tp.Any = None


class BaseTrainerProtocol(metaclass=ABCMeta):
    """Abstract base protocol defining the contract for EasyDeL trainers."""

    arguments: TrainingArguments
    dataset_train: Dataset | None
    dataset_eval: Dataset | None
    data_collator: tp.Callable | None
    finetune: bool
    checkpoint_path: str | os.PathLike | None
    dtype: tp.Any  # jax.numpy.dtype
    param_dtype: tp.Any  # jax.numpy.dtype

    timer: Timers
    wandb_runtime: tp.Any  # wandb runtime
    dataloader_train: collections.abc.Iterator[np.ndarray] | None
    dataloader_eval: collections.abc.Iterator[np.ndarray] | None
    max_training_steps: int | None
    max_evaluation_steps: int
    _model: EasyDeLBaseModule
    config: EasyDeLBaseConfig | None
    scheduler: optax.Schedule
    tx: optax.GradientTransformation
    model_state: EasyDeLState

    sharded_training_step_function: JitWrapped
    train_tracker: CompilationTracker
    sharded_evaluation_step_function: JitWrapped
    evalu_tracker: CompilationTracker

    mesh: spx.SpxMesh
    checkpoint_manager: tp.Any
    state_shape: tp.Any
    state_partition_spec: tp.Any
    state_named_sharding: tp.Any
    state: tp.Any
    pruning_module: tp.Any
    memory_monitor: tp.Any

    _forward_flops_per_token: int | float
    _backward_flops_per_token: int | float

    _extra_forward_flops_per_token: int | float
    _extra_backward_flops_per_token: int | float

    _train_shared_fn_static_args_: tuple[tp.Any, ...]
    _train_shared_fn_extra_args_: tuple[tp.Any, ...]

    _eval_shared_fn_static_args_: tuple[tp.Any, ...]
    _eval_shared_fn_extra_args_: tuple[tp.Any, ...]

    _resumed_from_checkpoint: bool
    state_shardings: tp.Any
    _training_time_start: float | None
    _evaluation_time_start: float | None

    @abstractmethod
    def __init__(
        self,
        arguments: TrainingArguments | None = None,
        model_state: EasyDeLState | None = None,
        model: EasyDeLBaseModule | None = None,
        dataset_train: Dataset | None = None,
        dataset_eval: Dataset | None = None,
        data_collator: tp.Callable | None = None,
        finetune: bool = True,
        **deprecated_kwargs,
    ):
        """Initialize the trainer with arguments, model/state, and datasets."""

    @property
    @abstractmethod
    def model(self):
        """Return the underlying :class:`EasyDeLBaseModule`."""

    @property
    @abstractmethod
    def mesh(self):
        """Return the JAX device mesh used for sharded training."""

    @property
    @abstractmethod
    def training_batch_size(self):
        """Return the effective per-step training batch size."""

    @property
    @abstractmethod
    def evaluation_batch_size(self):
        """Return the effective per-step evaluation batch size."""

    @property
    @abstractmethod
    def is_process_zero(self):
        """Return ``True`` on the rank-0 (admin) process only."""

    @property
    @abstractmethod
    def is_enable(self):
        """Return ``True`` if work should run on the current process."""

    @abstractmethod
    def _initialize_attributes(self):
        """Initialize trainer attributes with default values."""

    @abstractmethod
    def _initialize_memory_tracking(self):
        """Initialize accelerator memory monitoring if enabled."""

    @abstractmethod
    def initialize_trainer_utils(self):
        """Initialize logging, timers, dataloaders, model, state, and step functions."""

    @abstractmethod
    def _initialize_wandb(self):
        """Initialize Weights & Biases logging when enabled."""

    @abstractmethod
    def _initialize_timer(self):
        """Initialize the performance timer and optional TensorBoard writer."""

    @abstractmethod
    def _configure_dataloaders(self):
        """Configure and attach training/evaluation dataloaders and step counts."""

    @abstractmethod
    def _configure_model(self):
        """Configure and attach the model, optimizer, scheduler, and config."""

    @abstractmethod
    def _configure_functions(self):
        """Configure and compile training/evaluation step functions."""

    @abstractmethod
    def _configure_state(self):
        """Configure and shard the model/optimizer state across the mesh."""

    @abstractmethod
    def create_grain_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"]
    ) -> tp.Callable:
        """Create a Grain batch collection function."""

    @abstractmethod
    def create_tfds_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"]
    ) -> tp.Callable:
        """Create a TensorFlow Dataset batch collection function."""

    @abstractmethod
    def create_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"]
    ) -> tp.Callable:
        """Create a generic batch collection function."""

    @abstractmethod
    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Build and return compiled step functions, mesh, and checkpoint manager."""

    @abstractmethod
    def configure_dataloaders(self) -> TrainerConfigureDataloaderOutput:
        """Build and return training/evaluation dataloaders and step counts."""

    @abstractmethod
    def configure_model(self) -> TrainerConfigureModelOutput:
        """Build and return the model, optimizer, scheduler, and config."""

    @abstractmethod
    def _save_state(self, state: EasyDeLState, *args, **kwargs) -> str:
        """Save model state to a checkpoint and return its filename."""

    @abstractmethod
    def _get_current_step(self, state):
        """Return the host-side integer step counter held by ``state``."""

    @abstractmethod
    def _save_readme(self, save_directory):
        """Write a Markdown README model card into ``save_directory``."""

    @abstractmethod
    def _get_device_info(self) -> dict:
        """Return metadata describing available accelerator devices."""

    @abstractmethod
    def _get_information(self) -> str:
        """Generate formatted Markdown summary of the model and training setup."""

    @abstractmethod
    def save_information(self, output_path: str | ePathLike) -> None:
        """Persist the trainer's generated information report to ``output_path``."""

    @abstractmethod
    def save_pretrained(
        self,
        state: EasyDeLState,
        save_directory: str | None = None,
        to_torch: bool = False,
        easystate_to_huggingface_model_kwargs: dict | None = None,
        torch_save_pretrained_kwargs: dict | None = None,
    ):
        """Save the model state to disk in EasyDeL or HuggingFace Torch format."""

    @abstractmethod
    def _save_to_torch(
        self,
        state: EasyDeLState,
        save_directory: str | os.PathLike,
        easystate_to_huggingface_model_kwargs: dict | None = None,
        torch_save_pretrained_kwargs: dict | None = None,
    ):
        """Convert and save ``state`` as a HuggingFace Torch checkpoint."""

    @abstractmethod
    def _create_hf_model_config(self, state: EasyDeLState, model_config, model_type):
        """Build a HuggingFace ``PretrainedConfig`` from the EasyDeL model config."""

    @abstractmethod
    def specs_to_name_sharding(self, tree, mesh=None):
        """Convert a pytree of ``PartitionSpec`` leaves to ``NamedSharding``."""

    @staticmethod
    @abstractmethod
    def count_model_parameters(prm):
        """Count the total number of parameters in ``prm``."""

    @abstractmethod
    def apply_training_hooks(self, metrics: LossMetrics, loss_value: float | None = None) -> LossMetrics:
        """Run NaN/time-limit training hooks and return (possibly updated) metrics."""

    @abstractmethod
    def _should_run_evaluation(self, current_step):
        """Return whether evaluation should run at ``current_step``."""

    @abstractmethod
    def _prepare_training_output(self, state: EasyDeLState, run_exception: Exception | None = None):
        """Build the final ``TrainerOutput`` after completion or interruption."""

    @abstractmethod
    def _handle_training_interruption(self, state: EasyDeLState, exception: Exception):
        """Handle training interruption cleanly and save state if appropriate."""

    @abstractmethod
    def _setup_initial_metrics(self, state):
        """Log initial run metadata (parameter count, devices, flags)."""

    @abstractmethod
    def _get_next_batch(self, data_iter, dataloader):
        """Fetch the next batch, reinitializing ``data_iter`` if exhausted."""

    @abstractmethod
    def create_progress_bar(self, total: int, desc: str = "", disabled: bool = False) -> BaseProgressBar:
        """Create a configured progress bar instance."""

    @abstractmethod
    def log_weight_distribution(self, state: EasyDeLState, step: int):
        """Log summary statistics of model parameter distributions."""

    @abstractmethod
    def log_watchers(self, state: EasyDeLState, step: int):
        """Run registered ``LogWatcher`` instances and log their metrics."""

    @abstractmethod
    def log_metrics(
        self,
        metrics: dict[str, float],
        pbar: BaseProgressBar,
        step: int,
        mode: str = "train",
        *,
        update_progress: bool = True,
        log_to_backends: bool = True,
        force_report: bool = False,
    ) -> None:
        """Log metrics to the progress bar and external tracking backends."""

    @abstractmethod
    def _run_training_loop(self, state: EasyDeLState, metrics_tracker: MetricsTracker, step_metrics: StepMetrics):
        """Execute the multi-epoch training loop."""

    @abstractmethod
    def _run_evaluation(
        self, state: EasyDeLState, metrics_tracker: MetricsTracker, step_metrics: StepMetrics
    ) -> collections.abc.Iterator[dict]:
        """Execute the evaluation loop, yielding per-step metric dicts."""

    @abstractmethod
    def _train_epoch(
        self,
        state: EasyDeLState,
        train_dataset,
        train_iter,
        metrics_tracker: MetricsTracker,
        step_metrics: StepMetrics,
        pbar: BaseProgressBar,
        epoch: int,
    ):
        """Run a single training epoch."""

    @abstractmethod
    def _eval_epoch(
        self,
        state: EasyDeLState,
        eval_dataset,
        eval_iter,
        metrics_tracker: MetricsTracker,
        step_metrics: StepMetrics,
        pbar: BaseProgressBar,
    ):
        """Run a single evaluation epoch."""

    @property
    @abstractmethod
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        """Return extra positional args appended to the shared training step."""

    @property
    @abstractmethod
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        """Return extra positional args appended to the shared evaluation step."""

    @property
    @abstractmethod
    def _train_shared_fn_static_args(self) -> tuple[tp.Any, ...]:
        """Return static (compile-time) positional args for the shared training step."""

    @property
    @abstractmethod
    def _eval_shared_fn_static_args(self) -> tuple[tp.Any, ...]:
        """Return static (compile-time) positional args for the shared evaluation step."""

    @abstractmethod
    def _configure_grain_dataloader(self) -> TrainerConfigureDataloaderOutput:
        """Configure Grain dataloaders for training and evaluation."""

    @abstractmethod
    def _configure_tfds_dataloader(self) -> TrainerConfigureDataloaderOutput:
        """Configure TensorFlow Dataset dataloaders."""

    @abstractmethod
    def _execute_eval_step(self, state, batch) -> LossMetrics:
        """Execute a single evaluation step without updating parameters."""

    @abstractmethod
    def _execute_train_step(self, state, batch) -> tuple[EasyDeLState, LossMetrics, Exception | None]:
        """Execute a single training step and return updated state, metrics, and any exception."""

    @abstractmethod
    def _finalize_training(self, output, run_exception):
        """Finalize training, clean up resources, and return the final output."""

    @abstractmethod
    def train(self) -> tp.Any:
        """Execute the complete training workflow."""

    @abstractmethod
    def eval(self, model_state: EasyDeLState) -> collections.abc.Iterator[dict]:
        """Evaluate ``model_state`` on the evaluation dataset, yielding step metrics."""

    @abstractmethod
    def start_training_hook(self):
        """Subclass hook invoked immediately before the training loop begins."""

    @abstractmethod
    def start_evaluation_hook(self):
        """Subclass hook invoked immediately before evaluation begins."""

    @abstractmethod
    def _setup_static_metrics(self):
        """Log run-level static metadata (devices, parameter counts, FLOPs)."""

    @abstractmethod
    def compile_aot(self) -> bool:
        """Trigger ahead-of-time compilation of train/eval step functions."""

    @staticmethod
    @abstractmethod
    def finish():
        """Release trainer resources and finalize logging backends."""

    @abstractmethod
    def on_step_start(self, state: EasyDeLState, step: int) -> EasyDeLState:
        """Hook invoked immediately before each training step."""

    @abstractmethod
    def on_step_end(self, state: EasyDeLState, metrics: MetricsType, step: int) -> tuple[EasyDeLState, MetricsType]:
        """Hook invoked immediately after each training step."""

    @abstractmethod
    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Preprocess a raw dataloader batch before the compiled step."""

    @abstractmethod
    def _ensure_functions_compiled(self):
        """Ensure train/eval step functions are compiled before execution."""

    @abstractmethod
    def __repr__(self):
        """Return a string representation of the trainer."""

    @abstractmethod
    def __str__(self):
        """Return a string representation of the trainer."""

    @abstractmethod
    def calculate_number_total_flops(self, params, is_training=True):
        """Estimate per-token FLOPs for the model based on its parameters."""
