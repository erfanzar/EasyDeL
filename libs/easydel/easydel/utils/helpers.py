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

"""General helper utilities for timing, path checks, caching, and logging."""

from __future__ import annotations

import contextlib
import os
import time
import typing as tp
import warnings
from pathlib import Path

from eformer.loggings import get_logger
from ejkernel.callib import check_bool_flag as check_bool_flag
from ejkernel.callib import get_cache_dir as _ejk_get_cache_dir

warnings.filterwarnings("ignore", message=".*'repr' attribute.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*'frozen' attribute.*", category=UserWarning)

try:
    from spectrax.loggers import SummaryWriter
except ImportError:

    class SummaryWriter:  # type: ignore[no-redef]
        """Stand-in raising ``ModuleNotFoundError`` when ``spectrax`` is unavailable."""

        def __init__(self, *args: tp.Any, **kwargs: tp.Any):
            raise ModuleNotFoundError("spectrax")


try:
    import wandb
except ModuleNotFoundError:
    wandb = None

logger = get_logger(__name__)
_TIME_UNITS = ((1e3, 1.0, "ms", "\033[94m"), (6e4, 1e3, "sec", "\033[92m"), (3.6e6, 6e4, "min", "\033[93m"))


def is_remote_path(path: os.PathLike[str] | str | object) -> bool:
    """Return ``True`` when ``path`` uses a non-``file`` URI scheme (e.g. ``gs://``, ``s3://``)."""
    try:
        path_str = os.fspath(path)
    except TypeError:
        path_str = str(path)
    scheme_end = path_str.find("://")
    return scheme_end > 0 and path_str[:scheme_end].lower() != "file"


@contextlib.contextmanager
def capture_time():
    """Context manager yielding a callable returning elapsed seconds (live inside, frozen after exit)."""
    start = end = time.perf_counter_ns()
    is_active = True

    def get_elapsed() -> float:
        return ((time.perf_counter_ns() if is_active else end) - start) / 1e9

    try:
        yield get_elapsed
    finally:
        end, is_active = time.perf_counter_ns(), False


class Timer:
    """Cumulative wall-clock timer usable manually or as a context manager."""

    def __init__(self, name: str):
        self.name, self.elapsed, self.started, self.start_time = name, 0.0, False, 0.0

    def start(self) -> None:
        if self.started:
            raise RuntimeError(f"Timer '{self.name}' is already running")
        self.start_time, self.started = time.time(), True

    def stop(self) -> None:
        if not self.started:
            raise RuntimeError(f"Timer '{self.name}' is not running")
        self.elapsed += time.time() - self.start_time
        self.started = False

    def reset(self) -> None:
        self.elapsed, self.started, self.start_time = 0.0, False, 0.0

    def elapsed_time(self, reset: bool = True) -> float:
        """Stop if running, return accumulated seconds, and optionally reset."""
        if self.started:
            self.stop()
        total = self.elapsed
        if reset:
            self.reset()
        return total

    def __enter__(self) -> Timer:
        return self.start() or self

    def __exit__(self, *_exc) -> None:
        self.stop()


class Timers:
    """Lazy registry of named :class:`Timer` instances with TensorBoard and W&B logging."""

    def __init__(self, use_wandb: bool, tensorboard_writer: SummaryWriter):
        self.timers: dict[str, Timer] = {}
        self.use_wandb, self.tensorboard_writer = use_wandb, tensorboard_writer

    def __call__(self, name: str) -> Timer:
        return self.timers.setdefault(name, Timer(name))

    def write(self, names, iteration: int, normalizer: float = 1.0, reset: bool = False) -> None:
        """Log normalized timer values to TensorBoard and/or Weights & Biases."""
        if normalizer <= 0.0:
            raise ValueError("normalizer must be greater than 0.0")
        for name in names:
            value = self.timers[name].elapsed_time(reset=reset) / normalizer
            if self.tensorboard_writer:
                self.tensorboard_writer.scalar(f"timers/{name}", value, iteration)
            if self.use_wandb:
                if wandb is None:
                    warnings.warn(
                        "`wandb` is not installed (`pip install wandb`); ignoring use_wandb=True", stacklevel=1
                    )
                    self.use_wandb = False
                else:
                    wandb.log({f"timers/{name}": value}, step=iteration)

    def log(self, names, normalizer: float = 1.0, reset: bool = True) -> None:
        """Log normalized timer values to the console in human-readable units."""
        if normalizer <= 0.0:
            raise ValueError("normalizer must be greater than 0.0")
        for name in [names] if isinstance(names, str) else names:
            self._print_log(name, self.timers[name].elapsed_time(reset=reset) * 1000.0 / normalizer)

    def _print_log(self, name: str, elapsed_time: float) -> None:
        div, unit, color = next(
            ((d, u, c) for lim, d, u, c in _TIME_UNITS if elapsed_time < lim), (3.6e6, "hr", "\033[91m")
        )
        logger.info(f"time took for {name} : {color}{elapsed_time / div:.4f} {unit}\033[0m")

    @contextlib.contextmanager
    def timed(self, name: str, log: bool = True, reset: bool = True):
        """Context manager timing a block under ``name`` and optionally logging it."""
        timer = self(name)
        try:
            timer.start()
            yield timer
        finally:
            timer.stop()
            if log:
                self._print_log(name, timer.elapsed_time(reset=reset) * 1000.0)


def get_cache_dir() -> Path:
    """Return the EasyDeL cache directory (``<platform cache root>/easydel``)."""
    return _ejk_get_cache_dir("easydel")
