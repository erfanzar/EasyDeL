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

"""Lightweight wall-clock phase timing for slow infra paths."""

from __future__ import annotations

import contextlib
import time
import typing as tp

from eformer.loggings import get_logger

logger = get_logger(__name__)


@contextlib.contextmanager
def phase_timer(
    label: str, *, accumulator: dict[str, float] | None = None, tag: str = "from_pretrained"
) -> tp.Iterator[None]:
    """Measure wall-clock duration of a block, accumulate into ``accumulator``, and log at debug level."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        if accumulator is not None:
            accumulator[label] = accumulator.get(label, 0.0) + elapsed
        logger.debug(f"[{tag}] {label}: {elapsed:.2f}s")


__all__ = ["phase_timer"]
