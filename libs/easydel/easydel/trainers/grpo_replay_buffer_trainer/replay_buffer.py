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
"""Score-prioritized host-side replay buffer for grouped GRPO batches."""

from __future__ import annotations

import heapq

import jax
import numpy as np


class _ReplayBuffer:
    """Bounded min-heap replay buffer with score-weighted sampling and uniform fallback."""

    def __init__(self, max_size: int, seed: int | None = None) -> None:
        self.max_size = int(max_size)
        self._heap: list[tuple[float, int, dict[str, jax.Array]]] = []
        self._counter = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._heap)

    def add(self, score: float, data: dict[str, jax.Array]) -> None:
        if self.max_size <= 0:
            return
        item = (float(score), self._counter, data)
        self._counter += 1
        if len(self._heap) < self.max_size:
            heapq.heappush(self._heap, item)
        elif item[0] > self._heap[0][0]:
            heapq.heapreplace(self._heap, item)

    def sample(self, num_samples: int) -> list[dict[str, jax.Array]]:
        if not self._heap or num_samples <= 0:
            return []
        scores = np.asarray([max(item[0], 0.0) for item in self._heap], dtype=np.float64)
        probs = (scores / scores.sum()) if (np.isfinite(scores).all() and float(scores.sum()) > 0.0) else None
        replace = num_samples > len(self._heap)
        if probs is not None and not replace:
            nz = np.flatnonzero(probs > 0.0)
            if len(nz) < num_samples:
                extra = self._rng.choice(np.flatnonzero(probs <= 0.0), size=num_samples - len(nz), replace=False)
                idxs = np.concatenate([nz, np.atleast_1d(extra)])
                self._rng.shuffle(idxs)
                return [self._heap[int(i)][2] for i in idxs]
        idxs = self._rng.choice(len(self._heap), size=num_samples, replace=replace, p=probs)
        return [self._heap[int(i)][2] for i in np.atleast_1d(idxs)]
