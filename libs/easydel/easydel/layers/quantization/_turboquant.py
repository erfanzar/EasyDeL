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

"""TurboQuant KV-cache quantization configuration and precomputed constants."""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from easydel.infra.sharding import MeshLike


@functools.lru_cache(maxsize=32)
def _solve_lloyd_max_cached(bits: int, dim: int):
    """Memoized Lloyd-Max codebook solver keyed by ``(bits, dim)``."""
    from ejkernel.quantization.turboquant.codebook import solve_lloyd_max

    return solve_lloyd_max(bits=bits, dim=dim)


@dataclasses.dataclass(frozen=True)
class TurboQuantConfig:
    """Configuration for TurboQuant two-stage KV-cache quantization."""

    bits: int = 4
    qjl_dim: int | None = None
    seed: int = 42

    def __post_init__(self):
        if self.bits < 2 or self.bits > 8:
            raise ValueError(f"bits must be in [2, 8], got {self.bits}")

    @property
    def key_codebook_bits(self) -> int:
        return self.bits - 1

    @property
    def value_codebook_bits(self) -> int:
        return self.bits

    @property
    def key_codebook_size(self) -> int:
        return 1 << self.key_codebook_bits

    @property
    def value_codebook_size(self) -> int:
        return 1 << self.value_codebook_bits


@dataclasses.dataclass(frozen=True)
class TurboQuantConstants:
    """Precomputed per-layer constants for TurboQuant KV compression."""

    key_codebook: jax.Array
    value_codebook: jax.Array
    rotation_matrix: jax.Array
    qjl_projection: jax.Array
    qjl_dim: int
    bits: int

    def replicate(self, mesh: MeshLike) -> TurboQuantConstants:
        """Broadcast every constant array across ``mesh`` as fully replicated."""
        from easydel.infra.sharding import replicated_named_sharding

        replicated = replicated_named_sharding(mesh)
        return TurboQuantConstants(
            key_codebook=jax.device_put(self.key_codebook, replicated),
            value_codebook=jax.device_put(self.value_codebook, replicated),
            rotation_matrix=jax.device_put(self.rotation_matrix, replicated),
            qjl_projection=jax.device_put(self.qjl_projection, replicated),
            qjl_dim=self.qjl_dim,
            bits=self.bits,
        )

    @staticmethod
    def generate(
        config: TurboQuantConfig,
        head_dim: int,
        layer_index: int = 0,
        mesh: MeshLike | None = None,
    ) -> TurboQuantConstants:
        """Materialize a :class:`TurboQuantConstants` set for one layer."""
        from ejkernel.quantization.turboquant.matrices import generate_projection_matrix, generate_rotation_matrix

        qjl_dim = config.qjl_dim if config.qjl_dim is not None else head_dim
        key_cb = _solve_lloyd_max_cached(bits=config.key_codebook_bits, dim=head_dim)
        value_cb = _solve_lloyd_max_cached(bits=config.value_codebook_bits, dim=head_dim)
        rotation_seed = config.seed + layer_index * 1000
        constants = TurboQuantConstants(
            key_codebook=jnp.array(key_cb.centroids),
            value_codebook=jnp.array(value_cb.centroids),
            rotation_matrix=generate_rotation_matrix(seed=rotation_seed, head_dim=head_dim),
            qjl_projection=generate_projection_matrix(
                seed=rotation_seed + 500, projection_dim=qjl_dim, head_dim=head_dim
            ),
            qjl_dim=qjl_dim,
            bits=config.bits,
        )
        return constants.replicate(mesh) if mesh is not None else constants
