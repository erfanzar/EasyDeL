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

"""Leaf packing to reduce per-leaf compiled-call dispatch overhead on SPMD hot paths."""

from __future__ import annotations

import dataclasses
import typing as tp

import jax
import numpy as np
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

_DEFAULT_MAX_PACKED_BYTES = int(1.5 * 1024**3)
_MIN_GROUP_LEAVES = 4


@dataclasses.dataclass(frozen=True)
class _Group:
    """One packable class of identical leaves (shape, dtype, and sharding)."""

    leaf_indices: tuple[int, ...]
    shape: tuple[int, ...]
    dtype: str
    sharding: NamedSharding


class StatePacker:
    """Stack identical state leaves into grouped device buffers and unpack inside JIT."""

    def __init__(self, leaves: tp.Sequence[jax.Array], *, max_packed_bytes: int = _DEFAULT_MAX_PACKED_BYTES):
        """Plan greedy leaves-saved-per-byte packing under ``max_packed_bytes``."""
        self.num_leaves = len(leaves)
        by_key: dict[tuple, list[int]] = {}
        for idx, leaf in enumerate(leaves):
            sharding = getattr(leaf, "sharding", None)
            if not isinstance(sharding, NamedSharding):
                continue
            # Use ``sharding.mesh`` directly (structural equality) so equal-but-distinct meshes group together.
            key = (tuple(leaf.shape), str(leaf.dtype), str(sharding.spec), sharding.memory_kind, sharding.mesh)
            by_key.setdefault(key, []).append(idx)

        candidates: list[tuple[float, int, tuple, list[int]]] = []
        for key, idxs in by_key.items():
            if len(idxs) < _MIN_GROUP_LEAVES:
                continue
            shape, dtype = key[0], key[1]
            group_bytes = int(np.prod(shape, dtype=np.int64)) * jnp.dtype(dtype).itemsize * len(idxs)
            candidates.append(((len(idxs) - 1) / max(group_bytes, 1), group_bytes, key, idxs))

        candidates.sort(key=lambda c: (-c[0], c[1]))
        groups: list[_Group] = []
        budget = int(max_packed_bytes)
        for _, group_bytes, key, idxs in candidates:
            if group_bytes > budget:
                continue
            budget -= group_bytes
            shape, dtype = key[0], key[1]
            leaf_sharding = leaves[idxs[0]].sharding
            stacked_sharding = NamedSharding(
                leaf_sharding.mesh,
                PartitionSpec(None, *tuple(leaf_sharding.spec)),
                memory_kind=leaf_sharding.memory_kind,
            )
            groups.append(_Group(leaf_indices=tuple(idxs), shape=tuple(shape), dtype=dtype, sharding=stacked_sharding))

        self.groups = tuple(groups)
        self._grouped_leaf_set = frozenset(i for g in self.groups for i in g.leaf_indices)
        self.passthrough_indices = tuple(i for i in range(self.num_leaves) if i not in self._grouped_leaf_set)
        self.packed_bytes = int(max_packed_bytes) - budget
        self.packed_arg_count = len(self.groups) + len(self.passthrough_indices)
        # Emit arrays directly with ``group.sharding`` (NamedSharding) to avoid multi-host GSPMD reshard assertions.
        self._group_stack_fns = tuple(
            jax.jit(lambda xs: jnp.stack(xs, axis=0), out_shardings=group.sharding) for group in self.groups
        )

    @property
    def is_effective(self) -> bool:
        """Whether packing reduces the argument count."""
        return bool(self.groups) and self.packed_arg_count < self.num_leaves

    def pack(self, leaves: tp.Sequence[jax.Array]) -> tuple[jax.Array, ...]:
        """Stack grouped leaves into device buffers and append passthrough leaves."""
        if len(leaves) != self.num_leaves:
            raise ValueError(f"StatePacker built for {self.num_leaves} leaves, got {len(leaves)}.")
        packed: list[jax.Array] = [
            stack_fn([leaves[i] for i in group.leaf_indices])
            for group, stack_fn in zip(self.groups, self._group_stack_fns, strict=True)
        ]
        packed.extend(leaves[idx] for idx in self.passthrough_indices)
        return tuple(packed)

    def unpack(self, packed: tp.Sequence[jax.Array]) -> tuple[jax.Array, ...]:
        """Restore the original leaf tuple inside JIT via static slices."""
        expected = len(self.groups) + len(self.passthrough_indices)
        if len(packed) != expected:
            raise ValueError(f"StatePacker expected {expected} packed args, got {len(packed)}.")
        leaves: list[jax.Array | None] = [None] * self.num_leaves
        for g_idx, group in enumerate(self.groups):
            stacked = packed[g_idx]
            for slot, leaf_idx in enumerate(group.leaf_indices):
                leaves[leaf_idx] = stacked[slot]
        for p_idx, leaf_idx in enumerate(self.passthrough_indices):
            leaves[leaf_idx] = packed[len(self.groups) + p_idx]
        return tuple(leaves)  # type: ignore[return-value]

    def packed_shardings(self, leaf_shardings: tp.Sequence[tp.Any]) -> tuple[tp.Any, ...]:
        """Map per-leaf shardings onto ``(*group_shardings, *passthrough_leaf_shardings)``."""
        if len(leaf_shardings) != self.num_leaves:
            raise ValueError(f"StatePacker built for {self.num_leaves} leaves, got {len(leaf_shardings)} shardings.")
        return tuple([g.sharding for g in self.groups] + [leaf_shardings[i] for i in self.passthrough_indices])


__all__ = ("StatePacker",)
