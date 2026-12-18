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

"""Check the replication contract at synchronized rollout boundaries."""

from __future__ import annotations

import hashlib
import typing as tp

import jax
import numpy as np


def check_replicated_rows(mesh: tp.Any, **columns: tp.Any) -> None:
    """Reject inconsistent process-local rows before treating them as one global batch.

    Call once per synchronized producer on a world-wide SPMD mesh. The
    collective has a fixed shape, even if a host lacks optional columns.
    A sharded global array already defines the row order across processes,
    so its local slice must not be compared to other hosts' slices.
    """
    if mesh is None or jax.process_count() <= 1 or getattr(mesh, "is_mpmd", False):
        return
    devices = np.asarray(getattr(mesh, "devices", ()), dtype=object)
    if {device.process_index for device in devices.flat} != set(range(jax.process_count())):
        return
    from jax.experimental import multihost_utils

    digest = hashlib.sha256()
    for name, value in columns.items():
        digest.update(name.encode())
        if value is None:
            digest.update(b"missing")
            continue
        if isinstance(value, jax.Array):
            if not value.is_fully_replicated and not value.is_fully_addressable:
                digest.update(b"global")
                continue
            if value.is_fully_replicated:
                value = value.addressable_data(0)
        host = np.ascontiguousarray(value)
        digest.update(str((host.shape, host.dtype.str)).encode())
        digest.update(host.ravel().view(np.uint8))
    # Exchange only fixed-size digests, never prompt contents or reward data.
    local = np.frombuffer(digest.digest(), dtype=np.uint8)
    gathered = np.asarray(multihost_utils.process_allgather(local, tiled=False))
    if not np.all(gathered == local):
        raise ValueError(
            "Replicated rollout rows differ across hosts. Check prompt order, generation seeds "
            "and reward functions before applying an update."
        )


def check_reward_rows(trainer: tp.Any, *columns: jax.Array) -> None:
    """Compare the complete judge output once before mixing or grouping rewards."""
    if jax.process_count() > 1:
        check_replicated_rows(getattr(trainer, "mesh", None), **{str(i): row for i, row in enumerate(columns)})
