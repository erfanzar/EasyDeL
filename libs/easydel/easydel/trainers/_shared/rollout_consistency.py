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
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec


def match_array_sharding(reference: tp.Any, value: tp.Any, *, dtype: tp.Any = None) -> jax.Array:
    """Place ``value`` onto ``reference``'s replicated mesh sharding when global.

    On multi-host SPMD runs, mixing a host-local ``SingleDeviceSharding`` array
    (created via bare ``jnp.asarray(...)``) with a globally sharded/replicated
    rollout array raises ``ValueError: Received incompatible devices``. This
    helper mirrors ``reference``'s mesh onto a replicated ``NamedSharding`` when
    ``reference`` is not fully addressable, preserves ``value`` directly if it is
    already placed on the same global mesh, and falls back to ``jnp.asarray`` on
    single-host runs or stubs.
    """
    ref_sharding = getattr(reference, "sharding", None)
    ref_is_global = isinstance(ref_sharding, NamedSharding) and not getattr(ref_sharding, "is_fully_addressable", True)

    if isinstance(value, jax.Array):
        val_sharding = getattr(value, "sharding", None)
        if ref_is_global and isinstance(val_sharding, NamedSharding) and val_sharding.mesh == ref_sharding.mesh:
            return value.astype(dtype) if dtype is not None and value.dtype != jnp.dtype(dtype) else value
        if not getattr(value, "is_fully_addressable", True):
            if getattr(value, "is_fully_replicated", False):
                local_val = value.addressable_data(0)
            else:
                # Non-addressable sharded global array on an unrelated or single-host reference: keep as-is.
                return value.astype(dtype) if dtype is not None and value.dtype != jnp.dtype(dtype) else value
        else:
            local_val = value
        if jnp.issubdtype(local_val.dtype, jax.dtypes.prng_key):
            if not ref_is_global:
                return local_val
            raw_data = np.asarray(jax.device_get(jax.random.key_data(local_val)))
            replicated = NamedSharding(ref_sharding.mesh, PartitionSpec())
            rep_raw = jax.make_array_from_callback(raw_data.shape, replicated, lambda index: raw_data[index])
            return jax.random.wrap_key_data(rep_raw, impl=jax.random.key_impl(local_val))
        host = np.asarray(jax.device_get(local_val), dtype=dtype)
    else:
        host = np.asarray(value, dtype=dtype)

    if ref_is_global:
        replicated = NamedSharding(ref_sharding.mesh, PartitionSpec())
        return jax.make_array_from_callback(host.shape, replicated, lambda index: host[index])
    return jnp.asarray(host, dtype=dtype) if dtype is not None else jnp.asarray(host)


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
