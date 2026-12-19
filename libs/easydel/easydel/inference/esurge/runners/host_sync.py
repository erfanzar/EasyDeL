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

"""Multi-process host-payload synchronization policy for eSurge runners.

Replicated drivers force-broadcast host payloads from process 0, whereas the
ZMQ step-replication plane guarantees identical host payloads by construction
and skips cross-host broadcasts and ``jax.device_put`` equality checks.
"""

from __future__ import annotations

import typing as tp

import jax
import numpy as np

_HOST_PAYLOADS_REPLICATED = False


def mark_host_payloads_replicated(enabled: bool = True) -> None:
    """Set the legacy process-global flag indicating externally replicated step streams."""
    global _HOST_PAYLOADS_REPLICATED
    _HOST_PAYLOADS_REPLICATED = bool(enabled)


def host_payload_broadcast_needed(host_payloads_replicated: bool | None = None) -> bool:
    """Whether host payloads must be force-broadcast from process 0."""
    replicated = _HOST_PAYLOADS_REPLICATED if host_payloads_replicated is None else host_payloads_replicated
    return jax.process_count() > 1 and not replicated


def device_put_equality_check_redundant(host_payloads_replicated: bool | None = None) -> bool:
    """Whether ``jax.device_put``'s cross-process equality check can be skipped."""
    replicated = _HOST_PAYLOADS_REPLICATED if host_payloads_replicated is None else host_payloads_replicated
    return jax.process_count() > 1 and bool(replicated)


def _place_identical_host_value(value: tp.Any, sharding: tp.Any) -> tp.Any:
    """Place one identical host value locally via ``make_array_from_callback`` when possible."""
    if value is None:
        return None
    if isinstance(value, jax.Array):
        if isinstance(sharding, jax.sharding.Sharding) and getattr(value, "sharding", None) == sharding:
            return value
        return jax.device_put(value, sharding)
    if not hasattr(value, "dtype") or not isinstance(sharding, jax.sharding.Sharding):
        return jax.device_put(value, sharding)
    host = np.asarray(value)
    dtype = jax.dtypes.canonicalize_dtype(host.dtype)
    if host.dtype != dtype:
        host = host.astype(dtype)
    return jax.make_array_from_callback(host.shape, sharding, lambda index: np.asarray(host[index]), dtype=dtype)


def _place_identical_host_tree(values: tp.Any, shardings: tp.Any) -> tp.Any:
    """Recursively place nested ``dict``, ``tuple``, and ``list`` containers of identical host values."""
    if isinstance(values, dict):
        if isinstance(shardings, dict):
            if set(shardings.keys()) != set(values.keys()):
                raise ValueError(
                    f"Mismatched dict keys for put_host_payload: {sorted(values.keys())} vs {sorted(shardings.keys())}."
                )
            return {k: _place_identical_host_tree(v, shardings[k]) for k, v in values.items()}
        return {k: _place_identical_host_tree(v, shardings) for k, v in values.items()}
    if isinstance(values, tuple | list):
        if isinstance(shardings, tuple | list):
            if len(shardings) != len(values):
                raise ValueError(
                    f"Mismatched container lengths for put_host_payload: {len(values)} values vs {len(shardings)} shardings."
                )
            placed = [_place_identical_host_tree(v, s) for v, s in zip(values, shardings, strict=True)]
        else:
            placed = [_place_identical_host_tree(v, shardings) for v in values]
        if isinstance(values, tuple):
            return type(values)(*placed) if hasattr(values, "_fields") else tuple(placed)
        return placed
    return _place_identical_host_value(values, shardings)


def put_host_payload(values: tp.Any, shardings: tp.Any, *, host_payloads_replicated: bool | None = None) -> tp.Any:
    """Place per-step host payloads onto device, skipping cross-process equality checks when replicated."""
    if not device_put_equality_check_redundant(host_payloads_replicated):
        return jax.device_put(values, shardings)
    return _place_identical_host_tree(values, shardings)
