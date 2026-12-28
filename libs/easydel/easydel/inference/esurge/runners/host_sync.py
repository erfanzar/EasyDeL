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

"""Host-payload synchronization policy for multi-process runtimes.

Two multi-host patterns feed the eSurge runner, with different host-payload
guarantees:

- **Replicated drivers** (the default; e.g. a trainer's rollout loop calling
  the engine identically on every host): per-host scheduler state can drift
  in small nondeterministic ways, so before every ``device_put`` with
  replicated sharding the host payload is force-broadcast from process 0
  (``multihost_utils.broadcast_one_to_all``). Those broadcasts are per-step
  global device collectives - correct, but not free.

- **The ZMQ step-replication plane** (``coordination="zmq"``): every host
  executes the leader's literal ``SchedulerOutput`` stream in order, so host
  payloads are identical by construction and the broadcasts are redundant
  work. Preparers and sampler runtimes accept a runner-owned
  ``host_payloads_replicated`` guarantee to skip them.

Explicit runner policies are isolated across sequential and concurrent engines.
The process-global :func:`mark_host_payloads_replicated` API remains available
for legacy external callers that omit an explicit policy; new engine wiring
must pass its own guarantee instead of relying on that compatibility flag.

NOTE: skipping the broadcasts under ``coordination="zmq"`` is validated on
CPU (2-process integration test); the throughput benefit on a real TPU pod
is expected but not yet measured on hardware.
"""

from __future__ import annotations

import typing as tp

import jax
import numpy as np
from jax.sharding import NamedSharding, SingleDeviceSharding

_HOST_PAYLOADS_REPLICATED = False
_DEFAULT_JAX_DEVICE_PUT = jax.device_put
_UNHANDLED = object()

try:
    from jax._src import config as _jax_config
    from jax._src import core as _jax_core
    from jax._src.lib import _jax as _jax_cpp
    from jax._src.lib import xla_client as _jax_xc

    _FAST_SHARD_ARGS = getattr(_jax_cpp, "shard_args", None)
    _FAST_BATCHED_DEVICE_PUT = getattr(_jax_xc, "batched_device_put", None)
    _ShapedArray = getattr(_jax_core, "ShapedArray", None)
    _FAST_REUSE_SEMANTICS = _jax_xc.ArrayCopySemantics.REUSE_INPUT
    _FAST_COPY_SEMANTICS = _jax_xc.ArrayCopySemantics.ALWAYS_COPY
except Exception:
    _jax_config = None
    _jax_core = None
    _FAST_SHARD_ARGS = None
    _FAST_BATCHED_DEVICE_PUT = None
    _ShapedArray = None
    _FAST_REUSE_SEMANTICS = None
    _FAST_COPY_SEMANTICS = None

_FAST_CANONICAL_DTYPES = frozenset(
    (
        np.dtype(np.int32),
        np.dtype(np.uint32),
        np.dtype(np.int16),
        np.dtype(np.uint16),
        np.dtype(np.int8),
        np.dtype(np.uint8),
        np.dtype(np.bool_),
        np.dtype(np.float32),
        np.dtype(np.float16),
    )
)
_FAST_AVAL_CACHE: dict[tuple[tuple[int, ...], np.dtype], tp.Any] = {}
_FAST_SHARDING_DEVICES_CACHE: dict[int, tuple[tp.Any, list[tp.Any], int]] = {}


def _is_fast_replicated_np(arr: tp.Any) -> bool:
    return type(arr) is np.ndarray and arr.dtype in _FAST_CANONICAL_DTYPES and arr.flags.c_contiguous


def _fast_put_replicated_np_list(
    items: list[np.ndarray],
    sharding: tp.Any,
    *,
    assume_immutable: bool = False,
) -> list[jax.Array] | None:
    """Place 1..N contiguous canonical NumPy arrays onto a single-host replicated sharding via C++ PJRT."""
    n = len(items)
    semantics = _FAST_REUSE_SEMANTICS if assume_immutable else _FAST_COPY_SEMANTICS
    if (
        _FAST_SHARD_ARGS is not None
        and semantics is not None
        and _jax_config is not None
        and _jax_config.use_cpp_shard_args.value
    ):
        try:
            return list(_FAST_SHARD_ARGS([sharding] * n, [None] * n, [semantics] * n, items))
        except Exception:
            return None
    if _FAST_BATCHED_DEVICE_PUT is not None and _ShapedArray is not None:
        try:
            sh_id = id(sharding)
            dev_entry = _FAST_SHARDING_DEVICES_CACHE.get(sh_id)
            if dev_entry is None or dev_entry[0] is not sharding:
                devices = list(sharding._addressable_device_assignment)
                if len(_FAST_SHARDING_DEVICES_CACHE) >= 32:
                    _FAST_SHARDING_DEVICES_CACHE.clear()
                dev_entry = (sharding, devices, len(devices))
                _FAST_SHARDING_DEVICES_CACHE[sh_id] = dev_entry
            _, devices, n_dev = dev_entry
            out: list[jax.Array] = []
            for arr in items:
                aval_key = (arr.shape, arr.dtype)
                aval = _FAST_AVAL_CACHE.get(aval_key)
                if aval is None:
                    aval = _ShapedArray(arr.shape, arr.dtype)
                    if len(_FAST_AVAL_CACHE) >= 256:
                        _FAST_AVAL_CACHE.clear()
                    _FAST_AVAL_CACHE[aval_key] = aval
                out.append(_FAST_BATCHED_DEVICE_PUT(aval, sharding, [arr] * n_dev, devices, True))
            return out
        except Exception:
            return None
    return None


def _try_fast_single_host_put(
    values: tp.Any,
    shardings: tp.Any,
    *,
    assume_immutable: bool = False,
) -> tp.Any:
    """Fast C++ placement for single-host replicated contiguous NumPy arrays (single or flat tuple/list)."""
    if (
        _jax_core is None
        or jax.device_put is not _DEFAULT_JAX_DEVICE_PUT
        or jax.process_count() != 1
        or not _jax_core.trace_state_clean()
        or not isinstance(shardings, (NamedSharding, SingleDeviceSharding))
        or not getattr(shardings, "is_fully_replicated", False)
        or not getattr(shardings, "is_fully_addressable", False)
    ):
        return _UNHANDLED
    if _is_fast_replicated_np(values):
        placed = _fast_put_replicated_np_list([values], shardings, assume_immutable=assume_immutable)
        return placed[0] if placed is not None else _UNHANDLED
    val_type = type(values)
    if (val_type is tuple or val_type is list) and values and all(_is_fast_replicated_np(v) for v in values):
        placed = _fast_put_replicated_np_list(list(values), shardings, assume_immutable=assume_immutable)
        if placed is not None:
            return tuple(placed) if val_type is tuple else placed
    return _UNHANDLED


def mark_host_payloads_replicated(enabled: bool = True) -> None:
    """Declare that an external plane replicates this process's step stream.

    Called by the engine when the ZMQ step-coordination plane is active.

    Args:
        enabled: Whether host payloads are replicated by construction.
    """
    global _HOST_PAYLOADS_REPLICATED
    _HOST_PAYLOADS_REPLICATED = bool(enabled)


def host_payload_broadcast_needed(host_payloads_replicated: bool | None = None) -> bool:
    """Whether host payloads must be force-broadcast from process 0.

    Args:
        host_payloads_replicated: The owning runner's replication guarantee.
            Explicit ``False`` is isolated from the legacy process flag.
            ``None`` falls back to the process-global flag set by
            :func:`mark_host_payloads_replicated`; engine-owned preparers and
            samplers always pass their own policy.

    Returns:
        ``True`` on multi-process replicated drivers, otherwise ``False``.
    """
    replicated = _HOST_PAYLOADS_REPLICATED if host_payloads_replicated is None else host_payloads_replicated
    return jax.process_count() > 1 and not replicated


def device_put_equality_check_redundant(host_payloads_replicated: bool | None = None) -> bool:
    """Whether ``jax.device_put``'s cross-process equality check is redundant for host payloads.

    Args:
        host_payloads_replicated: The owning runner's replication guarantee; ``None`` falls back to the
            process-global flag set by :func:`mark_host_payloads_replicated`.

    Returns:
        ``True`` only on multi-process runs whose step stream the ZMQ plane replicates, where every process
        builds identical host payloads by construction.
    """
    replicated = _HOST_PAYLOADS_REPLICATED if host_payloads_replicated is None else host_payloads_replicated
    return jax.process_count() > 1 and bool(replicated)


def _place_identical_host_value(value: tp.Any, sharding: tp.Any) -> tp.Any:
    """Place one host value that every process holds identically, from this process's local copy.

    ``None`` is returned unchanged. Already-placed device arrays matching ``sharding`` are returned as-is;
    other device arrays, Python scalars and targets that are not a ``jax.sharding.Sharding`` (``None``, a
    ``Device``) go through ``jax.device_put`` unchanged.
    """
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
    """Recursively place nested ``dict``, ``tuple`` and ``list`` containers of identical host values."""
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


def put_host_payload(
    values: tp.Any,
    shardings: tp.Any,
    *,
    host_payloads_replicated: bool | None = None,
    assume_immutable: bool = False,
) -> tp.Any:
    """``jax.device_put`` for per-step host payloads, without the redundant cross-process equality check.

    On a multi-process run, ``jax.device_put`` of a host (NumPy) array onto a sharding that spans every process
    first verifies that all processes passed the same value (``multihost_utils.assert_equal``): an all-gather
    whose result is copied back to the host. That is a cross-host collective plus a blocking device round trip
    per array, queued behind any in-flight step, so per-step input placement serializes the host with the
    devices. Under the ZMQ step-replication plane every process replays the leader's scheduler output, so the
    payloads are identical by construction, and each process places its own addressable shards from its local
    copy instead (``jax.make_array_from_callback``: same sharding, same canonical dtype, no collective). Nothing
    here detects a divergence: the plane's digest check runs only every ``distributed_verify_digest_interval``
    steps and compares sampled tokens, which a divergent input feeding a cross-host collective can leave equal.
    In every other case this is exactly ``jax.device_put``.

    Args:
        values: One host value, or arbitrarily nested ``dict``/``tuple``/``list`` containers of them. ``None``,
            ``jax.Array`` and Python-scalar entries, and entries whose target is not a ``jax.sharding.Sharding``
            (``None``, a ``Device``), are preserved or placed via ``jax.device_put`` unchanged.
        shardings: One sharding (or ``None``) for all values, or a matching container of shardings.
        host_payloads_replicated: The owning runner's replication guarantee (see
            :func:`device_put_equality_check_redundant`).

    Returns:
        The placed value(s), preserving container structure.
    """
    if not device_put_equality_check_redundant(host_payloads_replicated):
        fast = _try_fast_single_host_put(values, shardings, assume_immutable=assume_immutable)
        if fast is not _UNHANDLED:
            return fast
        return jax.device_put(values, shardings)
    return _place_identical_host_tree(values, shardings)
