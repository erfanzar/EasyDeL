"""Import-safe page-pool sizing and sharded allocation helpers."""

from __future__ import annotations

import math
import threading
import time
import typing as tp
from collections.abc import Mapping
from dataclasses import dataclass


def cap_paged_cache_pages(
    num_pages: int,
    *,
    page_size: int,
    data_parallel_size: int = 1,
    max_cache_tokens: int | None = None,
) -> int:
    """Align a page pool to ``data_parallel_size`` without exceeding ``max_cache_tokens``."""
    if page_size <= 0 or data_parallel_size <= 0:
        raise ValueError("page_size and data_parallel_size must be positive")
    pages = int(num_pages)
    if max_cache_tokens is not None and int(max_cache_tokens) > 0:
        pages = min(pages, int(max_cache_tokens) // int(page_size))
    pages = (pages // int(data_parallel_size)) * int(data_parallel_size)
    if pages <= 0:
        raise ValueError("No DP-aligned cache page fits the HBM budget and max_cache_tokens ceiling")
    return pages


@dataclass(frozen=True)
class PagedCacheBudget:
    """Shared pool sizing result, including the busiest physical stage charge."""

    num_pages: int
    page_bytes: int
    num_hidden_layers: int


def compute_paged_cache_budget(
    layer_page_bytes: Mapping[int, int],
    *,
    available_bytes: int | None,
    page_size: int,
    data_parallel_size: int = 1,
    stage_layer_groups: tp.Iterable[tp.Iterable[int]] | None = None,
    num_pages_override: int | None = None,
    max_cache_tokens: int | None = None,
) -> PagedCacheBudget:
    """Size a shared page pool using the maximum physical-stage page footprint."""
    if not layer_page_bytes or any(int(size) <= 0 for size in layer_page_bytes.values()):
        raise ValueError("Per-layer page footprints must be nonempty and positive")
    groups = (
        [list(layer_page_bytes)]
        if stage_layer_groups is None
        else [[int(idx) for idx in group if int(idx) in layer_page_bytes] for group in stage_layer_groups]
    )
    groups = [group for group in groups if group] or [list(layer_page_bytes)]
    page_bytes = max(sum(int(layer_page_bytes[idx]) for idx in group) for group in groups)
    if num_pages_override is None:
        if available_bytes is None:
            raise ValueError("available_bytes is required when num_pages_override is absent")
        num_pages_override = int(available_bytes) // page_bytes
    return PagedCacheBudget(
        num_pages=cap_paged_cache_pages(
            num_pages_override,
            page_size=page_size,
            data_parallel_size=data_parallel_size,
            max_cache_tokens=max_cache_tokens,
        ),
        page_bytes=page_bytes,
        num_hidden_layers=max(len(group) for group in groups),
    )


_AGREEMENT_LOCK = threading.Lock()
_AGREEMENT_ROUNDS: dict[tuple[int, str], list[tp.Any]] = {}


def mesh_process_indices(mesh: tp.Any) -> tuple[int, ...] | None:
    """Return the sorted JAX process indices owning devices of ``mesh``, or ``None``."""
    import numpy as np

    for candidate in (mesh, getattr(mesh, "jax_mesh", None), getattr(mesh, "mesh", None)):
        devices = getattr(candidate, "devices", None)
        if devices is None or callable(devices):
            continue
        try:
            flat = np.asarray(devices, dtype=object).reshape(-1)
            return tuple(sorted({int(device.process_index) for device in flat}))
        except (AttributeError, TypeError, ValueError):
            continue
    return None


def min_across_processes(
    value: int,
    *,
    what: str = "value",
    participants: tp.Iterable[int] | None = None,
    timeout_s: float = 1800.0,
) -> int:
    """Return the minimum of ``value`` over participating JAX processes via the distributed KV store."""
    import jax

    count = int(jax.process_count())
    if count <= 1:
        return int(value)
    index = int(jax.process_index())
    peers = tuple(range(count)) if participants is None else tuple(sorted({int(p) for p in participants}))
    if len(peers) <= 1 or index not in peers:
        return int(value)
    from eformer.loggings import get_logger

    logger = get_logger(__name__)
    try:
        from jax._src.distributed import global_state
    except ImportError:
        global_state = None
    client = getattr(global_state, "client", None)
    if client is None:
        logger.warning(
            "%s: no jax.distributed client, so processes %s cannot agree; keeping this process's %d",
            what,
            list(peers),
            int(value),
        )
        return int(value)
    group = "all" if peers == tuple(range(count)) else "-".join(str(peer) for peer in peers)
    with _AGREEMENT_LOCK:
        rounds = _AGREEMENT_ROUNDS.setdefault((id(client), group), [client, {}])[1]
        round_id = rounds.get(index, 0)
        rounds[index] = round_id + 1
    prefix = f"easydel/min_across_processes/{group}/{round_id}"
    client.key_value_set(f"{prefix}/{index}", str(int(value)), allow_overwrite=True)
    deadline = time.monotonic() + float(timeout_s)
    values = []
    for peer in peers:
        try:
            raw = client.blocking_key_value_get(f"{prefix}/{peer}", max(1, int((deadline - time.monotonic()) * 1000)))
        except Exception as exc:
            raise RuntimeError(
                f"{what}: process {index} waited {float(timeout_s):.0f}s for process {peer} in agreement round "
                f"{round_id} of processes {list(peers)}. Every process that shares the mesh must build its cache "
                "configuration the same number of times and in the same order; one that skipped or repeated a "
                "build leaves the others waiting."
            ) from exc
        values.append(int(raw))
    agreed = min(values)
    logger.info("%s per process %s -> using %d", what, dict(zip(peers, values, strict=True)), agreed)
    return agreed


def sharded_tensor_bytes_per_device(
    shape: tuple[int, ...],
    dtype: tp.Any,
    spec: tp.Any,
    mesh: tp.Any = None,
) -> int:
    """Return the ceiling per-device byte footprint of a sharded tensor after divisibility sanitization."""
    import jax.numpy as jnp

    if not shape or any(int(d) <= 0 for d in shape):
        return 0
    total_bytes = math.prod(int(d) for d in shape) * int(jnp.dtype(dtype).itemsize)
    if mesh is None:
        return total_bytes
    from easydel.infra.sharding import mesh_axis_size, resolve_stage_cache_mesh, sanitize_partition_spec_for_shape

    resolved_mesh = resolve_stage_cache_mesh(mesh)
    if resolved_mesh is None:
        return total_bytes
    sanitized = sanitize_partition_spec_for_shape(spec, tuple(int(d) for d in shape), resolved_mesh)
    divisor = 1
    if sanitized is not None:
        for axis in tuple(sanitized):
            if axis is not None:
                divisor *= max(1, int(mesh_axis_size(resolved_mesh, axis)))
    return (total_bytes + divisor - 1) // max(1, divisor)


def allocate_sharded_zeros(
    shape: tuple[int, ...],
    dtype: tp.Any,
    spec: tp.Any,
    *,
    mesh: tp.Any = None,
) -> tp.Any:
    """Allocate a zeroed array directly on its sanitized ``NamedSharding``, falling back to a sharding constraint."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding
    from spectrax import with_sharding_constraint

    from easydel.infra.sharding import resolve_stage_cache_mesh, sanitize_partition_spec_for_shape

    concrete_shape = tuple(int(d) for d in shape)
    resolved_mesh = resolve_stage_cache_mesh(mesh)
    raw_mesh = getattr(resolved_mesh, "jax_mesh", resolved_mesh)
    if (
        isinstance(raw_mesh, jax.sharding.Mesh)
        and not raw_mesh.empty
        and not isinstance(jnp.zeros((), dtype=jnp.int32), jax.core.Tracer)
    ):
        sanitized = sanitize_partition_spec_for_shape(spec, concrete_shape, raw_mesh)
        return jnp.zeros(concrete_shape, dtype=dtype, device=NamedSharding(raw_mesh, sanitized))
    return with_sharding_constraint(arr=jnp.zeros(concrete_shape, dtype=dtype), sharding=spec)
