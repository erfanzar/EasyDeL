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

"""Shared platform and head-parallel ``shard_map`` plumbing for the compressed-window adapters.

The TPU Mosaic and GPU TileLang FFI custom calls behind these kernels cannot be auto-partitioned by GSPMD on a
multi-device mesh, so the adapters wrap them in ``shard_map``. Queries/outputs are split over the resolved ``HEAD``
axis, every batch-indexed operand over the resolved ``BATCH`` axis, and the single shared KV head is replicated over
heads. The XLA reference path is left to GSPMD (correct on any mesh).
"""

from __future__ import annotations

import typing as tp

import jax
from jax.sharding import PartitionSpec as Ps
from spectrax import common_types

from easydel.utils.helpers import check_bool_flag

_DISABLED_PLATFORMS: tp.Final = ("auto", "off", "none", "disabled")


def resolve_platform(platform: str | None, default: str) -> str | None:
    """Return the ejkernel platform override: the per-call value, else the adapter default; ``None`` means auto."""
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return "xla"
    chosen = platform if platform is not None else default
    if chosen is None or str(chosen).lower() in _DISABLED_PLATFORMS:
        return None
    return str(chosen).lower()


def configured_platform(metadata: tp.Any, impl_name: str) -> str:
    """Return the platform named by the adapter's ejkernel operation config.

    The default platform of a compressed-window adapter comes from the operation config registered under
    ``impl_name`` in ``OperationMetadata.operation_configs`` (``config.operation_configs``); a per-call ``platform=``
    argument still overrides it (see :func:`resolve_platform`).

    Args:
        metadata: The adapter's :class:`~easydel.operations.OperationMetadata`.
        impl_name: The operation's registered name (the key into ``operation_configs``).

    Returns:
        The configured platform string, or ``"auto"`` when no config / platform is set.
    """
    cfg = metadata.get_operation_config(impl_name)
    if cfg is None:
        return "auto"
    platform = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
    return "auto" if platform is None else str(platform)


def _axis_names(entry: tp.Any) -> set[str]:
    """Mesh-axis names referenced by one PartitionSpec entry."""
    if entry is None:
        return set()
    if isinstance(entry, tuple | list):
        return {str(name) for name in entry}
    return {str(entry)}


def head_parallel_shard_map(
    metadata: tp.Any,
    *,
    mode: str,
    platform: str | None,
    batch: int,
    num_heads: int,
    token_valid: bool = False,
    entry_topk: bool = False,
    extra_ranks: tuple[int, ...] = (),
    slot_axes: tuple[str, ...] = (),
) -> dict[str, tp.Any]:
    """Return ``mesh`` / ``in_specs`` / ``out_specs`` kwargs for the ejkernel op, or ``{}`` when not needed.

    ``shard_map`` is built when the op may resolve to a TPU Mosaic or GPU TileLang/Triton custom call (TPU or GPU
    backend and the platform is not forced to ``"xla"``) on a mesh with more than one device.

    When ``slot_axes`` is non-empty and its mesh axes cleanly divide ``batch``,
    operands are partitioned along the slot/batch axis (keeping slot-sharded
    compressed entry pools 100% local with zero all-gather) and heads remain
    local inside each shard. Otherwise queries/outputs/sinks shard along
    ``HEAD`` and batch-indexed operands shard along ``BATCH``.

    Args:
        metadata: The adapter's :class:`~easydel.operations.OperationMetadata`.
        mode: Runtime mode used by the sharding resolver (``MODE_TRAIN`` or ``MODE_DECODE``).
        platform: Resolved platform override (``None`` = auto).
        batch: Global batch size (used to sanitize an indivisible batch spec).
        num_heads: Global query-head count (used to sanitize an indivisible head spec).
        token_valid: Append a spec for a per-key ``[batch, token_kv_len]`` validity operand.
        entry_topk: Append a spec for a ``[batch, q_len, k]`` selected-entry id operand (after ``token_valid``).
        extra_ranks: Ranks of additional batch-major operands (each sharded on axis 0 with the same row spec).
        slot_axes: Optional mesh axes along which cache slots (axis 0) are already sharded.

    Returns:
        Keyword arguments for ``(query, kv, bias, softmax_aux, ...)`` ejkernel calls.
    """
    if platform == "xla" or jax.default_backend() not in ("tpu", "gpu", "cuda"):
        return {}
    mesh = metadata.mesh
    jax_mesh = getattr(mesh, "jax_mesh", mesh)
    if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
        return {}

    mesh_shape = getattr(jax_mesh, "shape", None) or {}
    use_slot_sharding = False
    if slot_axes:
        prod = 1
        valid_axes = True
        for ax in slot_axes:
            if ax not in mesh_shape:
                valid_axes = False
                break
            prod *= int(mesh_shape[ax])
        use_slot_sharding = valid_axes and prod > 1 and (batch % prod == 0)

    if use_slot_sharding:
        rows: tp.Any = slot_axes[0] if len(slot_axes) == 1 else tuple(slot_axes)
        head: tp.Any = None
    else:
        resolver = metadata.runtime_sharding_resolver.with_mesh(mesh)
        head = resolver.resolve(axes=[common_types.HEAD], mode=mode, shape=(num_heads,))[0]
        rows = resolver.resolve(axes=[common_types.BATCH], mode=mode, shape=(batch,))[0]
        if _axis_names(rows) & _axis_names(head):
            rows = None

    in_specs = (
        Ps(rows, head, None, None),  # query: batch + heads sharded
        Ps(rows, None, None),  # kv / token_keys: shared head replicated over heads
        Ps(rows, None, None),  # bias / token_bias: head-broadcast
        Ps(head),  # sinks: per head
    )
    if token_valid:
        in_specs = (*in_specs, Ps(rows, None))  # per-key token validity
    if entry_topk:
        in_specs = (*in_specs, Ps(rows, None, None))  # selected entry ids
    for rank in extra_ranks:
        in_specs = (*in_specs, Ps(rows, *(None,) * max(0, int(rank) - 1)))
    return dict(mesh=jax_mesh, in_specs=in_specs, out_specs=Ps(rows, head, None, None))
