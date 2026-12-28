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
"""Rank-major (eSurge SPMD data-parallel) form of the flat-stream KDA serving driver."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.caching import KDACacheView
from easydel.infra.sharding import mesh_axis_size

from .._operation_impl import OperationRegistry
from .._operation_meta import OperationMetadata
from .ragged_kda import RaggedKDAOp, kda_ragged_rows_forward
from .ragged_kda_decode import kda_rows_forward


def _meshless_metadata(metadata: OperationMetadata) -> OperationMetadata:
    """Copy ``metadata`` without a mesh so operations run unsharded inside ``shard_map``."""
    return OperationMetadata(
        runtime_dtype=metadata.runtime_dtype,
        runtime_softmax_dtype=metadata.runtime_softmax_dtype,
        sequence_axis_name=metadata.sequence_axis_name,
        platform=metadata.platform,
        backend=metadata.backend,
        axis_policy=metadata.axis_policy,
        operation_configs=metadata.operation_configs,
        _stored_mesh=None,
    )


def kda_ragged_rows_rank_major_forward(
    query: Float[Array, "dp tokens_per_rank key_dim"],
    key: Float[Array, "dp tokens_per_rank key_dim"],
    value: Float[Array, "dp tokens_per_rank value_dim"],
    beta: Float[Array, "dp tokens_per_rank num_heads"],
    decay: Float[Array, "dp tokens_per_rank num_heads head_dim"],
    conv_kernels: tuple[Array, Array, Array],
    cache_view: KDACacheView,
    query_start_loc: Array,
    context_lens: Array | None = None,
    *,
    metadata: OperationMetadata,
    conv_dtype: jnp.dtype = jnp.bfloat16,
    chunk_size: int = 64,
    decay_lower_bound: float | None = None,
    precision: str = "highest",
    state_indices: Array | None = None,
    flat_forward: Callable[..., tuple[Array, KDACacheView]] = kda_ragged_rows_forward,
    head_axis: str | tuple[str, ...] | None = None,
    fused_decode: bool | None = None,
) -> tuple[Float[Array, "dp tokens_per_rank num_heads d_state"], KDACacheView]:
    """:func:`kda_rows_forward` for eSurge rank-major SPMD data parallelism."""
    if query_start_loc.ndim != 2:
        raise ValueError(
            "kda_ragged_rows_rank_major_forward requires rank-major query_start_loc [dp, rows + 1], got shape "
            f"{tuple(query_start_loc.shape)}"
        )
    dp_size = int(query_start_loc.shape[0])
    rows = int(query_start_loc.shape[1]) - 1
    if rows < 1:
        raise ValueError(
            f"kda_ragged_rows_rank_major_forward needs at least one row per rank, got {query_start_loc.shape}"
        )
    if int(query.shape[0]) != dp_size:
        raise ValueError(
            f"rank-major KDA rows need a [dp, T / dp, D] token batch: the batch {tuple(query.shape)} has "
            f"{query.shape[0]} ranks, query_start_loc {tuple(query_start_loc.shape)} has {dp_size}"
        )
    num_slots = int(cache_view.recurrent_state.shape[0])
    if num_slots % dp_size:
        raise ValueError(
            f"kda_ragged_rows_rank_major_forward: the pool's {num_slots} slots do not split into {dp_size} rank blocks"
        )
    row_arrays: list[Array] = []
    for label, arr in (("context_lens", context_lens), ("state_indices", state_indices)):
        if arr is not None:
            reshaped = jnp.asarray(arr, dtype=jnp.int32).reshape(dp_size, -1)
            if int(reshaped.shape[1]) < rows:
                raise ValueError(f"{label} {tuple(reshaped.shape)} has fewer than {rows} rows per rank")
            row_arrays.append(reshaped[:, :rows])
    has_context, has_slots = context_lens is not None, state_indices is not None

    mesh = metadata.mesh
    dp_axis = resolve_attention_data_parallel_axis(metadata.runtime_sharding_resolver)
    if mesh is None or mesh_axis_size(mesh, dp_axis) != dp_size:
        raise ValueError(
            f"kda_ragged_rows_rank_major_forward: {dp_size} ranks need a mesh whose attention data-parallel axis "
            f"{dp_axis!r} has {dp_size} devices (mesh {getattr(mesh, 'shape', None)})"
        )
    op = OperationRegistry.create("ragged_kda", metadata)
    if not isinstance(op, RaggedKDAOp):
        raise TypeError(f"'ragged_kda' resolved to {type(op).__name__}, expected a RaggedKDAOp")
    if head_axis is None:
        head_axis = op.resolve_head_axis(int(beta.shape[-1]), int(query.shape[1]))
    if head_axis == dp_axis or (isinstance(head_axis, tuple) and dp_axis in head_axis):
        head_axis = None
    local_metadata = _meshless_metadata(metadata)
    view_metadata, layer_index = cache_view.metadata, cache_view.layer_index
    use_fused_decode = (jax.default_backend() == "gpu") if fused_decode is None else bool(fused_decode)

    def rank_body(q, k, v, b, g, kernels, rank_pools, qsl, *rank_rows):
        rows_iter = iter(rank_rows)
        rank_context = next(rows_iter)[0] if has_context else None
        rank_slots = next(rows_iter)[0] if has_slots else None
        view = KDACacheView(
            q_conv_state=rank_pools[0],
            k_conv_state=rank_pools[1],
            v_conv_state=rank_pools[2],
            recurrent_state=rank_pools[3],
            positions=jnp.zeros((int(rank_pools[3].shape[0]),), dtype=jnp.int32),
            metadata=view_metadata,
            layer_index=layer_index,
        )
        out, new_view = kda_rows_forward(
            flat_forward=flat_forward,
            query=q,
            key=k,
            value=v,
            beta=b,
            decay=g,
            conv_kernels=kernels,
            cache_view=view,
            query_start_loc=qsl[0],
            context_lens=rank_context,
            metadata=local_metadata,
            conv_dtype=conv_dtype,
            chunk_size=chunk_size,
            decay_lower_bound=decay_lower_bound,
            precision=precision,
            state_indices=rank_slots,
            fused_decode=use_fused_decode,
        )
        return out, (new_view.q_conv_state, new_view.k_conv_state, new_view.v_conv_state, new_view.recurrent_state)

    stream_spec = PartitionSpec(dp_axis, None, head_axis)
    head_dim_spec = PartitionSpec(dp_axis, None, head_axis, None)
    kernel_spec = PartitionSpec(head_axis, None)
    conv_pool_spec = PartitionSpec(dp_axis, head_axis, None)
    pool_specs = (conv_pool_spec, conv_pool_spec, conv_pool_spec, PartitionSpec(dp_axis, head_axis, None, None))
    row_spec = PartitionSpec(dp_axis, None)
    pools = (cache_view.q_conv_state, cache_view.k_conv_state, cache_view.v_conv_state, cache_view.recurrent_state)
    in_specs = (
        stream_spec,
        stream_spec,
        stream_spec,
        stream_spec,
        head_dim_spec,
        (kernel_spec, kernel_spec, kernel_spec),
        pool_specs,
        row_spec,
        *((row_spec,) * len(row_arrays)),
    )
    with jax.named_scope("easydel-kda-ragged-rows-rank-major"):
        out, new_pools = jax.shard_map(
            rank_body, mesh=mesh, in_specs=in_specs, out_specs=(head_dim_spec, pool_specs), check_vma=False
        )(
            query,
            key,
            value,
            beta,
            decay,
            tuple(conv_kernels),
            pools,
            jnp.asarray(query_start_loc, dtype=jnp.int32),
            *row_arrays,
        )
    return out, cache_view.update_kda_states(*new_pools)


__all__ = ("kda_ragged_rows_rank_major_forward",)
