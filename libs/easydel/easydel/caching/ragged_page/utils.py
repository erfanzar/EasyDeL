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

"""Low-level paged KV-cache update routines (Pallas TPU kernel and portable JAX fallback)."""

import jax
from ejkernel.callib import cdiv, ejit  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jaxtyping import Array, Float, Int


def localize_slice_indices_for_page_shard(
    slice_indices: Int[Array, "3 num_slices"],
    total_update_slices: Int[Array, ""],
    *,
    page_size: int,
    local_flat_cache_positions: int,
    page_shard_index: Int[Array, ""] | int = 0,
) -> Int[Array, "3 num_slices"]:
    """Translate global v2 slice offsets into local shard coordinates, zeroing non-local slices."""
    num_valid = jnp.asarray(total_update_slices).reshape(-1)[0].astype(jnp.int32)
    num_slices = int(slice_indices.shape[1])
    if num_slices == 0:
        return slice_indices

    ps = jnp.asarray(page_size, dtype=jnp.int32)
    local_pages = jnp.maximum(jnp.asarray(local_flat_cache_positions, dtype=jnp.int32) // ps, jnp.int32(1))
    shard_idx = jnp.asarray(page_shard_index, dtype=jnp.int32)
    active = jnp.arange(num_slices, dtype=jnp.int32) < num_valid

    global_start = slice_indices[0].astype(jnp.int32)
    local_page = global_start // ps - shard_idx * local_pages
    keep = active & (local_page >= 0) & (local_page < local_pages)

    row0 = jnp.where(keep, local_page * ps + (global_start % ps), jnp.int32(0))
    row1 = jnp.where(keep, slice_indices[1].astype(jnp.int32), jnp.int32(0))
    row2 = jnp.where(keep, slice_indices[2].astype(jnp.int32), jnp.int32(0))
    return jnp.stack((row0, row1, row2), axis=0).astype(slice_indices.dtype)


def _kv_cache_update_kernel(
    slice_indices_ref,
    new_kv_tokens_hbm_ref,
    kv_cache_pages_hbm_ref,
    _,
    vmem_scratch_buffer,
    dma_semaphore,
) -> None:
    """Two-phase HBM -> VMEM -> HBM async DMA Pallas TPU kernel for v2 cache updates."""
    page_id = pl.program_id(0)
    slices_per_page = vmem_scratch_buffer.shape[0]
    base = page_id * slices_per_page

    pending = []
    for i in range(slices_per_page):
        g = base + i
        op = pltpu.make_async_copy(
            new_kv_tokens_hbm_ref.at[pl.ds(slice_indices_ref[1, g], slice_indices_ref[2, g]), ...],
            vmem_scratch_buffer.at[i, pl.ds(0, slice_indices_ref[2, g]), ...],
            dma_semaphore,
        )
        op.start()
        pending.append(op)
    for op in pending:
        op.wait()

    pending.clear()
    for i in range(slices_per_page):
        g = base + i
        op = pltpu.make_async_copy(
            vmem_scratch_buffer.at[i, pl.ds(0, slice_indices_ref[2, g]), ...],
            kv_cache_pages_hbm_ref.at[pl.ds(slice_indices_ref[0, g], slice_indices_ref[2, g]), ...],
            dma_semaphore,
        )
        op.start()
        pending.append(op)
    for op in pending:
        op.wait()


@ejit(static_argnames=["page_size", "slices_per_processing_page"])  # pyright: ignore[reportUntypedFunctionDecorator]
def kv_cache_update(
    new_kv_tokens: Float[Array, "total_tokens num_combined_kv_heads head_dim"],
    slice_indices: Int[Array, "3 num_slices"],
    kv_cache_pages: Float[Array, "total_cache_positions num_combined_kv_heads head_dim"],
    total_update_slices: Int[Array, ""],
    *,
    page_size: int = 32,
    slices_per_processing_page: int = 8,
    page_shard_index: Int[Array, ""] | int = 0,
) -> Float[Array, "total_cache_positions num_combined_kv_heads head_dim"]:
    """TPU Pallas paged KV cache update."""
    slice_indices = localize_slice_indices_for_page_shard(
        slice_indices,
        total_update_slices,
        page_size=page_size,
        local_flat_cache_positions=kv_cache_pages.shape[0],
        page_shard_index=page_shard_index,
    )
    if slice_indices.shape[1] % slices_per_processing_page != 0:
        raise ValueError(f"{slices_per_processing_page=}, {slice_indices.shape[1]=}")
    _, num_kv_heads, head_dim = new_kv_tokens.shape
    if kv_cache_pages.shape[1] != num_kv_heads:
        raise ValueError(f"kv_cache_pages num_kv_heads mismatch: {kv_cache_pages.shape[1]=} != {num_kv_heads=}")
    if kv_cache_pages.shape[2] != head_dim:
        raise ValueError(f"{kv_cache_pages.shape[2]=}!={head_dim=}")
    if head_dim % 128 != 0:
        raise ValueError(f"head_dimension must be divisible by 128, got {head_dim=}")

    prefetch_scalars = [slice_indices]
    vmem = pltpu.VMEM((slices_per_processing_page, page_size, num_kv_heads, head_dim), new_kv_tokens.dtype)
    kernel = pl.pallas_call(
        _kv_cache_update_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch_scalars),
            in_specs=[pl.BlockSpec(memory_space=pltpu.MemorySpace.ANY)] * 2,
            out_specs=[pl.BlockSpec(memory_space=pltpu.MemorySpace.ANY)],
            grid=(cdiv(total_update_slices[0], slices_per_processing_page),),
            scratch_shapes=[vmem, pltpu.SemaphoreType.DMA],
        ),
        out_shape=[jax.ShapeDtypeStruct(kv_cache_pages.shape, dtype=kv_cache_pages.dtype)],
        input_output_aliases={len(prefetch_scalars) + 1: 0},
    )
    return kernel(*prefetch_scalars, new_kv_tokens, kv_cache_pages)[0]


@ejit(static_argnames=["page_size"], donate_argnames=["kv_cache_pages"])  # pyright: ignore[reportUntypedFunctionDecorator]
def kv_cache_update_jax(
    new_kv_tokens: Float[Array, "total_tokens num_kv_heads head_dim"],
    slice_indices: Int[Array, "3 num_slices"],
    kv_cache_pages: Float[Array, "total_cache_positions num_kv_heads head_dim"],
    total_update_slices: Int[Array, ""],
    *,
    page_size: int = 32,
    page_shard_index: Int[Array, ""] | int = 0,
) -> Float[Array, "total_cache_positions num_kv_heads head_dim"]:
    """Portable vectorized JAX implementation of v2 paged KV-cache slice updates."""
    slice_indices = localize_slice_indices_for_page_shard(
        slice_indices,
        total_update_slices,
        page_size=page_size,
        local_flat_cache_positions=kv_cache_pages.shape[0],
        page_shard_index=page_shard_index,
    )
    num_valid = jnp.asarray(total_update_slices).reshape(-1)[0].astype(jnp.int32)
    if kv_cache_pages.size == 0:
        return kv_cache_pages

    active = jnp.arange(int(slice_indices.shape[1]), dtype=jnp.int32) < num_valid
    slice_lens = jnp.where(active, slice_indices[2].astype(jnp.int32), 0)
    slice_ends = jnp.cumsum(slice_lens, dtype=jnp.int32)
    total_tokens = slice_ends[-1]
    slice_ends_safe = slice_ends.at[-1].set(jnp.int32(new_kv_tokens.shape[0]))

    token_ids = jnp.arange(new_kv_tokens.shape[0], dtype=jnp.int32)
    slice_for_token = jnp.searchsorted(slice_ends_safe, token_ids, side="right").astype(jnp.int32)
    token_offset = token_ids - (slice_ends[slice_for_token] - slice_lens[slice_for_token])

    src = slice_indices[1].astype(jnp.int32)[slice_for_token] + token_offset
    dst = slice_indices[0].astype(jnp.int32)[slice_for_token] + token_offset
    token_mask = (token_ids < total_tokens) & (src >= 0) & (src < new_kv_tokens.shape[0])
    src = jnp.where(token_mask, src, 0)
    dst = jnp.where(token_mask, dst, jnp.asarray(kv_cache_pages.shape[0], dtype=jnp.int32))
    return kv_cache_pages.at[dst].set(new_kv_tokens[src], mode="drop")
