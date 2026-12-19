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

"""Paged and context-bounded ragged-serving selection for sparse indexers."""

from __future__ import annotations

import functools
import typing as tp

import jax
from jax import lax
from jax import numpy as jnp
from jax.sharding import PartitionSpec

from ._primitives import gated_pool_summary, pad_axis
from ._rope import apply_half_freq_rope

if tp.TYPE_CHECKING:
    from ._indexer import SparseIndexer
    from ._token import TokenIndexer

__all__ = ("paged_pool_select", "paged_token_layout", "paged_token_select")

_REPLICATED_POOL_UPDATE_MAX_TOKENS = 64
_PAGE_GRANULAR_UPDATE_MIN_TOKENS = 1024


def _identity(x: jax.Array) -> jax.Array:
    return x


def _paged_pool_topk_impl(platform: str):
    """Registered ``paged_pool_topk`` operation bound to ``platform`` (``pallas`` or ``xla``)."""
    from easydel.operations import resolve_operation

    return functools.partial(resolve_operation("paged_pool_topk"), platform=platform)


def _pool_topk_row_mesh(kernel_mesh, total_tokens: int):
    """Return the mesh :func:`_run_pool_topk` splits rows over, or ``None`` when not row-split."""
    if jax.default_backend() != "tpu":
        return None
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        return None
    mesh = getattr(kernel_mesh, "jax_mesh", kernel_mesh)
    if mesh is None or int(mesh.size) == 1 or int(total_tokens) % int(mesh.size):
        return None
    return mesh


def _run_pool_topk(kernel_mesh, *args, constrain_heads=None, **kwargs) -> jax.Array:
    """Dispatch ``paged_pool_topk``: fused Pallas on TPU, XLA loop otherwise."""
    from easydel.utils.helpers import check_bool_flag

    xla = _paged_pool_topk_impl("xla")
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False) or jax.default_backend() != "tpu":
        return xla(*args, **kwargs)
    pallas = _paged_pool_topk_impl("pallas")
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        auto = [n for n in ambient.axis_names if n not in ambient.manual_axes and ambient.shape[n] > 1]
        return (xla if auto else pallas)(*args, **kwargs)
    mesh = getattr(kernel_mesh, "jax_mesh", kernel_mesh)
    if mesh is None:
        return (pallas if jax.device_count() == 1 else xla)(*args, **kwargs)
    if mesh.size == 1:
        return pallas(*args, **kwargs)
    if constrain_heads is not None:
        args = (constrain_heads(args[0]), constrain_heads(args[1]), *args[2:])
    rep = PartitionSpec()
    if _pool_topk_row_mesh(kernel_mesh, int(args[0].shape[0])) is not None:
        row = PartitionSpec(tuple(mesh.axis_names))
        in_specs, out_specs = (row, row, rep, rep, row, row), row
    else:
        in_specs, out_specs = (rep,) * len(args), rep
    return jax.shard_map(
        lambda *a: pallas(*a, **kwargs), mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
    )(*args)


def paged_token_layout(
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    total_tokens: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Map packed query tokens to ``(sequence, absolute position, valid)``."""
    max_seqs = int(kv_lens.shape[0])
    tok = jnp.arange(total_tokens, dtype=jnp.int32)
    starts = jnp.asarray(query_start_loc, jnp.int32).reshape(-1)
    seq = jnp.clip(
        jnp.searchsorted(starts, tok, side="right", method="compare_all").astype(jnp.int32) - 1, 0, max_seqs - 1
    )
    q_start = query_start_loc[seq]
    q_len = query_start_loc[seq + 1] - q_start
    kv_len = kv_lens[seq]
    pos = kv_len - q_len + (tok - q_start)
    live_end = query_start_loc[jnp.clip(jnp.asarray(num_seqs, jnp.int32), 0, max_seqs)]
    valid = (tok >= query_start_loc[0]) & (tok < live_end) & (pos >= 0) & (pos < kv_len)
    return seq, pos.astype(jnp.int32), valid


def _dp_setup(
    dp_sharding: tuple[tp.Any, tp.Any] | None,
    *,
    total_tokens: int,
    num_rows: int,
    num_pages: int,
) -> tuple[jax.sharding.Mesh, tuple[str, ...], int]:
    """Resolve ``(mesh, page_axis_names, dp_size)`` for a rank-major selector call."""
    if dp_sharding is None:
        raise ValueError(
            "Rank-major (2-D query_start_loc) metadata needs dp_sharding=(mesh, page_axis_names) "
            "(see MLARaggedPagesCacheView.indexer_dp_sharding())."
        )
    mesh, names = dp_sharding
    mesh = getattr(mesh, "jax_mesh", mesh)
    names = tuple(names) if isinstance(names, (tuple, list)) else (names,)
    dp = 1
    for name in names:
        dp *= int(mesh.shape[name])
    for label, size in (("tokens", total_tokens), ("request rows", num_rows), ("pages", num_pages)):
        if int(size) % dp:
            raise ValueError(f"Rank-major DP indexer: {label}={size} is not divisible by the DP size {dp}.")
    return mesh, names, dp


def _dp_rank_local(
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    axis_names: tuple[str, ...],
    dp_size: int,
    local_num_pages: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Slice rank-major serving metadata to the calling DP rank (inside ``shard_map``)."""
    from easydel.infra.sharding import axis_index

    shard_idx = axis_index(axis_names)
    kv_lens = kv_lens.reshape(-1)
    block_tables = block_tables.reshape(-1, block_tables.shape[-1])
    rows = int(kv_lens.shape[0]) // dp_size
    row_start = shard_idx * jnp.int32(rows)
    local_kv = lax.dynamic_slice_in_dim(kv_lens, row_start, rows, axis=0)
    local_tables = lax.dynamic_slice_in_dim(block_tables, row_start, rows, axis=0)
    local_tables = jnp.clip(local_tables - shard_idx * jnp.int32(local_num_pages), 0, local_num_pages - 1)
    local_qsl = query_start_loc[shard_idx]
    num_seqs = jnp.asarray(num_seqs, jnp.int32).reshape(-1)
    local_num = num_seqs[shard_idx] if num_seqs.shape[0] == dp_size else jnp.int32(rows)
    return local_kv, local_tables, local_qsl, local_num


def _dispatch_dp_or_local(
    query_start_loc: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    num_seqs: jax.Array,
    *,
    total_tokens: int,
    num_pages: int,
    dp_sharding: tuple[tp.Any, tp.Any] | None,
    core_fn: tp.Callable[..., tp.Any],
    per_rank_args: tuple[jax.Array, ...],
    per_rank_specs: tuple[bool, ...],
    out_count: int,
    token_pages_arg_idx: int,
    constrain_rows: tp.Callable[[jax.Array], jax.Array] | None = None,
    constrain_pages: tp.Callable[[jax.Array], jax.Array] | None = None,
    extra_local_kwargs: dict[str, tp.Any] | None = None,
    extra_dp_kwargs: dict[str, tp.Any] | None = None,
) -> tp.Any:
    """Validate ragged metadata and dispatch single-rank core or rank-major ``shard_map`` over DP shards."""
    qsl = jnp.asarray(query_start_loc, jnp.int32)
    if qsl.ndim == 1 and block_tables.ndim != 2:
        raise ValueError("block_tables must be [num_seqs, pages_per_seq].")
    if qsl.ndim == 1:
        return core_fn(
            *per_rank_args,
            block_tables,
            kv_lens,
            qsl,
            num_seqs,
            rows_c=constrain_rows or _identity,
            pages_c=constrain_pages or _identity,
            **(extra_local_kwargs or {}),
        )

    mesh, names, dp = _dp_setup(
        dp_sharding, total_tokens=total_tokens, num_rows=int(jnp.size(kv_lens)), num_pages=int(num_pages)
    )
    dp_kw = extra_dp_kwargs or {}

    def per_rank(*args):
        n_extra = len(per_rank_args)
        extra, tables, lens, qsl_, nseq = (
            args[:n_extra],
            args[n_extra],
            args[n_extra + 1],
            args[n_extra + 2],
            args[n_extra + 3],
        )
        local_kv, local_tables, local_qsl, local_num = _dp_rank_local(
            lens,
            tables,
            qsl_,
            nseq,
            axis_names=names,
            dp_size=dp,
            local_num_pages=int(extra[token_pages_arg_idx].shape[0]),
        )
        return core_fn(
            *extra, local_tables, local_kv, local_qsl, local_num, rows_c=_identity, pages_c=_identity, **dp_kw
        )

    row, rep = PartitionSpec(names), PartitionSpec()
    in_specs = (*(row if sharded else rep for sharded in per_rank_specs), rep, rep, rep, rep)
    return jax.shard_map(per_rank, mesh=mesh, in_specs=in_specs, out_specs=(row,) * out_count, check_vma=False)(
        *per_rank_args,
        jnp.asarray(block_tables, jnp.int32),
        jnp.asarray(kv_lens, jnp.int32),
        qsl,
        jnp.asarray(num_seqs, jnp.int32),
    )


def _running_chunk_topk(
    num_chunks: jax.Array,
    lead_shape: tuple[int, ...],
    width: int,
    score_chunk_fn: tp.Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    *,
    chunk_k: int | None = None,
    sort_ascending: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Running exact top-``width`` over ``num_chunks`` steps keeping lowest IDs on ties."""

    def body(carry):
        step, best_vals, best_ids = carry
        scores, ids = score_chunk_fn(step)
        if chunk_k is not None:
            chunk_vals, chunk_pos = jax.lax.top_k(scores, chunk_k)
            chunk_ids = ids + chunk_pos.astype(jnp.int32)
        else:
            chunk_vals, chunk_ids = scores, ids
        merged_vals = jnp.concatenate([best_vals, chunk_vals], axis=-1)
        merged_ids = jnp.concatenate([best_ids, chunk_ids], axis=-1)
        top_vals, top_pos = jax.lax.top_k(merged_vals, width)
        return step + 1, top_vals, jnp.take_along_axis(merged_ids, top_pos, axis=-1)

    init = (
        jnp.int32(0),
        jnp.full((*lead_shape, width), -jnp.inf, jnp.float32),
        jnp.full((*lead_shape, width), -1, jnp.int32),
    )
    _, best_vals, best_ids = jax.lax.while_loop(lambda cr: cr[0] < num_chunks, body, init)
    if sort_ascending:
        big = jnp.iinfo(jnp.int32).max
        ids = jnp.sort(jnp.where(best_vals > -jnp.inf, best_ids, big), axis=-1)
        best_ids = jnp.where(ids == big, -1, ids).astype(jnp.int32)
    return best_vals, best_ids


def _physical_page_row(block_tables: jax.Array, token_pos: jax.Array, seq_ids: jax.Array, page_size: int) -> jax.Array:
    logical = jnp.clip(token_pos // page_size, 0, int(block_tables.shape[1]) - 1)
    return block_tables[seq_ids, logical] * page_size + token_pos % page_size


def _pool_page_update(
    current: jax.Array,
    flat_tokens: jax.Array,
    flat_pools: jax.Array,
    block_tables: jax.Array,
    seq: jax.Array,
    pos: jax.Array,
    valid: jax.Array,
    ape: jax.Array,
    *,
    kpool: int,
    page_size: int,
    key_dtype: tp.Any,
    rows_c: tp.Callable[[jax.Array], jax.Array],
    pages_c: tp.Callable[[jax.Array], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Write one step's ``key | gate`` rows and the summaries of the pools they complete."""
    pages_per_seq = int(block_tables.shape[1])
    pools_per_page = page_size // kpool
    dim = int(flat_pools.shape[-1])
    safe_pos = jnp.maximum(pos, 0)

    dst = jnp.where(valid, _physical_page_row(block_tables, safe_pos, seq, page_size), int(flat_tokens.shape[0]))
    flat_tokens = pages_c(flat_tokens.at[dst].set(current, mode="drop"))

    completes = valid & ((pos + 1) % kpool == 0)
    member_pos = jnp.maximum(pos - (kpool - 1), 0)[:, None] + jnp.arange(kpool, dtype=jnp.int32)[None]
    members = flat_tokens[_physical_page_row(block_tables, member_pos, seq[:, None], page_size)]
    summary = gated_pool_summary(
        members[..., :dim].astype(key_dtype),
        members[..., dim:].astype(key_dtype),
        ape[None],
        axis=1,
        key_dtype=key_dtype,
    )

    pool_page = block_tables[seq, jnp.clip(safe_pos // page_size, 0, pages_per_seq - 1)]
    pool_dst = pool_page * pools_per_page + (safe_pos % page_size) // kpool
    pool_dst = jnp.where(completes, pool_dst, int(flat_pools.shape[0]))
    flat_pools = pages_c(flat_pools.at[pool_dst].set(rows_c(summary.astype(flat_pools.dtype)), mode="drop"))
    return flat_tokens, flat_pools


def _pool_page_update_by_page(
    current: jax.Array,
    flat_tokens: jax.Array,
    flat_pools: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    ape: jax.Array,
    *,
    kpool: int,
    page_size: int,
    key_dtype: tp.Any,
    rows_c: tp.Callable[[jax.Array], jax.Array],
    pages_c: tp.Callable[[jax.Array], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """:func:`_pool_page_update` one page at a time: same pages out, fewer and larger writes."""
    total_tokens, packed_dim = (int(d) for d in current.shape)
    dim = int(flat_pools.shape[-1])
    pools_per_page = page_size // kpool
    num_pages = int(flat_tokens.shape[0]) // page_size
    max_seqs, pages_per_seq = (int(d) for d in block_tables.shape)
    qsl = jnp.asarray(query_start_loc, jnp.int32).reshape(-1)
    kv = jnp.asarray(kv_lens, jnp.int32).reshape(-1)
    live = jnp.arange(max_seqs, dtype=jnp.int32) < jnp.clip(jnp.asarray(num_seqs, jnp.int32), 0, max_seqs)
    q_start = qsl[:max_seqs]
    q_len = jnp.where(live, qsl[1 : max_seqs + 1] - q_start, 0)
    base = kv - q_len
    first = base // page_size
    count = jnp.where(q_len > 0, (kv - 1) // page_size - first + 1, 0)
    ends = jnp.cumsum(count, dtype=jnp.int32)
    slots = min(total_tokens, total_tokens // page_size + 2 * max_seqs)
    slot = jnp.arange(slots, dtype=jnp.int32)
    row = jnp.minimum(jnp.searchsorted(ends, slot, side="right", method="compare_all").astype(jnp.int32), max_seqs - 1)
    used = slot < ends[-1]
    logical = first[row] + slot - (ends[row] - count[row])
    page = jnp.clip(block_tables[row, jnp.clip(logical, 0, pages_per_seq - 1)], 0, num_pages - 1)
    dst = jnp.where(used, page, num_pages)
    position = logical[:, None] * page_size + jnp.arange(page_size, dtype=jnp.int32)[None, :]
    new = used[:, None] & (position >= base[row][:, None]) & (position < kv[row][:, None])
    token = jnp.clip(q_start[row][:, None] + position - base[row][:, None], 0, total_tokens - 1)

    token_pages = flat_tokens.reshape(num_pages, page_size, packed_dim)
    merged = rows_c(jnp.where(new[..., None], current[token], token_pages[page]))
    token_pages = pages_c(token_pages.at[dst].set(merged, mode="drop"))

    members = merged.reshape(slots, pools_per_page, kpool, packed_dim)
    summary = gated_pool_summary(
        members[..., :dim].astype(key_dtype),
        members[..., dim:].astype(key_dtype),
        ape,
        axis=2,
        key_dtype=key_dtype,
    )
    completes = new[:, kpool - 1 :: kpool]
    pool_pages = flat_pools.reshape(num_pages, pools_per_page, dim)
    pools = rows_c(jnp.where(completes[..., None], summary.astype(flat_pools.dtype), pool_pages[page]))
    pool_pages = pages_c(pool_pages.at[dst].set(pools, mode="drop"))
    return token_pages.reshape(num_pages * page_size, packed_dim), pool_pages.reshape(num_pages * pools_per_page, dim)


def _pool_select_core(
    query: jax.Array,
    key: jax.Array,
    gate: jax.Array,
    head_weights: jax.Array,
    ape: jax.Array,
    token_pages: jax.Array,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    kpool: int,
    select_k: int,
    sm_scale: float,
    relu: bool,
    precision: tp.Any,
    chunk: int,
    rows_c: tp.Callable[[jax.Array], jax.Array],
    pages_c: tp.Callable[[jax.Array], jax.Array],
    kernel_mesh: object | None,
    heads_c: tp.Callable[[jax.Array], jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Page update + pool selection for one set of 1-D ragged metadata (a whole batch or one DP rank)."""
    num_pages, page_size, packed_dim = token_pages.shape
    dim = packed_dim // 2
    pools_per_page = page_size // kpool
    total_tokens = int(query.shape[0])

    seq, pos, valid = paged_token_layout(kv_lens, query_start_loc, num_seqs, total_tokens)
    seq, pos, valid = rows_c(seq), rows_c(pos), rows_c(valid)

    current = rows_c(jnp.concatenate([key, gate.astype(key.dtype)], axis=-1).astype(token_pages.dtype))
    flat_tokens = pages_c(token_pages.reshape(num_pages * page_size, packed_dim))
    flat_pools = pool_pages.reshape(num_pages * pools_per_page, dim)
    by_page = total_tokens >= _PAGE_GRANULAR_UPDATE_MIN_TOKENS
    if by_page:
        update = functools.partial(_pool_page_update_by_page, kpool=kpool, page_size=page_size, key_dtype=key.dtype)
        operands = (
            current,
            flat_tokens,
            flat_pools,
            block_tables,
            jnp.asarray(kv_lens, jnp.int32),
            jnp.asarray(query_start_loc, jnp.int32),
            jnp.asarray(num_seqs, jnp.int32),
            ape,
        )
    else:
        update = functools.partial(_pool_page_update, kpool=kpool, page_size=page_size, key_dtype=key.dtype)
        operands = (current, flat_tokens, flat_pools, block_tables, seq, pos, valid, ape)
    row_mesh = _pool_topk_row_mesh(kernel_mesh, total_tokens)
    if row_mesh is not None and (by_page or total_tokens <= _REPLICATED_POOL_UPDATE_MAX_TOKENS):
        rep = PartitionSpec()
        flat_tokens, flat_pools = jax.shard_map(
            functools.partial(update, rows_c=_identity, pages_c=_identity),
            mesh=row_mesh,
            in_specs=(rep,) * len(operands),
            out_specs=(rep, rep),
            check_vma=False,
        )(*operands)
        flat_tokens, flat_pools = pages_c(flat_tokens), pages_c(flat_pools)
    else:
        flat_tokens, flat_pools = update(*operands, rows_c=rows_c, pages_c=pages_c)

    num_complete = jnp.where(valid, (pos + 1) // kpool, 0)
    best_ids = _run_pool_topk(
        kernel_mesh,
        query,
        head_weights,
        flat_pools.reshape(pool_pages.shape),
        block_tables,
        seq,
        num_complete,
        constrain_heads=heads_c,
        k=select_k,
        sm_scale=sm_scale,
        relu=relu,
        precision=precision,
        pool_chunk=chunk,
    )
    tail = jnp.where(valid & ((pos + 1) % kpool != 0), (pos + 1) // kpool, -1)[:, None]
    selected = jnp.where(valid[:, None], jnp.concatenate([best_ids, tail], axis=-1), -1).astype(jnp.int32)
    return (
        jax.lax.stop_gradient(selected),
        pages_c(flat_tokens.reshape(token_pages.shape)),
        pages_c(flat_pools.reshape(pool_pages.shape)),
    )


def paged_pool_select(
    indexer: SparseIndexer,
    hidden_states: jax.Array,
    q_resid: jax.Array | None,
    token_pages: jax.Array,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    pool_chunk: int = 1024,
    constrain_rows: tp.Callable[[jax.Array], jax.Array] | None = None,
    constrain_pages: tp.Callable[[jax.Array], jax.Array] | None = None,
    kernel_mesh: object | None = None,
    dp_sharding: tuple[tp.Any, tp.Any] | None = None,
    constrain_heads: tp.Callable[[jax.Array], jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Update the paged indexer state and select pools for every packed token."""
    config = indexer.config
    if config.kind != "pool":
        raise ValueError("paged_pool_select requires a kind='pool' indexer.")
    kpool, dim = int(config.kpool_size), int(indexer.head_dim)
    num_pages, page_size, packed_dim = token_pages.shape
    if packed_dim != 2 * dim:
        raise ValueError(f"token_pages last dim must be 2*index_head_dim={2 * dim}, got {packed_dim}.")
    if page_size % kpool:
        raise ValueError(f"page_size ({page_size}) must be a multiple of kpool ({kpool}).")
    pools_per_page = page_size // kpool
    if pool_pages.shape != (num_pages, pools_per_page, dim):
        raise ValueError(f"pool_pages must be {(num_pages, pools_per_page, dim)}, got {pool_pages.shape}.")

    query, key, gate = indexer._project(hidden_states[None], None if q_resid is None else q_resid[None], None, None)
    query, key, gate = query[0], key[0], gate[0]
    head_weights = (
        jnp.ones(query.shape[:2], jnp.float32)
        if config.head_reduction == "uniform"
        else indexer.weights_proj(hidden_states).astype(jnp.float32) * (indexer.n_heads**-0.5)
    )
    ape = indexer.index_kpool_compress_ape.value.astype(jnp.float32)
    core = functools.partial(
        _pool_select_core,
        kpool=kpool,
        select_k=int(config.index_topk) // kpool,
        sm_scale=float(indexer.softmax_scale),
        relu=config.score_activation == "relu",
        precision=indexer.precision if indexer.precision is not None else jax.lax.Precision.HIGHEST,
        chunk=max(1, int(pool_chunk)),
    )
    return _dispatch_dp_or_local(
        query_start_loc,
        block_tables,
        kv_lens,
        num_seqs,
        total_tokens=int(hidden_states.shape[0]),
        num_pages=int(num_pages),
        dp_sharding=dp_sharding,
        core_fn=core,
        per_rank_args=(query, key, gate, head_weights, ape, token_pages, pool_pages),
        per_rank_specs=(True, True, True, True, False, True, True),
        out_count=3,
        token_pages_arg_idx=5,
        constrain_rows=constrain_rows,
        constrain_pages=constrain_pages,
        extra_local_kwargs={"kernel_mesh": kernel_mesh, "heads_c": constrain_heads},
        extra_dp_kwargs={"kernel_mesh": None, "heads_c": None},
    )


def _page_size_for(entries: int, preferred: int = 128) -> int:
    """Largest power-of-two <= ``preferred`` dividing ``entries``, else ``preferred`` (padded)."""
    size = preferred
    while size > 1:
        if entries % size == 0:
            return size
        size //= 2
    return preferred


def slot_buffer_pages(keys: jax.Array, page_size: int) -> tuple[jax.Array, jax.Array]:
    """View a per-slot key buffer ``[B, T, D]`` as pages plus a trivial page table."""
    batch, entries, dim = keys.shape
    pad = (-entries) % page_size
    keys = pad_axis(keys, pad, axis=1)
    pages_per_slot = (entries + pad) // page_size
    pages = keys.reshape(batch * pages_per_slot, page_size, dim)
    tables = jnp.arange(batch * pages_per_slot, dtype=jnp.int32).reshape(batch, pages_per_slot)
    return pages, tables


def bounded_entry_topk(
    query: jax.Array,
    head_weights: jax.Array,
    keys: jax.Array,
    num_reachable: jax.Array,
    k: int,
    *,
    sm_scale: float = 1.0,
    relu: bool = True,
    precision: tp.Any = None,
    chunk: int = 1024,
    kernel_mesh: object | None = None,
) -> jax.Array:
    """Exact top-``k`` entries per query over its reachable prefix of a per-slot key buffer."""
    batch, seq, heads, dim = query.shape
    entries = int(keys.shape[1])
    k = min(int(k), entries)
    if k == 0 or seq == 0:
        return jnp.full((batch, seq, k), -1, jnp.int32)
    pages, tables = slot_buffer_pages(keys, _page_size_for(entries))
    rows = batch * seq
    ids = _run_pool_topk(
        kernel_mesh,
        query.reshape(rows, heads, dim).astype(jnp.float32),
        head_weights.reshape(rows, heads).astype(jnp.float32),
        pages,
        tables,
        jnp.repeat(jnp.arange(batch, dtype=jnp.int32), seq),
        jnp.clip(num_reachable.reshape(rows).astype(jnp.int32), 0, entries),
        k=k,
        sm_scale=float(sm_scale),
        relu=bool(relu),
        precision=precision,
        pool_chunk=int(chunk),
    )
    return jax.lax.stop_gradient(ids.reshape(batch, seq, k))


def _slot_chunk_scores(
    query: jax.Array,
    head_weights: jax.Array,
    chunk_keys: jax.Array,
    *,
    sm_scale: float,
    relu: bool,
    precision: tp.Any,
) -> jax.Array:
    """``sum_h w[b, s, h] * act(sm_scale * <q[b, s, h], k[b, c]>)`` as fp32 ``[B, S, C]``."""
    batch, seq, heads, _ = query.shape
    keys = chunk_keys.astype(jnp.float32)

    def head(h, acc):
        qh = jax.lax.dynamic_index_in_dim(query, h, axis=2, keepdims=False)
        wh = jax.lax.dynamic_index_in_dim(head_weights, h, axis=2, keepdims=False)
        s = jnp.einsum("bsd,bcd->bsc", qh, keys, precision=precision) * sm_scale
        return acc + (jax.nn.relu(s) if relu else s) * wh[..., None]

    return jax.lax.fori_loop(0, heads, head, jnp.zeros((batch, seq, keys.shape[1]), jnp.float32))


def running_entry_topk(
    query: jax.Array,
    head_weights: jax.Array,
    keys: jax.Array,
    num_reachable: jax.Array,
    k: int,
    *,
    candidate_blocks: jax.Array | None = None,
    block_size: int = 1,
    sm_scale: float = 1.0,
    relu: bool = True,
    precision: tp.Any = None,
    chunk: int = 2048,
) -> jax.Array:
    """Running exact top-``k`` over each query's reachable prefix of its slot's keys."""
    batch, seq, _, _ = query.shape
    entries = int(keys.shape[1])
    width = min(int(k), entries)
    if width == 0 or seq == 0:
        return jnp.full((batch, seq, width), -1, jnp.int32)
    c = max(1, min(int(chunk), entries))
    if candidate_blocks is not None:
        c = -(-c // block_size) * block_size
    keys = pad_axis(keys, (-entries) % c, axis=1)
    q, w = query.astype(jnp.float32), head_weights.astype(jnp.float32)
    lens = jnp.clip(num_reachable.astype(jnp.int32), 0, entries)
    num_chunks = (jnp.max(lens, initial=0) + c - 1) // c
    off = jnp.arange(c, dtype=jnp.int32)
    if candidate_blocks is not None:
        big = jnp.iinfo(jnp.int32).max
        cand = jnp.where(candidate_blocks.astype(jnp.int32) >= 0, candidate_blocks.astype(jnp.int32), big)
        search = jax.vmap(jax.vmap(jnp.searchsorted))
        blocks_per_chunk = c // block_size

    def _score_chunk(step: jax.Array) -> tuple[jax.Array, jax.Array]:
        start = step * c
        chunk_keys = jax.lax.dynamic_slice_in_dim(keys, start, c, axis=1)
        scores = _slot_chunk_scores(q, w, chunk_keys, sm_scale=sm_scale, relu=relu, precision=precision)
        ok = (start + off) < lens[..., None]
        if candidate_blocks is not None:
            blk = jnp.broadcast_to(
                start // block_size + jnp.arange(blocks_per_chunk, dtype=jnp.int32), (batch, seq, blocks_per_chunk)
            )
            pos = jnp.clip(search(cand, blk), 0, cand.shape[-1] - 1)
            ok = ok & jnp.repeat(jnp.take_along_axis(cand, pos, axis=-1) == blk, block_size, axis=-1)
        return jnp.where(ok, scores, -jnp.inf), start

    _, ids = _running_chunk_topk(num_chunks, (batch, seq), width, _score_chunk, chunk_k=min(width, c))
    return jax.lax.stop_gradient(ids)


def slot_entry_topk(
    query: jax.Array,
    head_weights: jax.Array,
    keys: jax.Array,
    num_reachable: jax.Array,
    k: int,
    *,
    candidate_blocks: jax.Array | None = None,
    block_size: int = 1,
    sm_scale: float = 1.0,
    relu: bool = True,
    precision: tp.Any = None,
    kernel_mesh: object | None = None,
) -> jax.Array:
    """Context-bounded top-``k`` entry selection over per-slot key buffers."""
    kwargs = dict(sm_scale=sm_scale, relu=relu, precision=precision)
    if candidate_blocks is not None:
        return bounded_candidate_entry_topk(
            query, head_weights, keys, candidate_blocks, num_reachable, k, block_size, kernel_mesh=kernel_mesh, **kwargs
        )
    if query.shape[1] == 1:
        return bounded_entry_topk(query, head_weights, keys, num_reachable, k, kernel_mesh=kernel_mesh, **kwargs)
    return running_entry_topk(query, head_weights, keys, num_reachable, k, **kwargs)


def bounded_block_max_topk(
    query: jax.Array,
    head_weights: jax.Array,
    keys: jax.Array,
    num_reachable: jax.Array,
    topk_blocks: int,
    block_size: int,
    *,
    sm_scale: float = 1.0,
    relu: bool = True,
    precision: tp.Any = None,
    chunk_blocks: int = 128,
) -> jax.Array:
    """Level one of a two-level top-k: each query's ``topk_blocks`` best blocks of ``block_size`` entries."""
    batch, seq, _, _ = query.shape
    entries = int(keys.shape[1])
    num_blocks = -(-entries // block_size)
    kb = min(int(topk_blocks), num_blocks)
    if kb == 0 or seq == 0:
        return jnp.full((batch, seq, kb), -1, jnp.int32)
    cb = max(1, min(int(chunk_blocks), num_blocks))
    span = cb * block_size
    keys = pad_axis(keys, (-entries) % span, axis=1)
    q, w = query.astype(jnp.float32), head_weights.astype(jnp.float32)
    lens = jnp.clip(num_reachable.astype(jnp.int32), 0, entries)
    last = jnp.where(lens > 0, (lens - 1) // block_size, -1)
    num_chunks = (jnp.max(lens, initial=0) + span - 1) // span
    entry_off = jnp.arange(span, dtype=jnp.int32)
    block_off = jnp.arange(cb, dtype=jnp.int32)

    def _score_chunk(step: jax.Array) -> tuple[jax.Array, jax.Array]:
        start = step * span
        chunk_keys = jax.lax.dynamic_slice_in_dim(keys, start, span, axis=1)
        scores = _slot_chunk_scores(q, w, chunk_keys, sm_scale=sm_scale, relu=relu, precision=precision)
        scores = jnp.where(start + entry_off < lens[..., None], scores, -jnp.inf)
        blocks = scores.reshape(batch, seq, cb, block_size).max(axis=-1)
        blocks = jnp.where(step * cb + block_off == last[..., None], jnp.inf, blocks)
        return blocks, step * cb

    _, ids = _running_chunk_topk(num_chunks, (batch, seq), kb, _score_chunk, chunk_k=min(kb, cb))
    return jax.lax.stop_gradient(ids)


def bounded_candidate_entry_topk(
    query: jax.Array,
    head_weights: jax.Array,
    keys: jax.Array,
    candidate_blocks: jax.Array,
    num_reachable: jax.Array,
    k: int,
    block_size: int,
    *,
    sm_scale: float = 1.0,
    relu: bool = True,
    precision: tp.Any = None,
    chunk: int = 1024,
    kernel_mesh: object | None = None,
) -> jax.Array:
    """Exact top-``k`` entries per query, scored only inside its published candidate blocks."""
    batch, seq, heads, dim = query.shape
    entries = int(keys.shape[1])
    width = min(int(k), entries)
    kb = int(candidate_blocks.shape[-1])
    k_eff = min(width, kb * block_size)
    if k_eff == 0 or seq == 0:
        return jnp.full((batch, seq, width), -1, jnp.int32)
    num_blocks = -(-entries // block_size)
    keys = pad_axis(keys, num_blocks * block_size - entries, axis=1)
    pages = keys.reshape(batch * num_blocks, block_size, dim)
    rows = batch * seq
    cand = candidate_blocks.reshape(rows, kb).astype(jnp.int32)
    valid = cand >= 0
    n_valid = jnp.sum(valid, axis=-1).astype(jnp.int32)
    lens = jnp.clip(num_reachable.reshape(rows).astype(jnp.int32), 0, entries)
    newest = jnp.take_along_axis(cand, jnp.maximum(n_valid - 1, 0)[:, None], axis=1)[:, 0]
    tail = jnp.clip(lens - newest * block_size, 0, block_size)
    reachable = jnp.where(n_valid > 0, (n_valid - 1) * block_size + tail, 0)
    slot = jnp.repeat(jnp.arange(batch, dtype=jnp.int32), seq)
    tables = jnp.where(valid, slot[:, None] * num_blocks + cand, 0)
    logical = _run_pool_topk(
        kernel_mesh,
        query.reshape(rows, heads, dim).astype(jnp.float32),
        head_weights.reshape(rows, heads).astype(jnp.float32),
        pages,
        tables,
        jnp.arange(rows, dtype=jnp.int32),
        reachable,
        k=k_eff,
        sm_scale=float(sm_scale),
        relu=bool(relu),
        precision=precision,
        pool_chunk=int(chunk),
    )
    block = jnp.take_along_axis(cand, jnp.clip(logical // block_size, 0, kb - 1), axis=1)
    entry = jnp.where(logical >= 0, block * block_size + logical % block_size, -1)
    if k_eff < width:
        entry = jnp.concatenate([entry, jnp.full((rows, width - k_eff), -1, jnp.int32)], axis=-1)
    return jax.lax.stop_gradient(entry.reshape(batch, seq, width).astype(jnp.int32))


def _token_select_core(
    query: jax.Array,
    key: jax.Array,
    head_weights: jax.Array,
    freq: jax.Array,
    token_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    rope_dim: int,
    rope_interleave: bool,
    softmax_scale: float,
    select_k: int,
    chunk: int,
    precision: tp.Any,
    rows_c: tp.Callable[[jax.Array], jax.Array],
    pages_c: tp.Callable[[jax.Array], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Key-page update + running top-k for one set of 1-D ragged metadata."""
    num_pages, page_size, dim = token_pages.shape
    total_tokens = int(query.shape[0])
    seq, pos, valid = paged_token_layout(kv_lens, query_start_loc, num_seqs, total_tokens)

    if rope_dim > 0:
        rope_pos = jnp.clip(pos, 0, int(freq.shape[0]) - 1)
        cos, sin = jnp.split(freq[rope_pos], 2, axis=-1)
        cos, sin = cos[None, :, : rope_dim // 2], sin[None, :, : rope_dim // 2]
        q_pe = apply_half_freq_rope(query[None, ..., :rope_dim], cos, sin, interleaved=rope_interleave)[0]
        k_pe = apply_half_freq_rope(key[None, :, None, :rope_dim], cos, sin, interleaved=rope_interleave)[0, :, 0]
        query = jnp.concatenate([q_pe, query[..., rope_dim:]], axis=-1)
        key = jnp.concatenate([k_pe, key[..., rope_dim:]], axis=-1)

    flat = pages_c(token_pages.reshape(num_pages * page_size, dim))
    dst = jnp.where(valid, _physical_page_row(block_tables, jnp.maximum(pos, 0), seq, page_size), num_pages * page_size)
    flat = pages_c(flat.at[dst].set(rows_c(key.astype(token_pages.dtype)), mode="drop"))

    visible = jnp.where(valid, pos + 1, 0)
    num_chunks = (jnp.max(visible) + chunk - 1) // chunk
    offsets = jnp.arange(chunk, dtype=jnp.int32)

    def _score_chunk(step: jax.Array) -> tuple[jax.Array, jax.Array]:
        ids = step * chunk + offsets
        ok = ids[None, :] < visible[:, None]
        rows = _physical_page_row(block_tables, jnp.where(ok, ids[None, :], 0), seq[:, None], page_size)
        scores = jnp.einsum("thd,tcd->thc", query, flat[rows].astype(jnp.float32), precision=precision) * softmax_scale
        scores = jnp.einsum("thc,th->tc", jax.nn.relu(scores), head_weights, precision=precision)
        return jnp.where(ok, scores, -jnp.inf), jnp.broadcast_to(ids[None], scores.shape)

    best_vals, best_ids = _running_chunk_topk(
        num_chunks, (total_tokens,), select_k, _score_chunk, chunk_k=None, sort_ascending=False
    )
    selected = jnp.where((best_vals > -jnp.inf) & valid[:, None], best_ids, -1).astype(jnp.int32)
    return jax.lax.stop_gradient(selected), pages_c(flat.reshape(token_pages.shape))


def paged_token_select(
    indexer: TokenIndexer,
    hidden_states: jax.Array,
    q_resid: jax.Array | None,
    frequencies: jax.Array | None,
    token_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    key_chunk: int = 256,
    constrain_rows: tp.Callable[[jax.Array], jax.Array] | None = None,
    constrain_pages: tp.Callable[[jax.Array], jax.Array] | None = None,
    dp_sharding: tuple[tp.Any, tp.Any] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Update the paged key state of a per-token :class:`TokenIndexer` and select tokens."""
    heads, dim = int(indexer.index_n_heads), int(indexer.index_head_dim)
    num_pages, _page_size, key_dim = token_pages.shape
    if key_dim != dim:
        raise ValueError(f"token_pages last dim must be index_head_dim={dim}, got {key_dim}.")
    total_tokens = int(hidden_states.shape[0])

    query = (
        indexer.wq_b(q_resid if q_resid is not None else hidden_states)
        .reshape(total_tokens, heads, dim)
        .astype(jnp.float32)
    )
    key = indexer.k_norm(indexer.wk(hidden_states)).astype(jnp.float32)
    head_weights = indexer.kernels_proj(hidden_states).astype(jnp.float32) * (heads**-0.5)

    rope_dim, freq = 0, jnp.zeros((1, 2), jnp.float32)
    if frequencies is not None:
        freq = jnp.asarray(frequencies.value if hasattr(frequencies, "value") else frequencies)
        rope_dim = min(int(indexer.indexer_config.rope_dim), dim, (int(freq.shape[-1]) // 2) * 2)
        rope_dim -= rope_dim % 2

    core = functools.partial(
        _token_select_core,
        rope_dim=int(rope_dim),
        rope_interleave=bool(indexer.indexer_rope_interleave),
        softmax_scale=float(indexer.softmax_scale),
        select_k=int(indexer.index_topk),
        chunk=max(1, int(key_chunk)),
        precision=indexer.precision,
    )
    return _dispatch_dp_or_local(
        query_start_loc,
        block_tables,
        kv_lens,
        num_seqs,
        total_tokens=total_tokens,
        num_pages=int(num_pages),
        dp_sharding=dp_sharding,
        core_fn=core,
        per_rank_args=(query, key, head_weights, freq, token_pages),
        per_rank_specs=(True, True, True, False, True),
        out_count=2,
        token_pages_arg_idx=4,
        constrain_rows=constrain_rows,
        constrain_pages=constrain_pages,
    )
