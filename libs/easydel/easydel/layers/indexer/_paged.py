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

"""Paged (ragged-serving) selection for the k-pool :class:`SparseIndexer`.

The dense indexer re-reads a ``[batch, kv, 2*dim+1]`` packed state every step. On the
ragged-pages serving path that would mean materialising a per-row ``max_model_len``
window, which is what made the first attempt 145x slower. Here the state lives in pages
addressed through the *same page table as the KV cache*:

* ``token_pages [num_pages, page_size, 2*dim]``: each token's ``key | gate`` (key dtype,
  exactly as the dense indexer packs it).
* ``pool_pages [num_pages, page_size // kpool, dim]``: the gated summary of every
  *completed* pool, written once on the step its last member arrives.

Scoring reads only pool summaries (1/kpool of the tokens) and only up to each request's
own context, so the cost is proportional to the real context, never to ``max_model_len``.

Semantics equal :meth:`SparseIndexer._select_pool` for serving streams (every cached
token valid, pools aligned to position 0): a query at position ``pos`` may pick the
complete pools ``0 .. (pos + 1) // kpool - 1`` (the "pool end visible" rule) and always
gets the incomplete tail pool. Ties resolve lowest-pool-first like ``jax.lax.top_k`` over
the full pool axis, because the running top-k keeps the current best (lower pool ids)
ahead of every newly scored chunk.

Data-parallel serving passes rank-major metadata (``query_start_loc`` of shape
``[dp, rows + 1]`` with rank-local token offsets, tokens and pages sharded over the DP
axis). The selectors then run the page update and the top-k once per rank under a
``shard_map``, on that rank's rows, pages and block tables rebased to local page ids,
exactly like the DP-local MLA attention path.
"""

from __future__ import annotations

import functools
import typing as tp

import jax
from jax import lax
from jax import numpy as jnp
from jax.sharding import PartitionSpec

from easydel.layers.rotary import apply_rope_interleaved, apply_rope_split_half

if tp.TYPE_CHECKING:
    from ._indexer import SparseIndexer
    from ._token import TokenIndexer


def _identity(x: jax.Array) -> jax.Array:
    return x


def _scatter_rows_drop_in_place(table: jax.Array, idx: jax.Array, values: jax.Array) -> jax.Array:
    """Update ``table[idx] = values`` with ``mode="drop"``, keeping XLA GPU in-place aliasing at ``T == 1``.

    For a 1-row scatter on a reshaped (bitcast) page buffer, XLA GPU lowers ``scatter`` into
    ``fused_dynamic_update_slice`` which fails input-output buffer aliasing and copies the full
    multi-GB page table on every step (34.541 GB temp allocation on B300 GLM-5.3-Flash at bucket=1
    vs 0.131 GB at bucket=4). Appending a single out-of-bounds sentinel row (dropped by ``mode="drop"``)
    keeps XLA on the in-place ``fused_scatter`` path with bit-identical outputs.
    """
    if jax.default_backend() in ("gpu", "cuda") and int(idx.shape[0]) == 1:
        oob = jnp.full((1,), int(table.shape[0]), dtype=idx.dtype)
        idx = jnp.concatenate([idx, oob], axis=0)
        values = jnp.concatenate([values, values], axis=0)
    return table.at[idx].set(values, mode="drop")


def _token_rope_interleaved(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Interleaved (even/odd pair) RoPE with half-width ``cos`` / ``sin`` of shape ``[batch, seq, rope_dim // 2]``.

    The tables gain a head axis so they broadcast over ``x`` of shape ``[batch, seq, ..., rope_dim]``.
    """
    return apply_rope_interleaved(x, cos[..., None, :], sin[..., None, :])


def _token_rope_split(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Split-half (NeoX) RoPE with half-width ``cos`` / ``sin`` of shape ``[batch, seq, rope_dim // 2]``."""
    cos = jnp.concatenate([cos, cos], axis=-1)
    sin = jnp.concatenate([sin, sin], axis=-1)
    return apply_rope_split_half(x, cos, sin, unsqueeze_dim=-2, compute_dtype=None)


def _paged_pool_topk_impl(platform: str):
    """Registered ``paged_pool_topk`` operation bound to ``platform`` (``pallas`` or ``xla``)."""
    from easydel.operations import resolve_operation

    op = resolve_operation("paged_pool_topk")
    return functools.partial(op, platform=platform)


def _run_pool_topk(kernel_mesh, *args, constrain_heads=None, **kwargs) -> jax.Array:
    """Dispatch ``paged_pool_topk``: fused Pallas on TPU, XLA loop otherwise.

    A Pallas call cannot be SPMD-partitioned, so on a multi-device mesh it runs under a
    replicated ``shard_map`` over ``kernel_mesh`` (valid only while the indexer pages are
    replicated; the cache view returns ``None`` otherwise, which keeps the XLA path).

    ``constrain_heads`` optionally pins the query ``[T, H, D]`` and head weights ``[T, H]`` to
    their head-sharded projection layout (``MLARaggedPagesCacheView.constrain_indexer_heads``)
    on both multi-device paths, so XLA moves the small activation (an all-to-all onto the row split, an
    all-gather onto the replicated call) instead of all-gathering the projection weights.
    """
    from easydel.utils.helpers import check_bool_flag

    xla = _paged_pool_topk_impl("xla")
    backend = jax.default_backend()
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False) or backend not in ("tpu", "gpu"):
        return xla(*args, **kwargs)
    accel = _paged_pool_topk_impl("pallas" if backend == "tpu" else "auto")
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        auto = [n for n in ambient.axis_names if n not in ambient.manual_axes and ambient.shape[n] > 1]
        return (xla if auto else accel)(*args, **kwargs)
    mesh = getattr(kernel_mesh, "jax_mesh", kernel_mesh)
    if mesh is None:
        return (accel if jax.device_count() == 1 else xla)(*args, **kwargs)
    if mesh.size == 1:
        return accel(*args, **kwargs)
    rep = PartitionSpec()
    # args: (query [T,H,D], head_weights [T,H], pool_pages, block_tables, seq_ids [T], num_pools [T]).
    # Rows are independent, so split them over every mesh device: each device scores only its
    # slice and just the small [T, k] ids are gathered, instead of all-gathering the query and
    # repeating the whole top-k on every device. Pages and the block table stay replicated.
    if constrain_heads is not None:
        # The query and head weights leave column-parallel projections sharded over heads. Pinned to that layout,
        # XLA reshards the small activation (an all-to-all onto the row split, an all-gather onto the replicated
        # call); unpinned, it all-gathers the projection weights on every call instead (GLM-5.3-Flash: the bf16
        # [32, 128, 1536] indexer query weight in every DSA layer, ~1.3 ms of a 17 ms cc=1 decode step at ep8 x tp8,
        # whose 16- and 32-token buckets take the replicated call).
        args = (constrain_heads(args[0]), constrain_heads(args[1]), *args[2:])
    if _pool_topk_row_mesh(kernel_mesh, int(args[0].shape[0])) is not None:
        row = PartitionSpec(tuple(mesh.axis_names))
        in_specs = (row, row, rep, rep, row, row)
        out_specs = row
    else:
        in_specs = (rep,) * len(args)
        out_specs = rep
    return jax.shard_map(
        lambda *a: accel(*a, **kwargs),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )(*args)


def paged_token_layout(
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    total_tokens: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Map packed query tokens to ``(sequence, absolute position, valid)``.

    Args:
        kv_lens: ``[S]`` context length per sequence *including* the current step.
        query_start_loc: ``[S + 1]`` cumulative query counts.
        num_seqs: Scalar number of live sequences; later tokens are padding.
        total_tokens: Static packed token count.

    Returns:
        ``(seq [T], pos [T], valid [T])`` int32/int32/bool.
    """
    max_seqs = int(kv_lens.shape[0])
    tok = jnp.arange(total_tokens, dtype=jnp.int32)
    # Row of each token: how many sequence starts lie at or before it, minus one, as one fused compare-and-count over
    # the S + 1 offsets (T * (S + 1) compares). jnp.searchsorted's default method is a while loop of log2(S + 1)
    # dependent steps: about 26 us per call on TPU v5p for a 32-row decode step over 33 offsets.
    starts = jnp.asarray(query_start_loc, jnp.int32).reshape(-1)
    rows = jnp.searchsorted(starts, tok, side="right", method="compare_all").astype(jnp.int32) - 1
    seq = jnp.clip(rows, 0, max_seqs - 1)
    q_start = query_start_loc[seq]
    q_len = query_start_loc[seq + 1] - q_start
    kv_len = kv_lens[seq]
    pos = kv_len - q_len + (tok - q_start)
    live_end = query_start_loc[jnp.clip(jnp.asarray(num_seqs, jnp.int32), 0, max_seqs)]
    # Tokens before query_start_loc[0] belong to other shards when a DP-local slice is passed.
    valid = (tok >= query_start_loc[0]) & (tok < live_end) & (pos >= 0) & (pos < kv_len)
    return seq, pos.astype(jnp.int32), valid


# ---------------------------------------------------------------------------------------
# Rank-major data-parallel helpers
# ---------------------------------------------------------------------------------------


def _dp_setup(
    dp_sharding: tuple[tp.Any, tp.Any] | None,
    *,
    total_tokens: int,
    num_rows: int,
    num_pages: int,
) -> tuple[jax.sharding.Mesh, tuple[str, ...], int]:
    """Resolve ``(mesh, page_axis_names, dp_size)`` for a rank-major selector call.

    Raises:
        ValueError: When no DP sharding is given or a dimension does not divide the DP size.
    """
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
    """Slice rank-major serving metadata to the calling DP rank (inside ``shard_map``).

    Mirrors the DP-local MLA attention path: rows are contiguous per rank, block tables hold
    global page ids and are rebased to the rank's local page shard.
    """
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


# ---------------------------------------------------------------------------------------
# k-pool selector (glm5_next)
# ---------------------------------------------------------------------------------------


# Steps of at most this many tokens run the paged indexer's page update replicated on every device of the fused
# top-k's mesh (see _pool_select_core); larger steps keep it on the top-k's row split, which divides the pool-member
# gathers between the devices. Chosen for decode-sized steps: GLM-5.3-Flash's 32-token decode step on 16 v5p chips
# (kpool 4, 128-wide pool summaries, 2 rows per device) spent an all-gather of bf16[16, 2, 128] over all 16 devices in
# every DSA layer, about 29 us each. Steps between 64 and 32,768 tokens were not measured either way.
_REPLICATED_POOL_UPDATE_MAX_TOKENS = 64


def _pool_topk_row_mesh(kernel_mesh, total_tokens: int):
    """The mesh :func:`_run_pool_topk` splits the fused top-k's rows over, or ``None`` when it does not split them."""
    if jax.default_backend() not in ("tpu", "gpu"):
        return None
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        return None
    mesh = getattr(kernel_mesh, "jax_mesh", kernel_mesh)
    if mesh is None or int(mesh.size) == 1 or int(total_tokens) % int(mesh.size):
        return None
    return mesh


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
    """Write one step's ``key | gate`` rows and the summaries of the pools they complete.

    Args:
        current: ``[T, 2 * dim]`` rows to write, in the token-page dtype.
        flat_tokens: ``[P * page_size, 2 * dim]`` flat token pages.
        flat_pools: ``[P * page_size // kpool, dim]`` flat pool pages.
        block_tables: ``[S, pages_per_seq]`` page table.
        seq: ``[T]`` sequence row of each token.
        pos: ``[T]`` absolute position of each token.
        valid: ``[T]`` whether the token is live (others write nothing).
        ape: ``[kpool, dim]`` float32 pool-slot bias of the gates.
        kpool: Tokens per pool.
        page_size: Tokens per page.
        key_dtype: Dtype of the indexer keys (the summary is computed from members cast to it).
        rows_c: Sharding constraint for the written rows.
        pages_c: Sharding constraint keeping the page buffers in their allocation layout.

    Returns:
        ``(flat_tokens, flat_pools)`` after the writes.
    """
    pages_per_seq = int(block_tables.shape[1])
    pools_per_page = page_size // kpool
    dim = int(flat_pools.shape[-1])

    safe_pos = jnp.maximum(pos, 0)
    logical_page = jnp.clip(safe_pos // page_size, 0, pages_per_seq - 1)
    phys_page = block_tables[seq, logical_page]
    in_page = safe_pos % page_size

    dst = jnp.where(valid, phys_page * page_size + in_page, int(flat_tokens.shape[0]))
    flat_tokens = pages_c(_scatter_rows_drop_in_place(flat_tokens, dst, current))

    # Members of a completing pool share ``phys_page`` (``page_size % kpool == 0``), so one
    # page-table lookup suffices for the token write, the ``kpool`` member gather, and the
    # pool summary write (avoiding ``kpool + 1`` redundant ``block_tables`` gathers per token).
    completes = valid & ((pos + 1) % kpool == 0)
    pool_in_page = in_page // kpool
    pool_base = phys_page * page_size + pool_in_page * kpool
    members = flat_tokens[pool_base[:, None] + jnp.arange(kpool, dtype=jnp.int32)[None]]  # [T, kpool, 2D]
    member_keys = members[..., :dim].astype(key_dtype)
    member_gates = members[..., dim:].astype(key_dtype).astype(jnp.float32)
    probabilities = jax.nn.softmax(member_gates + ape[None], axis=1)
    summary = jnp.sum(probabilities * member_keys.astype(jnp.float32), axis=1).astype(key_dtype)

    pool_dst = phys_page * pools_per_page + pool_in_page
    pool_dst = jnp.where(completes, pool_dst, int(flat_pools.shape[0]))
    flat_pools = pages_c(_scatter_rows_drop_in_place(flat_pools, pool_dst, rows_c(summary.astype(flat_pools.dtype))))
    return flat_tokens, flat_pools


# Steps of at least this many tokens write the paged indexer state a whole page at a time
# (_pool_page_update_by_page) instead of one row at a time (_pool_page_update).
_PAGE_GRANULAR_UPDATE_MIN_TOKENS = 1024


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
    """:func:`_pool_page_update` one page at a time: same pages out, fewer and larger writes.

    A step writes new tokens into at most ``T // page_size + 2 * S`` pages (and never more pages than tokens). Each
    such page is read once, its new ``key | gate`` rows are merged in from ``current``, and it is written back whole;
    the summaries of its pools are computed from the merged page and written for the pools whose last member arrived
    this step. The row update instead scatters every token row, gathers ``kpool`` member rows per token and scatters a
    summary row per token. Both read the same member values, so they write the same pages.

    A page that receives new tokens belongs to one sequence: prefix caching shares full pages only, and those receive
    no new token.

    Args:
        current: ``[T, 2 * dim]`` rows to write, in the token-page dtype, packed by ``query_start_loc``.
        flat_tokens: ``[P * page_size, 2 * dim]`` flat token pages.
        flat_pools: ``[P * page_size // kpool, dim]`` flat pool pages.
        block_tables: ``[S, pages_per_seq]`` page table.
        kv_lens: ``[S]`` context length per sequence including this step.
        query_start_loc: ``[S + 1]`` cumulative query counts (token offsets into ``current``).
        num_seqs: Live sequences; later rows write nothing.
        ape: ``[kpool, dim]`` float32 pool-slot bias of the gates.
        kpool: Tokens per pool.
        page_size: Tokens per page.
        key_dtype: Dtype of the indexer keys (the summary is computed from members cast to it).
        rows_c: Sharding constraint for the written pages and summaries.
        pages_c: Sharding constraint keeping the page buffers in their allocation layout.

    Returns:
        ``(flat_tokens, flat_pools)`` after the writes.
    """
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
    base = kv - q_len  # position of each sequence's first new token
    first = base // page_size
    count = jnp.where(q_len > 0, (kv - 1) // page_size - first + 1, 0)  # pages receiving new tokens
    ends = jnp.cumsum(count, dtype=jnp.int32)
    slots = min(total_tokens, total_tokens // page_size + 2 * max_seqs)
    slot = jnp.arange(slots, dtype=jnp.int32)
    row = jnp.minimum(jnp.searchsorted(ends, slot, side="right", method="compare_all").astype(jnp.int32), max_seqs - 1)
    used = slot < ends[-1]
    logical = first[row] + slot - (ends[row] - count[row])
    page = jnp.clip(block_tables[row, jnp.clip(logical, 0, pages_per_seq - 1)], 0, num_pages - 1)
    dst = jnp.where(used, page, num_pages)
    position = logical[:, None] * page_size + jnp.arange(page_size, dtype=jnp.int32)[None, :]  # [slots, page]
    new = used[:, None] & (position >= base[row][:, None]) & (position < kv[row][:, None])
    token = jnp.clip(q_start[row][:, None] + position - base[row][:, None], 0, total_tokens - 1)

    token_pages = flat_tokens.reshape(num_pages, page_size, packed_dim)
    merged = rows_c(jnp.where(new[..., None], current[token], token_pages[page]))
    token_pages = pages_c(token_pages.at[dst].set(merged, mode="drop"))

    members = merged.reshape(slots, pools_per_page, kpool, packed_dim)
    member_keys = members[..., :dim].astype(key_dtype)
    member_gates = members[..., dim:].astype(key_dtype).astype(jnp.float32)
    probabilities = jax.nn.softmax(member_gates + ape, axis=2)
    summary = jnp.sum(probabilities * member_keys.astype(jnp.float32), axis=2).astype(key_dtype)
    completes = new[:, kpool - 1 :: kpool]  # [slots, pools_per_page]: the pool's last member arrived this step
    pool_pages = flat_pools.reshape(num_pages, pools_per_page, dim)
    pools = rows_c(jnp.where(completes[..., None], summary.astype(flat_pools.dtype), pool_pages[page]))
    pool_pages = pages_c(pool_pages.at[dst].set(pools, mode="drop"))
    return token_pages.reshape(num_pages * page_size, packed_dim), pool_pages.reshape(num_pages * pools_per_page, dim)


def _validate_paged_pool_args(
    indexer: SparseIndexer,
    token_pages: jax.Array | None,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
) -> tuple[int, int, int, jax.Array]:
    """Validate shapes and config for paged k-pool indexer operations."""
    config = indexer.config
    if config.kind != "pool":
        raise ValueError("paged_pool_select requires a kind='pool' indexer.")
    kpool = int(config.kpool_size)
    dim = int(indexer.head_dim)
    num_pages, pools_per_page, pool_dim = pool_pages.shape
    if pool_dim != dim:
        raise ValueError(f"pool_pages last dim must be index_head_dim={dim}, got {pool_dim}.")
    if token_pages is not None:
        tok_pages, page_size, packed_dim = token_pages.shape
        if packed_dim != 2 * dim:
            raise ValueError(f"token_pages last dim must be 2*index_head_dim={2 * dim}, got {packed_dim}.")
        if page_size % kpool:
            raise ValueError(f"page_size ({page_size}) must be a multiple of kpool ({kpool}).")
        if (tok_pages, page_size // kpool, dim) != (num_pages, pools_per_page, pool_dim):
            raise ValueError(f"pool_pages must be {(tok_pages, page_size // kpool, dim)}, got {pool_pages.shape}.")
    qsl = jnp.asarray(query_start_loc, jnp.int32)
    if qsl.ndim == 1 and block_tables.ndim != 2:
        raise ValueError("block_tables must be [num_seqs, pages_per_seq].")
    return kpool, dim, int(num_pages), qsl


def _pool_update_core(
    key: jax.Array,
    gate: jax.Array,
    ape: jax.Array,
    token_pages: jax.Array,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    kpool: int,
    rows_c: tp.Callable[[jax.Array], jax.Array],
    pages_c: tp.Callable[[jax.Array], jax.Array],
    kernel_mesh: object | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Update token and pool pages for one set of 1-D ragged metadata."""
    num_pages, page_size, packed_dim = token_pages.shape
    dim = packed_dim // 2
    pools_per_page = page_size // kpool
    total_tokens = int(key.shape[0])

    seq, pos, valid = paged_token_layout(kv_lens, query_start_loc, num_seqs, total_tokens)
    # Every device writes the whole step into its replica of the pages. Pinned replicated, the layout is computed on
    # every device instead of on the fused top-k's row split below, which then had to regather it (once per step).
    seq, pos, valid = rows_c(seq), rows_c(pos), rows_c(valid)

    # 1) Write the current tokens' ``key | gate`` rows; 2) summarise the pools whose last member arrived this step.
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
        # Small steps, and every page-granular step: each device runs the whole update on its replica of the pages,
        # inside a replicated shard_map the top-k's row split cannot reach. Left to the partitioner, the small row
        # update's pool summaries and write indices are computed on each device's top-k rows and then gathered over
        # the whole mesh in every layer.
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

    return (
        pages_c(flat_tokens.reshape(token_pages.shape)),
        pages_c(flat_pools.reshape(pool_pages.shape)),
        seq,
        pos,
        valid,
    )


def _pool_score_and_select_core(
    query: jax.Array,
    head_weights: jax.Array,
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
    kernel_mesh: object | None,
    heads_c: tp.Callable[[jax.Array], jax.Array] | None = None,
    layout: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Exact pool top-k + tail selection over already-updated ``pool_pages``."""
    total_tokens = int(query.shape[0])
    if layout is None:
        seq, pos, valid = paged_token_layout(kv_lens, query_start_loc, num_seqs, total_tokens)
        seq, pos, valid = rows_c(seq), rows_c(pos), rows_c(valid)
    else:
        seq, pos, valid = layout

    # 3) Exact top-k over each token's complete pools through the page table, one fused
    #    pass on TPU (ejkernel ``paged_pool_topk``), the running-top-k loop elsewhere.
    num_complete = jnp.where(valid, (pos + 1) // kpool, 0)
    # The query goes in its projection dtype: with bf16 queries over bf16 pool pages the TPU kernel scores in one bf16
    # MXU pass with f32 accumulation (the products are exact), the same keys as an f32 HIGHEST matmul of the upcast
    # values, and the row split moves half the bytes. The XLA path upcasts to f32 itself.
    best_ids = _run_pool_topk(
        kernel_mesh,
        query,
        head_weights,
        pool_pages,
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

    # 4) The incomplete tail pool is always attended (select_tail). Both ``best_ids``
    #    (via ``num_complete = where(valid, ..., 0)``) and ``tail`` (via ``has_tail = valid & ...``)
    #    already emit ``int32(-1)`` for every invalid row.
    has_tail = valid & ((pos + 1) % kpool != 0)
    tail = jnp.where(has_tail, (pos + 1) // kpool, jnp.int32(-1))[:, None]
    selected = jnp.concatenate([best_ids.astype(jnp.int32), tail], axis=-1)
    return jax.lax.stop_gradient(selected)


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
    updated_tokens, updated_pools, seq, pos, valid = _pool_update_core(
        key,
        gate,
        ape,
        token_pages,
        pool_pages,
        block_tables,
        kv_lens,
        query_start_loc,
        num_seqs,
        kpool=kpool,
        rows_c=rows_c,
        pages_c=pages_c,
        kernel_mesh=kernel_mesh,
    )
    selected = _pool_score_and_select_core(
        query,
        head_weights,
        updated_pools,
        block_tables,
        kv_lens,
        query_start_loc,
        num_seqs,
        kpool=kpool,
        select_k=select_k,
        sm_scale=sm_scale,
        relu=relu,
        precision=precision,
        chunk=chunk,
        rows_c=rows_c,
        kernel_mesh=kernel_mesh,
        heads_c=heads_c,
        layout=(seq, pos, valid),
    )
    return selected, updated_tokens, updated_pools


def paged_pool_update(
    indexer: SparseIndexer,
    hidden_states: jax.Array,
    token_pages: jax.Array,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    constrain_rows: tp.Callable[[jax.Array], jax.Array] | None = None,
    constrain_pages: tp.Callable[[jax.Array], jax.Array] | None = None,
    kernel_mesh: object | None = None,
    dp_sharding: tuple[tp.Any, tp.Any] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Update paged ``token_pages`` and ``pool_pages`` without running query projections or top-k."""
    kpool, _dim, num_pages, qsl = _validate_paged_pool_args(
        indexer, token_pages, pool_pages, block_tables, query_start_loc
    )
    total_tokens = int(hidden_states.shape[0])
    key = indexer.k_norm(indexer.wk(hidden_states[None]))[0]
    gate = jnp.einsum(
        "bsh,gh->bsg",
        hidden_states[None].astype(jnp.float32),
        indexer.index_kpool_compress_gate.value.astype(jnp.float32),
        precision=indexer.precision,
    )[0]
    ape = indexer.index_kpool_compress_ape.value.astype(jnp.float32)

    if qsl.ndim == 1:
        updated_tokens, updated_pools, _, _, _ = _pool_update_core(
            key,
            gate,
            ape,
            token_pages,
            pool_pages,
            block_tables,
            kv_lens,
            qsl,
            num_seqs,
            kpool=kpool,
            rows_c=constrain_rows or _identity,
            pages_c=constrain_pages or _identity,
            kernel_mesh=kernel_mesh,
        )
        return updated_tokens, updated_pools

    mesh, names, dp = _dp_setup(
        dp_sharding, total_tokens=total_tokens, num_rows=int(jnp.size(kv_lens)), num_pages=num_pages
    )

    def per_rank(k, g, ape_, tok, pool, tables, lens, qsl_, nseq):
        local_kv, local_tables, local_qsl, local_num = _dp_rank_local(
            lens, tables, qsl_, nseq, axis_names=names, dp_size=dp, local_num_pages=int(tok.shape[0])
        )
        updated_tokens, updated_pools, _, _, _ = _pool_update_core(
            k,
            g,
            ape_,
            tok,
            pool,
            local_tables,
            local_kv,
            local_qsl,
            local_num,
            kpool=kpool,
            rows_c=_identity,
            pages_c=_identity,
            kernel_mesh=None,
        )
        return updated_tokens, updated_pools

    row, rep = PartitionSpec(names), PartitionSpec()
    return jax.shard_map(
        per_rank,
        mesh=mesh,
        in_specs=(row, row, rep, row, row, rep, rep, rep, rep),
        out_specs=(row, row),
        check_vma=False,
    )(
        key,
        gate,
        ape,
        token_pages,
        pool_pages,
        jnp.asarray(block_tables, jnp.int32),
        jnp.asarray(kv_lens, jnp.int32),
        qsl,
        jnp.asarray(num_seqs, jnp.int32),
    )


def paged_pool_score_and_select(
    indexer: SparseIndexer,
    hidden_states: jax.Array,
    q_resid: jax.Array | None,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    pool_chunk: int = 1024,
    constrain_rows: tp.Callable[[jax.Array], jax.Array] | None = None,
    kernel_mesh: object | None = None,
    dp_sharding: tuple[tp.Any, tp.Any] | None = None,
    constrain_heads: tp.Callable[[jax.Array], jax.Array] | None = None,
) -> jax.Array:
    """Project indexer queries/weights and select pools from already-updated ``pool_pages``."""
    config = indexer.config
    kpool, dim, num_pages, qsl = _validate_paged_pool_args(indexer, None, pool_pages, block_tables, query_start_loc)
    total_tokens = int(hidden_states.shape[0])

    if config.query_source == "q_lora":
        if q_resid is None:
            raise ValueError("IndexerConfig.query_source='q_lora' requires q_resid.")
        q_input = q_resid
    else:
        q_input = hidden_states
    query = indexer.wq_b(q_input[None]).reshape(total_tokens, indexer.n_heads, dim)
    if config.head_reduction == "uniform":
        head_weights = jnp.ones(query.shape[:2], jnp.float32)
    else:
        head_weights = indexer.weights_proj(hidden_states).astype(jnp.float32) * (indexer.n_heads**-0.5)

    score_core = functools.partial(
        _pool_score_and_select_core,
        kpool=kpool,
        select_k=int(config.index_topk) // kpool,
        sm_scale=float(indexer.softmax_scale),
        relu=config.score_activation == "relu",
        precision=indexer.precision if indexer.precision is not None else jax.lax.Precision.HIGHEST,
        chunk=max(1, int(pool_chunk)),
    )

    if qsl.ndim == 1:
        return score_core(
            query,
            head_weights,
            pool_pages,
            block_tables,
            kv_lens,
            qsl,
            num_seqs,
            rows_c=constrain_rows or _identity,
            kernel_mesh=kernel_mesh,
            heads_c=constrain_heads,
        )

    mesh, names, dp = _dp_setup(
        dp_sharding, total_tokens=total_tokens, num_rows=int(jnp.size(kv_lens)), num_pages=num_pages
    )

    def per_rank(q, w, pool, tables, lens, qsl_, nseq):
        local_kv, local_tables, local_qsl, local_num = _dp_rank_local(
            lens, tables, qsl_, nseq, axis_names=names, dp_size=dp, local_num_pages=int(pool.shape[0])
        )
        return score_core(
            q,
            w,
            pool,
            local_tables,
            local_kv,
            local_qsl,
            local_num,
            rows_c=_identity,
            kernel_mesh=None,
        )

    row, rep = PartitionSpec(names), PartitionSpec()
    return jax.shard_map(
        per_rank,
        mesh=mesh,
        in_specs=(row, row, row, rep, rep, rep, rep),
        out_specs=row,
        check_vma=False,
    )(
        query,
        head_weights,
        pool_pages,
        jnp.asarray(block_tables, jnp.int32),
        jnp.asarray(kv_lens, jnp.int32),
        qsl,
        jnp.asarray(num_seqs, jnp.int32),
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
    """Update the paged indexer state and select pools for every packed token.

    Args:
        indexer: A ``kind="pool"`` :class:`SparseIndexer` (projections, gate, ape).
        hidden_states: ``[T, hidden]`` packed layer inputs.
        q_resid: ``[T, q_input_dim]`` MLA low-rank residual (``query_source="q_lora"``).
        token_pages: ``[P, page_size, 2 * dim]`` per-token ``key | gate`` pages.
        pool_pages: ``[P, page_size // kpool, dim]`` completed-pool summaries.
        block_tables: ``[S, pages_per_seq]`` page table shared with the KV cache.
        kv_lens: ``[S]`` context lengths including the current step.
        query_start_loc: ``[S + 1]`` cumulative query counts, or rank-major ``[dp, S/dp + 1]``
            with rank-local token offsets (data-parallel serving).
        num_seqs: Scalar number of live sequences, or ``[dp]`` per rank (rank-major).
        pool_chunk: Pools scored per loop step (static). Each step is a serial ``top_k`` merge,
            so small chunks are latency-bound at long context: on TPU v5 with GLM-5.3 shapes
            (kpool 4, 512 kept pools) 128 cost 3.3 ms/layer at 28k vs 0.88 ms for 1024, and
            larger chunks slow short contexts (the whole static chunk is always scored).
        constrain_rows: Optional sharding constraint for scattered update rows (see
            ``MLARaggedPagesCacheView.constrain_indexer_rows``). Unused on the rank-major path.
        constrain_pages: Optional sharding constraint keeping page buffers in their
            allocation layout so they stay donated (``constrain_indexer_pages``).
        kernel_mesh: Mesh on which the fused TPU top-k runs replicated
            (``MLARaggedPagesCacheView.indexer_kernel_mesh()``); ``None`` on a
            multi-device mesh keeps the partitioned XLA path.
        dp_sharding: ``(mesh, page_axis_names)`` of the DP-sharded indexer pages
            (``MLARaggedPagesCacheView.indexer_dp_sharding()``); required for rank-major metadata.
        constrain_heads: Optional sharding constraint pinning the query ``[T, H, D]`` and head
            weights ``[T, H]`` head-sharded (``MLARaggedPagesCacheView.constrain_indexer_heads``)
            where the fused top-k splits rows over ``kernel_mesh``, so the activations are
            resharded instead of the projection weights being gathered. Unused on the rank-major path.

    Returns:
        ``(selected [T, index_topk // kpool + 1], token_pages, pool_pages)``: chunk
        (pool) ids, ``-1``-padded, unique per row; the last column is the incomplete
        tail pool. Padding tokens select nothing.

    Raises:
        ValueError: On a non-pool indexer, a page size that pools do not tile, or rank-major
            metadata without a usable ``dp_sharding``.
    """
    config = indexer.config
    kpool, _dim, num_pages, qsl = _validate_paged_pool_args(
        indexer, token_pages, pool_pages, block_tables, query_start_loc
    )
    total_tokens = int(hidden_states.shape[0])

    # Projections run outside any per-rank map so tensor-parallel weights stay auto-partitioned.
    query, key, gate = indexer._project(hidden_states[None], None if q_resid is None else q_resid[None], None, None)
    query, key, gate = query[0], key[0], gate[0]  # [T,H,D], [T,D], [T,D] (f32)
    if config.head_reduction == "uniform":
        head_weights = jnp.ones(query.shape[:2], jnp.float32)
    else:
        head_weights = indexer.weights_proj(hidden_states).astype(jnp.float32) * (indexer.n_heads**-0.5)
    ape = indexer.index_kpool_compress_ape.value.astype(jnp.float32)

    core = functools.partial(
        _pool_select_core,
        kpool=kpool,
        select_k=int(config.index_topk) // kpool,
        sm_scale=float(indexer.softmax_scale),
        relu=config.score_activation == "relu",
        # One resolved precision for both backends: the Pallas interface defaults ``None`` to
        # HIGHEST while the XLA loop would use the ambient default, so near-tied pool scores
        # could rank differently depending on the dispatch path.
        precision=indexer.precision if indexer.precision is not None else jax.lax.Precision.HIGHEST,
        chunk=max(1, int(pool_chunk)),
    )

    if qsl.ndim == 1:
        return core(
            query,
            key,
            gate,
            head_weights,
            ape,
            token_pages,
            pool_pages,
            block_tables,
            kv_lens,
            qsl,
            num_seqs,
            rows_c=constrain_rows or _identity,
            pages_c=constrain_pages or _identity,
            kernel_mesh=kernel_mesh,
            heads_c=constrain_heads,
        )

    mesh, names, dp = _dp_setup(
        dp_sharding, total_tokens=total_tokens, num_rows=int(jnp.size(kv_lens)), num_pages=int(num_pages)
    )

    def per_rank(q, k, g, w, ape_, tok, pool, tables, lens, qsl_, nseq):
        local_kv, local_tables, local_qsl, local_num = _dp_rank_local(
            lens, tables, qsl_, nseq, axis_names=names, dp_size=dp, local_num_pages=int(tok.shape[0])
        )
        return core(
            q,
            k,
            g,
            w,
            ape_,
            tok,
            pool,
            local_tables,
            local_kv,
            local_qsl,
            local_num,
            rows_c=_identity,
            pages_c=_identity,
            kernel_mesh=None,
        )

    row, rep = PartitionSpec(names), PartitionSpec()
    return jax.shard_map(
        per_rank,
        mesh=mesh,
        in_specs=(row, row, row, row, rep, row, row, rep, rep, rep, rep),
        out_specs=(row, row, row),
        check_vma=False,
    )(
        query,
        key,
        gate,
        head_weights,
        ape,
        token_pages,
        pool_pages,
        jnp.asarray(block_tables, jnp.int32),
        jnp.asarray(kv_lens, jnp.int32),
        qsl,
        jnp.asarray(num_seqs, jnp.int32),
    )


# ---------------------------------------------------------------------------------------
# Context-bounded selection over per-slot dense key buffers (DeepSeek-V4.1 shared keys)
# ---------------------------------------------------------------------------------------


def _page_size_for(entries: int, preferred: int = 128) -> int:
    """Largest page size dividing both ``128`` (Pallas tiling) and ``entries``, else ``preferred`` (padded)."""
    size = preferred
    while size > 1:
        if entries % size == 0:
            return size
        size //= 2
    return preferred


def slot_buffer_pages(keys: jax.Array, page_size: int) -> tuple[jax.Array, jax.Array]:
    """View a per-slot key buffer ``[B, T, D]`` as pages plus a trivial page table.

    Slot ``b`` owns pages ``b * n .. b * n + n - 1`` with ``n = ceil(T / page_size)``, so a dense per-slot cache (or a
    training batch) is read through the same paged kernels as page-table caches. ``T`` is zero-padded to a page
    multiple only when it is not one already (decode buffers sized ``max_len // ratio`` normally are).

    Args:
        keys: Per-slot keys ``[B, T, D]``.
        page_size: Entries per page.

    Returns:
        ``(pages [B * n, page_size, D], block_tables [B, n])``.
    """
    batch, entries, dim = keys.shape
    pad = (-entries) % page_size
    if pad:
        keys = jnp.pad(keys, ((0, 0), (0, pad), (0, 0)))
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
    """Exact top-``k`` entries per query over its reachable prefix of a per-slot key buffer.

    ``score[b, s, t] = sum_h head_weights[b, s, h] * act(sm_scale * <query[b, s, h], keys[b, t]>)`` for
    ``t < num_reachable[b, s]``. Runs the registered ``paged_pool_topk`` kernel (fused Pallas on TPU, running-top-k XLA
    loop elsewhere) through :func:`slot_buffer_pages`, so the cost follows the live context, never the allocated
    buffer length.

    Args:
        query: Indexer queries ``[B, S, H, D]``.
        head_weights: Per-head weights ``[B, S, H]`` (all scaling folded in).
        keys: Per-slot keys ``[B, T, D]``; entries at or beyond ``num_reachable`` are never read.
        num_reachable: Reachable entry count per query ``[B, S]``.
        k: Entries kept per query (static).
        sm_scale: Score scale before the activation.
        relu: Per-head ``relu`` before weighting.
        precision: Matmul precision.
        chunk: Entries scored per running-top-k step (XLA path only).
        kernel_mesh: Mesh for the replicated-page Pallas dispatch (see :func:`_run_pool_topk`).

    Returns:
        ``[B, S, min(k, T)]`` int32 entry ids, ascending, ``-1``-padded: the set ``jax.lax.top_k`` keeps over the
        masked scores (ties to the lowest id) with unreachable picks dropped.
    """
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
    """``sum_h w[b, s, h] * act(sm_scale * <q[b, s, h], k[b, c]>)`` as fp32 ``[B, S, C]``.

    Heads accumulate in a ``fori_loop`` on TPU so no ``[B, S, H, C]`` intermediate exists (training rows can number in
    the tens of thousands; the head axis would multiply the chunk memory by ``H``). On GPU, vectorized head chunks
    (capped at 32 MB fp32) avoid ``fori_loop`` ``WhileThunk`` D2H host syncs.
    """
    batch, seq, heads, _ = query.shape
    keys = chunk_keys.astype(jnp.float32)
    chunk_entries = int(keys.shape[1])
    is_gpu = jax.default_backend() in ("gpu", "cuda")
    if is_gpu and precision is None:
        # Match ``paged_pool_select``: prevent GPU fp32 einsum from dropping to 10-bit TF32 on prefill.
        precision = jax.lax.Precision.HIGHEST

    if is_gpu and heads <= 64:
        max_elems = 8_388_608
        per_head_elems = max(1, batch * seq * chunk_entries)
        head_chunk = max(1, min(heads, max_elems // per_head_elems))
        if head_chunk >= heads:
            s = jnp.einsum("bshd,bcd->bshc", query, keys, precision=precision) * sm_scale
            if relu:
                s = jax.nn.relu(s)
            return jnp.sum(s * head_weights[..., None], axis=2)
        acc = jnp.zeros((batch, seq, chunk_entries), jnp.float32)
        for h0 in range(0, heads, head_chunk):
            h1 = min(h0 + head_chunk, heads)
            s = jnp.einsum("bshd,bcd->bshc", query[:, :, h0:h1, :], keys, precision=precision) * sm_scale
            if relu:
                s = jax.nn.relu(s)
            acc = acc + jnp.sum(s * head_weights[:, :, h0:h1, None], axis=2)
        return acc

    def head(h, acc):
        qh = jax.lax.dynamic_index_in_dim(query, h, axis=2, keepdims=False)
        wh = jax.lax.dynamic_index_in_dim(head_weights, h, axis=2, keepdims=False)
        s = jnp.einsum("bsd,bcd->bsc", qh, keys, precision=precision) * sm_scale
        if relu:
            s = jax.nn.relu(s)
        return acc + s * wh[..., None]

    init = jnp.zeros((batch, seq, chunk_entries), jnp.float32)
    return jax.lax.fori_loop(0, heads, head, init)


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
    """Running exact top-``k`` over each query's reachable prefix of its slot's keys (many queries per slot).

    Same contract as :func:`bounded_entry_topk` / :func:`bounded_candidate_entry_topk`, but the keys of a chunk are
    shared by every query of the slot (``[B, C, D]``), so training / prefill rows never gather per-row key copies.
    Only chunks up to the longest reachable prefix in the batch are visited; per chunk the live memory is
    ``[B, S, C]`` fp32.

    Args:
        query: Indexer queries ``[B, S, H, D]``.
        head_weights: Per-head weights ``[B, S, H]``.
        keys: Per-slot keys ``[B, T, D]``.
        num_reachable: Reachable entry count per query ``[B, S]``.
        k: Entries kept per query (static).
        candidate_blocks: Optional candidate block ids ``[B, S, KB]`` (ascending, ``-1``-padded); entries outside
            them are not eligible.
        block_size: Entries per candidate block (static).
        sm_scale: Score scale before the activation.
        relu: Per-head ``relu`` before weighting.
        precision: Matmul precision.
        chunk: Entries per loop step (static; rounded up to a block multiple with candidates).

    Returns:
        ``[B, S, min(k, T)]`` int32 entry ids, ascending, ``-1``-padded.
    """
    batch, seq, _, _ = query.shape
    entries = int(keys.shape[1])
    width = min(int(k), entries)
    if width == 0 or seq == 0:
        return jnp.full((batch, seq, width), -1, jnp.int32)
    c = max(1, min(int(chunk), entries))
    if candidate_blocks is not None:
        c = -(-c // block_size) * block_size
    padded = -(-entries // c) * c
    if padded != entries:
        keys = jnp.pad(keys, ((0, 0), (0, padded - entries), (0, 0)))
    q = query.astype(jnp.float32)
    w = head_weights.astype(jnp.float32)
    lens = jnp.clip(num_reachable.astype(jnp.int32), 0, entries)
    num_chunks = (jnp.max(lens, initial=0) + c - 1) // c
    off = jnp.arange(c, dtype=jnp.int32)
    chunk_k = min(width, c)
    big = jnp.iinfo(jnp.int32).max
    if candidate_blocks is not None:
        cand = candidate_blocks.astype(jnp.int32)
        cand = jnp.where(cand >= 0, cand, big)  # stays ascending
        search = jax.vmap(jax.vmap(jnp.searchsorted))
        blocks_per_chunk = c // block_size

    def body(carry):
        step, best_vals, best_ids = carry
        start = step * c
        chunk_keys = jax.lax.dynamic_slice_in_dim(keys, start, c, axis=1)
        scores = _slot_chunk_scores(q, w, chunk_keys, sm_scale=sm_scale, relu=relu, precision=precision)
        ids = start + off
        ok = ids < lens[..., None]
        if candidate_blocks is not None:
            blk = start // block_size + jnp.arange(blocks_per_chunk, dtype=jnp.int32)
            blk = jnp.broadcast_to(blk, (batch, seq, blocks_per_chunk))
            pos = jnp.clip(search(cand, blk), 0, cand.shape[-1] - 1)
            member = jnp.take_along_axis(cand, pos, axis=-1) == blk
            ok = ok & jnp.repeat(member, block_size, axis=-1)
        scores = jnp.where(ok, scores, -jnp.inf)
        # Two-stage merge: the chunk's own top-k (ids are ``start + pos``, no gather), then a merge with the carried
        # best. The id gather reads a ``[B, S, 2k]`` operand instead of ``[B, S, k + C]`` (measured on TPU at S=64k:
        # that gather was 3.4 s of a 20.6 s training step). Same id set: any chunk entry the full merge keeps is in
        # the chunk's top-k (ties to the lowest position), and carried entries still precede chunk entries.
        chunk_vals, chunk_pos = jax.lax.top_k(scores, chunk_k)
        merged_vals = jnp.concatenate([best_vals, chunk_vals], axis=-1)
        merged_ids = jnp.concatenate([best_ids, start + chunk_pos.astype(jnp.int32)], axis=-1)
        top_vals, top_pos = jax.lax.top_k(merged_vals, width)
        return step + 1, top_vals, jnp.take_along_axis(merged_ids, top_pos, axis=-1)

    init = (
        jnp.int32(0),
        jnp.full((batch, seq, width), -jnp.inf, jnp.float32),
        jnp.full((batch, seq, width), -1, jnp.int32),
    )
    if entries <= c:
        _, best_vals, best_ids = body(init)
    else:
        _, best_vals, best_ids = jax.lax.while_loop(lambda cr: cr[0] < num_chunks, body, init)
    ids = jnp.sort(jnp.where(best_vals > -jnp.inf, best_ids, big), axis=-1)
    return jax.lax.stop_gradient(jnp.where(ids == big, -1, ids).astype(jnp.int32))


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
    """Context-bounded top-``k`` entry selection over per-slot key buffers (one entry point for every phase).

    Candidate users (any row count) and plain single-query rows go through the registered ``paged_pool_topk`` kernel
    (:func:`bounded_candidate_entry_topk` / :func:`bounded_entry_topk`); plain multi-query rows (training, prefill)
    use :func:`running_entry_topk`, which shares each chunk of slot keys across the slot's queries. None reads entries
    beyond each query's reach nor materializes a ``[B, S, T]`` score tensor.

    Args:
        query: Indexer queries ``[B, S, H, D]``.
        head_weights: Per-head weights ``[B, S, H]``.
        keys: Per-slot keys ``[B, T, D]``.
        num_reachable: Reachable entry count per query ``[B, S]``.
        k: Entries kept per query (static).
        candidate_blocks: Optional candidate block ids ``[B, S, KB]`` from :func:`bounded_block_max_topk`.
        block_size: Entries per candidate block.
        sm_scale: Score scale before the activation.
        relu: Per-head ``relu`` before weighting.
        precision: Matmul precision.
        kernel_mesh: Mesh for the replicated-page Pallas dispatch.

    Returns:
        ``[B, S, min(k, T)]`` int32 entry ids, ascending, ``-1``-padded.
    """
    kwargs = dict(sm_scale=sm_scale, relu=relu, precision=precision)
    if candidate_blocks is not None:
        # Candidate users read only their candidate pages through the paged kernel, for any number of rows: the cost is
        # ``O(S * KB * block_size)`` instead of scoring every reachable entry and masking (measured on one TPU v5 at
        # S=16k: 153 ms vs 1.83 s, identical ids).
        return bounded_candidate_entry_topk(
            query,
            head_weights,
            keys,
            candidate_blocks,
            num_reachable,
            k,
            block_size,
            kernel_mesh=kernel_mesh,
            **kwargs,
        )
    if query.shape[1] == 1:
        return bounded_entry_topk(query, head_weights, keys, num_reachable, k, kernel_mesh=kernel_mesh, **kwargs)
    # Plain many-query rows: the shared-key running top-k beats the per-row paged kernel here (the slot's key chunk is
    # scored once for all its queries).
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
    """Level one of a two-level top-k: each query's ``topk_blocks`` best blocks of ``block_size`` entries.

    A block scores the max of its reachable entries (same score as :func:`bounded_entry_topk`); the block holding
    the query's newest reachable entry is always kept and blocks without a reachable entry are never picked. Equal to
    ranking every block with ``jax.lax.top_k`` (ties to the lowest block id), but a running top-k over chunks of
    ``chunk_blocks`` blocks only visits blocks up to the longest reachable prefix in the batch.

    Args:
        query: Indexer queries ``[B, S, H, D]``.
        head_weights: Per-head weights ``[B, S, H]``.
        keys: Per-slot keys ``[B, T, D]``.
        num_reachable: Reachable entry count per query ``[B, S]``.
        topk_blocks: Blocks kept per query (static).
        block_size: Entries per block (static).
        sm_scale: Score scale before the activation.
        relu: Per-head ``relu`` before weighting.
        precision: Matmul precision.
        chunk_blocks: Blocks scored per loop step (static).

    Returns:
        ``[B, S, min(topk_blocks, ceil(T / block_size))]`` int32 block ids, ascending, ``-1``-padded.
    """
    batch, seq, _, _ = query.shape
    entries = int(keys.shape[1])
    num_blocks = -(-entries // block_size)
    kb = min(int(topk_blocks), num_blocks)
    if kb == 0 or seq == 0:
        return jnp.full((batch, seq, kb), -1, jnp.int32)
    if num_blocks <= kb:
        # Every reachable block fits inside the top-k block budget: no block can be
        # excluded, so scoring and top-k are vacuous (exact for all finite inputs).
        lens = jnp.clip(num_reachable.astype(jnp.int32), 0, entries)
        n_reach_blocks = (lens + block_size - 1) // block_size
        block_ids = jnp.arange(num_blocks, dtype=jnp.int32)
        ids = jnp.where(block_ids < n_reach_blocks[..., None], block_ids, -1)
        return jax.lax.stop_gradient(ids.astype(jnp.int32))
    is_gpu = jax.default_backend() in ("gpu", "cuda")
    cb = max(1, min(int(chunk_blocks), num_blocks))
    if is_gpu and seq <= 64 and num_blocks <= 1024 and batch * seq * num_blocks * block_size <= 8_388_608:
        # Decode & bounded prefill blocks on GPU (<= 32 MB fp32 scores): score all blocks in one
        # branchless pass to avoid device-predicated jax.lax.while_loop D2H cuStreamSynchronize stalls.
        cb = num_blocks
    span = cb * block_size
    padded = -(-entries // span) * span
    if padded != entries:
        keys = jnp.pad(keys, ((0, 0), (0, padded - entries), (0, 0)))
    q = query.astype(jnp.float32)
    w = head_weights.astype(jnp.float32)
    lens = jnp.clip(num_reachable.astype(jnp.int32), 0, entries)
    last = jnp.where(lens > 0, (lens - 1) // block_size, -1)
    num_chunks = (jnp.max(lens, initial=0) + span - 1) // span
    entry_off = jnp.arange(span, dtype=jnp.int32)
    block_off = jnp.arange(cb, dtype=jnp.int32)

    def body(carry):
        step, best_vals, best_ids = carry
        start = step * span
        chunk_keys = jax.lax.dynamic_slice_in_dim(keys, start, span, axis=1)
        scores = _slot_chunk_scores(q, w, chunk_keys, sm_scale=sm_scale, relu=relu, precision=precision)
        scores = jnp.where(start + entry_off < lens[..., None], scores, -jnp.inf)
        ids = step * cb + block_off
        blocks = scores.reshape(batch, seq, cb, block_size).max(axis=-1)
        blocks = jnp.where(ids == last[..., None], jnp.inf, blocks)
        # Two-stage merge (see :func:`running_entry_topk`): chunk top-k first, so the id gather stays ``[B, S, 2 kb]``.
        chunk_vals, chunk_pos = jax.lax.top_k(blocks, min(kb, cb))
        merged_vals = jnp.concatenate([best_vals, chunk_vals], axis=-1)
        merged_ids = jnp.concatenate([best_ids, step * cb + chunk_pos.astype(jnp.int32)], axis=-1)
        top_vals, top_pos = jax.lax.top_k(merged_vals, kb)
        return step + 1, top_vals, jnp.take_along_axis(merged_ids, top_pos, axis=-1)

    init = (
        jnp.int32(0),
        jnp.full((batch, seq, kb), -jnp.inf, jnp.float32),
        jnp.full((batch, seq, kb), -1, jnp.int32),
    )
    total_chunks = -(-num_blocks // cb)
    if num_blocks <= cb:
        _, best_vals, best_ids = body(init)
    elif is_gpu and seq <= 64 and total_chunks <= 16 and batch * seq * span <= 8_388_608:
        carry = init
        for _ in range(total_chunks):
            carry = body(carry)
        _, best_vals, best_ids = carry
    else:
        _, best_vals, best_ids = jax.lax.while_loop(lambda c: c[0] < num_chunks, body, init)
    big = jnp.iinfo(jnp.int32).max
    ids = jnp.sort(jnp.where(best_vals > -jnp.inf, best_ids, big), axis=-1)
    return jax.lax.stop_gradient(jnp.where(ids == big, -1, ids).astype(jnp.int32))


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
    """Exact top-``k`` entries per query, scored only inside its published candidate blocks.

    Each query's candidate block ids (ascending, ``-1``-padded, newest reachable block included, as returned by
    :func:`bounded_block_max_topk` for the same reach) become its page table over ``block_size``-entry pages, so the
    registered ``paged_pool_topk`` kernel reads only candidate entries; the reachable ones form a prefix of that
    logical layout because only the last candidate block can be partial.

    Args:
        query: Indexer queries ``[B, S, H, D]``.
        head_weights: Per-head weights ``[B, S, H]``.
        keys: Per-slot keys ``[B, T, D]``.
        candidate_blocks: Candidate block ids ``[B, S, KB]``.
        num_reachable: Reachable entry count per query ``[B, S]``.
        k: Entries kept per query (static).
        block_size: Entries per candidate block (static).
        sm_scale: Score scale before the activation.
        relu: Per-head ``relu`` before weighting.
        precision: Matmul precision.
        chunk: Entries scored per running-top-k step (XLA path only).
        kernel_mesh: Mesh for the replicated-page Pallas dispatch.

    Returns:
        ``[B, S, min(k, T)]`` int32 entry ids, ascending, ``-1``-padded.
    """
    batch, seq, heads, dim = query.shape
    entries = int(keys.shape[1])
    width = min(int(k), entries)
    kb = int(candidate_blocks.shape[-1])
    k_eff = min(width, kb * block_size)
    if k_eff == 0 or seq == 0:
        return jnp.full((batch, seq, width), -1, jnp.int32)
    num_blocks = -(-entries // block_size)
    pad = num_blocks * block_size - entries
    if pad:
        keys = jnp.pad(keys, ((0, 0), (0, pad), (0, 0)))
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


# ---------------------------------------------------------------------------------------
# Per-token selector (glm_moe_dsa)
# ---------------------------------------------------------------------------------------


def _resolve_token_rope(
    indexer: TokenIndexer,
    frequencies: jax.Array | None,
    dim: int,
) -> tuple[int, tp.Callable | None, jax.Array]:
    """Resolve ``(rope_dim, rope_fn, freq)`` for paged token indexer RoPE."""
    rope_dim, rope_fn = 0, None
    freq = jnp.zeros((1, 2), jnp.float32)
    if frequencies is not None:
        freq = frequencies.value if hasattr(frequencies, "value") else frequencies
        freq = jnp.asarray(freq)
        rope_dim = min(int(indexer.indexer_config.rope_dim), dim, (int(freq.shape[-1]) // 2) * 2)
        rope_dim -= rope_dim % 2
        rope_fn = _token_rope_interleaved if indexer.indexer_rope_interleave else _token_rope_split
    return int(rope_dim), rope_fn, freq


def _token_update_core(
    key: jax.Array,
    freq: jax.Array,
    token_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    rope_dim: int,
    rope_fn: tp.Callable | None,
    rows_c: tp.Callable[[jax.Array], jax.Array],
    pages_c: tp.Callable[[jax.Array], jax.Array],
    return_rope_tables: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, tuple[jax.Array, jax.Array] | None]
):
    """Rotate and scatter current token keys into ``token_pages``."""
    num_pages, page_size, dim = token_pages.shape
    pages_per_seq = int(block_tables.shape[1])
    total_tokens = int(key.shape[0])

    seq, pos, valid = paged_token_layout(kv_lens, query_start_loc, num_seqs, total_tokens)

    rope_tables: tuple[jax.Array, jax.Array] | None = None
    if rope_dim > 0:
        # RoPE at the position the token is written to (derived from the page layout).
        rope_pos = jnp.clip(pos, 0, int(freq.shape[0]) - 1)
        cos, sin = jnp.split(freq[rope_pos], 2, axis=-1)  # [T, half]
        cos, sin = cos[None, :, : rope_dim // 2], sin[None, :, : rope_dim // 2]
        rope_tables = (cos, sin)
        k_pe = rope_fn(key[None, :, None, :rope_dim], cos, sin)[0, :, 0]
        key = jnp.concatenate([k_pe, key[..., rope_dim:]], axis=-1)

    def physical_row(token_pos: jax.Array, seq_ids: jax.Array) -> jax.Array:
        logical = jnp.clip(token_pos // page_size, 0, pages_per_seq - 1)
        return block_tables[seq_ids, logical] * page_size + token_pos % page_size

    flat = pages_c(token_pages.reshape(num_pages * page_size, dim))
    dst = jnp.where(valid, physical_row(jnp.maximum(pos, 0), seq), num_pages * page_size)
    flat = pages_c(_scatter_rows_drop_in_place(flat, dst, rows_c(key.astype(token_pages.dtype))))
    updated_pages = pages_c(flat.reshape(token_pages.shape))
    if return_rope_tables:
        return updated_pages, seq, pos, valid, rope_tables
    return updated_pages, seq, pos, valid


def _token_score_and_select_core(
    query: jax.Array,
    head_weights: jax.Array,
    freq: jax.Array,
    token_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    rope_dim: int,
    rope_fn: tp.Callable | None,
    softmax_scale: float,
    select_k: int,
    chunk: int,
    precision: tp.Any,
    kernel_mesh: object | None = None,
    layout: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    rope_tables: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Rotate indexer queries and run top-k selection over already-updated ``token_pages``."""
    num_pages, page_size, dim = token_pages.shape
    pages_per_seq = int(block_tables.shape[1])
    total_tokens = int(query.shape[0])

    if layout is None:
        seq, pos, valid = paged_token_layout(kv_lens, query_start_loc, num_seqs, total_tokens)
    else:
        seq, pos, valid = layout

    if rope_dim > 0:
        if rope_tables is None:
            rope_pos = jnp.clip(pos, 0, int(freq.shape[0]) - 1)
            cos, sin = jnp.split(freq[rope_pos], 2, axis=-1)
            cos, sin = cos[None, :, : rope_dim // 2], sin[None, :, : rope_dim // 2]
        else:
            cos, sin = rope_tables
        q_pe = rope_fn(query[None, ..., :rope_dim], cos, sin)[0]
        query = jnp.concatenate([q_pe, query[..., rope_dim:]], axis=-1)

    visible = jnp.where(valid, pos + 1, 0)
    max_tokens_per_seq = pages_per_seq * page_size
    if jax.default_backend() == "gpu" and total_tokens * max_tokens_per_seq <= 64_000_000:
        # Preserve full FP32 query precision (matching the XLA baseline einsum in FP32):
        # TileLang paged_pool_topk uses 24-bit Ozaki BF16 residual splitting for FP32 queries
        # over BF16/FP16 key pages, avoiding bf16 truncation top-k ranking flips.
        # ``visible`` is 0 for every invalid row, and all ``paged_pool_topk`` backends guarantee
        # ``int32(-1)`` padding when ``num_pools == 0``, avoiding a redundant post-FFI mask kernel.
        selected = _run_pool_topk(
            kernel_mesh,
            query.astype(jnp.float32),
            head_weights.astype(jnp.float32),
            token_pages,
            block_tables,
            seq,
            visible,
            k=select_k,
            sm_scale=softmax_scale,
            relu=True,
            precision=precision,
            pool_chunk=chunk,
        )
        return jax.lax.stop_gradient(selected.astype(jnp.int32))

    def physical_row(token_pos: jax.Array, seq_ids: jax.Array) -> jax.Array:
        logical = jnp.clip(token_pos // page_size, 0, pages_per_seq - 1)
        return block_tables[seq_ids, logical] * page_size + token_pos % page_size

    flat = token_pages.reshape(num_pages * page_size, dim)
    num_chunks = (jnp.max(visible) + chunk - 1) // chunk
    offsets = jnp.arange(chunk, dtype=jnp.int32)

    def body(carry):
        step, best_vals, best_ids = carry
        ids = step * chunk + offsets  # [C]
        ok = ids[None, :] < visible[:, None]  # [T, C]
        rows = physical_row(jnp.where(ok, ids[None, :], 0), seq[:, None])
        keys = flat[rows].astype(jnp.float32)  # [T, C, D]
        scores = jnp.einsum("thd,tcd->thc", query, keys, precision=precision) * softmax_scale
        scores = jax.nn.relu(scores)
        scores = jnp.einsum("thc,th->tc", scores, head_weights, precision=precision)
        scores = jnp.where(ok, scores, -jnp.inf)
        merged_vals = jnp.concatenate([best_vals, scores], axis=-1)
        merged_ids = jnp.concatenate([best_ids, jnp.broadcast_to(ids[None], scores.shape)], axis=-1)
        top_vals, top_pos = jax.lax.top_k(merged_vals, select_k)
        return step + 1, top_vals, jnp.take_along_axis(merged_ids, top_pos, axis=-1)

    init = (
        jnp.int32(0),
        jnp.full((total_tokens, select_k), -jnp.inf, jnp.float32),
        jnp.full((total_tokens, select_k), -1, jnp.int32),
    )
    _, best_vals, best_ids = jax.lax.while_loop(lambda c: c[0] < num_chunks, body, init)
    selected = jnp.where((best_vals > -jnp.inf) & valid[:, None], best_ids, -1).astype(jnp.int32)
    return jax.lax.stop_gradient(selected)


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
    rope_fn: tp.Callable | None,
    softmax_scale: float,
    select_k: int,
    chunk: int,
    precision: tp.Any,
    rows_c: tp.Callable[[jax.Array], jax.Array],
    pages_c: tp.Callable[[jax.Array], jax.Array],
    kernel_mesh: object | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Key-page update + running top-k for one set of 1-D ragged metadata."""
    updated_pages, seq, pos, valid, rope_tables = _token_update_core(
        key,
        freq,
        token_pages,
        block_tables,
        kv_lens,
        query_start_loc,
        num_seqs,
        rope_dim=rope_dim,
        rope_fn=rope_fn,
        rows_c=rows_c,
        pages_c=pages_c,
        return_rope_tables=True,
    )
    selected = _token_score_and_select_core(
        query,
        head_weights,
        freq,
        updated_pages,
        block_tables,
        kv_lens,
        query_start_loc,
        num_seqs,
        rope_dim=rope_dim,
        rope_fn=rope_fn,
        softmax_scale=softmax_scale,
        select_k=select_k,
        chunk=chunk,
        precision=precision,
        kernel_mesh=kernel_mesh,
        layout=(seq, pos, valid),
        rope_tables=rope_tables,
    )
    return selected, updated_pages


def paged_token_update(
    indexer: TokenIndexer,
    hidden_states: jax.Array,
    frequencies: jax.Array | None,
    token_pages: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    constrain_rows: tp.Callable[[jax.Array], jax.Array] | None = None,
    constrain_pages: tp.Callable[[jax.Array], jax.Array] | None = None,
    dp_sharding: tuple[tp.Any, tp.Any] | None = None,
) -> jax.Array:
    """Update post-RoPE paged token keys without running query projections or top-k."""
    dim = int(indexer.index_head_dim)
    num_pages, _page_size, key_dim = token_pages.shape
    if key_dim != dim:
        raise ValueError(f"token_pages last dim must be index_head_dim={dim}, got {key_dim}.")
    qsl = jnp.asarray(query_start_loc, jnp.int32)
    if qsl.ndim == 1 and block_tables.ndim != 2:
        raise ValueError("block_tables must be [num_seqs, pages_per_seq].")
    total_tokens = int(hidden_states.shape[0])

    key = indexer.k_norm(indexer.wk(hidden_states)).astype(jnp.float32)
    rope_dim, rope_fn, freq = _resolve_token_rope(indexer, frequencies, dim)

    if qsl.ndim == 1:
        updated_pages, _, _, _ = _token_update_core(
            key,
            freq,
            token_pages,
            block_tables,
            kv_lens,
            qsl,
            num_seqs,
            rope_dim=rope_dim,
            rope_fn=rope_fn,
            rows_c=constrain_rows or _identity,
            pages_c=constrain_pages or _identity,
        )
        return updated_pages

    mesh, names, dp = _dp_setup(
        dp_sharding, total_tokens=total_tokens, num_rows=int(jnp.size(kv_lens)), num_pages=int(num_pages)
    )

    def per_rank(k, freq_, tok, tables, lens, qsl_, nseq):
        local_kv, local_tables, local_qsl, local_num = _dp_rank_local(
            lens, tables, qsl_, nseq, axis_names=names, dp_size=dp, local_num_pages=int(tok.shape[0])
        )
        updated_pages, _, _, _ = _token_update_core(
            k,
            freq_,
            tok,
            local_tables,
            local_kv,
            local_qsl,
            local_num,
            rope_dim=rope_dim,
            rope_fn=rope_fn,
            rows_c=_identity,
            pages_c=_identity,
        )
        return updated_pages

    row, rep = PartitionSpec(names), PartitionSpec()
    return jax.shard_map(
        per_rank,
        mesh=mesh,
        in_specs=(row, rep, row, rep, rep, rep, rep),
        out_specs=row,
        check_vma=False,
    )(
        key,
        freq,
        token_pages,
        jnp.asarray(block_tables, jnp.int32),
        jnp.asarray(kv_lens, jnp.int32),
        qsl,
        jnp.asarray(num_seqs, jnp.int32),
    )


def paged_token_score_and_select(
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
    kernel_mesh: object | None = None,
    dp_sharding: tuple[tp.Any, tp.Any] | None = None,
) -> jax.Array:
    """Project indexer queries/weights and select tokens from already-updated ``token_pages``."""
    heads, dim = int(indexer.index_n_heads), int(indexer.index_head_dim)
    num_pages, _page_size, key_dim = token_pages.shape
    if key_dim != dim:
        raise ValueError(f"token_pages last dim must be index_head_dim={dim}, got {key_dim}.")
    qsl = jnp.asarray(query_start_loc, jnp.int32)
    if qsl.ndim == 1 and block_tables.ndim != 2:
        raise ValueError("block_tables must be [num_seqs, pages_per_seq].")
    total_tokens = int(hidden_states.shape[0])

    q_input = q_resid if q_resid is not None else hidden_states
    query = indexer.wq_b(q_input).reshape(total_tokens, heads, dim).astype(jnp.float32)
    head_weights = indexer.kernels_proj(hidden_states).astype(jnp.float32) * (heads**-0.5)
    rope_dim, rope_fn, freq = _resolve_token_rope(indexer, frequencies, dim)

    score_core = functools.partial(
        _token_score_and_select_core,
        rope_dim=rope_dim,
        rope_fn=rope_fn,
        softmax_scale=float(indexer.softmax_scale),
        select_k=int(indexer.index_topk),
        chunk=max(1, int(key_chunk)),
        precision=indexer.precision,
    )

    if qsl.ndim == 1:
        return score_core(
            query,
            head_weights,
            freq,
            token_pages,
            block_tables,
            kv_lens,
            qsl,
            num_seqs,
            kernel_mesh=kernel_mesh,
        )

    mesh, names, dp = _dp_setup(
        dp_sharding, total_tokens=total_tokens, num_rows=int(jnp.size(kv_lens)), num_pages=int(num_pages)
    )

    def per_rank(q, w, freq_, tok, tables, lens, qsl_, nseq):
        local_kv, local_tables, local_qsl, local_num = _dp_rank_local(
            lens, tables, qsl_, nseq, axis_names=names, dp_size=dp, local_num_pages=int(tok.shape[0])
        )
        return score_core(
            q,
            w,
            freq_,
            tok,
            local_tables,
            local_kv,
            local_qsl,
            local_num,
        )

    row, rep = PartitionSpec(names), PartitionSpec()
    return jax.shard_map(
        per_rank,
        mesh=mesh,
        in_specs=(row, row, rep, row, rep, rep, rep, rep),
        out_specs=row,
        check_vma=False,
    )(
        query,
        head_weights,
        freq,
        token_pages,
        jnp.asarray(block_tables, jnp.int32),
        jnp.asarray(kv_lens, jnp.int32),
        qsl,
        jnp.asarray(num_seqs, jnp.int32),
    )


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
    kernel_mesh: object | None = None,
    dp_sharding: tuple[tp.Any, tp.Any] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Update the paged key state of a per-token :class:`TokenIndexer` and select tokens.

    Mirrors ``GlmMoeDsaIndexerOp.forward_native``: keys are ``k_norm(wk(h))`` with RoPE on
    the leading ``rope_dim`` channels (stored post-RoPE), scores are
    ``sum_h w[h] * relu((q[h] . k) * scale)`` with ``w = kernels_proj(h) / sqrt(heads)``, and each
    query keeps the ``index_topk`` best causally visible keys. The running top-k keeps the
    current best (lower token ids) ahead of each new chunk, so ties resolve lowest-id-first
    like ``jax.lax.top_k`` over the full key axis. Only keys up to each request's own
    position are read, never a ``max_model_len`` window.

    Args:
        indexer: The layer's :class:`TokenIndexer`.
        hidden_states: ``[T, hidden]`` packed layer inputs.
        q_resid: ``[T, q_input_dim]`` MLA low-rank residual, or ``None``.
        frequencies: RoPE table ``[max_pos, 2 * half]`` or ``None`` (no RoPE).
        token_pages: ``[P, page_size, index_head_dim]`` post-RoPE key pages.
        block_tables: ``[S, pages_per_seq]`` page table shared with the KV cache.
        kv_lens: ``[S]`` context lengths including the current step.
        query_start_loc: ``[S + 1]`` cumulative query counts, or rank-major ``[dp, S/dp + 1]``.
        num_seqs: Scalar number of live sequences, or ``[dp]`` per rank (rank-major).
        key_chunk: Keys scored per loop step (static).
        constrain_rows: Optional sharding constraint for scattered update rows.
        constrain_pages: Optional sharding constraint keeping the page buffer in its
            allocation layout so it stays donated.
        dp_sharding: ``(mesh, page_axis_names)`` of the DP-sharded pages; required for
            rank-major metadata.

    Returns:
        ``(selected [T, index_topk] token ids (-1 padded, unique per row), token_pages)``.

    Raises:
        ValueError: On a page layout that does not match the indexer, or rank-major metadata
            without a usable ``dp_sharding``.
    """
    heads, dim = int(indexer.index_n_heads), int(indexer.index_head_dim)
    num_pages, _page_size, key_dim = token_pages.shape
    if key_dim != dim:
        raise ValueError(f"token_pages last dim must be index_head_dim={dim}, got {key_dim}.")
    qsl = jnp.asarray(query_start_loc, jnp.int32)
    if qsl.ndim == 1 and block_tables.ndim != 2:
        raise ValueError("block_tables must be [num_seqs, pages_per_seq].")
    total_tokens = int(hidden_states.shape[0])

    q_input = q_resid if q_resid is not None else hidden_states
    query = indexer.wq_b(q_input).reshape(total_tokens, heads, dim).astype(jnp.float32)
    key = indexer.k_norm(indexer.wk(hidden_states)).astype(jnp.float32)
    head_weights = indexer.kernels_proj(hidden_states).astype(jnp.float32) * (heads**-0.5)
    rope_dim, rope_fn, freq = _resolve_token_rope(indexer, frequencies, dim)

    core = functools.partial(
        _token_select_core,
        rope_dim=int(rope_dim),
        rope_fn=rope_fn,
        softmax_scale=float(indexer.softmax_scale),
        select_k=int(indexer.index_topk),
        chunk=max(1, int(key_chunk)),
        precision=indexer.precision,
    )

    if qsl.ndim == 1:
        return core(
            query,
            key,
            head_weights,
            freq,
            token_pages,
            block_tables,
            kv_lens,
            qsl,
            num_seqs,
            rows_c=constrain_rows or _identity,
            pages_c=constrain_pages or _identity,
            kernel_mesh=kernel_mesh,
        )

    mesh, names, dp = _dp_setup(
        dp_sharding, total_tokens=total_tokens, num_rows=int(jnp.size(kv_lens)), num_pages=int(num_pages)
    )

    def per_rank(q, k, w, freq_, tok, tables, lens, qsl_, nseq):
        local_kv, local_tables, local_qsl, local_num = _dp_rank_local(
            lens, tables, qsl_, nseq, axis_names=names, dp_size=dp, local_num_pages=int(tok.shape[0])
        )
        return core(
            q,
            k,
            w,
            freq_,
            tok,
            local_tables,
            local_kv,
            local_qsl,
            local_num,
            rows_c=_identity,
            pages_c=_identity,
        )

    row, rep = PartitionSpec(names), PartitionSpec()
    return jax.shard_map(
        per_rank,
        mesh=mesh,
        in_specs=(row, row, row, rep, row, rep, rep, rep, rep),
        out_specs=(row, row),
        check_vma=False,
    )(
        query,
        key,
        head_weights,
        freq,
        token_pages,
        jnp.asarray(block_tables, jnp.int32),
        jnp.asarray(kv_lens, jnp.int32),
        qsl,
        jnp.asarray(num_seqs, jnp.int32),
    )


__all__ = (
    "paged_pool_score_and_select",
    "paged_pool_select",
    "paged_pool_update",
    "paged_token_layout",
    "paged_token_score_and_select",
    "paged_token_select",
    "paged_token_update",
)
