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

"""Multi-Latent Attention (MLA) operations over ragged paged KV caches."""

from functools import partial

import jax
import numpy as np
from eformer.loggings import get_logger
from ejkernel.modules import (
    multi_latent_ragged_page_attention,  # pyright: ignore[reportMissingTypeStubs]
    multi_latent_ragged_page_attention_v2,  # pyright: ignore[reportMissingTypeStubs]
    sparse_multi_latent_ragged_page_attention,  # pyright: ignore[reportMissingTypeStubs]
)
from ejkernel.modules.operations.configs import (
    MultiLatentRaggedPageAttentionConfig,
    MultiLatentRaggedPageAttentionV2Config,
)
from jax import numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float
from spectrax import common_types as ct

from easydel.axis import ATTN_DP
from easydel.caching import MLARaggedPagesCacheView, RaggedPagesMetadata
from easydel.infra.sharding import axis_index, mesh_axis_size, normalize_axis_names
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._paged_common import (
    ENABLE_DP_LOCAL_PAGE_PATH as ENABLE_DP_LOCAL_PAGE_PATH,
)
from ._paged_common import (
    RAGGED_V3_METADATA,
    cfg_value,
    dp_page_axis,
    prepare_ragged_paged_plan,
    reduce_dp_local_tokens,
    request_distribution_bounds,
    resolve_distribution,
    slice_dp_local_ragged_batch,
)

# Backward-compatible aliases for callers importing former adapter helpers.
_dp_page_axis = dp_page_axis
_request_distribution_bounds = request_distribution_bounds
_resolve_distribution = resolve_distribution

logger = get_logger(__name__)

# Shortest per-shard token window run as compact per-window calls / automatic ep-split threshold.
_EP_SPLIT_COMPACT_MIN_WINDOW = 64
_EP_SPLIT_MIN_WINDOW = 4


def _mla_kernel_call(
    dense_fn,
    ignore: dict,
    total_tokens: int,
    common_call_kwargs: dict,
    *,
    sparse_cfg=None,
):
    """Return ``(selected, kernel)`` for dense or DSA sparse MLA calls."""
    selected = ignore.get("sparse_selected")
    if selected is None:
        return None, lambda *args, selected=None: dense_fn(*args, **common_call_kwargs)

    from ejkernel.modules.operations.configs import SparseMultiLatentRaggedPageAttentionConfig

    selected = jnp.asarray(selected, jnp.int32)
    selected = selected.reshape(total_tokens, selected.shape[-1])
    chunk_size = int(ignore.get("sparse_chunk_size") or 1)
    sparse_kwargs = {k: v for k, v in common_call_kwargs.items() if k != "cfg"}
    dense_cfg = common_call_kwargs.get("cfg")
    force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
    if jax.default_backend() == "tpu":
        sparse_kwargs["cfg"] = SparseMultiLatentRaggedPageAttentionConfig(
            num_queries_per_block=16,
            vmem_limit_bytes=getattr(dense_cfg, "vmem_limit_bytes", None),
            platform="xla" if force_xla else "auto",
        )
    elif force_xla:
        sparse_kwargs["cfg"] = SparseMultiLatentRaggedPageAttentionConfig(
            num_queries_per_block=None,
            vmem_limit_bytes=getattr(dense_cfg, "vmem_limit_bytes", None),
            platform="xla",
            backend="any",
        )
    elif isinstance(sparse_cfg, SparseMultiLatentRaggedPageAttentionConfig):
        sparse_kwargs["cfg"] = sparse_cfg
    elif isinstance(sparse_cfg, dict):
        sparse_kwargs["cfg"] = SparseMultiLatentRaggedPageAttentionConfig(**sparse_cfg)
    else:
        sparse_kwargs["cfg"] = None
        dense_plat = cfg_value(dense_cfg, "platform")
        if dense_plat is not None and str(dense_plat).lower() not in ("auto", "jax", ""):
            sparse_kwargs["platform"] = str(dense_plat).lower()
    return selected, lambda *args, selected: sparse_multi_latent_ragged_page_attention(
        *args, selected, chunk_size=chunk_size, **sparse_kwargs
    )


def resolve_dsa_serving_ep_split(
    setting: bool | None,
    *,
    mesh,
    partition_axis,
    sparse: bool,
    dp_local: bool,
    page_axis,
    query_specs: tuple[Ps, ...],
    num_tokens: int | None = None,
) -> tuple[str, ...]:
    """Resolve ``dsa_serving_ep_split`` mesh axes for one sparse MLA ragged-pages call."""
    if (setting is not None and not setting) or not sparse:
        return ()
    names = normalize_axis_names(getattr(partition_axis, "expert_parallel_axis", None))
    names = tuple(name for name in names if mesh_axis_size(mesh, name) > 1)
    if not names:
        return ()
    if (
        setting is None
        and num_tokens is not None
        and -(-int(num_tokens) // mesh_axis_size(mesh, names)) < _EP_SPLIT_MIN_WINDOW
    ):
        return ()
    reasons = []
    if dp_local:
        reasons.append("the data-parallel local page path runs this call")
    elif page_axis != ct.EMPTY:
        reasons.append("the KV pages are sharded over the data-parallel axis")
    used = {axis for spec in query_specs for entry in spec for axis in normalize_axis_names(entry)}
    overlap = sorted(used.intersection(names))
    if overlap:
        reasons.append(f"the query sharding already uses {overlap}")
    if reasons:
        if setting:
            logger.warning_once(
                "dsa_serving_ep_split is inactive for this sparse MLA call because %s; every expert-parallel shard "
                "attends for all query tokens.",
                "; ".join(reasons),
            )
        return ()
    return names


def _serving() -> bool:
    """Whether the call is traced inside ``set_inference_mode()``."""
    from easydel.utils.inference_mode import is_inference_mode

    return is_inference_mode()


def ep_split_token_order(total: int, shards: int) -> np.ndarray:
    """Token order of a balanced expert-parallel split: shard ``e`` holds windows ``e`` and ``2 * shards - 1 - e``."""
    size = total // (2 * shards)
    windows = [w for e in range(shards) for w in (e, 2 * shards - 1 - e)]
    return np.concatenate([np.arange(w * size, (w + 1) * size, dtype=np.int32) for w in windows])


def restore_ep_split_token_order(x: jax.Array, shards: int) -> jax.Array:
    """Put ``x`` (tokens flattened over every axis but the last) back in token order after :func:`ep_split_token_order`."""
    flat = x.reshape(-1, x.shape[-1])
    inverse = np.argsort(ep_split_token_order(int(flat.shape[0]), shards)).astype(np.int32)
    return jnp.take(flat, jnp.asarray(inverse), axis=0).reshape(x.shape)


def _ep_split_sparse_attention(
    kernel,
    *,
    mesh,
    axis_names: tuple[str, ...],
    specs: tuple[Ps, Ps, Ps, Ps, Ps],
    queries_nope: jax.Array,
    queries_pe: jax.Array,
    keys_values: jax.Array,
    keys_pe: jax.Array,
    kv_pages: jax.Array,
    context_lens: jax.Array,
    pages_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    selected: jax.Array,
    balanced: bool = False,
    write_kv_cache: bool = True,
) -> tuple[jax.Array, jax.Array, int]:
    """Sparse MLA attention with query tokens split over expert-parallel ``axis_names``."""
    jax_mesh = getattr(mesh, "jax_mesh", mesh)
    queries_nope = jax.lax.with_sharding_constraint(queries_nope, NamedSharding(jax_mesh, specs[0]))
    queries_pe = jax.lax.with_sharding_constraint(queries_pe, NamedSharding(jax_mesh, specs[1]))
    num_shards = mesh_axis_size(mesh, axis_names)
    total = int(queries_nope.shape[0])
    window = -(-total // num_shards)
    padded = window * num_shards
    chunks = 2 * num_shards
    if not (balanced and total % chunks == 0 and total // chunks >= _EP_SPLIT_COMPACT_MIN_WINDOW):
        chunks = 0
    if chunks:
        order = jnp.asarray(ep_split_token_order(total, num_shards))
        queries_nope, queries_pe, selected = (jnp.take(x, order, axis=0) for x in (queries_nope, queries_pe, selected))
    if padded != total:

        def _pad(x, value=0):
            return jnp.pad(x, [(0, padded - total)] + [(0, 0)] * (x.ndim - 1), constant_values=value)

        queries_nope, queries_pe, keys_values, keys_pe = (
            _pad(x) for x in (queries_nope, queries_pe, keys_values, keys_pe)
        )
        selected = _pad(selected, -1)

    token_entry = axis_names[0] if len(axis_names) == 1 else tuple(axis_names)

    def _split(spec, ndim: int) -> Ps:
        entries = tuple(spec) + (None,) * (ndim - len(tuple(spec)))
        return Ps(token_entry, *entries[1:])

    q_nope_spec, q_pe_spec, keys_values_spec, keys_pe_spec, pages_spec = specs
    q_nope_split = _split(q_nope_spec, queries_nope.ndim)
    q_pe_split = _split(q_pe_spec, queries_pe.ndim)

    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(
            q_nope_split,
            q_pe_split,
            keys_values_spec,
            keys_pe_spec,
            pages_spec,
            Ps(),
            Ps(),
            Ps(),
            Ps(),
            Ps(token_entry, None),
        ),
        out_specs=(q_nope_split, pages_spec) if write_kv_cache else q_nope_split,
        check_vma=False,
    )
    def _mapped_split(
        local_queries_nope,
        local_queries_pe,
        all_keys_values,
        all_keys_pe,
        local_kv_pages,
        full_context_lens,
        full_pages_tables,
        full_query_start_loc,
        full_distribution,
        local_selected,
    ):
        own = axis_index(axis_names)
        block_tables = full_pages_tables.reshape(-1)
        if window < _EP_SPLIT_COMPACT_MIN_WINDOW:
            start = own * jnp.int32(window)

            def _widen(x, fill):
                return jax.lax.dynamic_update_slice_in_dim(
                    jnp.full((padded, *x.shape[1:]), fill, x.dtype), x, start, axis=0
                )

            output, local_kv_pages = kernel(
                _widen(local_queries_nope, 0),
                _widen(local_queries_pe, 0),
                all_keys_values,
                all_keys_pe,
                local_kv_pages,
                full_context_lens,
                block_tables,
                full_query_start_loc,
                full_distribution,
                selected=_widen(local_selected, -1),
            )
            sliced = jax.lax.dynamic_slice_in_dim(output, start, window, axis=0)
            return (sliced, local_kv_pages) if write_kv_cache else sliced

        def window_call(index, window_queries_nope, window_queries_pe, window_selected, pages, size=window):
            start = index * jnp.int32(size)
            end = start + jnp.int32(size)
            window_query_start_loc = jnp.clip(full_query_start_loc, start, end) - start
            window_context_lens = jnp.maximum(full_context_lens - jnp.maximum(full_query_start_loc[1:] - end, 0), 0)
            return kernel(
                window_queries_nope,
                window_queries_pe,
                jax.lax.dynamic_slice_in_dim(all_keys_values, start, size, axis=0),
                jax.lax.dynamic_slice_in_dim(all_keys_pe, start, size, axis=0),
                pages,
                window_context_lens,
                block_tables,
                window_query_start_loc,
                full_distribution,
                selected=window_selected,
            )

        no_queries_nope = jnp.zeros_like(local_queries_nope)
        no_queries_pe = jnp.zeros_like(local_queries_pe)
        no_selection = jnp.full_like(local_selected, -1)
        if chunks:
            half = window // 2
            last = jnp.int32(chunks - 1)
            if write_kv_cache:
                for step in range(1, num_shards):
                    other = (own + step) % num_shards
                    for index in (other, last - other):
                        _, local_kv_pages = window_call(
                            index,
                            no_queries_nope[:half],
                            no_queries_pe[:half],
                            no_selection[:half],
                            local_kv_pages,
                            half,
                        )
            out_early, local_kv_pages = window_call(
                own, local_queries_nope[:half], local_queries_pe[:half], local_selected[:half], local_kv_pages, half
            )
            out_late, local_kv_pages = window_call(
                last - own,
                local_queries_nope[half:],
                local_queries_pe[half:],
                local_selected[half:],
                local_kv_pages,
                half,
            )
            merged = jnp.concatenate([out_early, out_late], axis=0)
            return (merged, local_kv_pages) if write_kv_cache else merged
        if write_kv_cache:
            for step in range(1, num_shards):
                _, local_kv_pages = window_call(
                    (own + step) % num_shards, no_queries_nope, no_queries_pe, no_selection, local_kv_pages
                )
        out_own, local_kv_pages = window_call(own, local_queries_nope, local_queries_pe, local_selected, local_kv_pages)
        return (out_own, local_kv_pages) if write_kv_cache else out_own

    mapped_out = _mapped_split(
        queries_nope,
        queries_pe,
        keys_values,
        keys_pe,
        kv_pages,
        context_lens,
        pages_tables,
        query_start_loc,
        distribution,
        selected,
    )
    if write_kv_cache:
        output, kv_pages = mapped_out
    else:
        output = mapped_out
    if padded != total:
        output = output[:total]
    return output, kv_pages, chunks


def _scatter_mla_tokens_to_cache(
    kv_cache: jax.Array,
    keys_values: jax.Array,
    keys_pe: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
) -> jax.Array:
    """Scatter current-step MLA ``(keys_values, keys_pe)`` into ``kv_cache`` in place.

    Matches ``mla_kv_write_and_meta``'s token-to-page layout bit-for-bit using a
    single ``mode="drop"`` scatter directly onto the native rank-4 ``kv_cache`` so
    XLA donates the buffer in place with zero full-cache copy.
    """
    num_pages, page_size_per_pack, kv_packing, cache_dim = kv_cache.shape
    page_size = page_size_per_pack * kv_packing
    total_tokens = int(keys_values.shape[0])
    max_num_seqs = int(kv_lens.shape[0])
    pages_per_seq = int(block_tables.shape[0]) // max_num_seqs
    if not total_tokens or not pages_per_seq or not num_pages or not page_size:
        return kv_cache

    nope_actual = int(keys_values.shape[-1])
    pe_actual = int(keys_pe.shape[-1])
    nope_dim = ((nope_actual + 127) // 128) * 128
    pe_dim = ((pe_actual + 127) // 128) * 128
    if nope_dim + pe_dim != cache_dim:
        raise ValueError(
            f"MLA kv_cache last dim mismatch: expected {nope_dim + pe_dim} "
            f"(nope={nope_actual}->{nope_dim}, pe={pe_actual}->{pe_dim}), got {cache_dim}."
        )

    num_seqs = jnp.clip(distribution[2], 0, max_num_seqs)
    qsl_monotone = jnp.where(
        jnp.arange(max_num_seqs + 1, dtype=jnp.int32) < num_seqs,
        query_start_loc,
        jnp.int32(0x7FFFFFFF),
    )
    tok = jnp.arange(total_tokens, dtype=jnp.int32)
    seq_raw = jnp.searchsorted(qsl_monotone, tok, side="right").astype(jnp.int32) - 1
    seq = jnp.clip(seq_raw, 0, max_num_seqs - 1)
    q_start = query_start_loc[seq]
    q_end = query_start_loc[seq + 1]
    kv_len = kv_lens[seq]
    pos = kv_len - (q_end - q_start) + (tok - q_start)
    valid = (seq_raw >= 0) & (seq_raw < num_seqs) & (tok >= q_start) & (tok < q_end) & (pos >= 0) & (pos < kv_len)

    logical_page = pos // page_size
    logical_ok = (logical_page >= 0) & (logical_page < pages_per_seq)
    physical_page = block_tables[seq * pages_per_seq + jnp.where(logical_ok, logical_page, 0)]
    page_ok = logical_ok & (physical_page >= 0) & (physical_page < num_pages)
    write_ok = valid & page_ok
    target_page = jnp.where(write_ok, physical_page, num_pages)
    safe_in_page = jnp.where(write_ok, pos % page_size, 0)

    kv_payload = jnp.pad(keys_values, ((0, 0), (0, nope_dim - nope_actual)))
    if pe_dim > 0:
        pe_payload = jnp.pad(keys_pe, ((0, 0), (0, pe_dim - pe_actual)))
        update = jnp.concatenate([kv_payload, pe_payload], axis=-1)
    else:
        update = kv_payload
    return kv_cache.at[target_page, safe_in_page // kv_packing, safe_in_page % kv_packing].set(
        update.astype(kv_cache.dtype),
        mode="drop",
    )


def write_mla_ragged_kv_pages(
    *,
    keys_values: jax.Array,
    keys_pe: jax.Array,
    cache_view: MLARaggedPagesCacheView,
    cache_metadata: RaggedPagesMetadata,
    mesh,
    runtime_sharding_resolver,
) -> jax.Array:
    """Write current-step MLA KV tokens into ``cache_view.kv_pages`` once in place.

    Executes the same DP-local / replicated sharding plan as
    :meth:`MultiLatentRaggedPageAttn.forward_core` so callers (such as paged DSA's
    multi-branch ``jax.lax.switch``) can update ``kv_pages`` once before branching
    and keep every attention branch strictly read-only on ``kv_pages``.
    """
    keys_values = _reshape_feature_tensor(keys_values, "keys_values")
    keys_pe = _reshape_feature_tensor(keys_pe, "keys_pe")
    kv_pages = cache_view.kv_pages
    resolve = runtime_sharding_resolver.with_mesh(mesh).resolve
    request_distribution = resolve_distribution(cache_metadata)
    use_rank_major_dp = getattr(request_distribution, "ndim", 0) == 2
    if use_rank_major_dp:
        zeros = jnp.zeros_like(request_distribution[:, 2])
        request_distribution = jnp.stack((zeros, zeros, request_distribution[:, 2]), axis=1).astype(jnp.int32)
    else:
        request_distribution = jnp.array([0, 0, request_distribution[2]], dtype=jnp.int32)

    page_axis = dp_page_axis(cache_view)
    q_token_axis = ATTN_DP if use_rank_major_dp else ct.EMPTY
    kv_values_axes = resolve(
        axes=[q_token_axis, ct.EMPTY] if keys_values.ndim == 2 else [q_token_axis, ct.EMPTY, ct.EMPTY],
        mode=ct.MODE_PREFILL,
        shape=keys_values.shape,
    )
    keys_pe_axes = resolve(axes=[q_token_axis, ct.EMPTY], mode=ct.MODE_PREFILL, shape=keys_pe.shape)
    kv_pages_spec = resolve(axes=[page_axis, ct.EMPTY, ct.EMPTY, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape)
    kv_pages_spec_replicated = resolve(
        axes=[ct.EMPTY, ct.EMPTY, ct.EMPTY, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
    )
    plan = prepare_ragged_paged_plan(
        mesh=mesh,
        kv_pages_spec=kv_pages_spec,
        page_axis=page_axis,
        context_lens=cache_metadata.context_lens,
        use_rank_major_dp=use_rank_major_dp,
        op_label="MLA ragged KV write",
    )

    if plan.can_use_dp_local:
        max_pages_per_req = int(cache_metadata.pages_tables.shape[1])

        @partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(kv_values_axes, keys_pe_axes, kv_pages_spec, Ps(), Ps(), Ps(), Ps()),
            out_specs=kv_pages_spec,
            check_vma=False,
        )
        def _mapped_write(
            local_keys_values,
            local_keys_pe,
            local_kv_pages,
            full_context_lens,
            full_pages_tables,
            full_query_start_loc,
            full_distribution,
        ):
            _, _, local_context_lens, local_block_tables, local_query_start_loc, local_distribution = (
                slice_dp_local_ragged_batch(
                    plan.page_axis_names,
                    full_context_lens,
                    full_pages_tables,
                    full_query_start_loc,
                    full_distribution,
                    rows_per_shard=plan.rows_per_shard,
                    max_pages_per_req=max_pages_per_req,
                    local_num_pages=jnp.int32(local_kv_pages.shape[0]),
                    use_rank_major_dp=use_rank_major_dp,
                )
            )
            return _scatter_mla_tokens_to_cache(
                local_kv_pages,
                local_keys_values,
                local_keys_pe,
                local_context_lens,
                local_block_tables,
                local_query_start_loc,
                local_distribution,
            )

        return _mapped_write(
            keys_values,
            keys_pe,
            kv_pages,
            cache_metadata.context_lens,
            cache_metadata.pages_tables,
            cache_metadata.query_start_loc,
            request_distribution,
        )

    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(kv_values_axes, keys_pe_axes, kv_pages_spec_replicated, Ps(), Ps(), Ps(), Ps()),
        out_specs=kv_pages_spec_replicated,
        check_vma=False,
    )
    def _mapped_global_write(
        local_keys_values,
        local_keys_pe,
        local_kv_pages,
        full_context_lens,
        full_pages_tables,
        full_query_start_loc,
        full_distribution,
    ):
        return _scatter_mla_tokens_to_cache(
            local_kv_pages,
            local_keys_values,
            local_keys_pe,
            full_context_lens,
            full_pages_tables.reshape(-1),
            full_query_start_loc,
            full_distribution,
        )

    return _mapped_global_write(
        keys_values,
        keys_pe,
        kv_pages,
        cache_metadata.context_lens,
        cache_metadata.pages_tables,
        cache_metadata.query_start_loc,
        request_distribution,
    )


def _reshape_query_tensor(x, name: str):
    """Reshape a query tensor to rank-3 ``[tokens, heads, dim]``."""
    if x is None or x.ndim == 3:
        return x
    if x.ndim == 4:
        return x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
    raise ValueError(f"`{name}` must be rank-3 or rank-4, got rank-{x.ndim}.")


def _reshape_feature_tensor(x, name: str):
    """Reshape a key/value feature tensor to rank-2 or rank-3 for the kernel."""
    if x is None or x.ndim == 2:
        return x
    if x.ndim == 4:
        return x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
    if x.ndim == 3:
        return x.reshape(x.shape[0] * x.shape[1], x.shape[2])
    raise ValueError(f"`{name}` must be rank-2, rank-3, or rank-4, got rank-{x.ndim}.")


def _resolve_num_queries_per_block(
    *,
    num_q_heads: int,
    requested: int | tuple[int, int, int] | None,
    cfg_requested: int | tuple[int, int, int] | None,
    q_dtype: jnp.dtype | None = None,
    head_axis_size: int = 1,
    query_token_blocks: bool = False,
) -> int | tuple[int, int, int] | None:
    """Pick TPU-safe query blocks for either MLA kernel version."""
    del query_token_blocks
    preferred = requested if requested is not None else cfg_requested
    q_packing = 2 if q_dtype is not None and jnp.finfo(q_dtype).bits == 16 else 1
    local_heads = max(1, int(num_q_heads) // max(1, head_axis_size))
    packed_heads = (local_heads + (-local_heads % q_packing)) // q_packing
    if isinstance(preferred, (tuple, list)):
        if len(preferred) != 3:
            raise ValueError("num_queries_per_block must have exactly three entries.")
        return tuple(
            _resolve_num_queries_per_block(
                num_q_heads=num_q_heads,
                requested=item,
                cfg_requested=None,
                q_dtype=q_dtype,
                head_axis_size=head_axis_size,
            )
            for item in preferred
        )
    preferred = None if preferred is None else max(1, int(preferred))
    if preferred is not None and packed_heads % preferred == 0:
        return preferred
    for candidate in (32, 16, 10, 8, 5, 4, 3, 2, 1):
        if (preferred is None or candidate <= preferred) and packed_heads % candidate == 0:
            return candidate
    return 1


@OperationRegistry.register
class MultiLatentRaggedPageAttn(OperationImpl):
    """Multi-Latent Attention (MLA) operation using ragged paged KV caches (v1)."""

    impl_name = "multi_latent_ragged_page_attention_v1"
    requirements_name = "multi_latent_ragged_page_attention"
    required_metadata = RAGGED_V3_METADATA
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RAGGED_PAGES
    cache_view_class = MLARaggedPagesCacheView

    _kernel_function = staticmethod(multi_latent_ragged_page_attention)
    _config_type = MultiLatentRaggedPageAttentionConfig
    _supports_rank_major_dp = False
    _query_token_blocks = False

    def _sparse_ep_split_axes(
        self,
        ignore: dict,
        sparse_selected: jax.Array | None,
        *,
        dp_local: bool,
        page_axis,
        query_specs: tuple[Ps, ...],
        num_tokens: int | None = None,
    ) -> tuple[str, ...]:
        setting = ignore.get("sparse_ep_split")
        if sparse_selected is None or (setting is not None and not setting):
            return ()
        return resolve_dsa_serving_ep_split(
            setting,
            mesh=self.metadata.mesh,
            partition_axis=getattr(self.metadata, "partition_axis", None),
            sparse=True,
            dp_local=dp_local,
            page_axis=page_axis,
            query_specs=query_specs,
            num_tokens=num_tokens,
        )

    def forward_core(
        self,
        queries_nope: Float[Array, "total_tokens num_q_heads qk_nope_dim"],
        queries_pe: Float[Array, "total_tokens num_q_heads qk_pe_dim"],
        keys_values: Float[Array, "total_tokens kv_lora_rank"],
        keys_pe: Float[Array, "total_tokens qk_pe_dim"],
        cache_view: MLARaggedPagesCacheView,
        cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        sliding_window: int | None = None,
        vmem_limit_bytes: int | None = None,
        mask_value: float | None = None,
        q_scale: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Run MLA ragged-paged attention with the implementation's kernel and config type."""
        if keys_pe is None:
            raise ValueError(
                "multi_latent_ragged_page_attention requires `keys_pe`. Pass it as `keys_pe=` (or `k_pe=`)."
            )

        queries_nope = _reshape_query_tensor(queries_nope, "queries_nope")
        queries_pe = _reshape_query_tensor(queries_pe, "queries_pe")
        keys_values = _reshape_feature_tensor(keys_values, "keys_values")
        keys_pe = _reshape_feature_tensor(keys_pe, "keys_pe")
        if queries_nope.shape[:2] != queries_pe.shape[:2]:
            raise ValueError(
                "`queries_nope` and `queries_pe` must share [total_tokens, num_q_heads]. "
                f"Got {queries_nope.shape[:2]} vs {queries_pe.shape[:2]}."
            )
        if keys_values.ndim not in (2, 3):
            raise ValueError(
                "`keys_values` must be rank-2 [total_tokens, kv_lora_rank] or "
                f"rank-3 [total_tokens, num_kv_heads, kv_lora_rank]. Got shape={keys_values.shape}."
            )
        if keys_pe.ndim != 2:
            raise ValueError(f"`keys_pe` must be rank-2 [total_tokens, qk_pe_dim]. Got shape={keys_pe.shape}.")
        if keys_values.shape[0] != queries_nope.shape[0]:
            raise ValueError(
                "`keys_values` token dimension must match `queries_nope` token dimension. "
                f"Got keys_values={keys_values.shape[0]} vs queries_nope={queries_nope.shape[0]}. "
                "Pass explicit MLA tensors (`keys_values`, `keys_pe`) instead of standard value heads."
            )
        if keys_pe.shape[0] != queries_nope.shape[0]:
            raise ValueError(
                "`keys_pe` token dimension must match `queries_nope` token dimension. "
                f"Got keys_pe={keys_pe.shape[0]} vs queries_nope={queries_nope.shape[0]}."
            )

        kv_pages = cache_view.kv_pages
        resolve = self.metadata.runtime_sharding_resolver.with_mesh(self.metadata.mesh).resolve
        request_distribution = resolve_distribution(cache_metadata)

        use_rank_major_dp = self._supports_rank_major_dp and getattr(request_distribution, "ndim", 0) == 2
        if use_rank_major_dp:
            zeros = jnp.zeros_like(request_distribution[:, 2])
            request_distribution = jnp.stack((zeros, zeros, request_distribution[:, 2]), axis=1).astype(jnp.int32)
        else:
            request_distribution = jnp.array([0, 0, request_distribution[2]], dtype=jnp.int32)
        page_axis = dp_page_axis(cache_view)
        head_aware_kv = keys_values.ndim == 3
        q_token_axis = ATTN_DP if use_rank_major_dp else ct.EMPTY

        q_axes_logical = [q_token_axis, ct.EMPTY, ct.EMPTY] if head_aware_kv else [q_token_axis, ct.HEAD, ct.EMPTY]
        qaxes_nope = resolve(axes=q_axes_logical, mode=ct.MODE_PREFILL, shape=queries_nope.shape)
        qaxes_pe = resolve(axes=q_axes_logical, mode=ct.MODE_PREFILL, shape=queries_pe.shape)
        kv_values_axes = resolve(
            axes=[q_token_axis, ct.EMPTY] if keys_values.ndim == 2 else [q_token_axis, ct.EMPTY, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=keys_values.shape,
        )
        keys_pe_axes = resolve(axes=[q_token_axis, ct.EMPTY], mode=ct.MODE_PREFILL, shape=keys_pe.shape)
        kv_pages_spec = resolve(
            axes=[page_axis, ct.EMPTY, ct.EMPTY, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
        )
        kv_pages_spec_replicated = resolve(
            axes=[ct.EMPTY, ct.EMPTY, ct.EMPTY, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
        )

        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        is_tpu = jax.default_backend() == "tpu"
        platform = "xla" if force_xla else ("pallas" if is_tpu else "auto")
        cfg = self.metadata.get_operation_config(self.get_impl_name()) or self.metadata.get_operation_config(
            "multi_latent_ragged_page_attention"
        )
        sparse_cfg = self.metadata.get_operation_config("sparse_multi_latent_ragged_page_attention")
        if not is_tpu and cfg is None and not force_xla and ignore.get("num_queries_per_block") is None:
            ejkernel_cfg = None
        else:
            head_spec = resolve(axes=[ct.HEAD], mode=ct.MODE_PREFILL, shape=(queries_nope.shape[1],))
            head_axis_size = (
                mesh_axis_size(self.metadata.mesh, normalize_axis_names(head_spec[0] if len(head_spec) > 0 else None))
                if not head_aware_kv
                else 1
            )
            resolved_num_queries_per_block = _resolve_num_queries_per_block(
                num_q_heads=queries_nope.shape[1],
                requested=ignore.get("num_queries_per_block"),
                cfg_requested=cfg_value(cfg, "num_queries_per_block"),
                q_dtype=queries_nope.dtype,
                head_axis_size=head_axis_size,
                query_token_blocks=self._query_token_blocks,
            )
            ejkernel_cfg = self._config_type(
                chunk_prefill_size=cfg_value(cfg, "chunk_prefill_size"),
                num_kv_pages_per_block=cfg_value(cfg, "num_kv_pages_per_block"),
                num_queries_per_block=resolved_num_queries_per_block,
                vmem_limit_bytes=vmem_limit_bytes
                if vmem_limit_bytes is not None
                else cfg_value(cfg, "vmem_limit_bytes"),
                platform="xla" if force_xla else (cfg_value(cfg, "platform") or platform),
                backend=cfg_value(cfg, "backend") or "any",
                num_warps=cfg_value(cfg, "num_warps") if cfg_value(cfg, "num_warps") is not None else 4,
                num_stages=cfg_value(cfg, "num_stages") if cfg_value(cfg, "num_stages") is not None else 1,
            )
        write_kv_cache = bool(ignore.get("write_kv_cache", True))
        common_call_kwargs = dict(
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            sliding_window=sliding_window,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            cfg=ejkernel_cfg,
            mask_value=(mask_value if mask_value is not None else -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)),
        )
        if not write_kv_cache:
            common_call_kwargs["write_kv_cache"] = False

        plan = prepare_ragged_paged_plan(
            mesh=self.metadata.mesh,
            kv_pages_spec=kv_pages_spec,
            page_axis=page_axis,
            context_lens=cache_metadata.context_lens,
            use_rank_major_dp=use_rank_major_dp,
            op_label="MLA ragged attention",
        )
        sparse_selected, _kernel = _mla_kernel_call(
            self._kernel_function, ignore, queries_nope.shape[0], common_call_kwargs, sparse_cfg=sparse_cfg
        )
        extra_specs = (
            (resolve(axes=[q_token_axis, ct.EMPTY], mode=ct.MODE_PREFILL, shape=sparse_selected.shape),)
            if sparse_selected is not None
            else ()
        )
        extra_args = (sparse_selected,) if sparse_selected is not None else ()
        ep_split_axes = self._sparse_ep_split_axes(
            ignore,
            sparse_selected,
            dp_local=plan.can_use_dp_local,
            page_axis=page_axis,
            query_specs=(qaxes_nope, qaxes_pe),
            num_tokens=int(queries_nope.shape[0]),
        )

        if plan.can_use_dp_local:
            max_pages_per_req = int(cache_metadata.pages_tables.shape[1])

            @partial(
                jax.shard_map,
                mesh=self.metadata.mesh,
                in_specs=(
                    qaxes_nope,
                    qaxes_pe,
                    kv_values_axes,
                    keys_pe_axes,
                    kv_pages_spec,
                    Ps(),
                    Ps(),
                    Ps(),
                    Ps(),
                    *extra_specs,
                ),
                out_specs=(qaxes_nope, kv_pages_spec) if write_kv_cache else qaxes_nope,
                check_vma=False,
            )
            def _mapped(
                local_queries_nope,
                local_queries_pe,
                local_keys_values,
                local_keys_pe,
                local_kv_pages,
                full_context_lens,
                full_pages_tables,
                full_query_start_loc,
                full_distribution,
                *extra,
            ):
                _, _, local_context_lens, local_block_tables, local_query_start_loc, local_distribution = (
                    slice_dp_local_ragged_batch(
                        plan.page_axis_names,
                        full_context_lens,
                        full_pages_tables,
                        full_query_start_loc,
                        full_distribution,
                        rows_per_shard=plan.rows_per_shard,
                        max_pages_per_req=max_pages_per_req,
                        local_num_pages=jnp.int32(local_kv_pages.shape[0]),
                        use_rank_major_dp=use_rank_major_dp,
                    )
                )
                local_output, local_kv_pages = _kernel(
                    local_queries_nope,
                    local_queries_pe,
                    local_keys_values,
                    local_keys_pe,
                    local_kv_pages,
                    local_context_lens,
                    local_block_tables,
                    local_query_start_loc,
                    local_distribution,
                    selected=extra[0] if extra else None,
                )
                if use_rank_major_dp:
                    return (local_output, local_kv_pages) if write_kv_cache else local_output
                output = reduce_dp_local_tokens(
                    local_output,
                    local_query_start_loc,
                    local_distribution[2],
                    rows_per_shard=plan.rows_per_shard,
                    page_axis_names=plan.page_axis_names,
                )
                return (output, local_kv_pages) if write_kv_cache else output

            mapped_res = _mapped(
                queries_nope,
                queries_pe,
                keys_values,
                keys_pe,
                kv_pages,
                cache_metadata.context_lens,
                cache_metadata.pages_tables,
                cache_metadata.query_start_loc,
                request_distribution,
                *extra_args,
            )
            if write_kv_cache:
                output, kv_pages = mapped_res
            else:
                output = mapped_res
        elif ep_split_axes:
            token_order = ignore.get("sparse_token_order")
            output, kv_pages, chunks = _ep_split_sparse_attention(
                _kernel,
                mesh=self.metadata.mesh,
                axis_names=ep_split_axes,
                specs=(qaxes_nope, qaxes_pe, kv_values_axes, keys_pe_axes, kv_pages_spec_replicated),
                queries_nope=queries_nope,
                queries_pe=queries_pe,
                keys_values=keys_values,
                keys_pe=keys_pe,
                kv_pages=kv_pages,
                context_lens=cache_metadata.context_lens,
                pages_tables=cache_metadata.pages_tables,
                query_start_loc=cache_metadata.query_start_loc,
                distribution=request_distribution,
                selected=sparse_selected,
                balanced=isinstance(token_order, dict) and _serving(),
                write_kv_cache=write_kv_cache,
            )
            if chunks:
                token_order["shards"] = chunks // 2
        else:

            @partial(
                jax.shard_map,
                mesh=self.metadata.mesh,
                in_specs=(
                    qaxes_nope,
                    qaxes_pe,
                    kv_values_axes,
                    keys_pe_axes,
                    kv_pages_spec_replicated,
                    Ps(),
                    Ps(),
                    Ps(),
                    Ps(),
                    *extra_specs,
                ),
                out_specs=(qaxes_nope, kv_pages_spec_replicated) if write_kv_cache else qaxes_nope,
                check_vma=False,
            )
            def _mapped_global(
                local_queries_nope,
                local_queries_pe,
                local_keys_values,
                local_keys_pe,
                local_kv_pages,
                full_context_lens,
                full_pages_tables,
                full_query_start_loc,
                full_distribution,
                *extra,
            ):
                local_out, local_kv_out = _kernel(
                    local_queries_nope,
                    local_queries_pe,
                    local_keys_values,
                    local_keys_pe,
                    local_kv_pages,
                    full_context_lens,
                    full_pages_tables.reshape(-1),
                    full_query_start_loc,
                    full_distribution,
                    selected=extra[0] if extra else None,
                )
                return (local_out, local_kv_out) if write_kv_cache else local_out

            mapped_res = _mapped_global(
                queries_nope,
                queries_pe,
                keys_values,
                keys_pe,
                kv_pages,
                cache_metadata.context_lens,
                cache_metadata.pages_tables,
                cache_metadata.query_start_loc,
                request_distribution,
                *extra_args,
            )
            if write_kv_cache:
                output, kv_pages = mapped_res
            else:
                output = mapped_res

        if write_kv_cache:
            cache_view.kv_pages = kv_pages
        return AttentionOutput(attention_weights=None, attention_outputs=output, cache_view=cache_view)

    def forward_native(self, *args, **kwargs) -> AttentionOutput:
        """Platform-agnostic forward; delegates directly to :meth:`forward_core`."""
        return self.forward_core(*args, **kwargs)


@OperationRegistry.register
class MultiLatentRaggedPageAttnV2(MultiLatentRaggedPageAttn):
    """Multi-Latent Attention v2 with per-case (decode/prefill/mixed) block-size tuning."""

    impl_name = "multi_latent_ragged_page_attention_v2"
    requirements_name = "multi_latent_ragged_page_attention_v2"
    _kernel_function = staticmethod(multi_latent_ragged_page_attention_v2)
    _config_type = MultiLatentRaggedPageAttentionV2Config
    _supports_rank_major_dp = True
    _query_token_blocks = True
