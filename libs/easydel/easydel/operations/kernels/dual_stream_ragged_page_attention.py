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

"""EasyDeL operation adapter for Dual-Stream Ragged Paged Attention."""

from __future__ import annotations

from functools import partial

import jax
from ejkernel.modules import (
    DualStreamRaggedPageAttentionConfig,
    dual_stream_ragged_page_attention,
    reduce_sinks_to_heads,
)
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float
from spectrax import common_types as ct

from easydel.axis import ATTN_DP
from easydel.caching import ParallelHybridCacheView, RaggedPagesCacheView, RaggedPagesMetadata

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationRegistry
from ..requirements import CacheType
from ._paged_common import (
    RAGGED_V3_METADATA,
    BaseRaggedPagedAttn,
    cast_kv_to_cache_dtype,
    default_tpu_rpa_v3_cfg,
    dp_page_axis,
    kv_axis,
    localize_dp_block_tables,
    prepare_ragged_paged_plan,
    reduce_dp_local_tokens,
    repeat_kv_heads_to_cache_width,
    resolve_distribution,
    resolve_layer_ragged_metadata,
    resolve_ragged_platform,
    runtime_sharding_resolver,
    slice_dp_local_ragged_batch,
    tpu_mixed_request_distribution,
    unwrap_ragged_view,
)


@OperationRegistry.register
class DualStreamRaggedPageAttn(BaseRaggedPagedAttn):
    """Dual-Stream Ragged Paged Attention (shared global KV + local sliding-window KV)."""

    impl_name = "dual_stream_ragged_page_attention"
    required_metadata = RAGGED_V3_METADATA
    supported_cache = CacheType.RAGGED_PAGES | CacheType.HYBRID
    cache_view_class = RaggedPagesCacheView

    @jax.named_scope("easydel-dual-stream-ragged-page-attention")
    def forward_native(
        self,
        query: Float[Array, "total_tokens num_q_heads head_dim"],
        key: Float[Array, "total_tokens num_kv_heads head_dim"],
        value: Float[Array, "total_tokens num_kv_heads head_dim"],
        global_cache_view: RaggedPagesCacheView | ParallelHybridCacheView,
        local_cache_view: RaggedPagesCacheView | ParallelHybridCacheView,
        global_cache_metadata: RaggedPagesMetadata,
        local_cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        sliding_window: int = 128,
        overlap: bool = True,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        vmem_limit_bytes: int | None = None,
        platform: str | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Execute dual-stream ragged paged attention over ragged 3D tensors."""
        del ignore
        _, g_view = unwrap_ragged_view(global_cache_view, "DualStreamRaggedPageAttn")
        orig_local_wrapper, l_view = unwrap_ragged_view(local_cache_view, "DualStreamRaggedPageAttn")
        g_meta = resolve_layer_ragged_metadata(global_cache_metadata, g_view, "DualStreamRaggedPageAttn")
        l_meta = resolve_layer_ragged_metadata(local_cache_metadata, l_view, "DualStreamRaggedPageAttn")

        global_kv_pages, local_kv_pages = g_view.kv_pages, l_view.kv_pages
        num_model_kv_heads = int(key.shape[1])
        key, value = repeat_kv_heads_to_cache_width(key, value, l_view)
        key, value = cast_kv_to_cache_dtype(key, value, local_kv_pages)

        resolve = runtime_sharding_resolver(self.metadata, l_view).resolve
        request_distribution = resolve_distribution(l_meta)
        use_rank_major_dp = getattr(request_distribution, "ndim", 0) == 2
        page_axis = dp_page_axis(l_view)
        g_page_axis = dp_page_axis(g_view)
        kv_token_axis = kv_axis(l_view, ct.KV_HEAD)
        kv_page_axis = kv_axis(l_view, ct.HEAD)
        q_token_axis = ATTN_DP if use_rank_major_dp else ct.EMPTY

        sinks_axis = None
        if softmax_aux is not None:
            softmax_aux = reduce_sinks_to_heads(softmax_aux, int(query.shape[1]), num_model_kv_heads)
            sinks_axis = resolve(axes=[ct.HEAD], mode=ct.MODE_PREFILL, shape=softmax_aux.shape)

        qaxes = resolve(axes=[q_token_axis, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=query.shape)
        kvaxes = resolve(axes=[q_token_axis, kv_token_axis, ct.EMPTY], mode=ct.MODE_PREFILL, shape=key.shape)
        g_pages_spec = resolve(
            axes=[g_page_axis, ct.EMPTY, kv_page_axis, ct.EMPTY, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=global_kv_pages.shape,
        )
        l_pages_spec = resolve(
            axes=[page_axis, ct.EMPTY, kv_page_axis, ct.EMPTY, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=local_kv_pages.shape,
        )
        g_pages_spec_rep = resolve(
            axes=[ct.EMPTY, ct.EMPTY, kv_page_axis, ct.EMPTY, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=global_kv_pages.shape,
        )
        l_pages_spec_rep = resolve(
            axes=[ct.EMPTY, ct.EMPTY, kv_page_axis, ct.EMPTY, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=local_kv_pages.shape,
        )

        resolved_platform = resolve_ragged_platform(self.metadata, self.get_impl_name(), platform)
        raw_cfg = self.metadata.get_operation_config("dual_stream_ragged_page_attention")
        op_cfg = raw_cfg if isinstance(raw_cfg, DualStreamRaggedPageAttentionConfig) else None
        if not self.autotune and op_cfg is None:
            rpa_default = default_tpu_rpa_v3_cfg(
                None,
                query=query,
                key=key,
                kv_pages=global_kv_pages,
                context_lens=g_meta.context_lens,
                pages_tables=g_meta.pages_tables,
            )
            if rpa_default is not None:
                op_cfg = DualStreamRaggedPageAttentionConfig(
                    sliding_window=int(sliding_window),
                    overlap=bool(overlap),
                    chunk_prefill_size=rpa_default.chunk_prefill_size,
                    num_kv_pages_per_block=rpa_default.num_kv_pages_per_block,
                    num_queries_per_block=rpa_default.num_queries_per_block,
                    vmem_limit_bytes=vmem_limit_bytes,
                    platform=resolved_platform,
                    backend="any",
                )

        common_kwargs = dict(
            softmax_scale=softmax_scale,
            sliding_window=int(sliding_window),
            overlap=bool(overlap),
            logits_soft_cap=logits_soft_cap,
            vmem_limit_bytes=vmem_limit_bytes,
            cfg=op_cfg,
            platform=resolved_platform,
        )
        plan = prepare_ragged_paged_plan(
            mesh=self.metadata.mesh,
            kv_pages_spec=l_pages_spec,
            page_axis=page_axis,
            context_lens=l_meta.context_lens,
            use_rank_major_dp=use_rank_major_dp,
            op_label="dual-stream ragged attention",
            extra_dp_ok=(g_page_axis == ATTN_DP),
        )
        if plan.can_use_dp_local:
            g_max_pages_per_req = int(g_meta.pages_tables.shape[1])
            l_max_pages_per_req = int(l_meta.pages_tables.shape[1])

            @partial(
                jax.shard_map,
                mesh=self.metadata.mesh,
                in_specs=(qaxes, kvaxes, kvaxes, g_pages_spec, l_pages_spec, *(Ps(),) * 6, sinks_axis),
                out_specs=(qaxes, l_pages_spec),
                check_vma=False,
            )
            def _mapped(
                local_q,
                local_k,
                local_v,
                shard_g_pages,
                shard_l_pages,
                full_g_lens,
                full_g_tables,
                full_l_lens,
                full_l_tables,
                full_qsl,
                full_dist,
                local_aux,
            ):
                shard_idx, row_start, shard_l_lens, shard_l_bt, shard_qsl, shard_dist = slice_dp_local_ragged_batch(
                    plan.page_axis_names,
                    full_l_lens,
                    full_l_tables,
                    full_qsl,
                    full_dist,
                    rows_per_shard=plan.rows_per_shard,
                    max_pages_per_req=l_max_pages_per_req,
                    local_num_pages=jnp.int32(shard_l_pages.shape[0]),
                    use_rank_major_dp=use_rank_major_dp,
                )
                shard_g_lens = jax.lax.dynamic_slice_in_dim(full_g_lens, row_start, plan.rows_per_shard, axis=0)
                shard_g_bt = localize_dp_block_tables(
                    full_g_tables,
                    shard_idx,
                    row_start,
                    rows_per_shard=plan.rows_per_shard,
                    max_pages_per_req=g_max_pages_per_req,
                    local_num_pages=jnp.int32(shard_g_pages.shape[0]),
                )
                local_out, updated_l_pages = dual_stream_ragged_page_attention(
                    local_q,
                    local_k,
                    local_v,
                    shard_g_pages,
                    shard_l_pages,
                    shard_g_lens,
                    shard_g_bt,
                    shard_l_lens,
                    shard_l_bt,
                    shard_qsl,
                    tpu_mixed_request_distribution(shard_dist, op_cfg),
                    local_aux,
                    **common_kwargs,
                )
                if use_rank_major_dp:
                    return local_out, updated_l_pages
                out_full = reduce_dp_local_tokens(
                    local_out,
                    shard_qsl,
                    shard_dist[2],
                    rows_per_shard=plan.rows_per_shard,
                    page_axis_names=plan.page_axis_names,
                )
                return out_full, updated_l_pages

            output, updated_local_pages = _mapped(
                query,
                key,
                value,
                global_kv_pages,
                local_kv_pages,
                g_meta.context_lens,
                g_meta.pages_tables,
                l_meta.context_lens,
                l_meta.pages_tables,
                l_meta.query_start_loc,
                request_distribution,
                softmax_aux,
            )
        else:
            output, updated_local_pages = dual_stream_ragged_page_attention(
                query,
                key,
                value,
                global_kv_pages,
                local_kv_pages,
                g_meta.context_lens,
                g_meta.pages_tables.reshape(-1),
                l_meta.context_lens,
                l_meta.pages_tables.reshape(-1),
                l_meta.query_start_loc,
                tpu_mixed_request_distribution(request_distribution, op_cfg),
                softmax_aux,
                mesh=self.metadata.mesh,
                in_specs=(qaxes, kvaxes, kvaxes, g_pages_spec_rep, l_pages_spec_rep, *(Ps(),) * 6, sinks_axis),
                out_specs=(qaxes, l_pages_spec_rep),
                **common_kwargs,
            )

        l_view.kv_pages = updated_local_pages
        returned_view = orig_local_wrapper.replace(transformer=l_view) if orig_local_wrapper is not None else l_view
        return AttentionOutput(attention_weights=None, attention_outputs=output, cache_view=returned_view)

    def __call__(
        self,
        query: Float[Array, "..."],
        key: Float[Array, "..."],
        value: Float[Array, "..."],
        global_cache_view: RaggedPagesCacheView | ParallelHybridCacheView,
        local_cache_view: RaggedPagesCacheView | ParallelHybridCacheView,
        global_cache_metadata: RaggedPagesMetadata,
        local_cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        sliding_window: int = 128,
        overlap: bool = True,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        vmem_limit_bytes: int | None = None,
        platform: str | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Accept either 3D ragged ``[T, H, D]`` or 4D ``[B, T, H, D]`` tensors."""
        is_4d = query.ndim == 4
        orig_shape = query.shape
        out = super().__call__(
            query=query.reshape(-1, *query.shape[-2:]) if is_4d else query,
            key=key.reshape(-1, *key.shape[-2:]) if key.ndim == 4 else key,
            value=value.reshape(-1, *value.shape[-2:]) if value.ndim == 4 else value,
            global_cache_view=global_cache_view,
            local_cache_view=local_cache_view,
            global_cache_metadata=global_cache_metadata,
            local_cache_metadata=local_cache_metadata,
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            overlap=overlap,
            logits_soft_cap=logits_soft_cap,
            softmax_aux=softmax_aux,
            vmem_limit_bytes=vmem_limit_bytes,
            platform=platform,
            **ignore,
        )
        if is_4d:
            out.attention_outputs = out.attention_outputs.reshape(orig_shape)
        return out
