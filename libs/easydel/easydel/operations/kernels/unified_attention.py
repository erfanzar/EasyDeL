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

"""Serving-style Unified (paged) Attention for ragged-query continuous batching."""

from __future__ import annotations

import jax
from ejkernel.modules import UnifiedAttentionConfig, unified_attention  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float
from spectrax import common_types as ct

from easydel.caching import OperationsMetadata, RaggedPagesMetadata, unwrap_metadata
from easydel.caching.unified_attention import UnifiedAttentionCacheView
from easydel.infra.sharding import axis_index, mesh_axis_size
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._paged_common import (
    ENABLE_DP_LOCAL_PAGE_PATH as ENABLE_DP_LOCAL_PAGE_PATH,
)
from ._paged_common import (
    RAGGED_V2_METADATA,
    cfg_value,
    dp_page_axis,
    dp_psum,
    prepare_ragged_paged_plan,
)

# Backward-compatible alias for callers importing the former adapter helper.
_dp_page_axis = dp_page_axis


@OperationRegistry.register
class UnifiedAttn(OperationImpl):
    """Serving-style unified (paged) attention over ragged queries on GPU."""

    impl_name = "unified_attention"
    required_metadata = RAGGED_V2_METADATA
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RAGGED_PAGES
    cache_view_class = UnifiedAttentionCacheView

    def forward_native(
        self,
        query: Float[Array, "... num_q_heads head_dim"],
        cache_view: UnifiedAttentionCacheView | None,
        cache_metadata: RaggedPagesMetadata | OperationsMetadata,
        softmax_scale: float | None = None,
        causal: bool = True,
        sliding_window: int | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        **ignore,
    ) -> AttentionOutput:
        """Native forward pass for unified paged attention using Triton kernels."""
        if not ignore.get("normalize_output", True) or (
            ignore.get("dropout_prob", 0.0) > 0 and not ignore.get("deterministic", True)
        ):
            return OperationRegistry.create("paged_attention_reference", self.metadata)(
                query=query,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                softmax_scale=softmax_scale,
                causal=causal,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                softmax_aux=softmax_aux,
                **ignore,
            )
        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        cfg = self.metadata.get_operation_config("unified_attention")
        resolved_platform = "xla" if force_xla else (cfg_value(cfg, "platform") or "auto")
        if resolved_platform != "xla" and jax.default_backend() != "gpu":
            raise NotImplementedError("UnifiedAttn currently requires a GPU backend (Triton).")
        if cache_view is None:
            raise ValueError("UnifiedAttn requires `cache_view` (paged KV cache).")

        cache_metadata = unwrap_metadata(cache_metadata, "ragged")
        kv_pages = cache_view.key_cache
        resolve = self.metadata.runtime_sharding_resolver.with_mesh(self.metadata.mesh).resolve

        sinks_axis = None
        if softmax_aux is not None:
            sinks_axis = resolve(axes=[ct.HEAD], mode=ct.MODE_PREFILL, shape=softmax_aux.shape)
            softmax_aux = softmax_aux.astype("f4")

        orig_is_4d = query.ndim == 4
        orig_shape = query.shape
        query_ragged = query.reshape(-1, *query.shape[-2:])
        qaxes = resolve(axes=[ct.EMPTY, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=query_ragged.shape)
        page_axis = dp_page_axis(cache_view)
        kv_pages_spec = resolve(
            axes=[page_axis, ct.EMPTY, ct.KV_HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
        )
        kv_pages_spec_replicated = resolve(
            axes=[ct.EMPTY, ct.EMPTY, ct.KV_HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
        )

        if cfg is None and resolved_platform == "xla":
            cfg = UnifiedAttentionConfig(
                num_warps=8,
                num_stages=2,
                num_par_softmax_segments=4,
                seq_threshold_3d=64,
                platform="xla",
            )
        common_kwargs = dict(
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            platform=None if resolved_platform == "auto" else resolved_platform,
            cfg=cfg,
        )
        plan = prepare_ragged_paged_plan(
            mesh=self.metadata.mesh,
            kv_pages_spec=kv_pages_spec,
            page_axis=page_axis,
            context_lens=cache_metadata.context_lens,
            extra_dp_ok=True,
            mesh_axis_size_fn=mesh_axis_size,
        )
        can_use_dp_local = plan.can_use_dp_local and int(cache_metadata.pages_tables.shape[0]) % plan.page_axis_size == 0
        if can_use_dp_local:

            @jax.shard_map(  # pyright: ignore[reportUntypedFunctionDecorator]
                mesh=self.metadata.mesh,
                in_specs=(qaxes, kv_pages_spec, kv_pages_spec, Ps(), Ps(), Ps(), None, None, sinks_axis),
                out_specs=qaxes,
                check_vma=False,
            )
            def _mapped(
                local_query,
                local_key_cache,
                local_value_cache,
                full_context_lens,
                full_pages_tables,
                full_query_start_loc,
                local_alibi_slopes,
                local_qq_bias,
                local_softmax_aux,
            ):
                shard_idx = axis_index(plan.page_axis_names)
                row_start = shard_idx * jnp.int32(plan.rows_per_shard)
                local_context_lens = jax.lax.dynamic_slice_in_dim(
                    full_context_lens, row_start, plan.rows_per_shard, axis=0
                )
                local_block_tables = jax.lax.dynamic_slice_in_dim(
                    full_pages_tables, row_start, plan.rows_per_shard, axis=0
                ) - shard_idx * jnp.int32(local_key_cache.shape[0])
                local_query_start_loc = jax.lax.dynamic_slice_in_dim(
                    full_query_start_loc, row_start, plan.rows_per_shard + 1, axis=0
                )
                q_base = local_query_start_loc[0].astype(jnp.int32)
                total_tokens = jnp.int32(local_query.shape[0])
                token_ids = jnp.arange(local_query.shape[0], dtype=jnp.int32)
                query_rotated = local_query[(token_ids + q_base) % total_tokens]
                query_start_loc_rotated = (local_query_start_loc - q_base).astype(jnp.int32)
                local_output = unified_attention(
                    query_rotated.astype(self.metadata.runtime_dtype),
                    local_key_cache,
                    local_value_cache,
                    local_context_lens.astype(jnp.int32),
                    local_block_tables.astype(jnp.int32),
                    query_start_loc_rotated,
                    local_alibi_slopes,
                    local_qq_bias,
                    local_softmax_aux,
                    **common_kwargs,
                )
                local_output = jnp.where(
                    (token_ids < query_start_loc_rotated[-1])[:, None, None],
                    local_output,
                    jnp.zeros_like(local_output),
                )[(token_ids - q_base) % total_tokens]
                return dp_psum(local_output, plan.page_axis_names)

            out = _mapped(
                query_ragged,
                cache_view.key_cache,
                cache_view.value_cache,
                cache_metadata.context_lens.astype(jnp.int32),
                cache_metadata.pages_tables.astype(jnp.int32),
                cache_metadata.query_start_loc.astype(jnp.int32),
                None,
                None,
                softmax_aux,
            )
        else:
            out = unified_attention(
                query_ragged.astype(self.metadata.runtime_dtype),
                cache_view.key_cache,
                cache_view.value_cache,
                cache_metadata.context_lens.astype(jnp.int32),
                cache_metadata.pages_tables.astype(jnp.int32),
                cache_metadata.query_start_loc.astype(jnp.int32),
                None,
                None,
                softmax_aux,
                in_specs=(
                    qaxes,
                    kv_pages_spec_replicated,
                    kv_pages_spec_replicated,
                    Ps(),
                    Ps(),
                    Ps(),
                    None,
                    None,
                    sinks_axis,
                ),
                out_specs=qaxes,
                mesh=self.metadata.mesh,
                **common_kwargs,
            )

        if orig_is_4d:
            out = out.reshape(orig_shape)
        return AttentionOutput(attention_weights=None, attention_outputs=out, cache_view=cache_view)
