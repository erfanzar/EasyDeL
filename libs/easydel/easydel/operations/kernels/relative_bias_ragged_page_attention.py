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

"""EasyDeL operation adapter for Relative-Bias + Per-Token-Sink Ragged Paged Attention."""

from __future__ import annotations

from functools import partial

import jax
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    RelativeBiasRaggedPageAttentionConfig,
    reduce_sinks_to_heads,
    relative_bias_ragged_page_attention,
)
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float
from spectrax import common_types as ct

from easydel.axis import ATTN_DP
from easydel.caching import ParallelHybridCacheView, RaggedPagesCacheView, RaggedPagesMetadata
from easydel.infra.sharding import resolve_stage_mesh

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


def _expand_per_token_heads(aux: Array, num_q_heads: int, num_model_kv_heads: int) -> Array:
    """Expand ``[T, H]`` per-token sinks to ``[T, num_q_heads]`` fp32 for head-sharded execution."""
    h = int(aux.shape[1])
    aux_f32 = aux.astype(jnp.float32)
    if h == num_q_heads:
        return aux_f32
    if h == 1:
        return jnp.broadcast_to(aux_f32, (aux_f32.shape[0], num_q_heads))
    if h == num_model_kv_heads and num_q_heads % num_model_kv_heads == 0:
        return jnp.repeat(aux_f32, num_q_heads // num_model_kv_heads, axis=1)
    raise ValueError(
        f"Per-token softmax_aux head dim must be 1, num_kv_heads ({num_model_kv_heads}), "
        f"or num_q_heads ({num_q_heads}); got shape {aux.shape}."
    )


def _normalize_adapter_sinks(
    softmax_aux: Array | None,
    *,
    total_tokens: int,
    num_q_heads: int,
    num_model_kv_heads: int,
    is_4d: bool,
) -> tuple[Array | None, bool]:
    """Normalize optional ``softmax_aux`` to either ``[T, Hq]`` (per-token) or ``[Hq]`` (static) fp32."""
    if softmax_aux is None:
        return None, False
    if is_4d:
        if softmax_aux.ndim == 3:
            return _expand_per_token_heads(
                softmax_aux.reshape(total_tokens, softmax_aux.shape[-1]), num_q_heads, num_model_kv_heads
            ), True
        if softmax_aux.ndim == 4:
            reduced = jax.scipy.special.logsumexp(
                softmax_aux.reshape(total_tokens, softmax_aux.shape[-2], softmax_aux.shape[-1]).astype(jnp.float32),
                axis=-1,
            )
            return _expand_per_token_heads(reduced, num_q_heads, num_model_kv_heads), True
        return reduce_sinks_to_heads(softmax_aux, num_q_heads, num_model_kv_heads), False
    if softmax_aux.ndim == 3:
        if int(softmax_aux.shape[0]) != total_tokens:
            raise ValueError(
                f"3-D per-token softmax_aux leading dim ({softmax_aux.shape[0]}) must match "
                f"total_tokens ({total_tokens})."
            )
        reduced = jax.scipy.special.logsumexp(softmax_aux.astype(jnp.float32), axis=-1)
        return _expand_per_token_heads(reduced, num_q_heads, num_model_kv_heads), True
    if (
        softmax_aux.ndim == 2
        and int(softmax_aux.shape[0]) == total_tokens
        and int(softmax_aux.shape[1]) in (num_q_heads, num_model_kv_heads, 1)
    ):
        return _expand_per_token_heads(softmax_aux, num_q_heads, num_model_kv_heads), True
    return reduce_sinks_to_heads(softmax_aux, num_q_heads, num_model_kv_heads), False


@OperationRegistry.register
class RelativeBiasRaggedPageAttn(BaseRaggedPagedAttn):
    """Ragged Paged Attention with bounded low-rank relative position bias and per-token sinks."""

    impl_name = "relative_bias_ragged_page_attention"
    required_metadata = RAGGED_V3_METADATA
    supported_cache = CacheType.RAGGED_PAGES | CacheType.HYBRID
    cache_view_class = RaggedPagesCacheView

    @jax.named_scope("easydel-relative-bias-ragged-page-attention")
    def forward_native(
        self,
        query: Float[Array, "total_tokens num_q_heads head_dim"],
        key: Float[Array, "total_tokens num_kv_heads head_dim"],
        value: Float[Array, "total_tokens num_kv_heads head_dim"],
        cache_view: RaggedPagesCacheView | ParallelHybridCacheView,
        cache_metadata: RaggedPagesMetadata,
        rel_states: Float[Array, "total_tokens num_q_heads d_rel"] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        softmax_scale: float | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        q_scale: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        vmem_limit_bytes: int | None = None,
        platform: str | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Execute relative-bias ragged paged attention over ragged 3-D tensors."""
        del ignore
        if (rel_states is None) != (rel_proj is None):
            raise ValueError("rel_states and rel_proj must either both be provided or both be None.")

        if isinstance(sliding_window, tuple):
            sliding_window = int(sliding_window[0]) + 1
        elif sliding_window is not None:
            sliding_window = int(sliding_window)

        orig_wrapper, kv_view = unwrap_ragged_view(cache_view, "RelativeBiasRaggedPageAttn")
        meta = resolve_layer_ragged_metadata(cache_metadata, kv_view, "RelativeBiasRaggedPageAttn")

        kv_pages = kv_view.kv_pages
        num_q_heads, num_model_kv_heads = int(query.shape[1]), int(key.shape[1])
        key, value = repeat_kv_heads_to_cache_width(key, value, kv_view)
        key, value = cast_kv_to_cache_dtype(key, value, kv_pages)

        mesh = resolve_stage_mesh(self.metadata.mesh)
        resolve = runtime_sharding_resolver(self.metadata, kv_view).resolve
        request_distribution = resolve_distribution(meta)

        use_rank_major_dp = getattr(request_distribution, "ndim", 0) == 2
        page_axis = dp_page_axis(kv_view)
        kv_token_axis = kv_axis(kv_view, ct.KV_HEAD)
        kv_page_axis = kv_axis(kv_view, ct.HEAD)
        q_token_axis = ATTN_DP if use_rank_major_dp else ct.EMPTY

        norm_aux, aux_is_per_token = _normalize_adapter_sinks(
            softmax_aux,
            total_tokens=int(query.shape[0]),
            num_q_heads=num_q_heads,
            num_model_kv_heads=num_model_kv_heads,
            is_4d=False,
        )
        sinks_spec = (
            None
            if norm_aux is None
            else resolve(
                axes=[q_token_axis, ct.HEAD] if aux_is_per_token else [ct.HEAD],
                mode=ct.MODE_PREFILL,
                shape=norm_aux.shape,
            )
        )

        qaxes = resolve(axes=[q_token_axis, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=query.shape)
        kvaxes = resolve(axes=[q_token_axis, kv_token_axis, ct.EMPTY], mode=ct.MODE_PREFILL, shape=key.shape)
        kv_pages_spec = resolve(
            axes=[page_axis, ct.EMPTY, kv_page_axis, ct.EMPTY, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
        )
        kv_pages_spec_rep = resolve(
            axes=[ct.EMPTY, ct.EMPTY, kv_page_axis, ct.EMPTY, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
        )
        rel_states_spec = (
            resolve(axes=[q_token_axis, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=rel_states.shape)
            if rel_states is not None
            else None
        )
        rel_proj_spec = Ps() if rel_proj is not None else None

        resolved_platform = resolve_ragged_platform(self.metadata, self.get_impl_name(), platform)
        raw_cfg = self.metadata.get_operation_config("relative_bias_ragged_page_attention")
        op_cfg = raw_cfg if isinstance(raw_cfg, RelativeBiasRaggedPageAttentionConfig) else None
        if not self.autotune and op_cfg is None:
            rpa_default = default_tpu_rpa_v3_cfg(
                None,
                query=query,
                key=key,
                kv_pages=kv_pages,
                context_lens=meta.context_lens,
                pages_tables=meta.pages_tables,
            )
            if rpa_default is not None:
                op_cfg = RelativeBiasRaggedPageAttentionConfig(
                    chunk_prefill_size=rpa_default.chunk_prefill_size,
                    num_kv_pages_per_block=rpa_default.num_kv_pages_per_block,
                    num_queries_per_block=rpa_default.num_queries_per_block,
                    vmem_limit_bytes=vmem_limit_bytes,
                    platform=resolved_platform,
                    backend="any",
                )

        common_kwargs = dict(
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            vmem_limit_bytes=vmem_limit_bytes,
            cfg=op_cfg,
            platform=resolved_platform,
        )
        plan = prepare_ragged_paged_plan(
            mesh=mesh,
            kv_pages_spec=kv_pages_spec,
            page_axis=page_axis,
            context_lens=meta.context_lens,
            use_rank_major_dp=use_rank_major_dp,
            op_label="relative-bias ragged attention",
        )
        if plan.can_use_dp_local:
            max_pages_per_req = int(meta.pages_tables.shape[1])

            @partial(
                jax.shard_map,
                mesh=mesh,
                in_specs=(
                    qaxes,
                    kvaxes,
                    kvaxes,
                    kv_pages_spec,
                    Ps(),
                    Ps(),
                    Ps(),
                    Ps(),
                    rel_states_spec,
                    rel_proj_spec,
                    sinks_spec,
                ),
                out_specs=(qaxes, kv_pages_spec),
                check_vma=False,
            )
            def _mapped(
                local_q,
                local_k,
                local_v,
                shard_pages,
                full_lens,
                full_tables,
                full_qsl,
                full_dist,
                local_rel_states,
                local_rel_proj,
                local_aux,
            ):
                _, _, shard_lens, shard_bt, shard_qsl, shard_dist = slice_dp_local_ragged_batch(
                    plan.page_axis_names,
                    full_lens,
                    full_tables,
                    full_qsl,
                    full_dist,
                    rows_per_shard=plan.rows_per_shard,
                    max_pages_per_req=max_pages_per_req,
                    local_num_pages=jnp.int32(shard_pages.shape[0]),
                    use_rank_major_dp=use_rank_major_dp,
                )
                local_out, updated_pages = relative_bias_ragged_page_attention(
                    local_q,
                    local_k,
                    local_v,
                    shard_pages,
                    shard_lens,
                    shard_bt,
                    shard_qsl,
                    tpu_mixed_request_distribution(shard_dist, op_cfg),
                    local_rel_states,
                    local_rel_proj,
                    local_aux,
                    **common_kwargs,
                )
                if use_rank_major_dp:
                    return local_out, updated_pages
                out_full = reduce_dp_local_tokens(
                    local_out,
                    shard_qsl,
                    shard_dist[2],
                    rows_per_shard=plan.rows_per_shard,
                    page_axis_names=plan.page_axis_names,
                )
                return out_full, updated_pages

            output, updated_kv_pages = _mapped(
                query,
                key,
                value,
                kv_pages,
                meta.context_lens,
                meta.pages_tables,
                meta.query_start_loc,
                request_distribution,
                rel_states,
                rel_proj,
                norm_aux,
            )
        else:
            output, updated_kv_pages = relative_bias_ragged_page_attention(
                query,
                key,
                value,
                kv_pages,
                meta.context_lens,
                meta.pages_tables.reshape(-1),
                meta.query_start_loc,
                tpu_mixed_request_distribution(request_distribution, op_cfg),
                rel_states,
                rel_proj,
                norm_aux,
                mesh=mesh,
                in_specs=(
                    qaxes,
                    kvaxes,
                    kvaxes,
                    kv_pages_spec_rep,
                    Ps(),
                    Ps(),
                    Ps(),
                    Ps(),
                    rel_states_spec,
                    rel_proj_spec,
                    sinks_spec,
                ),
                out_specs=(qaxes, kv_pages_spec_rep),
                **common_kwargs,
            )

        updated_view = kv_view.replace(kv_pages=updated_kv_pages)
        returned_view = orig_wrapper.replace(transformer=updated_view) if orig_wrapper is not None else updated_view
        return AttentionOutput(attention_weights=None, attention_outputs=output, cache_view=returned_view)

    def __call__(
        self,
        query: Float[Array, "..."],
        key: Float[Array, "..."],
        value: Float[Array, "..."],
        cache_view: RaggedPagesCacheView | ParallelHybridCacheView,
        cache_metadata: RaggedPagesMetadata,
        rel_states: Float[Array, "..."] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        softmax_scale: float | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        q_scale: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        vmem_limit_bytes: int | None = None,
        platform: str | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Accept either 3-D ragged ``[T, H, D]`` or 4-D packed ``[B, T, H, D]`` inputs."""
        is_4d = query.ndim == 4
        orig_shape = query.shape
        q_3d = query.reshape(-1, *query.shape[-2:]) if is_4d else query
        k_3d = key.reshape(-1, *key.shape[-2:]) if key.ndim == 4 else key
        v_3d = value.reshape(-1, *value.shape[-2:]) if value.ndim == 4 else value
        rs_3d = (
            rel_states.reshape(-1, *rel_states.shape[-2:])
            if (rel_states is not None and rel_states.ndim == 4)
            else rel_states
        )
        aux_norm = softmax_aux
        if is_4d and softmax_aux is not None:
            aux_norm, _ = _normalize_adapter_sinks(
                softmax_aux,
                total_tokens=int(q_3d.shape[0]),
                num_q_heads=int(q_3d.shape[1]),
                num_model_kv_heads=int(k_3d.shape[1]),
                is_4d=True,
            )
        out = super().__call__(
            query=q_3d,
            key=k_3d,
            value=v_3d,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            rel_states=rs_3d,
            rel_proj=rel_proj,
            softmax_aux=aux_norm,
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            vmem_limit_bytes=vmem_limit_bytes,
            platform=platform,
            **ignore,
        )
        if is_4d:
            out.attention_outputs = out.attention_outputs.reshape(orig_shape)
        return out


__all__ = ("RelativeBiasRaggedPageAttn",)
