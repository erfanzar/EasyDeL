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

"""Dynamic Sparse Attention (DSA) top-k indexer for GLM-MoE-DSA models."""

from __future__ import annotations

import typing as tp

import jax
from eformer.pytree import auto_pytree
from ejkernel.modules import indexer_scores as ejkernel_indexer_scores  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations import topk as ejkernel_topk  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations.configs import TopKConfig  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float, Int
from spectrax import sanitize_partition_spec_for_mesh_and_shape

from easydel.layers.rotary import apply_rope_interleaved, apply_rope_split_half

from .._operation_impl import OperationImpl, OperationOutput, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._common import force_native_runtime, get_operation_config, resolve_platform
from ._mask_info import topk_selection_mask


@auto_pytree
class GlmMoeDsaIndexerOutput(OperationOutput):
    """Output container for the GLM-MoE-DSA indexer operation."""

    topk_indices: Int[Array, "batch seq topk"] | None = None
    cached_keys: Float[Array, "batch total_seq head_dim"] | None = None
    topk_mask: Bool[Array, "batch seq total_seq"] | None = None


@OperationRegistry.register
class GlmMoeDsaIndexerOp(OperationImpl):
    """Compute DSA top-k token indices with an optional indexer-local key cache."""

    impl_name = ("glm_moe_dsa_indexer", "dsa_indexer")
    requirements_name = "glm_moe_dsa_indexer"
    required_metadata = MetadataField.POSITIONS
    supported_cache = CacheType.TRANSFORMER | CacheType.HYBRID
    requires_cache_default = False

    @jax.named_scope("easydel-glm-moe-dsa-indexer-native")
    def forward_native(
        self,
        query_states: Float[Array, "batch seq n_heads head_dim"],
        key_states: Float[Array, "batch seq head_dim"],
        head_weights: Float[Array, "batch seq n_heads"],
        position_ids: Int[Array, "batch seq"],
        qk_rope_head_dim: int,
        index_topk: int,
        softmax_scale: float,
        frequencies: Float[Array, "max_seq rope_dim_x2"] | None = None,
        attention_mask: Bool[Array, "batch seq kv"] | Float[Array, "batch seq kv"] | None = None,
        cached_keys: Float[Array, "batch cached_seq head_dim"] | None = None,
        use_cache: bool = False,
        reset_cache: bool = False,
        indexer_rope_interleave: bool = False,
        *,
        precision: jax.lax.PrecisionLike = None,
        cache_positions: Array | None = None,
        key_valid_mask: Array | None = None,
        query_positions: Array | None = None,
        key_positions: Array | None = None,
        segment_ids: Array | None = None,
        key_segment_ids: Array | None = None,
        select_topk: tp.Callable[[Array, int, Array], tuple[Array, Array]] | None = None,
        compute_scores: tp.Callable[[Array, Array, Array, Array, jax.lax.PrecisionLike], Array] | None = None,
        **ignore,
    ) -> GlmMoeDsaIndexerOutput:
        """Compute DSA top-k token indices for dynamic sparse attention."""
        del ignore
        explicit_visibility = any(
            v is not None
            for v in (cache_positions, key_valid_mask, query_positions, key_positions, segment_ids, key_segment_ids)
        )
        query_states_f32 = query_states.astype(jnp.float32)
        key_states_f32 = key_states.astype(jnp.float32)

        if frequencies is not None:
            freq_array = frequencies.value if hasattr(frequencies, "value") else frequencies
            cos, sin = jnp.split(freq_array[position_ids], 2, axis=-1)
            rope_dim = min(
                int(qk_rope_head_dim),
                int(query_states_f32.shape[-1]),
                int(key_states_f32.shape[-1]),
                int(cos.shape[-1] * 2),
            )
            rope_dim -= rope_dim % 2
            if rope_dim > 0:
                cos, sin = cos[..., : rope_dim // 2], sin[..., : rope_dim // 2]
                q_pe, q_nope = query_states_f32[..., :rope_dim], query_states_f32[..., rope_dim:]
                k_pe, k_nope = key_states_f32[..., :rope_dim], key_states_f32[..., rope_dim:]
                if indexer_rope_interleave:
                    q_pe = apply_rope_interleaved(q_pe, cos[..., None, :], sin[..., None, :])
                    k_pe = apply_rope_interleaved(k_pe, cos, sin)
                else:
                    cos_full = jnp.concatenate((cos, cos), axis=-1)
                    sin_full = jnp.concatenate((sin, sin), axis=-1)
                    q_pe = apply_rope_split_half(q_pe, cos_full, sin_full, unsqueeze_dim=-2)
                    k_pe = apply_rope_split_half(k_pe, cos_full, sin_full, unsqueeze_dim=None)
                query_states_f32 = jnp.concatenate([q_pe, q_nope], axis=-1)
                key_states_f32 = jnp.concatenate([k_pe, k_nope], axis=-1)

        cached_keys_local = None if reset_cache else cached_keys
        if cache_positions is not None:
            if not use_cache or cached_keys is None or key_valid_mask is None:
                raise ValueError("cache_positions requires use_cache, preallocated cached_keys and key_valid_mask")
            batch, q_len, dim = key_states_f32.shape
            if cached_keys.shape[0] != batch or cached_keys.shape[-1] != dim:
                raise ValueError("cached_keys batch/head dimensions must match key_states")
            if cache_positions.shape != (batch, q_len):
                raise ValueError("cache_positions must have shape [batch, seq]")
            if key_valid_mask.shape != cached_keys.shape[:2]:
                raise ValueError("key_valid_mask must describe the full post-update cache capacity")
            capacity = cached_keys.shape[1]
            slots = jnp.asarray(cache_positions, dtype=jnp.int32)
            slots = jnp.where((slots >= 0) & (slots < capacity), slots, capacity)
            storage = jnp.zeros_like(cached_keys) if reset_cache else cached_keys
            all_keys = jax.vmap(lambda old, pos, new: old.at[pos].set(new, mode="drop"))(
                storage.astype(jnp.float32), slots, key_states_f32
            )
            new_cached_keys = all_keys
            if query_positions is None:
                query_positions = cache_positions
        elif use_cache:
            all_keys = (
                jnp.concatenate([cached_keys_local.astype(jnp.float32), key_states_f32], axis=1)
                if cached_keys_local is not None
                else key_states_f32
            )
            new_cached_keys = all_keys
        else:
            all_keys, new_cached_keys = key_states_f32, cached_keys_local

        scale_f32 = jnp.asarray(softmax_scale, dtype=jnp.float32)
        query_bh = jnp.swapaxes(query_states_f32, 1, 2)
        weights_bh = jnp.swapaxes(head_weights.astype(jnp.float32), 1, 2)[..., None]
        if isinstance(softmax_scale, (int, float)) and softmax_scale >= 0:
            weights_bh = weights_bh * scale_f32
        else:
            query_bh = query_bh * scale_f32
        score_fn = self._compute_scores_native if compute_scores is None else compute_scores
        index_scores = score_fn(query_bh, all_keys, weights_bh, query_states, precision)

        total_len = int(index_scores.shape[-1])
        caller_visible = None
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                attention_mask = attention_mask[:, None, :]
            q_len = int(index_scores.shape[-2])
            pad_val = True if attention_mask.dtype == jnp.bool_ else 0.0
            if attention_mask.shape[-2] == 1:
                attention_mask = jnp.broadcast_to(
                    attention_mask, (attention_mask.shape[0], q_len, attention_mask.shape[-1])
                )
            elif attention_mask.shape[-2] > q_len:
                attention_mask = attention_mask[:, :q_len, :]
            elif attention_mask.shape[-2] < q_len:
                attention_mask = jnp.pad(
                    attention_mask, ((0, 0), (0, q_len - int(attention_mask.shape[-2])), (0, 0)), constant_values=pad_val
                )
            if attention_mask.shape[-1] > total_len:
                attention_mask = attention_mask[..., :total_len]
            elif attention_mask.shape[-1] < total_len:
                attention_mask = jnp.pad(
                    attention_mask,
                    ((0, 0), (0, 0), (0, total_len - int(attention_mask.shape[-1]))),
                    constant_values=pad_val,
                )
            if attention_mask.dtype == jnp.bool_:
                caller_visible = attention_mask
                index_scores = jnp.where(attention_mask, index_scores, -jnp.inf)
            else:
                caller_visible = jnp.isfinite(attention_mask) & (attention_mask > jnp.finfo(attention_mask.dtype).min)
                index_scores = index_scores + attention_mask.astype(index_scores.dtype)

        batch, q_len = index_scores.shape[:2]
        if query_positions is None:
            query_positions = jnp.broadcast_to(total_len - q_len + jnp.arange(q_len), (batch, q_len))
        if key_positions is None:
            key_positions = jnp.broadcast_to(jnp.arange(total_len), (batch, total_len))
        if query_positions.shape != (batch, q_len) or key_positions.shape != (batch, total_len):
            raise ValueError("query_positions/key_positions must match [batch, seq]/[batch, kv]")
        visible = (key_positions[:, None, :] <= query_positions[:, :, None]) & (query_positions[:, :, None] >= 0)
        if key_valid_mask is not None:
            if key_valid_mask.shape != (batch, total_len):
                raise ValueError("key_valid_mask must match [batch, kv]")
            visible = visible & key_valid_mask[:, None, :].astype(jnp.bool_)
        if segment_ids is not None:
            if key_segment_ids is None and not use_cache:
                key_segment_ids = segment_ids
            if key_segment_ids is None:
                raise ValueError("cached segment masking requires post-update key_segment_ids")
            if segment_ids.shape != (batch, q_len) or key_segment_ids.shape != (batch, total_len):
                raise ValueError("segment_ids/key_segment_ids must match [batch, seq]/[batch, kv]")
            visible = visible & (segment_ids[:, :, None] >= 0) & (segment_ids[:, :, None] == key_segment_ids[:, None, :])
        elif key_segment_ids is not None:
            raise ValueError("key_segment_ids requires query segment_ids")
        eligible = visible & (index_scores != -jnp.inf)
        if caller_visible is not None:
            eligible = eligible & caller_visible
        index_scores = jnp.where(eligible, index_scores, -jnp.inf)

        topk = min(max(int(index_topk), 1), total_len)
        topk_values, topk_indices = (
            jax.lax.top_k(index_scores, k=topk) if select_topk is None else select_topk(index_scores, topk, query_states)
        )
        topk_mask = topk_selection_mask(index_scores, topk_values, topk_indices) & eligible
        if explicit_visibility:
            topk_indices = jnp.where(jnp.take_along_axis(eligible, topk_indices, axis=-1), topk_indices, -1)

        return GlmMoeDsaIndexerOutput(
            topk_indices=checkpoint_name(topk_indices, "indexer_topk"),
            topk_mask=checkpoint_name(topk_mask, "indexer_topk"),
            cached_keys=(
                None
                if new_cached_keys is None
                else new_cached_keys.astype(cached_keys.dtype if cache_positions is not None else key_states.dtype)
            ),
        )

    def _compute_scores_native(
        self,
        query_bh: Array,
        all_keys: Array,
        weights_bh: Array,
        query_states: Array,
        precision: jax.lax.PrecisionLike,
    ) -> Array:
        """Compute weighted-ReLU indexer scores via ejkernel's XLA ``indexer_scores``."""
        del query_states
        return ejkernel_indexer_scores(
            query_bh,
            all_keys,
            weights_bh,
            precision=precision,
            platform="xla",
            cfg=get_operation_config(self.metadata, "indexer_scores"),
        )

    def _compute_scores_tpu(
        self,
        query_bh: Array,
        all_keys: Array,
        weights_bh: Array,
        query_states: Array,
        precision: jax.lax.PrecisionLike,
    ) -> Array:
        """Compute weighted-ReLU indexer scores via ejkernel ``indexer_scores`` on TPU."""
        score_cfg = get_operation_config(self.metadata, "indexer_scores")
        platform = resolve_platform(cfg=score_cfg)
        if platform == "xla" or jax.default_backend() != "tpu" or int(query_bh.shape[-1]) % 8 != 0:
            return ejkernel_indexer_scores(
                query_bh, all_keys, weights_bh, precision=precision, platform="xla", cfg=score_cfg
            )
        ambient = jax.sharding.get_abstract_mesh()
        if not ambient.empty and ambient.manual_axes:
            auto = [n for n in ambient.axis_names if n not in ambient.manual_axes and ambient.shape[n] > 1]
            return ejkernel_indexer_scores(
                query_bh, all_keys, weights_bh, precision=precision, platform="xla" if auto else platform, cfg=score_cfg
            )
        mesh = getattr(self.metadata, "mesh", None)
        if mesh is None:
            return ejkernel_indexer_scores(
                query_bh,
                all_keys,
                weights_bh,
                precision=precision,
                platform=platform if jax.device_count() == 1 else "xla",
                cfg=score_cfg,
            )
        jax_mesh = getattr(mesh, "jax_mesh", mesh)
        if getattr(jax_mesh, "size", 1) <= 1:
            return ejkernel_indexer_scores(
                query_bh, all_keys, weights_bh, precision=precision, platform=platform, cfg=score_cfg
            )
        with mesh:
            query_spec = self.metadata.get_shardings(self.get_mode(query=query_states, BTHD=True), layout="bthd").query
        row_spec = sanitize_partition_spec_for_mesh_and_shape(
            PartitionSpec(*query_spec[:2], None),
            mesh=mesh,
            shape=(query_bh.shape[0], query_bh.shape[2], all_keys.shape[1]),
        )
        rows_b, rows_s = row_spec[0], row_spec[1]
        return ejkernel_indexer_scores(
            query_bh,
            all_keys,
            weights_bh,
            precision=precision,
            platform=platform,
            cfg=score_cfg,
            mesh=jax_mesh,
            in_specs=(
                PartitionSpec(rows_b, None, rows_s, None),
                PartitionSpec(rows_b, None, None),
                PartitionSpec(rows_b, None, rows_s, None),
            ),
            out_specs=PartitionSpec(rows_b, rows_s, None),
        )

    def _select_topk_tpu(self, index_scores: Array, topk: int, query_states: Array) -> tuple[Array, Array]:
        """Row-parallel exact top-k on TPU via ejkernel ``topk``."""
        topk_cfg = TopKConfig(platform="xla", backend="any") if force_native_runtime() else None

        def select(scores):
            return ejkernel_topk(scores, topk, cfg=topk_cfg)

        mesh = getattr(self.metadata, "mesh", None)
        if mesh is None:
            return select(index_scores)
        with mesh:
            query_spec = self.metadata.get_shardings(self.get_mode(query=query_states, BTHD=True), layout="bthd").query
        row_spec = sanitize_partition_spec_for_mesh_and_shape(
            PartitionSpec(*query_spec[:2], None), mesh=mesh, shape=index_scores.shape
        )
        return jax.shard_map(
            select,
            mesh=getattr(mesh, "jax_mesh", mesh),
            in_specs=(row_spec,),
            out_specs=(row_spec, row_spec),
            check_vma=False,
        )(index_scores)

    def forward_tpu(self, *args, **kwargs) -> GlmMoeDsaIndexerOutput:
        """TPU forward pass: ``forward_native`` with TPU indexer scoring and row-parallel top-k."""
        return self.forward_native(
            *args, select_topk=self._select_topk_tpu, compute_scores=self._compute_scores_tpu, **kwargs
        )


__all__ = ("GlmMoeDsaIndexerOp", "GlmMoeDsaIndexerOutput")
