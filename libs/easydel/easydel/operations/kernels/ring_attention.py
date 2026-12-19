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

"""Ring Attention operation adapters over eJKernel ``ring_attention``."""

import jax
from ejkernel.modules import ring_attention  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array, Float

from easydel.caching import RaggedPagesCacheView, TransformerCacheView, UnifiedAttentionCacheView
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationCapabilities, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._dense_common import BaseDenseAttentionOp
from ._mask_info import constrain_mask_info_to_qkv_specs


def _resolve_contraction_precision(precision: jax.lax.PrecisionLike | None) -> jax.lax.PrecisionLike:
    """Resolve contraction precision, honoring ambient ``jax_default_matmul_precision`` when ``None``."""
    if precision is not None:
        return precision
    ambient = jax.config.jax_default_matmul_precision
    if ambient is None:
        return jax.lax.Precision.DEFAULT
    try:
        return jax.lax.Precision(ambient)
    except ValueError:
        return ambient


@OperationRegistry.register
class RingAttn(BaseDenseAttentionOp):
    """Ring Attention adapter registered under ``"ring"``."""

    impl_name = "ring"
    required_metadata = MetadataField.basic()
    optional_metadata = (
        MetadataField.CONTEXT_LENS
        | MetadataField.QUERY_START_LOC
        | MetadataField.PAGES_TABLES
        | MetadataField.SLOT_MAPPING
        | MetadataField.REQUEST_DISTRIBUTION
    )
    supported_cache = CacheType.TRANSFORMER | CacheType.HYBRID | CacheType.RAGGED_PAGES
    cache_view_class = TransformerCacheView
    capabilities = OperationCapabilities(preserves_none_precision=True)

    @jax.named_scope("easydel-ringimpl")
    def forward_native(
        self,
        query: Float[Array, "batch seq_len_q num_heads head_dim"],
        key: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        value: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa: F821
        mask_info: MaskInfo | None = None,
        logits_soft_cap: float | None = None,
        softmax_scale: float | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        causal: bool = True,
        fused_backward: bool = False,
        **ignore,
    ) -> AttentionOutput:
        """Compute attention using ``ejkernel.modules.ring_attention``."""
        cache_view = ignore.pop("cache_view", None)
        cache_metadata = ignore.pop("cache_metadata", None)
        if isinstance(cache_view, (RaggedPagesCacheView, UnifiedAttentionCacheView)):
            return OperationRegistry.create("paged_attention_reference", self.metadata)(
                query=query,
                key=key,
                value=value,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                dense_impl="ring",
                softmax_aux=softmax_aux,
                mask_info=mask_info,
                logits_soft_cap=logits_soft_cap,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                causal=causal,
                **ignore,
            )
        if not (query.shape[-1] == key.shape[-1] == value.shape[-1]):
            return OperationRegistry.create("vanilla", self.metadata)(
                query=query,
                key=key,
                value=value,
                softmax_aux=softmax_aux,
                mask_info=mask_info,
                logits_soft_cap=logits_soft_cap,
                sliding_window=sliding_window,
                softmax_scale=softmax_scale,
                fused_backward=fused_backward,
                causal=causal,
                **ignore,
            )

        pairwise_mask = None if mask_info is None else getattr(mask_info, "_attention_mask", None)
        plan = self.prepare_dense_attention(
            query,
            key,
            value,
            layout="bthd",
            softmax_scale=softmax_scale,
            causal=causal,
            softmax_aux=softmax_aux,
            mask_info=mask_info,
            qkv_mni_sharding=True,
            per_head_2d_sinks=True,
            disambiguate_shared_sinks=False,
            allow_sp=True,
            sp_eligibility_fn=lambda *_: True,
            constrain_mask=False,
        )
        q_seq_axis = (
            plan.query_sharding[1] if (plan.query_sharding is not None and len(plan.query_sharding) > 1) else None
        )
        kv_preserved = [0, 1, 2] if q_seq_axis is not None else [0, 2]
        key_sharding = self.create_stable_sharding(
            plan.shardings.key, dep=plan.key, tensor=plan.key, preserved_indices=kv_preserved
        )
        value_sharding = self.create_stable_sharding(
            plan.shardings.value, dep=plan.value, tensor=plan.value, preserved_indices=kv_preserved
        )

        dense_bias = ignore.get("bias")
        eff_mask_info = plan.mask_info
        if pairwise_mask is not None:
            if pairwise_mask.ndim == 2:
                pairwise_mask = pairwise_mask[:, None, None, :]
            elif pairwise_mask.ndim == 3:
                pairwise_mask = pairwise_mask[:, None, :, :]
            pairwise_mask = pairwise_mask[..., : plan.query.shape[1], : plan.key.shape[1]].astype(jnp.bool_)
            mask_bias = jnp.where(pairwise_mask, 0.0, -jnp.inf)
            dense_bias = mask_bias if dense_bias is None else jnp.where(pairwise_mask, dense_bias, mask_bias)
            q_seg = getattr(eff_mask_info, "_q_segment_ids", None)
            kv_seg = getattr(eff_mask_info, "_kv_segment_ids", None)
            eff_mask_info = eff_mask_info.replace(
                _attention_mask=None,
                q_segment_ids=q_seg if q_seg is not None else jnp.zeros(plan.query.shape[:2], dtype=jnp.int32),
                kv_segment_ids=kv_seg if kv_seg is not None else jnp.zeros(plan.key.shape[:2], dtype=jnp.int32),
            )
        causal_computed = False if (eff_mask_info is not None and eff_mask_info.causal_mask_baked_in) else plan.causal
        if eff_mask_info is not None and eff_mask_info.sliding_window_baked_in:
            sliding_window = None

        bias_spec = getattr(plan.shardings, "bias", None)
        if dense_bias is not None:
            dense_bias = jnp.broadcast_to(
                dense_bias, (plan.query.shape[0], plan.query.shape[2], plan.query.shape[1], plan.key.shape[1])
            )
            if plan.query_sharding is not None:
                q_axes = (*tuple(plan.query_sharding), None, None, None, None)[:4]
                bias_spec = jax.sharding.PartitionSpec(q_axes[0], q_axes[2], q_axes[1], None)
        bias_sharding = self.create_stable_sharding(
            bias_spec, dep=dense_bias, tensor=dense_bias, preserved_indices=[0, 1, 2]
        )
        eff_mask_info = constrain_mask_info_to_qkv_specs(
            eff_mask_info,
            mesh=self.metadata.mesh,
            query_spec=plan.query_sharding,
            key_spec=key_sharding,
            layout="bthd",
        )

        outputs = ring_attention(
            plan.query,
            plan.key,
            plan.value,
            plan.softmax_aux,
            dense_bias,
            axis_name=self.metadata.sequence_axis_name if q_seq_axis is not None else None,
            mask_info=eff_mask_info,
            logits_soft_cap=logits_soft_cap,
            softmax_scale=plan.softmax_scale,
            sliding_window=sliding_window,
            causal=causal_computed,
            fused_backward=fused_backward,
            precision=_resolve_contraction_precision(ignore.get("precision")),
            cfg=self.metadata.get_operation_config("ring"),
            platform=(
                "xla"
                if (check_bool_flag("FORCE_NATIVE_RUNTIME", False) or plan.per_head_sinks or dense_bias is not None)
                else None
            ),
            mesh=self.metadata.mesh,
            in_specs=(
                plan.query_sharding,
                key_sharding,
                value_sharding,
                plan.softmax_aux_sharding,
                bias_sharding,
            ),
            out_specs=plan.output_sharding,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=outputs)


@OperationRegistry.register
class RingPagedAttn(RingAttn):
    """Ring serving adapter with paged allocation and continuous-batch metadata."""

    impl_name = "ring_paged"
    required_metadata = (
        MetadataField.basic() | MetadataField.CONTEXT_LENS | MetadataField.QUERY_START_LOC | MetadataField.PAGES_TABLES
    )
    optional_metadata = MetadataField.SLOT_MAPPING | MetadataField.REQUEST_DISTRIBUTION
    supported_cache = CacheType.RAGGED_PAGES
    preferred_cache = CacheType.RAGGED_PAGES
    cache_view_class = RaggedPagesCacheView
