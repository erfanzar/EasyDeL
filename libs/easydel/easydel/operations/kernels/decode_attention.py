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

"""Autoregressive single-token decode attention operation adapter."""

import jax
from ejkernel.modules import ragged_decode_attention  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float
from spectrax import common_types

from easydel.caching.transformer import TransformerMetadata
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationRegistry
from .._operation_meta import normalize_head_sinks
from ..requirements import MetadataField
from ._dense_common import BaseDenseAttentionOp
from .vanilla_attention import VanillaAttn


def _window_bounds(sliding_window: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(sliding_window, int):
        w = max(int(sliding_window) - 1, 0)
        return w, w
    return int(sliding_window[0]), int(sliding_window[1])


def _vmap_slice(arr: Array, start_k: Array, width: int, axis: int) -> Array:
    return jax.vmap(lambda row, sk: jax.lax.dynamic_slice_in_dim(row, sk, width, axis=axis), in_axes=(0, 0))(
        arr, start_k
    )


def _slice_decode_window_for_vanilla_fallback(
    key: Array,
    value: Array,
    mask_info: MaskInfo | None,
    cache_metadata: TransformerMetadata,
    sliding_window: int | tuple[int, int] | None,
) -> tuple[Array, Array, MaskInfo | None]:
    """Slice contiguous cached KV and mask to the live per-request sliding window."""
    if sliding_window is None:
        return key, value, mask_info
    if mask_info is not None and (
        mask_info.kv_positions is not None or mask_info.q_positions is not None or mask_info.sliding_window_baked_in
    ):
        return key, value, mask_info

    left_w, right_w = _window_bounds(sliding_window)
    kv_len = int(key.shape[1])
    if kv_len <= 0:
        return key, value, mask_info

    width = min(left_w + right_w + 1, kv_len)
    current_rows = jnp.maximum(jnp.asarray(cache_metadata.indexes, dtype=jnp.int32).reshape(-1) - 1, 0)
    start_k = jnp.clip(current_rows - left_w, 0, jnp.maximum(kv_len - width, 0))
    key = _vmap_slice(key, start_k, width, axis=0)
    value = _vmap_slice(value, start_k, width, axis=0)

    if mask_info is None or mask_info.attention_mask is None:
        return key, value, mask_info
    attention_mask = mask_info.attention_mask
    if attention_mask.ndim != 4 or attention_mask.shape[-1] != kv_len:
        return key, value, mask_info

    replace_kwargs: dict[str, object] = {
        "attention_mask": _vmap_slice(attention_mask, start_k, width, axis=2),
        "sliding_window_baked_in": True,
    }
    kv_seg = mask_info.kv_segment_ids
    if kv_seg is not None and kv_seg.shape[-1] == kv_len and kv_seg.ndim in (2, 3):
        replace_kwargs["kv_segment_ids"] = _vmap_slice(kv_seg, start_k, width, axis=kv_seg.ndim - 2)
    return key, value, mask_info.replace(**replace_kwargs)


def _decode_validity_mask(
    kv_len: int, cache_metadata, sliding_window, mask_info: MaskInfo | None = None
) -> jax.Array | None:
    """Compute absolute-coordinate decode validity ``(B, 1, 1, kv_len)`` for the vanilla fallback."""
    indexes = getattr(cache_metadata, "indexes", None)
    if indexes is None:
        return None
    kv_positions = None if mask_info is None else mask_info.kv_positions
    if kv_positions is None and mask_info is not None and mask_info.sliding_window_baked_in:
        return None
    indexes = jnp.asarray(indexes, jnp.int32).reshape(-1, 1)
    kv_idx = (
        jnp.arange(kv_len, dtype=jnp.int32)[None, :]
        if kv_positions is None
        else jnp.asarray(kv_positions, jnp.int32).reshape(-1, kv_len)
    )
    valid = (kv_idx >= 0) & (kv_idx < indexes)
    starts = getattr(cache_metadata, "starts", None)
    if starts is not None:
        valid = valid & (kv_idx >= jnp.asarray(starts, jnp.int32).reshape(-1, 1))
    if sliding_window is not None:
        left, right = _window_bounds(sliding_window)
        q_positions = None if mask_info is None else mask_info.q_positions
        q_pos = (
            jnp.maximum(indexes - 1, 0) if q_positions is None else jnp.asarray(q_positions, jnp.int32).reshape(-1, 1)
        )
        valid = valid & (kv_idx >= q_pos - left) & (kv_idx <= q_pos + right)
    return valid[:, None, None, :]


@OperationRegistry.register
class AutoRegressiveDecodeAttn(BaseDenseAttentionOp):
    """Single-token autoregressive decode attention registered as ``"autoregressive_decodeattn"``."""

    impl_name = "autoregressive_decodeattn"
    requirements_name = "autoregressive_decode"
    required_metadata = MetadataField.basic() | MetadataField.CONTEXT_LENS

    @jax.named_scope("easydel-autoregressive_decodeattn")
    def forward_native(
        self,
        query: Float[Array, "batch 1 num_q_heads head_dim"],
        key: Float[Array, "batch kv_seq_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_seq_len num_kv_heads head_dim"],
        cache_metadata: TransformerMetadata,
        softmax_scale: float | None = None,
        sliding_window: tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa: F821
        **ignores,
    ) -> AttentionOutput:
        """Execute autoregressive single-token decode via ``ragged_decode_attention`` or exact vanilla fallback."""

        def _vanilla_fallback() -> AttentionOutput:
            fb_ignores = dict(ignores)
            mask_info = fb_ignores.pop("mask_info", None)
            fb_ignores.pop("causal", None)
            if mask_info is None and fb_ignores.get("bias") is None and fb_ignores.get("init_bias") is not None:
                fb_ignores["bias"] = fb_ignores.pop("init_bias")()
            validity = _decode_validity_mask(key.shape[1], cache_metadata, sliding_window, mask_info=mask_info)
            if validity is not None:
                if mask_info is None:
                    mask_info = MaskInfo(_attention_mask=validity)
                else:
                    existing = jnp.asarray(mask_info.get_or_compute_attention_mask(dtype=jnp.bool_), bool)
                    kv_len = key.shape[1]
                    if existing.ndim == 2:
                        existing = existing[:, None, None, :]
                    elif existing.ndim == 3:
                        existing = existing[:, None, :, :]
                    if existing.ndim == 4 and existing.shape[-1] < kv_len:
                        existing = jnp.pad(
                            existing, ((0, 0), (0, 0), (0, 0), (0, kv_len - existing.shape[-1])), constant_values=True
                        )
                    elif existing.ndim == 4 and existing.shape[-1] > kv_len:
                        existing = existing[..., :kv_len]
                    mask_info = (
                        mask_info.replace(attention_mask=existing & validity)
                        if existing.ndim == 4
                        else MaskInfo(_attention_mask=validity)
                    )
            fb_key, fb_value, mask_info = _slice_decode_window_for_vanilla_fallback(
                key=key,
                value=value,
                mask_info=mask_info,
                cache_metadata=cache_metadata,
                sliding_window=None if fb_ignores.get("bias") is not None else sliding_window,
            )
            return VanillaAttn(self.metadata)(
                query=query,
                key=fb_key,
                value=fb_value,
                mask_info=mask_info,
                cache_metadata=cache_metadata,
                softmax_scale=softmax_scale,
                sliding_window=None,
                logits_soft_cap=logits_soft_cap,
                softmax_aux=softmax_aux,
                causal=False,
                **fb_ignores,
            )

        if (
            jax.default_backend() != "gpu"
            or ignores.get("mask_info") is not None
            or ignores.get("bias") is not None
            or ignores.get("init_bias") is not None
            or not ignores.get("normalize_output", True)
            or ignores.get("dropout_prob", 0.0) > 0.0
        ):
            return _vanilla_fallback()

        model_mode = self.get_mode(query=query, BTHD=True)
        if model_mode != common_types.MODE_DECODE:
            raise ValueError("AutoRegressiveDecodeAttn requires decode mode")

        softmax_aux, per_head_sinks = normalize_head_sinks(
            softmax_aux,
            num_q_heads=query.shape[2],
            num_kv_heads=key.shape[2],
            per_head_2d=True,
            disambiguate_shared=False,
        )
        if per_head_sinks and query.shape[2] != key.shape[2]:
            return _vanilla_fallback()

        shardings = self.metadata.get_shardings(
            model_mode, layout="bthd", softmax_aux=softmax_aux, num_q_heads=query.shape[2], num_kv_heads=key.shape[2]
        )
        views_sharding = Ps(shardings.query[0])
        query_squeezed = query[:, -1, :, :]
        starts_flat = cache_metadata.starts.reshape(-1)
        indexes_flat = cache_metadata.indexes.reshape(-1)

        query_sharding = self.create_stable_sharding(
            shardings.query3d, dep=query_squeezed, tensor=query_squeezed, preserved_indices=[0, 1]
        )
        key, value = self.expand_kv_heads_for_shard(
            key, value, head_axis=2, query_sharding=query_sharding, query_head_axis=1, num_q_heads=query.shape[2]
        )
        key_sharding = self.create_stable_sharding(shardings.key, dep=key, tensor=key, preserved_indices=[0, 2])
        value_sharding = self.create_stable_sharding(shardings.value, dep=value, tensor=value, preserved_indices=[0, 2])
        starts_sharding = self.create_stable_sharding(
            views_sharding, dep=starts_flat, tensor=starts_flat, preserved_indices=[0]
        )
        indexes_sharding = self.create_stable_sharding(
            views_sharding, dep=indexes_flat, tensor=indexes_flat, preserved_indices=[0]
        )
        aux_spec = (
            Ps(*([None] * softmax_aux.ndim))
            if (softmax_aux is not None and not per_head_sinks)
            else shardings.softmax_aux
        )
        softmax_aux_sharding = self.create_stable_sharding(aux_spec, dep=softmax_aux, tensor=softmax_aux)
        output_sharding = self.create_stable_sharding(shardings.query3d, tensor=query_squeezed, preserved_indices=[0, 1])

        if sliding_window is not None and isinstance(sliding_window, int):
            sliding_window = _window_bounds(sliding_window)

        attn_output = ragged_decode_attention(
            query_squeezed,
            key,
            value,
            starts_flat,
            indexes_flat,
            softmax_aux,
            softmax_scale=softmax_scale if softmax_scale is not None else query.shape[-1] ** -0.5,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            platform="xla" if check_bool_flag("FORCE_NATIVE_RUNTIME", False) else None,
            mesh=self.metadata.mesh,
            in_specs=(
                query_sharding,
                key_sharding,
                value_sharding,
                starts_sharding,
                indexes_sharding,
                softmax_aux_sharding,
            ),
            out_specs=output_sharding,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=jnp.expand_dims(attn_output, 1))
