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

"""Vanilla reference attention operation adapter."""

import math
import typing as tp

import jax
from ejkernel.modules import attention  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax import random as jr
from jaxtyping import Array, Float, PRNGKeyArray
from spectrax import common_types, with_sharding_constraint

from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationCapabilities, OperationRegistry
from ._dense_common import BaseDenseAttentionOp, match_segment_length, positions_or_range, segment_ids_2d


@OperationRegistry.register
class VanillaAttn(BaseDenseAttentionOp):
    """Standard JAX reference attention registered under ``"vanilla"``."""

    impl_name = "vanilla"
    capabilities = OperationCapabilities(
        accepts_return_attention_weights=True,
        preserves_none_precision=True,
        requires_sdpa_for_multihost_varlen=True,
        supports_prefix_shared=True,
        supports_prefix_shared_grouped=True,
    )

    @jax.named_scope("easydel-vanillaimpl-native-xla")
    def forward_native(
        self,
        query: Float[Array, "batch seq_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads head_dim"],
        mask_info: MaskInfo | None = None,
        bias: Float[Array, "batch num_heads seq_len kv_len"] | None = None,
        init_bias: tp.Callable[[], Float[Array, "batch num_heads seq_len kv_len"]] | None = None,
        deterministic: bool = True,
        dropout_rng: PRNGKeyArray | None = None,
        softmax_aux: Float[Array, "num_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa: F821
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        dropout_prob: float = 0.0,
        causal: bool = False,
        sliding_window: int | tuple[int, int] | None = None,
        precision: jax.lax.PrecisionLike = None,
        compute_dtype: jnp.dtype | None = None,
        normalize_output: bool = True,
        **ignore,
    ) -> AttentionOutput:
        """Compute reference multi-head attention with float32 softmax promotion."""
        del ignore
        if logits_soft_cap == 0.0:
            logits_soft_cap = None
        mesh = self.metadata.mesh
        if mesh is None:
            raise ValueError("VanillaAttn requires a mesh to be set on metadata")
        with mesh:
            model_mode = self.get_mode(query=query, BTHD=True)
            shardings = self.metadata.get_shardings(model_mode, layout="bthd")
            bias_computed = init_bias() if (mask_info is None and bias is None and init_bias is not None) else bias

            query = with_sharding_constraint(arr=query, sharding=shardings.query, mesh=mesh)
            key = with_sharding_constraint(arr=key, sharding=shardings.key, mesh=mesh)
            value = with_sharding_constraint(arr=value, sharding=shardings.value, mesh=mesh)
            bias = (
                with_sharding_constraint(arr=bias_computed, sharding=shardings.bias, mesh=mesh)
                if bias_computed is not None
                else None
            )

            runtime_dtype = compute_dtype if compute_dtype is not None else self.metadata.runtime_dtype
            softmax_dtype = jnp.promote_types(
                self.metadata.runtime_softmax_dtype or runtime_dtype or query.dtype, jnp.float32
            )
            causal_computed = causal and model_mode != common_types.MODE_DECODE
            if mask_info is not None and getattr(mask_info, "causal_mask_baked_in", False):
                causal_computed = False

            if (
                self._can_use_segmented_attention(mask_info)
                or not normalize_output
                or (dropout_prob > 0.0 and not deterministic)
                or (softmax_aux is not None and softmax_aux.ndim == 4)
            ):
                outputs, weights = self._forward_segmented(
                    query=query,
                    key=key,
                    value=value,
                    mask_info=mask_info if mask_info is not None else MaskInfo(),
                    bias=bias,
                    deterministic=deterministic,
                    dropout_rng=dropout_rng,
                    softmax_aux=softmax_aux,
                    softmax_scale=softmax_scale,
                    logits_soft_cap=logits_soft_cap,
                    dropout_prob=dropout_prob,
                    causal=causal_computed,
                    sliding_window=sliding_window,
                    runtime_dtype=runtime_dtype,
                    softmax_dtype=softmax_dtype,
                    precision=precision,
                    normalize_output=normalize_output,
                )
                return AttentionOutput(
                    attention_weights=weights,
                    attention_outputs=with_sharding_constraint(arr=outputs, sharding=shardings.output, mesh=mesh),
                )

            if mask_info is not None:
                attention_mask = mask_info.attention_mask
                if attention_mask is not None and attention_mask.ndim == 4:
                    q_len, kv_len = query.shape[1], key.shape[1]
                    if attention_mask.shape[-2] != q_len or attention_mask.shape[-1] != kv_len:
                        mask_info = MaskInfo(_attention_mask=attention_mask[..., :q_len, :kv_len])

            effective_precision = (
                jax.lax.Precision.DEFAULT
                if precision is None and check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                else precision
            )
            attn_result = attention(
                query,
                key,
                value,
                bias,
                dropout_rng,
                softmax_aux,
                mask_info=mask_info,
                deterministic=deterministic,
                dropout_prob=dropout_prob,
                dtype=runtime_dtype,
                sliding_window=sliding_window,
                softmax_dtype=softmax_dtype,
                softmax_scale=softmax_scale,
                init_bias=None,
                causal=causal_computed,
                logits_soft_cap=logits_soft_cap,
                precision=effective_precision,
            )
            outputs, weights = attn_result if isinstance(attn_result, tuple) else (attn_result, None)
            return AttentionOutput(
                attention_weights=weights,
                attention_outputs=with_sharding_constraint(arr=outputs, sharding=shardings.output, mesh=mesh),
            )

    @staticmethod
    def _can_use_segmented_attention(mask_info: MaskInfo | None) -> bool:
        if mask_info is None or getattr(mask_info, "_attention_mask", None) is not None:
            return False
        return (
            getattr(mask_info, "_q_segment_ids", None) is not None
            or getattr(mask_info, "_kv_segment_ids", None) is not None
        )

    def _forward_segmented(
        self,
        query: Array,
        key: Array,
        value: Array,
        mask_info: MaskInfo,
        bias: Array | None,
        deterministic: bool,
        dropout_rng: PRNGKeyArray | None,
        softmax_aux: Array | None,
        softmax_scale: float | None,
        logits_soft_cap: float | None,
        dropout_prob: float,
        causal: bool,
        sliding_window: int | tuple[int, int] | None,
        runtime_dtype: jnp.dtype,
        softmax_dtype: jnp.dtype | None,
        precision: jax.lax.PrecisionLike = None,
        normalize_output: bool = True,
    ) -> tuple[Array, Array]:
        """Explicit masked attention supporting packed segments, 4D sinks, dropout, and unnormalized output."""
        batch_size, q_len, num_q_heads, head_dim = query.shape
        kv_len, num_kv_heads = key.shape[1], key.shape[2]
        if num_kv_heads != num_q_heads:
            if num_q_heads % num_kv_heads != 0:
                raise ValueError(
                    f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads}) for vanilla GQA."
                )
            key, value = self.repeat_kv_heads(key, value, num_q_heads // num_kv_heads)

        compute_dtype = jnp.promote_types(softmax_dtype or runtime_dtype or query.dtype, jnp.float32)
        scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
        logits = jnp.einsum(
            "bqhd,bkhd->bhqk",
            query.astype(compute_dtype),
            key.astype(compute_dtype),
            preferred_element_type=compute_dtype,
            precision=precision,
        ) * jnp.asarray(scale, dtype=compute_dtype)
        if logits_soft_cap is not None:
            cap = jnp.asarray(logits_soft_cap, dtype=compute_dtype)
            logits = cap * jnp.tanh(logits / cap)
        if bias is not None:
            logits = logits + bias.astype(logits.dtype)

        q_seg = segment_ids_2d(getattr(mask_info, "_q_segment_ids", None))
        kv_seg = segment_ids_2d(getattr(mask_info, "_kv_segment_ids", None))
        if q_seg is None and kv_seg is None:
            valid = jnp.ones((batch_size, q_len, kv_len), dtype=jnp.bool_)
        else:
            if q_seg is None:
                q_seg = match_segment_length(tp.cast("Array", kv_seg), q_len)
            if kv_seg is None:
                kv_seg = q_seg
            q_seg = match_segment_length(q_seg.astype(jnp.int32), q_len)
            kv_seg = match_segment_length(kv_seg.astype(jnp.int32), kv_len)
            valid = (q_seg[:, :, None] >= 0) & (kv_seg[:, None, :] >= 0) & (q_seg[:, :, None] == kv_seg[:, None, :])

        q_pos = positions_or_range(mask_info.q_positions, batch_size, q_len)
        kv_pos = positions_or_range(mask_info.kv_positions, batch_size, kv_len)
        if causal and not mask_info.causal_mask_baked_in:
            valid = valid & (kv_pos[:, None, :] <= q_pos[:, :, None])
        if sliding_window is not None and not mask_info.sliding_window_baked_in:
            left_w, right_w = sliding_window if isinstance(sliding_window, tuple) else (max(sliding_window - 1, 0),) * 2
            valid = (
                valid
                & (kv_pos[:, None, :] >= q_pos[:, :, None] - int(left_w))
                & (kv_pos[:, None, :] <= q_pos[:, :, None] + int(right_w))
            )

        valid = valid[:, None, :, :]
        attention_mask = getattr(mask_info, "_attention_mask", None)
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                attention_mask = attention_mask[:, None, None, :kv_len]
            else:
                attention_mask = attention_mask[..., :q_len, :kv_len]
                if attention_mask.ndim == 3:
                    attention_mask = attention_mask[:, None, :, :]
            valid = valid & attention_mask.astype(jnp.bool_)
        logits = jnp.where(valid, logits, -jnp.inf)

        if softmax_aux is not None:
            aux = jnp.asarray(softmax_aux, dtype=logits.dtype)
            if aux.ndim == 4:
                if aux.shape[0] not in (1, batch_size) or aux.shape[2] not in (1, q_len):
                    raise ValueError(
                        f"4-D softmax_aux must match batch ({batch_size}) and q_len ({q_len}) or 1; got shape {aux.shape}."
                    )
                if aux.shape[1] == num_kv_heads and num_q_heads != num_kv_heads and num_q_heads % num_kv_heads == 0:
                    aux = jnp.repeat(aux, num_q_heads // num_kv_heads, axis=1)
                elif aux.shape[1] not in (1, num_q_heads):
                    raise ValueError(
                        f"4-D softmax_aux head dim must be 1, num_kv_heads ({num_kv_heads}) or "
                        f"num_q_heads ({num_q_heads}); got shape {aux.shape}."
                    )
                aux = jnp.broadcast_to(aux, (batch_size, num_q_heads, q_len, aux.shape[-1]))
            else:
                if aux.ndim == 1:
                    aux = aux[:, None] if aux.shape[0] == num_q_heads else aux[None, :]
                if aux.ndim != 2:
                    raise ValueError(f"softmax_aux must be 1-D, 2-D, or 4-D, got shape {aux.shape}.")
                if aux.shape[0] == 1:
                    aux = jnp.broadcast_to(aux, (num_q_heads, aux.shape[1]))
                elif aux.shape[0] == num_kv_heads and num_q_heads != num_kv_heads and num_q_heads % num_kv_heads == 0:
                    aux = jnp.repeat(aux, num_q_heads // num_kv_heads, axis=0)
                elif aux.shape[0] != num_q_heads:
                    raise ValueError(
                        f"softmax_aux rows must be 1, num_kv_heads ({num_kv_heads}) or "
                        f"num_q_heads ({num_q_heads}); got shape {aux.shape}."
                    )
                aux = jnp.broadcast_to(aux[None, :, None, :], (batch_size, num_q_heads, q_len, aux.shape[-1]))
            all_logits = jnp.concatenate([logits, aux], axis=-1)
        else:
            all_logits = logits

        row_max = jnp.max(all_logits, axis=-1, keepdims=True)
        row_max = jnp.where(jnp.isfinite(row_max), row_max, 0.0)
        numerator = jnp.exp(all_logits - row_max)
        if normalize_output:
            denom = jnp.sum(numerator, axis=-1, keepdims=True)
            numerator = numerator / jnp.where(denom > 0, denom, 1.0)
        weights = jnp.where(valid, numerator[..., :kv_len], 0.0)

        if dropout_prob > 0.0 and not deterministic:
            if dropout_rng is None:
                raise ValueError("dropout_rng must be provided when deterministic=False and dropout_prob > 0.")
            keep_prob = 1.0 - dropout_prob
            weights = jnp.where(jr.bernoulli(dropout_rng, keep_prob, weights.shape), weights / keep_prob, 0)

        outputs = jnp.einsum(
            "bhqk,bkhd->bqhd",
            weights.astype(runtime_dtype),
            value.astype(runtime_dtype),
            preferred_element_type=runtime_dtype,
            precision=precision,
        )
        return outputs.astype(runtime_dtype), weights
