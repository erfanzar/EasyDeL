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

"""Scaled Dot-Product Attention adapter over eJKernel ``scaled_dot_product_attention``."""

import typing as tp

import jax
from ejkernel.modules import scaled_dot_product_attention  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import Array
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Float, Int
from spectrax import common_types, with_sharding_constraint

from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationCapabilities, OperationRegistry
from ._dense_common import BaseDenseAttentionOp
from ._mask_info import align_mask_info_to_qkv_specs


@OperationRegistry.register
class ScaledDotProductAttn(BaseDenseAttentionOp):
    """Scaled dot-product attention registered as ``("sdpa", "cudnn", "cuda_flash_attn2")``."""

    impl_name = ("sdpa", "cudnn", "cuda_flash_attn2")
    requirements_name = "sdpa"
    capabilities = OperationCapabilities(supports_prefix_shared=True, supports_prefix_shared_grouped=True)

    @staticmethod
    def get_unsupported_fallback_features(
        *,
        softmax_aux: tp.Any = None,
        logits_soft_cap: float | None = None,
        dropout_prob: float = 0.0,
        normalize_output: bool = True,
    ) -> tuple[str, ...]:
        """Return attention features that the SDPA fallback cannot preserve."""
        unsupported: list[str] = []
        if softmax_aux is not None:
            unsupported.append("softmax_aux")
        if logits_soft_cap is not None:
            unsupported.append("logits_soft_cap")
        if dropout_prob != 0.0:
            unsupported.append("dropout_prob")
        if not normalize_output:
            unsupported.append("normalize_output=False")
        return tuple(unsupported)

    @jax.named_scope("easydel-sdpa-impl-ejkernel")
    def forward_native(
        self,
        query: Float[Array, "batch seq_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads head_dim"],
        mask_info: MaskInfo | None = None,
        bias: Float[Array, "batch num_heads seq_len kv_len"] | None = None,
        init_bias: tp.Callable[[], Float[Array, "batch num_heads seq_len kv_len"]] | None = None,
        softmax_scale: float | None = None,
        causal: bool = False,
        sliding_window: int | tuple[int, int] | None = None,
        cum_seqlens_q: Int[Array, "batch"] | None = None,  # noqa: F821
        cum_seqlens_k: Int[Array, "batch"] | None = None,  # noqa: F821
        compute_dtype: jnp.dtype | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Run scaled dot-product attention via ``ejkernel.modules.scaled_dot_product_attention``."""
        has_soft_cap = logits_soft_cap is not None and logits_soft_cap != 0.0
        has_sinks = softmax_aux is not None
        has_asymmetric_dims = query.shape[-1] != value.shape[-1]
        has_custom_bias = bias is not None or (
            mask_info is None and init_bias is not None and not getattr(init_bias, "_is_trivial_zero_bias", False)
        )
        if (
            jax.default_backend() == "gpu"
            and (has_soft_cap or has_sinks or has_asymmetric_dims)
            and not has_custom_bias
            and cum_seqlens_q is None
            and cum_seqlens_k is None
        ):
            blocksparse = OperationRegistry.create("blocksparse", self.metadata)
            result = blocksparse(
                query=query,
                key=key,
                value=value,
                mask_info=mask_info,
                softmax_aux=softmax_aux,
                logits_soft_cap=logits_soft_cap,
                softmax_scale=softmax_scale,
                causal=causal,
                sliding_window=sliding_window,
                compute_dtype=compute_dtype,
                **ignore,
            )
            if compute_dtype is not None and result.attention_outputs.dtype != compute_dtype:
                result = AttentionOutput(
                    attention_weights=result.attention_weights,
                    attention_outputs=result.attention_outputs.astype(compute_dtype),
                    cache_view=result.cache_view,
                )
            return result
        del ignore
        scale = softmax_scale if softmax_scale is not None else query.shape[-1] ** -0.5
        dtype = compute_dtype or self.metadata.runtime_dtype or query.dtype
        model_mode = self.get_mode(query=query, BTHD=True)
        causal_computed = causal and model_mode != common_types.MODE_DECODE
        if mask_info is not None and mask_info.causal_mask_baked_in:
            causal_computed = False
        if mask_info is not None and mask_info.sliding_window_baked_in:
            sliding_window = None

        shardings = self.metadata.get_shardings(model_mode, layout="bthd")
        bias_computed = (
            init_bias()
            if (
                mask_info is None
                and bias is None
                and init_bias is not None
                and not getattr(init_bias, "_is_trivial_zero_bias", False)
            )
            else bias
        )
        q_cast, k_cast, v_cast = query.astype(dtype), key.astype(dtype), value.astype(dtype)
        bias_cast = bias_computed.astype(dtype) if bias_computed is not None else None

        query_sharding = self.create_stable_sharding(shardings.query, [0, 2], dep=q_cast, tensor=q_cast)
        key_sharding = self.create_stable_sharding(shardings.key, [0, 2], dep=k_cast, tensor=k_cast)
        value_sharding = self.create_stable_sharding(shardings.value, [0, 2], dep=v_cast, tensor=v_cast)
        bias_sharding = self.create_stable_sharding(shardings.bias, dep=bias_computed, tensor=bias_cast)
        cum_q_sharding = self.create_stable_sharding(
            PartitionSpec(shardings.query[0]), dep=cum_seqlens_q, tensor=cum_seqlens_q
        )
        cum_k_sharding = self.create_stable_sharding(
            PartitionSpec(shardings.query[0]), dep=cum_seqlens_k, tensor=cum_seqlens_k
        )
        output_sharding = self.create_stable_sharding(shardings.output, [0, 2], tensor=q_cast)
        mask_info = align_mask_info_to_qkv_specs(
            mask_info, query_spec=query_sharding, key_spec=key_sharding, layout="bthd"
        )

        # Native GSPMD sharding (without explicit ``shard_map``) is ONLY valid when
        # ``scaled_dot_product_attention`` stays on native ``jax.nn.dot_product_attention``
        # (cuDNN, which requires bf16/fp16 and ``head_dim <= 128`` on JAX 0.11.x).
        # For ``head_dim > 128`` (e.g. Qwen3.5-MoE D=256), GPU SDPA dispatches to
        # TileLang/Triton TVM-FFI ``flash_attention`` custom_calls, which lack GSPMD
        # sharding rules and would otherwise AllGather+replicate the full batch on
        # every GPU; those MUST run inside ``shard_map`` via ``mesh``/``in_specs``.
        head_dim = int(q_cast.shape[-1])
        use_native_cudnn_gspmd = (
            jax.default_backend() == "gpu"
            and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
            and jnp.dtype(q_cast.dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
            and head_dim > 0
            and head_dim <= 128
            and head_dim % 8 == 0
            and int(k_cast.shape[-1]) == head_dim
            and int(v_cast.shape[-1]) == head_dim
            and bias_cast is None
            and cum_seqlens_q is None
            and cum_seqlens_k is None
            and query_sharding is not None
            and key_sharding is not None
            and value_sharding is not None
            and query_sharding[1] is None
            and key_sharding[1] is None
            and value_sharding[1] is None
            and (
                mask_info is None
                or (
                    mask_info._attention_mask is None
                    and getattr(mask_info, "all_valid", False)
                    and not mask_info.causal_mask_baked_in
                    and not mask_info.sliding_window_baked_in
                    and not mask_info.chunked_mask_baked_in
                    and not mask_info.token_type_ids_baked_in
                )
            )
        )
        if use_native_cudnn_gspmd:
            q_cast = with_sharding_constraint(arr=q_cast, sharding=query_sharding, mesh=self.metadata.mesh)
            k_cast = with_sharding_constraint(arr=k_cast, sharding=key_sharding, mesh=self.metadata.mesh)
            v_cast = with_sharding_constraint(arr=v_cast, sharding=value_sharding, mesh=self.metadata.mesh)
            attn = scaled_dot_product_attention(
                q_cast,
                k_cast,
                v_cast,
                None,
                None,
                None,
                mask_info=None,
                softmax_scale=scale,
                causal=causal_computed,
                sliding_window=sliding_window,
                platform=None,
            )
        else:
            attn = scaled_dot_product_attention(
                q_cast,
                k_cast,
                v_cast,
                bias_cast,
                cum_seqlens_q,
                cum_seqlens_k,
                mask_info=mask_info,
                softmax_scale=scale,
                causal=causal_computed,
                sliding_window=sliding_window,
                platform="xla" if check_bool_flag("FORCE_NATIVE_RUNTIME", False) else None,
                mesh=self.metadata.mesh,
                in_specs=(
                    query_sharding,
                    key_sharding,
                    value_sharding,
                    bias_sharding,
                    cum_q_sharding,
                    cum_k_sharding,
                ),
                out_specs=output_sharding,
            )
        return AttentionOutput(
            attention_weights=None,
            attention_outputs=with_sharding_constraint(arr=attn, sharding=shardings.output, mesh=self.metadata.mesh),
        )
