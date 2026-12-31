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

"""Flash Attention V2 operation adapter over eJKernel ``flash_attention``."""

import typing as tp

import jax
from eformer.loggings import get_logger
from ejkernel.modules import flash_attention  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float, Int

from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationCapabilities, OperationRegistry
from ._dense_common import BaseDenseAttentionOp, cfg_field_str
from .scaled_dot_product_attention import ScaledDotProductAttn
from .vanilla_attention import VanillaAttn

logger = get_logger(__name__)


@OperationRegistry.register
class FlashAttn(BaseDenseAttentionOp):
    """Flash Attention V2 adapter registered under ``"flash_attn2"``."""

    impl_name = "flash_attn2"
    requirements_name = "flash"
    capabilities = OperationCapabilities(supports_prefix_shared=True)

    def forward_native(
        self,
        query: Float[Array, "batch seq_len_q num_heads head_dim"],
        key: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        value: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        mask_info: MaskInfo | None = None,
        bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
        softmax_scale: float | None = None,
        dropout_prob: float = 0.0,
        causal: bool = False,
        dropout_seed: int | None = None,
        cum_seqlens_q: Int[Array, "batch_plus_one"] | None = None,  # noqa: F821
        cum_seqlens_k: Int[Array, "batch_plus_one"] | None = None,  # noqa: F821
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "num_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa: F821
        normalize_output: bool = True,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        **ignore,
    ) -> AttentionOutput:
        """Run Flash Attention V2 via ``ejkernel.modules.flash_attention`` with portable fallbacks."""
        head_dim = query.shape[-1]
        softmax_scale_computed = softmax_scale if softmax_scale is not None else head_dim**-0.5
        is_packed = cum_seqlens_q is not None or cum_seqlens_k is not None

        def _fallback(*, warning_message: str | None = None, preserve_varlen: bool = False) -> AttentionOutput:
            if not preserve_varlen and is_packed:
                raise ValueError(
                    "FLASH_ATTN2 cannot fall back to VANILLA on multi-host TPU for packed attention "
                    "when query/key/value head dimensions differ."
                )
            if preserve_varlen:
                unsupported = ScaledDotProductAttn.get_unsupported_fallback_features(
                    softmax_aux=softmax_aux,
                    logits_soft_cap=logits_soft_cap,
                    dropout_prob=dropout_prob,
                    normalize_output=normalize_output,
                )
                if unsupported:
                    raise ValueError(
                        "FLASH_ATTN2 cannot fall back to SDPA on multi-host TPU for packed attention "
                        f"when {', '.join(unsupported)} are requested."
                    )
            if warning_message is not None:
                logger.warning_once(warning_message)
            fb_attn: ScaledDotProductAttn | VanillaAttn = (
                ScaledDotProductAttn(self.metadata) if preserve_varlen else VanillaAttn(self.metadata)
            )
            fb_kwargs: dict[str, tp.Any] = dict(
                query=query,
                key=key,
                value=value,
                bias=bias,
                softmax_aux=softmax_aux,
                mask_info=mask_info,
                logits_soft_cap=logits_soft_cap,
                softmax_scale=softmax_scale_computed,
                sliding_window=sliding_window,
                dropout_prob=dropout_prob,
                causal=causal,
                normalize_output=normalize_output,
                precision=precision,
            )
            if preserve_varlen:
                fb_kwargs.update(cum_seqlens_q=cum_seqlens_q, cum_seqlens_k=cum_seqlens_k)
            else:
                fb_kwargs.update(ignore)
                fb_kwargs["deterministic"] = dropout_prob == 0.0
                fb_kwargs["dropout_rng"] = (
                    jax.random.PRNGKey(0 if dropout_seed is None else dropout_seed) if dropout_prob > 0.0 else None
                )
            return fb_attn(**fb_kwargs)

        if query.shape[-1] != key.shape[-1] or (query.shape[-1] != value.shape[-1] and jax.default_backend() != "gpu"):
            return _fallback()
        if jax.default_backend() == "tpu" and jax.process_count() > 1:
            return _fallback(
                warning_message="FLASH_ATTN2 is not supported on multi-host TPU; falling back to a portable attention kernel.",
                preserve_varlen=is_packed,
            )

        op_cfg = self.metadata.get_operation_config("flash_attn2")
        seq_axis_name = self.metadata.sequence_axis_name
        has_dense_mask = mask_info is not None and getattr(mask_info, "_attention_mask", None) is not None
        precision_is_default = precision in (lax.Precision.DEFAULT, "default") or (
            isinstance(precision, int) and int(precision) == 0
        )

        def _ulysses_ok(sp_factor: int, _tp: int, local_q: int, _local_kv: int) -> bool:
            if local_q % sp_factor == 0:
                return True
            return (
                jax.default_backend() == "tpu"
                and cfg_field_str(op_cfg, "platform") in ("auto", "pallas")
                and bias is None
                and not has_dense_mask
                and not is_packed
                and dropout_prob == 0.0
                and normalize_output
                and precision_is_default
                and query.shape[1] % sp_factor == 0
                and (query.shape[1] // sp_factor) >= 128
                and (query.shape[1] // sp_factor) % 128 == 0
                and head_dim >= 128
                and head_dim % 128 == 0
                and value.shape[3] >= 128
                and value.shape[3] % 128 == 0
            )

        can_preserve_sp = (
            query.shape[1] != 1
            and query.shape[1] == key.shape[1]
            and not is_packed
            and bias is None
            and seq_axis_name is not None
        )
        plan = self.prepare_dense_attention(
            query,
            key,
            value,
            layout="bthd",
            softmax_scale=softmax_scale_computed,
            causal=causal,
            softmax_aux=softmax_aux,
            mask_info=mask_info,
            allow_sp=can_preserve_sp,
            sp_eligibility_fn=_ulysses_ok,
        )
        bias_cast = bias.astype(plan.dtype) if bias is not None else None
        bias_sharding = self.create_stable_sharding(
            plan.shardings.bias, dep=bias_cast, tensor=bias_cast, preserved_indices=[0, 1]
        )
        cum_q_spec = self.create_stable_sharding(PartitionSpec(None), dep=cum_seqlens_q, tensor=cum_seqlens_q)
        cum_k_spec = self.create_stable_sharding(PartitionSpec(None), dep=cum_seqlens_k, tensor=cum_seqlens_k)

        decode_platform = "xla" if (jax.default_backend() == "tpu" and plan.is_decode_mode and op_cfg is None) else None
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            decode_platform = "xla"

        attn = flash_attention(
            plan.query,
            plan.key,
            plan.value,
            bias_cast,
            cum_seqlens_q,
            cum_seqlens_k,
            plan.softmax_aux,
            mask_info=plan.mask_info,
            softmax_scale=plan.softmax_scale,
            dropout_prob=dropout_prob,
            causal=plan.causal,
            dropout_seed=dropout_seed,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            normalize_output=normalize_output,
            precision=precision,
            platform=decode_platform,
            cfg=op_cfg,
            mesh=self.metadata.mesh,
            in_specs=(
                plan.query_sharding,
                plan.key_sharding,
                plan.value_sharding,
                bias_sharding,
                cum_q_spec,
                cum_k_spec,
                plan.softmax_aux_sharding,
            ),
            out_specs=plan.output_sharding,
            sequence_axis_name=seq_axis_name if plan.sp_active else None,
        )
        return AttentionOutput(
            attention_weights=None,
            attention_outputs=self.constrain_bthd_output(attn, plan.shardings),
        )
